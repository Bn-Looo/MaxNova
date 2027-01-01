//! Conservative model-memory budget contract. Keep capacity, estimates and observed
//! allocations separate. A disk size, installed-RAM tier, UMA reservation, past
//! MEM response or arena cap is *not* a complete allocation plan.
pub const MIB: u64 = 1 << 20;
pub const GIB: u64 = 1 << 30;
pub const IGPU_HOST_RESERVE_BYTES: u64 = 3584 * MIB;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pool { HostPhysical, HipDevice, CudaDevice }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route { PureHip, CudaOnly, Twin, HipCudaTail }
impl Route {
    fn pools(self) -> &'static [Pool] {
        match self {
            Self::PureHip => &[Pool::HostPhysical, Pool::HipDevice],
            Self::CudaOnly => &[Pool::HostPhysical, Pool::CudaDevice],
            Self::Twin | Self::HipCudaTail => &[Pool::HostPhysical, Pool::HipDevice, Pool::CudaDevice],
        }
    }
}
/// Digest *contents*, not filenames: executable + runtime build, all model
/// shards/overlays/sidecars, exact effective args/env/precision, allocator and
/// selected device identity. Must originate in a trusted local planner; never a
/// client-supplied JSON claim. No cross-device/configuration inference.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaunchIdentity {
    pub executable_digest: [u8; 32],
    pub model_set_digest: [u8; 32],
    pub effective_launch_digest: [u8; 32],
    pub device_digest: [u8; 32],
    pub context_tokens: u32,
    pub slots: u8,
    pub prefill_chunk: u32,
    pub route: Route,
}
impl LaunchIdentity {
    fn valid(&self) -> bool {
        [self.executable_digest, self.model_set_digest, self.effective_launch_digest, self.device_digest]
            .iter().all(|digest| digest.iter().any(|b| *b != 0))
            && self.context_tokens > 0 && (1..=8).contains(&self.slots)
            && self.prefill_chunk > 0
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObservationTrust { FreshNative, Stale, Simulated, Unknown }
#[derive(Clone, Copy, Debug)]
pub struct PoolObservation {
    pub pool: Pool,
    pub available_bytes: Option<u64>,
    pub reserve_bytes: u64,
    /// Fresh sample of the selected adapter or physical host only.
    pub trust: ObservationTrust,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Coverage {
    pub weights: bool,
    pub kv: bool,
    pub sequence_and_rollback: bool,
    pub prefill_workspace: bool,
    pub draft: bool,
    pub vision: bool,
    pub runtime_and_transient_peak: bool,
}
impl Coverage {
    pub const ALL: Self = Self {
        weights:true, kv:true, sequence_and_rollback:true, prefill_workspace:true,
        draft:true, vision:true, runtime_and_transient_peak:true,
    };
    // Disabled components count as covered ONLY when the native plan confirms
    // that their allocations really are absent.
    fn complete(self) -> bool { self == Self::ALL }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DemandKind {
    /// A guaranteed required subset, not a rounded/heuristic arena estimate.
    NativeMinimum,
    /// A native plan's requested peak with all components accounted for.
    NativePeakPlan,
    /// An actual historical/ready observation, not authorization for a new load.
    ObservedOnly,
}
#[derive(Clone, Copy, Debug)]
pub struct PoolDemand {
    pub pool: Pool,
    pub required_bytes: u64,
    pub kind: DemandKind,
    pub coverage: Coverage,
}
pub struct BudgetReport<'a> {
    pub identity: &'a LaunchIdentity,
    pub pools: &'a [PoolDemand],
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict { Unknown, Refuse, TryOnly }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Assessment {
    pub verdict: Verdict,
    pub pool: Option<Pool>,
    pub reason: &'static str,
}
fn result(verdict: Verdict, pool: Option<Pool>, reason: &'static str) -> Assessment {
    Assessment { verdict, pool, reason }
}
/// Hard floor rule: equal-to-reserve leaves no space for additional work.
/// Incomplete information is distinct from measured insufficiency.
pub fn reserve_gate(free: Option<u64>, reserve: u64) -> Verdict {
    match free {
        None => Verdict::Unknown,
        Some(n) if n <= reserve => Verdict::Refuse,
        Some(_) => Verdict::TryOnly,
    }
}
/// Evaluate the *same* launch against independently measured resource domains.
/// HIP/host pools may overlap on UMA: never add their availabilities or the
/// committed allocation counters. TryOnly means "attempt under native guards",
/// not proof of allocation success, quality, speed or hardware compatibility.
pub fn assess(key: &LaunchIdentity, observations: &[PoolObservation], report: Option<BudgetReport<'_>>) -> Assessment {
    let demand = report.filter(|r| key.valid() && r.identity.valid() && r.identity == key);
    let mut missing = None;
    for &pool in key.route.pools() {
        let mut matching = observations.iter().filter(|o| o.pool == pool);
        let raw = matching.next();
        let unique = matching.next().is_none();
        let actual = raw.filter(|o| unique && o.trust == ObservationTrust::FreshNative)
            .and_then(|o| o.available_bytes.map(|a| (a, o.reserve_bytes)));
        let Some((available,reserve)) = actual else {
            missing.get_or_insert(result(Verdict::Unknown, Some(pool), "capacity_not_fresh_native"));
            continue;
        };
        if reserve_gate(Some(available),reserve) == Verdict::Refuse {
            return result(Verdict::Refuse, Some(pool), "reserve_not_available");
        }
        let mut rows = demand.as_ref().into_iter().flat_map(|r| r.pools)
            .filter(|d| d.pool == pool);
        let row=rows.next();
        let row=row.filter(|d| rows.next().is_none() && d.required_bytes > 0 && d.kind != DemandKind::ObservedOnly);
        let Some(d)=row else {
            missing.get_or_insert(result(Verdict::Unknown, Some(pool), "complete_native_plan_missing"));
            continue;
        };
        let complete=d.kind==DemandKind::NativePeakPlan && d.coverage.complete();
        // A partially covered native peak estimate is not a guaranteed lower
        // bound, unlike an allocator's explicitly required minimum.
        if complete || d.kind==DemandKind::NativeMinimum {
            if d.required_bytes.checked_add(reserve).is_none_or(|n| n > available) {
                return result(Verdict::Refuse, Some(pool), "required_plus_reserve_exceeds_available");
            }
        }
        if !complete {
            missing.get_or_insert(result(Verdict::Unknown, Some(pool), "complete_native_plan_missing"));
        }
    }
    missing.unwrap_or(result(Verdict::TryOnly, None, "complete_plan_within_sampled_limits"))
}

/// Exact bytes from OS-visible physical memory; not an integrated GPU limit.
/// A concrete Windows reserve check must not use a rounded display value or
/// MTE_SIMULATE_TOTAL_RAM_GIB.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostMemory { pub total_bytes: u64, pub available_bytes: u64, pub source: &'static str }
fn host_sample(total_bytes:u64,available_bytes:u64,source:&'static str)->Option<HostMemory>{
    (total_bytes > 0 && available_bytes <= total_bytes)
        .then_some(HostMemory{total_bytes,available_bytes,source})
}
#[cfg(windows)]
pub fn host_memory() -> Option<HostMemory> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx,MEMORYSTATUSEX};
    unsafe {
        let mut status: MEMORYSTATUSEX=std::mem::zeroed();
        status.dwLength=std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        if GlobalMemoryStatusEx(&mut status)==0 {return None;}
        host_sample(status.ullTotalPhys,status.ullAvailPhys,"GlobalMemoryStatusEx")
    }
}
#[cfg(any(target_os="linux",test))]
fn parse_meminfo(text:&str)->Option<HostMemory>{
    fn value(text:&str,key:&str)->Option<u64>{
        let mut rows=text.lines().filter_map(|line| {
            let (name,rest)=line.split_once(':')?;
            (name==key).then_some(rest)
        });
        let mut fields=rows.next()?.split_whitespace();
        if rows.next().is_some(){return None;}
        let val=fields.next()?.parse::<u64>().ok()?.checked_mul(1024)?;
        if fields.next()!=Some("kB") || fields.next().is_some(){return None;}
        Some(val)
    }
    host_sample(value(text,"MemTotal")?,value(text,"MemAvailable")?,"proc_meminfo_os_visible")
}
#[cfg(target_os="linux")]
pub fn host_memory()->Option<HostMemory>{
    parse_meminfo(&std::fs::read_to_string("/proc/meminfo").ok()?)
}
#[cfg(not(any(windows,target_os="linux")))]
pub fn host_memory()->Option<HostMemory>{None}

/// Optional additional startup arena ceiling. This is *not* the total demand.
/// Never fabricate a 64 GiB tier or a minimum allocation bigger than available.
pub fn extra_arena_cap_hundredths(available_bytes:u64, tier:&str)->Option<u64>{
    let upper=match tier{"32g"=>2200,"64g"=>4000,_=>return None};
    let usable=available_bytes.checked_sub(IGPU_HOST_RESERVE_BYTES)?;
    // Round down, and avoid arithmetic overflow by capping first.
    let h=usable.min(upper*GIB/100)*100/GIB;
    (h>0).then_some(h)
}

/// Native r6 INFO extension, not a requested/configured slot count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InfoReceipt {
    pub context_tokens:u32,
    pub slots:u32,
    pub slot_context_tokens:u32,
    /// Shared physical KV pool tokens; excludes the paged guard.
    pub pool_tokens:u64,
    pub mtp_available:bool,
    pub dflash2_available:bool,
    pub sampling_supported:bool,
    pub repeat_penalties_supported:bool,
}
impl InfoReceipt {
    pub fn parse(line:&str)->Option<Self>{Self::parse_with_slot_limit(line,8)}
    /// Explicit experimental caller only, after a separate positively
    /// negotiated native capability. Default R6 remains limited to 8; client
    /// requests or a config field are not a capability receipt.
    pub fn parse_with_slot_limit(line:&str, max:u32)->Option<Self>{
        if !(1..=16).contains(&max){return None;}
        let fields:Vec<_>=line.split_whitespace().collect();
        if fields.len()!=16 || fields[0]!="I" {return None;}
        // Fail closed on an unrecognized schema. INFO doesn't report paging,
        // KV precision, all layers, or physical host budget.
        let nums=fields[1..].iter().map(|s|s.parse::<u64>()).collect::<Result<Vec<_>,_>>().ok()?;
        let context_tokens=u32::try_from(nums[2]).ok()?;
        let slots=u32::try_from(nums[9]).ok()?;
        let slot_context_tokens=u32::try_from(nums[10]).ok()?;
        let pool_tokens=nums[13];
        if context_tokens==0 || !(1..=max).contains(&slots) || slot_context_tokens==0 ||
            slot_context_tokens>context_tokens || pool_tokens==0{return None;}
        let flag=|n:u64| match n{0=>Some(false),1=>Some(true),_=>None};
        Some(Self{context_tokens,slots,slot_context_tokens,pool_tokens,
            mtp_available:flag(nums[0])?,dflash2_available:flag(nums[6])?,
            sampling_supported:flag(nums[12])?,repeat_penalties_supported:flag(nums[14])?})
    }
}
/// Native MEM v1 counters. Allocation accounting != physical RAM residency.
/// HIP free identifies a runtime budget only, RSS is unavailable on Windows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemReceipt {
    pub device_current_bytes:u64, pub device_peak_bytes:u64,
    pub registered_current_bytes:u64,
    pub pinned_current_bytes:u64, pub pinned_peak_bytes:u64,
    pub committed_current_bytes:u64,
    pub hip_free_bytes:Option<u64>, pub hip_total_bytes:Option<u64>,
    pub hip_delta_bytes:Option<u64>,
    pub process_rss_bytes:Option<u64>, pub process_locked_bytes:Option<u64>,
}
impl MemReceipt {
    pub fn parse(line:&str)->Option<Self>{
        let f:Vec<_>=line.split_whitespace().collect();
        if f.len()!=13 || f[0]!="M" || f[1]!="1"{return None;}
        let a=f[2..].iter().map(|s|s.parse::<u64>()).collect::<Result<Vec<_>,_>>().ok()?;
        if a[1]<a[0] || a[4]<a[3] || a[0].checked_add(a[2])?.checked_add(a[3])?!=a[5] ||
            a[6]>a[7]{return None;}
        // r6 initializes these fields to zero when hipMemGetInfo fails.
        let hip_ok=a[7]>0;
        let nonzero=|v:u64| (v>0).then_some(v);
        Some(Self{device_current_bytes:a[0],device_peak_bytes:a[1],registered_current_bytes:a[2],
            pinned_current_bytes:a[3],pinned_peak_bytes:a[4],committed_current_bytes:a[5],
            hip_free_bytes:hip_ok.then_some(a[6]),hip_total_bytes:hip_ok.then_some(a[7]),
            // A zero delta can mean unavailable HIP baseline.
            hip_delta_bytes:hip_ok.then_some(a[8]).filter(|n|*n>0),
            process_rss_bytes:nonzero(a[9]),process_locked_bytes:nonzero(a[10])})
    }
}

/// Exact *subset* of native 512-element K/V payloads, excluding indexers,
/// twins, alignment, scratch, recurrent checkpoints and all non-KV buffers.
/// Only use when backend-confirmed layout, precision and QSA-layer count are
/// known. Never infer these from filename or requested preference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvFormat { Bf16, Fp16, Fp32, Q8, Nvfp4, Q8V4 }
impl KvFormat {
    fn bytes_per_kv_pair(self)->u64{
        match self{Self::Bf16|Self::Fp16=>2048,Self::Fp32=>4096,Self::Q8=>1088,
            Self::Nvfp4=>640,Self::Q8V4=>864}
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvPayload {pub physical_rows:u64,pub trunk_bytes:u64,pub mtp_bytes:u64,pub device_page_table_bytes:u64}
pub fn kv_payload(info:InfoReceipt,paged:bool,qsa_layers:u32,trunk:KvFormat,mtp:Option<KvFormat>)->Option<KvPayload>{
    if info.context_tokens==0 || info.slot_context_tokens==0 || info.slots==0 || info.slots>8 ||
        info.slot_context_tokens>info.context_tokens || qsa_layers==0 ||
        mtp==Some(KvFormat::Q8V4) {return None;}
    let (rows,device_page_table_bytes)=if paged{
        if info.pool_tokens==0 || info.pool_tokens%256!=0{return None;}
        (info.pool_tokens.checked_add(256)?,
         (u64::from(info.context_tokens)+255).checked_div(256)?
           .checked_mul(4)?.checked_mul(u64::from(info.slots))?)
    }else{
        // r6 slots_init declines >1 for linear KV.
        if info.slots!=1 || info.pool_tokens!=u64::from(info.context_tokens){return None;}
        (info.pool_tokens,0)
    };
    let trunk_bytes=rows.checked_mul(u64::from(qsa_layers))?.checked_mul(trunk.bytes_per_kv_pair())?;
    let mtp_bytes=rows.checked_mul(mtp.map_or(0,KvFormat::bytes_per_kv_pair))?;
    Some(KvPayload{physical_rows:rows,trunk_bytes,mtp_bytes,device_page_table_bytes})
}

#[cfg(test)]
mod tests{
    use super::*;
    fn key(ctx:u32,slots:u8,route:Route)->LaunchIdentity{
        LaunchIdentity{executable_digest:[1;32],model_set_digest:[2;32],effective_launch_digest:[3;32],
            device_digest:[4;32],context_tokens:ctx,slots,prefill_chunk:4096,route}
    }
    fn obs(pool:Pool,available:u64,reserve:u64)->PoolObservation{
        PoolObservation{pool,available_bytes:Some(available),reserve_bytes:reserve,trust:ObservationTrust::FreshNative}
    }
    fn peak(pool:Pool,bytes:u64)->PoolDemand{
        PoolDemand{pool,required_bytes:bytes,kind:DemandKind::NativePeakPlan,coverage:Coverage::ALL}
    }
    #[test] fn exact_host_sample_and_unknown(){
        assert_eq!(parse_meminfo("MemTotal: 32768000 kB\nMemAvailable: 12345678 kB").unwrap().available_bytes,12345678*1024);
        for bad in ["","MemTotal: 64 GB\nMemAvailable: 20 kB","MemTotal: 1 kB\nMemAvailable: 2 kB",
            "MemTotal: 64 kB\nMemTotal: 65 kB\nMemAvailable: 12 kB",
            "MemTotal: 18446744073709551615 kB\nMemAvailable: 1 kB"]{
            assert!(parse_meminfo(bad).is_none());
        }
        assert_eq!(reserve_gate(None,GIB),Verdict::Unknown);
        assert_eq!(reserve_gate(Some(GIB),GIB),Verdict::Refuse);
        assert_eq!(reserve_gate(Some(GIB+1),GIB),Verdict::TryOnly);
    }
    #[test] fn cap_is_not_a_ram_tier_or_a_minimum(){
        assert_eq!(extra_arena_cap_hundredths(9*GIB,"32g"),Some(550));
        assert_eq!(extra_arena_cap_hundredths(32*GIB,"32g"),Some(2200));
        assert_eq!(extra_arena_cap_hundredths(60*GIB,"64g"),Some(4000));
        assert_eq!(extra_arena_cap_hundredths(32*GIB,"unknown"),None);
        assert_eq!(extra_arena_cap_hundredths(128*GIB,"128g"),None);
        assert_eq!(extra_arena_cap_hundredths(3*GIB,"32g"),None);
    }
    #[test] fn thirty_two_sixty_four_one_twenty_eight_are_not_load_guarantees(){
        let k=key(32768,1,Route::PureHip);
        for total in [32,64,128] {
            let observations=[obs(Pool::HostPhysical,(total-8)*GIB,4*GIB),obs(Pool::HipDevice,(total-8)*GIB,2*GIB)];
            assert_eq!(assess(&k,&observations,None).verdict,Verdict::Unknown);
            let plan=[peak(Pool::HostPhysical,8*GIB),peak(Pool::HipDevice,32*GIB)];
            let verdict=assess(&k,&observations,Some(BudgetReport{identity:&k,pools:&plan})).verdict;
            assert_eq!(verdict,if total==32{Verdict::Refuse}else{Verdict::TryOnly});
        }
    }
    #[test] fn no_cross_profile_or_device_reuse(){
        let base=key(32768,1,Route::PureHip);
        let observations=[obs(Pool::HostPhysical,100*GIB,4*GIB),obs(Pool::HipDevice,100*GIB,2*GIB)];
        let p=[peak(Pool::HostPhysical,8*GIB),peak(Pool::HipDevice,32*GIB)];
        for ctx in [32768,131072,1048576] {for slots in [1,2,4,8]{
            let k=key(ctx,slots,Route::PureHip);
            assert_eq!(assess(&k,&observations,Some(BudgetReport{identity:&base,pools:&p})).verdict,
                if k==base{Verdict::TryOnly}else{Verdict::Unknown});
        }}
        for i in 0..4{
            let mut k=base.clone();
            match i{0=>k.executable_digest=[0;32],1=>k.model_set_digest=[6;32],2=>k.effective_launch_digest=[5;32],_=>k.device_digest=[8;32]}
            assert_eq!(assess(&k,&observations,Some(BudgetReport{identity:&base,pools:&p})).verdict,Verdict::Unknown);
        }
    }
    #[test] fn no_uma_sum_or_implicit_dual_capacity(){
        let k=key(32768,8,Route::Twin);
        let p=[peak(Pool::HostPhysical,4*GIB),peak(Pool::HipDevice,20*GIB),peak(Pool::CudaDevice,9*GIB)];
        let o=[obs(Pool::HostPhysical,60*GIB,4*GIB),obs(Pool::HipDevice,60*GIB,2*GIB),obs(Pool::CudaDevice,10*GIB,2*GIB)];
        assert_eq!(assess(&k,&o,Some(BudgetReport{identity:&k,pools:&p})).pool,Some(Pool::CudaDevice));
        assert_eq!(assess(&k,&o[..2],Some(BudgetReport{identity:&k,pools:&p})).verdict,Verdict::Unknown);
    }
    #[test] fn stale_simulated_duplicate_and_wrong_scope_never_authorize(){
        let k=key(32768,1,Route::PureHip);
        let p=[peak(Pool::HostPhysical,8*GIB),peak(Pool::HipDevice,12*GIB)];
        let mut o=[obs(Pool::HostPhysical,40*GIB,4*GIB),obs(Pool::HipDevice,40*GIB,2*GIB)];
        for t in [ObservationTrust::Stale,ObservationTrust::Simulated,ObservationTrust::Unknown]{
            o[0].trust=t;
            assert_eq!(assess(&k,&o,Some(BudgetReport{identity:&k,pools:&p})).verdict,Verdict::Unknown);
        }
        o[0].trust=ObservationTrust::FreshNative;
        assert_eq!(assess(&k,&[o[0],o[0],o[1]],Some(BudgetReport{identity:&k,pools:&p})).verdict,Verdict::Unknown);
        assert_eq!(assess(&k,&o,Some(BudgetReport{identity:&k,pools:&[p[0],p[0],p[1]]})).verdict,Verdict::Unknown);
    }
    #[test] fn partial_and_past_measurement_are_not_peak_plans(){
        let k=key(8192,1,Route::PureHip);
        let o=[obs(Pool::HostPhysical,20*GIB,4*GIB),obs(Pool::HipDevice,35*GIB,2*GIB)];
        let mut p=[peak(Pool::HostPhysical,4*GIB),peak(Pool::HipDevice,24*GIB)];
        for kind in [DemandKind::NativeMinimum,DemandKind::ObservedOnly]{
            p[1].kind=kind;
            assert_eq!(assess(&k,&o,Some(BudgetReport{identity:&k,pools:&p})).verdict,Verdict::Unknown);
        }
        p[1].kind=DemandKind::NativePeakPlan;p[1].coverage.vision=false;
        p[1].required_bytes=40*GIB;
        assert_eq!(assess(&k,&o,Some(BudgetReport{identity:&k,pools:&p})).verdict,Verdict::Unknown);
        p[1].kind=DemandKind::NativeMinimum;
        assert_eq!(assess(&k,&o,Some(BudgetReport{identity:&k,pools:&p})).verdict,Verdict::Refuse);
    }
    #[test] fn overflow_and_floor_reject_even_with_incomplete_another_pool(){
        let k=key(8192,1,Route::PureHip);
        let o=[obs(Pool::HostPhysical,3*GIB,4*GIB)];
        assert_eq!(assess(&k,&o,None).verdict,Verdict::Refuse);
        let o=[obs(Pool::HipDevice,u64::MAX,1)];
        let p=[peak(Pool::HipDevice,u64::MAX)];
        assert_eq!(assess(&k,&o,Some(BudgetReport{identity:&k,pools:&p})).verdict,Verdict::Refuse);
    }
    #[test] fn strict_mem_receipt_and_no_fake_zero_capacity(){
        let r=MemReceipt::parse("M 1 90 110 20 10 30 120 5 100 95 0 0").unwrap();
        assert_eq!(r.committed_current_bytes,120);
        assert_eq!(r.hip_free_bytes,Some(5));
        assert_eq!(r.process_rss_bytes,None);
        let r=MemReceipt::parse("M 1 90 110 20 10 30 120 0 0 0 0 0").unwrap();
        assert_eq!((r.hip_free_bytes,r.hip_total_bytes),(None,None));
        for malformed in ["M 2 90 110 20 10 30 120 5 100 95 0 0",
            "M 1 90 110 20 10 30 119 5 100 95 0 0","M 1 90 80 20 10 30 120 5 100 95 0 0",
            "M 1 90 110 20 10 30 120 101 100 95 0 0",
            "M 1 18446744073709551615 18446744073709551615 1 0 0 0 0 0 0 0 0",
            "M 1 1 2 3 4 5 8 0 0 0 0","M 1 1 2 3 4 5 8 0 0 0 0 0 0"]{
            assert!(MemReceipt::parse(malformed).is_none());
        }
    }
    #[test] fn native_info_pool_not_context_times_slots(){
        let i=InfoReceipt::parse("I 1 0 4096 8 0 0 0 0 0 8 4096 1 1 32768 1").unwrap();
        assert_eq!((i.context_tokens,i.slots,i.pool_tokens),(4096,8,32768));
        assert!(i.mtp_available && !i.dflash2_available && i.sampling_supported && i.repeat_penalties_supported);
        let i=InfoReceipt::parse("I 1 0 131072 8 0 0 0 0 0 4 131072 1 1 32768 1").unwrap();
        assert_eq!(i.pool_tokens,32768); // dynamic pool may be smaller than one logical window
        assert!(InfoReceipt::parse("I 1 0 4096 8 0 0 0 0 0 9 4096 1 1 32768 1").is_none());
        assert!(InfoReceipt::parse("I 1 0 4096 8 0 0 0 0 0 1 4096 1 1").is_none());
    }
    #[test] fn explicit_negotiated_sixteen_slot_receipt_default_unchanged(){
        let line="I 1 0 4096 8 0 0 0 0 0 16 4096 1 1 65536 1";
        assert!(InfoReceipt::parse(line).is_none());
        assert!(InfoReceipt::parse_with_slot_limit(line,8).is_none());
        assert!(InfoReceipt::parse_with_slot_limit(line,17).is_none());
        assert!(InfoReceipt::parse_with_slot_limit(line,0).is_none());
        assert_eq!(InfoReceipt::parse_with_slot_limit(line,16).unwrap().slots,16);
    }
    #[test] fn exact_native_kv_subset_with_guard_and_slots(){
        for ctx in [8192,32768,131072,1048576]{
            for slots in [1,2,4,8]{
                let pool=u64::from(ctx.max(32768));
                let i=InfoReceipt{context_tokens:ctx,slots,slot_context_tokens:ctx,pool_tokens:pool,mtp_available:true,dflash2_available:false,sampling_supported:true,repeat_penalties_supported:true};
                let x=kv_payload(i,true,10,KvFormat::Q8V4,Some(KvFormat::Bf16)).unwrap();
                assert_eq!(x.physical_rows,pool+256);
                assert_eq!(x.trunk_bytes,(pool+256)*10*864);
                assert_eq!(x.mtp_bytes,(pool+256)*2048);
                assert_eq!(x.device_page_table_bytes,u64::from(ctx.div_ceil(256))*4*u64::from(slots));
            }
        }
        let i=InfoReceipt{context_tokens:8192,slots:1,slot_context_tokens:8192,pool_tokens:8192,mtp_available:false,dflash2_available:false,sampling_supported:true,repeat_penalties_supported:true};
        for (fmt,b) in [(KvFormat::Bf16,2048),(KvFormat::Fp16,2048),(KvFormat::Fp32,4096),(KvFormat::Q8,1088),(KvFormat::Nvfp4,640),(KvFormat::Q8V4,864)]{
            assert_eq!(kv_payload(i,false,10,fmt,None).unwrap().trunk_bytes,8192*10*b);
        }
        assert!(kv_payload(i,false,10,KvFormat::Q8,Some(KvFormat::Q8V4)).is_none());
        assert!(kv_payload(InfoReceipt{slots:2,..i},false,10,KvFormat::Q8,None).is_none());
        assert!(kv_payload(InfoReceipt{pool_tokens:u64::MAX-255,..i},true,10,KvFormat::Q8,None).is_none());
    }
}
