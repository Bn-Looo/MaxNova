//! Byte-exact capacity and pressure contracts. A memory tier, DXGI budget,
//! OS-visible RAM, a historical measurement and a native allocator are
//! distinct domains. Decisions are local-only, never hardware authorization.
//! No allocation, GPU query, process kill or automatic backend/quant change
//! occurs in this module. Only an owned verified worker may supply native data.
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

pub const MIB:u64=1<<20;
pub const GIB:u64=1<<30;
pub const AMD_FLOOR:u64=1024*MIB;
pub const NVIDIA_EARLY:u64=1536*MIB;
pub const NVIDIA_HARD:u64=1024*MIB;
pub const HOST_FLOOR:u64=3584*MIB;
pub const SAMPLE_AGE:Duration=Duration::from_secs(8);
pub const KV_SAMPLE_AGE:Duration=Duration::from_secs(2);

#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub enum HostSource { WindowsPerformanceInfo, LinuxProcMeminfo }
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub struct HostCapacity {
    pub total_physical:u64, pub available_physical:u64,
    /// Windows global commit limit and current charge. Linux Committed_AS is
    /// advisory under overcommit; never claim these are Windows equivalent.
    pub commit_limit:u64, pub commit_charged:u64,
    pub source:HostSource,
}
impl HostCapacity {
    pub fn valid(self)->bool {
        self.total_physical>0 && self.available_physical<=self.total_physical
            && self.commit_limit>0
    }
    pub fn commit_available(self)->Option<u64>{
        self.valid().then(||self.commit_limit.saturating_sub(self.commit_charged))
    }
    pub fn conservative_available(self)->Option<u64>{
        Some(self.available_physical.min(self.commit_available()?))
    }
    pub fn nominal_tier(self)->RamTier {
        // Advisory category only: never round available bytes upward.
        if self.total_physical>=92*GIB {RamTier::G128}
        else if self.total_physical>=44*GIB {RamTier::G64}
        else if self.total_physical>=16*GIB {RamTier::G32}
        else {RamTier::Unknown}
    }
}
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub enum CpuPlatform { Max388, Max395, Unknown }
/// Exact SKU token in CPU model, not the GPU display string or a substring.
pub fn classify_platform(cpu_name:&str)->CpuPlatform{
    let l=cpu_name.to_ascii_lowercase();
    if !l.contains("amd") || !l.contains("ryzen ai max"){return CpuPlatform::Unknown;}
    let tokens=l.split(|c:char|!c.is_ascii_alphanumeric());
    let(mut a,mut b)=(false,false);
    for t in tokens {a|=t=="388";b|=t=="395";}
    match(a,b){(true,false)=>CpuPlatform::Max388,(false,true)=>CpuPlatform::Max395,_=>CpuPlatform::Unknown}
}
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub enum RamTier { G32,G64,G128,Unknown }
impl RamTier{
    pub fn suggested_prefill_limit(self)->u32{
        // Non-quality tuning only; actual allocation planner must still fit.
        match self{Self::G32=>2048,Self::G64=>4096,Self::G128=>8192,Self::Unknown=>1024}
    }
}
#[cfg(windows)]
pub fn sample_host_capacity()->Option<HostCapacity>{
    use windows_sys::Win32::System::ProcessStatus::{GetPerformanceInfo, PERFORMANCE_INFORMATION};
    unsafe {
        let mut p:PERFORMANCE_INFORMATION=std::mem::zeroed();
        let n=std::mem::size_of::<PERFORMANCE_INFORMATION>() as u32;
        p.cb=n;
        if GetPerformanceInfo(&mut p,n)==0 || p.PageSize==0{return None;}
        let bytes=|x:usize|u64::try_from(x).ok()?.checked_mul(u64::try_from(p.PageSize).ok()?);
        let h=HostCapacity{total_physical:bytes(p.PhysicalTotal)?,available_physical:bytes(p.PhysicalAvailable)?,
            commit_limit:bytes(p.CommitLimit)?,commit_charged:bytes(p.CommitTotal)?,source:HostSource::WindowsPerformanceInfo};
        h.valid().then_some(h)
    }
}
#[cfg(any(target_os="linux",test))]
pub fn parse_linux_host_capacity(text:&str)->Option<HostCapacity>{
    fn read(text:&str,key:&str)->Option<u64>{
        let mut lines=text.lines().filter_map(|x|{
            let (k,v)=x.split_once(':')?;
            (k==key).then_some(v)
        });
        let mut v=lines.next()?.split_whitespace();
        if lines.next().is_some(){return None;}
        let n=v.next()?.parse::<u64>().ok()?.checked_mul(1024)?;
        (v.next()==Some("kB") && v.next().is_none()).then_some(n)
    }
    let h=HostCapacity{total_physical:read(text,"MemTotal")?,available_physical:read(text,"MemAvailable")?,
        commit_limit:read(text,"CommitLimit")?,commit_charged:read(text,"Committed_AS")?,
        source:HostSource::LinuxProcMeminfo};
    h.valid().then_some(h)
}
#[cfg(target_os="linux")]
pub fn sample_host_capacity()->Option<HostCapacity>{
    parse_linux_host_capacity(&std::fs::read_to_string("/proc/meminfo").ok()?)
}
#[cfg(not(any(windows,target_os="linux")))]
pub fn sample_host_capacity()->Option<HostCapacity>{None}
/// Startup check deliberately does not call Linux Committed_AS an actual
/// Windows guarantee. Linux CPU fixtures retain a host-physical-only guard.
pub fn host_launch_reserve(h:Option<HostCapacity>,floor:u64)->bool{
    let floor=floor.max(HOST_FLOOR);
    h.filter(|h|h.valid()).is_some_and(|h|h.available_physical>floor &&
        (h.source!=HostSource::WindowsPerformanceInfo || h.commit_available().is_some_and(|v|v>floor)))
}

#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub enum Route { AmdUma, NvidiaDedicated, AmdNvidia }
impl Route{
    fn hip(self)->bool{self!=Self::NvidiaDedicated}
    fn cuda(self)->bool{self!=Self::AmdUma}
}
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub struct WorkerKey {pub epoch:u64,pub pid:u32,pub launch_nonce:[u8;16]}
impl WorkerKey{
    fn valid(self)->bool{self.epoch>0 && self.pid>0 && self.launch_nonce.iter().any(|b|*b!=0)}
}
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub enum NominalHardware { Windows, Other }
#[derive(Debug,Clone,PartialEq,Eq)]
pub struct DeviceId {
    pub vendor:u16,pub device:u16,pub subsystem:u32,
    /// Exact 8 bytes in canonical OS LUID order; zero is unavailable, not ID.
    pub luid:[u8;8],
    /// Native selected architecture, not display name, e.g. gfx1151 or sm_120.
    pub architecture:String,
    /// Native selected NVIDIA UUID; must match exact read-only NVML UUID.
    pub uuid:Option<[u8;16]>,
}
impl DeviceId{
    fn diskless_valid(&self,hip:bool)->bool{
        self.device!=0 && self.subsystem!=0 && self.luid.iter().any(|v|*v!=0) &&
        if hip {
            self.vendor==0x1002 && self.architecture.split(':').next()==Some("gfx1151") && self.uuid.is_none()
        } else {
            self.vendor==0x10de && self.architecture=="sm_120" &&
            self.uuid.is_some_and(|u|u.iter().any(|v|*v!=0))
        }
    }
}
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub enum EvidenceSource {
    WindowsOsPhysical,
    /// Exact runtime-selected HIP/CUDA endpoint from the owned worker.
    OwnedNativeAllocator,
    /// Exact worker process's DXGI local budget; not another process's budget.
    OwnedDxgiBudget,
    /// OS-only and external preflight are useful diagnostics, not allocation.
    OsVisibleDxgi, InstalledTier, Historical, Simulation,
}
#[derive(Debug,Clone)]
pub struct Timed<T>{
    pub value:T,pub at:Instant,pub source:EvidenceSource,
}
impl<T> Timed<T>{
    pub fn fresh(&self,now:Instant,age:Duration,source:EvidenceSource)->bool{
        self.source==source && now.checked_duration_since(self.at).is_some_and(|d|d<=age)
    }
}
#[derive(Debug,Clone)]
pub struct DeviceFree{
    pub worker:WorkerKey,pub device:DeviceId,pub free_bytes:u64,pub total_bytes:u64,
}
#[derive(Debug,Clone)]
pub struct DxgiBudget{
    pub worker:WorkerKey,pub luid:[u8;8],pub budget_bytes:u64,pub current_usage_bytes:u64,
}
#[derive(Debug,Clone)]
pub struct DeviceObservation{
    pub runtime:Timed<DeviceFree>,
    pub owned_dxgi_budget:Option<Timed<DxgiBudget>>,
    /// Independent OS LUID and PCI identity obtained at this observation.
    pub os_identity:Timed<DeviceId>,
    /// WDDM observed this exact owned PID on the same physical adapter.
    pub wddm_owned_pid:Option<Timed<(WorkerKey,[u8;8])>>,
}
#[derive(Debug,Clone)]
pub struct Snapshot{
    pub worker:WorkerKey,
    pub host:Timed<HostCapacity>,
    pub hip:Option<DeviceObservation>,
    pub cuda:Option<DeviceObservation>,
}
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub enum Fault { Missing,Stale,WrongWorker,WrongDevice,HardReserve,LaunchPlan,PageGeometry,Pressure }
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub struct Reserves{
    pub host_physical:u64,pub host_commit:u64,pub hip:u64,pub cuda_early:u64,
}
impl Default for Reserves{
    fn default()->Self{Self{host_physical:HOST_FLOOR,host_commit:HOST_FLOOR,hip:AMD_FLOOR,cuda_early:NVIDIA_EARLY}}
}
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub struct Headroom {pub physical:u64,pub commit:u64,pub hip:u64,pub cuda:u64}
fn strict_sub(raw:u64,minimum:u64)->Result<u64,Fault>{
    if raw<=minimum{Err(Fault::HardReserve)}else{Ok(raw-minimum)}
}
impl Snapshot{
    fn validate_device(d:&DeviceObservation,worker:WorkerKey,hip:bool,now:Instant)->Result<u64,Fault>{
        if d.runtime.value.worker!=worker {return Err(Fault::WrongWorker);}
        if !d.runtime.fresh(now,SAMPLE_AGE,EvidenceSource::OwnedNativeAllocator) ||
            !d.os_identity.fresh(now,SAMPLE_AGE,EvidenceSource::OsVisibleDxgi){return Err(Fault::Stale);}
        let r=&d.runtime.value;let o=&d.os_identity.value;
        if !r.device.diskless_valid(hip) || r.device.vendor!=o.vendor ||
            r.device.device!=o.device || r.device.subsystem!=o.subsystem ||
            r.device.luid!=o.luid || (!hip && r.device.uuid!=o.uuid)
            || r.total_bytes==0 || r.free_bytes>r.total_bytes {return Err(Fault::WrongDevice);}
        let w=d.wddm_owned_pid.as_ref().ok_or(Fault::Missing)?;
        // WDDM process/adapter evidence is its own observation, never a
        // license to substitute another process's DXGI budget or HIP free.
        if !w.fresh(now,SAMPLE_AGE,EvidenceSource::OsVisibleDxgi){return Err(Fault::Stale);}
        if w.value!=(worker,r.device.luid){return Err(Fault::WrongDevice);}
        let b=d.owned_dxgi_budget.as_ref().ok_or(Fault::Missing)?;
        if !b.fresh(now,SAMPLE_AGE,EvidenceSource::OwnedDxgiBudget){return Err(Fault::Stale);}
        if b.value.worker!=worker || b.value.luid!=r.device.luid{return Err(Fault::WrongDevice);}
        let budget=b.value.budget_bytes.saturating_sub(b.value.current_usage_bytes);
        if b.value.budget_bytes==0{return Err(Fault::Missing);}
        Ok(r.free_bytes.min(budget))
    }
    /// New allocations may be attempted after all exact endpoint evidence is
    /// recent. Actual Windows allocation still must be independently verified.
    pub fn headroom(&self,route:Route,reserves:Reserves,now:Instant)->Result<Headroom,Fault>{
        if !self.worker.valid(){return Err(Fault::WrongWorker);}
        if !self.host.fresh(now,SAMPLE_AGE,EvidenceSource::WindowsOsPhysical) ||
            self.host.value.source!=HostSource::WindowsPerformanceInfo || !self.host.value.valid(){return Err(Fault::Stale);}
        let physical=strict_sub(self.host.value.available_physical,reserves.host_physical.max(HOST_FLOOR))?;
        let commit=strict_sub(self.host.value.commit_available().ok_or(Fault::Missing)?,reserves.host_commit.max(HOST_FLOOR))?;
        let hip=if route.hip(){strict_sub(Self::validate_device(self.hip.as_ref().ok_or(Fault::Missing)?,self.worker,true,now)?,reserves.hip.max(AMD_FLOOR))?}else{0};
        let cuda=if route.cuda(){strict_sub(Self::validate_device(self.cuda.as_ref().ok_or(Fault::Missing)?,self.worker,false,now)?,reserves.cuda_early.max(NVIDIA_EARLY))?}else{0};
        Ok(Headroom{physical,commit,hip,cuda})
    }
}
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub struct Allocation {
    /// Exclusive non-GPU host physical bytes (includes CPU tensors, locked
    /// host copies, intermediates), not already-counted HIP pages.
    pub host_exclusive:u64,
    pub host_commit_exclusive:u64,
    /// HIP on UMA also consumes the host allowance: count it exactly once in
    /// the joint physical/commit constraint, and as device-local constraint.
    pub hip:u64,
    /// Actual dedicated CUDA allocations, host staging separately above.
    pub cuda:u64,
}
impl Allocation{
    fn add(self,r:Self)->Option<Self>{
        Some(Self{host_exclusive:self.host_exclusive.checked_add(r.host_exclusive)?,
            host_commit_exclusive:self.host_commit_exclusive.checked_add(r.host_commit_exclusive)?,
            hip:self.hip.checked_add(r.hip)?,cuda:self.cuda.checked_add(r.cuda)?})
    }
    fn mul(self,n:u64)->Option<Self>{
        Some(Self{host_exclusive:self.host_exclusive.checked_mul(n)?,
            host_commit_exclusive:self.host_commit_exclusive.checked_mul(n)?,
            hip:self.hip.checked_mul(n)?,cuda:self.cuda.checked_mul(n)?})
    }
    pub fn fits(self,r:Route,h:Headroom)->bool{
        if !r.hip()&&self.hip!=0 || !r.cuda()&&self.cuda!=0{return false;}
        // Conservative: charge HIP to both host physical and commit; never
        // add DXGI/OS/HIP headroom together or count host costs twice.
        self.host_exclusive.checked_add(self.hip).is_some_and(|x|x<=h.physical)
            && self.host_commit_exclusive.checked_add(self.hip).is_some_and(|x|x<=h.commit)
            && self.hip<=h.hip && self.cuda<=h.cuda
    }
}
#[derive(Debug,Clone,PartialEq,Eq)]
pub struct PlanKey{
    pub executable:[u8;32],pub model:[u8;32],
    /// Digest of all non-shape parameters, including exact format, KV precision,
    /// drafter, vision, runtime and sidecars. Shape is separately exact.
    pub effective_launch:[u8;32],
    pub devices:[u8;32],pub route:Route,
}
impl PlanKey{
    fn valid(&self)->bool{[self.executable,self.model,self.effective_launch,self.devices].iter().all(|v|v.iter().any(|b|*b!=0))}
}
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub struct Shape{pub context:u32,pub slots:u8,pub prefill:u32}
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub struct NativeCapabilities {
    /// Backend response, not a requested slot cap. R6 INFO only supports 8;
    /// future versioned receipts can explicitly report up to16.
    pub max_context:u32,pub max_slots:u8,pub max_prefill:u32,pub page_tokens:u32,
    pub native_page_capacity_known:bool,
}
#[derive(Debug,Clone)]
pub struct PeakPlan{
    pub key:PlanKey,pub shape:Shape,
    /// Complete native allocator plan matched to exact shape/launch.
    pub native_coverage_complete:bool,
    pub fixed:Allocation,pub per_slot:Allocation,pub per_page:Allocation,
    /// Number of physical pool pages actually planned by backend, not
    /// context*slots automatically. Separate guard/scratch already in fixed.
    pub physical_pages:u64,
}
impl PeakPlan{
    pub fn total(&self,cap:NativeCapabilities)->Option<Allocation>{
        if !self.native_coverage_complete || !self.key.valid() || !cap.native_page_capacity_known
            || cap.page_tokens==0 || cap.max_slots==0 || cap.max_slots>16
            || self.shape.context==0 || self.shape.slots==0 || self.shape.prefill==0
            || self.shape.context>cap.max_context || self.shape.slots>cap.max_slots
            || self.shape.prefill>cap.max_prefill || self.shape.prefill>self.shape.context{return None;}
        let per_sequence=u64::from(self.shape.context).div_ceil(u64::from(cap.page_tokens));
        // For guaranteed full-window concurrent operation request all
        // slots' pages. Shared-pool oversubscription is a different mode.
        if self.physical_pages<per_sequence.checked_mul(u64::from(self.shape.slots))?{return None;}
        if self.per_page.host_exclusive==0 && self.per_page.hip==0 && self.per_page.cuda==0{return None;}
        let result=self.fixed.add(self.per_slot.mul(u64::from(self.shape.slots))?)?.add(self.per_page.mul(self.physical_pages)?)?;
        if self.key.route.hip()&&result.hip==0 || self.key.route.cuda()&&result.cuda==0{return None;}
        Some(result)
    }
}
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub enum PlanDecision{Attempt(Shape),Refused(Fault)}
/// Only explicitly allowed lower context/parallel choices may be considered.
/// Precision, model, drafter, format, route and exact launch digest never
/// change implicitly. Each candidate still needs its own complete native plan.
pub fn recommend(key:&PlanKey,requested:Shape,candidates:&[PeakPlan],cap:NativeCapabilities,head:Headroom,allow_smaller:bool)->PlanDecision{
    if !key.valid(){return PlanDecision::Refused(Fault::LaunchPlan);}
    let mut best=None;
    for p in candidates{
        if &p.key!=key || p.shape.context>requested.context || p.shape.slots>requested.slots
            || p.shape.prefill>requested.prefill || (!allow_smaller&&p.shape!=requested) {continue;}
        let Some(total)=p.total(cap)else{continue};
        if !total.fits(key.route,head){continue;}
        // Deterministic preference: preserve the requested context first,
        // then concurrency, then chunk. User sees effective shape explicitly.
        let rank=(p.shape.context,p.shape.slots,p.shape.prefill);
        if best.is_none_or(|(old,_)|rank>old){best=Some((rank,p.shape))}
    }
    best.map_or(PlanDecision::Refused(Fault::LaunchPlan),|(_,shape)|PlanDecision::Attempt(shape))
}

#[derive(Debug,Clone,PartialEq,Eq)]
pub struct SlotPages{pub slot:u32,pub busy:bool,pub mapped:u64,pub shared:u64,pub exclusive:u64,pub reserved:u64}
#[derive(Debug,Clone,PartialEq,Eq)]
pub struct PageSnapshot{
    pub worker:WorkerKey,pub source_ms:u64,pub page_tokens:u32,pub slots_count:u8,pub slot_ctx:u32,
    pub pool:u64,pub used:u64,pub free:u64,pub active:u64,pub idle:u64,pub checkpoint_only:u64,
    pub shared:u64,pub pinned:u64,pub reserved:u64,pub slots:Vec<SlotPages>
}
impl PageSnapshot{
    pub fn validate(&self)->bool{
        if !self.worker.valid() || self.source_ms==0 || self.page_tokens!=256 || self.slots_count==0 ||
            self.slots_count>16 || self.slot_ctx==0 || self.pool==0 || self.slots.len()!=usize::from(self.slots_count) ||
            self.used.checked_add(self.free)!=Some(self.pool) ||
            self.active.checked_add(self.idle).and_then(|x|x.checked_add(self.checkpoint_only))!=Some(self.used)
            || self.shared>self.used || self.pinned>self.used || self.checkpoint_only>self.pinned
            || self.pool>i32::MAX as u64/u64::from(self.page_tokens){return false;}
        let max=u64::from(self.slot_ctx).div_ceil(u64::from(self.page_tokens));
        let mut mask=0u32;let(mut res,mut mapped_sum)=(0u64,0u64);
        for s in &self.slots{
            if s.slot>=u32::from(self.slots_count) || mask&(1<<s.slot)!=0 || s.mapped>max ||
                s.mapped>self.pool || s.exclusive.checked_add(s.shared)!=Some(s.mapped) ||
                s.shared>self.shared || (!s.busy&&s.reserved!=0) || s.reserved>max{return false;}
            mask|=1<<s.slot;
            let Some(v)=mapped_sum.checked_add(s.mapped)else{return false};mapped_sum=v;
            if s.busy{let Some(v)=res.checked_add(s.reserved.max(s.mapped))else{return false};res=v;}
        }
        // Mapped counts may legitimately exceed used due shared pages; the
        // native global reserved count is defined as sum(max(reserved,mapped)).
        res==self.reserved && self.active.checked_add(self.idle).is_some_and(|u|u<=mapped_sum)
    }
    fn outstanding(&self)->Option<u64>{
        if !self.validate(){return None;}
        self.slots.iter().filter(|s|s.busy).try_fold(0u64,|acc,s|
            // Treat every shared mapped page as potential COW before final
            // decode. Never assume cached idle/checkpoint pages evictable.
            acc.checked_add(s.reserved.max(s.mapped).checked_sub(s.exclusive)?))
    }
}
/// Caller holds the capacity/admission mutex across validate+reservation.
/// Entries are held until terminal native receipt or request abort with
/// verified cleanup. Conservatively double-count pending and native active
/// until terminal receipt, rather than allowing two stale snapshots to admit
/// the same pages. This may reduce throughput: not a benchmark claim.
#[derive(Debug)]
pub struct PageLedger{worker:WorkerKey,pending:BTreeMap<String,u64>}
impl PageLedger{
    pub fn new(worker:WorkerKey)->Option<Self>{worker.valid().then_some(Self{worker,pending:BTreeMap::new()})}
    pub fn try_reserve(&mut self,worker:WorkerKey,kv:&Timed<PageSnapshot>,now:Instant,id:&str,prompt:u32,max_new:u32)->Result<u64,Fault>{
        if worker!=self.worker || kv.value.worker!=worker{return Err(Fault::WrongWorker);}
        if !kv.fresh(now,KV_SAMPLE_AGE,EvidenceSource::OwnedNativeAllocator){return Err(Fault::Stale);}
        let k=&kv.value;
        if !k.validate() || id.is_empty() || id.len()>256 || self.pending.contains_key(id) || prompt==0 || max_new==0{return Err(Fault::PageGeometry);}
        let full=prompt.checked_add(max_new).filter(|n|*n<=k.slot_ctx).ok_or(Fault::PageGeometry)?;
        let need=u64::from(full).div_ceil(u64::from(k.page_tokens));
        let pending=self.pending.values().try_fold(0u64,|a,p|a.checked_add(*p)).ok_or(Fault::PageGeometry)?;
        let reserved=k.outstanding().ok_or(Fault::PageGeometry)?.checked_add(pending).ok_or(Fault::PageGeometry)?;
        let busy=k.slots.iter().filter(|s|s.busy).count();
        // Do not depend on pending IDs matching native numeric req_id.
        if busy.checked_add(self.pending.len()).is_none_or(|n|n>=usize::from(k.slots_count)) ||
            reserved.checked_add(need).is_none_or(|n|n>k.free){return Err(Fault::Pressure);}
        self.pending.insert(id.to_owned(),need);
        Ok(need)
    }
    pub fn release_terminal(&mut self,worker:WorkerKey,id:&str,terminal_verified:bool)->bool{
        worker==self.worker && terminal_verified && self.pending.remove(id).is_some()
    }
    pub fn pending_pages(&self)->u64{self.pending.values().copied().sum()}
}
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub enum PressureDecision{Continue,HoldAdmissions,StopOwned}
#[derive(Debug)]
pub struct PressureGate{key:WorkerKey,hold:bool,sticky_stop:bool,recovered:u8,last:Option<Instant>}
impl PressureGate{
    pub fn new(key:WorkerKey)->Self{Self{key,hold:true,sticky_stop:false,recovered:0,last:None}}
    /// Apply one actual source-stamped runtime snapshot without synthesizing
    /// a successful observation. Hardware event/AC/owned-cleanup faults are
    /// independently supplied by the existing root guard. Missing samples or
    /// a receding DXGI budget hold new requests; a real native hard-floor
    /// breach or exact host reserve breach stops only this owned generation.
    pub fn observe_snapshot(&mut self,s:&Snapshot,route:Route,reserves:Reserves,now:Instant,physical_fault:bool)->PressureDecision{
        if s.worker!=self.key{return PressureDecision::HoldAdmissions;}
        if physical_fault{return self.observe(s.worker,now,true,true,false,false);}
        let host_fresh=s.host.fresh(now,SAMPLE_AGE,EvidenceSource::WindowsOsPhysical) &&
            s.host.value.source==HostSource::WindowsPerformanceInfo && s.host.value.valid();
        let host_hard=host_fresh && (s.host.value.available_physical<reserves.host_physical.max(HOST_FLOOR) ||
            s.host.value.commit_available().is_some_and(|x|x<reserves.host_commit.max(HOST_FLOOR)));
        let hard_native=|d:Option<&DeviceObservation>,hip:bool,minimum:u64|{
            d.is_some_and(|x|{
                let r=&x.runtime.value;
                // Require matching exact device identity and fresh owned
                // WDDM proof; a missing DXGI budget does not invalidate a
                // separately confirmed native allocator hard-floor reading.
                x.runtime.fresh(now,SAMPLE_AGE,EvidenceSource::OwnedNativeAllocator) &&
                x.os_identity.fresh(now,SAMPLE_AGE,EvidenceSource::OsVisibleDxgi) &&
                r.worker==s.worker && r.device.diskless_valid(hip) &&
                r.device.vendor==x.os_identity.value.vendor && r.device.device==x.os_identity.value.device &&
                r.device.subsystem==x.os_identity.value.subsystem && r.device.luid==x.os_identity.value.luid &&
                (hip || r.device.uuid==x.os_identity.value.uuid) &&
                x.wddm_owned_pid.as_ref().is_some_and(|o|o.fresh(now,SAMPLE_AGE,EvidenceSource::OsVisibleDxgi) &&
                    o.value==(s.worker,r.device.luid)) &&
                r.total_bytes>0 && r.free_bytes<=r.total_bytes && r.free_bytes<minimum
            })
        };
        let hard=host_hard || (route.hip()&&hard_native(s.hip.as_ref(),true,reserves.hip.max(AMD_FLOOR))) ||
            (route.cuda()&&hard_native(s.cuda.as_ref(),false,NVIDIA_HARD));
        if hard{return self.observe(s.worker,now,true,false,true,false);}
        let ready=s.headroom(route,reserves,now).is_ok();
        self.observe(s.worker,now,ready,false,false,!ready)
    }
    pub fn observe(&mut self,key:WorkerKey,now:Instant,fresh:bool,known_hard_fault:bool,hard_floor_breached:bool,early_pressure:bool)->PressureDecision{
        // Stale result for old generation cannot stop or reopen new generation.
        if key!=self.key || !key.valid(){return PressureDecision::HoldAdmissions;}
        if self.sticky_stop{return PressureDecision::StopOwned;}
        if known_hard_fault || (fresh&&hard_floor_breached){
            self.sticky_stop=true;self.hold=true;return PressureDecision::StopOwned;
        }
        let newer=self.last.is_none_or(|p|now>p);
        if !fresh || !newer || early_pressure {
            self.hold=true;self.recovered=0;return PressureDecision::HoldAdmissions;
        }
        self.last=Some(now);
        if self.hold {
            self.recovered=self.recovered.saturating_add(1);
            if self.recovered<2{return PressureDecision::HoldAdmissions;}
            self.hold=false;
        }
        PressureDecision::Continue
    }
}

#[cfg(test)]
mod tests{
    use super::*;
    fn key()->WorkerKey{WorkerKey{epoch:1,pid:123,launch_nonce:[1;16]}}
    fn timed<T>(value:T,at:Instant,source:EvidenceSource)->Timed<T>{Timed{value,at,source}}
    fn host(n:u64,avail:u64,commit:u64)->HostCapacity{
        HostCapacity{total_physical:n*GIB,available_physical:avail*GIB,commit_limit:n*2*GIB,
            commit_charged:(n*2-commit)*GIB,source:HostSource::WindowsPerformanceInfo}
    }
    fn device(hip:bool,owner:WorkerKey,now:Instant,free:u64)->DeviceObservation{
        let d=if hip{DeviceId{vendor:0x1002,device:0x1586,subsystem:0x01241002,luid:[1;8],architecture:"gfx1151:xnack-".into(),uuid:None}}
            else{DeviceId{vendor:0x10de,device:0x2f18,subsystem:0x228b1043,luid:[2;8],architecture:"sm_120".into(),uuid:Some([3;16])}};
        DeviceObservation{
            runtime:timed(DeviceFree{worker:owner,device:d.clone(),free_bytes:free,total_bytes:free.max(16*GIB)},now,EvidenceSource::OwnedNativeAllocator),
            owned_dxgi_budget:Some(timed(DxgiBudget{worker:owner,luid:d.luid,budget_bytes:free,current_usage_bytes:0},now,EvidenceSource::OwnedDxgiBudget)),
            os_identity:timed(d.clone(),now,EvidenceSource::OsVisibleDxgi),
            wddm_owned_pid:Some(timed((owner,d.luid),now,EvidenceSource::OsVisibleDxgi))}
    }
    fn snap(now:Instant,total:u64,avail:u64,commit:u64)->Snapshot{
        Snapshot{worker:key(),host:timed(host(total,avail,commit),now,EvidenceSource::WindowsOsPhysical),
            hip:Some(device(true,key(),now,avail*GIB)),
            cuda:Some(device(false,key(),now,12*GIB))}
    }
    fn alloc(a:u64,b:u64,c:u64)->Allocation{Allocation{host_exclusive:a,host_commit_exclusive:a,hip:b,cuda:c}}
    fn plan_key(route:Route)->PlanKey{
        PlanKey{executable:[1;32],model:[2;32],effective_launch:[3;32],devices:[4;32],route}
    }
    fn caps(slots:u8)->NativeCapabilities{NativeCapabilities{max_context:1048576,max_slots:slots,max_prefill:8192,page_tokens:256,native_page_capacity_known:true}}
    fn plan(k:PlanKey,s:Shape)->PeakPlan{
        PeakPlan{key:k,shape:s,native_coverage_complete:true,fixed:alloc(4*GIB,12*GIB,0),
            per_slot:alloc(64*MIB,128*MIB,0),per_page:alloc(0,4*MIB,0),
            physical_pages:u64::from(s.context).div_ceil(256)*u64::from(s.slots)}
    }
    #[test]fn exact_platform_tokens_and_no_simulated_tier_authority(){
        assert_eq!(classify_platform("AMD Ryzen AI Max 388"),CpuPlatform::Max388);
        assert_eq!(classify_platform("AMD Ryzen AI Max+ 395 w/ Radeon 8060S"),CpuPlatform::Max395);
        assert_eq!(classify_platform("AMD Ryzen AI Max 3955"),CpuPlatform::Unknown);
        assert_eq!(classify_platform("Intel 395 AMD Radeon GPU"),CpuPlatform::Unknown);
        assert_eq!(classify_platform("AMD Ryzen AI Max 388 / 395"),CpuPlatform::Unknown);
        assert_eq!(host(32,15,15).nominal_tier(),RamTier::G32);
        assert_eq!(host(64,10,10).nominal_tier(),RamTier::G64);
        assert_eq!(host(128,5,5).nominal_tier(),RamTier::G128);
        assert!(host_launch_reserve(Some(host(128,5,5)),HOST_FLOOR));
        assert!(!host_launch_reserve(Some(host(128,100,1)),HOST_FLOOR));
        assert!(sample_host_capacity().is_some()); // actual Linux OS read, no simulated result
    }
    #[test]fn strict_linux_parser_and_overcommit_advisory(){
        let h=parse_linux_host_capacity("MemTotal: 8000000 kB\nMemAvailable: 5000000 kB\nCommitLimit: 10000000 kB\nCommitted_AS: 20000000 kB").unwrap();
        assert_eq!(h.total_physical,8000000*1024);
        assert_eq!(h.commit_available(),Some(0));
        assert_eq!(h.conservative_available(),Some(0));
        for x in ["", "MemTotal: 1 MB\nMemAvailable: 1 kB\nCommitLimit: 1 kB\nCommitted_AS: 1 kB",
            "MemTotal: 1 kB\nMemAvailable: 2 kB\nCommitLimit: 1 kB\nCommitted_AS: 1 kB",
            "MemTotal: 1 kB\nMemTotal: 1 kB\nMemAvailable: 1 kB\nCommitLimit: 1 kB\nCommitted_AS: 1 kB",
            "MemTotal: 18446744073709551615 kB\nMemAvailable: 1 kB\nCommitLimit: 1 kB\nCommitted_AS: 1 kB"]{
            assert!(parse_linux_host_capacity(x).is_none());
        }
    }
    #[test]fn process_local_dxgi_is_never_an_external_hip_capacity(){
        let now=Instant::now();let mut s=snap(now,128,100,100);
        s.hip.as_mut().unwrap().owned_dxgi_budget.as_mut().unwrap().source=EvidenceSource::OsVisibleDxgi;
        assert_eq!(s.headroom(Route::AmdUma,Reserves::default(),now),Err(Fault::Stale));
        s.hip.as_mut().unwrap().owned_dxgi_budget.as_mut().unwrap().source=EvidenceSource::OwnedDxgiBudget;
        s.hip.as_mut().unwrap().owned_dxgi_budget.as_mut().unwrap().value.worker.pid=999;
        assert_eq!(s.headroom(Route::AmdUma,Reserves::default(),now),Err(Fault::WrongDevice));
    }
    #[test]fn all_identity_and_freshness_fail_closed(){
        let now=Instant::now();let base=snap(now,64,50,50);
        assert!(base.headroom(Route::AmdUma,Reserves::default(),now).is_ok());
        let mut cases=Vec::new();let mut s=base.clone();s.worker.launch_nonce=[0;16];cases.push((s,Fault::WrongWorker));
        let mut s=base.clone();s.host.source=EvidenceSource::Simulation;cases.push((s,Fault::Stale));
        let mut s=base.clone();s.host.at=now-Duration::from_secs(9);cases.push((s,Fault::Stale));
        let mut s=base.clone();s.host.at=now+Duration::from_secs(1);cases.push((s,Fault::Stale));
        let mut s=base.clone();s.hip.as_mut().unwrap().runtime.value.worker.epoch+=1;cases.push((s,Fault::WrongWorker));
        let mut s=base.clone();s.hip.as_mut().unwrap().runtime.value.device.architecture="gfx1150".into();cases.push((s,Fault::WrongDevice));
        let mut s=base.clone();s.hip.as_mut().unwrap().os_identity.value.luid=[9;8];cases.push((s,Fault::WrongDevice));
        let mut s=base.clone();s.hip.as_mut().unwrap().wddm_owned_pid=None;cases.push((s,Fault::Missing));
        let mut s=base.clone();s.hip.as_mut().unwrap().owned_dxgi_budget=None;cases.push((s,Fault::Missing));
        let mut s=base.clone();s.hip.as_mut().unwrap().runtime.value.free_bytes=u64::MAX;cases.push((s,Fault::WrongDevice));
        for(s,expected)in cases{assert_eq!(s.headroom(Route::AmdUma,Reserves::default(),now),Err(expected))}
    }
    #[test]fn uma_total_and_commit_are_not_independent_available_pools(){
        let head=Headroom{physical:30*GIB,commit:20*GIB,hip:28*GIB,cuda:0};
        assert!(!alloc(8*GIB,24*GIB,0).fits(Route::AmdUma,head)); // independent tests would both pass physical
        assert!(!alloc(8*GIB,16*GIB,0).fits(Route::AmdUma,head)); // physical fits, commit doesn't
        assert!(alloc(4*GIB,16*GIB,0).fits(Route::AmdUma,head));
        assert!(!alloc(u64::MAX,1,0).fits(Route::AmdUma,head));
    }
    #[test]fn early_and_hard_reserves_never_lowered(){
        let now=Instant::now();let mut s=snap(now,64,50,50);
        let zero=Reserves{host_physical:0,host_commit:0,hip:0,cuda_early:0};
        s.cuda=Some(device(false,key(),now,1536*MIB));
        assert_eq!(s.headroom(Route::NvidiaDedicated,zero,now),Err(Fault::HardReserve));
        assert!(s.headroom(Route::AmdUma,zero,now).is_ok()); // unrelated Nvidia no gate
        let mut s=s; s.hip=Some(device(true,key(),now,1024*MIB));
        assert_eq!(s.headroom(Route::AmdUma,zero,now),Err(Fault::HardReserve));
    }
    #[test]fn selected_cuda_uuid_and_two_device_evidence_required(){
        let now=Instant::now();let mut s=snap(now,128,80,80);
        assert!(s.headroom(Route::AmdNvidia,Reserves::default(),now).is_ok());
        s.cuda.as_mut().unwrap().os_identity.value.uuid=Some([9;16]);
        assert_eq!(s.headroom(Route::AmdNvidia,Reserves::default(),now),Err(Fault::WrongDevice));
        s.cuda=None;
        assert_eq!(s.headroom(Route::AmdNvidia,Reserves::default(),now),Err(Fault::Missing));
        assert!(s.headroom(Route::AmdUma,Reserves::default(),now).is_ok());
    }
    #[test]fn exact_shape_peak_and_opt_in_fallback_with_no_model_change(){
        let k=plan_key(Route::AmdUma);
        let requested=Shape{context:32768,slots:8,prefill:4096};
        let smaller=Shape{context:8192,slots:2,prefill:2048};
        // Requested bytes ~21.5GiB joint; smaller ~16.6GiB.
        let head=Headroom{physical:20*GIB,commit:20*GIB,hip:20*GIB,cuda:0};
        let p=plan(k.clone(),requested);let p2=plan(k.clone(),smaller);
        assert!(p.total(caps(8)).is_some());
        assert_eq!(recommend(&k,requested,&[p.clone(),p2.clone()],caps(8),head,false),PlanDecision::Refused(Fault::LaunchPlan));
        assert_eq!(recommend(&k,requested,&[p,p2.clone()],caps(8),head,true),PlanDecision::Attempt(smaller));
        let mut p2=p2;p2.key.model=[9;32];
        assert_eq!(recommend(&k,requested,&[p2],caps(8),head,true),PlanDecision::Refused(Fault::LaunchPlan));
    }
    #[test]fn no_incomplete_peak_or_16_slot_inference_from_8(){
        let k=plan_key(Route::AmdUma);
        let s=Shape{context:4096,slots:16,prefill:4096};
        let mut p=plan(k,s);
        assert!(p.total(caps(8)).is_none());
        assert!(p.total(caps(16)).is_some()); // synthetic prospective receipt ONLY
        p.physical_pages-=1; assert!(p.total(caps(16)).is_none());p.physical_pages+=1;
        p.native_coverage_complete=false;assert!(p.total(caps(16)).is_none());p.native_coverage_complete=true;
        p.per_page.hip=u64::MAX;assert!(p.total(caps(16)).is_none());
    }
    #[test]fn synthetic_388_395_32_64_128_matrix_never_hardware_acceptance(){
        let now=Instant::now();let r=Reserves::default();let mut checked=0;
        for _cpu in[CpuPlatform::Max388,CpuPlatform::Max395]{
            for ram in[32,64,128]{
                for route in[Route::AmdUma,Route::AmdNvidia,Route::NvidiaDedicated]{
                    for avail in[1,ram/2,ram-2]{
                        let mut s=snap(now,ram,avail,avail);
                        s.host.source=EvidenceSource::Simulation;
                        assert!(s.headroom(route,r,now).is_err());checked+=1;
                    }
                }
            }
        }
        assert_eq!(checked,54);
    }
    #[test]fn synthetic_full_capacity_matrix_uses_independent_wide_integer_oracle(){
        // All labels/bytes below are synthetic: no real 388/32G/RTX variant
        // acceptance. Names deliberately do not map to a presumed VRAM size.
        let now=Instant::now();let mut rows=0u64;let mut attempt=0u64;
        let contexts=[1024,4096,16384,22000,32768,65536,131072,262144,512000,768000,1000000];
        // GGUF AMD, HGN AMD, .basalt CUDA, GGUF split, EXL3, safetensors, native params
        let formats=[(Route::AmdUma,true),(Route::AmdUma,true),(Route::NvidiaDedicated,true),
            (Route::AmdNvidia,true),(Route::AmdUma,false),(Route::AmdUma,false),(Route::AmdNvidia,false)];
        for _cpu in [CpuPlatform::Max388,CpuPlatform::Max395]{
            for ram in [32u64,64,128]{
                for gpu in 0u8..9{ // none, seven named 50-series models, other
                    for free_nv in [0,1536*MIB,4*GIB,12*GIB,24*GIB]{
                        for avail in [ram/3,ram-6]{
                            let mut s=snap(now,ram,avail,avail);
                            s.cuda=(gpu!=0).then(||device(false,key(),now,free_nv));
                            for (format,(route,implemented)) in formats.into_iter().enumerate(){
                                let head=s.headroom(route,Reserves::default(),now);
                                for context in contexts{
                                    for slots in [1u8,2,4,8,16]{
                                        for draft in 0u8..4{
                                            rows+=1;
                                            let s=Shape{context,slots,prefill:context.min(4096)};
                                            let mut k=plan_key(route);
                                            k.model=[format as u8+1;32];k.devices=[gpu+1;32];k.effective_launch=[draft+1;32];
                                            let cost=|host,hip,cuda|Allocation{host_exclusive:host,host_commit_exclusive:host,hip,cuda};
                                            // Small synthetic exact allocator plan; not estimates of any publisher model.
                                            let fixed=cost(3*GIB,if route.hip(){(12+u64::from(draft))*GIB}else{0},
                                                if route.cuda(){(5+u64::from(draft))*GIB}else{0});
                                            let per_slot=cost(32*MIB,if route.hip(){64*MIB}else{0},if route.cuda(){64*MIB}else{0});
                                            let per_page=cost(0,if route.hip(){2*MIB}else{0},if route.cuda(){MIB}else{0});
                                            let pages=(u64::from(context)+255)/256*u64::from(slots);
                                            let p=PeakPlan{key:k.clone(),shape:s,native_coverage_complete:implemented,
                                                fixed,per_slot,per_page,physical_pages:pages};
                                            if let Ok(h)=head{
                                                // Independent u128 oracle for full simultaneous-window demand.
                                                let expand=|a:u64,b:u64,c:u64|u128::from(a)+u128::from(b)*u128::from(slots)+u128::from(c)*u128::from(pages);
                                                let host=expand(fixed.host_exclusive,per_slot.host_exclusive,per_page.host_exclusive);
                                                let hip=expand(fixed.hip,per_slot.hip,per_page.hip);
                                                let cuda=expand(fixed.cuda,per_slot.cuda,per_page.cuda);
                                                let ok=implemented&&slots<=8&&host+hip<=u128::from(h.physical)&&host+hip<=u128::from(h.commit)
                                                    && hip<=u128::from(h.hip)&&cuda<=u128::from(h.cuda);
                                                let result=recommend(&k,s,&[p],caps(8),h,false);
                                                assert_eq!(result==PlanDecision::Attempt(s),ok,"fixture {ram}/{gpu}/{free_nv}/{format}/{context}/{slots}/{draft}");
                                                attempt+=u64::from(ok);
                                            }else{
                                                // Independent source floor checks; absence of selected GPU
                                                // or confirmed below reserve never becomes allocation Try.
                                                assert!(route.cuda() && (gpu==0||free_nv<=NVIDIA_EARLY)
                                                    || avail*GIB<=HOST_FLOOR
                                                    || (route.hip()&&avail*GIB<=AMD_FLOOR));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(rows,2*3*9*5*2*7*11*5*4);
        assert!(attempt>0&&attempt<rows);
        println!("synthetic full matrix rows={rows} within_exact_synthetic_budget_only={attempt} refused_or_unknown={}",rows-attempt);
    }

    fn pages()->PageSnapshot{
        PageSnapshot{worker:key(),source_ms:1,page_tokens:256,slots_count:4,slot_ctx:4096,
            pool:64,used:12,free:52,active:8,idle:4,checkpoint_only:0,shared:4,pinned:0,reserved:12,
            slots:vec![SlotPages{slot:0,busy:true,mapped:8,shared:4,exclusive:4,reserved:12},
                SlotPages{slot:1,busy:false,mapped:4,shared:0,exclusive:4,reserved:0},
                SlotPages{slot:2,busy:false,mapped:0,shared:0,exclusive:0,reserved:0},
                SlotPages{slot:3,busy:false,mapped:0,shared:0,exclusive:0,reserved:0}]}
    }
    #[test]fn page_admission_counts_cow_outstanding_and_pending_ownership(){
        let now=Instant::now();let kv=timed(pages(),now,EvidenceSource::OwnedNativeAllocator);
        let mut l=PageLedger::new(key()).unwrap();
        assert_eq!(kv.value.outstanding(),Some(8)); // 12 target - 4 private pages
        assert_eq!(l.try_reserve(key(),&kv,now,"a",3072,1024),Ok(16));
        assert_eq!(l.try_reserve(key(),&kv,now,"b",3072,1024),Ok(16));
        assert_eq!(l.pending_pages(),32);
        assert_eq!(l.try_reserve(key(),&kv,now,"c",3072,1024),Err(Fault::Pressure)); // would exceed free pages
        assert!(!l.release_terminal(key(),"a",false));
        assert!(!l.release_terminal(WorkerKey{epoch:2,..key()},"a",true));
        assert!(l.release_terminal(key(),"a",true));
        assert!(!l.release_terminal(key(),"a",true));
        assert_eq!(l.try_reserve(key(),&kv,now,"c",3072,1024),Ok(16));
    }
    #[test]fn impossible_page_geometry_and_stale_or_duplicate_request_reject(){
        let now=Instant::now();let mut b=pages();b.free+=1;assert!(!b.validate());
        let mut b=pages();b.slots[1].slot=0;assert!(!b.validate());
        let mut b=pages();b.slots[1].reserved=1;assert!(!b.validate());
        let mut b=pages();b.shared=1;assert!(!b.validate());
        let kv=timed(pages(),now,EvidenceSource::OwnedNativeAllocator);
        let mut l=PageLedger::new(key()).unwrap();
        assert_eq!(l.try_reserve(key(),&kv,now+Duration::from_secs(3),"s",256,256),Err(Fault::Stale));
        assert_eq!(l.try_reserve(key(),&kv,now,"s",u32::MAX,2),Err(Fault::PageGeometry));
        assert_eq!(l.try_reserve(key(),&kv,now,"s",4096,1),Err(Fault::PageGeometry)); // no silent truncation
        assert_eq!(l.try_reserve(key(),&kv,now,"s",256,256),Ok(2));
        assert_eq!(l.try_reserve(key(),&kv,now,"s",256,256),Err(Fault::PageGeometry));
    }
    #[test]fn pressure_from_exact_source_stamps_not_a_boolean_capacity_guess(){
        let now=Instant::now();
        let mut p=PressureGate::new(key());
        let s=snap(now,128,80,80);
        assert_eq!(p.observe_snapshot(&s,Route::AmdUma,Reserves::default(),now,false),PressureDecision::HoldAdmissions);
        let next=now+Duration::from_secs(1);let s=snap(next,128,80,80);
        assert_eq!(p.observe_snapshot(&s,Route::AmdUma,Reserves::default(),next,false),PressureDecision::Continue);
        let later=next+Duration::from_secs(1);let mut s=snap(later,128,80,80);
        s.hip.as_mut().unwrap().owned_dxgi_budget=None; // absent secondary sample
        assert_eq!(p.observe_snapshot(&s,Route::AmdUma,Reserves::default(),later,false),PressureDecision::HoldAdmissions);
        let later=later+Duration::from_secs(1);let mut s=snap(later,128,80,80);
        s.cuda=Some(device(false,key(),later,512*MIB));
        assert_eq!(p.observe_snapshot(&s,Route::AmdUma,Reserves::default(),later,false),PressureDecision::HoldAdmissions);
        let later=later+Duration::from_secs(1);let mut s=snap(later,128,80,80);
        s.cuda=Some(device(false,key(),later,512*MIB));
        assert_eq!(p.observe_snapshot(&s,Route::AmdUma,Reserves::default(),later,false),PressureDecision::Continue);
        assert_eq!(p.observe_snapshot(&s,Route::AmdNvidia,Reserves::default(),later,false),PressureDecision::StopOwned);
    }
    #[test]fn transient_pressure_holds_not_kills_confirmed_fault_is_sticky(){
        let now=Instant::now();let mut p=PressureGate::new(key());
        assert_eq!(p.observe(key(),now,true,false,false,false),PressureDecision::HoldAdmissions);
        assert_eq!(p.observe(key(),now+Duration::from_secs(1),true,false,false,false),PressureDecision::Continue);
        assert_eq!(p.observe(key(),now+Duration::from_secs(2),false,false,true,false),PressureDecision::HoldAdmissions); // invalid sample cannot prove floor
        assert_eq!(p.observe(key(),now+Duration::from_secs(3),true,false,false,false),PressureDecision::HoldAdmissions);
        assert_eq!(p.observe(key(),now+Duration::from_secs(4),true,false,false,false),PressureDecision::Continue);
        assert_eq!(p.observe(WorkerKey{epoch:9,..key()},now,true,true,true,true),PressureDecision::HoldAdmissions); // old epoch cannot kill
        assert_eq!(p.observe(key(),now+Duration::from_secs(5),true,false,true,false),PressureDecision::StopOwned);
        assert_eq!(p.observe(key(),now+Duration::from_secs(6),true,false,false,false),PressureDecision::StopOwned);
    }
}
