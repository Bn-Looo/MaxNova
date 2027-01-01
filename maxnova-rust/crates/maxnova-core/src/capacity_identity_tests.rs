use super::*;
use crate::capacity_admission::{Snapshot,HostCapacity,HostSource,Route,Reserves,GIB,MIB,Fault,Headroom};
use crate::capacity_wire::parse_native_postload;
const U:&str="GPU-a1234567-abcd-cdef-1234-0123456789ab";
const V:&str="GPU-b1234567-abcd-cdef-1234-0123456789ab";
const L:[u8;8]=[0x41,0x23,0x01,0,0,0,0,0];
const H:[u8;8]=[8,6,1,0,0,0,0,0];
fn worker()->WorkerKey{WorkerKey{epoch:9,pid:2345,launch_nonce:[0x77;16]}}
fn line(name:&str,u:&str,b:&str,cc:&str,model:&str)->String{
    format!("{name}, {u}, {b}, 0x301010DE, 0x12021043, {cc}, {model}")
}
fn inventory()->Vec<NvidiaIdentity>{parse_nvidia_inventory(&line("GPU label",U,"00000000:03:00.0","12.0","WDDM")).unwrap()}
fn cuda_wire(w:WorkerKey)->String{
    format!("CAPACITY V2 CUDA POSTLOAD {} {} {} {} 00000000:03:00.0 {} 1 sm_120 13020 {} {} {} {}",
        w.pid,w.epoch,hex::encode(w.launch_nonce),U,hex::encode(L),10*GIB,12*GIB,11*GIB,2*GIB)
}
fn cuda()->NativeCudaPostload{parse_native_cuda(worker(),&cuda_wire(worker())).unwrap()}
fn row(luid:[u8;8],vendor:u16,device:u16,subsystem:u32)->DxgiPhysicalRow{
    DxgiPhysicalRow{name:"untrusted name".into(),vendor,device,subsystem,luid,software:false,reported_dedicated:12*GIB,reported_shared:63*GIB}
}
fn nvrow()->DxgiPhysicalRow{row(L,0x10de,0x3010,0x12021043)}
fn kmt()->KmtAddress{KmtAddress::new(L,3,0,0).unwrap()}
fn wddm(w:WorkerKey,luid:[u8;8],phys:u32,b:u64)->(String,Option<u64>){
    let high=u32::from_le_bytes(luid[4..].try_into().unwrap());
    let low=u32::from_le_bytes(luid[..4].try_into().unwrap());
    (format!("pid_{}_luid_0x{high:08x}_0x{low:08x}_phys_{phys}",w.pid),Some(b))
}
fn evidence<T:?Sized>(v:&T,at:Instant,origin:IdentityOrigin)->IdentityEvidence<'_,T>{IdentityEvidence{data:v,at,origin}}
fn os<'a>(rows:&'a [DxgiPhysicalRow],w:&'a [(String,Option<u64>)],now:Instant)->IdentityInputs<'a>{
    IdentityInputs{dxgi:evidence(rows,now,IdentityOrigin::WindowsDxgi),wddm:evidence(w,now,IdentityOrigin::WindowsWddm)}
}
fn attempt(n:&NativeCudaPostload,d:&[NvidiaIdentity],k:&KmtAddress,r:&[DxgiPhysicalRow],w:&[(String,Option<u64>)])->Result<DeviceObservation>{
    let now=Instant::now();
    bind_cuda(true,worker(),now,evidence(n,now,IdentityOrigin::OwnedNativeSocket),evidence(d,now,IdentityOrigin::IndependentNvidiaDriver),
        evidence(k,now,IdentityOrigin::WindowsKmt),os(r,w,now))
}
#[test]fn exact_uuid_no_zero_mig_prefix_or_nonhex(){
    let a=GpuUuid::parse(U).unwrap();assert_eq!(a.canonical(),U);
    assert_eq!(GpuUuid::parse(&U.to_ascii_uppercase()).unwrap(),a);
    for s in ["GPU-00000000-0000-0000-0000-000000000000","MIG-a1234567-abcd-cdef-1234-0123456789ab","a1234567-abcd-cdef-1234-0123456789ab",
        "GPU-a1234567abcdcdef12340123456789ab","GPU-a1234567-abcd-cdef-1234-0123456789ag","GPU-a1234567-abcd-cdef-1234-0123456789ab/", "GPU-短"]{
        assert!(GpuUuid::parse(s).is_err(),"{s}");
    }
}
#[test]fn bdf_exact_domains_no_truncation_or_masking(){
    let a=PciBdf::parse("0000:03:00.0").unwrap();
    assert_eq!(a,PciBdf::parse("00000000:03:00.0").unwrap());
    assert_eq!(PciBdf::parse("00000001:03:00.0").unwrap().canonical(),"00000001:03:00.0");
    assert_ne!(a,PciBdf::parse("0001:03:00.0").unwrap());
    for s in ["0:03:00.0","0000:3:00.0","0000:03:20.0","0000:03:00.8","0000:00:00.0","000000000:03:00.0",
        "0000:03:00.0x","0000:03:00.-1","0000:03:00.0\n","0000:100:00.0","03:00.0","N/A"]{
        assert!(PciBdf::parse(s).is_err(),"{s}");
    }
}
#[test]fn reject_bad_pci_device_vendor_subsystem_and_duplicate_inventory(){
    let a=line("NVIDIA GeForce RTX 5070 Ti",U,"00000000:03:00.0","12.0","WDDM");
    let b=line("another same label",V,"0000:03:00.0","12.0","WDDM");
    assert_eq!(parse_nvidia_inventory(&format!("{a}\n{b}")).err(),Some(IdentityFault::Ambiguous));
    assert_eq!(parse_nvidia_inventory(&format!("{a}\n{}",a.replace("03:00","04:00"))).err(),Some(IdentityFault::Ambiguous));
    for bad in [a.replace("0x301010DE","0x30101002"),a.replace("0x301010DE","0x000010DE"),a.replace("0x301010DE","0xffff10DE"),
        a.replace("0x12021043","0x00000000"),a.replace("0x12021043","N/A"),a.replace("WDDM","[N/A]"),a.replace("12.0","+12.0"),
        a.replace(U,"GPU-00000000-0000-0000-0000-000000000000"),a.replace("03:00.0","03:ff.0"),
        format!("{a}\nmalformed")]{assert!(parse_nvidia_inventory(&bad).is_err(),"{bad}");}
    assert_eq!(parse_nvidia_inventory(&format!("{a}\n{}",b.replace("03:00","04:00"))).unwrap().len(),2);
}
#[test]fn all_50_marketing_labels_only_capability_is_evidence(){
    for sku in ["5050","5060","5060 Ti","5070","5070 Ti","5080","5090","5090 D","unknown next-compatible"]{
        let d=parse_nvidia_inventory(&line(&format!("NVIDIA GeForce RTX {sku} Laptop GPU"),U,"0000:03:00.0","12.0","WDDM")).unwrap();
        assert!(d[0].blackwell_wddm_candidate()); // synthetic, NOT real hardware acceptance
        assert!(attempt(&cuda(),&d,&kmt(),&[nvrow()],&[wddm(worker(),L,0,1)]).is_ok());
        for (cc,m) in [("8.9","WDDM"),("12.1","WDDM"),("12.0","TCC"),("12.0","MCDM")]{
            let wrong=parse_nvidia_inventory(&line(&format!("RTX {sku}"),U,"0000:03:00.0",cc,m)).unwrap();
            assert_eq!(attempt(&cuda(),&wrong,&kmt(),&[nvrow()],&[wddm(worker(),L,0,1)]).err(),Some(IdentityFault::Unsupported));
        }
    }
}
#[test]fn receipt_exact_epoch_nonce_uuid_domain_luid_and_versions(){
    let s=cuda_wire(worker());
    assert_eq!(cuda().wire(),s);
    let mut other=worker();other.epoch+=1;
    assert_eq!(parse_native_cuda(other,&s).err(),Some(IdentityFault::WrongWorker));
    other=worker();other.launch_nonce[0]=0;
    assert_eq!(parse_native_cuda(other,&s).err(),Some(IdentityFault::WrongWorker));
    for bad in [s.replace("POSTLOAD","PRELOAD"),s.replace("2345","9999"),s.replace(" 1 sm_120"," 2 sm_120"),
        s.replace("sm_120","sm_89"),s.replace("13020","0"),s.replace(&hex::encode(L),"0000000000000000"),
        s.replace(&(10*GIB).to_string(),&(13*GIB).to_string()),s.replace(&(11*GIB).to_string(),"0"),
        s.replace("03:00.0","03:20.0"),format!("{s} trailing"),format!("{s}\n")]{
        assert!(parse_native_cuda(worker(),&bad).is_err(),"{bad}");
    }
}
#[test]fn four_sources_cannot_substitute_ordinals_names_or_other_bdf(){
    let n=cuda();let d=inventory();let k=kmt();let r=nvrow();let w=wddm(worker(),L,0,1);
    assert!(attempt(&n,&d,&k,&[r.clone()],&[w.clone()]).is_ok());
    let wrong_uuid=parse_nvidia_inventory(&line("GPU label",V,"0000:03:00.0","12.0","WDDM")).unwrap();
    assert!(attempt(&n,&wrong_uuid,&k,&[r.clone()],&[w.clone()]).is_err());
    let wrong_domain=parse_nvidia_inventory(&line("GPU label",U,"0001:03:00.0","12.0","WDDM")).unwrap();
    assert_eq!(attempt(&n,&wrong_domain,&k,&[r.clone()],&[w.clone()]).err(),Some(IdentityFault::WrongDevice));
    let wrong_bus=KmtAddress::new(L,4,0,0).unwrap();
    assert_eq!(attempt(&n,&d,&wrong_bus,&[r.clone()],&[w.clone()]).err(),Some(IdentityFault::WrongDevice));
    let wrong_luid=KmtAddress::new(H,3,0,0).unwrap();
    assert!(attempt(&n,&d,&wrong_luid,&[r.clone()],&[w.clone()]).is_err());
    let mut x=r.clone();x.device^=1;assert!(attempt(&n,&d,&k,&[x],&[w.clone()]).is_err());
    let mut x=r.clone();x.subsystem^=1;assert!(attempt(&n,&d,&k,&[x],&[w.clone()]).is_err());
    let mut x=r.clone();x.luid=H;assert!(attempt(&n,&d,&k,&[x],&[w.clone()]).is_err());
    let mut x=r.clone();x.software=true;assert!(attempt(&n,&d,&k,&[x],&[w.clone()]).is_err());
    assert_eq!(attempt(&n,&d,&k,&[r.clone(),r],&[w]).err(),Some(IdentityFault::Ambiguous));
}
#[test]fn not_a_dock_claim_and_no_alias_memory_sum(){
    let a=nvrow();let mut clone=a.clone();clone.luid=H;clone.reported_dedicated=128*GIB;clone.reported_shared=u64::MAX;
    let o=attempt(&cuda(),&inventory(),&kmt(),&[a,clone],&[wddm(worker(),L,0,1)]).unwrap();
    assert_eq!(o.runtime.value.total_bytes,12*GIB);
    assert_eq!(o.owned_dxgi_budget.as_ref().unwrap().value.budget_bytes,11*GIB);
}
#[test]fn owned_wddm_single_node_and_other_pid(){
    let good=wddm(worker(),L,0,10);let mut foreign=worker();foreign.pid+=1;
    let make=|w:&[(String,Option<u64>)]|attempt(&cuda(),&inventory(),&kmt(),&[nvrow()],w).err();
    assert_eq!(make(&[good.clone(),wddm(foreign,H,0,u64::MAX)]),None);
    assert_eq!(make(&[wddm(foreign,L,0,100)]),Some(IdentityFault::Missing));
    assert_eq!(make(&[good.clone(),wddm(worker(),H,0,1)]),Some(IdentityFault::WrongDevice));
    assert_eq!(make(&[good.clone(),wddm(worker(),L,1,1)]),Some(IdentityFault::WrongDevice));
    assert_eq!(make(&[wddm(worker(),L,0,0)]),Some(IdentityFault::Missing));
    assert_eq!(make(&[good.clone(),good.clone()]),Some(IdentityFault::Ambiguous));
    assert_eq!(make(&[(good.0.clone(),None)]),Some(IdentityFault::Missing));
    assert_eq!(make(&[(good.0.replace("pid_2345_","pid_02345_"),good.1)]),Some(IdentityFault::Malformed));
}
#[test]fn default_off_wrong_origin_ages_and_cross_source_skew(){
    let now=Instant::now();let n=cuda();let d=inventory();let k=kmt();let r=[nvrow()];let w=[wddm(worker(),L,0,1)];
    let trial=|enabled:bool,na:Instant,no:IdentityOrigin,da:Instant|bind_cuda(enabled,worker(),now,
        evidence(&n,na,no),evidence(d.as_slice(),da,IdentityOrigin::IndependentNvidiaDriver),
        evidence(&k,now,IdentityOrigin::WindowsKmt),os(&r,&w,now)).err();
    assert_eq!(trial(false,now,IdentityOrigin::OwnedNativeSocket,now),Some(IdentityFault::Disabled));
    assert_eq!(trial(true,now,IdentityOrigin::SimulationOrHistorical,now),Some(IdentityFault::Stale));
    assert_eq!(trial(true,now-Duration::from_secs(9),IdentityOrigin::OwnedNativeSocket,now),Some(IdentityFault::Stale));
    assert_eq!(trial(true,now+Duration::from_millis(1),IdentityOrigin::OwnedNativeSocket,now),Some(IdentityFault::Stale));
    assert_eq!(trial(true,now,IdentityOrigin::OwnedNativeSocket,now-Duration::from_secs(5)),Some(IdentityFault::Stale));
    assert_eq!(trial(true,now,IdentityOrigin::OwnedNativeSocket,now-Duration::from_millis(3000)),None);
}
#[test]fn actual_existing_snapshot_uses_min_allocator_owned_local_not_inventory_memory(){
    let obs=attempt(&cuda(),&inventory(),&kmt(),&[nvrow()],&[wddm(worker(),L,0,1)]).unwrap();
    let h=HostCapacity{total_physical:64*GIB,available_physical:48*GIB,commit_limit:96*GIB,commit_charged:24*GIB,source:HostSource::WindowsPerformanceInfo};
    let mut s=Snapshot{worker:worker(),host:Timed{value:h,at:Instant::now(),source:EvidenceSource::WindowsOsPhysical},hip:None,cuda:Some(obs)};
    let exact:Headroom=s.headroom(Route::NvidiaDedicated,Reserves::default(),Instant::now()).unwrap();
    assert_eq!(exact.cuda,9*GIB-1536*MIB);
    let b=s.cuda.as_mut().unwrap().owned_dxgi_budget.as_mut().unwrap();
    b.value.current_usage_bytes=b.value.budget_bytes+1; // actual overbudget, no wrapping/false free
    assert_eq!(s.headroom(Route::NvidiaDedicated,Reserves::default(),Instant::now()).err(),Some(Fault::HardReserve));
    let b=s.cuda.as_mut().unwrap().owned_dxgi_budget.as_mut().unwrap();b.value.current_usage_bytes=0;b.source=EvidenceSource::OsVisibleDxgi;
    assert_eq!(s.headroom(Route::NvidiaDedicated,Reserves::default(),Instant::now()).err(),Some(Fault::Stale));
}
fn hip()->StrictHipPostload{
    let s=format!("CAPACITY V1 POSTLOAD {} 0 {} 1002 1586 01241002 gfx1151 70000000 70000000 {} {} {} {}",
        worker().pid,hex::encode(H),8*GIB,16*GIB,12*GIB,2*GIB);
    StrictHipPostload{native:parse_native_postload(worker(),&s).unwrap(),native_bdf:PciBdf::parse("0000:04:00.0").unwrap()}
}
#[test]fn hip_strict_name_independent_and_exact_selected_alias(){
    use crate::capacity_admission::{classify_platform,CpuPlatform,RamTier};
    assert_eq!(classify_platform("AMD Ryzen AI Max 388"),CpuPlatform::Max388);
    assert_eq!(classify_platform("AMD Ryzen AI Max+ 395"),CpuPlatform::Max395);
    assert_eq!(classify_platform("AMD Ryzen AI Max+ 3950"),CpuPlatform::Unknown);
    for (total,tier) in [(30*GIB,RamTier::G32),(62*GIB,RamTier::G64),(126*GIB,RamTier::G128)]{
        let actual=HostCapacity{total_physical:total,available_physical:total/2,commit_limit:total*2,commit_charged:total/3,source:HostSource::WindowsPerformanceInfo};
        assert_eq!(actual.nominal_tier(),tier);
        let now=Instant::now();let h=hip();let k=KmtAddress::new(H,4,0,0).unwrap();
        let mut r=row(H,0x1002,0x1586,0x01241002);r.name="unknown AMD graphics".into();
        let mut alias=r.clone();alias.luid=L;
        let rows=[r,alias];let w=[wddm(worker(),H,0,1)];
        assert!(bind_hip(true,worker(),now,evidence(&h,now,IdentityOrigin::OwnedNativeSocket),
            evidence(&k,now,IdentityOrigin::WindowsKmt),os(&rows,&w,now)).is_ok());
        let other=KmtAddress::new(L,4,0,0).unwrap();
        assert!(bind_hip(true,worker(),now,evidence(&h,now,IdentityOrigin::OwnedNativeSocket),
            evidence(&other,now,IdentityOrigin::WindowsKmt),os(&rows,&w,now)).is_err());
    }
}
#[test]fn dual_same_job_exact_two_distinct_nodes_and_joint_skew(){
    let now=Instant::now();let h=hip();let k=KmtAddress::new(H,4,0,0).unwrap();let n=cuda();let d=inventory();let nk=kmt();
    let rows=[row(H,0x1002,0x1586,0x01241002),nvrow()];
    let make=|w:&[(String,Option<u64>)]|bind_dual_same_worker(true,worker(),now,evidence(&h,now,IdentityOrigin::OwnedNativeSocket),
        evidence(&k,now,IdentityOrigin::WindowsKmt),evidence(&n,now,IdentityOrigin::OwnedNativeSocket),
        evidence(d.as_slice(),now,IdentityOrigin::IndependentNvidiaDriver),evidence(&nk,now,IdentityOrigin::WindowsKmt),os(&rows,w,now)).err();
    let good=[wddm(worker(),H,0,1),wddm(worker(),L,0,1)];
    assert_eq!(make(&good),None);
    assert_eq!(make(&good[..1]),Some(IdentityFault::Missing));
    let mut different=worker();different.pid+=1;
    assert_eq!(make(&[good[0].clone(),wddm(different,L,0,1)]),Some(IdentityFault::Missing));
    assert_eq!(make(&[good[0].clone(),good[1].clone(),wddm(worker(),[0xab;8],0,1)]),Some(IdentityFault::WrongDevice));
    let mut changed=h;changed.native.allocator.device.luid=L; // forged/mismatched native nested fields
    assert!(bind_dual_same_worker(true,worker(),now,evidence(&changed,now,IdentityOrigin::OwnedNativeSocket),
        evidence(&k,now,IdentityOrigin::WindowsKmt),evidence(&n,now,IdentityOrigin::OwnedNativeSocket),
        evidence(d.as_slice(),now,IdentityOrigin::IndependentNvidiaDriver),evidence(&nk,now,IdentityOrigin::WindowsKmt),os(&rows,&good,now)).is_err());
}

// Pure CPU fault injection of the exact FFI sampler. No DLL load, device
// handle or GPU initialization. Each callback models one real API's return.
use std::cell::Cell;
thread_local!{static MODE:Cell<u32>=const{Cell::new(0)};static CALLS:Cell<u32>=const{Cell::new(0)};}
fn mode()->u32{MODE.with(Cell::get)}
fn count(){CALLS.with(|c|c.set(c.get()+1))}
fn ctx_ptr()->*mut c_void{std::ptr::NonNull::<u8>::dangling().as_ptr().cast()}
unsafe extern "system" fn ctx(p:*mut *mut c_void)->i32{count();unsafe{*p=if mode()==1{std::ptr::null_mut()}else{ctx_ptr()}};0}
unsafe extern "system" fn dev(p:*mut i32)->i32{count();unsafe{*p=3};0}
unsafe extern "system" fn uuid(p:*mut [u8;16],d:i32)->i32{count();assert_eq!(d,3);unsafe{*p=GpuUuid::parse(if mode()==2{V}else{U}).unwrap().bytes()};0}
unsafe extern "system" fn pci(p:*mut c_char,n:i32,d:i32)->i32{
    count();assert!(n>=16);assert_eq!(d,3);
    if mode()==3{return 0;} // missing NUL and buffer population
    let value=b"0000:03:00.0\0";unsafe{std::ptr::copy_nonoverlapping(value.as_ptr(),p.cast(),value.len())};0
}
unsafe extern "system" fn luid(p:*mut c_char,node:*mut u32,d:i32)->i32{
    count();assert_eq!(d,3);unsafe{std::ptr::copy_nonoverlapping(L.as_ptr(),p.cast(),8);*node=if mode()==4{3}else{1}};0
}
unsafe extern "system" fn attr(p:*mut i32,a:i32,d:i32)->i32{
    count();assert_eq!(d,3);unsafe{*p=match a{75=>if mode()==5{8}else{12},76=>0,_=>-1}};0
}
unsafe extern "system" fn version(p:*mut i32)->i32{count();unsafe{*p=13020};0}
unsafe extern "system" fn mem(f:*mut usize,t:*mut usize)->i32{
    count();if mode()==6{return 999;}unsafe{*t=(12*GIB) as usize;*f=(if mode()==7{13*GIB}else{10*GIB}) as usize};0
}
fn table()->CudaIdentityFns{CudaIdentityFns{ctx_get_current:ctx,ctx_get_device:dev,get_uuid_v2:uuid,get_pci_bus_id:pci,
    get_luid:luid,get_attribute:attr,driver_get_version:version,mem_get_info_v2:mem}}
#[test]fn real_sampler_cpu_injected_ffi_output_roundtrip_and_errors(){
    let w=WorkerKey{pid:std::process::id(),..worker()};
    let expected=GpuUuid::parse(U).unwrap();
    let run=|enabled:bool,w:WorkerKey|unsafe{sample_current_cuda(enabled,w,ctx_ptr(),expected,table())};
    CALLS.with(|c|c.set(0));
    assert_eq!(run(false,w).err(),Some(IdentityFault::Disabled));
    assert_eq!(CALLS.with(Cell::get),0);
    let different=WorkerKey{pid:w.pid.checked_add(1).unwrap_or(w.pid-1),..w};
    assert_eq!(run(true,different).err(),Some(IdentityFault::WrongWorker));
    assert_eq!(CALLS.with(Cell::get),0);
    MODE.with(|c|c.set(0));
    let endpoint=run(true,w).unwrap();let budget=DxgiBudget{worker:w,luid:L,budget_bytes:11*GIB,current_usage_bytes:2*GIB};
    assert_eq!(endpoint.luid(),L);assert_eq!(endpoint.uuid(),expected);assert_eq!(endpoint.bdf(),PciBdf::parse("0000:03:00.0").unwrap());
    let native=NativeCudaPostload::join_worker_budget(endpoint,WorkerLocalDxgiBudget{budget:budget.clone(),at:Instant::now()}).unwrap();
    assert_eq!(native.wire(),cuda_wire(w));
    assert!(parse_native_cuda(w,&native.wire()).is_ok());
    assert_eq!(NativeCudaPostload::join_worker_budget(endpoint,WorkerLocalDxgiBudget{budget:budget.clone(),at:Instant::now()-Duration::from_secs(5)}).err(),Some(IdentityFault::Stale));
    let mut foreign=budget.clone();foreign.worker.pid+=1;
    assert_eq!(NativeCudaPostload::join_worker_budget(endpoint,WorkerLocalDxgiBudget{budget:foreign,at:Instant::now()}).err(),Some(IdentityFault::WrongWorker));
    let mut wrong=budget;wrong.luid=H;
    assert_eq!(NativeCudaPostload::join_worker_budget(endpoint,WorkerLocalDxgiBudget{budget:wrong,at:Instant::now()}).err(),Some(IdentityFault::WrongDevice));
    for (m,err) in [(1,IdentityFault::WrongWorker),(2,IdentityFault::WrongDevice),(3,IdentityFault::Malformed),
        (4,IdentityFault::Unsupported),(5,IdentityFault::Unsupported),(6,IdentityFault::NativeQuery),(7,IdentityFault::Malformed)]{
        MODE.with(|c|c.set(m));assert_eq!(run(true,w).err(),Some(err),"mode={m}");
    }
    MODE.with(|c|c.set(0));
}
#[cfg(windows)]
#[test]fn windows_collectors_default_off_no_native_calls(){
    assert_eq!(windows::query_nvidia_inventory(false).err(),Some(IdentityFault::Disabled));
    assert_eq!(windows::query_kmt_pci_address(false,L).err(),Some(IdentityFault::Disabled));
    assert_eq!(windows::query_current_process_local_budget(false,worker(),L).err(),Some(IdentityFault::Disabled));
}
