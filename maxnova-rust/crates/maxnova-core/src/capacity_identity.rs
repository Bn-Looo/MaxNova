//! Opt-in identity contract for a future owned GPU worker. A name, visible
//! CUDA ordinal, NVML free-memory query, DXGI descriptor, or PID alone is NOT
//! a native device identity. Nothing in this module starts a GPU worker,
//! authorizes testing or changes the existing capacity policy.
//!
//! Windows CUDA proof: current context UUID + full PCI BDF + LUID/node mask;
//! independent driver UUID/BDF/PCI IDs; independent DXGI LUID and PCI IDs;
//! independent KMT PCI bus/device/function; WDDM positive same-worker PID
//! allocation on exactly the authorized single physical node. A separate
//! worker-local DXGI LOCAL budget joins actual CUDA allocator free/total.
//! KMT exposes no PCI segment/domain: the exact domain is independently
//! checked CUDA vs driver, never invented from KMT. Multi-node LDA is HOLD.
//!
//! Host/model/quality/fault-lock gates are separate and remain mandatory.
//! "Bound" here means identity/capacity observation only, not permission to
//! allocate or an accepted hardware/model/backend.
use crate::capacity_admission::{
    DeviceFree,DeviceId,DeviceObservation,DxgiBudget,EvidenceSource,Timed,WorkerKey,SAMPLE_AGE,
};
use crate::capacity_dxgi::DxgiPhysicalRow;
use crate::capacity_wire::NativePostloadCapacity;
use crate::capacity_wddm::parse_gpu_process_instance;
use std::{collections::BTreeSet,ffi::{c_char,c_void},time::{Duration,Instant}};

const MAX_SKEW:Duration=Duration::from_secs(4);
const MAX_INVENTORY:usize=32;
#[derive(Debug,Copy,Clone,PartialEq,Eq)]
pub enum IdentityFault {Disabled,Missing,Malformed,Unsupported,WrongWorker,WrongDevice,Ambiguous,Stale,NativeQuery,CleanupUnverified}
type Result<T>=std::result::Result<T,IdentityFault>;

fn hex_fixed(s:&str,n:usize)->Result<u32>{
    if s.len()!=n||!s.bytes().all(|b|b.is_ascii_hexdigit()){return Err(IdentityFault::Malformed);}
    u32::from_str_radix(s,16).map_err(|_|IdentityFault::Malformed)
}
fn hex_array<const N:usize>(s:&str)->Result<[u8;N]>{
    if s.len()!=N*2||!s.bytes().all(|b|b.is_ascii_hexdigit()){return Err(IdentityFault::Malformed);}
    let mut a=[0;N];
    for(i,x)in a.iter_mut().enumerate(){*x=u8::from_str_radix(&s[2*i..2*i+2],16).map_err(|_|IdentityFault::Malformed)?;}
    Ok(a)
}
fn decimal<T:std::str::FromStr>(s:&str)->Result<T>{
    if s.is_empty()||!s.bytes().all(|b|b.is_ascii_digit()){return Err(IdentityFault::Malformed);}
    s.parse().map_err(|_|IdentityFault::Malformed)
}
fn worker_valid(w:WorkerKey)->bool{w.pid!=0&&w.epoch!=0&&w.launch_nonce!=[0;16]}

#[derive(Debug,Copy,Clone,PartialEq,Eq,PartialOrd,Ord)]
pub struct GpuUuid([u8;16]);
impl GpuUuid{
    pub fn parse(s:&str)->Result<Self>{
        let prefix=s.get(..4).ok_or(IdentityFault::Malformed)?;
        if !prefix.eq_ignore_ascii_case("GPU-")||s.len()!=40{return Err(IdentityFault::Malformed);}
        let body=&s[4..];
        if !body.bytes().enumerate().all(|(i,b)|if [8,13,18,23].contains(&i){b==b'-'}else{b.is_ascii_hexdigit()}){
            return Err(IdentityFault::Malformed);
        }
        Self::from_bytes(hex_array::<16>(&body.replace('-',""))?)
    }
    pub fn from_bytes(raw:[u8;16])->Result<Self>{
        if raw==[0;16]{Err(IdentityFault::Malformed)}else{Ok(Self(raw))}
    }
    pub fn bytes(self)->[u8;16]{self.0}
    pub fn canonical(self)->String{
        let h=hex::encode(self.0);
        format!("GPU-{}-{}-{}-{}-{}",&h[..8],&h[8..12],&h[12..16],&h[16..20],&h[20..])
    }
}

#[derive(Debug,Copy,Clone,PartialEq,Eq,PartialOrd,Ord)]
pub struct PciBdf{domain:u32,bus:u8,device:u8,function:u8}
impl PciBdf{
    /// CUDA normally uses 4 domain hex digits, NVSMI normally 8. No
    /// truncation, padding guesses, ordinal or display-string substitutions.
    pub fn parse(s:&str)->Result<Self>{
        let (domain,rest)=s.split_once(':').ok_or(IdentityFault::Malformed)?;
        if !matches!(domain.len(),4|8){return Err(IdentityFault::Malformed);}
        let d=hex_fixed(domain,domain.len())?;
        let(bus,rest)=rest.split_once(':').ok_or(IdentityFault::Malformed)?;
        let(dev,fun)=rest.split_once('.').ok_or(IdentityFault::Malformed)?;
        let b=hex_fixed(bus,2)?;let v=hex_fixed(dev,2)?;let f=hex_fixed(fun,1)?;
        if v>31||f>7||(d==0&&b==0&&v==0&&f==0){return Err(IdentityFault::Malformed);}
        Ok(Self{domain:d,bus:b as u8,device:v as u8,function:f as u8})
    }
    pub fn canonical(self)->String{format!("{:08x}:{:02x}:{:02x}.{}",self.domain,self.bus,self.device,self.function)}
    pub fn matches_kmt(self,addr:KmtAddress)->bool{
        (self.bus,self.device,self.function)==(addr.bus,addr.device,addr.function)
    }
}
#[derive(Debug,Copy,Clone,PartialEq,Eq)]
pub struct KmtAddress{pub luid:[u8;8],bus:u8,device:u8,function:u8}
impl KmtAddress{
    pub fn new(luid:[u8;8],bus:u32,device:u32,function:u32)->Result<Self>{
        if luid==[0;8]||bus>255||device>31||function>7{return Err(IdentityFault::Malformed);}
        Ok(Self{luid,bus:bus as u8,device:device as u8,function:function as u8})
    }
}

#[derive(Debug,Clone)]
pub struct NvidiaIdentity{pub display_name:String,uuid:GpuUuid,bdf:PciBdf,device:u16,subsystem:u32,sm120:bool,wddm:bool}
impl NvidiaIdentity{
    pub fn uuid(&self)->GpuUuid{self.uuid}
    pub fn bdf(&self)->PciBdf{self.bdf}
    /// Advisory only. Eligibility is independent of this marketing label.
    pub fn blackwell_wddm_candidate(&self)->bool{self.sm120&&self.wddm}
}
/// Use the driver-provided executable from actual Windows System32, not
/// PATH/SystemRoot environment. Missing fields/provider => HOLD.
pub const NVIDIA_IDENTITY_FIELDS:&str=
    "--query-gpu=name,uuid,pci.bus_id,pci.device_id,pci.sub_device_id,compute_cap,driver_model.current";
/// Independent driver inventory. No memory fit or dock claims. Reject the
/// entire incomplete/ambiguous inventory, including duplicate PCI addresses
/// with different UUIDs; never choose GPU 0 if exact identity is unavailable.
pub fn parse_nvidia_inventory(s:&str)->Result<Vec<NvidiaIdentity>>{
    if s.is_empty()||s.len()>32768||s.contains('\0'){return Err(IdentityFault::Malformed);}
    let mut rows=Vec::new();let(mut ids,mut pci)=(BTreeSet::new(),BTreeSet::new());
    for line in s.lines(){
        if line.trim().is_empty(){return Err(IdentityFault::Malformed);}
        // Name is informational and may contain commas; right-split fixed fields.
        let f:Vec<&str>=line.rsplitn(7,',').map(str::trim).collect();
        if f.len()!=7||rows.len()>=MAX_INVENTORY||f[6].is_empty()||f[6].len()>512||f[6].chars().any(char::is_control){return Err(IdentityFault::Malformed);}
        let uuid=GpuUuid::parse(f[5])?;let bdf=PciBdf::parse(f[4])?;
        let packed=hex_fixed(f[3].strip_prefix("0x").or_else(||f[3].strip_prefix("0X")).ok_or(IdentityFault::Malformed)?,8)?;
        let subsystem=hex_fixed(f[2].strip_prefix("0x").or_else(||f[2].strip_prefix("0X")).ok_or(IdentityFault::Malformed)?,8)?;
        let device=(packed>>16) as u16;
        if packed as u16!=0x10de||device==0||device==0xffff||subsystem==0||subsystem as u16==0||subsystem as u16==0xffff{return Err(IdentityFault::Malformed);}
        let (maj,min)=f[1].split_once('.').ok_or(IdentityFault::Malformed)?;
        let cc=(decimal::<u16>(maj)?,decimal::<u16>(min)?);
        if cc.0==0||cc.1>9{return Err(IdentityFault::Malformed);}
        let wddm=match f[0]{"WDDM"=>true,"TCC"|"MCDM"=>false,_=>return Err(IdentityFault::Unsupported)};
        if !ids.insert(uuid)||!pci.insert(bdf){return Err(IdentityFault::Ambiguous);}
        rows.push(NvidiaIdentity{display_name:f[6].trim_matches('"').to_owned(),uuid,bdf,device,subsystem,sm120:cc==(12,0),wddm});
    }
    if rows.is_empty(){Err(IdentityFault::Missing)}else{Ok(rows)}
}

#[derive(Debug,Clone,Copy)]
pub struct CudaEndpoint{worker:WorkerKey,uuid:GpuUuid,bdf:PciBdf,luid:[u8;8],driver_version:u32,free:u64,total:u64,sampled_at:Instant}
impl CudaEndpoint{
    pub fn luid(self)->[u8;8]{self.luid}
    pub fn uuid(self)->GpuUuid{self.uuid}
    pub fn bdf(self)->PciBdf{self.bdf}
}
/// Exact CUDAAPI ABI function pointers from the *already verified* native
/// system CUDA DLL. No cuInit, context creation, device selection, memory
/// allocation, or synchronization in this sampler. It only queries the
/// existing owned current context, on its thread. Caller retains DLL/ctx.
#[derive(Clone,Copy)]
pub struct CudaIdentityFns{
    pub ctx_get_current:unsafe extern "system" fn(*mut *mut c_void)->i32,
    pub ctx_get_device:unsafe extern "system" fn(*mut i32)->i32,
    pub get_uuid_v2:unsafe extern "system" fn(*mut [u8;16],i32)->i32,
    pub get_pci_bus_id:unsafe extern "system" fn(*mut c_char,i32,i32)->i32,
    pub get_luid:unsafe extern "system" fn(*mut c_char,*mut u32,i32)->i32,
    pub get_attribute:unsafe extern "system" fn(*mut i32,i32,i32)->i32,
    pub driver_get_version:unsafe extern "system" fn(*mut i32)->i32,
    pub mem_get_info_v2:unsafe extern "system" fn(*mut usize,*mut usize)->i32,
}
fn cuda_ok(v:i32)->Result<()>{if v==0{Ok(())}else{Err(IdentityFault::NativeQuery)}}
/// # Safety
/// Only the caller's already admitted, independently owned current CUDA
/// context and verified system CUDA driver table. This private experimental
/// sampler is not a substitute for launch/thermal/driver/model guards.
pub unsafe fn sample_current_cuda(
    enabled:bool,worker:WorkerKey,expected_context:*mut c_void,expected_uuid:GpuUuid,f:CudaIdentityFns,
)->Result<CudaEndpoint>{
    if !enabled{return Err(IdentityFault::Disabled);}
    if !worker_valid(worker)||worker.pid!=std::process::id()||expected_context.is_null(){return Err(IdentityFault::WrongWorker);}
    let check=||->Result<i32>{
        let mut ctx=std::ptr::null_mut();cuda_ok(unsafe{(f.ctx_get_current)(&mut ctx)})?;
        if ctx!=expected_context{return Err(IdentityFault::WrongWorker);}
        let mut dev=-1;cuda_ok(unsafe{(f.ctx_get_device)(&mut dev)})?;
        if dev<0{return Err(IdentityFault::WrongDevice);}
        Ok(dev)
    };
    let sampled_at=Instant::now();
    let dev=check()?;let mut uuid=[0;16];let mut luid=[0;8];let mut node_mask=0;
    let mut bdf=[0xffu8;32];let(mut major,mut minor,mut driver)=(-1,-1,-1);
    let(mut free,mut total)=(0usize,0usize);
    unsafe{
        cuda_ok((f.get_uuid_v2)(&mut uuid,dev))?;
        cuda_ok((f.get_pci_bus_id)(bdf.as_mut_ptr().cast(),bdf.len() as i32,dev))?;
        cuda_ok((f.get_luid)(luid.as_mut_ptr().cast(),&mut node_mask,dev))?;
        cuda_ok((f.get_attribute)(&mut major,75,dev))?;
        cuda_ok((f.get_attribute)(&mut minor,76,dev))?;
        cuda_ok((f.driver_get_version)(&mut driver))?;
        cuda_ok((f.mem_get_info_v2)(&mut free,&mut total))?;
    }
    if check()?!=dev||GpuUuid::from_bytes(uuid)?!=expected_uuid{return Err(IdentityFault::WrongDevice);}
    if (major,minor)!=(12,0)||node_mask!=1{return Err(IdentityFault::Unsupported);}
    if luid==[0;8]||driver<=0||total==0||free>total{return Err(IdentityFault::Malformed);}
    let end=bdf.iter().position(|&x|x==0).ok_or(IdentityFault::Malformed)?;
    let address=PciBdf::parse(std::str::from_utf8(&bdf[..end]).map_err(|_|IdentityFault::Malformed)?)?;
    Ok(CudaEndpoint{worker,uuid:expected_uuid,bdf:address,luid,driver_version:driver as u32,free:free as u64,total:total as u64,sampled_at})
}
/// Sealed sample: only this module's actual current-process Windows query
/// (or its CPU tests) can construct it. A legacy generic DxgiBudget, NVSMI
/// reading, OS helper or display descriptor cannot be converted to this.
#[derive(Debug,Clone)]
pub struct WorkerLocalDxgiBudget { budget:DxgiBudget, at:Instant }
#[derive(Debug,Clone,Copy)]
pub struct NativeCudaPostload{endpoint:CudaEndpoint,budget:u64,usage:u64}
impl NativeCudaPostload{
    /// Must be called in the same worker with a *worker-local* DXGI LOCAL
    /// query for this exact LUID. The controller's DXGI budget is invalid.
    pub fn join_worker_budget(endpoint:CudaEndpoint,worker_local:WorkerLocalDxgiBudget)->Result<Self>{
        let now=Instant::now();
        if [endpoint.sampled_at,worker_local.at].into_iter().any(|t|now.checked_duration_since(t).is_none_or(|age|age>MAX_SKEW)){
            return Err(IdentityFault::Stale);
        }
        let b=worker_local.budget;
        if endpoint.worker!=b.worker||endpoint.worker.pid!=std::process::id(){return Err(IdentityFault::WrongWorker);}
        if endpoint.luid!=b.luid||b.budget_bytes==0{return Err(IdentityFault::WrongDevice);}
        Ok(Self{endpoint,budget:b.budget_bytes,usage:b.current_usage_bytes})
    }
    pub fn luid(self)->[u8;8]{self.endpoint.luid}
    pub fn wire(self)->String{
        let e=self.endpoint;
        format!("CAPACITY V2 CUDA POSTLOAD {} {} {} {} {} {} 1 sm_120 {} {} {} {} {}",
            e.worker.pid,e.worker.epoch,hex::encode(e.worker.launch_nonce),e.uuid.canonical(),e.bdf.canonical(),
            hex::encode(e.luid),e.driver_version,e.free,e.total,self.budget,self.usage)
    }
}
/// Native receipt must originate on exact private checked Child/Job/socket.
/// A line whose PID/epoch/nonce matches is necessary, not sufficient for that
/// origin. Parsing an arbitrary CLI or HTTP payload is never proof.
pub fn parse_native_cuda(expected:WorkerKey,line:&str)->Result<NativeCudaPostload>{
    if !worker_valid(expected)||line.len()>512||!line.is_ascii()||line.contains(['\0','\r','\n']){return Err(IdentityFault::Malformed);}
    let v:Vec<_>=line.split_ascii_whitespace().collect();
    if v.len()!=17||&v[..4]!=["CAPACITY","V2","CUDA","POSTLOAD"]{return Err(IdentityFault::Missing);}
    let key=WorkerKey{pid:decimal(v[4])?,epoch:decimal(v[5])?,launch_nonce:hex_array(v[6])?};
    if key!=expected{return Err(IdentityFault::WrongWorker);}
    let uuid=GpuUuid::parse(v[7])?;let bdf=PciBdf::parse(v[8])?;let luid=hex_array(v[9])?;
    if v[10]!="1"||v[11]!="sm_120"{return Err(IdentityFault::Unsupported);}
    let driver_version=decimal(v[12])?;let free=decimal(v[13])?;let total=decimal(v[14])?;let budget=decimal(v[15])?;let usage=decimal(v[16])?;
    if luid==[0;8]||driver_version==0||total==0||free>total||budget==0{return Err(IdentityFault::Malformed);}
    Ok(NativeCudaPostload{endpoint:CudaEndpoint{worker:key,uuid,bdf,luid,driver_version,free,total,sampled_at:Instant::now()},budget,usage})
}

#[derive(Debug,Copy,Clone,PartialEq,Eq)]
pub enum IdentityOrigin{OwnedNativeSocket,WindowsDxgi,WindowsKmt,WindowsWddm,IndependentNvidiaDriver,SimulationOrHistorical}
#[derive(Debug)]
pub struct IdentityEvidence<'a,T:?Sized>{pub data:&'a T,pub at:Instant,pub origin:IdentityOrigin}
impl<T:?Sized> Copy for IdentityEvidence<'_,T>{}
impl<T:?Sized> Clone for IdentityEvidence<'_,T>{fn clone(&self)->Self{*self}}
fn verify_time(now:Instant,samples:&[(Instant,IdentityOrigin,IdentityOrigin)])->Result<()>{
    if samples.iter().any(|(at,actual,want)|actual!=want||now.checked_duration_since(*at).is_none_or(|d|d>SAMPLE_AGE)){
        return Err(IdentityFault::Stale);
    }
    let(mut first,mut last)=(now,samples[0].0);
    for (at,_,_) in samples{first=first.min(*at);last=last.max(*at);}
    if last.duration_since(first)>MAX_SKEW{return Err(IdentityFault::Stale);}
    Ok(())
}
fn find_dxgi(rows:&[DxgiPhysicalRow],luid:[u8;8],vendor:u16,device:u16,subsystem:u32)->Result<&DxgiPhysicalRow>{
    if rows.len()>MAX_INVENTORY{return Err(IdentityFault::Malformed);}
    let mut matches=rows.iter().filter(|r|r.luid==luid);
    let r=matches.next().ok_or(IdentityFault::Missing)?;
    if matches.next().is_some(){return Err(IdentityFault::Ambiguous);}
    if luid==[0;8]||r.software||r.vendor!=vendor||r.device!=device||r.subsystem!=subsystem||device==0||subsystem==0{
        return Err(IdentityFault::WrongDevice);
    }
    Ok(r)
}
fn verify_wddm(worker:WorkerKey,rows:&[(String,Option<u64>)],expected:&[[u8;8]])->Result<()>{
    if !worker_valid(worker)||rows.len()>32768||expected.is_empty(){return Err(IdentityFault::Malformed);}
    let mut expected: BTreeSet<_>=expected.iter().copied().collect();
    let mut seen=BTreeSet::new();
    for (name,amount) in rows{
        let pid=name.split('_').nth(1).and_then(|v|v.parse::<u32>().ok());
        if pid!=Some(worker.pid){continue;}
        let instance=parse_gpu_process_instance(name).ok_or(IdentityFault::Malformed)?;
        if !name.to_ascii_lowercase().starts_with(&format!("pid_{}_",worker.pid)){return Err(IdentityFault::Malformed);}
        if !seen.insert((instance.luid,instance.physical_index)){return Err(IdentityFault::Ambiguous);}
        let value=amount.ok_or(IdentityFault::Missing)?;
        if value>0&&(instance.physical_index!=0||!expected.remove(&instance.luid)){return Err(IdentityFault::WrongDevice);}
    }
    if expected.is_empty(){Ok(())}else{Err(IdentityFault::Missing)}
}
fn make_observation(worker:WorkerKey,native_at:Instant,os_at:Instant,wddm_at:Instant,
    actual:DeviceId,free:u64,total:u64,budget:u64,usage:u64)->DeviceObservation{
    let luid=actual.luid;
    let os=DeviceId{architecture:String::new(),..actual.clone()};
    DeviceObservation{
        runtime:Timed{value:DeviceFree{worker,device:actual,free_bytes:free,total_bytes:total},at:native_at,source:EvidenceSource::OwnedNativeAllocator},
        owned_dxgi_budget:Some(Timed{value:DxgiBudget{worker,luid,budget_bytes:budget,current_usage_bytes:usage},at:native_at,source:EvidenceSource::OwnedDxgiBudget}),
        os_identity:Timed{value:os,at:os_at,source:EvidenceSource::OsVisibleDxgi},
        wddm_owned_pid:Some(Timed{value:(worker,luid),at:wddm_at,source:EvidenceSource::OsVisibleDxgi}),
    }
}

pub struct IdentityInputs<'a>{
    pub dxgi:IdentityEvidence<'a,[DxgiPhysicalRow]>,
    pub wddm:IdentityEvidence<'a,[(String,Option<u64>)]>,
}
/// Pure CUDA proof only. For dual same-process use the separate function
/// below; never hide unrelated positive allocations in an owned PID.
pub fn bind_cuda(enabled:bool,expected:WorkerKey,now:Instant,
    native:IdentityEvidence<'_,NativeCudaPostload>,
    driver:IdentityEvidence<'_,[NvidiaIdentity]>,
    kmt:IdentityEvidence<'_,KmtAddress>,os:IdentityInputs<'_>,
)->Result<DeviceObservation>{
    let obs=bind_cuda_identity(enabled,expected,now,native,driver,kmt,&os)?;
    verify_wddm(expected,os.wddm.data,&[obs.runtime.value.device.luid])?;
    Ok(obs)
}
fn bind_cuda_identity(enabled:bool,expected:WorkerKey,now:Instant,
    native:IdentityEvidence<'_,NativeCudaPostload>,
    driver:IdentityEvidence<'_,[NvidiaIdentity]>,kmt:IdentityEvidence<'_,KmtAddress>,
    os:&IdentityInputs<'_>,
)->Result<DeviceObservation>{
    if !enabled{return Err(IdentityFault::Disabled);}
    verify_time(now,&[
        (native.at,native.origin,IdentityOrigin::OwnedNativeSocket),
        (driver.at,driver.origin,IdentityOrigin::IndependentNvidiaDriver),
        (kmt.at,kmt.origin,IdentityOrigin::WindowsKmt),
        (os.dxgi.at,os.dxgi.origin,IdentityOrigin::WindowsDxgi),
        (os.wddm.at,os.wddm.origin,IdentityOrigin::WindowsWddm),
    ])?;
    let n=native.data;let e=n.endpoint;
    if !worker_valid(expected)||e.worker!=expected{return Err(IdentityFault::WrongWorker);}
    if kmt.data.luid!=e.luid||!e.bdf.matches_kmt(*kmt.data){return Err(IdentityFault::WrongDevice);}
    let mut matches=driver.data.iter().filter(|r|r.uuid==e.uuid||r.bdf==e.bdf);
    let d=matches.next().ok_or(IdentityFault::Missing)?;
    if matches.next().is_some(){return Err(IdentityFault::Ambiguous);}
    if d.uuid!=e.uuid||d.bdf!=e.bdf{return Err(IdentityFault::WrongDevice);}
    if !d.blackwell_wddm_candidate(){return Err(IdentityFault::Unsupported);}
    let r=find_dxgi(os.dxgi.data,e.luid,0x10de,d.device,d.subsystem)?;
    let device=DeviceId{vendor:r.vendor,device:r.device,subsystem:r.subsystem,luid:e.luid,architecture:"sm_120".into(),uuid:Some(e.uuid.bytes())};
    Ok(make_observation(expected,native.at,os.dxgi.at.min(driver.at).min(kmt.at),os.wddm.at,device,e.free,e.total,n.budget,n.usage))
}
/// This optional HIP receipt extends existing native CAPACITY v1 with a
/// real native hipDeviceGetPCIBusId value. Its producer must actually read
/// the current selected device; the current v1 line itself lacks this field.
/// KMT corroborates the bus/device/function only; no independent PCI domain
/// proof exists for HIP here and none is claimed. No GPU-name assumptions.
pub struct StrictHipPostload{pub native:NativePostloadCapacity,pub native_bdf:PciBdf}
fn bind_hip_identity(enabled:bool,expected:WorkerKey,now:Instant,
    native:IdentityEvidence<'_,StrictHipPostload>,kmt:IdentityEvidence<'_,KmtAddress>,
    os:&IdentityInputs<'_>,
)->Result<DeviceObservation>{
    if !enabled{return Err(IdentityFault::Disabled);}
    verify_time(now,&[
        (native.at,native.origin,IdentityOrigin::OwnedNativeSocket),
        (kmt.at,kmt.origin,IdentityOrigin::WindowsKmt),
        (os.dxgi.at,os.dxgi.origin,IdentityOrigin::WindowsDxgi),
        (os.wddm.at,os.wddm.origin,IdentityOrigin::WindowsWddm),
    ])?;
    let n=&native.data.native;let d=&n.device;
    if !worker_valid(expected)||n.allocator.worker!=expected||n.dxgi.worker!=expected{return Err(IdentityFault::WrongWorker);}
    if d.vendor!=0x1002||d.architecture!="gfx1151"||d.uuid.is_some()||n.allocator.device!=*d||n.dxgi.luid!=d.luid||
        n.allocator.total_bytes==0||n.allocator.free_bytes>n.allocator.total_bytes||n.dxgi.budget_bytes==0||n.runtime_version==0||n.driver_version==0||
        kmt.data.luid!=d.luid||!native.data.native_bdf.matches_kmt(*kmt.data){return Err(IdentityFault::WrongDevice);}
    find_dxgi(os.dxgi.data,d.luid,d.vendor,d.device,d.subsystem)?;
    Ok(make_observation(expected,native.at,os.dxgi.at.min(kmt.at),os.wddm.at,d.clone(),n.allocator.free_bytes,n.allocator.total_bytes,n.dxgi.budget_bytes,n.dxgi.current_usage_bytes))
}
pub fn bind_hip(enabled:bool,expected:WorkerKey,now:Instant,
    native:IdentityEvidence<'_,StrictHipPostload>,kmt:IdentityEvidence<'_,KmtAddress>,os:IdentityInputs<'_>,
)->Result<DeviceObservation>{
    let h=bind_hip_identity(enabled,expected,now,native,kmt,&os)?;
    verify_wddm(expected,os.wddm.data,&[h.runtime.value.device.luid])?;
    Ok(h)
}
/// Same-process only. The current Snapshot contract cannot represent two
/// different workers as one PID, so separate owned HIP and CUDA processes
/// MUST NOT use this function or forge a shared WorkerKey.
pub fn bind_dual_same_worker(enabled:bool,expected:WorkerKey,now:Instant,
    hip:IdentityEvidence<'_,StrictHipPostload>,hip_kmt:IdentityEvidence<'_,KmtAddress>,
    cuda:IdentityEvidence<'_,NativeCudaPostload>,driver:IdentityEvidence<'_,[NvidiaIdentity]>,
    cuda_kmt:IdentityEvidence<'_,KmtAddress>,os:IdentityInputs<'_>,
)->Result<(DeviceObservation,DeviceObservation)>{
    let h=bind_hip_identity(enabled,expected,now,hip,hip_kmt,&os)?;
    let c=bind_cuda_identity(enabled,expected,now,cuda,driver,cuda_kmt,&os)?;
    // Ensure both native samples and KMT/driver observations are jointly
    // contemporaneous, not merely on either side of a common DXGI timestamp.
    verify_time(now,&[(hip.at,hip.origin,IdentityOrigin::OwnedNativeSocket),(hip_kmt.at,hip_kmt.origin,IdentityOrigin::WindowsKmt),
        (cuda.at,cuda.origin,IdentityOrigin::OwnedNativeSocket),(driver.at,driver.origin,IdentityOrigin::IndependentNvidiaDriver),
        (cuda_kmt.at,cuda_kmt.origin,IdentityOrigin::WindowsKmt),(os.dxgi.at,os.dxgi.origin,IdentityOrigin::WindowsDxgi),(os.wddm.at,os.wddm.origin,IdentityOrigin::WindowsWddm)])?;
    let (a,b)=(h.runtime.value.device.luid,c.runtime.value.device.luid);
    if a==b||hip.data.native_bdf==cuda.data.endpoint.bdf{return Err(IdentityFault::WrongDevice);}
    verify_wddm(expected,os.wddm.data,&[a,b])?;
    Ok((h,c))
}

#[cfg(windows)]
#[path="capacity_identity_windows.rs"]
pub mod windows;
#[cfg(test)]
#[path="capacity_identity_tests.rs"]
mod tests;
