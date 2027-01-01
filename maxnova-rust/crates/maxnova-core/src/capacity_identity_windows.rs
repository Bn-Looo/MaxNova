//! Optional Windows-only read-only collectors for the identity contract.
//! No caller in the default product. Use KMT/driver inventory inside a
//! bounded private helper. DXGI budget MUST be sampled inside the actual
//! worker process, not in that helper. Never reserve video memory.
use super::*;
use std::{os::windows::ffi::OsStringExt,path::PathBuf,process::Command,os::windows::process::CommandExt};
use windows_sys::{
    Wdk::Graphics::Direct3D::{D3DKMTOpenAdapterFromLuid,D3DKMTQueryAdapterInfo,D3DKMTCloseAdapter,
        D3DKMT_OPENADAPTERFROMLUID,D3DKMT_QUERYADAPTERINFO,D3DKMT_ADAPTERADDRESS,D3DKMT_CLOSEADAPTER,
        KMTQAITYPE_ADAPTERADDRESS},
    Win32::{
        Foundation::{LUID,HMODULE,FreeLibrary},
        System::{SystemInformation::GetSystemDirectoryW,
            LibraryLoader::{LoadLibraryExW,GetProcAddress,GetModuleHandleW,GetModuleFileNameW,LOAD_LIBRARY_SEARCH_SYSTEM32}},
    }
};
fn win_luid(luid:[u8;8])->LUID{
    LUID{LowPart:u32::from_le_bytes(luid[..4].try_into().unwrap()),HighPart:i32::from_le_bytes(luid[4..].try_into().unwrap())}
}
fn bytes_luid(luid:LUID)->[u8;8]{
    let mut b=[0u8;8];b[..4].copy_from_slice(&luid.LowPart.to_le_bytes());b[4..].copy_from_slice(&luid.HighPart.to_le_bytes());b
}
fn system_dir()->Result<PathBuf>{
    let mut b=vec![0u16;32768];
    let n=unsafe{GetSystemDirectoryW(b.as_mut_ptr(),b.len() as u32)} as usize;
    if n==0||n>=b.len(){return Err(IdentityFault::Missing);}
    let p=PathBuf::from(std::ffi::OsString::from_wide(&b[..n]));
    if !p.is_absolute(){return Err(IdentityFault::Missing);}
    p.canonicalize().map_err(|_|IdentityFault::Missing)
}
fn same_path(a:&PathBuf,b:&PathBuf)->bool{
    match (a.to_str(),b.to_str()){(Some(x),Some(y))=>x.eq_ignore_ascii_case(y),_=>false}
}
fn system_file(name:&str)->Result<PathBuf>{
    let dir=system_dir()?;
    let p=dir.join(name).canonicalize().map_err(|_|IdentityFault::Missing)?;
    if !p.is_file()||p.parent().is_none_or(|x|!same_path(&x.to_path_buf(),&dir)){return Err(IdentityFault::Missing);}
    Ok(p)
}
/// Independent driver identity only, not current GPU memory headroom. Uses
/// existing checked private Job/time/output wrapper and fixed arguments.
pub fn query_nvidia_inventory(enabled:bool)->Result<Vec<NvidiaIdentity>>{
    if !enabled{return Err(IdentityFault::Disabled);}
    let exe=system_file("nvidia-smi.exe")?;
    let mut cmd=Command::new(exe);
    cmd.args([NVIDIA_IDENTITY_FIELDS,"--format=csv,noheader,nounits"]).creation_flags(0x08000000);
    for (k, def) in [
        ("SystemDrive", r"C:"),
        ("SystemRoot", r"C:\Windows"),
        ("WINDIR", r"C:\Windows"),
        ("ProgramData", r"C:\ProgramData"),
        ("ProgramFiles", r"C:\Program Files"),
    ] {
        if std::env::var_os(k).is_none() {
            cmd.env(k, def);
        }
    }
    let raw=crate::telemetry::bounded_capacity_probe_stdout(cmd,Duration::from_secs(3))
        .map_err(|e|if e=="driver_probe_cleanup_unverified"{IdentityFault::CleanupUnverified}else{IdentityFault::Missing})?;
    parse_nvidia_inventory(&raw)
}
/// Microsoft D3DKMT_ADAPTERADDRESS supplies PCI bus/device/function, NOT
/// domain. Close the KMT handle even on query failure. A cleanup failure
/// is distinct and must retire only this owned helper, not retry.
pub fn query_kmt_pci_address(enabled:bool,luid:[u8;8])->Result<KmtAddress>{
    if !enabled{return Err(IdentityFault::Disabled);}
    if luid==[0;8]{return Err(IdentityFault::Malformed);}
    unsafe{
        let mut open=D3DKMT_OPENADAPTERFROMLUID{AdapterLuid:win_luid(luid),hAdapter:0};
        let rc=D3DKMTOpenAdapterFromLuid(&mut open);
        if open.hAdapter==0{return Err(IdentityFault::NativeQuery);}
        let mut addr=D3DKMT_ADAPTERADDRESS{BusNumber:u32::MAX,DeviceNumber:u32::MAX,FunctionNumber:u32::MAX};
        let result=if rc==0{
            let mut q=D3DKMT_QUERYADAPTERINFO{hAdapter:open.hAdapter,Type:KMTQAITYPE_ADAPTERADDRESS,
                pPrivateDriverData:(&mut addr as *mut D3DKMT_ADAPTERADDRESS).cast(),PrivateDriverDataSize:std::mem::size_of::<D3DKMT_ADAPTERADDRESS>() as u32};
            D3DKMTQueryAdapterInfo(&mut q)
        }else{rc};
        if D3DKMTCloseAdapter(&D3DKMT_CLOSEADAPTER{hAdapter:open.hAdapter})!=0{return Err(IdentityFault::CleanupUnverified);}
        if result!=0{return Err(IdentityFault::NativeQuery);}
        KmtAddress::new(luid,addr.BusNumber,addr.DeviceNumber,addr.FunctionNumber)
    }
}

#[repr(C)]#[derive(Copy,Clone)]struct Guid{data1:u32,data2:u16,data3:u16,data4:[u8;8]}
const IID_FACTORY1:Guid=Guid{data1:0x770aae78,data2:0xf26f,data3:0x4dba,data4:[0xa8,0x29,0x25,0x3c,0x83,0xd1,0xb3,0x87]};
const IID_ADAPTER3:Guid=Guid{data1:0x645967a4,data2:0x1392,data3:0x4310,data4:[0xa7,0x98,0x80,0x53,0xce,0x3e,0x93,0xfd]};
#[repr(C)]struct Desc1{
    name:[u16;128],vendor:u32,device:u32,subsystem:u32,revision:u32,
    dedicated_video:usize,dedicated_system:usize,shared_system:usize,luid:LUID,flags:u32,
}
#[repr(C)]struct VideoMemoryInfo{budget:u64,current_usage:u64,available_for_reservation:u64,current_reservation:u64}
struct Interface(*mut c_void);
unsafe fn method(obj:*mut c_void,index:usize)->*mut c_void{
    unsafe{*(*(obj as *const *const *mut c_void)).add(index)}
}
impl Drop for Interface{
    fn drop(&mut self){if !self.0.is_null(){unsafe{
        let release:unsafe extern "system" fn(*mut c_void)->u32=std::mem::transmute(method(self.0,2));release(self.0);
    }}}
}
fn module_path(m:HMODULE)->Result<PathBuf>{
    let mut b=vec![0u16;32768];let n=unsafe{GetModuleFileNameW(m,b.as_mut_ptr(),b.len() as u32)} as usize;
    if n==0||n>=b.len(){return Err(IdentityFault::Missing);}
    PathBuf::from(std::ffi::OsString::from_wide(&b[..n])).canonicalize().map_err(|_|IdentityFault::Missing)
}
/// IDXGIAdapter3::QueryVideoMemoryInfo(node 0, LOCAL), no D3D device.
/// The process check prevents supplying arbitrary external PID budgets.
/// The returned scope is the current process; the caller must independently
/// be the verified native worker (not controller/helper), and bind its
/// actual context before using this observation.
pub fn query_current_process_local_budget(enabled:bool,worker:WorkerKey,luid:[u8;8])->Result<WorkerLocalDxgiBudget>{
    if !enabled{return Err(IdentityFault::Disabled);}
    if !worker_valid(worker)||worker.pid!=std::process::id(){return Err(IdentityFault::WrongWorker);}
    if luid==[0;8]{return Err(IdentityFault::Malformed);}
    let at=Instant::now();
    let expected=system_file("dxgi.dll")?;
    let wide:Vec<u16>="dxgi.dll".encode_utf16().chain(Some(0)).collect();
    unsafe{
        let existing=GetModuleHandleW(wide.as_ptr());
        if !existing.is_null()&&!same_path(&module_path(existing)?,&expected){return Err(IdentityFault::WrongDevice);}
        let m=LoadLibraryExW(wide.as_ptr(),std::ptr::null_mut(),LOAD_LIBRARY_SEARCH_SYSTEM32);
        if m.is_null(){return Err(IdentityFault::Missing);}
        // All COM objects in this closure are released before unloading our DLL ref.
        let result=(||->Result<DxgiBudget>{
            if !same_path(&module_path(m)?,&expected){return Err(IdentityFault::WrongDevice);}
            let proc=GetProcAddress(m,b"CreateDXGIFactory1\0".as_ptr()).ok_or(IdentityFault::Missing)?;
            let create:unsafe extern "system" fn(*const Guid,*mut *mut c_void)->i32=std::mem::transmute(proc);
            let mut factory=Interface(std::ptr::null_mut());
            if create(&IID_FACTORY1,&mut factory.0)!=0||factory.0.is_null(){return Err(IdentityFault::NativeQuery);}
            let enumerate:unsafe extern "system" fn(*mut c_void,u32,*mut *mut c_void)->i32=std::mem::transmute(method(factory.0,12));
            let mut found=None;
            for i in 0..=MAX_INVENTORY as u32{
                let mut a=Interface(std::ptr::null_mut());
                let rc=enumerate(factory.0,i,&mut a.0);
                if rc as u32==0x887a0002{return found.ok_or(IdentityFault::Missing);}
                if rc!=0||a.0.is_null()||i==MAX_INVENTORY as u32{return Err(IdentityFault::NativeQuery);}
                let mut desc:Desc1=std::mem::zeroed();
                let get_desc:unsafe extern "system" fn(*mut c_void,*mut Desc1)->i32=std::mem::transmute(method(a.0,10));
                if get_desc(a.0,&mut desc)!=0{return Err(IdentityFault::NativeQuery);}
                if bytes_luid(desc.luid)!=luid{continue;}
                if found.is_some(){return Err(IdentityFault::Ambiguous);}
                if desc.flags&2!=0||!matches!(desc.vendor,0x1002|0x10de)||desc.device==0||desc.subsystem==0{return Err(IdentityFault::WrongDevice);}
                let query:unsafe extern "system" fn(*mut c_void,*const Guid,*mut *mut c_void)->i32=std::mem::transmute(method(a.0,0));
                let mut a3=Interface(std::ptr::null_mut());
                if query(a.0,&IID_ADAPTER3,&mut a3.0)!=0||a3.0.is_null(){return Err(IdentityFault::Missing);}
                // COM slots: IUnknown(3)+IDXGIObject(4)+Adapter(3)+Adapter1(1)+
                // Adapter2(1)+Adapter3 two registration methods => slot 14.
                let get_mem:unsafe extern "system" fn(*mut c_void,u32,i32,*mut VideoMemoryInfo)->i32=std::mem::transmute(method(a3.0,14));
                let mut mem=VideoMemoryInfo{budget:0,current_usage:0,available_for_reservation:0,current_reservation:0};
                if get_mem(a3.0,0,0,&mut mem)!=0||mem.budget==0{return Err(IdentityFault::NativeQuery);}
                found=Some(DxgiBudget{worker,luid,budget_bytes:mem.budget,current_usage_bytes:mem.current_usage});
            }
            Err(IdentityFault::Missing)
        })();
        if FreeLibrary(m)==0{return Err(IdentityFault::CleanupUnverified);}
        Ok(WorkerLocalDxgiBudget{budget:result?,at})
    }
}
