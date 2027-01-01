//! Read-only Windows DXGI physical adapter metadata, no D3D/HIP creation.
//! The controller's adapter-memory budget would be controller-process scope,
//! so this function deliberately does not expose it as owned worker capacity.
use crate::capacity_admission::{DeviceId,Fault};
#[derive(Debug,Clone,PartialEq,Eq)]
pub struct DxgiPhysicalRow{
    pub name:String,pub vendor:u16,pub device:u16,pub subsystem:u32,pub luid:[u8;8],
    pub software:bool,pub reported_dedicated:u64,pub reported_shared:u64,
}
pub fn match_amd_native(rows:&[DxgiPhysicalRow],actual:&DeviceId)->Result<DeviceId,Fault>{
    let mut m=rows.iter().filter(|r|r.luid==actual.luid);
    let r=m.next().ok_or(Fault::Missing)?;
    if m.next().is_some()||r.software||r.vendor!=0x1002||r.vendor!=actual.vendor||
        r.device==0||r.device!=actual.device||r.subsystem==0||r.subsystem!=actual.subsystem||
        r.luid==[0;8]||actual.uuid.is_some(){return Err(Fault::WrongDevice);}
    // Architecture is NOT supplied by DXGI; only actual runtime can establish
    // gfx1151. The independent OS identity check compares PCI and LUID.
    Ok(DeviceId{vendor:r.vendor,device:r.device,subsystem:r.subsystem,luid:r.luid,
        architecture:String::new(),uuid:None})
}
#[cfg(windows)]
pub fn adapter_rows()->Result<Vec<DxgiPhysicalRow>,Fault>{
    use core::ffi::c_void;
    use windows_sys::Win32::{Foundation::{FreeLibrary,HMODULE},System::LibraryLoader::{GetProcAddress,LoadLibraryExW,LOAD_LIBRARY_SEARCH_SYSTEM32}};
    #[repr(C)]struct Guid{a:u32,b:u16,c:u16,d:[u8;8]}
    #[repr(C)]struct Luid{low:u32,high:i32}
    #[repr(C)]struct Desc{
        name:[u16;128],vendor:u32,device:u32,subsystem:u32,revision:u32,
        dedicated_video:usize,dedicated_system:usize,shared_system:usize,luid:Luid,flags:u32,
    }
    const IID_FACTORY1:Guid=Guid{a:0x770aae78,b:0xf26f,c:0x4dba,d:[0xa8,0x29,0x25,0x3c,0x83,0xd1,0xb3,0x87]};
    struct Module(HMODULE);
    impl Drop for Module{fn drop(&mut self){unsafe{FreeLibrary(self.0);}}}
    struct Obj(*mut c_void);
    unsafe fn method(p:*mut c_void,i:usize)->*mut c_void{
        let v=*(p as *const *const *mut c_void);
        *v.add(i)
    }
    impl Drop for Obj{
        fn drop(&mut self){
            if !self.0.is_null(){
                unsafe{let f:unsafe extern "system" fn(*mut c_void)->u32=std::mem::transmute(method(self.0,2));f(self.0);}
            }
        }
    }
    unsafe{
        let path:Vec<u16>="dxgi.dll".encode_utf16().chain(Some(0)).collect();
        let m=LoadLibraryExW(path.as_ptr(),std::ptr::null_mut(),LOAD_LIBRARY_SEARCH_SYSTEM32);
        if m.is_null(){return Err(Fault::Missing);}
        let _module=Module(m);
        let proc=GetProcAddress(m,b"CreateDXGIFactory1\0".as_ptr()).ok_or(Fault::Missing)?;
        let create:unsafe extern "system" fn(*const Guid,*mut *mut c_void)->i32=std::mem::transmute(proc);
        let mut factory=Obj(std::ptr::null_mut());
        if create(&IID_FACTORY1,&mut factory.0)!=0||factory.0.is_null(){return Err(Fault::Missing);}
        // Official IDXGIFactory1::EnumAdapters1 and IDXGIAdapter1::GetDesc1.
        let enumerate:unsafe extern "system" fn(*mut c_void,u32,*mut *mut c_void)->i32=std::mem::transmute(method(factory.0,12));
        let mut rows=Vec::new();
        for i in 0..32{
            let mut a=Obj(std::ptr::null_mut());
            let hr=enumerate(factory.0,i,&mut a.0);
            if hr as u32==0x887a0002{return Ok(rows);}
            if hr!=0||a.0.is_null(){return Err(Fault::Missing);}
            let mut d:Desc=std::mem::zeroed();
            let get_desc:unsafe extern "system" fn(*mut c_void,*mut Desc)->i32=std::mem::transmute(method(a.0,10));
            if get_desc(a.0,&mut d)!=0{return Err(Fault::Missing);}
            let len=d.name.iter().position(|v|*v==0).ok_or(Fault::Missing)?;
            let name=String::from_utf16(&d.name[..len]).map_err(|_|Fault::Missing)?;
            let mut luid=[0u8;8];luid[..4].copy_from_slice(&d.luid.low.to_le_bytes());
            luid[4..].copy_from_slice(&d.luid.high.to_le_bytes());
            rows.push(DxgiPhysicalRow{name,vendor:u16::try_from(d.vendor).map_err(|_|Fault::WrongDevice)?,
                device:u16::try_from(d.device).map_err(|_|Fault::WrongDevice)?,subsystem:d.subsystem,luid,
                software:d.flags&2!=0,reported_dedicated:d.dedicated_video as u64,reported_shared:d.shared_system as u64});
        }
        Err(Fault::Missing)
    }
}
#[cfg(not(windows))]
pub fn adapter_rows()->Result<Vec<DxgiPhysicalRow>,Fault>{Err(Fault::Missing)}

#[cfg(test)]
mod tests{
    use super::*;
    fn row()->DxgiPhysicalRow{DxgiPhysicalRow{name:"AMD Radeon(TM) Graphics".into(),vendor:0x1002,device:0x1586,
        subsystem:0x01241002,luid:[8,6,1,0,0,0,0,0],software:false,reported_dedicated:1<<30,reported_shared:112<<30}}
    fn device()->DeviceId{let r=row();DeviceId{vendor:r.vendor,device:r.device,subsystem:r.subsystem,luid:r.luid,architecture:"gfx1151".into(),uuid:None}}
    #[test]fn exact_luid_and_pci_no_uma_alias_sum(){
        let r=row();let mut alias=r.clone();alias.luid=[9;8];let d=device();
        let matched=match_amd_native(&[r.clone(),alias],&d).unwrap();assert_eq!(matched.luid,d.luid);
        assert!(matched.architecture.is_empty()); // controller does not infer architecture
        assert_eq!(match_amd_native(&[r.clone(),r.clone()],&d),Err(Fault::WrongDevice));
        let mut wrong=r.clone();wrong.subsystem=1;assert_eq!(match_amd_native(&[wrong],&d),Err(Fault::WrongDevice));
        let mut soft=r;soft.software=true;assert_eq!(match_amd_native(&[soft],&d),Err(Fault::WrongDevice));
    }
}
