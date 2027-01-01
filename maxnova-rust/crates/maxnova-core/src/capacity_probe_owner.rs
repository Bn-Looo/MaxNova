//! Early helper ownership fence. The controller independently proves that
//! the original Child is still in its exact private Job before spawning this
//! child. Inside helper, verify actual Windows parent/target relationships,
//! same candidate image and creation times, and that both processes are in
//! Jobs. Arbitrary user-shell invocation / arbitrary system PID is denied.
use crate::capacity_admission::Fault;
#[cfg(windows)]
mod win{
    use super::*;
    use windows_sys::Win32::{
        Foundation::{CloseHandle,GetLastError,HANDLE,INVALID_HANDLE_VALUE,FILETIME,WAIT_TIMEOUT,ERROR_NO_MORE_FILES},
        System::{Diagnostics::ToolHelp::{CreateToolhelp32Snapshot,Process32FirstW,Process32NextW,TH32CS_SNAPPROCESS,PROCESSENTRY32W},
            Threading::{OpenProcess,GetCurrentProcess,GetCurrentProcessId,GetProcessTimes,QueryFullProcessImageNameW,
                WaitForSingleObject,PROCESS_QUERY_LIMITED_INFORMATION,PROCESS_SYNCHRONIZE},
            JobObjects::IsProcessInJob}
    };
    use std::{os::windows::ffi::OsStringExt,path::PathBuf};
    struct Own(HANDLE);
    impl Drop for Own{fn drop(&mut self){unsafe{CloseHandle(self.0);}}}
    impl Own{
        fn open(pid:u32)->Result<Self,Fault>{
            let h=unsafe{OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION|PROCESS_SYNCHRONIZE,0,pid)};
            if h.is_null(){Err(Fault::WrongWorker)}else{Ok(Self(h))}
        }
    }
    fn created(h:HANDLE)->Result<u64,Fault>{
        unsafe{
            let(mut c,mut e,mut k,mut u):(FILETIME,FILETIME,FILETIME,FILETIME)=std::mem::zeroed();
            if GetProcessTimes(h,&mut c,&mut e,&mut k,&mut u)==0{return Err(Fault::WrongWorker);}
            Ok((u64::from(c.dwHighDateTime)<<32)|u64::from(c.dwLowDateTime))
        }
    }
    fn image(h:HANDLE)->Result<PathBuf,Fault>{
        let mut text=vec![0u16;32768];let mut n=text.len() as u32;
        if unsafe{QueryFullProcessImageNameW(h,0,text.as_mut_ptr(),&mut n)}==0||n==0||n as usize>=text.len(){return Err(Fault::WrongWorker);}
        std::fs::canonicalize(PathBuf::from(std::ffi::OsString::from_wide(&text[..n as usize]))).map_err(|_|Fault::WrongWorker)
    }
    fn in_job(h:HANDLE)->bool{
        let mut b=0;
        unsafe{IsProcessInJob(h,std::ptr::null_mut(),&mut b)!=0&&b!=0}
    }
    fn parents(a:u32,b:u32)->Result<(u32,u32),Fault>{
        unsafe{
            let h=CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS,0);
            if h==INVALID_HANDLE_VALUE||h.is_null(){return Err(Fault::WrongWorker);}
            let _guard=Own(h);
            let mut p:PROCESSENTRY32W=std::mem::zeroed();p.dwSize=std::mem::size_of::<PROCESSENTRY32W>() as u32;
            if Process32FirstW(h,&mut p)==0{return Err(Fault::WrongWorker);}
            let(mut x,mut y)=(None,None);
            loop{
                if p.th32ProcessID==a{if x.replace(p.th32ParentProcessID).is_some(){return Err(Fault::WrongWorker);}}
                if p.th32ProcessID==b{if y.replace(p.th32ParentProcessID).is_some(){return Err(Fault::WrongWorker);}}
                if Process32NextW(h,&mut p)==0{if GetLastError()!=ERROR_NO_MORE_FILES{return Err(Fault::WrongWorker);}break;}
            }
            Ok((x.ok_or(Fault::WrongWorker)?,y.ok_or(Fault::WrongWorker)?))
        }
    }
    pub(crate) struct Verified{parent:Own,target:Own}
    impl Verified{
        pub(crate) fn live(&self)->bool{
            unsafe{WaitForSingleObject(self.parent.0,0)==WAIT_TIMEOUT&&WaitForSingleObject(self.target.0,0)==WAIT_TIMEOUT}
        }
    }
    pub(crate) fn verify(pid:u32)->Result<Verified,Fault>{
        let claimed=std::env::var("MAXNOVA_CAPACITY_HELPER_PARENT_PID").ok().and_then(|v|v.parse::<u32>().ok()).ok_or(Fault::WrongWorker)?;
        let nonce=std::env::var("MAXNOVA_CAPACITY_HELPER_NONCE").map_err(|_|Fault::WrongWorker)?;
        if nonce.len()!=32||!nonce.bytes().all(|b|b.is_ascii_hexdigit())||nonce.bytes().all(|b|b==b'0'){
            return Err(Fault::WrongWorker);
        }
        let me=unsafe{GetCurrentProcessId()};
        if pid==0||pid==me||pid==claimed||claimed==0||claimed==me{return Err(Fault::WrongWorker);}
        let parent=Own::open(claimed)?;let target=Own::open(pid)?;
        let (pa,pb)=parents(me,pid)?;
        if pa!=claimed||pb!=claimed{return Err(Fault::WrongWorker);}
        let current=unsafe{GetCurrentProcess()};
        let my_image=image(current)?;
        if image(parent.0)?!=my_image {return Err(Fault::WrongWorker);}
        let worker_image=image(target.0)?;
        let name=worker_image.file_name().and_then(|x|x.to_str()).ok_or(Fault::WrongWorker)?.to_ascii_lowercase();
        if !(name.starts_with("maxnova-igpu-engine")&&name.ends_with(".exe")){return Err(Fault::WrongWorker);}
        let(pt,tt,mt)=(created(parent.0)?,created(target.0)?,created(current)?);
        if !(pt<tt && tt<mt)||!in_job(current)||!in_job(target.0){return Err(Fault::WrongWorker);}
        let proof=Verified{parent,target};
        if !proof.live(){return Err(Fault::WrongWorker);}
        Ok(proof)
    }
}
#[cfg(windows)]
pub(crate) use win::verify;
#[cfg(not(windows))]
pub(crate) struct Verified;
#[cfg(not(windows))]
impl Verified{pub(crate) fn live(&self)->bool{false}}
#[cfg(not(windows))]
pub(crate) fn verify(_pid:u32)->Result<Verified,Fault>{Err(Fault::WrongWorker)}
