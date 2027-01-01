//! Explicit Windows-only Qwen3.8 experiment worker: real system32 NVIDIA
//! CUDA driver DLL with exact symbols and private context/stream ownership.
//! Normal model admission remains disabled. NONE of these calls run unless
//! a separate authorized private process invokes unsafe open_authorized.
use crate::qwen38_cuda_context::{ContextFns,OwnedContext};
use crate::qwen38_cuda_forward::{CudaCleanupUnverified,CudaDriverFns,CudaTextSession};
use crate::qwen38_text_model::{Qwen38WeightReader,ReadBudget};
use anyhow::{ensure,Result};
use std::{ffi::{c_char,c_void,OsString},os::windows::ffi::{OsStrExt,OsStringExt},path::PathBuf};

const DLL_LOAD_DIR:u32=0x00000100;
const SYSTEM32_ONLY:u32=0x00000800;
#[link(name="kernel32")]
extern "system"{
    fn GetSystemDirectoryW(buffer:*mut u16,size:u32)->u32;
    fn GetModuleFileNameW(module:*mut c_void,buffer:*mut u16,size:u32)->u32;
    fn GetModuleHandleW(name:*const u16)->*mut c_void;
    fn LoadLibraryExW(name:*const u16,file:*mut c_void,flags:u32)->*mut c_void;
    fn GetProcAddress(module:*mut c_void,name:*const c_char)->*mut c_void;
    fn FreeLibrary(module:*mut c_void)->i32;
}
fn wide(s:&std::ffi::OsStr)->Vec<u16>{s.encode_wide().chain(std::iter::once(0)).collect()}
fn system_dll_path()->Result<PathBuf>{
    let mut buf=vec![0u16;32768];
    let n=unsafe{GetSystemDirectoryW(buf.as_mut_ptr(),buf.len() as u32)} as usize;
    ensure!(n>0&&n<buf.len(),"cannot determine Windows system directory");
    let dir=PathBuf::from(OsString::from_wide(&buf[..n]));
    ensure!(dir.is_absolute()&&dir.is_dir(),"system directory invalid");
    let p=dir.join("nvcuda.dll");
    ensure!(p.is_file(),"system NVIDIA CUDA driver missing");
    Ok(p)
}
fn module_path(module:*mut c_void)->Result<PathBuf>{
    let mut buf=vec![0u16;32768];
    let n=unsafe{GetModuleFileNameW(module,buf.as_mut_ptr(),buf.len() as u32)} as usize;
    ensure!(n>0&&n<buf.len(),"cannot verify loaded CUDA module path");
    Ok(PathBuf::from(OsString::from_wide(&buf[..n])))
}
fn same_module(module:*mut c_void,expected:&PathBuf)->Result<()>{
    let loaded=module_path(module)?.canonicalize()?;
    let target=expected.canonicalize()?;
    ensure!(loaded.as_os_str().to_string_lossy().eq_ignore_ascii_case(&target.as_os_str().to_string_lossy()),
        "loaded CUDA driver is not the Windows system DLL");
    Ok(())
}
struct SystemCudaLibrary{handle:*mut c_void}
impl SystemCudaLibrary{
    fn load()->Result<Self>{
        ensure!(std::mem::size_of::<usize>()==8,"CUDA x64 only");
        let expected=system_dll_path()?;
        let stem=wide(std::ffi::OsStr::new("nvcuda.dll"));
        let existing=unsafe{GetModuleHandleW(stem.as_ptr())};
        // Windows loader may reuse a module with the same basename. Refuse
        // a preexisting non-system module BEFORE requesting another load.
        if !existing.is_null(){same_module(existing,&expected)?;}
        let path=wide(expected.as_os_str());
        let module=unsafe{LoadLibraryExW(path.as_ptr(),std::ptr::null_mut(),DLL_LOAD_DIR|SYSTEM32_ONLY)};
        ensure!(!module.is_null(),"system CUDA driver load failed: {}",std::io::Error::last_os_error());
        if let Err(e)=same_module(module,&expected){
            let ok=unsafe{FreeLibrary(module)};
            if ok==0{return Err(anyhow::Error::new(CudaCleanupUnverified(format!("{e:#}; CUDA DLL release unverified"))));}
            return Err(e);
        }
        Ok(Self{handle:module})
    }
    // All symbols below are exact names and CUDAAPI ABI types from the
    // official version-matched cuda.h; no name guessing or fallback provider.
    unsafe fn sym<T:Copy>(&self,n:&[u8])->Result<T>{
        let c=std::ffi::CStr::from_bytes_with_nul(n)?;
        let f=GetProcAddress(self.handle,c.as_ptr());
        ensure!(!f.is_null(),"system CUDA driver missing {}",c.to_string_lossy());
        ensure!(std::mem::size_of::<T>()==std::mem::size_of_val(&f),"CUDA FFI pointer width");
        Ok(std::mem::transmute_copy(&f))
    }
    fn tables(&self)->Result<(ContextFns,CudaDriverFns)>{
        unsafe{Ok((ContextFns{
            init:self.sym(b"cuInit\0")?,device_count:self.sym(b"cuDeviceGetCount\0")?,
            device_get:self.sym(b"cuDeviceGet\0")?,ctx_create:self.sym(b"cuCtxCreate_v2\0")?,
            ctx_destroy:self.sym(b"cuCtxDestroy_v2\0")?,stream_create:self.sym(b"cuStreamCreate\0")?,
            stream_destroy:self.sym(b"cuStreamDestroy_v2\0")?,
        },CudaDriverFns{
            ctx_get_current:self.sym(b"cuCtxGetCurrent\0")?,ctx_get_device:self.sym(b"cuCtxGetDevice\0")?,
            device_get_uuid:self.sym(b"cuDeviceGetUuid_v2\0")?,device_get_attribute:self.sym(b"cuDeviceGetAttribute\0")?,
            mem_get_info:self.sym(b"cuMemGetInfo_v2\0")?,module_load_data:self.sym(b"cuModuleLoadData\0")?,
            module_get_function:self.sym(b"cuModuleGetFunction\0")?,module_unload:self.sym(b"cuModuleUnload\0")?,
            mem_alloc:self.sym(b"cuMemAlloc_v2\0")?,mem_free:self.sym(b"cuMemFree_v2\0")?,
            memset_d32_async:self.sym(b"cuMemsetD32Async\0")?,memcpy_htod:self.sym(b"cuMemcpyHtoD_v2\0")?,
            memcpy_dtoh:self.sym(b"cuMemcpyDtoH_v2\0")?,memcpy_dtod_async:self.sym(b"cuMemcpyDtoDAsync_v2\0")?,
            stream_synchronize:self.sym(b"cuStreamSynchronize\0")?,launch_kernel:self.sym(b"cuLaunchKernel\0")?,
        }))}
    }
    fn release_checked(&mut self)->Result<()>{
        if self.handle.is_null(){return Ok(());}
        let h=std::mem::replace(&mut self.handle,std::ptr::null_mut());
        if unsafe{FreeLibrary(h)}==0{
            return Err(anyhow::Error::new(CudaCleanupUnverified(format!("system CUDA DLL release unverified: {}",std::io::Error::last_os_error()))));
        }
        Ok(())
    }
    // Explicit release only. Uncertain context/stream/module state requires
    // owned process exit, NOT unloading DLL code used by pending work.
}
/// Owns only its own CUDA context, stream and CUBIN session. A caller must
/// run in a separately contained private worker process. No process-global
/// shared primary context, no driver/TDP/registry change, no GPU0 fallback.
pub struct OwnedWindowsCudaWorker{
    library:Option<SystemCudaLibrary>,context:Option<OwnedContext>,session:Option<CudaTextSession>,
    cleanup_error:Option<String>,
}
impl OwnedWindowsCudaWorker{
    /// # Safety
    /// Only an externally authorized candidate native worker may call this:
    /// fresh private Windows Job process, real trusted telemetry+UUID binding,
    /// no active hardware safety latch, valid artifact build receipts and
    /// exact cubin hashes. Never called from normal model routing. The caller
    /// must close_checked and require owned process exit if cleanup uncertain.
    pub unsafe fn open_authorized(uuid:[u8;16],capacity:u32,gemv:&[u8],gemv_sha:[u8;32],
        state:&[u8],state_sha:[u8;32])->Result<Self>{
        // Validate before touching CUDA. Full cubin digest check is repeated
        // by CudaTextSession before actual cuModuleLoadData.
        use sha2::{Digest,Sha256};
        ensure!(uuid!=[0;16]&&(1..=4096).contains(&capacity),"missing external UUID/context approval");
        for (b,h) in [(gemv,gemv_sha),(state,state_sha)]{
            ensure!((64..=64*1024*1024).contains(&b.len())&&b.starts_with(b"\x7fELF") &&
                <[u8;32]>::from(Sha256::digest(b))==h,"unapproved CUBIN input");
        }
        let mut s=Self{library:Some(SystemCudaLibrary::load()?),context:None,session:None,cleanup_error:None};
        let result=(||->Result<()>{
            let (context_fns,driver)=s.library.as_ref().ok_or_else(||anyhow::anyhow!("driver missing"))?.tables()?;
            let context=OwnedContext::create(context_fns,driver,uuid)?;
            s.context=Some(context);
            let c=s.context.as_ref().ok_or_else(||anyhow::anyhow!("owned context missing"))?;
            let session=CudaTextSession::new_in_verified_context(driver,c.context,c.stream,uuid,capacity,gemv,gemv_sha,state,state_sha)?;
            s.session=Some(session);Ok(())
        })();
        match result{
            Ok(())=>Ok(s),
            Err(e) if e.is::<CudaCleanupUnverified>()=>Err(s.fault(e.to_string())),
            Err(e)=>match s.close_checked(){Ok(())=>Err(e),Err(c)=>Err(anyhow::Error::new(CudaCleanupUnverified(format!("{e:#}; worker cleanup: {c:#}"))))}
        }
    }
    fn fault(&mut self,why:impl Into<String>)->anyhow::Error{
        anyhow::Error::new(CudaCleanupUnverified(self.cleanup_error.get_or_insert(why.into()).clone()))
    }
    pub fn step(&mut self,token:u32,reader:&Qwen38WeightReader,budget:&mut ReadBudget)->Result<Vec<f32>>{
        ensure!(self.cleanup_error.is_none(),"CUDA worker cleanup unresolved");
        let result=self.session.as_mut().ok_or_else(||anyhow::anyhow!("closed CUDA worker"))?.step(token,reader,budget);
        match result{
            Err(e) if e.is::<CudaCleanupUnverified>()=>Err(self.fault(e.to_string())),
            other=>other,
        }
    }
    pub fn close_checked(&mut self)->Result<()>{
        if let Some(e)=&self.cleanup_error{return Err(anyhow::Error::new(CudaCleanupUnverified(e.clone())));}
        if let Some(s)=self.session.as_mut(){
            if let Err(e)=s.close_checked(){return Err(self.fault(format!("session cleanup: {e:#}")));}
        }
        self.session.take();
        if let Some(c)=self.context.as_mut(){
            if let Err(e)=c.close_checked(){return Err(self.fault(format!("context cleanup: {e:#}")));}
        }
        self.context.take();
        if let Some(d)=self.library.as_mut(){
            if let Err(e)=d.release_checked(){return Err(self.fault(e.to_string()));}
        }
        self.library.take();
        Ok(())
    }
}
impl Drop for OwnedWindowsCudaWorker{
    fn drop(&mut self){
        if self.cleanup_error.is_none(){let _=self.close_checked();}
        if self.cleanup_error.is_some(){
            // CudaTextSession Drop must not retry a session whose parent is
            // quarantined. Driver DLL stays loaded until owned process exit.
            if let Some(s)=self.session.take(){std::mem::forget(s);}
            if let Some(c)=self.context.take(){std::mem::forget(c);}
            if let Some(d)=self.library.take(){std::mem::forget(d);}
        }
    }
}
