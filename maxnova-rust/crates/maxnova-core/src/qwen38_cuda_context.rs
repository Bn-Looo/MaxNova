//! Private CUDA context/stream lifecycle shared by the Windows system-driver
//! loader and CPU failure-injection tests. No discovery or startup unless an
//! explicit unsafe, externally admitted private-worker entry calls create.
use crate::qwen38_cuda_forward::{CudaCleanupUnverified,CudaDriverFns};
use anyhow::{ensure,Result};
use std::ffi::c_void;

#[derive(Clone,Copy)]
pub(crate) struct ContextFns{
    pub init:unsafe extern "system" fn(u32)->i32,
    pub device_count:unsafe extern "system" fn(*mut i32)->i32,
    pub device_get:unsafe extern "system" fn(*mut i32,i32)->i32,
    pub ctx_create:unsafe extern "system" fn(*mut *mut c_void,u32,i32)->i32,
    pub ctx_destroy:unsafe extern "system" fn(*mut c_void)->i32,
    pub stream_create:unsafe extern "system" fn(*mut *mut c_void,u32)->i32,
    pub stream_destroy:unsafe extern "system" fn(*mut c_void)->i32,
}
fn checked(rc:i32,op:&str)->Result<()>{ensure!(rc==0,"CUDA {op} failed ({rc})");Ok(())}
pub(crate) struct OwnedContext{
    ctx_fns:ContextFns, driver:CudaDriverFns,
    pub(crate) context:*mut c_void,pub(crate) stream:*mut c_void,
    cleanup_error:Option<String>,
}
impl OwnedContext{
    /// # Safety
    /// Only in a verified private owned worker, with admitted physical
    /// NVIDIA UUID and trusted CUDA system driver APIs. Initializes CUDA,
    /// creates its OWN context/stream, never modifies an existing context.
    /// Caller must keep the driver library loaded and explicitly close after
    /// all owned allocations/modules have verified release.
    pub(crate) unsafe fn create(ctx_fns:ContextFns,driver:CudaDriverFns,expected:[u8;16])->Result<Self>{
        ensure!(expected!=[0;16],"missing authorized CUDA physical UUID");
        let mut s=Self{ctx_fns,driver,context:std::ptr::null_mut(),stream:std::ptr::null_mut(),cleanup_error:None};
        let result=(||->Result<()>{
            checked((ctx_fns.init)(0),"cuInit")?;
            let mut current=std::ptr::null_mut();
            checked((driver.ctx_get_current)(&mut current),"cuCtxGetCurrent")?;
            ensure!(current.is_null(),"private worker already has a current CUDA context; do not replace it");
            let mut count=0;
            checked((ctx_fns.device_count)(&mut count),"cuDeviceGetCount")?;
            ensure!((1..=64).contains(&count),"unverified CUDA device inventory");
            let mut chosen=None;
            for ordinal in 0..count {
                let mut dev=-1;let mut uuid=[0;16];
                checked((ctx_fns.device_get)(&mut dev,ordinal),"cuDeviceGet")?;
                checked((driver.device_get_uuid)(&mut uuid,dev),"cuDeviceGetUuid_v2")?;
                if uuid==expected {
                    ensure!(chosen.replace(dev).is_none(),"ambiguous CUDA UUID");
                }
            }
            let device=chosen.ok_or_else(||anyhow::anyhow!("authorized CUDA UUID absent"))?;
            let(mut major,mut minor)=(-1,-1);
            checked((driver.device_get_attribute)(&mut major,75,device),"CUDA capability major")?;
            checked((driver.device_get_attribute)(&mut minor,76,device),"CUDA capability minor")?;
            ensure!((major,minor)==(12,0),"authorized GPU is not sm_120");
            // CU_CTX_SCHED_AUTO=0; do not touch primary/shared context.
            let rc=(ctx_fns.ctx_create)(&mut s.context,0,device);
            if rc!=0{
                if !s.context.is_null(){return Err(s.fault(format!("cuCtxCreate_v2({rc}) returned ambiguous handle")));}
                checked(rc,"cuCtxCreate_v2")?;
            }
            if s.context.is_null(){return Err(s.fault("cuCtxCreate_v2 success without context"));}
            s.verify_current()?;
            let mut actual=-1;
            checked((driver.ctx_get_device)(&mut actual),"cuCtxGetDevice")?;
            let mut uuid=[0;16];
            checked((driver.device_get_uuid)(&mut uuid,actual),"cuDeviceGetUuid_v2")?;
            if actual!=device||uuid!=expected{return Err(s.fault("new context device/UUID not verified"));}
            // CU_STREAM_NON_BLOCKING=1, own stream; no device-wide sync/reset.
            let rc=(ctx_fns.stream_create)(&mut s.stream,1);
            if rc!=0{
                if !s.stream.is_null(){return Err(s.fault(format!("cuStreamCreate({rc}) returned ambiguous handle")));}
                checked(rc,"cuStreamCreate")?;
            }
            if s.stream.is_null(){return Err(s.fault("cuStreamCreate success without stream"));}
            Ok(())
        })();
        match result{
            Ok(())=>Ok(s),
            Err(e)=>match s.close_checked(){
                Ok(())=>Err(e),
                Err(c)=>Err(anyhow::Error::new(CudaCleanupUnverified(format!("{e:#}; context cleanup: {c:#}")))),
            }
        }
    }
    fn fault(&mut self,why:impl Into<String>)->anyhow::Error{
        anyhow::Error::new(CudaCleanupUnverified(self.cleanup_error.get_or_insert(why.into()).clone()))
    }
    fn verify_current(&self)->Result<()>{
        let mut current=std::ptr::null_mut();
        checked(unsafe{(self.driver.ctx_get_current)(&mut current)},"cuCtxGetCurrent")?;
        ensure!(!self.context.is_null()&&current==self.context,"not our owned current CUDA context");
        Ok(())
    }
    /// Only after all session memory/modules are known closed. Never destroy
    /// a context or stream if accounting, ownership or drain is unverified.
    pub(crate) fn close_checked(&mut self)->Result<()>{
        if let Some(e)=&self.cleanup_error{return Err(anyhow::Error::new(CudaCleanupUnverified(e.clone())));}
        if self.context.is_null()&&self.stream.is_null(){return Ok(());}
        if let Err(e)=self.verify_current(){return Err(self.fault(format!("context ownership: {e:#}")));}
        if !self.stream.is_null(){
            if let Err(e)=checked(unsafe{(self.driver.stream_synchronize)(self.stream)},"owned stream drain"){
                return Err(self.fault(e.to_string()));
            }
            let rc=unsafe{(self.ctx_fns.stream_destroy)(self.stream)};
            if rc!=0{return Err(self.fault(format!("cuStreamDestroy_v2 unverified ({rc})")));}
            self.stream=std::ptr::null_mut();
        }
        let rc=unsafe{(self.ctx_fns.ctx_destroy)(self.context)};
        if rc!=0{return Err(self.fault(format!("cuCtxDestroy_v2 unverified ({rc})")));}
        self.context=std::ptr::null_mut();
        let mut current=std::ptr::null_mut();
        if let Err(e)=checked(unsafe{(self.driver.ctx_get_current)(&mut current)},"post-destroy cuCtxGetCurrent"){
            return Err(self.fault(e.to_string()));
        }
        if !current.is_null(){return Err(self.fault("post-destroy CUDA context is not null"));}
        Ok(())
    }
    // No automatic destructor: the outer private-worker owner must first
    // verify its modules and arena cleanup, then close stream/context.
}

#[cfg(test)]
mod tests{
    use super::*;
    use std::sync::{Mutex,atomic::{AtomicU32,AtomicUsize,AtomicBool,Ordering}};
    const O:Ordering=Ordering::SeqCst;
    const UUID:[u8;16]=[7;16];
    static GUARD:Mutex<()>=Mutex::new(());
    static CURRENT:AtomicUsize=AtomicUsize::new(0);
    static SELECTED:AtomicU32=AtomicU32::new(99);
    static CREATE:AtomicU32=AtomicU32::new(0);
    static DESTROY:AtomicU32=AtomicU32::new(0);
    static STREAM_DESTROY:AtomicU32=AtomicU32::new(0);
    static DUPLICATE:AtomicBool=AtomicBool::new(false);
    static WRONG_CC:AtomicBool=AtomicBool::new(false);
    static STREAM_FAIL:AtomicBool=AtomicBool::new(false);
    static DRAIN_FAIL:AtomicBool=AtomicBool::new(false);
    static DESTROY_FAIL:AtomicBool=AtomicBool::new(false);
    fn reset(){
        CURRENT.store(0,O);SELECTED.store(99,O);CREATE.store(0,O);DESTROY.store(0,O);STREAM_DESTROY.store(0,O);
        DUPLICATE.store(false,O);WRONG_CC.store(false,O);STREAM_FAIL.store(false,O);DRAIN_FAIL.store(false,O);DESTROY_FAIL.store(false,O);
    }
    unsafe extern "system" fn init(_:u32)->i32{0}
    unsafe extern "system" fn count(p:*mut i32)->i32{*p=2;0}
    unsafe extern "system" fn get(p:*mut i32,n:i32)->i32{*p=n;0}
    unsafe extern "system" fn current(p:*mut *mut c_void)->i32{*p=CURRENT.load(O) as *mut c_void;0}
    unsafe extern "system" fn selected(p:*mut i32)->i32{*p=SELECTED.load(O) as i32;0}
    unsafe extern "system" fn uuid(p:*mut [u8;16],d:i32)->i32{*p=if d==1||DUPLICATE.load(O){UUID}else{[1;16]};0}
    unsafe extern "system" fn attr(p:*mut i32,k:i32,_:i32)->i32{*p=if k==75{if WRONG_CC.load(O){8}else{12}}else{0};0}
    unsafe extern "system" fn create(p:*mut *mut c_void,flags:u32,d:i32)->i32{
        if flags!=0{return 99;}SELECTED.store(d as u32,O);CREATE.fetch_add(1,O);CURRENT.store(3,O);*p=3usize as *mut c_void;0
    }
    unsafe extern "system" fn destroy(c:*mut c_void)->i32{
        if c as usize!=CURRENT.load(O){return 99;}DESTROY.fetch_add(1,O);
        if DESTROY_FAIL.load(O){return 6;}CURRENT.store(0,O);0
    }
    unsafe extern "system" fn stream_create(p:*mut *mut c_void,flags:u32)->i32{
        if flags!=1{return 99;}if STREAM_FAIL.load(O){return 1;}*p=5usize as *mut c_void;0
    }
    unsafe extern "system" fn stream_destroy(c:*mut c_void)->i32{if c as usize!=5{return 99;}STREAM_DESTROY.fetch_add(1,O);0}
    unsafe extern "system" fn sync(_:*mut c_void)->i32{if DRAIN_FAIL.load(O){4}else{0}}
    // Other driver table fields MUST never run in the context-only fixture.
    unsafe extern "system" fn meminfo(_:*mut usize,_:*mut usize)->i32{99}
    unsafe extern "system" fn module(_:*mut *mut c_void,_:*const c_void)->i32{99}
    unsafe extern "system" fn function(_:*mut *mut c_void,_:*mut c_void,_:*const std::ffi::c_char)->i32{99}
    unsafe extern "system" fn unload(_:*mut c_void)->i32{99}
    unsafe extern "system" fn alloc(_:*mut u64,_:usize)->i32{99}
    unsafe extern "system" fn free(_:u64)->i32{99}
    unsafe extern "system" fn zero(_:u64,_:u32,_:usize,_:*mut c_void)->i32{99}
    unsafe extern "system" fn htod(_:u64,_:*const c_void,_:usize)->i32{99}
    unsafe extern "system" fn dtoh(_:*mut c_void,_:u64,_:usize)->i32{99}
    unsafe extern "system" fn dtod(_:u64,_:u64,_:usize,_:*mut c_void)->i32{99}
    unsafe extern "system" fn launch(_:*mut c_void,_:u32,_:u32,_:u32,_:u32,_:u32,_:u32,_:u32,_:*mut c_void,_:*mut *mut c_void,_:*mut *mut c_void)->i32{99}
    fn open(uuid:[u8;16])->Result<OwnedContext>{
        let fns=ContextFns{init,device_count:count,device_get:get,ctx_create:create,ctx_destroy:destroy,
            stream_create,stream_destroy};
        let driver=CudaDriverFns{ctx_get_current:current,ctx_get_device:selected,device_get_uuid:self::uuid,
            device_get_attribute:attr,mem_get_info:meminfo,module_load_data:module,module_get_function:function,module_unload:unload,
            mem_alloc:alloc,mem_free:free,memset_d32_async:zero,memcpy_htod:htod,memcpy_dtoh:dtoh,memcpy_dtod_async:dtod,
            stream_synchronize:sync,launch_kernel:launch};
        unsafe{OwnedContext::create(fns,driver,uuid)}
    }
    #[test]
    fn cpu_context_substitute_exact_uuid_and_no_existing_context_takeover(){
        let _g=GUARD.lock().unwrap();
        reset();let mut c=open(UUID).unwrap();assert_eq!(SELECTED.load(O),1);
        assert_eq!(CREATE.load(O),1);c.close_checked().unwrap();c.close_checked().unwrap();
        assert_eq!((STREAM_DESTROY.load(O),DESTROY.load(O),CURRENT.load(O)),(1,1,0));
        reset();CURRENT.store(88,O);assert!(open(UUID).is_err());assert_eq!(CURRENT.load(O),88);assert_eq!(CREATE.load(O),0);
        reset();assert!(open([9;16]).is_err());assert_eq!(CREATE.load(O),0);
        reset();DUPLICATE.store(true,O);assert!(open(UUID).is_err());assert_eq!(CREATE.load(O),0);
        reset();WRONG_CC.store(true,O);assert!(open(UUID).is_err());assert_eq!(CREATE.load(O),0);
        reset();
    }
    #[test]
    fn cpu_context_substitute_stream_failure_checked_drain_and_destroy_latch(){
        let _g=GUARD.lock().unwrap();reset();
        STREAM_FAIL.store(true,O);assert!(open(UUID).is_err());
        assert_eq!((CREATE.load(O),DESTROY.load(O),STREAM_DESTROY.load(O),CURRENT.load(O)),(1,1,0,0));
        reset();let mut d=open(UUID).unwrap();DRAIN_FAIL.store(true,O);
        assert!(d.close_checked().unwrap_err().is::<CudaCleanupUnverified>());
        assert!(d.close_checked().unwrap_err().is::<CudaCleanupUnverified>());
        assert_eq!((STREAM_DESTROY.load(O),DESTROY.load(O)),(0,0));
        reset();let mut d=open(UUID).unwrap();DESTROY_FAIL.store(true,O);
        assert!(d.close_checked().unwrap_err().is::<CudaCleanupUnverified>());
        assert!(d.close_checked().unwrap_err().is::<CudaCleanupUnverified>());
        assert_eq!((STREAM_DESTROY.load(O),DESTROY.load(O)),(1,1));
        reset();let mut d=open(UUID).unwrap();CURRENT.store(77,O);
        assert!(d.close_checked().unwrap_err().is::<CudaCleanupUnverified>());
        assert_eq!(CURRENT.load(O),77);
        assert_eq!((STREAM_DESTROY.load(O),DESTROY.load(O)),(0,0));reset();
    }
}
