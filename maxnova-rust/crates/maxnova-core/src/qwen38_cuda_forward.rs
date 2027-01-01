//! Real device operator invocation plan for all Qwen3.8 main-text layers.
//! Uses actual compiled SM120 entry points and explicit checked allocations.
//! No runtime route registered. Unsafe driver invocation requires a separately
//! owned/admitted real CUDA context, exact modules and verified allocations.
//! GPU execution remains unverified; CPU graph/ABI tests are not GPU runs.

use crate::qwen38_cuda_gemv::{tensor_geometry,KERNEL_ENTRY};
use crate::qwen38_shape_adapter::expected_tensor_shapes;
use crate::qwen38_text_model::{Qwen38WeightReader,ReadBudget};
use anyhow::{ensure,Context,Result};
use serde::Serialize;
use std::collections::{BTreeMap,BTreeSet};
use std::ffi::c_void;

const H:u32=5120;const FF:u32=17408;const VOCAB:u32=248320;
const CW:u32=10240;const QK:u32=4096;const VW:u32=6144;const KV:u32=1024;
const CONV:u32=CW*4;const REC:u32=48*128*128;
const LAYERS:u8=64;
const BLOCK:u32=256;
const DEVICE_RESERVE:u64=1536*1024*1024;

#[derive(Clone,Copy,Debug,PartialEq,Eq,PartialOrd,Ord,Serialize)]
pub enum StateKind{Conv,Recurrent,Key,Value}
#[derive(Clone,Copy,Debug,PartialEq,Eq,PartialOrd,Ord,Serialize)]
pub enum Slot{X,N,Mixed,Residual,Gate,Up,Mid,Qkv,Z,A,B,Convolved,Qk,GdnOut,
    QGate,K,V,Query,AttnGate,Attn,Hidden,Logits}
impl Slot{
    fn elements(self)->u32{match self{
        Self::X|Self::N|Self::Mixed|Self::Residual|Self::Hidden=>H,
        Self::Gate|Self::Up|Self::Mid=>FF,
        Self::Qkv|Self::Convolved=>CW,
        Self::Z|Self::GdnOut|Self::Query|Self::AttnGate|Self::Attn=>VW,
        Self::A|Self::B=>48,
        Self::Qk=>QK,Self::QGate=>2*VW,Self::K|Self::V=>KV,Self::Logits=>VOCAB,
    }}
}
const SLOTS:[Slot;22]=[Slot::X,Slot::N,Slot::Mixed,Slot::Residual,Slot::Gate,Slot::Up,Slot::Mid,
    Slot::Qkv,Slot::Z,Slot::A,Slot::B,Slot::Convolved,Slot::Qk,Slot::GdnOut,Slot::QGate,
    Slot::K,Slot::V,Slot::Query,Slot::AttnGate,Slot::Attn,Slot::Hidden,Slot::Logits];

#[derive(Clone,Copy,Debug,PartialEq,Eq,Serialize)]
pub enum ReceiptKind{Gemv,Other}
#[derive(Clone,Debug,PartialEq,Eq,Serialize)]
pub enum Arg{
    Weight{tensor:String,offset_bytes:u64,bytes:u64},
    Scratch(Slot),
    // Device pointer to candidate bank at this element offset.
    Candidate{layer:u8,kind:StateKind,element_offset:u32},
    U32(u32),Receipt(ReceiptKind),
}
#[derive(Clone,Debug,Serialize)]
pub struct Call{
    pub entry:&'static str,pub grid:u32,pub block:u32,pub args:Vec<Arg>,
    pub receipt:ReceiptKind,pub expected_completed:u32,
}
#[derive(Clone,Debug,Serialize)]
pub enum Command{CopyState{layer:u8,kind:StateKind,bytes:u64},Kernel(Call)}
#[derive(Clone,Debug,Serialize)]
pub struct ForwardGraph{
    pub position:u32,pub capacity:u32,pub token:u32,
    pub commands:Vec<Command>,pub weight_bytes:u64,pub staging_bytes:u64,
    pub expected_gemv_rows:u32,pub expected_other_ctas:u32,
    pub scratch_bytes:u64,pub two_bank_state_bytes:u64,
    pub stage:&'static str,pub loadable:bool,
}
fn p(layer:u8,s:&str)->String{format!("model.language_model.layers.{layer}.{s}")}
fn sk(s:Slot)->Arg{Arg::Scratch(s)}
fn state(layer:u8,kind:StateKind,element_offset:u32)->Arg{Arg::Candidate{layer,kind,element_offset}}
fn state_elems(kind:StateKind,capacity:u32)->u64{match kind{
    StateKind::Conv=>u64::from(CONV),StateKind::Recurrent=>u64::from(REC),
    StateKind::Key|StateKind::Value=>u64::from(capacity)*u64::from(KV),
}}
fn layer_has(layer:u8,kind:StateKind)->bool{layer<LAYERS && ((layer%4==3)==matches!(kind,StateKind::Key|StateKind::Value))}
fn align16(n:u64)->Result<u64>{Ok(n.checked_add(15).context("staging alignment overflow")?&!15)}
struct Builder{
    commands:Vec<Command>,weights:BTreeMap<String,Vec<u64>>,used:BTreeSet<String>,
    read:u64,staging:u64,gemv:u32,ctas:u32,
}
impl Builder{
    fn weight(&mut self,n:String)->Result<Arg>{
        let dims=self.weights.get(&n).context("unknown exact tensor")?;
        let bytes=dims.iter().try_fold(2u64,|a,b|a.checked_mul(*b)).context("tensor bytes overflow")?;
        self.weight_range(n,0,bytes)
    }
    fn weight_range(&mut self,n:String,offset:u64,bytes:u64)->Result<Arg>{
        let d=self.weights.get(&n).context("unknown exact tensor")?;
        let total=d.iter().try_fold(2u64,|a,b|a.checked_mul(*b)).context("tensor bytes overflow")?;
        ensure!(bytes>0 && bytes%2==0 && offset%2==0 && offset.checked_add(bytes).is_some_and(|end|end<=total),"invalid weight range");
        ensure!(self.used.insert(n.clone()),"duplicate weight in token graph");
        self.read=self.read.checked_add(bytes).context("payload bytes overflow")?;
        Ok(Arg::Weight{tensor:n,offset_bytes:offset,bytes})
    }
    fn launch(&mut self,entry:&'static str,grid:u32,mut args:Vec<Arg>)->Result<()>{
        let mut stage=0;
        for a in &args{if let Arg::Weight{bytes,..}=a{
            stage=align16(stage)?.checked_add(*bytes).context("staging overflow")?;
        }}
        self.staging=self.staging.max(stage);
        self.ctas=self.ctas.checked_add(grid).context("CTA count overflow")?;
        args.push(Arg::Receipt(ReceiptKind::Other));
        self.commands.push(Command::Kernel(Call{entry,grid,block:BLOCK,args,receipt:ReceiptKind::Other,expected_completed:grid}));
        Ok(())
    }
    fn gemv(&mut self,n:String,x:Slot,y:Slot)->Result<()>{
        let (r,c)=tensor_geometry(&n)?;
        ensure!(x.elements()==c && y.elements()==r,"projection scratch width mismatch: {n}");
        let w=self.weight(n)?;
        if let Arg::Weight{bytes,..}=w{self.staging=self.staging.max(bytes);}
        self.gemv=self.gemv.checked_add(r).context("gemv row count overflow")?;
        self.commands.push(Command::Kernel(Call{entry:KERNEL_ENTRY,grid:r.div_ceil(4),block:128,
            args:vec![w,sk(x),sk(y),Arg::Receipt(ReceiptKind::Gemv),Arg::U32(r),Arg::U32(c)],
            receipt:ReceiptKind::Gemv,expected_completed:r}));
        Ok(())
    }
    fn rms(&mut self,n:String,x:Slot,y:Slot)->Result<()>{
        let w=self.weight(n)?;
        self.launch("qwen38_rms_bf16",1,vec![sk(x),w,sk(y),Arg::U32(H)])
    }
    fn finite(&mut self,a:Arg,count:u32)->Result<()>{
        ensure!(count>0,"zero finite extent");
        self.launch("qwen38_finite_scan",count.div_ceil(BLOCK),vec![a,Arg::U32(count)])
    }
}
/// Every real text weight is used exactly once in the full 64-layer schedule.
/// The selected embedding row alone is staged. All state mutations target
/// the candidate bank and all real kernel parameter positions are explicit.
pub fn graph(token:u32,position:u32,capacity:u32)->Result<ForwardGraph>{
    ensure!(capacity>0&&capacity<=4096&&position<capacity&&token<VOCAB&&
        !matches!(token,248053|248054|248056|248057),"text-only token/position unsupported");
    let weights=expected_tensor_shapes().into_iter().filter(|(k,_)|k.starts_with("model.language_model.")||k=="lm_head.weight").collect::<BTreeMap<_,_>>();
    let mut b=Builder{commands:vec![],weights,used:BTreeSet::new(),read:0,staging:0,gemv:0,ctas:0};
    // Copy live state into the candidate bank before any writes. Empty KV
    // has count zero and doesn't read uninitialized memory.
    for layer in 0..LAYERS{
        let kinds=if layer%4==3 {[StateKind::Key,StateKind::Value]}else{[StateKind::Conv,StateKind::Recurrent]};
        for kind in kinds{
            let elems=if matches!(kind,StateKind::Key|StateKind::Value){u64::from(position)*u64::from(KV)}else{state_elems(kind,capacity)};
            b.commands.push(Command::CopyState{layer,kind,bytes:elems*4});
        }
    }
    let emb=b.weight_range("model.language_model.embed_tokens.weight".into(),u64::from(token)*u64::from(H)*2,u64::from(H)*2)?;
    b.launch("qwen38_embed_row_bf16",H.div_ceil(BLOCK),vec![emb,sk(Slot::X)])?;
    for l in 0..LAYERS{
        b.rms(p(l,"input_layernorm.weight"),Slot::X,Slot::N)?;
        if l%4!=3{
            for (n,o) in [("in_proj_qkv.weight",Slot::Qkv),("in_proj_z.weight",Slot::Z),("in_proj_a.weight",Slot::A),("in_proj_b.weight",Slot::B)]{
                b.gemv(p(l,&format!("linear_attn.{n}")),Slot::N,o)?;
            }
            let w=b.weight(p(l,"linear_attn.conv1d.weight"))?;
            b.launch("qwen38_gdn_conv4",CW.div_ceil(BLOCK),vec![sk(Slot::Qkv),w,state(l,StateKind::Conv,0),sk(Slot::Convolved)])?;
            b.launch("qwen38_gdn_qk_l2",32,vec![sk(Slot::Convolved),sk(Slot::Qk)])?;
            let a=b.weight(p(l,"linear_attn.A_log"))?;
            let d=b.weight(p(l,"linear_attn.dt_bias"))?;
            let n=b.weight(p(l,"linear_attn.norm.weight"))?;
            b.launch("qwen38_gdn_recurrent_gate",48,vec![sk(Slot::Qk),sk(Slot::Convolved),sk(Slot::A),
                sk(Slot::B),sk(Slot::Z),a,d,n,state(l,StateKind::Recurrent,0),sk(Slot::GdnOut)])?;
            b.finite(state(l,StateKind::Conv,0),CONV)?;
            b.finite(state(l,StateKind::Recurrent,0),REC)?;
            b.gemv(p(l,"linear_attn.out_proj.weight"),Slot::GdnOut,Slot::Mixed)?;
        }else{
            b.gemv(p(l,"self_attn.q_proj.weight"),Slot::N,Slot::QGate)?;
            b.gemv(p(l,"self_attn.k_proj.weight"),Slot::N,Slot::K)?;
            b.gemv(p(l,"self_attn.v_proj.weight"),Slot::N,Slot::V)?;
            let qn=b.weight(p(l,"self_attn.q_norm.weight"))?;
            b.launch("qwen38_gqa_query",24,vec![sk(Slot::QGate),qn,Arg::U32(position),sk(Slot::Query),sk(Slot::AttnGate)])?;
            let kn=b.weight(p(l,"self_attn.k_norm.weight"))?;
            b.launch("qwen38_gqa_append_kv",4,vec![sk(Slot::K),sk(Slot::V),kn,Arg::U32(position),Arg::U32(capacity),
                state(l,StateKind::Key,0),state(l,StateKind::Value,0)])?;
            b.finite(state(l,StateKind::Key,position*KV),KV)?;
            b.finite(state(l,StateKind::Value,position*KV),KV)?;
            b.launch("qwen38_gqa_causal",24,vec![sk(Slot::Query),sk(Slot::AttnGate),state(l,StateKind::Key,0),
                state(l,StateKind::Value,0),Arg::U32(position),Arg::U32(capacity),sk(Slot::Attn)])?;
            b.gemv(p(l,"self_attn.o_proj.weight"),Slot::Attn,Slot::Mixed)?;
        }
        b.launch("qwen38_residual",H.div_ceil(BLOCK),vec![sk(Slot::X),sk(Slot::Mixed),sk(Slot::Residual),Arg::U32(H)])?;
        b.rms(p(l,"post_attention_layernorm.weight"),Slot::Residual,Slot::N)?;
        b.gemv(p(l,"mlp.gate_proj.weight"),Slot::N,Slot::Gate)?;
        b.gemv(p(l,"mlp.up_proj.weight"),Slot::N,Slot::Up)?;
        b.launch("qwen38_swiglu",FF.div_ceil(BLOCK),vec![sk(Slot::Gate),sk(Slot::Up),sk(Slot::Mid),Arg::U32(FF)])?;
        b.gemv(p(l,"mlp.down_proj.weight"),Slot::Mid,Slot::Mixed)?;
        b.launch("qwen38_residual",H.div_ceil(BLOCK),vec![sk(Slot::Residual),sk(Slot::Mixed),sk(Slot::X),Arg::U32(H)])?;
        b.finite(sk(Slot::X),H)?;
    }
    b.rms("model.language_model.norm.weight".into(),Slot::X,Slot::Hidden)?;
    b.gemv("lm_head.weight".into(),Slot::Hidden,Slot::Logits)?;
    b.finite(sk(Slot::Hidden),H)?;
    b.finite(sk(Slot::Logits),VOCAB)?;
    ensure!(b.used.len()==b.weights.len()&&b.used.len()==851,"incomplete full text graph");
    let state=2*4*(48*(u64::from(CONV)+u64::from(REC))+16*2*u64::from(capacity)*u64::from(KV));
    Ok(ForwardGraph{position,capacity,token,commands:b.commands,weight_bytes:b.read,staging_bytes:align16(b.staging)?,
        expected_gemv_rows:b.gemv,expected_other_ctas:b.ctas,
        scratch_bytes:SLOTS.iter().map(|s|u64::from(s.elements())*4).sum(),two_bank_state_bytes:state,
        stage:"compiled_sm120_full_text_graph_only",loadable:false})
}

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
struct Region{offset:u64,bytes:u64}
#[derive(Debug)]
struct Layout{
    scratch:BTreeMap<Slot,Region>, state:BTreeMap<(u8,StateKind,u8),Region>,
    staging:Region, gemv_receipt:Region, other_receipt:Region,bytes:u64,
}
fn append_region(at:&mut u64,bytes:u64)->Result<Region>{
    let offset=at.checked_add(255).context("arena alignment overflow")?&!255;
    *at=offset.checked_add(bytes).context("arena extent overflow")?;
    Ok(Region{offset,bytes})
}
impl Layout{
    fn create(g:&ForwardGraph)->Result<Self>{
        let mut at=0u64;let mut scratch=BTreeMap::new();let mut state=BTreeMap::new();
        for s in SLOTS{scratch.insert(s,append_region(&mut at,u64::from(s.elements())*4)?);}
        for l in 0..LAYERS{
            let kinds=if l%4==3{[StateKind::Key,StateKind::Value]}else{[StateKind::Conv,StateKind::Recurrent]};
            for kind in kinds{
                let bytes=state_elems(kind,g.capacity)*4;
                for bank in 0..2{state.insert((l,kind,bank),append_region(&mut at,bytes)?);}
            }
        }
        let staging=append_region(&mut at,g.staging_bytes)?;
        let gemv_receipt=append_region(&mut at,8)?;
        let other_receipt=append_region(&mut at,8)?;
        Ok(Self{scratch,state,staging,gemv_receipt,other_receipt,bytes:at})
    }
}

/// CUDA driver API ABI from the version-matched NVIDIA cuda.h. This table
/// MUST be loaded from the verified system CUDA driver, never an arbitrary
/// DLL or fake GPU. All operations below are actual cu* calls; no CPU
/// substitute in the native executor. This module DOES NOT load the driver,
/// create a context, choose another device or activate itself.
#[derive(Clone,Copy)]
pub struct CudaDriverFns {
    pub ctx_get_current:unsafe extern "system" fn(*mut *mut c_void)->i32,
    pub ctx_get_device:unsafe extern "system" fn(*mut i32)->i32,
    pub device_get_uuid:unsafe extern "system" fn(*mut [u8;16],i32)->i32,
    pub device_get_attribute:unsafe extern "system" fn(*mut i32,i32,i32)->i32,
    pub mem_get_info:unsafe extern "system" fn(*mut usize,*mut usize)->i32,
    pub module_load_data:unsafe extern "system" fn(*mut *mut c_void,*const c_void)->i32,
    pub module_get_function:unsafe extern "system" fn(*mut *mut c_void,*mut c_void,*const std::ffi::c_char)->i32,
    pub module_unload:unsafe extern "system" fn(*mut c_void)->i32,
    pub mem_alloc:unsafe extern "system" fn(*mut u64,usize)->i32,
    pub mem_free:unsafe extern "system" fn(u64)->i32,
    pub memset_d32_async:unsafe extern "system" fn(u64,u32,usize,*mut c_void)->i32,
    pub memcpy_htod:unsafe extern "system" fn(u64,*const c_void,usize)->i32,
    pub memcpy_dtoh:unsafe extern "system" fn(*mut c_void,u64,usize)->i32,
    pub memcpy_dtod_async:unsafe extern "system" fn(u64,u64,usize,*mut c_void)->i32,
    pub stream_synchronize:unsafe extern "system" fn(*mut c_void)->i32,
    pub launch_kernel:unsafe extern "system" fn(*mut c_void,u32,u32,u32,u32,u32,u32,u32,*mut c_void,*mut *mut c_void,*mut *mut c_void)->i32,
}
fn driver_ok(code:i32,op:&str)->Result<()>{ensure!(code==0,"CUDA {op} failed ({code})");Ok(())}
fn module_digest(bytes:&[u8],expected:[u8;32])->Result<()>{
    use sha2::{Digest,Sha256};
    ensure!((64..=64*1024*1024).contains(&bytes.len()) && bytes.starts_with(b"\x7fELF"),"not a bounded CUDA cubin");
    let actual:[u8;32]=Sha256::digest(bytes).into();
    ensure!(actual==expected,"CUDA cubin digest mismatch");Ok(())
}
#[derive(Debug)]
pub struct CudaCleanupUnverified(pub String);
impl std::fmt::Display for CudaCleanupUnverified{fn fmt(&self,f:&mut std::fmt::Formatter<'_>)->std::fmt::Result{f.write_str(&self.0)}}
impl std::error::Error for CudaCleanupUnverified{}
#[derive(Clone,Copy,Debug)]
enum Parameter{Address(u64),Scalar(u32)}
impl Parameter {
    fn as_mut_ptr(&mut self)->*mut c_void{match self{
        Self::Address(v)=>(v as *mut u64).cast(),
        Self::Scalar(v)=>(v as *mut u32).cast(),
    }}
}
/// This is deliberately not a service backend or a public model admission
/// interface. It owns only the CUDA arena and exact cubin modules it creates
/// inside the caller's separately approved private context and stream.
/// On stream/accounting failure it quarantines the instance; no further
/// execution, free/unload of possibly active resources or false success.
pub struct CudaTextSession{
    driver:CudaDriverFns, context:*mut c_void, stream:*mut c_void, uuid:[u8;16],
    layout:Layout,base:u64,modules:Vec<*mut c_void>,functions:BTreeMap<&'static str,*mut c_void>,
    capacity:u32,position:u32,live:u8,quarantined:bool,cleanup_error:Option<String>,
}
impl CudaTextSession{
    /// # Safety
    /// Explicit lab only. Caller must own an independently approved isolated
    /// CUDA worker/context/stream, verify the exact expected physical device
    /// UUID and ensure the function pointers come from the trusted system
    /// driver and use this exact ABI. Caller supplies independent build
    /// digests, not hashes invented after loading unknown modules. No
    /// external context/stream/process may be altered. Must call close_checked
    /// and treat an uncertain cleanup as an owned worker exit requirement.
    pub unsafe fn new_in_verified_context(driver:CudaDriverFns,context:*mut c_void,stream:*mut c_void,
        uuid:[u8;16],capacity:u32,gemv_cubin:&[u8],gemv_sha:[u8;32],
        state_cubin:&[u8],state_sha:[u8;32])->Result<Self>{
        ensure!(!context.is_null()&&!stream.is_null()&&uuid!=[0;16],"missing private CUDA context/stream/UUID");
        module_digest(gemv_cubin,gemv_sha)?; module_digest(state_cubin,state_sha)?;
        let graph=graph(0,0,capacity)?;
        let layout=Layout::create(&graph)?;
        let mut s=Self{driver,context,stream,uuid,layout,base:0,modules:vec![],functions:BTreeMap::new(),
            capacity,position:0,live:0,quarantined:false,cleanup_error:None};
        let result=(||->Result<()>{
            s.verify_device(s.layout.bytes.checked_add(DEVICE_RESERVE).context("CUDA memory budget overflow")?)?;
            for (bytes,which) in [(gemv_cubin,ReceiptKind::Gemv),(state_cubin,ReceiptKind::Other)]{
                let mut module=std::ptr::null_mut();
                driver_ok((driver.module_load_data)(&mut module,bytes.as_ptr().cast()),"cuModuleLoadData")?;
                if module.is_null() {
                    return Err(s.cleanup_fault("CUDA module handle missing on success"));
                }
                s.modules.push(module);
                let names=graph.commands.iter().filter_map(|c|if let Command::Kernel(k)=c {
                    (k.receipt==which).then_some(k.entry)
                }else{None}).collect::<BTreeSet<_>>();
                for entry in names{
                    let n=std::ffi::CString::new(entry)?;
                    let mut function=std::ptr::null_mut();
                    driver_ok((driver.module_get_function)(&mut function,module,n.as_ptr()),"cuModuleGetFunction")?;
                    ensure!(!function.is_null(),"CUDA function handle missing: {entry}");
                    ensure!(s.functions.insert(entry,function).is_none(),"duplicate device entry");
                }
            }
            s.verify_device(s.layout.bytes.checked_add(DEVICE_RESERVE).context("CUDA arena reserve overflow")?)?;
            let mut base=0;
            driver_ok((driver.mem_alloc)(&mut base,usize::try_from(s.layout.bytes)?),"cuMemAlloc_v2 private arena")?;
            s.base=base;
            if base==0 {return Err(s.cleanup_fault("CUDA allocation handle missing on success"));}
            ensure!(base%256==0&&base.checked_add(s.layout.bytes).is_some(),"CUDA private arena extent/alignment");
            s.verify_device(DEVICE_RESERVE)?;
            // Initialize BOTH owned state banks, not scratch/giant staging.
            for &r in s.layout.state.values(){
                driver_ok((driver.memset_d32_async)(s.address(r)?,0,usize::try_from(r.bytes/4)?,stream),"zero private candidate/live state")?;
            }
            for r in [s.layout.gemv_receipt,s.layout.other_receipt]{
                driver_ok((driver.memset_d32_async)(s.address(r)?,0,2,stream),"zero receipt")?;
            }
            s.sync()?;
            Ok(())
        })();
        if let Err(e)=result{
            return match s.close_checked(){Ok(())=>Err(e),Err(c)=>Err(anyhow::Error::new(CudaCleanupUnverified(format!("{e:#}; cleanup: {c:#}"))))};
        }
        Ok(s)
    }
    fn same_context(&self)->Result<()>{
        let mut current=std::ptr::null_mut();
        driver_ok(unsafe{(self.driver.ctx_get_current)(&mut current)},"cuCtxGetCurrent")?;
        ensure!(current==self.context,"CUDA context changed");Ok(())
    }
    fn verify_device(&self,min_free:u64)->Result<()>{
        self.same_context()?;
        let mut dev=-1;let mut actual=[0;16];let(mut major,mut minor)=(-1,-1);
        driver_ok(unsafe{(self.driver.ctx_get_device)(&mut dev)},"cuCtxGetDevice")?;
        driver_ok(unsafe{(self.driver.device_get_uuid)(&mut actual,dev)},"cuDeviceGetUuid")?;
        // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_{MAJOR,MINOR}=75,76.
        driver_ok(unsafe{(self.driver.device_get_attribute)(&mut major,75,dev)},"CUDA compute capability major")?;
        driver_ok(unsafe{(self.driver.device_get_attribute)(&mut minor,76,dev)},"CUDA compute capability minor")?;
        ensure!(actual==self.uuid && (major,minor)==(12,0),"wrong UUID or non-sm120 CUDA context");
        let(mut free,mut total)=(0usize,0usize);
        driver_ok(unsafe{(self.driver.mem_get_info)(&mut free,&mut total)},"cuMemGetInfo_v2")?;
        ensure!(free<=total&&(free as u64)>=min_free,"CUDA physical free VRAM below reserve/arena plan");
        Ok(())
    }
    fn address(&self,r:Region)->Result<u64>{
        ensure!(self.base!=0&&r.offset.checked_add(r.bytes).is_some_and(|end|end<=self.layout.bytes),"private arena range");
        self.base.checked_add(r.offset).context("CUDA pointer overflow")
    }
    fn bank_address(&self,l:u8,k:StateKind,bank:u8,byte_off:u64,bytes:u64)->Result<u64>{
        let r=self.layout.state.get(&(l,k,bank)).context("state region unavailable")?;
        ensure!(layer_has(l,k)&&byte_off.checked_add(bytes).is_some_and(|end|end<=r.bytes),"state slice bounds");
        self.address(*r)?.checked_add(byte_off).context("state pointer overflow")
    }
    fn sync(&self)->Result<()>{
        self.same_context()?;
        driver_ok(unsafe{(self.driver.stream_synchronize)(self.stream)},"cuStreamSynchronize")
    }
    fn receipt_ptr(&self,k:ReceiptKind)->Result<u64>{self.address(match k{ReceiptKind::Gemv=>self.layout.gemv_receipt,ReceiptKind::Other=>self.layout.other_receipt})}
    fn launch(&self,k:&Call,reader:&Qwen38WeightReader,budget:&mut ReadBudget)->Result<()>{
        let mut args=Vec::with_capacity(k.args.len());
        let mut staging_off=0u64;
        // Correct baseline: synchronize before reusing the same staging
        // arena. No promise of overlapped transfer/compute or high speed.
        if k.args.iter().any(|a|matches!(a,Arg::Weight{..})){self.sync()?;self.verify_device(DEVICE_RESERVE)?;}
        for a in &k.args{
            args.push(match a{
                Arg::Weight{tensor,offset_bytes,bytes}=>{
                    staging_off=align16(staging_off)?;
                    ensure!(staging_off.checked_add(*bytes).is_some_and(|end|end<=self.layout.staging.bytes),"staging span too small");
                    let ptr=self.address(self.layout.staging)?.checked_add(staging_off).context("staging pointer overflow")?;
                    reader.stream_raw(tensor,*offset_bytes,*bytes,budget,|off,data|{
                        let dst=ptr.checked_add(off).context("weight upload pointer overflow")?;
                        // Synchronous HtoD: borrowed host chunk lifetime ends
                        // only after driver returns, not after an async enqueue.
                        driver_ok(unsafe{(self.driver.memcpy_htod)(dst,data.as_ptr().cast(),data.len())},"cuMemcpyHtoD_v2 BF16 weights")
                    })?;
                    staging_off+=*bytes;Parameter::Address(ptr)
                }
                Arg::Scratch(s)=>Parameter::Address(self.address(*self.layout.scratch.get(s).context("scratch unavailable")?)?),
                Arg::Candidate{layer,kind,element_offset}=>Parameter::Address(self.bank_address(*layer,*kind,1-self.live,u64::from(*element_offset)*4,0)?),
                Arg::U32(v)=>Parameter::Scalar(*v),
                Arg::Receipt(k)=>Parameter::Address(self.receipt_ptr(*k)?),
            });
        }
        let mut ptrs=args.iter_mut().map(Parameter::as_mut_ptr).collect::<Vec<_>>();
        let function=*self.functions.get(k.entry).context("loaded CUDA entry missing")?;
        driver_ok(unsafe{(self.driver.launch_kernel)(function,k.grid,1,1,k.block,1,1,0,self.stream,ptrs.as_mut_ptr(),std::ptr::null_mut())},k.entry)
    }
    /// Real stage/launch/sync/readback path; ONLY callable by a holder of this
    /// unsafe explicit native session. No production route uses it. GPU output
    /// quality has not been validated. Any incomplete result is an error and
    /// leaves the old bank/position unpublished; no silent CPU fallback.
    pub fn step(&mut self,token:u32,reader:&Qwen38WeightReader,budget:&mut ReadBudget)->Result<Vec<f32>>{
        ensure!(!self.quarantined&&self.base!=0,"CUDA session closed/quarantined");
        let g=graph(token,self.position,self.capacity)?;
        ensure!(budget.remaining()>=g.weight_bytes,"explicit GPU reference I/O budget below full token graph");
        self.verify_device(DEVICE_RESERVE)?;
        reader.check()?;
        let before=budget.remaining();
        let run=(||->Result<Vec<f32>>{
            for kind in [ReceiptKind::Gemv,ReceiptKind::Other]{
                driver_ok(unsafe{(self.driver.memset_d32_async)(self.receipt_ptr(kind)?,0,2,self.stream)},"zero device receipt")?;
            }
            for cmd in &g.commands{
                match cmd{
                    Command::CopyState{layer,kind,bytes}=>{
                        if *bytes==0{continue;}
                        let from=self.bank_address(*layer,*kind,self.live,0,*bytes)?;
                        let to=self.bank_address(*layer,*kind,1-self.live,0,*bytes)?;
                        driver_ok(unsafe{(self.driver.memcpy_dtod_async)(to,from,usize::try_from(*bytes)?,self.stream)},"copy live to candidate state")?;
                    }
                    Command::Kernel(call)=>{self.launch(call,reader,budget)?;}
                }
            }
            self.sync()?;
            let mut gemv=[0u32;2];let mut other=[0u32;2];
            for (kind,out) in [(ReceiptKind::Gemv,&mut gemv),(ReceiptKind::Other,&mut other)]{
                driver_ok(unsafe{(self.driver.memcpy_dtoh)(out.as_mut_ptr().cast(),self.receipt_ptr(kind)?,8)},"read verified completion receipt")?;
            }
            check_receipts(&g,gemv,other)?;
            let mut logits=vec![f32::NAN;VOCAB as usize];
            let p=self.address(*self.layout.scratch.get(&Slot::Logits).context("logits allocation missing")?)?;
            driver_ok(unsafe{(self.driver.memcpy_dtoh)(logits.as_mut_ptr().cast(),p,logits.len()*4)},"actual logits device readback")?;
            ensure!(logits.iter().all(|x|x.is_finite()),"nonfinite device logits");
            ensure!(before-budget.remaining()==g.weight_bytes,"device weight read plan mismatch");
            reader.check()?;
            self.verify_device(DEVICE_RESERVE)?;
            Ok(logits)
        })();
        match run{
            Ok(v)=>{self.live=1-self.live;self.position+=1;Ok(v)},
            Err(e)=>{
                // No candidate commit. Do not reuse a possibly faulty device
                // instance. A verified drain allows explicit checked close.
                match self.sync(){
                    Ok(())=>{self.quarantined=true;Err(e)},
                    Err(c)=>Err(self.cleanup_fault(format!("{e:#}; CUDA stream drain unverified: {c:#}"))),
                }
            }
        }
    }
    pub fn processed(&self)->u32{self.position}
    fn cleanup_fault(&mut self,why:impl Into<String>)->anyhow::Error{
        self.quarantined=true;
        let why=self.cleanup_error.get_or_insert(why.into()).clone();
        anyhow::Error::new(CudaCleanupUnverified(why))
    }
    /// Checked destruction of our own arena/modules only. If the stream or
    /// context cannot be verified, abandon handles for the isolated process
    /// exit path rather than freeing possibly active GPU state.
    pub fn close_checked(&mut self)->Result<()>{
        if let Some(error)=&self.cleanup_error{return Err(anyhow::Error::new(CudaCleanupUnverified(error.clone())));}
        if self.base==0 && self.modules.is_empty(){return Ok(());}
        if let Err(e)=self.sync(){
            return Err(self.cleanup_fault(format!("CUDA cleanup drain: {e:#}")));}
        if self.base!=0 {
            let ptr=self.base;
            // On failure the allocation's state is unknown; never blindly
            // retry free on this address. Process ownership is the recovery.
            self.base=0;
            if let Err(e)=driver_ok(unsafe{(self.driver.mem_free)(ptr)},"cuMemFree_v2 private arena"){
                return Err(self.cleanup_fault(e.to_string()));
            }
        }
        while let Some(module)=self.modules.pop(){
            if let Err(e)=driver_ok(unsafe{(self.driver.module_unload)(module)},"cuModuleUnload owned cubin"){
                return Err(self.cleanup_fault(e.to_string()));
            }
        }
        self.functions.clear();self.quarantined=true;Ok(())
    }
}
// The caller MUST explicitly close_checked before dropping. A destructor
// can't promise/retry verified release; an owned process exit is the only
// recovery if CUDA reports uncertain state.
impl Drop for CudaTextSession {fn drop(&mut self){if self.cleanup_error.is_none(){let _=self.close_checked();}}}
fn check_receipts(g:&ForwardGraph,gemv:[u32;2],other:[u32;2])->Result<()>{
    ensure!(gemv==[g.expected_gemv_rows,0]&&other==[g.expected_other_ctas,0],
        "CUDA full graph incomplete or nonfinite: GEMV {:?}/{}, state {:?}/{}",gemv,g.expected_gemv_rows,other,g.expected_other_ctas);
    Ok(())
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn complete_real_layer_graph_weight_abi_and_memory(){
        let g=graph(37,7,128).unwrap();
        assert!(!g.loadable);
        assert_eq!(g.weight_bytes,51_249_210_368);
        assert_eq!(g.staging_bytes,2_542_796_800);
        assert_eq!(g.two_bank_state_bytes,351_272_960);
        let mut counts=BTreeMap::<&str,usize>::new();
        let mut weights=BTreeSet::new();
        let mut copied=0;
        for cmd in &g.commands{
            match cmd{
                Command::CopyState{layer,kind,bytes}=>{
                    assert!(layer_has(*layer,*kind));copied+=1;
                    let want=if matches!(kind,StateKind::Key|StateKind::Value){7*1024*4}else{state_elems(*kind,g.capacity)*4};
                    assert_eq!(*bytes,want);
                },
                Command::Kernel(k)=>{
                    *counts.entry(k.entry).or_default()+=1;
                    for a in &k.args{if let Arg::Weight{tensor,offset_bytes,bytes}=a {
                        assert!(weights.insert(tensor.clone()));
                        if tensor=="model.language_model.embed_tokens.weight"{
                            assert_eq!((*offset_bytes,*bytes),(37*5120*2,5120*2));
                        }
                    }}
                    if k.entry==KERNEL_ENTRY{
                        assert_eq!(k.block,128);
                        assert_eq!(k.args.len(),6);
                        assert_eq!(k.args[3],Arg::Receipt(ReceiptKind::Gemv));
                        assert!(matches!(&k.args[4],Arg::U32(n) if *n==k.expected_completed));
                    }else{
                        assert_eq!(k.block,256);
                        assert_eq!(k.args.last(),Some(&Arg::Receipt(ReceiptKind::Other)));
                    }
                }
            }
        }
        assert_eq!(weights.len(),851);assert_eq!(copied,128);
        assert_eq!(counts[KERNEL_ENTRY],497);
        assert_eq!(counts["qwen38_embed_row_bf16"],1);
        assert_eq!(counts["qwen38_gdn_conv4"],48);
        assert_eq!(counts["qwen38_gdn_recurrent_gate"],48);
        assert_eq!(counts["qwen38_gdn_qk_l2"],48);
        assert_eq!(counts["qwen38_gqa_query"],16);
        assert_eq!(counts["qwen38_gqa_append_kv"],16);
        assert_eq!(counts["qwen38_gqa_causal"],16);
        assert_eq!(counts["qwen38_rms_bf16"],129);
        assert_eq!(counts["qwen38_residual"],128);
        assert_eq!(counts["qwen38_swiglu"],64);
        assert_eq!(counts["qwen38_finite_scan"],194);
        assert_eq!(counts.len(),12);
        let layout=Layout::create(&g).unwrap();
        let mut r=layout.scratch.values().chain(layout.state.values()).copied().chain([
            layout.staging,layout.gemv_receipt,layout.other_receipt]).collect::<Vec<_>>();
        r.sort_by_key(|r|r.offset);
        assert!(r.iter().all(|r|r.offset%256==0&&r.offset+r.bytes<=layout.bytes));
        assert!(r.windows(2).all(|p|p[0].offset+p[0].bytes<=p[1].offset));
        assert_eq!(layout.state.len(),256);
        println!("64 layer CUDA command graph: {} commands, GEMV completed rows {}, other CTAs {}, arena {} B / staged {} B / file BF16 read {} B",
            g.commands.len(),g.expected_gemv_rows,g.expected_other_ctas,layout.bytes,g.staging_bytes,g.weight_bytes);
    }
    #[test]
    fn graph_rejects_vocabulary_image_context_and_incomplete_receipts(){
        for (token,pos,cap) in [(VOCAB,0,1),(248056,0,1),(248053,0,1),(0,1,1),(0,0,0),(0,0,4097)]{
            assert!(graph(token,pos,cap).is_err());
        }
        let g=graph(0,0,1).unwrap();
        assert!(check_receipts(&g,[g.expected_gemv_rows,0],[g.expected_other_ctas,0]).is_ok());
        assert!(check_receipts(&g,[g.expected_gemv_rows-1,0],[g.expected_other_ctas,0]).is_err());
        assert!(check_receipts(&g,[g.expected_gemv_rows,1],[g.expected_other_ctas,0]).is_err());
        assert!(check_receipts(&g,[g.expected_gemv_rows,0],[g.expected_other_ctas-1,0]).is_err());
        assert!(check_receipts(&g,[g.expected_gemv_rows,0],[g.expected_other_ctas,1]).is_err());
        let mut a=Parameter::Address(0xfeed_1234_1234_1234);
        let mut b=Parameter::Scalar(17);
        // CUDA kernelParams is a pointer to each exact-size value, not a
        // pointer to the enum or to a packed untyped argument list.
        unsafe{
            assert_eq!(*a.as_mut_ptr().cast::<u64>(),0xfeed_1234_1234_1234);
            assert_eq!(*b.as_mut_ptr().cast::<u32>(),17);
        }
    }

    // CPU-only *resource call* substitute. It never reads/writes any real
    // CUDA memory, launches no kernel, and cannot emit model logits. Test
    // concrete driver-session constructor/cleanup and error latching only.
    mod resource_fixture {
        use super::*;
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicBool,AtomicU64,Ordering};
        static LOCK:Mutex<()>=Mutex::new(());
        static BAD_FREE:AtomicBool=AtomicBool::new(false);
        static BAD_SYNC:AtomicBool=AtomicBool::new(false);
        static BAD_ALLOC:AtomicBool=AtomicBool::new(false);
        static CALLS:AtomicU64=AtomicU64::new(0);
        const UUID:[u8;16]=[7;16];
        unsafe extern "system" fn ctx(p:*mut *mut c_void)->i32{*p=1usize as *mut c_void;0}
        unsafe extern "system" fn device(p:*mut i32)->i32{*p=0;0}
        unsafe extern "system" fn uuid(p:*mut [u8;16],_:i32)->i32{*p=UUID;0}
        unsafe extern "system" fn attr(p:*mut i32,a:i32,_:i32)->i32{*p=if a==75{12}else{0};0}
        unsafe extern "system" fn meminfo(f:*mut usize,t:*mut usize)->i32{*f=20usize*1024*1024*1024;*t=*f;0}
        unsafe extern "system" fn module(p:*mut *mut c_void,_:*const c_void)->i32{*p=5usize as *mut c_void;0}
        unsafe extern "system" fn function(p:*mut *mut c_void,_:*mut c_void,_:*const std::ffi::c_char)->i32{*p=6usize as *mut c_void;0}
        unsafe extern "system" fn unload(_:*mut c_void)->i32{CALLS.fetch_add(1,Ordering::SeqCst);0}
        unsafe extern "system" fn alloc(p:*mut u64,_:usize)->i32{if BAD_ALLOC.load(Ordering::SeqCst){return 2;}*p=0x1_0000_0000;0}
        unsafe extern "system" fn free(_:u64)->i32{CALLS.fetch_add(1,Ordering::SeqCst);if BAD_FREE.load(Ordering::SeqCst){3}else{0}}
        unsafe extern "system" fn zero(_:u64,_:u32,_:usize,_:*mut c_void)->i32{0}
        unsafe extern "system" fn htod(_:u64,_:*const c_void,_:usize)->i32{99}
        unsafe extern "system" fn dtoh(_:*mut c_void,_:u64,_:usize)->i32{99}
        unsafe extern "system" fn dtod(_:u64,_:u64,_:usize,_:*mut c_void)->i32{99}
        unsafe extern "system" fn stream(_:*mut c_void)->i32{if BAD_SYNC.load(Ordering::SeqCst){4}else{0}}
        unsafe extern "system" fn launch(_:*mut c_void,_:u32,_:u32,_:u32,_:u32,_:u32,_:u32,_:u32,_:*mut c_void,_:*mut *mut c_void,_:*mut *mut c_void)->i32{99}
        fn fns()->CudaDriverFns{CudaDriverFns{ctx_get_current:ctx,ctx_get_device:device,device_get_uuid:uuid,device_get_attribute:attr,
            mem_get_info:meminfo,module_load_data:module,module_get_function:function,module_unload:unload,mem_alloc:alloc,mem_free:free,
            memset_d32_async:zero,memcpy_htod:htod,memcpy_dtoh:dtoh,memcpy_dtod_async:dtod,stream_synchronize:stream,launch_kernel:launch}}
        fn open()->Result<CudaTextSession>{
            use sha2::{Digest,Sha256};
            // Explicit surrogate blob and local test digest, NOT real module
            // validation, codegen or GPU test. The substitute never consumes it.
            let mut b=vec![0u8;128];b[..4].copy_from_slice(b"\x7fELF");
            let h=Sha256::digest(&b).into();
            unsafe{CudaTextSession::new_in_verified_context(fns(),1usize as *mut c_void,2usize as *mut c_void,UUID,8,&b,h,&b,h)}
        }
        fn reset(){
            BAD_FREE.store(false,Ordering::SeqCst);BAD_SYNC.store(false,Ordering::SeqCst);BAD_ALLOC.store(false,Ordering::SeqCst);
            CALLS.store(0,Ordering::SeqCst);
        }
        #[test]
        fn actual_host_resource_lifecycle_against_only_cpu_substitute(){
            let _serial=LOCK.lock().unwrap();reset();
            let mut s=open().unwrap();assert_eq!(s.processed(),0);s.close_checked().unwrap();
            assert_eq!(CALLS.load(Ordering::SeqCst),3); // one free, two module unloads
            s.close_checked().unwrap();assert_eq!(CALLS.load(Ordering::SeqCst),3);
            reset();BAD_ALLOC.store(true,Ordering::SeqCst);
            assert!(open().err().unwrap().to_string().contains("cuMemAlloc"));
            assert_eq!(CALLS.load(Ordering::SeqCst),2); // only owned modules; no fake free
            reset();let mut s=open().unwrap();BAD_FREE.store(true,Ordering::SeqCst);
            assert!(s.close_checked().unwrap_err().is::<CudaCleanupUnverified>());
            assert!(s.close_checked().unwrap_err().is::<CudaCleanupUnverified>());
            assert_eq!(CALLS.load(Ordering::SeqCst),1); // unknown free never retried or unload
            reset();let mut s=open().unwrap();BAD_SYNC.store(true,Ordering::SeqCst);
            assert!(s.close_checked().unwrap_err().is::<CudaCleanupUnverified>());
            assert!(s.close_checked().unwrap_err().is::<CudaCleanupUnverified>());
            assert_eq!(CALLS.load(Ordering::SeqCst),0); // no release after unknown drain
            reset();
        }
    }
}
