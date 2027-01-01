//! File-backed, 64-layer sequential CPU mathematical reference for the
//! publisher's Qwen3.8-27B BF16 main-text decoder. This is NOT a fast backend:
//! weights stream from the exact verified Safetensors handles, activations
//! and state use FP32, and no GPU/sampling/vision/MTP/API route is exposed.
//! No model payload is read by open_exact or the ordinary family registry.
//! Caller must explicitly budget payload I/O before each reference step.
//! Real 27B weights and output quality are NOT verified by synthetic tests.
use crate::model_family_registry::{inspect_with_visitor, MetadataVisitor};
use crate::qwen38_shape_adapter::{
    causal_gqa_step, expected_tensor_shapes, recurrent_head_step, split_q_gate,
    validate_declared_profile, BF16_TENSOR_BYTES, EXPLICIT_TENSOR_COUNT,
};
use anyhow::{ensure, Context, Result};
use serde::Serialize;
use serde_json::Value;
use std::{collections::BTreeMap, fs::File, io, path::Path, time::SystemTime};

const LAYERS: usize = 64;
const EPS: f32 = 1e-6;
const THETA: f32 = 10_000_000.;
const PREFIX: &str = "model.language_model";
const EMBED: &str = "model.language_model.embed_tokens.weight";
const FINAL_NORM: &str = "model.language_model.norm.weight";
const HEAD: &str = "lm_head.weight";
const MAX_CONTEXT: usize = 4096; // bounded sequential reference, not production context
const MAX_STATE_BYTES: usize = 256 * 1024 * 1024; // per state; transactional clone doubles this
const MAX_VECTOR_ELEMENTS: usize = 1 << 20;
const READ_CHUNK_BYTES: usize = 1 << 20;
const MAX_BATCH: usize = 4;

#[derive(Clone, Copy, Debug)]
struct Geometry {
    h: usize, ff: usize, vocab: usize,
    kh: usize, vh: usize, kd: usize, vd: usize, conv: usize,
    qh: usize, kvh: usize, hd: usize, rot: usize,
}
impl Geometry {
    fn official() -> Self {
        Self { h:5120, ff:17408, vocab:248320, kh:16, vh:48, kd:128, vd:128,
            conv:4, qh:24, kvh:4, hd:256, rot:64 }
    }
    fn kw(self)->usize { self.kh*self.kd }
    fn vw(self)->usize { self.vh*self.vd }
    fn cw(self)->usize { 2*self.kw()+self.vw() }
    fn qw(self)->usize { self.qh*self.hd }
    fn kvw(self)->usize { self.kvh*self.hd }
    fn cache_elements(self, max_context:usize)->Result<usize> {
        ensure!((1..=MAX_CONTEXT).contains(&max_context),"CPU reference context bound");
        let conv=48*self.cw()*self.conv;
        let rec=48*self.vh*self.kd*self.vd;
        let kv=16*2*self.kvw()*max_context;
        let count=conv.checked_add(rec).and_then(|n|n.checked_add(kv)).context("state size overflow")?;
        ensure!(count.checked_mul(4).is_some_and(|n|n<=MAX_STATE_BYTES),"CPU reference state budget");
        Ok(count)
    }
}
fn is_linear(i:usize)->bool { i%4!=3 }
fn layer_prefix(i:usize)->String { format!("{PREFIX}.layers.{i}") }
fn name(p:&str,s:&str)->String { format!("{p}.{s}") }
fn main_text_tensor(n:&str)->bool { n.starts_with("model.language_model.") || n==HEAD }

/// Expected main text layout at parameterized geometry. The public exact
/// constructor additionally cross-checks every one of the publisher's 1199
/// BF16 tensors, including the not-yet-executable visual and MTP tensors.
fn text_shapes(g:Geometry)->BTreeMap<String,Vec<u64>> {
    let mut m=BTreeMap::new();
    let mut put=|p:&str,n:&str,d:&[usize]| {
        let key=if p.is_empty(){n.to_owned()}else{name(p,n)};
        assert!(m.insert(key,d.iter().map(|x|*x as u64).collect()).is_none());
    };
    put(PREFIX,"embed_tokens.weight",&[g.vocab,g.h]);
    put(PREFIX,"norm.weight",&[g.h]);
    put("",HEAD,&[g.vocab,g.h]);
    for i in 0..LAYERS {
        let p=layer_prefix(i);
        put(&p,"input_layernorm.weight",&[g.h]);
        put(&p,"post_attention_layernorm.weight",&[g.h]);
        put(&p,"mlp.gate_proj.weight",&[g.ff,g.h]);
        put(&p,"mlp.up_proj.weight",&[g.ff,g.h]);
        put(&p,"mlp.down_proj.weight",&[g.h,g.ff]);
        if is_linear(i) {
            put(&p,"linear_attn.A_log",&[g.vh]);
            put(&p,"linear_attn.dt_bias",&[g.vh]);
            put(&p,"linear_attn.conv1d.weight",&[g.cw(),1,g.conv]);
            put(&p,"linear_attn.in_proj_a.weight",&[g.vh,g.h]);
            put(&p,"linear_attn.in_proj_b.weight",&[g.vh,g.h]);
            put(&p,"linear_attn.in_proj_qkv.weight",&[g.cw(),g.h]);
            put(&p,"linear_attn.in_proj_z.weight",&[g.vw(),g.h]);
            put(&p,"linear_attn.norm.weight",&[g.vd]);
            put(&p,"linear_attn.out_proj.weight",&[g.h,g.vw()]);
        } else {
            put(&p,"self_attn.q_proj.weight",&[2*g.qw(),g.h]);
            put(&p,"self_attn.k_proj.weight",&[g.kvw(),g.h]);
            put(&p,"self_attn.v_proj.weight",&[g.kvw(),g.h]);
            put(&p,"self_attn.o_proj.weight",&[g.h,g.qw()]);
            put(&p,"self_attn.q_norm.weight",&[g.hd]);
            put(&p,"self_attn.k_norm.weight",&[g.hd]);
        }
    }
    m
}

#[derive(Debug, Clone)]
pub(crate) struct Span { pub(crate) shard:String, pub(crate) offset:u64, pub(crate) bytes:u64, pub(crate) dims:Vec<u64> }
pub(crate) struct Shard { file:File, len:u64, modified:SystemTime }
impl Shard {
    pub(crate) fn checked_clone(f:&File,bytes:u64)->Result<Self>{
        let m=f.metadata()?;
        ensure!(m.is_file() && m.len()==bytes,"shard changed during verification");
        Ok(Self{file:f.try_clone()?,len:bytes,modified:m.modified()?})
    }
    fn check(&self)->Result<()> {
        let m=self.file.metadata()?;
        ensure!(m.len()==self.len && m.modified()?==self.modified,"reference shard changed");
        Ok(())
    }
}
/// Descriptor collection runs on the single bounded scanner, before any read
/// of tensor contents. Keep the exact checked opened file objects, not paths.
/// A hostile writer on Unix that mutates in place and restores timestamps
/// remains outside the trusted immutable-local-model contract.
struct Collect {
    left:BTreeMap<String,Vec<u64>>, spans:BTreeMap<String,Span>,
    shards:BTreeMap<String,Shard>, total:u64, checked:usize,
    #[cfg(test)] fixture:Option<Geometry>,
}
impl Collect {
    fn exact()->Self { Self{left:expected_tensor_shapes(),spans:BTreeMap::new(),
        shards:BTreeMap::new(),total:0,checked:0,#[cfg(test)] fixture:None} }
    #[cfg(test)]
    fn fixture(g:Geometry)->Self { Self{left:text_shapes(g),spans:BTreeMap::new(),
        shards:BTreeMap::new(),total:0,checked:0,fixture:Some(g)} }
}
impl MetadataVisitor for Collect {
    fn config(&mut self,c:&Value,native:bool)->Result<()> {
        ensure!(!native,"not HF layout");
        #[cfg(test)]
        if let Some(g)=self.fixture {
            ensure!(c["fixture_only"]==true && c["text_config"]["hidden_size"]==g.h &&
                c["text_config"]["num_hidden_layers"]==LAYERS &&
                c["text_config"]["vocab_size"]==g.vocab,"not exact CPU-only geometry fixture");
            return Ok(());
        }
        validate_declared_profile(c)
    }
    fn tensor_at(&mut self,shard:&str,n:&str,dtype:&str,dims:&[u64],offset:u64,bytes:u64)->Result<()> {
        ensure!(dtype=="BF16" && self.left.get(n).is_some_and(|s| s==dims),
            "wrong or unexpected BF16 tensor: {n}");
        let expected=dims.iter().try_fold(2u64,|b,x|b.checked_mul(*x)).context("tensor size overflow")?;
        ensure!(bytes==expected && bytes>0,"invalid BF16 extent");
        self.checked+=1;
        self.total=self.total.checked_add(bytes).context("tensor total overflow")?;
        self.left.remove(n);
        if main_text_tensor(n) {
            ensure!(self.spans.insert(n.to_owned(),Span{shard:shard.to_owned(),offset,bytes,dims:dims.to_vec()}).is_none(),
                "duplicate text span");
        }
        Ok(())
    }
    fn verified_shard(&mut self,name:&str,f:&File,bytes:u64)->Result<()> {
        // File handle is read-only. Header was fully verified by scanner. No
        // tensor payload is touched here; a later full scanner failure drops
        // all retained handles before returning to caller.
        ensure!(self.shards.insert(name.to_owned(),Shard::checked_clone(f,bytes)?).is_none(),
            "duplicate verified shard");
        Ok(())
    }
}
pub(crate) struct Store {
    spans:BTreeMap<String,Span>, shards:BTreeMap<String,Shard>, read_per_token:u64,
}
impl Store {
    fn open(dir:&Path,g:Geometry,mut c:Collect)->Result<Self> {
        let inspected=inspect_with_visitor(dir,&mut c)?;
        ensure!(c.left.is_empty() && c.checked==inspected.tensor_count,"incomplete tensor map");
        ensure!(inspected.family_candidate.as_deref()==Some("qwen38"),"unexpected family");
        #[cfg(test)]
        let fixture=c.fixture.is_some();
        #[cfg(not(test))]
        let fixture=false;
        if !fixture {
            ensure!(c.checked==EXPLICIT_TENSOR_COUNT && c.total==BF16_TENSOR_BYTES,"not exact publisher tensor layout");
        }
        Self::from_verified(c.spans,c.shards,&text_shapes(g),EMBED,g.h)
    }
    /// Shared native BF16 reference reader. Call only after the complete
    /// family-specific metadata visitor has succeeded. Recheck exact text
    /// span geometry and real file-handle extents before granting reads.
    pub(crate) fn from_verified(spans:BTreeMap<String,Span>,shards:BTreeMap<String,Shard>,
        expected:&BTreeMap<String,Vec<u64>>,embedding:&str,embedding_width:usize)->Result<Self>{
        ensure!(expected.len()==spans.len() && expected.iter().all(|(k,d)|spans.get(k).is_some_and(|s| &s.dims==d)),
            "text layout does not match forward plan");
        let embed=spans.get(embedding).context("missing verified embedding")?;
        ensure!(embed.dims.len()==2 && embed.dims[1]==embedding_width as u64,"embedding width mismatch");
        let mut read_per_token=0u64;
        for (key,s) in &spans {
            let expected_bytes=s.dims.iter().try_fold(2u64,|v,d|v.checked_mul(*d)).context("BF16 extent overflow")?;
            ensure!(s.bytes==expected_bytes&&s.bytes>0,"invalid checked BF16 span length");
            let shard=shards.get(&s.shard).context("missing verified shard handle")?;
            ensure!(s.offset.checked_add(s.bytes).is_some_and(|end|end<=shard.len),"span outside verified file");
            let used=if key==embedding {2*embedding_width as u64} else {s.bytes};
            read_per_token=read_per_token.checked_add(used).context("text payload read overflow")?;
        }
        Ok(Self{spans,shards,read_per_token})
    }
    pub(crate) fn bytes_per_token(&self)->u64{self.read_per_token}
    pub(crate) fn check(&self)->Result<()> { for s in self.shards.values(){s.check()?;}Ok(()) }
    fn span(&self,n:&str)->Result<&Span> { self.spans.get(n).with_context(||format!("missing tensor {n}")) }
    fn read_bf16(&self,s:&Span,element_offset:usize,out:&mut [u8],budget:&mut ReadBudget)->Result<()> {
        ensure!(!out.is_empty() && out.len()%2==0 && out.len()<=READ_CHUNK_BYTES,"reference read chunk");
        let relative=(element_offset as u64).checked_mul(2).context("BF16 offset overflow")?;
        let bytes=out.len() as u64;
        ensure!(relative.checked_add(bytes).is_some_and(|end|end<=s.bytes),"tensor read exceeds checked extent");
        budget.take(bytes)?;
        let shard=self.shards.get(&s.shard).context("verified shard missing")?;
        positional_read(&shard.file,s.offset.checked_add(relative).context("file offset overflow")?,out)?;
        Ok(())
    }
    pub(crate) fn vec(&self,n:&str,budget:&mut ReadBudget)->Result<Vec<f32>> {
        let s=self.span(n)?;
        let count=usize::try_from(s.bytes/2)?;
        ensure!(count>0 && count<=MAX_VECTOR_ELEMENTS,"reference vector bound");
        let mut result=Vec::with_capacity(count);
        let mut bytes=vec![0u8;READ_CHUNK_BYTES.min(count*2)];
        let mut done=0;
        while done<count {
            let amount=(count-done).min(bytes.len()/2);
            self.read_bf16(s,done,&mut bytes[..2*amount],budget)?;
            for v in bytes[..2*amount].chunks_exact(2){result.push(bf16(v)?);}
            done+=amount;
        }
        Ok(result)
    }
    fn embedding(&self,id:u32,g:Geometry,budget:&mut ReadBudget)->Result<Vec<f32>> {
        ensure!((id as usize)<g.vocab,"token out of range");
        self.row(EMBED,id as usize,g.h,budget)
    }
    pub(crate) fn row(&self,name:&str,id:usize,width:usize,budget:&mut ReadBudget)->Result<Vec<f32>>{
        let s=self.span(name)?;
        ensure!(s.dims.len()==2 && (id as u64)<s.dims[0] && width as u64==s.dims[1] &&
            (1..=READ_CHUNK_BYTES/2).contains(&width),"verified row shape");
        let mut buf=vec![0u8;2*width];
        self.read_bf16(s,id.checked_mul(width).context("row offset overflow")?,&mut buf,budget)?;
        buf.chunks_exact(2).map(bf16).collect()
    }
    // Read bounded whole-row blocks, never materialize a multi-GiB matrix.
    // Use the actual row-major BF16 data on disk (not a generated/zero tensor).
    pub(crate) fn mat(&self,n:&str,x:&[f32],budget:&mut ReadBudget)->Result<Vec<f32>> {
        self.mat_accum(n,x,budget,false)
    }
    /// FP32 output with wider reductions for deep reference families; the
    /// existing Qwen FP32 reduction order stays unchanged.
    pub(crate) fn mat_precise(&self,n:&str,x:&[f32],budget:&mut ReadBudget)->Result<Vec<f32>> {
        self.mat_accum(n,x,budget,true)
    }
    fn mat_accum(&self,n:&str,x:&[f32],budget:&mut ReadBudget,precise:bool)->Result<Vec<f32>> {
        let s=self.span(n)?;
        ensure!(s.dims.len()==2,"matrix axes");
        let rows=usize::try_from(s.dims[0])?;
        let cols=usize::try_from(s.dims[1])?;
        ensure!(rows>0 && rows<=MAX_VECTOR_ELEMENTS && cols>0 && cols<=READ_CHUNK_BYTES/2 &&
            x.len()==cols && finite(x),"matrix input shape");
        let block_rows=(READ_CHUNK_BYTES/(2*cols)).max(1).min(rows);
        let mut buf=vec![0u8;block_rows*2*cols];
        let mut result=Vec::with_capacity(rows);
        let mut r=0;
        while r<rows {
            let block=block_rows.min(rows-r);
            let len=block*2*cols;
            self.read_bf16(s,r*cols,&mut buf[..len],budget)?;
            for row in buf[..len].chunks_exact(cols*2) {
                let sum=if precise {
                    let mut sum=0f64;
                    for (val,&input) in row.chunks_exact(2).zip(x) {sum+=f64::from(bf16(val)?)*f64::from(input);}
                    sum as f32
                } else {
                    let mut sum=0f32;
                    for (val,&input) in row.chunks_exact(2).zip(x) {sum+=bf16(val)?*input;}
                    sum
                };
                ensure!(sum.is_finite(),"nonfinite matrix result");
                result.push(sum);
            }
            r+=block;
        }
        Ok(result)
    }
}
fn bf16(b:&[u8])->Result<f32> {
    let f=f32::from_bits((u16::from_le_bytes([b[0],b[1]]) as u32)<<16);
    ensure!(f.is_finite(),"nonfinite BF16 weight");
    Ok(f)
}
fn positional_read(file:&File,mut offset:u64,mut out:&mut [u8])->io::Result<()> {
    // Cloned handles share their seek position on Unix. Positional IO avoids
    // mutable-offset races and never reads a substituted path.
    while !out.is_empty() {
        #[cfg(unix)] let n=std::os::unix::fs::FileExt::read_at(file,out,offset);
        #[cfg(windows)] let n=std::os::windows::fs::FileExt::seek_read(file,out,offset);
        #[cfg(not(any(unix,windows)))] let n:io::Result<usize>=Err(io::Error::new(io::ErrorKind::Unsupported,"positional read unavailable"));
        match n {
            Ok(0)=>return Err(io::Error::new(io::ErrorKind::UnexpectedEof,"verified shard truncated")),
            Ok(n)=>{offset=offset.checked_add(n as u64).ok_or_else(||io::Error::other("offset overflow"))?;out=&mut out[n..];},
            Err(e) if e.kind()==io::ErrorKind::Interrupted=>continue,
            Err(e)=>return Err(e),
        }
    }
    Ok(())
}

/// Explicit per-call disk reading allowance; consumed even after a failed
/// partial step. Opening/inspection does not grant reading real weights.
#[derive(Debug,Clone)]
pub struct ReadBudget {remaining:u64}
impl ReadBudget {
    pub fn new(bytes:u64)->Self {Self{remaining:bytes}}
    pub fn remaining(&self)->u64 {self.remaining}
    fn take(&mut self,n:u64)->Result<()> {
        self.remaining=self.remaining.checked_sub(n).context("reference payload I/O budget exhausted")?;
        Ok(())
    }
}
/// Explicit verified read-only source for the native CUDA reference host.
/// No model allocation, inference or device operation occurs by opening it.
pub struct Qwen38WeightReader {store:Store}
impl Qwen38WeightReader {
    pub fn open_exact(dir:&Path)->Result<Self>{
        Ok(Self{store:Store::open(dir,Geometry::official(),Collect::exact())?})
    }
    pub(crate) fn check(&self)->Result<()> {self.store.check()}
    /// Stream raw validated BF16 bytes directly to an explicitly supplied
    /// sink. Not a production loader/route; a failed writer may have staged
    /// partial bytes which the caller must discard, never execute/commit.
    pub(crate) fn stream_raw<F>(&self,name:&str,offset:u64,bytes:u64,budget:&mut ReadBudget,mut sink:F)->Result<()>
      where F:FnMut(u64,&[u8])->Result<()>{
        ensure!(offset%2==0 && bytes>0 && bytes%2==0,"invalid raw BF16 range");
        let s=self.store.span(name)?;
        ensure!(offset.checked_add(bytes).is_some_and(|end|end<=s.bytes),"raw request outside verified tensor");
        ensure!(budget.remaining()>=bytes,"reference payload I/O budget exhausted");
        let mut buffer=vec![0u8;usize::try_from(bytes.min(READ_CHUNK_BYTES as u64))?];
        let mut done=0u64;
        while done<bytes{
            let n=usize::try_from((bytes-done).min(buffer.len() as u64))?;
            let chunk=&mut buffer[..n];
            let element=usize::try_from((offset+done)/2)?;
            self.store.read_bf16(s,element,chunk,budget)?;
            // Do not copy nonfinite weight bits into device staging.
            for b in chunk.chunks_exact(2){bf16(b)?;}
            sink(done,chunk)?;
            done+=n as u64;
        }
        Ok(())
    }
}
#[derive(Clone,Debug,PartialEq)]
enum LayerState {
    Linear{conv:Vec<f32>,rec:Vec<f32>},
    Attention{key:Vec<f32>,value:Vec<f32>},
}
#[derive(Clone,Debug,PartialEq)]
struct State{position:usize,layers:Vec<LayerState>}
impl State {
    fn new(g:Geometry)->Self {
        Self{position:0,layers:(0..LAYERS).map(|i|if is_linear(i) {
            LayerState::Linear{conv:vec![0.;g.cw()*g.conv],rec:vec![0.;g.vh*g.kd*g.vd]}
        }else{LayerState::Attention{key:vec![],value:vec![]}}).collect()}
    }
    fn check(&self,g:Geometry,limit:usize)->bool {
        self.position<=limit && self.layers.len()==LAYERS && self.layers.iter().enumerate().all(|(i,l)|match l{
            LayerState::Linear{conv,rec}=>is_linear(i)&&conv.len()==g.cw()*g.conv&&rec.len()==g.vh*g.kd*g.vd&&finite(conv)&&finite(rec),
            LayerState::Attention{key,value}=>!is_linear(i)&&key.len()==self.position*g.kvw()&&value.len()==key.len()&&finite(key)&&finite(value),
        })
    }
}
#[derive(Debug,Clone,Serialize)]
pub struct TextReferenceReceipt {
    pub processed_positions:usize,
    pub complete_layers:usize,
    pub gdn_layers:usize,
    pub full_attention_layers:usize,
    pub state_elements:usize,
    pub bf16_payload_bytes_per_token:u64,
    pub reference_max_context:usize,
    pub stage:&'static str,
    pub loadable:bool,
}
#[derive(Debug,Clone,Serialize)]
pub struct TextReferenceStep{
    pub token:u32,pub position:usize,pub layers_executed:usize,
    pub hidden:Vec<f32>,pub logits:Vec<f32>,pub payload_bytes_read:u64,
    pub stage:&'static str,pub loadable:bool,
}
/// Local CPU oracle. Explicit only, never used by production route/admission.
/// open_exact validates the publisher profile and full layout, but doesn't
/// authorize or execute inference. A caller may drive it with actual local
/// model files and explicit I/O budget; this implementation has not done so.
pub struct Qwen38TextReference {g:Geometry,store:Store,state:State,limit:usize}
impl Qwen38TextReference {
    pub fn open_exact(dir:&Path,max_context:usize)->Result<Self> {
        let g=Geometry::official();
        g.cache_elements(max_context)?;
        let store=Store::open(dir,g,Collect::exact())?;
        Ok(Self{g,store,state:State::new(g),limit:max_context})
    }
    pub fn receipt(&self)->TextReferenceReceipt {
        let state_elements=self.state.layers.iter().map(|x|match x{
            LayerState::Linear{conv,rec}=>conv.len()+rec.len(),
            LayerState::Attention{key,value}=>key.len()+value.len(),
        }).sum();
        TextReferenceReceipt{processed_positions:self.state.position,complete_layers:LAYERS,gdn_layers:48,
            full_attention_layers:16,state_elements,bf16_payload_bytes_per_token:self.store.read_per_token,
            reference_max_context:self.limit,stage:"file_backed_text_cpu_reference_fp32",loadable:false}
    }
    pub fn reset(&mut self){self.state=State::new(self.g);}
    pub fn step(&mut self,token:u32,budget:&mut ReadBudget)->Result<TextReferenceStep> {
        self.run_tokens(&[token],budget)?.into_iter().next().context("zero reference output")
    }
    /// Transactional batch: no partial KV/GDN/cache advancement on failures.
    /// Sequential CPU reference, not a parallel/chunk prefill kernel.
    pub fn run_tokens(&mut self,tokens:&[u32],budget:&mut ReadBudget)->Result<Vec<TextReferenceStep>> {
        ensure!(self.state.check(self.g,self.limit),"invalid initial reference state");
        ensure!(!tokens.is_empty() && tokens.len()<=MAX_BATCH && tokens.len()<=self.limit-self.state.position &&
            tokens.iter().all(|t|(*t as usize)<self.g.vocab && !matches!(*t,248053|248054|248056|248057)),
            "text-only token/context/batch bound");
        let needed=self.store.read_per_token.checked_mul(tokens.len() as u64).context("reference I/O overflow")?;
        ensure!(budget.remaining()>=needed,"explicit I/O budget below verified forward byte plan");
        self.store.check()?;
        let mut candidate=self.state.clone();
        let mut result=Vec::with_capacity(tokens.len());
        for &token in tokens {
            let before=budget.remaining();
            let (hidden,logits,position)=self.one(&mut candidate,token,budget)?;
            let used=before-budget.remaining();
            ensure!(used==self.store.read_per_token,"forward read plan mismatch");
            result.push(TextReferenceStep{token,position,layers_executed:LAYERS,hidden,logits,payload_bytes_read:used,
                stage:"file_backed_text_cpu_reference_fp32",loadable:false});
        }
        self.store.check()?;
        ensure!(candidate.check(self.g,self.limit),"invalid final reference state");
        self.state=candidate;
        Ok(result)
    }
    fn one(&self,state:&mut State,token:u32,budget:&mut ReadBudget)->Result<(Vec<f32>,Vec<f32>,usize)> {
        let g=self.g;
        let pos=state.position;
        let mut x=self.store.embedding(token,g,budget)?;
        for (i,ls) in state.layers.iter_mut().enumerate(){
            let p=layer_prefix(i);
            let xn=rms(&x,&self.store.vec(&name(&p,"input_layernorm.weight"),budget)?,true)?;
            let mixed=match ls {
                LayerState::Linear{conv,rec}=>self.linear(&p,&xn,conv,rec,budget)?,
                LayerState::Attention{key,value}=>self.attention(&p,&xn,pos,key,value,budget)?,
            };
            let r=add(&x,&mixed)?;
            let pn=rms(&r,&self.store.vec(&name(&p,"post_attention_layernorm.weight"),budget)?,true)?;
            let gate=self.store.mat(&name(&p,"mlp.gate_proj.weight"),&pn,budget)?;
            let up=self.store.mat(&name(&p,"mlp.up_proj.weight"),&pn,budget)?;
            let mid=gate.into_iter().zip(up).map(|(a,b)|silu(a)*b).collect::<Vec<_>>();
            ensure!(finite(&mid),"nonfinite gated MLP");
            let down=self.store.mat(&name(&p,"mlp.down_proj.weight"),&mid,budget)?;
            x=add(&r,&down)?;
        }
        let hidden=rms(&x,&self.store.vec(FINAL_NORM,budget)?,true)?;
        let logits=self.store.mat(HEAD,&hidden,budget)?;
        state.position+=1;
        Ok((hidden,logits,pos))
    }
    fn linear(&self,p:&str,x:&[f32],conv:&mut [f32],rec:&mut [f32],budget:&mut ReadBudget)->Result<Vec<f32>>{
        let g=self.g;
        let p=name(p,"linear_attn");
        let a=self.store.mat(&name(&p,"in_proj_a.weight"),x,budget)?;
        let b=self.store.mat(&name(&p,"in_proj_b.weight"),x,budget)?;
        let z=self.store.mat(&name(&p,"in_proj_z.weight"),x,budget)?;
        let qkv=self.store.mat(&name(&p,"in_proj_qkv.weight"),x,budget)?;
        let filter=self.store.vec(&name(&p,"conv1d.weight"),budget)?;
        let dt=self.store.vec(&name(&p,"dt_bias"),budget)?;
        let alog=self.store.vec(&name(&p,"A_log"),budget)?;
        let norm=self.store.vec(&name(&p,"norm.weight"),budget)?;
        let mut c=vec![0.;g.cw()];
        for j in 0..g.cw(){
            let i=j*g.conv;
            let h=&mut conv[i..i+g.conv];
            h.copy_within(1..,0);h[g.conv-1]=qkv[j];
            c[j]=silu(h.iter().zip(&filter[i..i+g.conv]).map(|(a,b)|a*b).sum());
        }
        ensure!(finite(&c),"nonfinite convolution");
        let (q,k,v)=(&c[..g.kw()],&c[g.kw()..2*g.kw()],&c[2*g.kw()..]);
        let mut out=Vec::with_capacity(g.vw());
        for h in 0..g.vh {
            let kh=h/(g.vh/g.kh);let k0=kh*g.kd;let v0=h*g.vd;let off=h*g.kd*g.vd;
            let qh=l2(&q[k0..k0+g.kd])?;
            let key=l2(&k[k0..k0+g.kd])?;
            let mut y=recurrent_head_step(&qh,&key,&v[v0..v0+g.vd],
                -alog[h].exp()*softplus(a[h]+dt[h]),sigmoid(b[h]),&mut rec[off..off+g.kd*g.vd])?;
            y=rms(&y,&norm,false)?;
            for (d,&zz) in y.iter_mut().zip(&z[v0..v0+g.vd]){*d*=silu(zz);}
            ensure!(finite(&y),"nonfinite recurrent output gate");
            out.extend(y);
        }
        self.store.mat(&name(&p,"out_proj.weight"),&out,budget)
    }
    fn attention(&self,p:&str,x:&[f32],pos:usize,key:&mut Vec<f32>,value:&mut Vec<f32>,budget:&mut ReadBudget)->Result<Vec<f32>> {
        let g=self.g;
        let p=name(p,"self_attn");
        let (mut q,gate)=split_q_gate(&self.store.mat(&name(&p,"q_proj.weight"),x,budget)?,g.qh,g.hd)?;
        let mut k=self.store.mat(&name(&p,"k_proj.weight"),x,budget)?;
        let v=self.store.mat(&name(&p,"v_proj.weight"),x,budget)?;
        let qn=self.store.vec(&name(&p,"q_norm.weight"),budget)?;
        let kn=self.store.vec(&name(&p,"k_norm.weight"),budget)?;
        for head in q.chunks_exact_mut(g.hd) {
            let mut n=rms(head,&qn,true)?;
            rope(&mut n,g.rot,pos);head.copy_from_slice(&n);
        }
        for head in k.chunks_exact_mut(g.hd) {
            let mut n=rms(head,&kn,true)?;
            rope(&mut n,g.rot,pos);head.copy_from_slice(&n);
        }
        ensure!(key.len()==pos*g.kvw() && value.len()==key.len(),"KV append position mismatch");
        key.extend_from_slice(&k);value.extend_from_slice(&v);
        let a=causal_gqa_step(&q,&gate,key,value,g.qh,g.kvh,g.hd,pos)?;
        self.store.mat(&name(&p,"o_proj.weight"),&a,budget)
    }
}
fn finite(x:&[f32])->bool{x.iter().all(|a|a.is_finite())}
fn sigmoid(x:f32)->f32{if x>=0.{1./(1.+(-x).exp())}else{let e=x.exp();e/(1.+e)}}
fn silu(x:f32)->f32{x*sigmoid(x)}
fn softplus(x:f32)->f32{x.max(0.)+(-x.abs()).exp().ln_1p()}
fn add(x:&[f32],y:&[f32])->Result<Vec<f32>>{
    ensure!(x.len()==y.len()&&!x.is_empty(),"residual width");
    let z=x.iter().zip(y).map(|(a,b)|a+b).collect::<Vec<_>>();
    ensure!(finite(&z),"nonfinite residual");Ok(z)
}
fn rms(x:&[f32],w:&[f32],zero_centered:bool)->Result<Vec<f32>>{
    ensure!(!x.is_empty()&&x.len()==w.len()&&finite(x)&&finite(w),"RMS width/input");
    let inv=(x.iter().map(|v|v*v).sum::<f32>()/x.len() as f32+EPS).sqrt().recip();
    ensure!(inv.is_finite()&&inv>0.,"RMS overflow");
    let y=x.iter().zip(w).map(|(v,w)|v*inv*(if zero_centered{1.+w}else{*w})).collect::<Vec<_>>();
    ensure!(finite(&y),"nonfinite RMS result");Ok(y)
}
fn l2(x:&[f32])->Result<Vec<f32>>{
    let inv=(x.iter().map(|a|a*a).sum::<f32>()+EPS).sqrt().recip();
    ensure!(inv.is_finite()&&inv>0.,"L2 overflow");
    let y=x.iter().map(|a|a*inv).collect::<Vec<_>>();ensure!(finite(&y),"nonfinite L2");Ok(y)
}
fn rope(x:&mut [f32],rot:usize,pos:usize){
    for j in 0..rot/2{
        let a=pos as f32*THETA.powf(-2.*j as f32/rot as f32);
        let (s,c)=a.sin_cos();let r=x[j];let i=x[j+rot/2];
        x[j]=r*c-i*s;x[j+rot/2]=i*c+r*s;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::{fs,io::Write,path::PathBuf};

    const G:Geometry=Geometry{h:8,ff:12,vocab:17,kh:2,vh:6,kd:4,vd:4,conv:4,qh:6,kvh:1,hd:16,rot:4};

    struct Fixture {dir:PathBuf, oracle:BTreeMap<String,Vec<f64>>,spans:BTreeMap<String,(String,u64)>}
    impl Fixture {
        fn new()->Self {
            let dir=std::env::temp_dir().join(format!("qwen38-64layer-bf16-{}",uuid::Uuid::new_v4()));
            fs::create_dir(&dir).unwrap();
            fs::write(dir.join("config.json"),serde_json::to_vec(&json!({
                "model_type":"qwen3_5","architectures":["Qwen3_5ForConditionalGeneration"],
                "fixture_only":true,"text_config":{"hidden_size":G.h,"num_hidden_layers":LAYERS,
                    "vocab_size":G.vocab,"max_position_embeddings":16}
            })).unwrap()).unwrap();
            let mut oracle=BTreeMap::new();
            let mut offmap=BTreeMap::new();
            let mut index=BTreeMap::<String,String>::new();
            let mut total=0u64;
            let shapes=text_shapes(G);
            let mut seed=0x142f82d7a07fb95u64;
            // Seven different sequential shards. Two tensors may have the
            // same shape but different values, so accidental aliasing fails.
            for shard_id in 0..7 {
                let shard=format!("model-{:05}-of-00007.safetensors",shard_id+1);
                let mut header=BTreeMap::<String,Value>::new();
                let mut data=Vec::<u8>::new();
                let mut offsets=Vec::new();
                for (j,(n,dims)) in shapes.iter().enumerate().filter(|(j,_)|j%7==shard_id) {
                    let a=data.len() as u64;
                    let count=dims.iter().product::<u64>() as usize;
                    let mut exact=Vec::with_capacity(count);
                    for k in 0..count {
                        seed=seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407+(j+k) as u64);
                        let unit=((seed>>40) as f32)/16777215.0*2.-1.;
                        let scale=if n==EMBED || n==HEAD {0.75}else if n.ends_with("conv1d.weight"){0.45}
                            else if n.contains("layernorm")||n.ends_with("q_norm.weight")||n.ends_with("k_norm.weight")||n==FINAL_NORM {0.04}
                            else {0.10};
                        let f=unit*scale + if n.ends_with("linear_attn.norm.weight"){1.0}else{0.0};
                        // Independent encoding of known finite BF16 (RN-even);
                        // expected F64 values retain these ACTUAL stored bits.
                        let bits=f.to_bits();
                        let q=((bits.wrapping_add(0x7fff+((bits>>16)&1)))>>16) as u16;
                        data.extend_from_slice(&q.to_le_bytes());
                        exact.push(f64::from(f32::from_bits(u32::from(q)<<16)));
                    }
                    oracle.insert(n.clone(),exact);
                    let z=data.len() as u64;
                    index.insert(n.clone(),shard.clone());
                    header.insert(n.clone(),json!({"dtype":"BF16","shape":dims,"data_offsets":[a,z]}));
                    offsets.push((n.clone(),a));
                }
                let mut h=serde_json::to_vec(&header).unwrap();
                while h.len()%8!=0 {h.push(b' ');}
                let hlen=h.len() as u64;
                let mut f=fs::File::create(dir.join(&shard)).unwrap();
                f.write_all(&hlen.to_le_bytes()).unwrap();f.write_all(&h).unwrap();f.write_all(&data).unwrap();
                for (n,offset) in offsets {offmap.insert(n,(shard.clone(),8+hlen+offset));}
                total+=data.len() as u64;
            }
            fs::write(dir.join("model.safetensors.index.json"),serde_json::to_vec(&json!({
                "metadata":{"total_size":total},"weight_map":index
            })).unwrap()).unwrap();
            Self{dir,oracle,spans:offmap}
        }
        fn open(&self,limit:usize)->Qwen38TextReference {
            G.cache_elements(limit).unwrap();
            let store=Store::open(&self.dir,G,Collect::fixture(G)).unwrap();
            Qwen38TextReference{g:G,store,state:State::new(G),limit}
        }
        fn corrupt(&self,key:&str,bits:u16) {
            use std::io::{Seek,SeekFrom};
            let (shard,offset)=&self.spans[key];
            let mut f=fs::OpenOptions::new().write(true).open(self.dir.join(shard)).unwrap();
            f.seek(SeekFrom::Start(*offset)).unwrap();f.write_all(&bits.to_le_bytes()).unwrap();
        }
    }
    impl Drop for Fixture {fn drop(&mut self){let _=fs::remove_dir_all(&self.dir);}}

    // Independent F64 oracle, separate data structures and math. It consumes
    // the original decoded fixture values, not the production reader or any
    // qwen38_shape_adapter function. Compare state and logits after each
    // token across the actual 64-layer schedule.
    enum RefLayer {
        Linear{frames:Vec<Vec<f64>>, matrix:Vec<f64>},
        Full{keys:Vec<Vec<f64>>, values:Vec<Vec<f64>>},
    }
    struct Oracle<'a>{w:&'a BTreeMap<String,Vec<f64>>,l:Vec<RefLayer>,pos:usize}
    fn mm(w:&[f64],x:&[f64])->Vec<f64> {
        w.chunks_exact(x.len()).map(|r|r.iter().zip(x).fold(0f64,|s,(a,b)|s+a*b)).collect()
    }
    fn rms64(x:&[f64],w:&[f64],off:f64)->Vec<f64>{
        let z=(x.iter().map(|v|v.powi(2)).sum::<f64>()/x.len() as f64+1e-6).powf(-0.5);
        (0..x.len()).map(|i|z*x[i]*(off+w[i])).collect()
    }
    fn logistic64(x:f64)->f64 {1./(1.+(-x).exp())}
    fn swish64(x:f64)->f64 {x*logistic64(x)}
    fn sum64(x:&[f64],y:&[f64])->Vec<f64>{(0..x.len()).map(|i|x[i]+y[i]).collect()}
    fn norm_l2(x:&[f64])->Vec<f64>{
        let a=(x.iter().map(|t|t*t).sum::<f64>()+0.000001).sqrt();
        x.iter().map(|t|t/a).collect()
    }
    fn rotate64(x:&mut[f64],pos:usize) {
        let phase=(0..G.rot/2).map(|j|pos as f64/10_000_000f64.powf(2.*j as f64/G.rot as f64)).collect::<Vec<_>>();
        let old=x.to_vec();
        for j in 0..G.rot/2 {let a=phase[j];x[j]=old[j]*a.cos()-old[j+G.rot/2]*a.sin();
            x[j+G.rot/2]=old[j]*a.sin()+old[j+G.rot/2]*a.cos();}
    }
    impl<'a> Oracle<'a> {
        fn new(w:&'a BTreeMap<String,Vec<f64>>)->Self{
            Self{w,pos:0,l:(0..64).map(|i|if i%4==3{RefLayer::Full{keys:vec![],values:vec![]}}
                else{RefLayer::Linear{frames:vec![],matrix:vec![0.;G.vh*G.kd*G.vd]}}).collect()}
        }
        fn step(&mut self,token:u32)->(Vec<f64>,Vec<f64>) {
            let get=|p:&str,k:&str| self.w[&format!("{p}.{k}")].as_slice();
            let mut h=self.w[EMBED][token as usize*G.h..(token as usize+1)*G.h].to_vec();
            for (i,state) in self.l.iter_mut().enumerate(){
                let p=format!("model.language_model.layers.{i}");
                let y=rms64(&h,get(&p,"input_layernorm.weight"),1.);
                let proj=|str:&str|mm(get(&p,str),&y);
                let a=match state {
                    RefLayer::Linear{frames,matrix}=>{
                        frames.push(proj("linear_attn.in_proj_qkv.weight"));
                        if frames.len()>G.conv{frames.remove(0);}
                        let filter=get(&p,"linear_attn.conv1d.weight");
                        let conv=(0..G.cw()).map(|j|{
                            let mut s=0.;
                            for (t,frame) in frames.iter().enumerate(){
                                s+=frame[j]*filter[j*G.conv+G.conv-frames.len()+t];
                            }
                            swish64(s)
                        }).collect::<Vec<_>>();
                        let alpha=proj("linear_attn.in_proj_a.weight");
                        let beta=proj("linear_attn.in_proj_b.weight");
                        let z=proj("linear_attn.in_proj_z.weight");
                        let ds=get(&p,"linear_attn.dt_bias");
                        let logs=get(&p,"linear_attn.A_log");
                        let norm=get(&p,"linear_attn.norm.weight");
                        let mut u=vec![];
                        for vhead in 0..G.vh{
                            let kh=vhead*G.kh/G.vh;
                            let k0=kh*G.kd;
                            let q=norm_l2(&conv[k0..k0+G.kd]);
                            let k=norm_l2(&conv[G.kw()+k0..G.kw()+k0+G.kd]);
                            let v=&conv[2*G.kw()+vhead*G.vd..2*G.kw()+(vhead+1)*G.vd];
                            let decay=(-logs[vhead].exp()*(1.+(alpha[vhead]+ds[vhead]).exp()).ln()).exp();
                            let b=logistic64(beta[vhead]);
                            let state=&mut matrix[vhead*G.kd*G.vd..(vhead+1)*G.kd*G.vd];
                            for e in state.iter_mut(){*e*=decay;}
                            let mut dv=vec![0.;G.vd];
                            for j in 0..G.vd{let prior=k.iter().enumerate().map(|(i,a)|a*state[i*G.vd+j]).sum::<f64>();
                                dv[j]=(v[j]-prior)*b;}
                            for i in 0..G.kd{for j in 0..G.vd{state[i*G.vd+j]+=dv[j]*k[i];}}
                            let o=(0..G.vd).map(|j|q.iter().enumerate().map(|(i,v)|v*state[i*G.vd+j]).sum::<f64>()/(G.kd as f64).sqrt()).collect::<Vec<_>>();
                            let n=rms64(&o,norm,0.);
                            for j in 0..G.vd {u.push(n[j]*swish64(z[vhead*G.vd+j]));}
                        }
                        mm(get(&p,"linear_attn.out_proj.weight"),&u)
                    }
                    RefLayer::Full{keys,values}=>{
                        let heads=proj("self_attn.q_proj.weight");
                        let raw_key=proj("self_attn.k_proj.weight");
                        let mut this_key=vec![];
                        for r in raw_key.chunks_exact(G.hd){let mut k=rms64(r,get(&p,"self_attn.k_norm.weight"),1.);
                            rotate64(&mut k,self.pos);this_key.extend(k);}
                        keys.push(this_key);
                        values.push(proj("self_attn.v_proj.weight"));
                        let mut out=vec![];
                        for qh in 0..G.qh {
                            let at=qh*2*G.hd;let mut query=rms64(&heads[at..at+G.hd],get(&p,"self_attn.q_norm.weight"),1.);
                            rotate64(&mut query,self.pos);
                            let kv_off=qh*G.kvh/G.qh*G.hd;
                            let score=keys.iter().map(|k|query.iter().zip(&k[kv_off..kv_off+G.hd]).map(|(q,k)|q*k).sum::<f64>()/(G.hd as f64).sqrt()).collect::<Vec<_>>();
                            let max=score.iter().copied().fold(f64::NEG_INFINITY,f64::max);
                            let probs=score.iter().map(|s|(s-max).exp()).collect::<Vec<_>>();
                            let denom=probs.iter().sum::<f64>();
                            for j in 0..G.hd{
                                let weighted=values.iter().zip(&probs).map(|(v,w)|v[kv_off+j]*w/denom).sum::<f64>();
                                out.push(weighted*logistic64(heads[at+G.hd+j]));
                            }
                        }
                        mm(get(&p,"self_attn.o_proj.weight"),&out)
                    }
                };
                h=sum64(&h,&a);
                let y=rms64(&h,get(&p,"post_attention_layernorm.weight"),1.);
                let ups=mm(get(&p,"mlp.up_proj.weight"),&y);
                let gates=mm(get(&p,"mlp.gate_proj.weight"),&y);
                let mid=(0..ups.len()).map(|i|ups[i]*swish64(gates[i])).collect::<Vec<_>>();
                h=sum64(&h,&mm(get(&p,"mlp.down_proj.weight"),&mid));
            }
            self.pos+=1;
            h=rms64(&h,&self.w[FINAL_NORM],1.);
            let logits=mm(&self.w[HEAD],&h);
            (h,logits)
        }
    }
    fn diff(a:&[f32],b:&[f64])->f64 {
        assert_eq!(a.len(),b.len());
        a.iter().zip(b).map(|(a,b)|(f64::from(*a)-b).abs()).fold(0.,f64::max)
    }
    fn state_diff(a:&State,b:&Oracle)->f64 {
        assert_eq!(a.position,b.pos);
        let mut error=0f64;
        for (x,y) in a.layers.iter().zip(&b.l){
            match(x,y){
                (LayerState::Linear{conv,rec},RefLayer::Linear{frames,matrix})=>{
                    let mut c=vec![0f64;G.cw()*G.conv];
                    for (t,frame) in frames.iter().enumerate(){for j in 0..G.cw(){c[j*G.conv+G.conv-frames.len()+t]=frame[j];}}
                    error=error.max(diff(conv,&c)).max(diff(rec,matrix));
                }
                (LayerState::Attention{key,value},RefLayer::Full{keys,values})=>{
                    let k=keys.iter().flatten().copied().collect::<Vec<_>>();
                    let v=values.iter().flatten().copied().collect::<Vec<_>>();
                    error=error.max(diff(key,&k)).max(diff(value,&v));
                }
                _=>panic!("layer state kind mismatch"),
            }
        }
        error
    }
    fn kl(a:&[f32],b:&[f64])->f64{
        let logsoftmax=|x:Vec<f64>|{let m=x.iter().copied().fold(f64::NEG_INFINITY,f64::max);
            let z=x.iter().map(|v|(v-m).exp()).sum::<f64>().ln()+m;
            x.iter().map(|v|v-z).collect::<Vec<_>>()};
        let p=logsoftmax(b.to_vec());let q=logsoftmax(a.iter().map(|x|*x as f64).collect());
        p.iter().zip(q).map(|(p,q)|p.exp()*(p-q)).sum::<f64>().max(0.)
    }

    #[test]
    fn official_text_layout_and_actual_state_budget() {
        let g=Geometry::official();
        let m=text_shapes(g);
        let official=expected_tensor_shapes().into_iter().filter(|(k,_)|main_text_tensor(k)).collect::<BTreeMap<_,_>>();
        assert_eq!(m,official);
        assert_eq!(m.len(),851);
        let full=m.values().map(|v|v.iter().product::<u64>()*2).sum::<u64>();
        let embed=g.vocab as u64*g.h as u64*2;
        let read_per_token=full-embed+g.h as u64*2;
        println!("official text tensors={} bytes={} per-step streaming payload={} reference-state128bytes={}",
            m.len(),full,read_per_token,g.cache_elements(128).unwrap()*4);
        assert!(g.cache_elements(128).is_ok());assert!(g.cache_elements(4096).is_err());
    }

    #[test]
    fn all_64_layers_file_backed_bf16_continuous_f64_parity() {
        let fixture=Fixture::new();let mut model=fixture.open(16);
        let mut oracle=Oracle::new(&fixture.oracle);
        let ids=[1,5,3,5,0,16,7,1];
        let step_bytes=model.receipt().bf16_payload_bytes_per_token;
        let mut budget=ReadBudget::new(step_bytes*ids.len() as u64);
        let mut max_hidden=0f64;let mut max_logit=0f64;let mut max_state=0f64;let mut max_kl=0f64;
        for (i,id) in ids.into_iter().enumerate(){
            let got=model.step(id,&mut budget).unwrap();
            let (h,l)=oracle.step(id);
            assert_eq!(got.layers_executed,64);assert_eq!(got.position,i);assert!(!got.loadable);
            assert_eq!(got.payload_bytes_read,step_bytes);
            max_hidden=max_hidden.max(diff(&got.hidden,&h));
            max_logit=max_logit.max(diff(&got.logits,&l));
            max_state=max_state.max(state_diff(&model.state,&oracle));
            max_kl=max_kl.max(kl(&got.logits,&l));
        }
        assert_eq!(budget.remaining(),0);
        assert_eq!(model.receipt().processed_positions,8);
        assert!(max_hidden<1e-4 && max_logit<1e-4 && max_state<1e-4 && max_kl<1e-3);
        println!("64 layers x 8 positions, BF16 fixture payload per token={step_bytes}, hidden={max_hidden:e}, logits={max_logit:e}, state={max_state:e}, synthetic_KL={max_kl:e}");
    }

    #[test]
    fn causal_split_batch_reset_and_transaction_reject_wrong_budget_and_tokens() {
        let fixture=Fixture::new();let mut a=fixture.open(8);let mut b=fixture.open(8);
        let n=a.receipt().bf16_payload_bytes_per_token;
        let mut budget=ReadBudget::new(n*8);
        let first=a.run_tokens(&[1,2,3],&mut budget).unwrap();
        let next=a.run_tokens(&[4,5],&mut budget).unwrap();
        let mut r=ReadBudget::new(n*5);
        let all=[1,2,3,4,5].into_iter().map(|id|b.step(id,&mut r).unwrap()).collect::<Vec<_>>();
        for (x,y) in first.iter().chain(&next).zip(&all){assert_eq!(x.logits,y.logits);}
        assert_eq!(a.state,b.state);
        let original=a.state.clone();
        let mut short=ReadBudget::new(n-1);
        assert!(a.step(1,&mut short).is_err());assert_eq!(short.remaining(),n-1);
        assert!(a.run_tokens(&[1,99],&mut budget).is_err());
        assert!(a.run_tokens(&[1,2,3,4],&mut budget).is_err());
        assert_eq!(a.state,original);
        a.reset();let mut r=ReadBudget::new(n);
        assert_eq!(a.step(1,&mut r).unwrap().logits,first[0].logits);
    }

    #[test]
    fn opened_metadata_never_read_corrupt_payload_and_actual_late_read_failure_rolls_back(){
        let fixture=Fixture::new();
        // A corrupt last tensor in the last layer cannot be hidden by
        // reading fake or fixed-result "weights". Header inspection passes;
        // actual late-read rejects the BF16 NaN transactionally.
        fixture.corrupt("model.language_model.layers.63.mlp.down_proj.weight",0x7fc1);
        let mut model=fixture.open(8);
        let before=model.state.clone();let n=model.receipt().bf16_payload_bytes_per_token;
        let mut budget=ReadBudget::new(n);
        let err=model.step(1,&mut budget).unwrap_err();
        assert!(err.to_string().contains("nonfinite BF16 weight"),"{err:#}");
        assert!(budget.remaining()<n/4 && budget.remaining()>0,"late failure consumed actual reads");
        assert_eq!(model.state,before);
        assert!(Qwen38TextReference::open_exact(&fixture.dir,2).is_err(),"scaled fixture must never load through public real profile");
    }

    #[test]
    fn opened_shard_truncation_and_bad_index_fail_closed() {
        let fixture=Fixture::new();let mut model=fixture.open(8);
        let n=model.receipt().bf16_payload_bytes_per_token;
        let (shard,_)=&fixture.spans[HEAD];
        fs::OpenOptions::new().write(true).open(fixture.dir.join(shard)).unwrap().set_len(32).unwrap();
        let mut budget=ReadBudget::new(n);
        assert!(model.step(1,&mut budget).is_err());assert_eq!(budget.remaining(),n);
        assert_eq!(model.receipt().processed_positions,0);
        assert!(Store::open(&fixture.dir,G,Collect::fixture(G)).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn read_from_verified_file_handle_not_reopened_path() {
        let fixture=Fixture::new();let mut good=fixture.open(8);let mut candidate=fixture.open(8);
        let budget=good.receipt().bf16_payload_bytes_per_token;
        let expected=good.step(1,&mut ReadBudget::new(budget)).unwrap().logits;
        let (shard,_)=&fixture.spans[HEAD];
        let path=fixture.dir.join(shard);
        fs::rename(&path,fixture.dir.join("renamed-verified-file")).unwrap();
        fs::write(&path,b"untrusted substitute").unwrap();
        // Exact read-only handles remain bound to original content. No
        // reopened path/index/header or substituted bytes are read.
        assert_eq!(candidate.step(1,&mut ReadBudget::new(budget)).unwrap().logits,expected);
        assert!(Store::open(&fixture.dir,G,Collect::fixture(G)).is_err());
    }
    #[test]
    fn raw_upload_reader_actual_selected_bf16_row_and_failed_budget() {
        let fixture=Fixture::new();
        let reader=Qwen38WeightReader{store:Store::open(&fixture.dir,G,Collect::fixture(G)).unwrap()};
        let row=5usize;let size=(G.h*2) as u64;
        let mut budget=ReadBudget::new(size);
        let mut data=vec![];
        reader.stream_raw(EMBED,row as u64*size,size,&mut budget,|off,raw|{
            assert_eq!(off,data.len() as u64);data.extend_from_slice(raw);Ok(())
        }).unwrap();
        assert_eq!(budget.remaining(),0);
        let got=data.chunks_exact(2).map(|v|f64::from(bf16(v).unwrap())).collect::<Vec<_>>();
        assert_eq!(got,fixture.oracle[EMBED][row*G.h..(row+1)*G.h]);
        assert!(reader.stream_raw(EMBED,1,size,&mut ReadBudget::new(size),|_,_|panic!("unexpected upload")).is_err());
        assert!(reader.stream_raw(EMBED,row as u64*size,size,&mut ReadBudget::new(size-1),|_,_|panic!("unexpected upload")).is_err());
    }

}
