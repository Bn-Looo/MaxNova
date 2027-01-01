//! Original Muse-Glimmer-30B (not 1.5) exact BF16 file-backed main-text CPU
//! reference. Official 1436 header layout, 627 text tensors, full 52-layer
//! forward. No vision, drafter, production route or real weight quality run.
//! Sharing the Qwen reference's verified file reader is a file-format reuse,
//! not a Qwen architecture substitution.
use crate::model_family_registry::{inspect_with_visitor,MetadataVisitor};
use crate::qwen38_text_model::{ReadBudget,Shard,Span,Store};

use anyhow::{ensure,Context,Result};
use serde::Serialize;
use serde_json::Value;
use sha2::{Digest,Sha256};
use std::{collections::BTreeMap,fs::File,path::Path};

pub const MUSE_REVISION:&str="1b461a261934254dc8f8a1cdce71687c72498b50";
const FULL_SCHEMA:&str="add4927f66ed332685661ea00b6d45f6093f0421fc9becfadc15d9b257a80521";
const TENSOR_COUNT:usize=1436;
const PAYLOAD_BYTES:u64=59_553_253_376;
const TEXT_COUNT:usize=627;
const TEXT_BYTES:u64=55_709_561_856;
const LAYERS:usize=52;
const EPS:f32=1e-5;
const POST_EPS:f32=1e-8;
const Q_SCALE:f32=3.87;
const THETA:f32=500_000.;
const OUT_SCALE:f32=0.19611613513818404;
const SOFTCAP:f32=20.;
const EMBED:&str="model.language_model.embed_tokens.weight";
const NORM:&str="model.language_model.norm.weight";
const HEAD:&str="lm_head.weight";

#[derive(Clone,Copy)]
struct Geometry{h:usize,ff:usize,vocab:usize,q:usize,kv:usize,dim:usize,window:usize}
impl Geometry{
    fn official()->Self{Self{h:6656,ff:19968,vocab:202048,q:32,kv:2,dim:128,window:2048}}
    fn qw(self)->usize{self.q*self.dim}
    fn kw(self)->usize{self.kv*self.dim}
    fn state_bytes(self,limit:usize)->Result<usize>{
        ensure!((1..=4096).contains(&limit),"sequential CPU reference context bound");
        let bytes=(39*limit.min(self.window)+13*limit).checked_mul(self.kw()*2*4).context("Muse KV extent overflow")?;
        ensure!(bytes<=256*1024*1024,"CPU reference KV budget");
        Ok(bytes)
    }
}
fn local(i:usize)->bool{i%4!=3}
fn prefix(i:usize)->String{format!("model.language_model.layers.{i}")}
fn n(prefix:&str,s:&str)->String{format!("{prefix}.{s}")}
fn is_text(n:&str)->bool{n.starts_with("model.language_model.")||n==HEAD}

pub fn validate_original_profile(c:&Value)->Result<()>{
    ensure!(c["model_type"]=="muse_glimmer" && c["architectures"]==serde_json::json!(["MuseGlimmerForConditionalGeneration"]) &&
        c["dtype"]=="bfloat16"&&c.get("quantization_config").is_none(),"not the original Muse BF16 family");
    let t=&c["text_config"];
    for (s,value) in [("hidden_size",6656),("intermediate_size",19968),("vocab_size",202048),
        ("num_hidden_layers",52),("num_attention_heads",32),("num_key_value_heads",2),("head_dim",128),
        ("max_position_embeddings",131072),("sliding_window",2048),("bos_token_id",200000),("eos_token_id",200001)]{
        ensure!(t[s].as_u64()==Some(value),"Muse original profile mismatch: {s}");
    }
    for (s,value) in [("rms_norm_eps",1e-5),("post_norm_eps",1e-8),("qk_scale_factor",3.87),
        ("output_multiplier",0.19611613513818404),("final_logit_softcapping",20.)]{
        ensure!(t[s].as_f64()==Some(value),"Muse original numerical convention mismatch: {s}");
    }
    ensure!(t["attention_bias"]==false&&t["tie_word_embeddings"]==false&&t["attention_dropout"].as_f64()==Some(0.)&&
        t["model_type"]=="muse_glimmer_text" && t["hidden_activation"]=="silu" &&
        t["rope_parameters"]["rope_theta"].as_f64()==Some(500000.)&&t["rope_parameters"]["rope_type"]=="default"&&
        c["image_token_id"]==200092&&c["video_token_id"]==200091,"Muse original text/rope/special token convention");
    let layers=t["layer_types"].as_array().context("Muse explicit layers missing")?;
    let theta=t["layer_rope_theta"].as_array().context("Muse explicit rope pattern missing")?;
    ensure!(layers.len()==LAYERS&&theta.len()==LAYERS,"Muse layer schedule");
    for i in 0..LAYERS{
        ensure!(layers[i].as_str()==Some(if local(i){"sliding_attention"}else{"full_attention"}) &&
            theta[i].as_f64()==Some(if local(i){500000.}else{0.}),"Muse local/global pattern mismatch at {i}");
    }
    Ok(())
}
fn text_shapes(g:Geometry)->BTreeMap<String,Vec<u64>>{
    let mut m=BTreeMap::new();
    let mut put=|key:String,d:&[usize]|{assert!(m.insert(key,d.iter().map(|v|*v as u64).collect()).is_none());};
    put(EMBED.into(),&[g.vocab,g.h]);put(NORM.into(),&[g.h]);put(HEAD.into(),&[g.vocab,g.h]);
    for i in 0..LAYERS{
        let p=prefix(i);
        for norm in ["input_layernorm.weight","post_attention_layernorm.weight","pre_feedforward_layernorm.weight","post_feedforward_layernorm.weight"]{
            put(n(&p,norm),&[g.h]);
        }
        for mat in ["mlp.gate_proj.weight","mlp.up_proj.weight"]{put(n(&p,mat),&[g.ff,g.h]);}
        put(n(&p,"mlp.down_proj.weight"),&[g.h,g.ff]);
        for mat in ["self_attn.q_proj.weight","self_attn.gate_proj.weight"]{put(n(&p,mat),&[g.qw(),g.h]);}
        for mat in ["self_attn.k_proj.weight","self_attn.v_proj.weight"]{put(n(&p,mat),&[g.kw(),g.h]);}
        put(n(&p,"self_attn.o_proj.weight"),&[g.h,g.qw()]);
    }
    m
}
/// Digest of sorted official metadata, NOT of payload values. Explicit
/// length-prefix avoids ambiguous concatenations; all 1436 tensors included.
fn fingerprint(m:&BTreeMap<String,Vec<u64>>)->String{
    let mut h=Sha256::new();
    for (k,d) in m{
        h.update((k.len() as u32).to_le_bytes());h.update(k.as_bytes());
        h.update(4u32.to_le_bytes());h.update(b"BF16");
        h.update((d.len() as u32).to_le_bytes());for v in d{h.update(v.to_le_bytes());}
    }
    hex::encode(h.finalize())
}
struct Visitor{
    all:BTreeMap<String,Vec<u64>>,spans:BTreeMap<String,Span>,shards:BTreeMap<String,Shard>,total:u64,
    expected_text:BTreeMap<String,Vec<u64>>,
    #[cfg(test)]fixture:Option<Geometry>,
}
impl Visitor{
    fn official()->Self{Self{all:BTreeMap::new(),spans:BTreeMap::new(),shards:BTreeMap::new(),total:0,
        expected_text:text_shapes(Geometry::official()),#[cfg(test)]fixture:None}}
    #[cfg(test)] fn small(g:Geometry)->Self{Self{all:BTreeMap::new(),spans:BTreeMap::new(),shards:BTreeMap::new(),total:0,
        expected_text:text_shapes(g),fixture:Some(g)}}
}
impl MetadataVisitor for Visitor{
    fn config(&mut self,c:&Value,native:bool)->Result<()>{
        ensure!(!native,"Muse requires the HF layout");
        #[cfg(test)] if let Some(g)=self.fixture {
            ensure!(c["fixture_only"]==true&&c["text_config"]["hidden_size"]==g.h&&c["text_config"]["num_hidden_layers"]==LAYERS,
                "not isolated Muse fixture");return Ok(());
        }
        validate_original_profile(c)
    }
    fn tensor_at(&mut self,shard:&str,key:&str,dtype:&str,dims:&[u64],offset:u64,bytes:u64)->Result<()>{
        ensure!(dtype=="BF16"&&dims.iter().try_fold(2u64,|a,v|a.checked_mul(*v))==Some(bytes)&&bytes>0,"invalid Muse BF16 tensor {key}");
        self.total=self.total.checked_add(bytes).context("Muse total overflow")?;
        ensure!(self.all.insert(key.into(),dims.to_vec()).is_none(),"duplicate Muse tensor");
        if is_text(key){
            ensure!(self.expected_text.get(key).is_some_and(|v|v==dims),"wrong/unknown Muse text shape: {key}");
            ensure!(self.spans.insert(key.into(),Span{shard:shard.into(),offset,bytes,dims:dims.to_vec()}).is_none(),"duplicate text tensor");
        } Ok(())
    }
    fn verified_shard(&mut self,name:&str,f:&File,bytes:u64)->Result<()>{
        ensure!(self.shards.insert(name.into(),Shard::checked_clone(f,bytes)?).is_none(),"duplicate shard");Ok(())
    }
}
fn open_store(dir:&Path,g:Geometry,mut v:Visitor)->Result<Store>{
    let inspected=inspect_with_visitor(dir,&mut v)?;
    ensure!(inspected.family_candidate.as_deref()==Some("muse_glimmer")&&inspected.tensor_count==v.all.len(),"wrong Muse family/tensor count");
    #[cfg(test)] let fixture=v.fixture.is_some();
    #[cfg(not(test))] let fixture=false;
    if !fixture{
        ensure!(v.all.len()==TENSOR_COUNT&&v.total==PAYLOAD_BYTES&&fingerprint(&v.all)==FULL_SCHEMA,
            "not exact original official 1436-tensor layout");
        ensure!(v.spans.len()==TEXT_COUNT&&v.spans.values().map(|x|x.bytes).sum::<u64>()==TEXT_BYTES,
            "not exact original text payload layout");
    }
    Store::from_verified(v.spans,v.shards,&v.expected_text,EMBED,g.h)
}

#[derive(Debug,Clone,PartialEq)]
struct Kv{first:usize,keys:Vec<f32>,values:Vec<f32>}
impl Kv{
    fn new()->Self{Self{first:0,keys:vec![],values:vec![]}}
    fn append(&mut self,g:Geometry,pos:usize,is_local:bool,key:&[f32],value:&[f32])->Result<()>{
        let width=g.kw();
        ensure!(self.keys.len()%width==0&&self.keys.len()==self.values.len()&&
            pos==self.first+self.keys.len()/width&&key.len()==width&&value.len()==width,"Muse KV append identity invalid");
        self.keys.extend_from_slice(key);self.values.extend_from_slice(value);
        if is_local&&self.keys.len()/width>g.window{
            self.keys.drain(..width);self.values.drain(..width);self.first+=1;
        } Ok(())
    }
}
#[derive(Debug,Clone,PartialEq)]
struct State{position:usize,kv:Vec<Kv>}
impl State{
    fn new()->Self{Self{position:0,kv:(0..LAYERS).map(|_|Kv::new()).collect()}}
    fn check(&self,g:Geometry,limit:usize)->bool{
        self.position<=limit&&self.kv.len()==LAYERS&&self.kv.iter().enumerate().all(|(i,k)|{
            let rows=if local(i){self.position.min(g.window)}else{self.position};
            k.first==self.position-rows&&k.keys.len()==rows*g.kw()&&k.values.len()==k.keys.len()&&finite(&k.keys)&&finite(&k.values)
        })
    }
}
#[derive(Debug,Clone,Serialize)]
pub struct MuseStep{
    pub position:usize,pub token:u32,pub layers_executed:usize,
    pub hidden:Vec<f32>,pub logits:Vec<f32>,pub payload_bytes_read:u64,
    pub stage:&'static str,pub loadable:bool,
}
pub struct MuseGlimmerTextReference{g:Geometry,store:Store,state:State,limit:usize}
impl MuseGlimmerTextReference{
    /// Exact original BF16 profile/header load; never reads weight payload
    /// here. Actual stepping requires explicit read budget. Not a fast
    /// backend; no API route, GPU execution, vision, assistant/drafter.
    pub fn open_exact(dir:&Path,max_context:usize)->Result<Self>{
        let g=Geometry::official();g.state_bytes(max_context)?;
        let store=open_store(dir,g,Visitor::official())?;
        Ok(Self{g,store,state:State::new(),limit:max_context})
    }
    pub fn bytes_per_token(&self)->u64{self.store.bytes_per_token()}
    pub fn processed(&self)->usize{self.state.position}
    pub fn reset(&mut self){self.state=State::new();}
    pub fn step(&mut self,token:u32,budget:&mut ReadBudget)->Result<MuseStep>{
        self.run_tokens(&[token],budget)?.into_iter().next().context("no Muse output")
    }
    pub fn run_tokens(&mut self,tokens:&[u32],budget:&mut ReadBudget)->Result<Vec<MuseStep>>{
        ensure!(self.state.check(self.g,self.limit),"invalid starting Muse KV");
        ensure!(!tokens.is_empty()&&tokens.len()<=4&&tokens.len()<=self.limit-self.state.position&&
            tokens.iter().all(|t|(*t as usize)<self.g.vocab&&!matches!(*t,200091|200092)),"Muse text-only token/context bound");
        let need=self.bytes_per_token().checked_mul(tokens.len() as u64).context("Muse I/O plan overflow")?;
        ensure!(budget.remaining()>=need,"Muse I/O budget insufficient");
        self.store.check()?;
        let mut candidate=self.state.clone();let mut result=vec![];
        for &t in tokens{
            let before=budget.remaining();let (h,logits,pos)=self.forward(&mut candidate,t,budget)?;
            let used=before-budget.remaining();ensure!(used==self.bytes_per_token(),"Muse read plan mismatch");
            result.push(MuseStep{position:pos,token:t,layers_executed:LAYERS,hidden:h,logits,payload_bytes_read:used,
                stage:"file_backed_muse_original_text_reference_fp32_wide_reductions",loadable:false});
        }
        self.store.check()?;ensure!(candidate.check(self.g,self.limit),"invalid candidate Muse KV");
        self.state=candidate;Ok(result)
    }
    fn forward(&self,state:&mut State,token:u32,budget:&mut ReadBudget)->Result<(Vec<f32>,Vec<f32>,usize)>{
        let g=self.g;let pos=state.position;
        // Unlike Qwen, Muse's embedding has an additional weightless RMS
        // norm. Q/K are also weightlessly RMS-normalized; only Q gets scale.
        let mut x=rms(&self.store.row(EMBED,token as usize,g.h,budget)?,None,EPS,0.)?;
        for (i,kv) in state.kv.iter_mut().enumerate(){
            let p=prefix(i);
            let qin=rms(&x,Some(&self.store.vec(&n(&p,"input_layernorm.weight"),budget)?),EPS,1.)?;
            let mut q=self.store.mat_precise(&n(&p,"self_attn.q_proj.weight"),&qin,budget)?;
            let mut key=self.store.mat_precise(&n(&p,"self_attn.k_proj.weight"),&qin,budget)?;
            let v=self.store.mat_precise(&n(&p,"self_attn.v_proj.weight"),&qin,budget)?;
            let gate=self.store.mat_precise(&n(&p,"self_attn.gate_proj.weight"),&qin,budget)?;
            for head in q.chunks_exact_mut(g.dim){
                let mut h=rms(head,None,EPS,0.)?;for x in &mut h{*x*=Q_SCALE;}
                if local(i){rotary(&mut h,pos);}
                head.copy_from_slice(&h);
            }
            for head in key.chunks_exact_mut(g.dim){
                let mut h=rms(head,None,EPS,0.)?;
                if local(i){rotary(&mut h,pos);}
                head.copy_from_slice(&h);
            }
            kv.append(g,pos,local(i),&key,&v)?;
            let y=attention_precise(g,&q,&gate,kv)?;
            let o=self.store.mat_precise(&n(&p,"self_attn.o_proj.weight"),&y,budget)?;
            // Post norm is applied to the attention branch BEFORE residual.
            let attention=rms(&o,Some(&self.store.vec(&n(&p,"post_attention_layernorm.weight"),budget)?),POST_EPS,1.)?;
            let r=add(&x,&attention)?;
            let f=rms(&r,Some(&self.store.vec(&n(&p,"pre_feedforward_layernorm.weight"),budget)?),EPS,1.)?;
            let gate=self.store.mat_precise(&n(&p,"mlp.gate_proj.weight"),&f,budget)?;
            let up=self.store.mat_precise(&n(&p,"mlp.up_proj.weight"),&f,budget)?;
            let mid=gate.iter().zip(up).map(|(g,u)|silu(*g)*u).collect::<Vec<_>>();
            ensure!(finite(&mid),"nonfinite Muse MLP");
            let down=self.store.mat_precise(&n(&p,"mlp.down_proj.weight"),&mid,budget)?;
            let branch=rms(&down,Some(&self.store.vec(&n(&p,"post_feedforward_layernorm.weight"),budget)?),POST_EPS,1.)?;
            x=add(&r,&branch)?;
        }
        // Final norm is conventional scale (not the earlier four +1 norms).
        let hidden=rms(&x,Some(&self.store.vec(NORM,budget)?),EPS,0.)?;
        let mut logits=self.store.mat_precise(HEAD,&hidden,budget)?;
        for x in &mut logits{*x=SOFTCAP*(*x*OUT_SCALE/SOFTCAP).tanh();}
        ensure!(finite(&logits),"nonfinite Muse logits");
        state.position+=1;Ok((hidden,logits,pos))
    }
}
fn finite(x:&[f32])->bool{x.iter().all(|a|a.is_finite())}
fn rms(x:&[f32],w:Option<&[f32]>,eps:f32,offset:f32)->Result<Vec<f32>>{
    ensure!(!x.is_empty()&&finite(x)&&w.is_none_or(|w|w.len()==x.len()&&finite(w)),"Muse RMS shape/input");
    let a=(x.iter().map(|v|f64::from(*v).powi(2)).sum::<f64>()/x.len() as f64+f64::from(eps)).sqrt().recip();
    ensure!(a.is_finite()&&a>0.,"Muse RMS overflow");
    let y=x.iter().enumerate().map(|(i,v)|(f64::from(*v)*a*w.map_or(1.,|w|f64::from(w[i])+f64::from(offset))) as f32).collect::<Vec<_>>();
    ensure!(finite(&y),"nonfinite Muse RMS");Ok(y)
}
fn add(x:&[f32],y:&[f32])->Result<Vec<f32>>{
    ensure!(x.len()==y.len(),"Muse residual width");
    let z=x.iter().zip(y).map(|(a,b)|a+b).collect::<Vec<_>>();
    ensure!(finite(&z),"nonfinite Muse residual");Ok(z)
}
fn sig64(x:f64)->f64{if x>=0.{1./(1.+(-x).exp())}else{let e=x.exp();e/(1.+e)}}
fn silu(x:f32)->f32{(f64::from(x)*sig64(f64::from(x))) as f32}
/// Numerical oracle backend: persistent state/activations remain FP32;
/// deep dot products and attention reductions use F64 to limit drift.
fn attention_precise(g:Geometry,q:&[f32],gate:&[f32],kv:&Kv)->Result<Vec<f32>>{
    ensure!(g.q%g.kv==0&&q.len()==g.qw()&&gate.len()==q.len()&&
        kv.keys.len()==kv.values.len()&&kv.keys.len()%g.kw()==0&&
        !kv.keys.is_empty()&&finite(q)&&finite(gate)&&finite(&kv.keys)&&finite(&kv.values),
        "Muse attention inputs");
    let rows=kv.keys.len()/g.kw();
    let scale=(g.dim as f64).sqrt().recip();
    let mut out=vec![0.;q.len()];
    for head in 0..g.q{
        let start=head/(g.q/g.kv)*g.dim;
        let query=&q[head*g.dim..(head+1)*g.dim];
        let mut scores=Vec::with_capacity(rows);
        for row in kv.keys.chunks_exact(g.kw()){
            scores.push(query.iter().zip(&row[start..start+g.dim])
                .map(|(a,b)|f64::from(*a)*f64::from(*b)).sum::<f64>()*scale);
        }
        let max=scores.iter().copied().fold(f64::NEG_INFINITY,f64::max);
        for score in &mut scores{*score=(*score-max).exp();}
        let den=scores.iter().sum::<f64>();ensure!(den.is_finite()&&den>0.,"Muse attention denominator");
        let mut sums=vec![0f64;g.dim];
        for (score,v) in scores.iter().zip(kv.values.chunks_exact(g.kw())){
            for (s,value) in sums.iter_mut().zip(&v[start..start+g.dim]){*s+=score*f64::from(*value);}
        }
        for (j,v) in sums.into_iter().enumerate(){
            out[head*g.dim+j]=(v/den*sig64(f64::from(gate[head*g.dim+j]))) as f32;
        }
    }
    ensure!(finite(&out),"nonfinite Muse attention");Ok(out)
}
fn rotary(x:&mut [f32],pos:usize){
    let dim=x.len();let half=dim/2;
    for i in 0..half{
        let phase=pos as f64*f64::from(THETA).powf(-2.*i as f64/dim as f64);
        let(s,c)=phase.sin_cos();let a=f64::from(x[i]);let b=f64::from(x[i+half]);
        x[i]=(a*c-b*s) as f32;x[i+half]=(b*c+a*s) as f32;
    }
}

#[cfg(test)]
mod tests{
    use super::*;
    use serde_json::json;
    use std::{fs,io::{Write,Seek,SeekFrom},path::PathBuf};
    const G:Geometry=Geometry{h:8,ff:12,vocab:17,q:16,kv:1,dim:4,window:3};
    struct Fixture{dir:PathBuf,omega:BTreeMap<String,Vec<f64>>,offsets:BTreeMap<String,(String,u64)>}
    impl Fixture{
        fn new()->Self{
            let dir=std::env::temp_dir().join(format!("muse52-bf16-{}",uuid::Uuid::new_v4()));
            fs::create_dir(&dir).unwrap();
            fs::write(dir.join("config.json"),serde_json::to_vec(&json!({"model_type":"muse_glimmer",
                "architectures":["MuseGlimmerForConditionalGeneration"],"fixture_only":true,
                "text_config":{"hidden_size":G.h,"num_hidden_layers":52,"vocab_size":G.vocab,"max_position_embeddings":16}})).unwrap()).unwrap();
            let shapes=text_shapes(G);
            let mut omega=BTreeMap::new();let mut map=BTreeMap::new();let mut offsets=BTreeMap::new();
            let mut bytes_total=0u64;let mut seed=0x31853ada18dc4756u64;
            for shard in 0..3{
                let name=format!("model-{:05}-of-00003.safetensors",shard+1);
                let mut header=BTreeMap::new();let mut data=vec![];let mut at=vec![];
                for (j,(n,dims)) in shapes.iter().enumerate().filter(|(j,_)|j%3==shard){
                    let start=data.len() as u64;let mut v=vec![];
                    for k in 0..dims.iter().product::<u64>() as usize{
                        seed=seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407+(j+k) as u64);
                        let unit=((seed>>40) as f32)/16777215.*2.-1.;
                        let value=unit*(if n.contains("layernorm")||n==NORM {0.04}else{0.28})+if n==NORM{1.}else{0.};
                        let bits=value.to_bits();let b=((bits.wrapping_add(0x7fff+((bits>>16)&1)))>>16) as u16;
                        data.extend_from_slice(&b.to_le_bytes());v.push(f64::from(f32::from_bits(u32::from(b)<<16)));
                    }
                    let end=data.len() as u64;
                    header.insert(n.clone(),json!({"dtype":"BF16","shape":dims,"data_offsets":[start,end]}));
                    omega.insert(n.clone(),v);map.insert(n.clone(),name.clone());at.push((n.clone(),start));
                }
                let mut bytes=serde_json::to_vec(&header).unwrap();while bytes.len()%8!=0{bytes.push(b' ');}
                let len=bytes.len() as u64;
                let mut f=fs::File::create(dir.join(&name)).unwrap();
                f.write_all(&len.to_le_bytes()).unwrap();f.write_all(&bytes).unwrap();f.write_all(&data).unwrap();
                for (n,start) in at{offsets.insert(n,(name.clone(),8+len+start));}
                bytes_total+=data.len() as u64;
            }
            fs::write(dir.join("model.safetensors.index.json"),serde_json::to_vec(&json!({"metadata":{"total_size":bytes_total},"weight_map":map})).unwrap()).unwrap();
            Self{dir,omega,offsets}
        }
        fn open(&self,limit:usize)->MuseGlimmerTextReference{
            G.state_bytes(limit).unwrap();let store=open_store(&self.dir,G,Visitor::small(G)).unwrap();
            MuseGlimmerTextReference{g:G,store,state:State::new(),limit}
        }
        fn corrupt(&self,key:&str,bits:u16){
            let (name,at)=&self.offsets[key];let mut f=fs::OpenOptions::new().write(true).open(self.dir.join(name)).unwrap();
            f.seek(SeekFrom::Start(*at)).unwrap();f.write_all(&bits.to_le_bytes()).unwrap();
        }
    }
    impl Drop for Fixture{fn drop(&mut self){let _=fs::remove_dir_all(&self.dir);}}

    // Independent scalar F64 oracle with per-visible-token separate K/V
    // storage, rotate-half only for local layers, real three-token window in
    // the reduced fixture, four centered layer norms and ordinary head norm.
    struct RefLayer{first:usize,k:Vec<Vec<f64>>,v:Vec<Vec<f64>>}
    struct Oracle<'a>{w:&'a BTreeMap<String,Vec<f64>>,cache:Vec<RefLayer>,pos:usize}
    fn rm(x:&[f64],weights:Option<&[f64]>,eps:f64,offset:f64)->Vec<f64>{
        let d=(x.iter().map(|v|v*v).sum::<f64>()/x.len() as f64+eps).sqrt();
        (0..x.len()).map(|i|x[i]/d*weights.map_or(1.,|w|w[i]+offset)).collect()
    }
    fn mm(w:&[f64],x:&[f64])->Vec<f64>{
        (0..w.len()/x.len()).map(|i|(0..x.len()).map(|j|w[i*x.len()+j]*x[j]).sum()).collect()
    }
    fn add64(x:&[f64],y:&[f64])->Vec<f64>{x.iter().zip(y).map(|(a,b)|a+b).collect()}
    fn rot(x:&mut [f64],pos:usize){
        let old=x.to_vec();let h=x.len()/2;
        for j in 0..h{
            let a=pos as f64/500000f64.powf(2.*j as f64/x.len() as f64);
            x[j]=old[j]*a.cos()-old[j+h]*a.sin();x[j+h]=old[j]*a.sin()+old[j+h]*a.cos();
        }
    }
    fn sig(a:f64)->f64{1./(1.+(-a).exp())}
    impl<'a> Oracle<'a>{
        fn new(w:&'a BTreeMap<String,Vec<f64>>)->Self{
            Self{w,cache:(0..LAYERS).map(|_|RefLayer{first:0,k:vec![],v:vec![]}).collect(),pos:0}
        }
        fn step(&mut self,token:u32)->(Vec<f64>,Vec<f64>){
            let get=|p:&str,n:&str|self.w[&format!("{p}.{n}")].as_slice();
            let mut x=rm(&self.w[EMBED][token as usize*G.h..(token as usize+1)*G.h],None,1e-5,0.);
            for (i,c) in self.cache.iter_mut().enumerate(){
                let p=format!("model.language_model.layers.{i}");
                let y=rm(&x,Some(get(&p,"input_layernorm.weight")),1e-5,1.);
                let raw_q=mm(get(&p,"self_attn.q_proj.weight"),&y);
                let raw_k=mm(get(&p,"self_attn.k_proj.weight"),&y);
                let raw_v=mm(get(&p,"self_attn.v_proj.weight"),&y);
                let gate=mm(get(&p,"self_attn.gate_proj.weight"),&y);
                let mut key=vec![];
                for k in raw_k.chunks_exact(G.dim){
                    let mut h=rm(k,None,1e-5,0.);if i%4!=3{rot(&mut h,self.pos);}key.extend(h);
                }
                c.k.push(key);c.v.push(raw_v);
                if i%4!=3 && c.k.len()>G.window{
                    c.k.remove(0);c.v.remove(0);c.first+=1;
                }
                let mut a=vec![];
                for head in 0..G.q{
                    let mut q=rm(&raw_q[head*G.dim..(head+1)*G.dim],None,1e-5,0.);
                    for v in &mut q{*v*=3.87;}
                    if i%4!=3{rot(&mut q,self.pos);}
                    let at=head*G.kv/G.q*G.dim;
                    let score=c.k.iter().map(|k|(0..G.dim).map(|j|q[j]*k[at+j]).sum::<f64>()/(G.dim as f64).sqrt()).collect::<Vec<_>>();
                    let mx=score.iter().copied().fold(f64::NEG_INFINITY,f64::max);
                    let probs=score.iter().map(|v|(v-mx).exp()).collect::<Vec<_>>();let denom=probs.iter().sum::<f64>();
                    for j in 0..G.dim{
                        let v=(0..probs.len()).map(|t|probs[t]*c.v[t][at+j]/denom).sum::<f64>();
                        a.push(v*sig(gate[head*G.dim+j]));
                    }
                }
                let o=mm(get(&p,"self_attn.o_proj.weight"),&a);
                let o=rm(&o,Some(get(&p,"post_attention_layernorm.weight")),1e-8,1.);
                x=add64(&x,&o);
                let ff=rm(&x,Some(get(&p,"pre_feedforward_layernorm.weight")),1e-5,1.);
                let gate=mm(get(&p,"mlp.gate_proj.weight"),&ff);
                let up=mm(get(&p,"mlp.up_proj.weight"),&ff);
                let mid=(0..up.len()).map(|i|gate[i]*sig(gate[i])*up[i]).collect::<Vec<_>>();
                let down=mm(get(&p,"mlp.down_proj.weight"),&mid);
                let down=rm(&down,Some(get(&p,"post_feedforward_layernorm.weight")),1e-8,1.);
                x=add64(&x,&down);
            }
            self.pos+=1;
            x=rm(&x,Some(&self.w[NORM]),1e-5,0.);
            let logits=mm(&self.w[HEAD],&x).into_iter().map(|v|20.*(v*0.19611613513818404/20.).tanh()).collect();
            (x,logits)
        }
    }
    fn diff(a:&[f32],b:&[f64])->f64{assert_eq!(a.len(),b.len());a.iter().zip(b).map(|(a,b)|(f64::from(*a)-b).abs()).fold(0.,f64::max)}
    fn state_diff(a:&State,b:&Oracle)->f64{
        assert_eq!(a.position,b.pos);
        let mut d=0f64;
        for (a,b) in a.kv.iter().zip(&b.cache){
            assert_eq!(a.first,b.first);
            let k=b.k.iter().flatten().copied().collect::<Vec<_>>();let v=b.v.iter().flatten().copied().collect::<Vec<_>>();
            d=d.max(diff(&a.keys,&k)).max(diff(&a.values,&v));
        } d
    }
    fn kl(a:&[f32],b:&[f64])->f64{
        let s=|x:Vec<f64>|{let m=x.iter().copied().fold(f64::NEG_INFINITY,f64::max);let z=x.iter().map(|v|(v-m).exp()).sum::<f64>().ln()+m;
            x.iter().map(|v|v-z).collect::<Vec<_>>()};
        let p=s(b.to_vec());let q=s(a.iter().map(|v|*v as f64).collect());p.iter().zip(q).map(|(p,q)|p.exp()*(p-q)).sum::<f64>().max(0.)
    }
    #[test]fn actual_original_text_shape_geometry(){
        let g=Geometry::official();let m=text_shapes(g);
        assert_eq!(m.len(),627);
        let text=m.values().map(|x|x.iter().product::<u64>()*2).sum::<u64>();
        assert_eq!(text,TEXT_BYTES);
        assert_eq!(m["model.language_model.layers.0.self_attn.q_proj.weight"],[4096,6656]);
        assert_eq!(m["model.language_model.layers.0.self_attn.k_proj.weight"],[256,6656]);
        assert_eq!(m[HEAD],[202048,6656]);
        println!("Muse original text {text} B / stream token {} B / reference KV128 {} B",text-202048*6656*2+6656*2,g.state_bytes(128).unwrap());
    }
    #[test]fn full_52_layer_file_bf16_sliding_global_state_against_independent_f64(){
        let f=Fixture::new();let mut model=f.open(16);let mut oracle=Oracle::new(&f.omega);
        let n=model.bytes_per_token();let ids=[1,7,3,4,2,9,16,1];
        let mut budget=ReadBudget::new(n*ids.len() as u64);
        let(mut h,mut logits,mut kv,mut d)=(0f64,0f64,0f64,0f64);
        for (i,t) in ids.into_iter().enumerate(){
            let out=model.step(t,&mut budget).unwrap();let (hh,ll)=oracle.step(t);
            assert_eq!((out.position,out.layers_executed,out.payload_bytes_read),(i,52,n));
            assert!(!out.loadable);h=h.max(diff(&out.hidden,&hh));logits=logits.max(diff(&out.logits,&ll));
            kv=kv.max(state_diff(&model.state,&oracle));d=d.max(kl(&out.logits,&ll));
        }
        assert_eq!(budget.remaining(),0);
        for (i,k) in model.state.kv.iter().enumerate(){
            assert_eq!(k.keys.len(),if i%4==3{8*G.kw()}else{3*G.kw()});
            assert_eq!(k.first,if i%4==3{0}else{5});
        }
        println!("Muse52 x8 positions 39 SWA+13 NoPE, bytes/token {n}, hidden {h:e} logits {logits:e} KV {kv:e} synthetic KL {d:e}");
        assert!(h<2e-4&&logits<1e-4&&kv<2e-4&&d<1e-3);
    }
    #[test]fn split_reset_and_failed_read_or_budget_never_advance(){
        let f=Fixture::new();let mut a=f.open(8);let mut b=f.open(8);let n=a.bytes_per_token();
        let mut budget=ReadBudget::new(n*8);
        let out=a.run_tokens(&[1,7,3,4],&mut budget).unwrap();
        for (id,expected) in [1,7,3,4].into_iter().zip(out){
            assert_eq!(b.step(id,&mut ReadBudget::new(n)).unwrap().logits,expected.logits);
        }
        assert_eq!(a.state,b.state);
        let before=a.state.clone();
        assert!(a.run_tokens(&[7,99],&mut budget).is_err());
        assert!(a.step(1,&mut ReadBudget::new(n-1)).is_err());
        assert_eq!(a.state,before);a.reset();assert_eq!(a.processed(),0);
        drop(a);drop(b); // now corrupt ONLY this synthetic local file
        f.corrupt("model.language_model.layers.51.mlp.down_proj.weight",0x7f80);
        let mut c=f.open(8);let old=c.state.clone();let mut bgt=ReadBudget::new(n);
        assert!(c.step(2,&mut bgt).unwrap_err().to_string().contains("nonfinite BF16"));
        assert!(bgt.remaining()<n);assert_eq!(c.state,old);
        assert!(MuseGlimmerTextReference::open_exact(&f.dir,2).is_err());
    }
    /// Explicit real publisher-header-only test. It must be intentionally
    /// run with directory of exact HTTP 206 headers; no giant file creation,
    /// no weight payload, and never an automatic network operation.
    #[test]#[ignore="requires separately supplied official header-only snapshots"]
    fn actual_publisher_metadata_snapshot_exact_layout(){
        let p=PathBuf::from(std::env::var_os("MUSE_OFFICIAL_METADATA_DIR").expect("exact downloaded metadata dir required"));
        let read=|n:&str| -> Value{
            let path=p.join(n);assert!(fs::metadata(&path).unwrap().len()<=16*1024*1024);
            serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
        };
        let c=read("config.json");validate_original_profile(&c).unwrap();
        let mut altered=c.clone();altered["text_config"]["max_position_embeddings"]=json!(1048576);
        assert!(validate_original_profile(&altered).is_err(),"not the original 131K profile");
        let idx=read("model.safetensors.index.json");
        let mapping=idx["weight_map"].as_object().unwrap();
        let mut all=BTreeMap::new();let mut total=0u64;let mut text=BTreeMap::new();let mut nt=0u64;
        for shard in ["model-00001-of-00002.safetensors","model-00002-of-00002.safetensors"]{
            let value=read(&format!("{shard}.header.json"));let mut ranges=vec![];
            for (key,t) in value.as_object().unwrap(){
                if key=="__metadata__"{continue;}
                assert_eq!(t["dtype"],"BF16");assert_eq!(mapping[key],shard);
                let d=t["shape"].as_array().unwrap().iter().map(|v|v.as_u64().unwrap()).collect::<Vec<_>>();
                let a=t["data_offsets"][0].as_u64().unwrap();let z=t["data_offsets"][1].as_u64().unwrap();
                assert_eq!(z-a,d.iter().product::<u64>()*2);ranges.push((a,z));total+=z-a;
                assert!(all.insert(key.clone(),d.clone()).is_none());
                if is_text(key){text.insert(key.clone(),d);nt+=z-a;}
            }
            ranges.sort_unstable();let mut end=0;
            for (a,z) in ranges{assert_eq!(a,end);end=z;}
        }
        assert_eq!(all.len(),TENSOR_COUNT);assert_eq!(mapping.len(),TENSOR_COUNT);
        assert_eq!(total,PAYLOAD_BYTES);assert_eq!(nt,TEXT_BYTES);
        assert_eq!(fingerprint(&all),FULL_SCHEMA);assert_eq!(text,text_shapes(Geometry::official()));
        println!("Actual original publisher HEADERS ONLY: {} BF16 tensors / {} text / metadata fingerprint {} / payload bytes declared {} (not read)",
            all.len(),text.len(),fingerprint(&all),total);
    }
}
