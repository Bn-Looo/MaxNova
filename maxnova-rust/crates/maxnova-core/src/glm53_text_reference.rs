//! Independent reduced-geometry CPU reference for the *original* GLM-5.3
//! (GlmMoeDsaForCausalLM), not the incompatible GLM-5.3-Flash glm5-next.
//! Reference: pinned official config ba32f8c19c8738e2c57c71798c601d477a7bf844;
//! Transformers v5.15.0 source modeling_glm_moe_dsa.py SHA256 0e0689a7…f7fc
//! and configuration_glm_moe_dsa.py SHA256 5a81164b…997. Mathematics only,
//! independent implementation. Full production weights and GPU are NOT loaded,
//! no model registry loadability or hardware capability is granted here.
use anyhow::{ensure, Result};
use std::collections::BTreeMap;

pub const OFFICIAL_REVISION:&str="ba32f8c19c8738e2c57c71798c601d477a7bf844";
pub const BLOCK:usize=128;
#[derive(Clone,Debug,PartialEq,Eq)]pub struct TensorSpec{pub shape:Vec<usize>,pub dtypes:Vec<&'static str>}
/// The original checkpoint uses separate expert matrices and FP8 block scales,
/// not the Flash checkpoint's NVFP4 format or HC/KDA tensors. Full trunk +
/// separate MTP block source contract, from exact official configuration.
pub fn original_tensor_specs()->BTreeMap<String,TensorSpec>{
    let h=6144;let qr=2048;let kv=512;let nh=64;let nope=192;let r=64;let v=256;let ih=32;let id=128;
    let mut t=BTreeMap::new();
    fn add(t:&mut BTreeMap<String,TensorSpec>,n:String,s:&[usize],k:&[&'static str]){assert!(t.insert(n,TensorSpec{shape:s.to_vec(),dtypes:k.to_vec()}).is_none());}
    fn fp8(t:&mut BTreeMap<String,TensorSpec>,n:String,o:usize,i:usize){add(t,format!("{n}.weight"),&[o,i],&["F8_E4M3"]);add(t,format!("{n}.weight_scale_inv"),&[o.div_ceil(BLOCK),i.div_ceil(BLOCK)],&["F32"]);}
    let real=&["BF16","F32"];
    for n in ["model.embed_tokens.weight","lm_head.weight"]{add(&mut t,n.into(),&[154880,h],real);}
    add(&mut t,"model.norm.weight".into(),&[h],real);
    for l in 0..79{
        let p=format!("model.layers.{l}.");let nm=|s:&str|format!("{p}{s}");
        for (n,x) in [("input_layernorm.weight",h),("post_attention_layernorm.weight",h),("self_attn.q_a_layernorm.weight",qr),("self_attn.kv_a_layernorm.weight",kv)]{add(&mut t,nm(n),&[x],real);}
        for(n,o,i)in [("self_attn.q_a_proj",qr,h),("self_attn.q_b_proj",nh*(nope+r),qr),("self_attn.kv_a_proj_with_mqa",kv+r,h),("self_attn.kv_b_proj",nh*(nope+v),kv),("self_attn.o_proj",h,nh*v)]{fp8(&mut t,nm(n),o,i);}
        if full_indexer(l)||l==78{
            for(n,o,i)in [("self_attn.indexer.wq_b",ih*id,qr),("self_attn.indexer.wk",id,h)]{fp8(&mut t,nm(n),o,i);}
            add(&mut t,nm("self_attn.indexer.weights_proj.weight"),&[ih,h],real);
            for n in ["self_attn.indexer.k_norm.weight","self_attn.indexer.k_norm.bias"]{add(&mut t,nm(n),&[id],real);}
        }
        if l<3{
            for(n,o,i)in [("mlp.gate_proj",12288,h),("mlp.up_proj",12288,h),("mlp.down_proj",h,12288)]{fp8(&mut t,nm(n),o,i);}
        }else{
            add(&mut t,nm("mlp.gate.weight"),&[256,h],real);add(&mut t,nm("mlp.gate.e_score_correction_bias"),&[256],&["F32"]);
            for(n,o,i)in [("gate_proj",2048,h),("up_proj",2048,h),("down_proj",h,2048)]{fp8(&mut t,nm(&format!("mlp.shared_experts.{n}")),o,i);for e in 0..256{fp8(&mut t,nm(&format!("mlp.experts.{e}.{n}")),o,i);}}
        }
        if l==78{add(&mut t,nm("eh_proj.weight"),&[h,2*h],real);for n in ["enorm.weight","hnorm.weight","shared_head.norm.weight"]{add(&mut t,nm(n),&[h],real);}}
    }t
}
pub fn full_indexer(l:usize)->bool{l<3||(l>=6&&l<=74&&(l-2)%4==0)}

#[derive(Clone,Debug)]pub struct Matrix{rows:usize,cols:usize,values:Vec<f32>}
impl Matrix{
    pub fn new(rows:usize,cols:usize,values:Vec<f32>)->Result<Self>{ensure!(rows>0&&cols>0&&rows.checked_mul(cols)==Some(values.len())&&values.len()<=32_000_000&&values.iter().all(|x|x.is_finite()),"GLM reference matrix geometry/nonfinite");Ok(Self{rows,cols,values})}
    pub fn from_bf16(rows:usize,cols:usize,bytes:&[u8])->Result<Self>{ensure!(rows.checked_mul(cols).and_then(|x|x.checked_mul(2))==Some(bytes.len()),"GLM BF16 extent");Self::new(rows,cols,bytes.chunks_exact(2).map(|x|f32::from_bits(u32::from(u16::from_le_bytes([x[0],x[1]]))<<16)).collect())}
    /// Publisher FP8 E4M3FN code values times the explicit inverse weight
    /// scale grids, one F32 scale per 128x128 block (tail blocks allowed).
    pub fn from_fp8(rows:usize,cols:usize,codes:&[u8],scales:&[f32])->Result<Self>{
        ensure!(rows.checked_mul(cols)==Some(codes.len())&&rows.div_ceil(BLOCK).checked_mul(cols.div_ceil(BLOCK))==Some(scales.len())&&scales.iter().all(|x|x.is_finite()&&*x>0.),"GLM FP8 scale/extent");
        let sc=cols.div_ceil(BLOCK);let mut x=Vec::with_capacity(codes.len());
        for (i,&b) in codes.iter().enumerate(){let v=fp8_value(b)?*scales[(i/cols/BLOCK)*sc+(i%cols/BLOCK)];ensure!(v.is_finite(),"GLM FP8 scale overflow");x.push(v);}
        Self::new(rows,cols,x)
    }
    fn mv(&self,x:&[f32],out:usize)->Result<Vec<f32>>{ensure!(self.cols==x.len()&&self.rows==out,"GLM matrix call shape");Ok(self.values.chunks_exact(self.cols).map(|w|dot(w,x)).collect())}
    fn row(&self,i:usize)->Result<Vec<f32>>{ensure!(i<self.rows,"GLM token id extent");Ok(self.values[i*self.cols..(i+1)*self.cols].to_vec())}
}
fn fp8_value(b:u8)->Result<f32>{let e=(b>>3)&15;let m=b&7;ensure!(!(e==15&&m==7),"GLM FP8 E4M3 NaN code");let v=if e==0{m as f32*2f32.powi(-9)}else{(1.+m as f32/8.)*2f32.powi(e as i32-7)};Ok(if b&128!=0{-v}else{v})}
fn dot(x:&[f32],y:&[f32])->f32{x.iter().zip(y).map(|(&a,&b)|a as f64*b as f64).sum::<f64>() as f32}
fn residual(x:&[f32],y:&[f32])->Result<Vec<f32>>{ensure!(x.len()==y.len(),"GLM residual geometry");let o:Vec<_>=x.iter().zip(y).map(|(a,b)|a+b).collect();ensure!(o.iter().all(|v|v.is_finite()),"GLM residual nonfinite");Ok(o)}
fn rms(x:&[f32],w:&[f32],eps:f64)->Result<Vec<f32>>{ensure!(!x.is_empty()&&x.len()==w.len(),"GLM RMS shape");let norm=(x.iter().map(|&a|a as f64*a as f64).sum::<f64>()/x.len() as f64+eps).sqrt().recip();Ok(x.iter().zip(w).map(|(&a,&b)|(a as f64*norm*b as f64) as f32).collect())}
fn ln(x:&[f32],w:&[f32],b:&[f32])->Result<Vec<f32>>{ensure!(!x.is_empty()&&x.len()==w.len()&&x.len()==b.len(),"GLM indexer LayerNorm shape");let mean=x.iter().map(|&a|a as f64).sum::<f64>()/x.len() as f64;let inv=(x.iter().map(|&a|(a as f64-mean).powi(2)).sum::<f64>()/x.len() as f64+1e-6).sqrt().recip();Ok(x.iter().zip(w).zip(b).map(|((&a,&w),&b)|(((a as f64-mean)*inv*w as f64)+b as f64) as f32).collect())}
/// Original interleaved rotary input pairs, half-split output. The official
/// config post-init sets head_dim=qk_rope_head_dim (raw head_dim=192 is not
/// the RoPE width); no generic Qwen rotation here.
fn rope(x:&[f32],pos:usize,theta:f64)->Result<Vec<f32>>{ensure!(!x.is_empty()&&x.len()%2==0&&theta>1.,"GLM RoPE shape");let d=x.len();let mut o=vec![0.;d];for i in 0..d/2{let q=pos as f64/theta.powf(2.*i as f64/d as f64);let(s,c)=q.sin_cos();let(a,b)=(x[2*i] as f64,x[2*i+1] as f64);o[i]=(a*c-b*s)as f32;o[i+d/2]=(b*c+a*s)as f32;}Ok(o)}
fn topk(scores:&[f32],k:usize)->Result<Vec<usize>>{ensure!(k>0&&!scores.is_empty()&&scores.iter().all(|a|a.is_finite()),"GLM DSA or MoE score invalid");let mut i:Vec<_>=(0..scores.len()).collect();i.sort_by(|&a,&b|scores[b].total_cmp(&scores[a]).then_with(||a.cmp(&b)));i.truncate(k.min(i.len()));Ok(i)}
fn softmax(s:&[f32])->Result<Vec<f32>>{ensure!(!s.is_empty()&&s.iter().all(|x|x.is_finite()),"GLM sparse attention score invalid");let m=s.iter().copied().fold(f32::NEG_INFINITY,f32::max);let exp:Vec<_>=s.iter().map(|&a|((a-m)as f64).exp()).collect();let z=exp.iter().sum::<f64>();ensure!(z>0.&&z.is_finite(),"GLM attention normalization invalid");Ok(exp.iter().map(|a|(a/z)as f32).collect())}

#[derive(Clone,Copy,Debug)]pub struct Geometry{pub hidden:usize,pub qrank:usize,pub kvrank:usize,pub heads:usize,pub nope:usize,pub rotary:usize,pub vdim:usize,pub index_heads:usize,pub index_dim:usize,pub index_topk:usize,pub expert_topk:usize,pub theta:f64,pub max_seq:usize}
impl Geometry{fn validate(self)->Result<()>{let x=[self.hidden,self.qrank,self.kvrank,self.heads,self.nope,self.rotary,self.vdim,self.index_heads,self.index_dim,self.index_topk,self.expert_topk,self.max_seq];ensure!(x.iter().all(|&x|x>0&&x<=16384)&&self.rotary%2==0&&self.index_dim>self.rotary&&self.theta.is_finite()&&self.theta>1.,"GLM reduced geometry invalid");Ok(())}fn qdim(self)->usize{self.nope+self.rotary}}
#[derive(Clone,Debug)]pub struct Indexer{pub q:Matrix,pub k:Matrix,pub weights:Matrix,pub norm:Vec<f32>,pub bias:Vec<f32>}
#[derive(Clone,Debug)]pub struct Attention{pub qa:Matrix,pub qn:Vec<f32>,pub qb:Matrix,pub kva:Matrix,pub kvn:Vec<f32>,pub kvb:Matrix,pub out:Matrix,pub indexer:Option<Indexer>}
#[derive(Clone,Debug)]pub struct SwiGlu{pub gate:Matrix,pub up:Matrix,pub down:Matrix}
impl SwiGlu{fn run(&self,x:&[f32])->Result<Vec<f32>>{let n=self.gate.rows;let a=self.gate.mv(x,n)?;let b=self.up.mv(x,n)?;let v=a.iter().zip(b).map(|(&a,b)|a/(1.+(-a).exp())*b).collect::<Vec<_>>();self.down.mv(&v,x.len())}}
#[derive(Clone,Debug)]pub enum FeedForward{Dense(SwiGlu),Moe{router:Matrix,bias:Vec<f32>,experts:Vec<SwiGlu>,shared:SwiGlu}}
impl FeedForward{fn run(&self,g:Geometry,x:&[f32])->Result<(Vec<f32>,Vec<usize>)>{match self{Self::Dense(m)=>Ok((m.run(x)?,vec![])),Self::Moe{router,bias,experts,shared}=>{ensure!(experts.len()==bias.len()&&g.expert_topk<=experts.len(),"GLM router geometry");let r=router.mv(x,experts.len())?;let prob:Vec<_>=r.iter().map(|&a|1./(1.+(-a).exp())).collect();let choose:Vec<_>=prob.iter().zip(bias).map(|(a,b)|a+b).collect();let selected=topk(&choose,g.expert_topk)?;let z=selected.iter().map(|&i|prob[i] as f64).sum::<f64>()+1e-20;let mut o=shared.run(x)?;for &i in &selected{let e=experts[i].run(x)?;let w=(prob[i] as f64/z*2.5)as f32;for(a,&b)in o.iter_mut().zip(&e){*a+=w*b;}}Ok((o,selected))}}}}
#[derive(Clone,Debug)]pub struct Layer{pub input_norm:Vec<f32>,pub attn:Attention,pub post_norm:Vec<f32>,pub ff:FeedForward}
#[derive(Clone,Debug,Default)]pub struct LayerCache{keys:Vec<Vec<f32>>,values:Vec<Vec<f32>>,index_keys:Vec<Vec<f32>>}
#[derive(Clone,Debug)]pub struct State{position:usize,layers:Vec<LayerCache>}
impl State{pub fn position(&self)->usize{self.position}pub fn reset(&mut self){self.position=0;for l in &mut self.layers{*l=LayerCache::default();}}}
#[derive(Clone,Debug)]pub struct TextModel{pub geometry:Geometry,pub embedding:Matrix,pub layers:Vec<Layer>,pub norm:Vec<f32>,pub head:Matrix}
#[derive(Clone,Debug)]pub struct Step{pub hidden:Vec<f32>,pub logits:Vec<f32>,pub selections:Vec<Vec<usize>>,pub routes:Vec<Vec<usize>>}
impl Attention{
 fn run(&self,g:Geometry,x:&[f32],p:usize,c:&mut LayerCache,previous:&[usize])->Result<(Vec<f32>,Vec<usize>)>{
    ensure!(c.keys.len()==p&&c.values.len()==p,"GLM layer KV cursor mismatch");
    let qr=rms(&self.qa.mv(x,g.qrank)?,&self.qn,1e-6)?;let q0=self.qb.mv(&qr,g.heads*g.qdim())?;
    let mut q=Vec::with_capacity(q0.len());for chunk in q0.chunks_exact(g.qdim()){q.extend_from_slice(&chunk[..g.nope]);q.extend(rope(&chunk[g.nope..],p,g.theta)?);}
    let ka=self.kva.mv(x,g.kvrank+g.rotary)?;let latent=rms(&ka[..g.kvrank],&self.kvn,1e-6)?;let kr=rope(&ka[g.kvrank..],p,g.theta)?;let kb=self.kvb.mv(&latent,g.heads*(g.nope+g.vdim))?;
    let mut key=Vec::with_capacity(q.len());let mut val=Vec::new();for row in kb.chunks_exact(g.nope+g.vdim){key.extend_from_slice(&row[..g.nope]);key.extend_from_slice(&kr);val.extend_from_slice(&row[g.nope..]);}c.keys.push(key);c.values.push(val);
    let selected=if let Some(ix)=&self.indexer{
        ensure!(c.index_keys.len()==p,"GLM indexer KV cursor mismatch");let k0=ln(&ix.k.mv(x,g.index_dim)?,&ix.norm,&ix.bias)?;let mut k=rope(&k0[..g.rotary],p,g.theta)?;k.extend_from_slice(&k0[g.rotary..]);c.index_keys.push(k);
        let q0=ix.q.mv(&qr,g.index_heads*g.index_dim)?;let weights=ix.weights.mv(x,g.index_heads)?;let mut iq=vec![];for h in q0.chunks_exact(g.index_dim){iq.extend(rope(&h[..g.rotary],p,g.theta)?);iq.extend_from_slice(&h[g.rotary..]);}
        let scores:Vec<_>=c.index_keys.iter().map(|k|iq.chunks_exact(g.index_dim).zip(&weights).map(|(q,&w)|((dot(q,k)/(g.index_dim as f32).sqrt()).max(0.) as f64)*(w/(g.index_heads as f32).sqrt())as f64).sum::<f64>()as f32).collect();topk(&scores,g.index_topk)?
    }else{ensure!(!previous.is_empty()&&previous.iter().all(|&i|i<=p)&&c.index_keys.is_empty(),"GLM shared DSA missing valid previous full layer selection");previous.to_vec()};
    let mut o=vec![];for h in 0..g.heads{let start=h*g.qdim();let scores:Vec<_>=selected.iter().map(|&i|dot(&q[start..start+g.qdim()],&c.keys[i][start..start+g.qdim()])/(g.qdim() as f32).sqrt()).collect();let prob=softmax(&scores)?;for j in 0..g.vdim{let v=selected.iter().zip(&prob).map(|(&i,&w)|c.values[i][h*g.vdim+j]as f64*w as f64).sum::<f64>();o.push(v as f32);}}
    Ok((self.out.mv(&o,g.hidden)?,selected))
 }
}
impl TextModel{
    pub fn state(&self)->Result<State>{self.geometry.validate()?;ensure!(self.layers.len()==78&&self.embedding.cols==self.geometry.hidden&&self.head.rows==self.embedding.rows&&self.head.cols==self.geometry.hidden&&self.norm.len()==self.geometry.hidden,"GLM original trunk/reference shape");for(l,x)in self.layers.iter().enumerate(){ensure!(x.attn.indexer.is_some()==full_indexer(l)&&matches!(x.ff,FeedForward::Dense(_))==(l<3),"GLM full/shared indexer or dense/MoE schedule mismatch: layer {l}");}Ok(State{position:0,layers:vec![LayerCache::default();self.layers.len()]})}
    pub fn step(&self,token:usize,state:&mut State)->Result<Step>{let g=self.geometry;ensure!(state.position<g.max_seq&&state.layers.len()==self.layers.len(),"GLM state bounds");let mut staged=state.clone();let p=staged.position;let mut x=self.embedding.row(token)?;let mut prev=vec![];let mut selections=vec![];let mut routes=vec![];for(l,c)in self.layers.iter().zip(&mut staged.layers){let z=rms(&x,&l.input_norm,1e-5)?;let(a,idx)=l.attn.run(g,&z,p,c,&prev)?;x=residual(&x,&a)?;let ff=rms(&x,&l.post_norm,1e-5)?;let(y,r)=l.ff.run(g,&ff)?;x=residual(&x,&y)?;prev=idx.clone();selections.push(idx);routes.push(r);}let hidden=rms(&x,&self.norm,1e-5)?;let logits=self.head.mv(&hidden,self.head.rows)?;ensure!(hidden.iter().chain(logits.iter()).all(|x|x.is_finite()),"GLM output nonfinite");staged.position+=1;*state=staged;Ok(Step{hidden,logits,selections,routes})}
}

#[cfg(test)]mod tests{
use super::*;
struct Weights{seed:u64}
fn rng(s:u64,i:u64)->u64{let mut x=s.wrapping_mul(0x9e3779b97f4a7c15).wrapping_add(i.wrapping_mul(0xbf58476d1ce4e5b9));x=(x^(x>>30)).wrapping_mul(0xbf58476d1ce4e5b9);x=(x^(x>>27)).wrapping_mul(0x94d049bb133111eb);x^(x>>31)}
impl Weights{
 fn words(&mut self,n:usize)->Vec<u64>{self.seed+=1;(0..n).map(|i|rng(self.seed,i as u64)).collect()}
 fn matrix(&mut self,o:usize,i:usize,bf:bool)->Matrix{let u=self.words(o*i);if bf{let b:Vec<_>=u.into_iter().flat_map(|v|{let x=((v>>12)%65)as f32/256.-0.125;((x.to_bits()>>16)as u16).to_le_bytes()}).collect();Matrix::from_bf16(o,i,&b).unwrap()}else{let b:Vec<_>=u.into_iter().map(|v|((v&1)as u8)*128+((4+(v>>8)%4)as u8)*8+((v>>16)&7)as u8).collect();Matrix::from_fp8(o,i,&b,&vec![1./32.;o.div_ceil(128)*i.div_ceil(128)]).unwrap()}}
 fn norm(&mut self,n:usize)->Vec<f32>{self.words(n).into_iter().map(|v|1.+(((v>>12)%7)as f32-3.)/64.).collect()}
 fn bias(&mut self,n:usize)->Vec<f32>{self.words(n).into_iter().map(|v|(((v>>12)%31)as f32-15.)/512.).collect()}
 fn mlp(&mut self,g:Geometry,m:usize)->SwiGlu{SwiGlu{gate:self.matrix(m,g.hidden,false),up:self.matrix(m,g.hidden,false),down:self.matrix(g.hidden,m,false)}}
 fn layer(&mut self,g:Geometry,l:usize)->Layer{let h=g.hidden;let input_norm=self.norm(h);let qa=self.matrix(g.qrank,h,false);let qn=self.norm(g.qrank);let qb=self.matrix(g.heads*g.qdim(),g.qrank,false);let kva=self.matrix(g.kvrank+g.rotary,h,false);let kvn=self.norm(g.kvrank);let kvb=self.matrix(g.heads*(g.nope+g.vdim),g.kvrank,false);let out=self.matrix(h,g.heads*g.vdim,false);let indexer=if full_indexer(l){Some(Indexer{q:self.matrix(g.index_heads*g.index_dim,g.qrank,false),k:self.matrix(g.index_dim,h,false),weights:self.matrix(g.index_heads,h,false),norm:self.norm(g.index_dim),bias:self.bias(g.index_dim)})}else{None};let post_norm=self.norm(h);let ff=if l<3{FeedForward::Dense(self.mlp(g,12))}else{let router=self.matrix(4,h,true);let bias=self.bias(4);let experts=(0..4).map(|_|self.mlp(g,6)).collect();let shared=self.mlp(g,6);FeedForward::Moe{router,bias,experts,shared}};Layer{input_norm,attn:Attention{qa,qn,qb,kva,kvn,kvb,out,indexer},post_norm,ff}}
}
fn fixture()->(TextModel,u64){let g=Geometry{hidden:8,qrank:4,kvrank:4,heads:2,nope:2,rotary:4,vdim:4,index_heads:2,index_dim:6,index_topk:3,expert_topk:2,theta:8000000.,max_seq:16};let mut w=Weights{seed:0};let embedding=w.matrix(16,g.hidden,true);let layers=(0..78).map(|l|w.layer(g,l)).collect();let norm=w.norm(g.hidden);let head=w.matrix(16,g.hidden,true);(TextModel{geometry:g,embedding,layers,norm,head},w.seed)}
fn soft64(x:&[f64])->Vec<f64>{let m=x.iter().copied().fold(f64::NEG_INFINITY,f64::max);let mut p:Vec<_>=x.iter().map(|x|(x-m).exp()).collect();let z=p.iter().sum::<f64>();for x in &mut p{*x/=z;}p}
#[test]fn original_glm53_all_layers_and_cached_continuous_tokens_against_independent_f64(){
    let(m,seed)=fixture();let mut state=m.state().unwrap();let r:serde_json::Value=serde_json::from_str(include_str!("fixtures/glm53_reference_golden.json")).unwrap();assert_eq!(r["seed_counter"].as_u64().unwrap(),seed);let mut max_hidden=0f64;let mut max_logits=0f64;let mut max_kl=0f64;
    for s in r["steps"].as_array().unwrap(){let tok=s["token"].as_u64().unwrap()as usize;let x=m.step(tok,&mut state).unwrap();let hidden:Vec<f64>=serde_json::from_value(s["hidden"].clone()).unwrap();let logits:Vec<f64>=serde_json::from_value(s["logits"].clone()).unwrap();let selected:Vec<Vec<usize>>=serde_json::from_value(s["selections"].clone()).unwrap();let routes:Vec<Vec<usize>>=serde_json::from_value(s["routes"].clone()).unwrap();assert_eq!(x.selections,selected,"GLM DSA selection divergence at pos {}",state.position());assert_eq!(x.routes,routes,"GLM MoE routing divergence");for(a,b)in x.hidden.iter().zip(hidden){max_hidden=max_hidden.max((*a as f64-b).abs());}for(a,&b)in x.logits.iter().zip(&logits){max_logits=max_logits.max((*a as f64-b).abs());}let p=soft64(&logits);let q=soft64(&x.logits.iter().map(|&x|x as f64).collect::<Vec<_>>());max_kl=max_kl.max(p.iter().zip(&q).map(|(p,q)|p*(p/q).ln()).sum::<f64>());}
    assert_eq!(state.position(),8);println!("GLM original 78 layers (21 full/57 shared DSA, 3 Dense/75 MoE), 8 tokens: hidden_max={max_hidden:.9e}, logits_max={max_logits:.9e}, KL={max_kl:.9e}; 624 DSA and 600 MoE selections exact");assert!(max_hidden<1e-4&&max_logits<1e-4&&max_kl<1e-3,"GLM reduced official architecture error above gate");let p=state.position();assert!(m.step(99,&mut state).is_err());assert_eq!(state.position(),p);state.reset();assert_eq!(state.position(),0);assert!(m.step(1,&mut state).is_ok());
}
#[test]fn fp8_block_scale_tail_nan_and_shape_negatives(){let mut x=vec![0x38;129*129];let m=Matrix::from_fp8(129,129,&x,&[1.,2.,3.,4.]).unwrap();assert_eq!(m.values[0],1.);assert_eq!(m.values[128],2.);assert_eq!(m.values[128*129],3.);assert_eq!(m.values[129*129-1],4.);assert!(Matrix::from_fp8(129,129,&x,&[1.,2.,3.]).is_err());x[0]=0x7f;assert!(Matrix::from_fp8(129,129,&x,&[1.,2.,3.,4.]).is_err());assert!(Matrix::from_bf16(1,2,&[1,2]).is_err());assert!(Matrix::from_fp8(1,1,&[0x38],&[f32::NAN]).is_err());let(m,_)=fixture();let mut corrupt=m.clone();corrupt.layers[3].attn.indexer=corrupt.layers[0].attn.indexer.clone();assert!(corrupt.state().is_err());}
#[test]fn original_glm53_exact_index_and_available_official_headers(){let specs=original_tensor_specs();assert_eq!(specs.len(),118629);assert_eq!((0..78).filter(|&l|full_indexer(l)).count(),21);let Some(dir)=std::env::var_os("MAXNOVA_GLM53_HEADER_DIRECTORY").map(std::path::PathBuf::from)else{return;};let index:serde_json::Value=serde_json::from_slice(&std::fs::read(dir.join("model.safetensors.index.json")).unwrap()).unwrap();let map=index["weight_map"].as_object().unwrap();assert_eq!(map.len(),specs.len());assert!(map.keys().all(|k|specs.contains_key(k)));let mut count=0;let mut shards=0;for p in std::fs::read_dir(dir).unwrap(){let p=p.unwrap().path();if !p.file_name().unwrap().to_string_lossy().ends_with(".safetensors.header.json"){continue}let data:serde_json::Value=serde_json::from_slice(&std::fs::read(&p).unwrap()).unwrap();for(n,v)in data.as_object().unwrap(){if n=="__metadata__"{continue}let s=&specs[n];let shape:Vec<usize>=serde_json::from_value(v["shape"].clone()).unwrap();assert_eq!(shape,s.shape,"original GLM shape {n}");assert!(s.dtypes.contains(&v["dtype"].as_str().unwrap()),"original GLM dtype {n}");count+=1;}shards+=1;}println!("GLM original index {}/{} exact names; available header geometry {count} tensors/{shards} official shards",map.len(),specs.len());}
}
