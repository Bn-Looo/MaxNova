//! Explicit read-only bridge from a verified Qwen4 carrier ID table to the
//! official **native** tokenizer. A GGUF compatibility table with renamed
//! unused/reserved slots is not native parity. Never rewrite the model or
//! its token metadata, never infer architecture/context from vocabulary size.
use crate::{ByteAlphabet,VocabData};
use crate::qwen4_native::{Qwen4Tokenizer,Segment,BASE,VOCAB,MAX_TOKENS,PLE_EOS,PAD,TOKENIZER_EOS,RANK_SHA};
use anyhow::{ensure,Result};
use sha2::{Digest,Sha256};

// Official 33 named controls are IDs 248044..248076. The 243 additional
// native reserved names must not be manufactured for a different carrier.
const FIRST_EXTRA:usize=248077;
#[derive(Clone,Copy,Debug,PartialEq,Eq)]pub enum NativeMode {Exact,KnownControls}
#[derive(Clone,Debug,PartialEq,Eq)]pub struct CarrierProof {
 pub table_identity_sha256:String,pub native_rank_sha256:&'static str,pub architecture:Option<String>,pub pre_tokenizer:Option<String>,pub carrier_context:Option<u64>,
 pub base_exact:usize,pub configured_controls_exact:usize,pub reserved_exact:usize,pub mismatched_extra_ids:Vec<u32>,pub original_unused_labels:Vec<(u32,String)>,pub token_type_counts:[usize;7],pub has_token_types:bool,pub merge_rows:usize,
 pub bos:u32,pub pad:u32,pub eos:u32,
}
fn bytes(h:&mut Sha256,b:&[u8]){h.update((b.len() as u64).to_le_bytes());h.update(b);}
fn opt_str(h:&mut Sha256,s:Option<&str>){if let Some(v)=s{h.update([1]);bytes(h,v.as_bytes());}else{h.update([0]);}}
fn opt_u64(h:&mut Sha256,s:Option<u64>){if let Some(v)=s{h.update([1]);h.update(v.to_le_bytes());}else{h.update([0]);}}
/// Real byte/id contract and carrier metadata fingerprint. This proves those
/// metadata bytes, *not* the loaded model's tensors or execution identity.
/// The runtime still must bind the selected engine/model to its own identity.
pub fn inspect_carrier(native:&Qwen4Tokenizer,data:&VocabData)->Result<CarrierProof>{
 ensure!(native.len()==VOCAB&&data.tokens.len()==VOCAB&&data.tokens.iter().all(|s|!s.is_empty()),"carrier must have full explicit 248320-ID geometry");
 ensure!(data.pre_tokenizer.as_deref()==Some("qwen4"),"carrier does not explicitly declare qwen4 pre-tokenizer");
 ensure!(data.architecture.as_ref().is_some_and(|v|!v.is_empty()),"missing carrier architecture; no family guess");
 ensure!(data.bos_token_id==Some(PLE_EOS)&&data.pad_token_id==Some(PAD)&&data.eos_token_id==Some(TOKENIZER_EOS),"carrier declared BOS/PAD/EOS differ from verified generation profile");
 ensure!(data.token_types.is_empty()||data.token_types.len()==VOCAB,"carrier token type cardinality");
 let alphabet=ByteAlphabet::new();let mut h=Sha256::new();h.update(b"MaxNova/Qwen4/carrier-token-contract-v1\0");
 opt_str(&mut h,data.architecture.as_deref());opt_str(&mut h,data.pre_tokenizer.as_deref());opt_u64(&mut h,data.context_length);opt_u64(&mut h,data.embedding_length);opt_str(&mut h,data.chat_template.as_deref());
 for id in [PLE_EOS,PAD,TOKENIZER_EOS]{h.update(id.to_le_bytes());}
 let mut base=0;let mut configured=0;let mut extra=0;let mut mismatch=Vec::new();let mut labels=Vec::new();let mut type_counts=[0usize;7];
 for(id,s)in data.tokens.iter().enumerate(){
  ensure!(s.len()<=4096,"carrier token surface bound");
  let raw=if id<BASE{let b=alphabet.decode_str(s);ensure!(alphabet.encode_bytes(&b)==*s,"carrier base byte alphabet incompatible at ID {id}");b}else{s.as_bytes().to_vec()};
  h.update((id as u32).to_le_bytes());bytes(&mut h,&raw);
  if let Some(&t)=data.token_types.get(id){ensure!((0..=6).contains(&t),"carrier token type unsupported");type_counts[t as usize]+=1;h.update(t.to_le_bytes());}else{h.update((-1i32).to_le_bytes());}
  let same=raw.as_slice()==native.token_bytes(id as u32)?;
  if id<BASE{ensure!(same,"carrier base bytes mismatch at ID {id}");base+=1;}
  else if id<FIRST_EXTRA{ensure!(same,"carrier named protocol/control bytes mismatch at ID {id}");configured+=1;}
  else if same{extra+=1;}else{
   // User's actual GGUF metadata (independent Windows readback) has exactly
   // 243 unused GGUF token_type=5 entries named [PAD248077]..[PAD248319].
   // Allow this narrowly verified carrier convention, never an arbitrary
   // differing native ID surface. Keep its original label verbatim.
   ensure!(data.token_types.get(id)==Some(&5)&&s==&format!("[PAD{id}]"),"carrier extra reserved ID {id} is neither exact native nor explicit unused GGUF padding");
   mismatch.push(id as u32);labels.push((id as u32,s.clone()));
  }
 }
 h.update((data.merges.len() as u64).to_le_bytes());for m in &data.merges{ensure!(m.len()<=8192,"carrier merge bound");bytes(&mut h,m.as_bytes());}
 Ok(CarrierProof{table_identity_sha256:format!("{:x}",h.finalize()),native_rank_sha256:RANK_SHA,architecture:data.architecture.clone(),pre_tokenizer:data.pre_tokenizer.clone(),carrier_context:data.context_length,base_exact:base,configured_controls_exact:configured,reserved_exact:configured+extra,mismatched_extra_ids:mismatch,original_unused_labels:labels,token_type_counts:type_counts,has_token_types:!data.token_types.is_empty(),merge_rows:data.merges.len(),bos:PLE_EOS,pad:PAD,eos:TOKENIZER_EOS})
}
/// Owner/engine explicitly supplies approved carrier metadata identity and a
/// verified context cap. No fallback, no implicit mode promotion, no
/// rewriting model token map. Unknown extra reserved IDs fail closed in both
/// directions. Model output sampling policy is NOT altered here.
pub struct NativeCarrier<'a>{native:&'a Qwen4Tokenizer,proof:CarrierProof,mode:NativeMode,allowed:Vec<bool>,context:usize}
impl<'a> NativeCarrier<'a>{
 pub fn new(native:&'a Qwen4Tokenizer,data:&VocabData,mode:NativeMode,approved_table_identity:&str,engine_context:usize)->Result<Self>{
  let proof=inspect_carrier(native,data)?;
  ensure!(proof.table_identity_sha256==approved_table_identity,"actual carrier token metadata identity differs from approved engine binding");
  ensure!(engine_context>0&&engine_context<=MAX_TOKENS&&proof.carrier_context.map_or(true,|n|(engine_context as u64)<=n),"explicit engine context exceeds carrier/native bound");
  if mode==NativeMode::Exact{ensure!(proof.mismatched_extra_ids.is_empty(),"carrier reserved IDs differ; exact native mode unavailable");}
  let mut allowed=vec![true;VOCAB];for &id in &proof.mismatched_extra_ids{allowed[id as usize]=false;}
  Ok(Self{native,proof,mode,allowed,context:engine_context})
 }
 pub fn proof(&self)->&CarrierProof{&self.proof}pub fn mode(&self)->NativeMode{self.mode}pub fn context_limit(&self)->usize{self.context}
 /// Diagnostics only: original unused carrier label, never a native token alias.
 pub fn carrier_unused_label(&self,id:u32)->Option<&str>{self.proof.original_unused_labels.iter().find(|(n,_)|*n==id).map(|(_,s)|s.as_str())}
 /// Validate prompt/generated IDs against the *actual carrier* before any
 /// native decoding or execution. No silent dropping or ID remap.
 pub fn validate_ids(&self,ids:&[u32])->Result<()>{
  ensure!(ids.len()<=self.context,"verified carrier context exceeded");
  for(i,&id)in ids.iter().enumerate(){ensure!(self.allowed.get(id as usize)==Some(&true),"unverified carrier reserved/unknown ID {id} at position {i}; refuse native reinterpretation");}Ok(())
 }
 pub fn encode(&self,text:&str,mode:Segment)->Result<Vec<u32>>{
  let ids=self.native.encode(text,mode)?;self.validate_ids(&ids)?;
  if mode==Segment::Literal{ensure!(ids.iter().all(|&id|(id as usize)<BASE),"literal native encoding emitted a control ID");}Ok(ids)
 }
 /// Use the selected model family's own renderer. This bridge intentionally
 /// does NOT substitute Qwen4_moe native chat protocol for Qwen4exp or another
 /// family merely because their raw vocabulary is identical.
 pub fn encode_segments(&self,segments:&[(&str,Segment)])->Result<Vec<u32>>{
  let ids=self.native.encode_segments(segments)?;self.validate_ids(&ids)?;Ok(ids)
 }
 pub fn decode(&self,ids:&[u32])->Result<String>{self.validate_ids(ids)?;self.native.decode(ids)}
}
