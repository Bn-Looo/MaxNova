//! Qwen4-35B-A3B's **native tiktoken** tokenizer, not its compatibility
//! tokenizer and not the Qwen3.8 NFC path. Independently implemented against
//! the pinned publisher's public vocabulary/contract (no remote code runs).
//! No stock model weights, hardware or production routing enabled here.
use crate::qwen38_hf::exact_file;
use anyhow::{ensure, Context, Result};
use regex::Regex;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{cmp::Reverse, collections::{BinaryHeap, HashMap}, path::Path};

pub const REVISION: &str = "849378c8db0d4537b7c6731738147378729d8920";
pub const RANK_SHA: &str = "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315";
pub const CONFIG_SHA: &str = "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15";
pub const GENERATION_SHA: &str = "fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc";
pub const RANK_BYTES: u64 = 4_827_458;
/// The exact published LF rank blob in heni86/Qwen4-35B-A3B-exl3-4.0bpw-hq
/// rev dcb026fade48763e2fa70eb56e6fb477589dee81. Its 248044 raw
/// rows/decoded byte IDs independently equal the official CRLF file.
pub const RANK_LF_SHA: &str = "8dde380a6405e935f5de16a99eb61c824f3f814dd1ed298784c72babb7a03cdd";
pub const RANK_LF_BYTES: u64 = 4_579_414;
pub const CONFIG_BYTES: u64 = 7_334;
pub const GENERATION_BYTES: u64 = 201;
pub const BASE: usize = 248_044;
pub const VOCAB: usize = 248_320;
pub const PLE_EOS: u32 = 248_044;
pub const PAD: u32 = 248_044;
pub const TOKENIZER_EOS: u32 = 248_046;
pub const STOP_IDS: [u32; 2] = [TOKENIZER_EOS, PLE_EOS];
pub const MAX_TOKENS: usize = 1_048_576;
const MAX_TEXT: usize = 4 << 20;
const MAX_WORD: usize = 128;
const PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
fn verify(data: &[u8], size: u64, hash: &str) -> Result<()> {
    ensure!(data.len() as u64 == size && format!("{:x}", Sha256::digest(data)) == hash, "not exact pinned Qwen4 publisher bytes"); Ok(())
}
// Strict canonical RFC4648 decoder. Exact rank bytes are already authenticated;
// no accepting whitespace, overlong words, interior padding or aliases.
fn base64_word(x: &[u8]) -> Result<Vec<u8>> {
    ensure!(!x.is_empty() && x.len() % 4 == 0 && x.len() <= 4 * MAX_WORD.div_ceil(3), "rank word length");
    fn sym(v: u8) -> Option<u8> { Some(match v { b'A'..=b'Z' => v-b'A', b'a'..=b'z' => v-b'a'+26, b'0'..=b'9' => v-b'0'+52, b'+' =>62,b'/'=>63,_=>return None }) }
    let mut result=Vec::new();
    for (i,c) in x.chunks_exact(4).enumerate() {
        let last=(i+1)*4==x.len();
        let a=sym(c[0]).context("rank base64 symbol")?;let b=sym(c[1]).context("rank base64 symbol")?;
        result.push((a<<2)|(b>>4));
        if c[2]==b'=' {ensure!(last&&c[3]==b'='&&(b&15)==0,"base64 noncanonical pad");continue;}
        let d=sym(c[2]).context("rank base64 symbol")?;result.push((b<<4)|(d>>2));
        if c[3]==b'=' {ensure!(last&&(d&3)==0,"base64 noncanonical pad");continue;}
        result.push((d<<6)|sym(c[3]).context("rank base64 symbol")?);
    }
    ensure!(!result.is_empty() && result.len()<=MAX_WORD,"rank byte word extent");Ok(result)
}
#[derive(Clone,Copy)]
struct Cell {id:u32,prev:Option<usize>,next:Option<usize>,live:bool}
/// `Literal` = tiktoken disallowed_special=() (literal user content),
/// `Protocol` = allowed_special="all" (trusted renderer control segments only).
#[derive(Clone,Copy,PartialEq,Eq)]pub enum Segment {Literal,Protocol}
pub struct Qwen4Tokenizer {
    id_bytes: Vec<Vec<u8>>, ids: HashMap<Vec<u8>,u32>, specials:HashMap<String,u32>, configured_special:Vec<bool>,
    byte_ids:[u32;256], pre:Regex, ws:Regex, special:Regex,
}
impl Qwen4Tokenizer {
    /// Official native publisher metadata, not compatibility tokenizer JSON.
    pub fn load(dir:&Path)->Result<Self>{
        let ranks=exact_file(dir,"tiktoken.model",RANK_BYTES,RANK_SHA)
            .or_else(|_|exact_file(dir,"tiktoken.model",RANK_LF_BYTES,RANK_LF_SHA))?;
        Self::from_exact_bytes(&ranks, &exact_file(dir,"tokenizer_config.json",CONFIG_BYTES,CONFIG_SHA)?, &exact_file(dir,"generation_config.json",GENERATION_BYTES,GENERATION_SHA)?)
    }
    /// Can consume authenticated retained bytes directly; hashes and schema
    /// are rechecked, so an arbitrary model pack cannot substitute a different
    /// tokenizer or stop IDs. No path lookup occurs in this constructor.
    pub fn from_exact_bytes(ranks:&[u8],config:&[u8],generation:&[u8])->Result<Self>{
        let hash=format!("{:x}",Sha256::digest(ranks));
        ensure!((ranks.len() as u64==RANK_BYTES&&hash==RANK_SHA)||(ranks.len() as u64==RANK_LF_BYTES&&hash==RANK_LF_SHA),
            "not an exact pinned Qwen4 rank blob");
        verify(config,CONFIG_BYTES,CONFIG_SHA)?;verify(generation,GENERATION_BYTES,GENERATION_SHA)?;
        let c:Value=serde_json::from_slice(config)?;let g:Value=serde_json::from_slice(generation)?;
        ensure!(c["tokenizer_class"]=="Qwen4Tokenizer"&&c["pretokenize_regex"]==PATTERN&&c["model_max_length"]==MAX_TOKENS&&c["bos_token"].is_null()&&c["eos_token"]=="<|im_end|>"&&c["pad_token"]=="<|endoftext|>"&&c["add_bos_token"]==false&&c["add_prefix_space"]==false&&c["errors"]=="replace"&&c["clean_up_tokenization_spaces"]==false,"Qwen4 tokenizer contract mismatch");
        ensure!(g["bos_token_id"]==PLE_EOS&&g["pad_token_id"]==PAD&&g["eos_token_id"]==json!(STOP_IDS),"Qwen4 generation stop contract mismatch");
        let mut id_bytes=vec![Vec::new();VOCAB];let mut ids=HashMap::with_capacity(BASE);
        let mut lines=0usize;
        for line in std::str::from_utf8(ranks)?.lines(){
            let (w,id)=line.split_once(' ').context("rank row syntax")?;let id:usize=id.parse()?;
            ensure!(id<BASE&&id_bytes[id].is_empty(),"duplicate/out of range rank");
            let b=base64_word(w.as_bytes())?;ensure!(ids.insert(b.clone(),id as u32).is_none(),"duplicate mergeable bytes");id_bytes[id]=b;lines+=1;
        }
        ensure!(lines==BASE && id_bytes[..BASE].iter().all(|b|!b.is_empty()),"incomplete base rank set");
        let mut byte_ids=[0u32;256];for (i,x) in byte_ids.iter_mut().enumerate(){*x=*ids.get(&[i as u8][..]).context("missing single-byte rank")?;}
        let configured=c["added_tokens_decoder"].as_object().context("missing configured specials")?;
        ensure!(configured.len()==33,"Qwen4 configured special count");let mut named=HashMap::new();let mut flags=vec![false;VOCAB];
        for(k,x)in configured { let id:usize=k.parse()?;
            ensure!(id>=BASE&&id<VOCAB&&x["normalized"]==false&&x["lstrip"]==false&&x["rstrip"]==false&&x["single_word"]==false,"unsupported added token flags");
            let n=x["content"].as_str().context("configured token text")?.to_owned();ensure!(!n.is_empty()&&named.insert(id,n).is_none(),"duplicate configured token");flags[id]=x["special"].as_bool().context("configured special flag")?;
        }
        let mut specials=HashMap::new();
        // All 276 special/reserved vocabulary IDs exist in the native
        // publisher's tiktoken.Encoding, unlike 33-only compatibility JSON.
        for (id,slot)in id_bytes.iter_mut().enumerate().skip(BASE){let n=named.remove(&id).unwrap_or_else(||format!("<|reserved_token_{id}|>"));ensure!(!ids.contains_key(n.as_bytes())&&specials.insert(n.clone(),id as u32).is_none(),"ambiguous control/mergeable bytes");*slot=n.into_bytes();}
        ensure!(named.is_empty()&&specials.get("<|im_start|>")==Some(&248045)&&specials.get("<|im_end|>")==Some(&TOKENIZER_EOS)&&specials.get("<|endoftext|>")==Some(&PAD)&&specials.get("<think>")==Some(&248068),"Qwen4 native control identity mismatch");
        let mut text=specials.keys().cloned().collect::<Vec<_>>();text.sort_by(|a,b|b.len().cmp(&a.len()).then_with(||a.cmp(b)));
        let special=Regex::new(&text.iter().map(|s|regex::escape(s)).collect::<Vec<_>>().join("|"))?;
        let pre=Regex::new(r"\A(?:(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+)")?;
        let ws=Regex::new(r"\A\s+")?;
        Ok(Self{id_bytes,ids,specials,configured_special:flags,byte_ids,pre,ws,special})
    }
    pub fn len(&self)->usize{self.id_bytes.len()}
    pub fn is_empty(&self)->bool{self.id_bytes.is_empty()}
    pub fn control_id(&self,text:&str)->Option<u32>{self.specials.get(text).copied()}
    pub fn token_bytes(&self,id:u32)->Result<&[u8]>{self.id_bytes.get(id as usize).map(Vec::as_slice).context("Qwen4 ID outside vocabulary")}
    pub fn is_native_control(&self,id:u32)->Result<bool>{self.token_bytes(id)?;Ok(id as usize>=BASE)}
    pub fn is_configured_special(&self,id:u32)->Result<bool>{self.configured_special.get(id as usize).copied().context("Qwen4 ID outside vocabulary")}
    /// Native tiktoken decode without HF padding/skip options: all bytes,
    /// including reserved IDs, then UTF-8 replacement, no NFC.
    pub fn decode(&self,ids:&[u32])->Result<String>{
        ensure!(ids.len()<=MAX_TOKENS,"Qwen4 token count bound");let mut out=Vec::new();
        for &id in ids {let b=self.token_bytes(id)?;ensure!(out.len()+b.len()<=MAX_TEXT,"Qwen4 decode byte bound");out.extend_from_slice(b);}
        let s=String::from_utf8_lossy(&out);ensure!(s.len()<=MAX_TEXT,"Qwen4 lossy decode byte bound");Ok(s.into_owned())
    }
    fn candidate(&self,l:u32,r:u32)->Option<u32>{
        let a=&self.id_bytes[l as usize];let b=&self.id_bytes[r as usize];let n=a.len()+b.len();if n>MAX_WORD{return None;}
        let mut scratch=[0u8;MAX_WORD];scratch[..a.len()].copy_from_slice(a);scratch[a.len()..n].copy_from_slice(b);self.ids.get(&scratch[..n]).copied()
    }
    fn push(&self,s:&[Cell],i:usize,h:&mut BinaryHeap<Reverse<(u32,usize,u32,u32)>>){
        if s[i].live {if let Some(j)=s[i].next {if let Some(rank)=self.candidate(s[i].id,s[j].id){h.push(Reverse((rank,i,s[i].id,s[j].id)));}}}
    }
    fn piece(&self,b:&[u8],out:&mut Vec<u32>)->Result<()>{
        if b.is_empty(){return Ok(());}if let Some(id)=self.ids.get(b){out.push(*id);ensure!(out.len()<=MAX_TOKENS,"Qwen4 token count bound");return Ok(());}
        let n=b.len();let mut s=b.iter().enumerate().map(|(i,x)|Cell{id:self.byte_ids[*x as usize],prev:i.checked_sub(1),next:if i+1<n{Some(i+1)}else{None},live:true}).collect::<Vec<_>>();
        let mut h=BinaryHeap::new();for i in 0..n{self.push(&s,i,&mut h);}
        while let Some(Reverse((rank,i,l,r)))=h.pop(){
            if !s[i].live||s[i].id!=l{continue;}let Some(j)=s[i].next else{continue;};if !s[j].live||s[j].id!=r||self.candidate(l,r)!=Some(rank){continue;}
            let prev=s[i].prev;let next=s[j].next;s[i].id=rank;s[i].next=next;s[j].live=false;if let Some(k)=next{s[k].prev=Some(i);}if let Some(k)=prev{self.push(&s,k,&mut h);}self.push(&s,i,&mut h);
        }
        let mut i=Some(0);while let Some(k)=i{out.push(s[k].id);ensure!(out.len()<=MAX_TOKENS,"Qwen4 token count bound");i=s[k].next;}Ok(())
    }
    fn ordinary(&self,text:&str,out:&mut Vec<u32>)->Result<()>{
        // IMPORTANT: the native Qwen4 Python class directly invokes tiktoken
        // on the original string. No NFC/compatibility normalization here.
        let mut rem=text;
        while !rem.is_empty(){
            let end=if let Some(m)=self.pre.find(rem){m.end()}else{let mut e=self.ws.find(rem).context("Qwen4 pretokenizer uncovered input")?.end();if e<rem.len(){if let Some((last,_))=rem[..e].char_indices().last(){if last>0{e=last;}}}e};
            ensure!(end>0,"Qwen4 pretokenizer did not advance");self.piece(&rem.as_bytes()[..end],out)?;rem=&rem[end..];
        }Ok(())
    }
    /// Explicit segment semantics. User text must always be Literal. No
    /// automatic BOS/EOS, padding, truncation, or compatibility fallback.
    pub fn encode(&self,text:&str,mode:Segment)->Result<Vec<u32>>{
        ensure!(text.len()<=MAX_TEXT,"Qwen4 input byte bound");let mut out=Vec::new();
        if mode==Segment::Protocol{let mut begin=0;for m in self.special.find_iter(text){self.ordinary(&text[begin..m.start()],&mut out)?;out.push(*self.specials.get(m.as_str()).context("Qwen4 control missing")?);ensure!(out.len()<=MAX_TOKENS,"Qwen4 token count bound");begin=m.end();}self.ordinary(&text[begin..],&mut out)?;}
        else{self.ordinary(text,&mut out)?;}Ok(out)
    }
    pub fn encode_segments(&self,segments:&[(&str,Segment)])->Result<Vec<u32>>{
        ensure!(segments.len()<=4096,"Qwen4 segment bound");let mut out=Vec::new();let mut bytes=0usize;
        for (text,mode) in segments{bytes=bytes.checked_add(text.len()).context("Qwen4 segment overflow")?;ensure!(bytes<=MAX_TEXT,"Qwen4 input budget");let v=self.encode(text,*mode)?;ensure!(out.len()+v.len()<=MAX_TOKENS,"Qwen4 token count bound");out.extend(v);}Ok(out)
    }
}
/// Native Qwen4 text-only chat subset. No compatibility Jinja or generic Qwen3
/// template fallback. Tool/media messages remain explicitly outside this API.
#[derive(Clone,Copy,Debug,PartialEq,Eq)] pub enum Role {System,Developer,User,Assistant}
#[derive(Clone,Copy,Debug,PartialEq,Eq)] pub enum Effort {Off,Low,High,XHigh}
impl Effort {fn text(self)->&'static str{match self{Self::Off=>"off",Self::Low=>"low",Self::High=>"high",Self::XHigh=>"xhigh"}}}
#[derive(Clone,Copy)]pub struct Turn<'a>{pub role:Role,pub text:&'a str,pub reasoning:Option<&'a str>}
#[derive(Clone,Copy)]pub struct ChatOptions{pub enable_thinking:Option<bool>,pub effort:Option<Effort>,pub preserve_thinking:bool,pub generation_prompt:bool}
impl Default for ChatOptions{fn default()->Self{Self{enable_thinking:None,effort:None,preserve_thinking:true,generation_prompt:true}}}
fn python_space(c:char)->bool{c.is_whitespace()||matches!(c,'\u{1c}'..='\u{1f}')}
impl Qwen4Tokenizer{
    pub fn encode_text_chat(&self,turns:&[Turn<'_>],opt:ChatOptions)->Result<Vec<u32>>{
        ensure!(!turns.is_empty()&&turns.len()<=512,"Qwen4 text chat turn bound");
        let effort=opt.effort.unwrap_or(if opt.enable_thinking==Some(false){Effort::Off}else{Effort::High});
        ensure!(!(opt.enable_thinking==Some(false)&&effort!=Effort::Off)&&!(opt.enable_thinking==Some(true)&&effort==Effort::Off),"conflicting Qwen4 thinking controls");
        let instruction=format!("Reasoning effort is set to {}.",effort.text());
        let mut chunks=Vec::new();
        // The native reference inserts an independent initial system message,
        // even when the caller already has a system message. Each scaffolding
        // and content segment is tokenized separately (not flattened).
        chunks.extend([( "<|im_start|>system\n", Segment::Protocol),(instruction.as_str(),Segment::Literal),("<|im_end|>\n",Segment::Protocol)]);
        let last_user=turns.iter().rposition(|t|t.role==Role::User);
        for (i,t) in turns.iter().enumerate(){
            ensure!(t.role==Role::Assistant||t.reasoning.is_none(),"reasoning field outside assistant");
            match t.role {
                Role::System|Role::Developer=>chunks.extend([("<|im_start|>system\n",Segment::Protocol),(t.text,Segment::Literal),("<|im_end|>\n",Segment::Protocol)]),
                Role::User=>chunks.extend([("<|im_start|>user\n",Segment::Protocol),(t.text,Segment::Literal),("<|im_end|>\n",Segment::Protocol)]),
                Role::Assistant=>{
                    let reasoning=if !opt.preserve_thinking&&last_user.is_some_and(|j|i<j){""}else{t.reasoning.unwrap_or("").trim_matches(python_space)};
                    let text=t.text.trim_matches(python_space);
                    chunks.extend([("<|im_start|>assistant\n",Segment::Protocol),("<think>",Segment::Protocol),(reasoning,Segment::Literal),("</think>",Segment::Protocol),(text,Segment::Literal),("<|im_end|>",Segment::Protocol),("\n",Segment::Protocol)]);
                }
            }
        }
        if opt.generation_prompt{chunks.extend([("<|im_start|>assistant\n",Segment::Protocol),("<think>",Segment::Protocol)]);if effort==Effort::Off{chunks.push(("</think>",Segment::Protocol));}}
        self.encode_segments(&chunks)
    }
}
