// SPDX-License-Identifier: AGPL-3.0-only
//! Private, opt-in JGEN transport. Buffered verified JSON only. No HTTP route.
use super::grammar_lab::{LabGrammar,LabReceipt};
use anyhow::{bail,ensure,Context,Result};
use serde::{Deserialize,Deserializer,de::{Visitor,MapAccess,SeqAccess,Error as _}};
use serde_json::{Map,Value};
use std::{
    collections::{BTreeMap,BTreeSet},fmt,fs::{self,File,OpenOptions},
    io::{Read,Write},net::{Shutdown,TcpStream},path::{Path,PathBuf},
    sync::atomic::{AtomicBool,Ordering},time::{Duration,Instant},
};

const MAX_SCHEMA:usize=65536;
const MAX_OUTPUT:usize=4*1024*1024;
const MAX_PIECE:usize=65536;
const MAX_REPLY_LINE:usize=2*MAX_PIECE+128;
const MAX_SHARDS:usize=32;
const PROBE:&str="JINFO ID\n";

#[derive(Clone,Debug,PartialEq,Eq)]
struct Stamp([u64;5]);
impl Stamp {
    fn parse(v:&str)->Result<Self>{
        let parts:Vec<_>=v.split(':').collect();ensure!(parts.len()==5,"bad mapped-file identity tuple");
        let mut a=[0;5];for (dst,p) in a.iter_mut().zip(parts){*dst=p.parse()?;}
        ensure!(a[1]!=0 && a[2]>=24 && a[4]<1_000_000_000,"invalid mapped-file identity");
        Ok(Self(a))
    }
    #[cfg(test)] fn wire(&self)->String{self.0.iter().map(u64::to_string).collect::<Vec<_>>().join(":")}
}
fn stamp(file:&File)->Result<Stamp>{
    #[cfg(unix)] {
        use std::os::unix::fs::MetadataExt;
        let m=file.metadata()?;
        ensure!(m.is_file()&&m.ino()!=0&&m.size()>=24&&m.mtime()>=0&&m.mtime_nsec()>=0&&m.mtime_nsec()<1_000_000_000,"invalid GGUF file identity");
        Ok(Stamp([m.dev(),m.ino(),m.size(),m.mtime() as u64,m.mtime_nsec() as u64]))
    }
    #[cfg(windows)] {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Storage::FileSystem::{GetFileInformationByHandle,BY_HANDLE_FILE_INFORMATION};
        let mut v:BY_HANDLE_FILE_INFORMATION=unsafe{std::mem::zeroed()};
        let ok=unsafe{GetFileInformationByHandle(file.as_raw_handle() as _,&mut v)};
        ensure!(ok!=0 && v.dwFileAttributes & (0x10|0x400)==0,"cannot read plain GGUF file identity");
        let node=(u64::from(v.nFileIndexHigh)<<32)|u64::from(v.nFileIndexLow);
        let bytes=(u64::from(v.nFileSizeHigh)<<32)|u64::from(v.nFileSizeLow);
        let modified=(u64::from(v.ftLastWriteTime.dwHighDateTime)<<32)|u64::from(v.ftLastWriteTime.dwLowDateTime);
        ensure!(node!=0&&bytes>=24,"invalid GGUF file identity");
        Ok(Stamp([u64::from(v.dwVolumeSerialNumber),node,bytes,modified,0]))
    }
    #[cfg(not(any(unix,windows)))] { let _=file;bail!("file identity readback unsupported"); }
}
fn shard_paths(path:&Path)->Result<Vec<PathBuf>>{
    let fname=path.file_name().and_then(|s|s.to_str()).context("invalid GGUF filename")?;
    let stem=fname.strip_suffix(".gguf").context("grammar lab requires GGUF")?;
    if let Some((left,total))=stem.rsplit_once("-of-"){
        if total.len()==5 && total.bytes().all(|c|c.is_ascii_digit()) {
            let (base,index)=left.rsplit_once('-').context("invalid GGUF shard name")?;
            ensure!(index=="00001"&&!base.is_empty(),"use first GGUF shard");
            let count:usize=total.parse()?;
            ensure!((1..=MAX_SHARDS).contains(&count),"model shard count outside lab bound");
            return Ok((1..=count).map(|i|path.with_file_name(format!("{base}-{i:05}-of-{count:05}.gguf"))).collect());
        }
    }
    Ok(vec![path.to_owned()])
}
/// Retain readonly open handles for the entire selected lab launch. The
/// native V2 receipt must match every ordered OS object stamp. This is file
/// object/size/write-time identity, not a cryptographic content attestation.
pub(super) struct LabArtifacts{
    paths:Vec<PathBuf>, files:Vec<File>, stamps:Vec<Stamp>,
}
impl LabArtifacts{
    pub(super) fn open(path:&Path)->Result<Self>{
        let paths=shard_paths(path)?;let mut files=Vec::new();let mut stamps=Vec::new();
        for p in &paths{
            let meta=fs::symlink_metadata(p)?;ensure!(meta.is_file(),"GGUF shard is not a plain file");
            let mut opts=OpenOptions::new();opts.read(true);
            #[cfg(windows)] {
                use std::os::windows::fs::OpenOptionsExt;
                opts.custom_flags(0x00200000).share_mode(1); // no new writers/delete while held
            }
            #[cfg(target_os="linux")] {
                use std::os::unix::fs::OpenOptionsExt;
                opts.custom_flags(0x20000|0x800); // O_NOFOLLOW | O_NONBLOCK
            }
            let mut f=opts.open(p)?;
            let id=stamp(&f)?;let mut magic=[0;4];f.read_exact(&mut magic)?;
            ensure!(&magic==b"GGUF" && stamp(&f)?==id,"not a stable GGUF shard");
            ensure!(!stamps.contains(&id),"duplicate model shard identity");
            stamps.push(id);files.push(f);
        }
        let out=Self{paths,files,stamps};out.verify()?;Ok(out)
    }
    pub(super) fn verify(&self)->Result<()>{
        for ((f,s),p) in self.files.iter().zip(&self.stamps).zip(&self.paths){
            ensure!(stamp(f)?==*s,"opened GGUF was changed");
            // Also reject a changed path binding (Linux rename while held).
            let mut o=OpenOptions::new();o.read(true);
            #[cfg(windows)] {use std::os::windows::fs::OpenOptionsExt;o.custom_flags(0x00200000).share_mode(1);}
            #[cfg(target_os="linux")] {use std::os::unix::fs::OpenOptionsExt;o.custom_flags(0x20000|0x800);}
            ensure!(fs::symlink_metadata(p)?.is_file()&&stamp(&o.open(p)?)?==*s,"GGUF path identity changed");
        }
        Ok(())
    }
}
fn negotiate(reply:&str,artifacts:&LabArtifacts)->Result<LabReceipt>{
    let f:Vec<_>=reply.split_ascii_whitespace().collect();
    ensure!(f.len()>=7&&f[0]=="JINFO"&&f[1]=="LAB_V2","worker has no exact private grammar identity receipt");
    let n:usize=f[5].parse()?;
    ensure!(n>0&&n<=MAX_SHARDS&&f.len()==6+n&&n==artifacts.stamps.len(),"GGUF shard receipt count mismatch");
    let received=f[6..].iter().map(|s|Stamp::parse(s)).collect::<Result<Vec<_>>>()?;
    ensure!(received==artifacts.stamps,"worker loaded a different/changed GGUF artifact");
    let legacy=format!("JINFO LAB_V1 {} {} {}",f[2],f[3],f[4]);
    let receipt=LabReceipt::parse(&legacy).map_err(anyhow::Error::msg)?;
    ensure!(receipt.vocab_width()<=500_000,"lab vocabulary bound");
    Ok(receipt)
}

// Decode exact raw JSON with duplicate-key detection. serde_json::Value's
// default map visitor would silently accept duplicate escaped keys.
struct Unique(Value);
impl<'de> Deserialize<'de> for Unique{
    fn deserialize<D:Deserializer<'de>>(d:D)->std::result::Result<Self,D::Error>{
        struct V;
        impl<'de> Visitor<'de> for V{
            type Value=Unique;
            fn expecting(&self,f:&mut fmt::Formatter)->fmt::Result{f.write_str("unique-key JSON")}
            fn visit_bool<E:serde::de::Error>(self,v:bool)->std::result::Result<Unique,E>{Ok(Unique(Value::Bool(v)))}
            fn visit_i64<E:serde::de::Error>(self,v:i64)->std::result::Result<Unique,E>{Ok(Unique(Value::from(v)))}
            fn visit_u64<E:serde::de::Error>(self,v:u64)->std::result::Result<Unique,E>{Ok(Unique(Value::from(v)))}
            fn visit_f64<E:serde::de::Error>(self,v:f64)->std::result::Result<Unique,E>{
                Ok(Unique(Value::Number(serde_json::Number::from_f64(v).ok_or_else(||E::custom("nonfinite JSON number"))?)))
            }
            fn visit_str<E:serde::de::Error>(self,v:&str)->std::result::Result<Unique,E>{Ok(Unique(Value::String(v.to_owned())))}
            fn visit_string<E:serde::de::Error>(self,v:String)->std::result::Result<Unique,E>{Ok(Unique(Value::String(v)))}
            fn visit_unit<E:serde::de::Error>(self)->std::result::Result<Unique,E>{Ok(Unique(Value::Null))}
            fn visit_none<E:serde::de::Error>(self)->std::result::Result<Unique,E>{Ok(Unique(Value::Null))}
            fn visit_seq<A:SeqAccess<'de>>(self,mut a:A)->std::result::Result<Unique,A::Error>{
                let mut out=Vec::new();while let Some(Unique(v))=a.next_element()?{out.push(v);}Ok(Unique(Value::Array(out)))
            }
            fn visit_map<A:MapAccess<'de>>(self,mut a:A)->std::result::Result<Unique,A::Error>{
                let mut out=Map::new();
                while let Some(k)=a.next_key::<String>()?{
                    if out.contains_key(&k){return Err(A::Error::custom("duplicate JSON key"));}
                    let Unique(v)=a.next_value()?;out.insert(k,v);
                }Ok(Unique(Value::Object(out)))
            }
        }
        d.deserialize_any(V)
    }
}
#[derive(Debug)]
enum Rule {
    Object(Option<(BTreeMap<String,Rule>,BTreeSet<String>)>),
    Array(Option<Box<Rule>>),String,Number,Integer,Boolean,Null,
}
fn compile_rule(v:&Value,depth:u32,count:&mut u32)->Result<Rule>{
    *count+=1;ensure!(depth<=32&&*count<=1024,"schema complexity limit");
    let j=v.as_object().context("schema node must be an object")?;
    let t=j.get("type").and_then(Value::as_str).context("explicit single schema type required")?;
    for(k,x)in j {
        match k.as_str(){
            "type"=>{},
            "description"|"title"=>ensure!(x.is_string(),"schema annotation must be string"),
            "properties"|"required"|"additionalProperties" if t=="object"=>{},
            "items" if t=="array"=>{},
            _=>bail!("unsupported schema keyword: {k}"),
        }
    }
    Ok(match t{
        "object"=>{
            if j.contains_key("properties")||j.contains_key("required")||j.contains_key("additionalProperties"){
                ensure!(j.get("additionalProperties").and_then(Value::as_bool)==Some(false),"closed object needs additionalProperties:false");
                let mut props=BTreeMap::new();let mut required=BTreeSet::new();
                if let Some(x)=j.get("properties"){
                    let m=x.as_object().context("properties must be an object")?;
                    ensure!(m.len()<=64,"property count limit");
                    for(k,v)in m{
                        ensure!(serde_json::to_string(k)?.len()<=1024,"encoded key too large");
                        props.insert(k.clone(),compile_rule(v,depth+1,count)?);
                    }
                }
                if let Some(x)=j.get("required"){
                    let a=x.as_array().context("required must be an array")?;
                    ensure!(a.len()<=64,"required count limit");
                    for k in a{
                        let k=k.as_str().context("required name is not a string")?;
                        ensure!(props.contains_key(k)&&required.insert(k.to_owned()),"unknown or duplicate required property");
                    }
                }
                Rule::Object(Some((props,required)))
            }else{Rule::Object(None)}
        }
        "array"=>Rule::Array(j.get("items").map(|x|compile_rule(x,depth+1,count).map(Box::new)).transpose()?),
        "string"=>Rule::String,"number"=>Rule::Number,"integer"=>Rule::Integer,
        "boolean"=>Rule::Boolean,"null"=>Rule::Null,
        _=>bail!("unsupported schema type"),
    })
}
pub(super) fn validate_contract(g:LabGrammar<'_>)->Result<()>{compile(g).map(|_|())}
pub(super) fn validate_output_contract(g:LabGrammar<'_>,text:&str)->Result<()> {
    ensure!(!text.is_empty()&&text.len()<=MAX_OUTPUT,"native JSON output byte limit");
    let Unique(value)=serde_json::from_str(text).context("invalid/duplicate JSON in native result")?;
    validate_depth(&value,1)?;validate_rule(&compile(g)?,&value)
}
fn compile(g:LabGrammar<'_>)->Result<Rule>{
    match g{
        LabGrammar::Object=>Ok(Rule::Object(None)),
        LabGrammar::Schema(raw)=>{
            ensure!(!raw.is_empty()&&raw.len()<=MAX_SCHEMA,"schema byte limit");
            let Unique(v)=serde_json::from_str(raw).context("invalid or duplicate schema JSON")?;
            let r=compile_rule(&v,1,&mut 0)?;
            ensure!(matches!(r,Rule::Object(_)),"schema root must be object");Ok(r)
        }
    }
}
fn validate_rule(r:&Rule,v:&Value)->Result<()>{
    match r {
        Rule::Object(closed)=>{
            let obj=v.as_object().context("expected output object")?;
            if let Some((props,required))=closed{
                ensure!(required.iter().all(|k|obj.contains_key(k)),"missing required key");
                for (k,x) in obj{validate_rule(props.get(k).context("unexpected output key")?,x)?;}
            }
        }
        Rule::Array(items)=>{let a=v.as_array().context("expected array")?;if let Some(r)=items{for x in a{validate_rule(r,x)?;}}}
        Rule::String=>ensure!(v.is_string(),"expected string"),
        Rule::Number=>ensure!(v.is_number(),"expected number"),
        // Conservative finite host integer range; outside this range is an
        // explicit error, never rounded and reported as schema success.
        Rule::Integer=>ensure!(v.is_i64()||v.is_u64(),"expected representable canonical integer"),
        Rule::Boolean=>ensure!(v.is_boolean(),"expected boolean"),
        Rule::Null=>ensure!(v.is_null(),"expected null"),
    }Ok(())
}
fn validate_depth(v:&Value,depth:u32)->Result<()>{
    if let Some(o)=v.as_object(){
        ensure!(depth<=64,"JSON nesting outside grammar bound");
        for x in o.values(){validate_depth(x,depth+1)?;}
    }else if let Some(a)=v.as_array(){
        ensure!(depth<=64,"JSON nesting outside grammar bound");
        for x in a{validate_depth(x,depth+1)?;}
    }Ok(())
}
fn check(cancel:&AtomicBool,deadline:Instant)->Result<()>{
    ensure!(!cancel.load(Ordering::Acquire),"grammar request cancelled");
    ensure!(Instant::now()<deadline,"grammar request deadline");Ok(())
}
struct Wire {
    sock:TcpStream,buf:Vec<u8>,
}
impl Wire{
    fn read_line(&mut self,cap:usize,cancel:&AtomicBool,deadline:Instant)->Result<String>{
        loop{
            check(cancel,deadline)?;
            if let Some(i)=self.buf.iter().position(|b|*b==b'\n'){
                ensure!(i<=cap,"grammar wire line too large");
                let line:Vec<_>=self.buf.drain(..=i).collect();
                let line=String::from_utf8(line)?;
                ensure!(!line.contains('\r'),"unexpected CR on grammar wire");
                return Ok(line[..line.len()-1].to_owned());
            }
            ensure!(self.buf.len()<=cap,"unterminated grammar wire line too large");
            let mut tmp=[0u8;4096];
            match self.sock.read(&mut tmp){
                Ok(0)=>bail!("worker closed before grammar terminal receipt"),
                Ok(n)=>self.buf.extend_from_slice(&tmp[..n]),
                Err(e) if matches!(e.kind(),std::io::ErrorKind::TimedOut|std::io::ErrorKind::WouldBlock|std::io::ErrorKind::Interrupted)=>{},
                Err(e)=>return Err(e.into()),
            }
        }
    }
    fn send(&mut self,line:&str)->Result<()>{self.sock.write_all(line.as_bytes())?;self.sock.flush()?;Ok(())}
    fn send_checked(&mut self,line:&str,cancel:&AtomicBool,deadline:Instant)->Result<()>{
        let mut rem=line.as_bytes();
        while !rem.is_empty(){
            check(cancel,deadline)?;
            match self.sock.write(&rem[..rem.len().min(65536)]){
                Ok(0)=>bail!("worker closed during grammar command"),
                Ok(n)=>rem=&rem[n..],
                Err(e) if matches!(e.kind(),std::io::ErrorKind::TimedOut|std::io::ErrorKind::WouldBlock|std::io::ErrorKind::Interrupted)=>{},
                Err(e)=>return Err(e.into()),
            }
        }
        self.sock.flush()?;Ok(())
    }
}
#[derive(Debug)]
pub struct LabJsonResult{
    pub json:String,pub request_id:u64,pub prompt_tokens:u64,pub generated_tokens:u64,
    pub cached_tokens:u64,pub finish_reason:String,pub prefill_ms:f64,pub decode_ms:f64,
}
fn parse_metric(s:&str)->Result<f64>{let v:f64=s.parse()?;ensure!(v.is_finite()&&v>=0.0,"invalid timing");Ok(v)}
pub(super) fn probe_owned_socket(socket:TcpStream,artifacts:&LabArtifacts)->Result<()>{
    artifacts.verify()?;
    socket.set_read_timeout(Some(Duration::from_millis(100)))?;
    socket.set_write_timeout(Some(Duration::from_millis(100)))?;
    let mut w=Wire{sock:socket,buf:Vec::new()};
    let cancel=AtomicBool::new(false);
    let deadline=Instant::now()+Duration::from_secs(5);
    w.send_checked(PROBE,&cancel,deadline)?;
    negotiate(&w.read_line(8192,&cancel,deadline)?,artifacts)?;
    artifacts.verify()
}

/// Socket must be obtained from verified owned child, never remote address.
/// Exactly one JINFO ID and JGEN per connection; fail closed, no fallback.
#[cfg(test)]
pub(super) fn run_on_owned_socket<F>(
    socket:TcpStream,artifacts:&LabArtifacts,request_id:u64,prompt_count:usize,budget:u32,
    grammar:LabGrammar<'_>,cancel:&AtomicBool,timeout:Duration,builder:F,
)->Result<LabJsonResult> where F:FnOnce(&LabReceipt)->Result<String>{
    run_on_owned_socket_stream(socket,artifacts,request_id,prompt_count,budget,grammar,cancel,timeout,builder,|_,_|Ok(()))
}

/// Actual JT raw pieces emitted by the current native JGEN request. `on_delta`
/// is called as each complete UTF-8 prefix becomes available, before D. A
/// provisional delta is not a completed JSON value; only the final verified
/// D + exact schema/identity check can return `LabJsonResult`.
pub(super) fn run_on_owned_socket_stream<F,G>(
    socket:TcpStream,artifacts:&LabArtifacts,request_id:u64,prompt_count:usize,budget:u32,
    grammar:LabGrammar<'_>,cancel:&AtomicBool,timeout:Duration,builder:F,mut on_delta:G,
)->Result<LabJsonResult> where F:FnOnce(&LabReceipt)->Result<String>,G:FnMut(&str,u64)->Result<()> {
    let rule=compile(grammar)?;artifacts.verify()?;
    ensure!(request_id>0&&request_id<=i64::MAX as u64&&prompt_count>0&&budget>0,"invalid request envelope");
    ensure!(timeout>Duration::ZERO&&timeout<=Duration::from_secs(1800),"invalid timeout");
    let deadline=Instant::now()+timeout;
    socket.set_read_timeout(Some(Duration::from_millis(100)))?;
    socket.set_write_timeout(Some(Duration::from_millis(100)))?;
    let mut w=Wire{sock:socket,buf:Vec::new()};
    check(cancel,deadline)?;w.send_checked(PROBE,cancel,deadline)?;
    let receipt=negotiate(&w.read_line(8192,cancel,deadline.min(Instant::now()+Duration::from_secs(5)))?,artifacts)?;
    artifacts.verify()?;check(cancel,deadline)?;
    let line=builder(&receipt)?;
    let [a,b]=receipt.eos_ids();
    let prefix=format!("JGEN {request_id} {budget} 2 {a} {b} {prompt_count} ");
    ensure!(line.starts_with(&prefix)&&line.ends_with('\n')&&!line[..line.len()-1].contains(['\r','\n']),"refusing mismatched or malformed JGEN command");
    // A failed write may have sent a partial line; always tear down socket.
    let mut dispatched=false;
    let result=(||{
        w.send_checked(&line,cancel,deadline)?;
        dispatched=true;
        check(cancel,deadline)?;
        let mut cached=None;
        let mut bytes=Vec::new();let mut tokens=0u64;let mut delivered=0usize;
        loop {
            let line=w.read_line(MAX_REPLY_LINE,cancel,deadline)?;
            let f:Vec<_>=line.split_ascii_whitespace().collect();
            ensure!(f.len()>=2&&f[1].parse::<u64>().ok()==Some(request_id),"foreign or malformed grammar request receipt");
            match f[0]{
                "C"=>{
                    ensure!(f.len()==4&&cached.is_none()&&tokens==0,"invalid prefill receipt");
                    let total=f[2].parse::<u64>()?;let cache=f[3].parse::<u64>()?;
                    ensure!(total==prompt_count as u64&&cache<=total,"prefill count mismatch");
                    cached=Some(cache);
                }
                "JT"=>{
                    ensure!(f.len()==4&&cached.is_some()&&tokens<u64::from(budget),"token without valid prefill or beyond budget");
                    let id=f[2].parse::<i32>()?;
                    ensure!(id>=0&&(id as usize)<receipt.vocab_width()&&!receipt.eos_ids().contains(&id),"illegal emitted token id");
                    ensure!(!f[3].is_empty()&&f[3].len()%2==0&&f[3].len()<=MAX_PIECE*2,"invalid token piece size");
                    let piece=hex::decode(f[3]).context("invalid raw token bytes")?;
                    ensure!(piece.len()<=MAX_OUTPUT-bytes.len(),"grammar result byte budget");
                    bytes.extend_from_slice(&piece);tokens+=1;
                    // Only scan the unconsumed raw suffix (at most one token
                    // piece + 3 carry bytes), never decode with lossy text.
                    let suffix=&bytes[delivered..];
                    let ready=match std::str::from_utf8(suffix){Ok(_)=>suffix.len(),Err(e)=>{ensure!(e.error_len().is_none(),"invalid UTF-8 in native JSON token stream");e.valid_up_to()}};
                    ensure!(suffix.len()-ready<=3,"unbounded UTF-8 token suffix");
                    if ready>0 {check(cancel,deadline)?;on_delta(std::str::from_utf8(&suffix[..ready])?,tokens)?;delivered+=ready;check(cancel,deadline)?;}
                }
                "D"=>{
                    ensure!(f.len()>=3,"invalid native terminal receipt");
                    if f[2]=="cancel"||f[2]=="cancelled" {bail!("native grammar cancelled");}
                    ensure!(matches!(f[2],"done"|"length"),"native grammar failed");
                    ensure!(f.len()==12,"incomplete native terminal receipt");
                    let (p,n)=(f[3].parse::<u64>()?,f[4].parse::<u64>()?);
                    let (pre,dec)=(parse_metric(f[5])?,parse_metric(f[6])?);
                    let cache=f[10].parse::<u64>()?;
                    ensure!(p==prompt_count as u64&&n==tokens&&tokens>0&&cached==Some(cache)&&
                       f[7]=="0"&&f[8]=="0"&&f[9]=="0"&&f[11]=="0","terminal metrics or drafter mismatch");
                    ensure!((f[2]=="length"&&n==u64::from(budget))||(f[2]=="done"&&n<u64::from(budget)),"finish reason/budget mismatch");
                    check(cancel,deadline)?;
                    ensure!(delivered==bytes.len(),"incomplete UTF-8 at native terminal");
                    let json=String::from_utf8(bytes).context("invalid generated UTF-8")?;
                    let Unique(value)=serde_json::from_str(&json).context("incomplete/invalid/duplicate generated JSON")?;
                    validate_depth(&value,1)?;
                    validate_rule(&rule,&value)?;
                    artifacts.verify()?;check(cancel,deadline)?;
                    return Ok(LabJsonResult{json,request_id,prompt_tokens:p,generated_tokens:n,cached_tokens:cache,finish_reason:f[2].into(),prefill_ms:pre,decode_ms:dec});
                }
                _=>bail!("unsupported grammar wire event"),
            }
        }
    })();
    if result.is_err(){
        // Request-specific cancellation only; EOF also cancels the native
        // worker's connection. Never issue global cancellation or retry GEN.
        if dispatched{let _=w.send(&format!("X {request_id}\n"));}
        let _=w.sock.shutdown(Shutdown::Both);
    }
    result
}

#[cfg(test)]
mod tests{
    use super::*;
    use super::super::grammar_lab::build_lab_request;
    use std::{io::{BufRead,BufReader},net::TcpListener,sync::{Arc,mpsc},thread};
    const SCHEMA:&str=r#"{"type":"object","additionalProperties":false,"properties":{"id":{"type":"integer"},"name":{"type":"string"}},"required":["id","name"]}"#;
    struct Temp(PathBuf);
    impl Temp{
        fn create()->Self{
            let mut counter=0;
            loop{
                let name=format!("maxnova-grammar-{}-{}-{}",std::process::id(),
                    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos(),counter);
                let p=std::env::temp_dir().join(name);
                match fs::create_dir(&p){Ok(())=>return Self(p),Err(e)if e.kind()==std::io::ErrorKind::AlreadyExists=>counter+=1,Err(e)=>panic!("{e}")}
            }
        }
        fn model(&self)->PathBuf{
            let m=self.0.join("fixture.gguf");
            let mut bytes=b"GGUF".to_vec();bytes.extend([0u8;28]);
            fs::write(&m,bytes).unwrap();m
        }
    }
    impl Drop for Temp{fn drop(&mut self){let _=fs::remove_file(self.0.join("fixture.gguf"));let _=fs::remove_dir(&self.0);}}
    fn reply(a:&LabArtifacts)->String{
        format!("JINFO LAB_V2 20 18 19 {} {}\n",a.stamps.len(),a.stamps.iter().map(Stamp::wire).collect::<Vec<_>>().join(" "))
    }
    fn create_wire()->(TcpStream,TcpStream){
        let l=TcpListener::bind("127.0.0.1:0").unwrap();
        let a=TcpStream::connect(l.local_addr().unwrap()).unwrap();
        let b=l.accept().unwrap().0;
        b.set_read_timeout(Some(Duration::from_secs(3))).unwrap();(a,b)
    }
    fn send_fragments(s:&mut TcpStream,line:&str){
        for chunk in line.as_bytes().chunks(3){s.write_all(chunk).unwrap();}
    }
    fn jt(id:u64,token:u32,b:&[u8])->String{format!("JT {id} {token} {}\n",hex::encode(b))}
    fn builder<'a>(id:u64,g:LabGrammar<'a>)->impl FnOnce(&LabReceipt)->Result<String>+'a {
        move |r|build_lab_request(r,&format!("GEN {id} 8 2 18 19 2 1 2 0\n"),g).map_err(anyhow::Error::msg)
    }
    fn expected(a:&LabArtifacts,events:Vec<String>,g:LabGrammar<'_>,ok:bool){
        let (a_sock,mut b)=create_wire();let r=reply(a);
        let t=thread::spawn(move||{
            let mut reader=BufReader::new(b.try_clone().unwrap());
            let mut q=String::new();reader.read_line(&mut q).unwrap();assert_eq!(q,PROBE);
            send_fragments(&mut b,&r);q.clear();reader.read_line(&mut q).unwrap();
            assert!(q.starts_with("JGEN 7 8 2 18 19 2 1 2 0 JGRAMMAR "));assert!(!q.starts_with("GEN"));
            for l in events{if b.write_all(l.as_bytes()).is_err(){break;}}
            if !ok{
                q.clear();if reader.read_line(&mut q).unwrap_or(0)>0{assert_eq!(q,"X 7\n");}
            }
        });
        let cancel=AtomicBool::new(false);
        let got=run_on_owned_socket(a_sock,a,7,2,8,g,&cancel,Duration::from_secs(3),builder(7,g));
        assert_eq!(got.is_ok(),ok,"{got:?}");
        if let Ok(v)=got{
            assert_eq!(v.request_id,7);assert_eq!(v.prompt_tokens,2);assert_eq!(v.finish_reason,"done");
            assert_eq!(v.json,"{\"id\":7,\"name\":\"港\"}");
        }
        t.join().unwrap();
    }
    fn done(n:u64)->String{format!("D 7 done 2 {n} 1.0 2.0 0 0 0 1 0\n")}
    #[test]fn exact_receipt_and_raw_json_happy_path(){
        let t=Temp::create();let model=t.model();let a=LabArtifacts::open(&model).unwrap();
        let g=LabGrammar::Schema(SCHEMA);
        let evt=vec!["C 7 2 1\n".into(),jt(7,2,b"{\"id\":7,\"name\":\"\xe6"),
            jt(7,3,b"\xb8"),jt(7,4,b"\xaf\"}"),done(3)];
        expected(&a,evt,g,true);
    }
    #[test]fn startup_probe_is_read_only_and_bounded(){
        let t=Temp::create();let a=LabArtifacts::open(&t.model()).unwrap();
        let (sock,mut b)=create_wire();let r=reply(&a);
        let h=thread::spawn(move||{
            let mut rd=BufReader::new(b.try_clone().unwrap());
            let mut q=String::new();rd.read_line(&mut q).unwrap();assert_eq!(q,PROBE);
            send_fragments(&mut b,&r);q.clear();assert_eq!(rd.read_line(&mut q).unwrap(),0);
        });
        probe_owned_socket(sock,&a).unwrap();h.join().unwrap();
        let (sock,mut b)=create_wire();
        let h=thread::spawn(move||{let _=b.write_all(&[b'x';512]);});
        sock.set_read_timeout(Some(Duration::from_millis(100))).unwrap();
        let mut w=Wire{sock,buf:Vec::new()};
        assert!(w.read_line(32,&AtomicBool::new(false),Instant::now()+Duration::from_secs(1)).is_err());
        h.join().unwrap();
    }
    #[test]fn shard_set_checks(){
        let t=Temp::create();let m=t.model();
        let first=t.0.join("x-00001-of-00002.gguf");let second=t.0.join("x-00002-of-00002.gguf");
        fs::copy(&m,&first).unwrap();assert!(LabArtifacts::open(&first).is_err());
        fs::copy(&m,&second).unwrap();let set=LabArtifacts::open(&first).unwrap();assert_eq!(set.stamps.len(),2);
        assert!(LabArtifacts::open(&second).is_err());drop(set);
        fs::remove_file(first).unwrap();fs::remove_file(second).unwrap();
    }
    #[test]fn reject_old_or_different_workers_without_jgen(){
        let t=Temp::create();let a=LabArtifacts::open(&t.model()).unwrap();
        for r in ["JINFO LAB_V1 20 18 19\n".to_owned(),
            "JINFO LAB_V2 20 18 19 1 2:3:32:4:0\n".to_owned(),
            "JINFO OFF\n".into(),reply(&a).replace(" 1 "," 2 ")]
        {
            let (sock,mut b)=create_wire();let h=thread::spawn(move||{
                let mut rd=BufReader::new(b.try_clone().unwrap());
                let mut q=String::new();rd.read_line(&mut q).unwrap();assert_eq!(q,PROBE);b.write_all(r.as_bytes()).unwrap();
                q.clear();assert_eq!(rd.read_line(&mut q).unwrap(),0,"unexpected generation request");
            });
            let cancel=AtomicBool::new(false);let g=LabGrammar::Object;
            assert!(run_on_owned_socket(sock,&a,7,2,8,g,&cancel,Duration::from_secs(2),builder(7,g)).is_err());
            h.join().unwrap();
        }
    }
    #[test]fn reject_schema_before_wire(){
        let t=Temp::create();let a=LabArtifacts::open(&t.model()).unwrap();
        for raw in [r#"{"type":"object","enum":[]}"#,r#"{"type":"object","type":"object"}"#,
            r#"{"type":"object","properties":{"x":{"type":"string"}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["x"]}"#,r#"{"type":"array"}"#]{
            let (sock,b)=create_wire();let mut r=BufReader::new(b);let g=LabGrammar::Schema(raw);let cancel=AtomicBool::new(false);
            assert!(run_on_owned_socket(sock,&a,7,2,8,g,&cancel,Duration::from_secs(2),builder(7,g)).is_err());
            let mut line=String::new();assert_eq!(r.read_line(&mut line).unwrap(),0);
        }
    }
    #[test]fn reject_partial_invalid_schema_or_wrong_wire_without_delivering_json(){
        let t=Temp::create();let a=LabArtifacts::open(&t.model()).unwrap();
        let g=LabGrammar::Schema(SCHEMA);
        for b in [b"{\"id\":1,\"name\":".as_slice(),b"{\"id\":true,\"name\":\"a\"}",b"{\"id\":1,\"name\":\"\xff\"}",b"{\"id\":1,\"id\":2,\"name\":\"x\"}",b"{\"id\":1,\"name\":\"x\",\"extra\":0}"]{
            expected(&a,vec!["C 7 2 1\n".into(),jt(7,2,b),done(1)],g,false);
        }
        for ev in [jt(9,2,b"{}"),jt(7,18,b"{}"),"T 7 2\n".into(),"JT 7 2 zz\n".into()]{
            expected(&a,vec!["C 7 2 1\n".into(),ev,done(1)],LabGrammar::Object,false);
        }
        expected(&a,vec!["C 7 2 1\n".into(),jt(7,3,b"{}"),"D 7 done 2 1 1 2 1 0 0 1 0\n".into()],LabGrammar::Object,false);
        expected(&a,vec!["C 7 2 1\n".into(),jt(7,3,b"{}"),done(2)],LabGrammar::Object,false);
        expected(&a,vec!["C 7 2 1\n".into(),jt(7,3,b"{}"),"D 7 error 2 0 0 0\n".into()],LabGrammar::Object,false);
    }
    #[test]fn cancel_and_deadline_send_exact_request_cancel(){
        for use_cancel in [true,false]{
            let t=Temp::create();let a=LabArtifacts::open(&t.model()).unwrap();let r=reply(&a);
            let (sock,mut b)=create_wire();let cancel=Arc::new(AtomicBool::new(false));let cancel2=cancel.clone();
            let h=thread::spawn(move||{
                let mut rd=BufReader::new(b.try_clone().unwrap());let mut q=String::new();
                rd.read_line(&mut q).unwrap();assert_eq!(q,PROBE);b.write_all(r.as_bytes()).unwrap();
                q.clear();rd.read_line(&mut q).unwrap();assert!(q.starts_with("JGEN 27 "));
                b.write_all(b"C 27 2 0\n").unwrap();
                if use_cancel{cancel2.store(true,Ordering::Release);}
                q.clear();rd.read_line(&mut q).unwrap();assert_eq!(q,"X 27\n");
            });
            let limit=if use_cancel{Duration::from_secs(2)}else{Duration::from_millis(200)};
            let start=Instant::now();let g=LabGrammar::Object;
            let got=run_on_owned_socket(sock,&a,27,2,8,g,&cancel,limit,builder(27,g));
            assert!(got.is_err());assert!(start.elapsed()<Duration::from_secs(2));h.join().unwrap();
        }
    }
    #[test]fn no_terminal_eof_never_success(){
        let t=Temp::create();let a=LabArtifacts::open(&t.model()).unwrap();let r=reply(&a);
        let (sock,mut b)=create_wire();let h=thread::spawn(move||{
           let mut rd=BufReader::new(b.try_clone().unwrap());let mut q=String::new();rd.read_line(&mut q).unwrap();
           b.write_all(r.as_bytes()).unwrap();q.clear();rd.read_line(&mut q).unwrap();
           b.write_all(b"C 7 2 1\nJT 7 2 7b7d\n").unwrap();
        });
        let g=LabGrammar::Object;let cancel=AtomicBool::new(false);
        assert!(run_on_owned_socket(sock,&a,7,2,8,g,&cancel,Duration::from_secs(2),builder(7,g)).is_err());
        h.join().unwrap();
    }
    #[test]fn no_readback_after_model_change(){
        let t=Temp::create();let path=t.model();let a=LabArtifacts::open(&path).unwrap();
        #[cfg(unix)]{
            let mut f=OpenOptions::new().append(true).open(&path).unwrap();f.write_all(b"changed").unwrap();
            assert!(a.verify().is_err());
        }
        #[cfg(windows)]{
            assert!(a.verify().is_ok());
            assert!(OpenOptions::new().write(true).open(&path).is_err());
            assert!(a.verify().is_ok());
        }
    }
    #[test]fn independent_concurrent_sessions_do_not_crosstalk(){
        let t=Temp::create();let a=Arc::new(LabArtifacts::open(&t.model()).unwrap());
        let(tx,rx)=mpsc::channel();let mut joins=Vec::new();
        for id in 81..85{
            let a=a.clone();let tx=tx.clone();
            joins.push(thread::spawn(move||{
                let (sock,mut peer)=create_wire();let r=reply(&a);
                let h=thread::spawn(move||{
                    let mut rd=BufReader::new(peer.try_clone().unwrap());let mut q=String::new();
                    rd.read_line(&mut q).unwrap();peer.write_all(r.as_bytes()).unwrap();
                    q.clear();rd.read_line(&mut q).unwrap();assert!(q.starts_with(&format!("JGEN {id} ")));
                    peer.write_all(format!("C {id} 2 0\n{}D {id} done 2 1 0 0 0 0 0 0 0\n",jt(id,1,b"{}")).as_bytes()).unwrap();
                });
                let c=AtomicBool::new(false);let g=LabGrammar::Object;
                let got=run_on_owned_socket(sock,&a,id,2,8,g,&c,Duration::from_secs(2),builder(id,g)).unwrap();
                h.join().unwrap();tx.send((id,got.request_id)).unwrap();
            }));
        }
        drop(tx);for t in joins{t.join().unwrap();}assert_eq!(rx.into_iter().filter(|(a,b)|a==b).count(),4);
    }
    // The peer withholds the rest and D until the client callback has run.
    // This test deadlocks/timeouts if the implementation only presents a
    // previously buffered JSON object. Split UTF-8 token bytes are real TCP.
    #[test]fn actual_jgen_stream_delta_before_terminal_and_utf8_carry(){
        let t=Temp::create();let a=LabArtifacts::open(&t.model()).unwrap();let (sock,mut peer)=create_wire();let receipt=reply(&a);let (tx,rx)=mpsc::sync_channel(1);
        let h=thread::spawn(move||{let mut rd=BufReader::new(peer.try_clone().unwrap());let mut q=String::new();rd.read_line(&mut q).unwrap();assert_eq!(q,PROBE);peer.write_all(receipt.as_bytes()).unwrap();q.clear();rd.read_line(&mut q).unwrap();assert!(q.starts_with("JGEN 7 "));
            peer.write_all(b"C 7 2 1\n").unwrap();peer.write_all(jt(7,2,b"{\"id\":7,\"name\":\"\xe6").as_bytes()).unwrap();assert_eq!(rx.recv_timeout(Duration::from_secs(2)).unwrap(),1);
            peer.write_all(jt(7,3,b"\xb8").as_bytes()).unwrap();peer.write_all(jt(7,4,b"\xaf\"}").as_bytes()).unwrap();assert_eq!(rx.recv_timeout(Duration::from_secs(2)).unwrap(),3);peer.write_all(done(3).as_bytes()).unwrap();});
        let mut chunks=Vec::new();let g=LabGrammar::Schema(SCHEMA);let v=run_on_owned_socket_stream(sock,&a,7,2,8,g,&AtomicBool::new(false),Duration::from_secs(4),builder(7,g),|text,n|{chunks.push((text.to_owned(),n));tx.send(n).unwrap();Ok(())}).unwrap();h.join().unwrap();
        assert_eq!(chunks,vec![("{\"id\":7,\"name\":\"".into(),1),("港\"}".into(),3)]);assert_eq!(chunks.iter().map(|(v,_)|v.as_str()).collect::<String>(),v.json);assert_eq!(v.generated_tokens,3);
    }
    #[test]fn native_stream_invalid_utf8_or_consumer_refusal_cancels_own_request_before_terminal(){
        for refuse in [false,true]{let t=Temp::create();let a=LabArtifacts::open(&t.model()).unwrap();let (sock,mut peer)=create_wire();let receipt=reply(&a);
            let h=thread::spawn(move||{let mut rd=BufReader::new(peer.try_clone().unwrap());let mut q=String::new();rd.read_line(&mut q).unwrap();peer.write_all(receipt.as_bytes()).unwrap();q.clear();rd.read_line(&mut q).unwrap();assert!(q.starts_with("JGEN 7 "));peer.write_all(b"C 7 2 1\n").unwrap();peer.write_all(jt(7,2,b"{\"id\":").as_bytes()).unwrap();if !refuse{peer.write_all(jt(7,3,b"\xff").as_bytes()).unwrap();}q.clear();rd.read_line(&mut q).unwrap();assert_eq!(q,"X 7\n");});
            let mut chunks=Vec::new();let g=LabGrammar::Schema(SCHEMA);let result=run_on_owned_socket_stream(sock,&a,7,2,8,g,&AtomicBool::new(false),Duration::from_secs(2),builder(7,g),|text,n|{chunks.push((text.to_owned(),n));if refuse{anyhow::bail!("consumer disconnected")}Ok(())});assert!(result.is_err());assert_eq!(chunks,vec![("{\"id\":".into(),1)]);h.join().unwrap();}
    }
}
