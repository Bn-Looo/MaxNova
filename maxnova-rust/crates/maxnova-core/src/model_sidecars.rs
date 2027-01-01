//! Explicit local sidecar identity contract for the known Qwen4-35B GGUF
//! native route. No name-based sidecar inference, model-supplied executable,
//! automatic creation of manifests, or hardware/quality authorization.
//! The manifest records the owner's deliberately chosen pair, not publisher
//! authenticity. Full SHA on actual immutable, opened model/sidecar handles
//! proves identity consistency at launch; previews do not claim that proof.
use anyhow::{ensure,Context,Result};
use regex::Regex;
use serde::Deserialize;
use sha2::{Digest,Sha256};
use std::{collections::{BTreeMap,BTreeSet},fs::{self,File,OpenOptions},io::{Read,Seek,SeekFrom},
    path::{Component,Path,PathBuf},sync::{atomic::{AtomicBool,Ordering},LazyLock},time::SystemTime};

const MANIFEST_LIMIT:u64=128*1024;
const FILE_LIMIT:u64=128*1024*1024*1024;
const TOTAL_LIMIT:u64=256*1024*1024*1024;
const HEADER_LIMIT:u64=256*1024*1024;
const MAX_KEYS:u64=65536;
const MAX_TENSORS:u64=300_000;
const MAX_ARRAY:u64=2_097_152;
const TENSOR_NAME_LIMIT:u64=512;
const SPLIT_LIMIT:usize=32;
const SCHEMA:&str="maxnova-model-sidecars/1";
const H:u64=2048;const VOCAB:u64=248320;const LAYERS:u64=40;const EXPERTS:u64=256;
const PLE:&str="per_layer_token_embd.weight";
static SPLIT:LazyLock<Regex>=LazyLock::new(||Regex::new(r"^(.+)-(\d{5})-of-(\d{5})\.gguf$").expect("fixed split grammar"));

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub(crate) enum RequestMode{Disabled,IfBound,Required}
#[derive(Clone,Copy,Debug)]
pub(crate) struct SidecarPolicy{
    pub(crate) external_ple:bool,pub(crate) external_mtp:bool,pub(crate) mtp:RequestMode,
    pub(crate) dflash2:RequestMode,pub(crate) vision:RequestMode,
}
#[derive(Clone,Debug)]
pub(crate) struct SidecarPreview{
    pub(crate) embedded_ple:bool,pub(crate) external_ple_required:bool,pub(crate) embedded_mtp:bool,
    pub(crate) manifest_path:Option<PathBuf>,
    pub(crate) declared_ple:Option<PathBuf>,pub(crate) declared_mtp:Option<PathBuf>,pub(crate) declared_dflash2:Option<PathBuf>,
    pub(crate) declared_mmproj:Option<PathBuf>,
}
#[derive(Clone,Copy,Debug,Eq,Ord,PartialEq,PartialOrd,Deserialize)]
#[serde(rename_all="snake_case")]
enum Role{Ple,Mtp,Dflash2,Mmproj}
#[derive(Clone,Debug,Deserialize)]
#[serde(deny_unknown_fields)]
struct BoundFile{path:String,bytes:u64,sha256:String}
#[derive(Clone,Debug,Deserialize)]
#[serde(deny_unknown_fields)]
struct BoundSidecar{role:Role,path:String,bytes:u64,sha256:String}
#[derive(Debug,Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest{schema:String,root:String,first_shard:String,model:Vec<BoundFile>,sidecars:Vec<BoundSidecar>}

fn cancelled(abort:Option<&AtomicBool>)->Result<()>{
    ensure!(!abort.is_some_and(|a|a.load(Ordering::Acquire)),"sidecar verification cancelled");Ok(())
}
fn sha_ok(s:&str)->bool{s.len()==64&&s.bytes().all(|b|b.is_ascii_digit()||matches!(b,b'a'..=b'f'))}
fn entry(bytes:u64,sha:&str)->Result<()>{ensure!(bytes>0&&bytes<=FILE_LIMIT&&sha_ok(sha),"invalid sidecar manifest size/SHA");Ok(())}
fn safe_relative(s:&str)->Result<PathBuf>{
    ensure!(!s.is_empty()&&s.len()<=1024&&!s.contains(['\\',':','\0'])&&
        !s.split('/').any(|c|c.is_empty()||c=="."||c==".."||c.ends_with(['.',' '])),
        "unsafe relative sidecar manifest path");
    let p=PathBuf::from(s);ensure!(p.components().all(|c|matches!(c,Component::Normal(_))),"non-relative sidecar path");Ok(p)
}
fn absolute(path:&Path)->Result<()>{
    ensure!(path.is_absolute(),"sidecar paths must be absolute");
    for c in path.components(){
        ensure!(!matches!(c,Component::ParentDir|Component::CurDir),"sidecar path traversal");
        #[cfg(windows)] if let Component::Prefix(p)=c{
            use std::path::Prefix;
            ensure!(matches!(p.kind(),Prefix::Disk(_)|Prefix::VerbatimDisk(_)),"sidecar must use local drive");
        }
    }Ok(())
}
fn ordinary(md:&fs::Metadata,dir:bool)->Result<()>{
    ensure!(!md.file_type().is_symlink()&&if dir{md.is_dir()}else{md.is_file()},"link or nonregular sidecar object");
    #[cfg(windows)]{use std::os::windows::fs::MetadataExt;ensure!(md.file_attributes()&0x400==0,"sidecar reparse point refused");}
    Ok(())
}
#[derive(Clone,Debug,Eq,PartialEq,Ord,PartialOrd)]
struct FileId{volume:u64,index:u64}
fn identity(file:&File)->Result<FileId>{
    #[cfg(unix)]{
        use std::os::unix::fs::MetadataExt;let m=file.metadata()?;Ok(FileId{volume:m.dev(),index:m.ino()})
    }
    #[cfg(windows)]{
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Storage::FileSystem::{BY_HANDLE_FILE_INFORMATION,GetFileInformationByHandle};
        let mut v:BY_HANDLE_FILE_INFORMATION=unsafe{std::mem::zeroed()};
        ensure!(unsafe{GetFileInformationByHandle(file.as_raw_handle() as _,&mut v)}!=0&&v.dwFileAttributes&0x400==0,
            "sidecar file identity unavailable");
        Ok(FileId{volume:u64::from(v.dwVolumeSerialNumber),index:(u64::from(v.nFileIndexHigh)<<32)|u64::from(v.nFileIndexLow)})
    }
    #[cfg(not(any(unix,windows)))]{
        let _=file;anyhow::bail!("no stable sidecar file identity on this platform")
    }
}
#[derive(Default,Debug)]
struct Leases{dirs:BTreeMap<PathBuf,File>,files:Vec<Held>,ids:BTreeSet<FileId>}
#[derive(Debug)]
struct Held{path:PathBuf,file:File,id:FileId,len:u64,modified:SystemTime}
impl Leases{
    fn parent_dirs(&mut self,path:&Path)->Result<()>{
        absolute(path)?;
        // Preserve a Windows VerbatimDisk prefix with its root separator.
        // Rebuilding it with PathBuf::push(component) can manufacture an
        // invalid \\?\C: or volume-root path (Win32 ERROR_INVALID_FUNCTION).
        let mut chain:Vec<_>=path.ancestors().collect();chain.reverse();
        for walked in chain{
            ensure!(walked.is_absolute(),"nonabsolute sidecar ancestor");
            if self.dirs.contains_key(walked){continue;}
            #[cfg(windows)] if walked.parent().is_none(){
                // A drive root is not an ordinary renameable directory entry.
                // Query its directory/reparse attributes, but do not open it
                // using an OPEN_REPARSE_POINT file lease. Ordinary children
                // below remain leased and get path/handle identity rechecks.
                ordinary(&fs::metadata(walked).with_context(||format!("sidecar volume-root attributes: {}",walked.display()))?,true)?;
                continue;
            }
            ordinary(&fs::symlink_metadata(walked).with_context(||format!("sidecar ancestor attributes: {}",walked.display()))?,true)?;
            let mut o=OpenOptions::new();o.read(true);
            #[cfg(windows)]{use std::os::windows::fs::OpenOptionsExt;
                // FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES (0x81) participates in NTFS
                // sharing checks so denied FILE_SHARE_DELETE actually blocks rename/delete.
                o.access_mode(0x81).custom_flags(0x02000000|0x00200000).share_mode(1|2);}
            #[cfg(target_os="linux")]{use std::os::unix::fs::OpenOptionsExt;o.custom_flags(0x10000|0x20000|0x80000);}
            let f=o.open(walked).with_context(||format!("sidecar ancestor lease open: {}",walked.display()))?;
            ordinary(&f.metadata().with_context(||format!("sidecar ancestor lease attributes: {}",walked.display()))?,true)?;
            self.dirs.insert(walked.to_owned(),f);
        }Ok(())
    }
    fn open(&mut self,path:&Path)->Result<usize>{
        absolute(path)?;self.parent_dirs(path.parent().context("sidecar file parent")?)?;
        let before=fs::symlink_metadata(path).with_context(||format!("sidecar file attributes: {}",path.display()))?;ordinary(&before,false)?;
        let mut o=OpenOptions::new();o.read(true);
        #[cfg(windows)]{use std::os::windows::fs::OpenOptionsExt;
            // Allow other readers only for the worker lifetime, not writes/deletion.
            o.custom_flags(0x00200000).share_mode(1);}
        #[cfg(target_os="linux")]{use std::os::unix::fs::OpenOptionsExt;o.custom_flags(0x20000|0x800|0x80000);}
        let f=o.open(path).with_context(||format!("sidecar file lease open: {}",path.display()))?;let m=f.metadata().with_context(||format!("sidecar file lease attributes: {}",path.display()))?;ordinary(&m,false)?;
        ensure!(m.len()==before.len(),"sidecar opened object size changed");
        #[cfg(unix)]{use std::os::unix::fs::MetadataExt;ensure!((before.dev(),before.ino())==(m.dev(),m.ino()),"sidecar opened identity changed");}
        let id=identity(&f).with_context(||format!("sidecar file lease identity: {}",path.display()))?;
        ensure!(self.ids.insert(id.clone()),"duplicate/aliased manifest file object");
        let canonical=path.canonicalize().with_context(||format!("sidecar path canonical identity: {}",path.display()))?;
        let i=self.files.len();
        self.files.push(Held{path:canonical,file:f,id,len:m.len(),modified:m.modified().context("sidecar file lease modified timestamp")?});
        Ok(i)
    }
    fn check(&self)->Result<()>{
        #[cfg(windows)] for (p,held) in &self.dirs{
            use std::os::windows::fs::OpenOptionsExt;
            let mut o=OpenOptions::new();o.access_mode(0x81).custom_flags(0x02000000|0x00200000).share_mode(1|2);
            let current=o.open(p).with_context(||format!("sidecar ancestor lease recheck: {}",p.display()))?;
            ordinary(&current.metadata().context("sidecar ancestor lease recheck attributes")?,true)?;
            ensure!(identity(&current)?==identity(held)?,"bound sidecar ancestor identity changed: {}",p.display());
        }
        for h in &self.files{
            let m=h.file.metadata().context("bound file lease recheck attributes")?;ordinary(&m,false)?;
            ensure!(m.len()==h.len&&m.modified()?==h.modified&&identity(&h.file)?==h.id,"bound sidecar changed");
            ensure!(h.path.canonicalize().context("bound file canonical path recheck")?==h.path,"bound path no longer identifies same canonical file");
            #[cfg(windows)]{
                use std::os::windows::fs::OpenOptionsExt;
                let mut o=OpenOptions::new();o.access_mode(0x80).custom_flags(0x00200000).share_mode(1);
                let current=o.open(&h.path).with_context(||format!("bound file path identity recheck: {}",h.path.display()))?;
                ordinary(&current.metadata().context("bound file path recheck attributes")?,false)?;
                ensure!(identity(&current)?==h.id,"bound sidecar path replaced");
            }
            // The Windows share lease prevents replacement even through a
            // hardlink. Unix remains a trusted immutable local model tree;
            // compare opened path inode too, not just cached length.
            #[cfg(unix)]{use std::os::unix::fs::MetadataExt;
                let by_path=fs::symlink_metadata(&h.path)?;ordinary(&by_path,false)?;
                ensure!((by_path.dev(),by_path.ino())==(h.id.volume,h.id.index),"bound sidecar path replaced");}
        }Ok(())
    }
    fn hash(&mut self,i:usize,bytes:u64,sha:&str,abort:Option<&AtomicBool>)->Result<()>{
        entry(bytes,sha)?;
        let h=self.files.get_mut(i).context("missing bound file handle")?;
        ensure!(h.len==bytes,"bound file length mismatch");
        h.file.seek(SeekFrom::Start(0))?;
        let mut digest=Sha256::new();let mut buf=vec![0u8;1024*1024];let mut n=0u64;
        loop{cancelled(abort)?;let got=h.file.read(&mut buf)?;if got==0{break;}
            n=n.checked_add(got as u64).context("sidecar hash byte overflow")?;
            ensure!(n<=bytes,"bound file grew");digest.update(&buf[..got]);}
        cancelled(abort)?;
        ensure!(n==bytes&&hex::encode(digest.finalize())==sha,"bound sidecar/model SHA256 mismatch");
        Ok(())
    }
}
fn primary_eq(a:&Path,b:&Path)->bool{
    #[cfg(windows)]{a.to_string_lossy().eq_ignore_ascii_case(&b.to_string_lossy())}
    #[cfg(not(windows))]{a==b}
}

// Bounded exact GGUF header/tensor directory reader. Skip tokenizer arrays
// without materializing them; never read into valid tensor payloads.
struct HeaderReader<'a>{file:&'a mut File,limit:u64}
impl<'a> HeaderReader<'a>{
    fn new(file:&'a mut File,len:u64)->Result<Self>{file.seek(SeekFrom::Start(0))?;Ok(Self{file,limit:len.min(HEADER_LIMIT)})}
    fn position(&mut self)->Result<u64>{Ok(self.file.stream_position()?)}
    fn ensure_n(&mut self,n:u64)->Result<()>{
        ensure!(self.position()?.checked_add(n).is_some_and(|end|end<=self.limit),"GGUF header byte bound");Ok(())
    }
    fn bytes<const N:usize>(&mut self)->Result<[u8;N]>{self.ensure_n(N as u64)?;let mut b=[0;N];self.file.read_exact(&mut b)?;Ok(b)}
    fn u32(&mut self)->Result<u32>{Ok(u32::from_le_bytes(self.bytes()?))}
    fn u64(&mut self)->Result<u64>{Ok(u64::from_le_bytes(self.bytes()?))}
    fn skip(&mut self,n:u64)->Result<()>{self.ensure_n(n)?;let to=self.position()?+n;self.file.seek(SeekFrom::Start(to))?;Ok(())}
    fn text(&mut self,max:u64)->Result<String>{
        let n=self.u64()?;ensure!(n<=max,"GGUF string byte bound");self.ensure_n(n)?;
        let mut b=vec![0;usize::try_from(n)?];self.file.read_exact(&mut b)?;Ok(String::from_utf8(b)?)
    }
    fn int(&mut self,ty:u32)->Result<u64>{
        Ok(match ty{
            0=>u64::from(self.bytes::<1>()?[0]),1=>u64::try_from(i8::from_le_bytes(self.bytes()?))?,
            2=>u64::from(u16::from_le_bytes(self.bytes()?)),3=>u64::try_from(i16::from_le_bytes(self.bytes()?))?,
            4=>u64::from(self.u32()?),5=>u64::try_from(i32::from_le_bytes(self.bytes()?))?,
            7=>{let n=self.bytes::<1>()?[0];ensure!(n<=1,"invalid GGUF bool");u64::from(n)},
            10=>self.u64()?,11=>u64::try_from(i64::from_le_bytes(self.bytes()?))?,
            _=>anyhow::bail!("GGUF metadata integer kind"),
        })
    }
    fn scalar(ty:u32)->Option<u64>{Some(match ty{0|1|7=>1,2|3=>2,4|5|6=>4,10|11|12=>8,_=>return None})}
    fn skip_value(&mut self,ty:u32)->Result<()>{
        match ty{
            8=>{let n=self.u64()?;ensure!(n<=32*1024*1024,"GGUF metadata string limit");self.skip(n)},
            9=>{let et=self.u32()?;let n=self.u64()?;ensure!(n<=MAX_ARRAY,"GGUF array limit");
                if et==8{for _ in 0..n{self.skip_value(8)?;}Ok(())}
                else{self.skip(n.checked_mul(Self::scalar(et).context("unsupported GGUF array type")?).context("GGUF array overflow")?)}},
            _=>self.skip(Self::scalar(ty).context("unsupported GGUF metadata type")?),
        }
    }
}
#[derive(Clone,Debug,PartialEq,Eq)]enum MetaValue{Text(String),Int(u64),Array(Vec<u64>)}
#[derive(Clone,Debug)]struct Tensor{shape:Vec<u64>,dtype:u32,offset:u64,bytes:u64}
impl Tensor{fn elements(&self)->u64{self.shape.iter().product()}}
#[derive(Debug)]struct Gguf{meta:BTreeMap<String,MetaValue>,tensors:BTreeMap<String,Tensor>,file_bytes:u64}
impl Gguf{
    fn text(&self,k:&str)->Option<&str>{if let Some(MetaValue::Text(v))=self.meta.get(k){Some(v)}else{None}}
    fn int(&self,k:&str)->Option<u64>{if let Some(MetaValue::Int(v))=self.meta.get(k){Some(*v)}else{None}}
    fn array(&self,k:&str)->Option<&[u64]>{if let Some(MetaValue::Array(v))=self.meta.get(k){Some(v)}else{None}}
    fn tensor(&self,n:&str)->Result<&Tensor>{self.tensors.get(n).with_context(||format!("bound GGUF missing tensor {n}"))}
}
fn block(dtype:u32)->Option<(u64,u64)>{
    Some(match dtype{0=>(1,4),1|30=>(1,2),2=>(32,18),3=>(32,20),6=>(32,22),7=>(32,24),8=>(32,34),
        10=>(256,84),11=>(256,110),12=>(256,144),13=>(256,176),14=>(256,210),16=>(256,66),
        17=>(256,74),18=>(256,98),20=>(32,18),21=>(256,110),22=>(256,82),23=>(256,136),
        24=>(1,1),25=>(1,2),26=>(1,4),27|28=>(1,8),42=>(64,18),256=>(128,66),257=>(128,64),_=>return None})
}
fn align(n:u64,a:u64)->Result<u64>{ensure!(a.is_power_of_two()&&a<=4096,"GGUF alignment");
    Ok(n.checked_add(a-1).context("GGUF alignment overflow")?/a*a)}
fn gguf(handle:&mut Held,abort:Option<&AtomicBool>)->Result<Gguf>{
    let mut r=HeaderReader::new(&mut handle.file,handle.len)?;
    ensure!(&r.bytes::<4>()?==b"GGUF"&&matches!(r.u32()?,2|3),"sidecar/main unsupported GGUF format");
    let nt=r.u64()?;let nkv=r.u64()?;ensure!(nt>0&&nt<=MAX_TENSORS&&nkv<=MAX_KEYS,"GGUF directory count");
    let mut meta=BTreeMap::new();let mut seen=BTreeSet::new();
    for _ in 0..nkv{
        cancelled(abort)?;
        let k=r.text(4096)?;ensure!(!k.is_empty()&&!k.contains('\0')&&seen.insert(k.clone()),"duplicate/invalid GGUF metadata key");
        let ty=r.u32()?;
        let wanted=matches!(k.as_str(),"general.architecture"|"clip.projector_type"|"dflash.target_feature"|
            "general.alignment"|"split.no"|"split.count"|"split.tensors.count"|
            "qwen4exp.embedding_length"|"qwen4exp.block_count"|"qwen4exp.expert_count"|
            "qwen4exp.embedding_length_per_layer_input"|"qwen4exp.ple.layer_multipliers"|"qwen4exp.hyper_connection.count"|"qwen4exp.hyper_connection.low_rank"|"qwen4exp.attention.head_count"|"qwen4exp.attention.head_count_kv"|"qwen4exp.attention.key_length"|"qwen4exp.expert_feed_forward_length"|"qwen4exp.expert_shared_feed_forward_length"|"qwenox.ht4r.version"|"qwenox.ht4r.mtp"|"qwenox.ht4r.experts"|"qwen4exp.ple.layers"|"qwen4exp.ple.head_offsets"|"qwen4exp.ple.head_vocab_sizes"|
            "dflash2.mask_token_id"|"tokenizer.ggml.mask_token_id"|"dflash2.block_size"|"dflash.block_size"|
            "qwen3.attention.sliding_window"|"dflash.attention.sliding_window"|"dflash2.is_causal"|"dflash.attention.causal"|
            "dflash.target_layers"|"clip.vision.block_count"|"clip.vision.embedding_length"|"clip.vision.feed_forward_length"|
            "clip.vision.projection_dim");
        if !wanted{r.skip_value(ty)?;continue;}
        let v=if ty==8{MetaValue::Text(r.text(4096)?)}
            else if ty==9{let et=r.u32()?;let n=r.u64()?;ensure!(n<=128,"selected GGUF array bound");
                MetaValue::Array((0..n).map(|_|r.int(et)).collect::<Result<Vec<_>>>()?)}
            else{MetaValue::Int(r.int(ty)?)};
        meta.insert(k,v);
    }
    let mut tensors=BTreeMap::new();
    let a=if let Some(v)=meta.get("general.alignment"){if let MetaValue::Int(n)=v{*n}else{anyhow::bail!("GGUF alignment kind")}}else{32};
    ensure!(a.is_power_of_two()&&a<=4096,"GGUF alignment bound");
    for _ in 0..nt{
        cancelled(abort)?;
        let name=r.text(TENSOR_NAME_LIMIT)?;ensure!(!name.is_empty()&&!name.contains('\0'),"invalid GGUF tensor name");
        let nd=r.u32()?;ensure!((1..=4).contains(&nd),"GGUF tensor rank");
        let shape=(0..nd).map(|_|r.u64()).collect::<Result<Vec<_>>>()?;
        let elements=shape.iter().try_fold(1u64,|n,d|n.checked_mul(*d)).context("GGUF shape overflow")?;
        ensure!(elements>0,"GGUF empty tensor");
        let dtype=r.u32()?;let offset=r.u64()?;let (q,b)=block(dtype).context("GGUF encoding not qualified")?;
        ensure!(shape[0]%q==0&&offset%a==0,"GGUF tensor row/offset alignment");
        let bytes=(elements/q).checked_mul(b).context("GGUF tensor byte overflow")?;
        ensure!(tensors.insert(name,Tensor{shape,dtype,offset,bytes}).is_none(),"duplicate GGUF tensor");
    }
    let start=align(r.position()?,a)?;ensure!(start<=handle.len,"GGUF data beyond file");
    let mut spans=vec![];
    for t in tensors.values(){
        let end=start.checked_add(t.offset).and_then(|x|x.checked_add(t.bytes)).context("GGUF tensor offset overflow")?;
        ensure!(end<=handle.len,"GGUF tensor outside file");spans.push((t.offset,t.offset+t.bytes));
    }
    spans.sort_unstable();let mut end=0;
    for (a,b) in spans{ensure!(a>=end,"overlapping GGUF tensors");end=b;}
    Ok(Gguf{meta,tensors,file_bytes:handle.len})
}

#[derive(Clone, Copy)]
struct Geometry { rows:u64, rank:u64, heads:u64, mid:u64, shared:u64 }
const DENSE:&[u32]=&[0,1,2,3,6,7,8,10,11,12,13,14,16,17,18,20,21,22,23,30,42];
const FLOAT:&[u32]=&[0,1,30];
fn exact(g:&Gguf,name:&str,shape:&[u64],types:&[u32])->Result<()> {
    let t=g.tensor(name)?;
    ensure!(t.shape==shape&&types.contains(&t.dtype),"bound GGUF tensor shape/type mismatch: {name}");Ok(())
}
fn numel(g:&Gguf,name:&str,n:u64,types:&[u32])->Result<()> {
    let t=g.tensor(name)?;
    ensure!(t.elements()==n&&types.contains(&t.dtype),"bound GGUF tensor size/type mismatch: {name}");Ok(())
}
fn expected(g:&Gguf,k:&str,n:u64)->Result<()> {
    if g.meta.contains_key(k){ensure!(g.int(k)==Some(n),"bound GGUF metadata mismatch: {k}");}Ok(())
}
fn bounded(g:&Gguf,k:&str,lo:u64,hi:u64)->Result<()> {
    if g.meta.contains_key(k){ensure!(g.int(k).is_some_and(|n|n>=lo&&n<=hi),"bound GGUF metadata outside supported range: {k}");}Ok(())
}
fn geometry(g:&Gguf)->Result<Geometry> {
    ensure!(g.text("general.architecture")==Some("qwen4exp")&&g.int("qwen4exp.embedding_length")==Some(H)&&g.int("qwen4exp.expert_count")==Some(EXPERTS),"sidecar qualification requires known Qwen4-35B geometry");
    let layers=g.int("qwen4exp.block_count").context("GGUF block count absent")?;
    ensure!(layers==LAYERS||(layers==LAYERS+1&&g.tensors.contains_key("blk.40.nextn.eh_proj.weight")),"unsupported Qwen4 trunk count");
    exact(g,"token_embd.weight",&[H,VOCAB],DENSE)?;
    expected(g,"qwen4exp.hyper_connection.count",4)?;
    expected(g,"qwen4exp.attention.head_count_kv",2)?;
    expected(g,"qwen4exp.attention.key_length",256)?;
    expected(g,"qwen4exp.embedding_length_per_layer_input",128)?;
    if g.meta.contains_key("qwen4exp.ple.layers"){ensure!(g.array("qwen4exp.ple.layers")==Some(&[1]),"unsupported PLE layer");}
    ensure!(g.array("qwen4exp.ple.layer_multipliers").is_some_and(|x|x.len()==3),"missing PLE layer multipliers");
    let off=g.array("qwen4exp.ple.head_offsets").context("missing PLE offsets")?;
    let voc=g.array("qwen4exp.ple.head_vocab_sizes").context("missing PLE vocab sizes")?;
    ensure!(off.len()==16&&voc.len()==16,"unsupported PLE head geometry");
    let mut rows=0;for (&o,&v) in off.iter().zip(voc){ensure!(v>0&&o>=rows,"invalid overlapping PLE directory");rows=o.checked_add(v).context("PLE rows overflow")?;}
    ensure!((1..=500_000_000).contains(&rows),"PLE row count bound");
    let rank=g.int("qwen4exp.hyper_connection.low_rank").context("missing HC rank")?;
    let heads=g.int("qwen4exp.attention.head_count").context("missing QSA heads")?;
    let mid=g.int("qwen4exp.expert_feed_forward_length").context("missing expert size")?;
    let shared=g.int("qwen4exp.expert_shared_feed_forward_length").unwrap_or(mid);
    ensure!((64..=1024).contains(&rank)&&rank%64==0&&(2..=24).contains(&heads)&&heads%2==0&&(64..=4096).contains(&mid)&&mid%64==0&&(64..=4096).contains(&shared)&&shared%64==0,"unsupported native Qwen4 geometry");
    Ok(Geometry{rows,rank,heads,mid,shared})
}
fn ple(g:&Gguf,d:Geometry)->Result<()> {
    let t=g.tensor(PLE)?;
    ensure!(t.shape.len()==2&&t.shape[0]==128&&t.shape[1]>=d.rows&&t.shape[1]<=d.rows+1024&&matches!(t.dtype,6|8|20|30)&& (t.dtype!=30||t.shape[1]%128==0),"external/embedded PLE table geometry mismatch");Ok(())
}
fn mtp(g:&Gguf,d:Geometry,external:bool)->Result<()> {
    if external {ensure!(g.text("general.architecture")==Some("qwen4exp")&&g.int("qwen4exp.embedding_length")==Some(H)&&g.int("qwen4exp.expert_count")==Some(EXPERTS),"MTP sidecar trunk identity mismatch");}
    let block_no=if g.tensors.contains_key("blk.40.nextn.eh_proj.weight"){LAYERS}else if external{g.int("qwen4exp.block_count").context("external MTP block count missing")?.checked_sub(1).context("invalid MTP block count")?}else{LAYERS};
    ensure!(block_no<=LAYERS,"MTP block index bound");
    let p=format!("blk.{block_no}."); let n=|s:&str|format!("{p}{s}");
    for (s,sh) in [("nextn.eh_proj.weight",vec![2*H,H]),("nextn.hc_head_down.weight",vec![4*H,d.rank]),("nextn.hc_head_up.weight",vec![d.rank,4*H])]{exact(g,&n(s),&sh,DENSE)?;}
    for (s,len) in [("nextn.enorm.weight",H),("nextn.hnorm.weight",4*H),("nextn.hc_head_norm.weight",4*H)]{numel(g,&n(s),len,FLOAT)?;}
    for s in ["attn","ffn"]{
        let p=format!("hc_{s}_");
        let merged=n(&format!("{p}down_inject.weight"));
        if g.tensors.contains_key(&merged){exact(g,&merged,&[4*H,d.rank+4],DENSE)?;}
        else {exact(g,&n(&format!("{p}down.weight")),&[4*H,d.rank],DENSE)?;exact(g,&n(&format!("{p}inject.weight")),&[4*H,4],DENSE)?;}
        exact(g,&n(&format!("{p}up.weight")),&[d.rank,4*H],DENSE)?;
        numel(g,&n(&format!("{p}norm.weight")),4*H,FLOAT)?;
    }
    for (s,sh) in [("ffn_gate_inp.weight",vec![H,EXPERTS]),("ffn_gate_shexp.weight",vec![H,d.shared]),("ffn_up_shexp.weight",vec![H,d.shared]),("ffn_down_shexp.weight",vec![d.shared,H]),("attn_q.weight",vec![H,2*d.heads*256]),("attn_k.weight",vec![H,512]),("attn_v.weight",vec![H,512]),("attn_output.weight",vec![d.heads*256,H]),("indexer.q_proj.weight",vec![H,512]),("indexer.k_proj.weight",vec![H,128])]{exact(g,&n(s),&sh,DENSE)?;}
    numel(g,&n("ffn_gate_inp_shexp.weight"),H,DENSE)?;
    for (s,len) in [("attn_q_norm.weight",256),("attn_k_norm.weight",256),("indexer.q_norm.weight",128),("indexer.k_norm.weight",128)]{numel(g,&n(s),len,FLOAT)?;}
    if g.int("qwenox.ht4r.mtp").unwrap_or(0)>0 {
        ensure!(g.int("qwenox.ht4r.version")==Some(1)&&g.int("qwenox.ht4r.experts")==Some(EXPERTS)&&d.mid%128==0,"unsupported MTP HT4R metadata");
        let prefix="mtp.layers.0.mlp.experts";
        for (role,k,o) in [("gate_up_proj",H,2*d.mid),("down_proj",d.mid,H)]{
            let base=format!("{prefix}.{role}");
            exact(g,&format!("{base}.weight"),&[k,o,EXPERTS],&[257])?;
            if g.tensors.contains_key(&format!("{base}.suh")){numel(g,&format!("{base}.suh"),EXPERTS*k,&[1])?;}
            else{numel(g,&format!("{prefix}.su"),k,&[1])?;}
            numel(g,&format!("{base}.svh"),EXPERTS*o,&[1])?;
        }
    }else{
        for (role,sh) in [("ffn_gate_exps.weight",vec![H,d.mid,EXPERTS]),("ffn_up_exps.weight",vec![H,d.mid,EXPERTS]),("ffn_down_exps.weight",vec![d.mid,H,EXPERTS])]{exact(g,&n(role),&sh,DENSE)?;}
    }
    Ok(())
}
fn dflash(g:&Gguf)->Result<()> {
    if g.meta.contains_key("dflash.target_feature"){ensure!(matches!(g.text("dflash.target_feature"),Some("hc_mixed"|"")),"DFlash2 trunk feature mismatch");}
    if g.meta.contains_key("dflash.target_layers"){ensure!(g.array("dflash.target_layers")==Some(&[20,24,28,32,36]),"DFlash2 trunk tap mismatch");}
    for k in ["dflash2.mask_token_id","tokenizer.ggml.mask_token_id"]{expected(g,k,248077)?;}
    for k in ["dflash2.is_causal","dflash.attention.causal"]{expected(g,k,1)?;}
    for k in ["dflash2.block_size","dflash.block_size"]{bounded(g,k,2,8)?;}
    for k in ["qwen3.attention.sliding_window","dflash.attention.sliding_window"]{bounded(g,k,1,2048)?;}
    for (n,sh) in [("fc.weight",vec![5*H,H]),("selector_hidden.weight",vec![H,256]),("selector_predecessor.weight",vec![256,VOCAB]),("selector_successor.weight",vec![256,VOCAB])]{exact(g,n,&sh,DENSE)?;}
    for n in ["enc.output_norm.weight","output_norm.weight"]{numel(g,n,H,FLOAT)?;}
    for l in 0..5{
        let p=format!("blk.{l}.");
        for (n,sh) in [("attn_q.weight",vec![H,H]),("attn_k.weight",vec![H,256]),("attn_v.weight",vec![H,256]),("attn_output.weight",vec![H,H]),("ffn_gate.weight",vec![H,6144]),("ffn_up.weight",vec![H,6144]),("ffn_down.weight",vec![6144,H]),("attn_conv_proj.weight",vec![H,512]),("ffn_conv_proj.weight",vec![H,512])]{exact(g,&format!("{p}{n}"),&sh,DENSE)?;}
        for (n,v) in [("attn_norm.weight",H),("ffn_norm.weight",H),("attn_q_norm.weight",128),("attn_k_norm.weight",128),("attn_conv_base",4*H),("ffn_conv_base",4*H)]{numel(g,&format!("{p}{n}"),v,FLOAT)?;}
    }Ok(())
}
fn vision(g:&Gguf)->Result<()> {
    ensure!(g.text("general.architecture")==Some("clip")&&g.text("clip.projector_type")==Some("qwen3vl_merger"),"mmproj architecture mismatch");
    for (k,n) in [("clip.vision.block_count",27),("clip.vision.embedding_length",1152),("clip.vision.feed_forward_length",4304),("clip.vision.projection_dim",H)]{ensure!(g.int(k)==Some(n),"mmproj geometry mismatch: {k}");}
    let h=1152;let f=4304;let m=4*h;
    for (n,sh) in [("v.patch_embd.weight",vec![16,16,3,h]),("v.patch_embd.weight.1",vec![16,16,3,h]),("v.position_embd.weight",vec![h,2304]),("mm.0.weight",vec![m,m]),("mm.2.weight",vec![m,H])]{exact(g,n,&sh,DENSE)?;}
    for (n,v) in [("v.patch_embd.bias",h),("v.post_ln.weight",h),("v.post_ln.bias",h),("mm.0.bias",m),("mm.2.bias",H)]{numel(g,n,v,FLOAT)?;}
    for l in 0..27{
        let p=format!("v.blk.{l}.");
        for (n,sh) in [("attn_qkv.weight",vec![h,3*h]),("attn_out.weight",vec![h,h]),("ffn_up.weight",vec![h,f]),("ffn_down.weight",vec![f,h])]{exact(g,&format!("{p}{n}"),&sh,DENSE)?;}
        for (n,v) in [("attn_qkv.bias",3*h),("attn_out.bias",h),("ffn_up.bias",f),("ffn_down.bias",h),("ln1.weight",h),("ln1.bias",h),("ln2.weight",h),("ln2.bias",h)]{numel(g,&format!("{p}{n}"),v,FLOAT)?;}
    }Ok(())
}

struct Prepared {
    leases:Leases,
    model:PathBuf,
    model_indices:Vec<usize>,
    geom:Geometry,
    embedded_ple:bool,
    embedded_mtp:bool,
    manifest_path:Option<PathBuf>,
    manifest_sha256:Option<String>,
    manifest:Option<Manifest>,
    declared:BTreeMap<Role,PathBuf>,
}
fn shard_paths(model:&Path)->Result<Vec<PathBuf>>{
    absolute(model)?;
    let name=model.file_name().and_then(|n|n.to_str()).context("non-UTF8 GGUF basename")?;
    ensure!(name.ends_with(".gguf"),"main model must be GGUF");
    if let Some(c)=SPLIT.captures(name){
        let i=c[2].parse::<usize>()?;let total=c[3].parse::<usize>()?;
        ensure!(i==1&&(2..=SPLIT_LIMIT).contains(&total),"select the first of a bounded GGUF shard set");
        let stem=&c[1];let dir=model.parent().context("GGUF directory")?;
        Ok((1..=total).map(|j|dir.join(format!("{stem}-{j:05}-of-{total:05}.gguf"))).collect())
    }else{
        ensure!(!name.contains("-of-"),"ambiguous native GGUF shard suffix");Ok(vec![model.to_owned()])
    }
}
fn bound_path(root:&Path,relative:&str)->Result<PathBuf>{
    Ok(root.join(safe_relative(relative)?))
}
fn standalone(g:&Gguf,path:&Path)->Result<()> {
    let name=path.file_name().and_then(|n|n.to_str()).context("sidecar basename")?;
    // Native GGUF loader also treats a split-name auxiliary GGUF as a group;
    // one manifest digest must never grant access to unbound sibling shards.
    ensure!(!name.contains("-of-")&&g.int("split.count").unwrap_or(1)==1&&g.int("split.no").unwrap_or(0)==0,"multi-file sidecar requires a future explicit complete-shard contract");Ok(())
}
fn prepare(model:&Path,manifest_arg:Option<&Path>,abort:Option<&AtomicBool>)->Result<Prepared>{
    cancelled(abort)?;
    let paths=shard_paths(model)?;
    let mut leases=Leases::default();let mut model_indices=vec![];
    let mut joined:Option<Gguf>=None;
    for (i,path) in paths.iter().enumerate(){
        let ix=leases.open(path).with_context(||format!("main shard {} lease",i+1))?;model_indices.push(ix);
        let h=&mut leases.files[ix];ensure!(h.len<=FILE_LIMIT,"GGUF shard size limit");
        let g=gguf(h,abort)?;
        if paths.len()>1{
            ensure!(g.int("split.no")==Some(i as u64)&&g.int("split.count")==Some(paths.len() as u64),"GGUF shard number/count metadata mismatch");
        }else{standalone(&g,path)?;}
        if let Some(all)=joined.as_mut(){
            if let Some(arch)=g.text("general.architecture"){ensure!(Some(arch)==all.text("general.architecture"),"mixed GGUF shard architectures");}
            for (k,v) in g.meta {if k=="split.no"||k=="general.alignment"{continue;}if let Some(old)=all.meta.get(&k){ensure!(old==&v,"conflicting GGUF shard metadata {k}");}else{all.meta.insert(k,v);}}
            for (k,v) in g.tensors{ensure!(all.tensors.insert(k,v).is_none(),"duplicate tensor across GGUF shards");}
            all.file_bytes=all.file_bytes.checked_add(g.file_bytes).context("GGUF shard size overflow")?;
        }else{joined=Some(g);}
    }
    let all=joined.context("no model shards")?;
    if all.meta.contains_key("split.tensors.count"){ensure!(all.int("split.tensors.count")==Some(all.tensors.len() as u64),"GGUF total split tensor count mismatch");}
    let geom=geometry(&all)?;
    let embedded_ple=all.tensors.contains_key(PLE);if embedded_ple{ple(&all,geom)?;}
    let embedded_mtp=all.tensors.contains_key("blk.40.nextn.eh_proj.weight");if embedded_mtp{mtp(&all,geom,false)?;}
    let canonical_model=leases.files[model_indices[0]].path.clone();
    let manifest_path=match manifest_arg{
        Some(p)=>Some(p.to_owned()),
        None=>{
            let mut local=model.as_os_str().to_os_string();local.push(".maxnova-sidecars.json");let p=PathBuf::from(local);
            match fs::symlink_metadata(&p){Ok(_)=>Some(p),Err(e) if e.kind()==std::io::ErrorKind::NotFound=>None,Err(e)=>return Err(e.into())}
        }
    };
    let mut manifest_sha256=None;let mut manifest=None;let mut declared=BTreeMap::new();
    let mut manifest_canonical=None;
    if let Some(path)=manifest_path{
        let ix=leases.open(&path).context("sidecar manifest lease")?;
        let h=&mut leases.files[ix];ensure!(h.len<=MANIFEST_LIMIT,"sidecar manifest byte limit");
        let mut data=Vec::new();h.file.read_to_end(&mut data)?;
        ensure!(data.len() as u64==h.len,"sidecar manifest changed size");
        let m:Manifest=serde_json::from_slice(&data)?;
        manifest_sha256=Some(hex::encode(Sha256::digest(&data)));manifest_canonical=Some(h.path.clone());
        ensure!(m.schema==SCHEMA&&m.model.len()==paths.len()&&m.sidecars.len()<=4,"unsupported sidecar manifest schema/entry count");
        let root=PathBuf::from(&m.root);leases.parent_dirs(&root)?;let canonical_root=root.canonicalize()?;
        let first=bound_path(&root,&m.first_shard)?;
        ensure!(primary_eq(&first.canonicalize()?,&canonical_model),"manifest belongs to a different first shard");
        let mut total=0u64;let mut paths_seen=BTreeSet::new();let mut roles=BTreeSet::new();
        for (f,ix) in m.model.iter().zip(&model_indices){
            entry(f.bytes,&f.sha256)?;total=total.checked_add(f.bytes).context("manifest byte count overflow")?;
            let p=bound_path(&root,&f.path)?;let canonical=p.canonicalize()?;
            ensure!(canonical.starts_with(&canonical_root)&&primary_eq(&canonical,&leases.files[*ix].path)&&f.bytes==leases.files[*ix].len,"manifest shard order/path/size mismatch");
            // Do not let aliases bypass the original opened, no-reparse path.
            leases.parent_dirs(p.parent().context("manifest shard parent")?)?;
            ordinary(&fs::symlink_metadata(&p)?,false)?;
            ensure!(paths_seen.insert(canonical),"duplicate manifest shard");
        }
        for f in &m.sidecars{
            entry(f.bytes,&f.sha256)?;total=total.checked_add(f.bytes).context("manifest byte count overflow")?;
            ensure!(roles.insert(f.role),"duplicate sidecar role");
            let p=bound_path(&root,&f.path)?;
            ensure!(p.starts_with(&root)&&!paths_seen.contains(&p),"sidecar outside manifest root or alias");
            declared.insert(f.role,p);
        }
        ensure!(total<=TOTAL_LIMIT,"manifest total byte bound");manifest=Some(m);
    }
    leases.check()?;
    Ok(Prepared{leases,model:canonical_model,model_indices,geom,embedded_ple,embedded_mtp,manifest_path:manifest_canonical,manifest_sha256,manifest,declared})
}

/// A preview is declaration-only. It never hashes or returns a launch lease.
pub(crate) fn preview(model:&Path,explicit_manifest:Option<&Path>)->Result<SidecarPreview>{
    let p=prepare(model,explicit_manifest,None)?;
    Ok(SidecarPreview{embedded_ple:p.embedded_ple,external_ple_required:!p.embedded_ple,embedded_mtp:p.embedded_mtp,
        manifest_path:p.manifest_path,declared_ple:p.declared.get(&Role::Ple).cloned(),declared_mtp:p.declared.get(&Role::Mtp).cloned(),
        declared_dflash2:p.declared.get(&Role::Dflash2).cloned(),declared_mmproj:p.declared.get(&Role::Mmproj).cloned()})
}

#[derive(Debug)]
pub(crate) struct VerifiedSidecars {
    pub(crate) embedded_ple:bool,pub(crate) external_ple_required:bool,pub(crate) embedded_mtp:bool,
    pub(crate) manifest_sha256:Option<String>,
    model:PathBuf,paths:BTreeMap<Role,PathBuf>,leases:Leases,
}
impl VerifiedSidecars {
    pub(crate) fn ple_path(&self)->Option<&Path>{self.paths.get(&Role::Ple).map(PathBuf::as_path)}
    pub(crate) fn mtp_path(&self)->Option<&Path>{self.paths.get(&Role::Mtp).map(PathBuf::as_path)}
    pub(crate) fn dflash2_path(&self)->Option<&Path>{self.paths.get(&Role::Dflash2).map(PathBuf::as_path)}
    pub(crate) fn mmproj_path(&self)->Option<&Path>{self.paths.get(&Role::Mmproj).map(PathBuf::as_path)}
    pub(crate) fn verify_unchanged(&self,model:&Path)->Result<()> {
        ensure!(primary_eq(&model.canonicalize()?,&self.model),"selected model differs from verified sidecar anchor");self.leases.check()
    }
}
fn selected(mode:RequestMode,bound:bool,embedded:bool,external:bool,role:&str)->Result<bool>{
    if mode==RequestMode::Disabled{return Ok(false);}
    if bound{ensure!(external,"selected {role} sidecar forbidden by this execution mode");return Ok(true);}
    ensure!(embedded||mode!=RequestMode::Required,"requested {role} is neither embedded nor explicitly bound");Ok(false)
}
pub(crate) fn verify(model:&Path,explicit_manifest:Option<&Path>,policy:SidecarPolicy,abort:Option<&AtomicBool>)->Result<VerifiedSidecars>{
    let mut p=prepare(model,explicit_manifest,abort)?;
    let mut want=BTreeSet::new();
    if p.declared.contains_key(&Role::Ple){ensure!(policy.external_ple,"external PLE forbidden by this execution mode");want.insert(Role::Ple);}
    else{ensure!(p.embedded_ple,"model requires explicitly bound external PLE; adjacent names are not identity evidence");}
    for (role,mode,embedded,external,name) in [(Role::Mtp,policy.mtp,p.embedded_mtp,policy.external_mtp,"MTP"),(Role::Dflash2,policy.dflash2,false,true,"DFlash2"),(Role::Mmproj,policy.vision,false,true,"vision")]{
        if selected(mode,p.declared.contains_key(&role),embedded,external,name)?{want.insert(role);}
    }
    let mut paths=BTreeMap::new();
    if !want.is_empty(){
        let m=p.manifest.as_ref().context("external sidecar manifest absent")?;
        let root=PathBuf::from(&m.root).canonicalize()?;
        // Open all selected files before hashing: Windows denies writes and
        // deletion while these handles are retained. This is a local identity
        // check, not a cryptographic publisher signature or GPU qualification.
        let mut chosen=vec![];
        for f in &m.sidecars{if want.contains(&f.role){
            let path=p.declared.get(&f.role).context("declared sidecar absent")?;
            let ix=p.leases.open(path)?;let h=&mut p.leases.files[ix];
            ensure!(h.path.starts_with(&root)&&h.len==f.bytes,"bound sidecar escaped root or changed length");
            let g=gguf(h,abort)?;standalone(&g,path)?;
            match f.role{Role::Ple=>ple(&g,p.geom)?,Role::Mtp=>mtp(&g,p.geom,true)?,Role::Dflash2=>dflash(&g)?,Role::Mmproj=>vision(&g)?}
            chosen.push((f,ix));paths.insert(f.role,h.path.clone());
        }}
        for (f,ix) in m.model.iter().zip(&p.model_indices){p.leases.hash(*ix,f.bytes,&f.sha256,abort)?;}
        for (f,ix) in chosen{p.leases.hash(ix,f.bytes,&f.sha256,abort)?;}
    }
    p.leases.check()?;cancelled(abort)?;
    let result=VerifiedSidecars{embedded_ple:p.embedded_ple,external_ple_required:!p.embedded_ple,embedded_mtp:p.embedded_mtp,
        manifest_sha256:p.manifest_sha256,model:p.model,paths,leases:p.leases};
    result.verify_unchanged(model)?;Ok(result)
}

/// Deterministic path for a MaxNova-managed sidecar manifest stored inside
/// `storage_root/sidecars/` so read-only user model directories are never written to.
pub fn managed_manifest_path_for(storage_root: &Path, model_first_shard: &Path) -> PathBuf {
    let norm = model_first_shard
        .canonicalize()
        .unwrap_or_else(|_| model_first_shard.to_path_buf())
        .to_string_lossy()
        .to_ascii_lowercase();
    let hash = hex::encode(Sha256::digest(norm.as_bytes()));
    storage_root
        .join("sidecars")
        .join(format!("{hash}.maxnova-sidecars.json"))
}

fn sha256_file_bytes(path: &Path) -> Result<(u64, String)> {
    let mut f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let len = f.metadata()?.len();
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    let mut total = 0u64;
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        total = total.checked_add(n as u64).context("file size overflow")?;
        h.update(&buf[..n]);
    }
    ensure!(total == len, "file length changed while hashing: {}", path.display());
    Ok((len, hex::encode(h.finalize())))
}

fn common_local_root(paths: &[PathBuf]) -> Result<PathBuf> {
    ensure!(!paths.is_empty(), "at least one path required for manifest root");
    let mut iter = paths.iter();
    let first = iter.next().unwrap();
    let mut common: Vec<Component<'_>> = first.components().collect();
    for p in iter {
        let comps: Vec<Component<'_>> = p.components().collect();
        let keep = common
            .iter()
            .zip(&comps)
            .take_while(|(a, b)| {
                #[cfg(windows)]
                {
                    a.as_os_str()
                        .to_string_lossy()
                        .eq_ignore_ascii_case(&b.as_os_str().to_string_lossy())
                }
                #[cfg(not(windows))]
                {
                    a == b
                }
            })
            .count();
        common.truncate(keep);
    }
    ensure!(!common.is_empty(), "selected model and sidecars share no common local root");
    let mut root = PathBuf::new();
    for c in common {
        root.push(c.as_os_str());
    }
    if root.is_file() {
        root = root
            .parent()
            .context("common path missing parent directory")?
            .to_path_buf();
    }
    ensure!(root.is_dir(), "computed manifest root is not a directory");
    Ok(root)
}

fn rel_posix(root: &Path, target: &Path) -> Result<String> {
    let rel = target
        .strip_prefix(root)
        .with_context(|| format!("{} is not under {}", target.display(), root.display()))?;
    let parts: Vec<String> = rel
        .components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect();
    let joined = parts.join("/");
    let _ = safe_relative(&joined)?;
    Ok(joined)
}

/// Write a MaxNova-managed `maxnova-model-sidecars/1` manifest into
/// `storage_root/sidecars/<sha256>.maxnova-sidecars.json` without writing any
/// file into the user's read-only model directory. Self-verifies with `preview()`.
pub fn write_managed_sidecar_manifest(
    storage_root: &Path,
    model_first_shard: &Path,
    mmproj: Option<&Path>,
    dflash2: Option<&Path>,
) -> Result<PathBuf> {
    let canonical_model = model_first_shard
        .canonicalize()
        .with_context(|| format!("model shard not accessible: {}", model_first_shard.display()))?;
    let shards = shard_paths(&canonical_model)?;
    let mut all_paths: Vec<PathBuf> = shards.clone();

    let mmproj_can = match mmproj {
        Some(p) => {
            let c = p
                .canonicalize()
                .with_context(|| format!("mmproj not accessible: {}", p.display()))?;
            ensure!(c.is_file(), "mmproj must be a regular file");
            all_paths.push(c.clone());
            Some(c)
        }
        None => None,
    };
    let dflash2_can = match dflash2 {
        Some(p) => {
            let c = p
                .canonicalize()
                .with_context(|| format!("dflash2 not accessible: {}", p.display()))?;
            ensure!(c.is_file(), "dflash2 must be a regular file");
            all_paths.push(c.clone());
            Some(c)
        }
        None => None,
    };

    let root = common_local_root(&all_paths)?.canonicalize()?;
    let first_rel = rel_posix(&root, &canonical_model)?;

    let mut model_entries = Vec::with_capacity(shards.len());
    for s in &shards {
        let (bytes, sha256) = sha256_file_bytes(s)?;
        model_entries.push(serde_json::json!({
            "path": rel_posix(&root, s)?,
            "bytes": bytes,
            "sha256": sha256,
        }));
    }

    let mut sidecar_entries = Vec::new();
    if let Some(df) = &dflash2_can {
        let (bytes, sha256) = sha256_file_bytes(df)?;
        sidecar_entries.push(serde_json::json!({
            "role": "dflash2",
            "path": rel_posix(&root, df)?,
            "bytes": bytes,
            "sha256": sha256,
        }));
    }
    if let Some(mm) = &mmproj_can {
        let (bytes, sha256) = sha256_file_bytes(mm)?;
        sidecar_entries.push(serde_json::json!({
            "role": "mmproj",
            "path": rel_posix(&root, mm)?,
            "bytes": bytes,
            "sha256": sha256,
        }));
    }

    let out_path = managed_manifest_path_for(storage_root, &canonical_model);
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let payload = serde_json::json!({
        "schema": SCHEMA,
        "root": root,
        "first_shard": first_rel,
        "model": model_entries,
        "sidecars": sidecar_entries,
    });
    let bytes = serde_json::to_vec_pretty(&payload)?;
    ensure!(bytes.len() as u64 <= MANIFEST_LIMIT, "generated sidecar manifest exceeds size limit");
    let tmp_path = out_path.with_extension("json.tmp");
    fs::write(&tmp_path, &bytes)?;
    fs::rename(&tmp_path, &out_path)?;

    // Self-verify via preview() so callers immediately get schema/path guarantees.
    let _ = preview(&canonical_model, Some(&out_path))
        .context("managed sidecar manifest self-preview failed")?;
    Ok(out_path)
}

#[cfg(test)]
mod tests{
    use super::*;use std::io::Write;
    fn synthetic_meta()->BTreeMap<String,MetaValue>{
        let mut m=BTreeMap::new();m.insert("general.architecture".into(),MetaValue::Text("qwen4exp".into()));
        for (k,v) in [("embedding_length",H),("block_count",LAYERS),("expert_count",EXPERTS),("hyper_connection.low_rank",256),("attention.head_count",16),("expert_feed_forward_length",128),("expert_shared_feed_forward_length",128),("embedding_length_per_layer_input",128)]{m.insert(format!("qwen4exp.{k}"),MetaValue::Int(v));}
        for(k,v)in [("ple.layer_multipliers",vec![1,2,3]),("ple.layers",vec![1]),("ple.head_offsets",(0..16).map(|x|x*8).collect()),("ple.head_vocab_sizes",vec![8;16])]{m.insert(format!("qwen4exp.{k}"),MetaValue::Array(v));}m
    }
    type Specs=Vec<(String,Vec<u64>,u32)>;
    fn push(t:&mut Specs,n:&str,s:&[u64],d:u32){t.push((n.into(),s.to_vec(),d));}
    fn write_gguf(path:&Path,m:&BTreeMap<String,MetaValue>,t:&Specs)->Result<()> {
        fn u32(b:&mut Vec<u8>,x:u32){b.extend(x.to_le_bytes())}fn u64(b:&mut Vec<u8>,x:u64){b.extend(x.to_le_bytes())}
        fn string(b:&mut Vec<u8>,s:&str){u64(b,s.len() as u64);b.extend(s.as_bytes());}
        let mut b=b"GGUF".to_vec();u32(&mut b,3);u64(&mut b,t.len() as u64);u64(&mut b,m.len() as u64);
        for(k,v)in m{string(&mut b,k);match v{MetaValue::Text(s)=>{u32(&mut b,8);string(&mut b,s)},MetaValue::Int(v)=>{u32(&mut b,10);u64(&mut b,*v)},MetaValue::Array(v)=>{u32(&mut b,9);u32(&mut b,10);u64(&mut b,v.len() as u64);for &x in v{u64(&mut b,x)}}}}
        let mut end=0;for(n,s,d)in t{let(q,z)=block(*d).unwrap();ensure!(s[0]%q==0,"fixture shape");let off=align(end,32)?;string(&mut b,n);u32(&mut b,s.len() as u32);for &x in s{u64(&mut b,x)}u32(&mut b,*d);u64(&mut b,off);end=off+s.iter().product::<u64>()/q*z;}
        b.resize(align(b.len() as u64,32)? as usize,0);let mut f=File::create(path)?;f.write_all(&b)?;f.set_len(b.len() as u64+end)?;Ok(())
    }
    fn digest(path:&Path)->Result<(u64,String)>{
        let mut f=File::open(path)?;let len=f.metadata()?.len();let mut sha=Sha256::new();let mut buf=vec![0;1024*1024];loop{let n=f.read(&mut buf)?;if n==0{break;}sha.update(&buf[..n]);}Ok((len,hex::encode(sha.finalize())))
    }
    fn bind(root:&Path,model:&str,shards:&[&str],sides:&[(&str,&str)])->Result<PathBuf>{
        let mut ms=vec![];let mut ss=vec![];
        for &p in shards{let(n,h)=digest(&root.join(p))?;ms.push(serde_json::json!({"path":p,"bytes":n,"sha256":h}));}
        for &(r,p) in sides{let(n,h)=digest(&root.join(p))?;ss.push(serde_json::json!({"role":r,"path":p,"bytes":n,"sha256":h}));}
        let path=root.join(model);let mut out=path.as_os_str().to_owned();out.push(".maxnova-sidecars.json");
        fs::write(PathBuf::from(out),serde_json::to_vec(&serde_json::json!({"schema":SCHEMA,"root":root,"first_shard":model,"model":ms,"sidecars":ss}))?)?;Ok(path)
    }
    pub(super) fn fixture_external_ple(root:&Path)->Result<PathBuf>{
        fs::create_dir_all(root)?;let root=root.canonicalize()?;
        write_gguf(&root.join("model.gguf"),&synthetic_meta(),&vec![("token_embd.weight".into(),vec![H,VOCAB],42)])?;
        write_gguf(&root.join("selected-ple.gguf"),&BTreeMap::new(),&vec![(PLE.into(),vec![128,128],30)])?;
        bind(&root,"model.gguf",&["model.gguf"],&[("ple","selected-ple.gguf")])
    }
    fn mtp_specs()->Specs{
        let d=Geometry{rows:128,rank:256,heads:16,mid:128,shared:128};let mut t=vec![];let p="blk.40.";
        for(s,sh)in [("nextn.eh_proj.weight",vec![2*H,H]),("nextn.hc_head_down.weight",vec![4*H,d.rank]),("nextn.hc_head_up.weight",vec![d.rank,4*H])]{push(&mut t,&format!("{p}{s}"),&sh,42);}
        for(s,v)in [("nextn.enorm.weight",H),("nextn.hnorm.weight",4*H),("nextn.hc_head_norm.weight",4*H)]{push(&mut t,&format!("{p}{s}"),&[v],30);}
        for s in ["attn","ffn"]{let p=format!("{p}hc_{s}_");for(n,sh)in [("down_inject.weight",vec![4*H,d.rank+4]),("up.weight",vec![d.rank,4*H])]{push(&mut t,&format!("{p}{n}"),&sh,42);}push(&mut t,&format!("{p}norm.weight"),&[4*H],30);}
        for(s,sh)in [("ffn_gate_inp.weight",vec![H,EXPERTS]),("ffn_gate_shexp.weight",vec![H,d.shared]),("ffn_up_shexp.weight",vec![H,d.shared]),("ffn_down_shexp.weight",vec![d.shared,H]),("attn_q.weight",vec![H,2*d.heads*256]),("attn_k.weight",vec![H,512]),("attn_v.weight",vec![H,512]),("attn_output.weight",vec![d.heads*256,H]),("indexer.q_proj.weight",vec![H,512]),("indexer.k_proj.weight",vec![H,128]),("ffn_gate_exps.weight",vec![H,d.mid,EXPERTS]),("ffn_up_exps.weight",vec![H,d.mid,EXPERTS]),("ffn_down_exps.weight",vec![d.mid,H,EXPERTS])]{push(&mut t,&format!("{p}{s}"),&sh,42);}
        for(s,v)in [("ffn_gate_inp_shexp.weight",H),("attn_q_norm.weight",256),("attn_k_norm.weight",256),("indexer.q_norm.weight",128),("indexer.k_norm.weight",128)]{push(&mut t,&format!("{p}{s}"),&[v],30);}t
    }
    fn df2_specs()->Specs{
        let mut t=vec![];
        for(n,sh)in [("fc.weight",vec![5*H,H]),("selector_hidden.weight",vec![H,256]),("selector_predecessor.weight",vec![256,VOCAB]),("selector_successor.weight",vec![256,VOCAB])]{push(&mut t,n,&sh,42);}
        for n in ["enc.output_norm.weight","output_norm.weight"]{push(&mut t,n,&[H],30);}
        for l in 0..5{let p=format!("blk.{l}.");for(n,sh)in [("attn_q.weight",vec![H,H]),("attn_k.weight",vec![H,256]),("attn_v.weight",vec![H,256]),("attn_output.weight",vec![H,H]),("ffn_gate.weight",vec![H,6144]),("ffn_up.weight",vec![H,6144]),("ffn_down.weight",vec![6144,H]),("attn_conv_proj.weight",vec![H,512]),("ffn_conv_proj.weight",vec![H,512])]{push(&mut t,&format!("{p}{n}"),&sh,42);}for(n,v)in [("attn_norm.weight",H),("ffn_norm.weight",H),("attn_q_norm.weight",128),("attn_k_norm.weight",128),("attn_conv_base",4*H),("ffn_conv_base",4*H)]{push(&mut t,&format!("{p}{n}"),&[v],30);}}t
    }
    fn vision_meta()->BTreeMap<String,MetaValue>{let mut m=BTreeMap::new();for(k,v)in [("general.architecture","clip"),("clip.projector_type","qwen3vl_merger")]{m.insert(k.into(),MetaValue::Text(v.into()));}for(k,v)in [("clip.vision.block_count",27),("clip.vision.embedding_length",1152),("clip.vision.feed_forward_length",4304),("clip.vision.projection_dim",H)]{m.insert(k.into(),MetaValue::Int(v));}m}
    fn vision_specs()->Specs{let h=1152;let f=4304;let m=4*h;let mut t=vec![];for(n,sh)in [("v.patch_embd.weight",vec![16,16,3,h]),("v.patch_embd.weight.1",vec![16,16,3,h]),("v.position_embd.weight",vec![h,2304]),("mm.0.weight",vec![m,m]),("mm.2.weight",vec![m,H])]{push(&mut t,n,&sh,30);}for(n,v)in [("v.patch_embd.bias",h),("v.post_ln.weight",h),("v.post_ln.bias",h),("mm.0.bias",m),("mm.2.bias",H)]{push(&mut t,n,&[v],30);}for l in 0..27{let p=format!("v.blk.{l}.");for(n,sh)in [("attn_qkv.weight",vec![h,3*h]),("attn_out.weight",vec![h,h]),("ffn_up.weight",vec![h,f]),("ffn_down.weight",vec![f,h])]{push(&mut t,&format!("{p}{n}"),&sh,if sh[0]%64==0{42}else{30});}for(n,v)in [("attn_qkv.bias",3*h),("attn_out.bias",h),("ffn_up.bias",f),("ffn_down.bias",h),("ln1.weight",h),("ln1.bias",h),("ln2.weight",h),("ln2.bias",h)]{push(&mut t,&format!("{p}{n}"),&[v],30);}}t}
    pub(super) fn fixture_all_sidecars(root:&Path)->Result<PathBuf>{
        fs::create_dir_all(root)?;let root=root.canonicalize()?;
        write_gguf(&root.join("model.gguf"),&synthetic_meta(),&vec![("token_embd.weight".into(),vec![H,VOCAB],42)])?;
        write_gguf(&root.join("selected-ple.gguf"),&BTreeMap::new(),&vec![(PLE.into(),vec![128,128],30)])?;
        write_gguf(&root.join("selected-mtp.gguf"),&synthetic_meta(),&mtp_specs())?;
        write_gguf(&root.join("selected-df2.gguf"),&BTreeMap::new(),&df2_specs())?;
        write_gguf(&root.join("selected-vision.gguf"),&vision_meta(),&vision_specs())?;
        bind(&root,"model.gguf",&["model.gguf"],&[("ple","selected-ple.gguf"),("mtp","selected-mtp.gguf"),("dflash2","selected-df2.gguf"),("mmproj","selected-vision.gguf")])
    }
    fn policy()->SidecarPolicy{SidecarPolicy{external_ple:true,external_mtp:true,mtp:RequestMode::IfBound,dflash2:RequestMode::IfBound,vision:RequestMode::IfBound}}
    struct Temp(PathBuf);impl Temp{fn new()->Self{let p=std::env::temp_dir().join(format!("maxnova-sidecar-test-{}",uuid::Uuid::new_v4()));fs::create_dir_all(&p).unwrap();Self(p)}}impl Drop for Temp{fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}}
    #[test]fn explicit_ple_and_main_hash_lease(){
        let t=Temp::new();let model=fixture_external_ple(&t.0).unwrap();let m=preview(&model,None).unwrap();assert!(m.external_ple_required&&!m.embedded_ple&&m.declared_ple.is_some());
        fs::write(t.0.join("other-engram.gguf"),b"not chosen").unwrap();
        let v=verify(&model,None,policy(),None).unwrap();assert_eq!(v.ple_path().unwrap().file_name().unwrap(),"selected-ple.gguf");assert!(v.mtp_path().is_none());v.verify_unchanged(&model).unwrap();drop(v);
        let mut denied=policy();denied.external_ple=false;assert!(verify(&model,None,denied,None).is_err());
        denied=policy();denied.mtp=RequestMode::Required;assert!(verify(&model,None,denied,None).is_err());
        let aborted=AtomicBool::new(true);assert!(verify(&model,None,policy(),Some(&aborted)).is_err());
        let ple=t.0.join("selected-ple.gguf");let mut f=OpenOptions::new().write(true).open(ple).unwrap();f.seek(SeekFrom::End(-1)).unwrap();f.write_all(&[9]).unwrap();drop(f);assert!(verify(&model,None,policy(),None).unwrap_err().to_string().contains("SHA256"));
    }
    #[test]fn rejects_wrong_pairs_and_unbound_native_auto_pick(){
        let t=Temp::new();let m=t.0.join("model.gguf");write_gguf(&m,&synthetic_meta(),&vec![("token_embd.weight".into(),vec![H,VOCAB],42)]).unwrap();
        write_gguf(&t.0.join("Engram.gguf"),&BTreeMap::new(),&vec![(PLE.into(),vec![128,128],30)]).unwrap();
        let v=preview(&m,None).unwrap();assert!(v.declared_ple.is_none());assert!(verify(&m,None,policy(),None).is_err());
        assert!(safe_relative("../elsewhere.gguf").is_err());assert!(safe_relative("dir\\other.gguf").is_err());assert!(safe_relative("C:/file.gguf").is_err());assert!(shard_paths(&t.0.join("m-00002-of-00002.gguf")).is_err());
    }
    #[test]fn real_metadata_mtp_df2_vision_shape_negatives(){
        let t=Temp::new();let mut hp=Leases::default();let d=Geometry{rows:128,rank:256,heads:16,mid:128,shared:128};
        for (n,m,s,role) in [("mtp.gguf",synthetic_meta(),mtp_specs(),Role::Mtp),("df2.gguf",BTreeMap::new(),df2_specs(),Role::Dflash2),("vision.gguf",vision_meta(),vision_specs(),Role::Mmproj)]{
            let p=t.0.join(n);write_gguf(&p,&m,&s).unwrap();let i=hp.open(&p).unwrap();let mut g=gguf(&mut hp.files[i],None).unwrap();let check=|g:&Gguf|match role{Role::Mtp=>mtp(g,d,true),Role::Dflash2=>dflash(g),Role::Mmproj=>vision(g),_=>unreachable!()};check(&g).unwrap();let first=s[0].0.clone();g.tensors.remove(&first);assert!(check(&g).is_err());
        }
    }
    #[test]fn managed_sidecar_manifest_writes_only_to_storage_root(){
        let t=Temp::new();
        let model_dir=t.0.join("readonly_models");
        let storage_dir=t.0.join("app_storage");
        fs::create_dir_all(&model_dir).unwrap();
        let model=model_dir.join("model.gguf");
        write_gguf(&model,&synthetic_meta(),&vec![("token_embd.weight".into(),vec![H,VOCAB],42)]).unwrap();
        let mm=model_dir.join("mmproj.gguf");
        write_gguf(&mm,&vision_meta(),&vision_specs()).unwrap();
        let before_count=fs::read_dir(&model_dir).unwrap().count();
        let out=write_managed_sidecar_manifest(&storage_dir,&model,Some(&mm),None).unwrap();
        assert_eq!(out,managed_manifest_path_for(&storage_dir,&model));
        assert!(out.starts_with(&storage_dir)&&out.is_file());
        assert_eq!(fs::read_dir(&model_dir).unwrap().count(),before_count);
        let prev=preview(&model,Some(&out)).unwrap();
        assert!(prev.declared_mmproj.is_some());
        assert!(prev.declared_dflash2.is_none());
    }
}
#[cfg(test)]pub(crate) fn fixture_external_ple(root:&Path)->Result<PathBuf>{tests::fixture_external_ple(root)}
#[cfg(test)]pub(crate) fn fixture_all_sidecars(root:&Path)->Result<PathBuf>{tests::fixture_all_sidecars(root)}
