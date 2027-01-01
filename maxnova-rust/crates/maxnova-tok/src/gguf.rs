//! Fast streaming GGUF v2/v3 header & tokenizer metadata parser.
//! Reads only the metadata header without mapping tensor payloads.

use anyhow::{bail, ensure, Context, Result};
use std::collections::{HashMap,HashSet};
use std::fs::File;
use std::io::{self,BufReader, Read, Seek, SeekFrom};
use std::path::Path;

pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";

// Metadata-only APIs must not turn malicious lengths into allocations,
// signed seek wraparound, recursion or reads across the full weight payload.
const MAX_HEADER_BYTES:u64=256*1024*1024;
const MAX_METADATA_KEYS:u64=65536;
const MAX_ARRAY_ITEMS:u64=2_097_152;
const MAX_VOCAB_ITEMS:u64=1_048_576;
const MAX_STRING_BYTES:u64=8*1024*1024;
const MAX_KEY_BYTES:u64=4096;
struct BoundedHeader {file:File,limit:u64}
impl BoundedHeader {
    fn new(file:File)->Result<Self>{
        let m=file.metadata()?;
        ensure!(m.is_file(),"GGUF path is not a regular file");
        Ok(Self{file,limit:m.len().min(MAX_HEADER_BYTES)})
    }
}
impl Read for BoundedHeader{
    fn read(&mut self,buf:&mut[u8])->io::Result<usize>{
        let left=self.limit.saturating_sub(self.file.stream_position()?);
        let n=buf.len().min(usize::try_from(left).unwrap_or(usize::MAX));
        self.file.read(&mut buf[..n])
    }
}
impl Seek for BoundedHeader{
    fn seek(&mut self,p:SeekFrom)->io::Result<u64>{
        let target=match p{
            SeekFrom::Start(n)=>Some(n),
            SeekFrom::Current(n)=>self.file.stream_position()?.checked_add_signed(n),
            SeekFrom::End(n)=>self.limit.checked_add_signed(n),
        }.filter(|n|*n<=self.limit).ok_or_else(||io::Error::new(io::ErrorKind::InvalidData,"GGUF metadata seek outside bounded file"))?;
        self.file.seek(SeekFrom::Start(target))
    }
}
// GGUF value type tags
const GGUF_TYPE_UINT8: u32 = 0;
const GGUF_TYPE_INT8: u32 = 1;
const GGUF_TYPE_UINT16: u32 = 2;
const GGUF_TYPE_INT16: u32 = 3;
const GGUF_TYPE_UINT32: u32 = 4;
const GGUF_TYPE_INT32: u32 = 5;
const GGUF_TYPE_FLOAT32: u32 = 6;
const GGUF_TYPE_BOOL: u32 = 7;
const GGUF_TYPE_STRING: u32 = 8;
const GGUF_TYPE_ARRAY: u32 = 9;
const GGUF_TYPE_UINT64: u32 = 10;
const GGUF_TYPE_INT64: u32 = 11;
const GGUF_TYPE_FLOAT64: u32 = 12;

/// Normalized vocabulary and metadata parsed from a `.gguf` or `.basalt` file.
#[derive(Debug, Clone, Default)]
pub struct VocabData {
    pub tokens: Vec<String>,
    pub merges: Vec<String>,
    pub token_types: Vec<i32>,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub pad_token_id: Option<u32>,
    pub chat_template: Option<String>,
    pub pre_tokenizer: Option<String>,
    pub architecture: Option<String>,
    pub context_length: Option<u64>,
    pub embedding_length: Option<u64>,
    pub has_embedded_vision: bool,
}

fn scalar_size(t: u32) -> Option<u64> {
    match t {
        GGUF_TYPE_UINT8 | GGUF_TYPE_INT8 | GGUF_TYPE_BOOL => Some(1),
        GGUF_TYPE_UINT16 | GGUF_TYPE_INT16 => Some(2),
        GGUF_TYPE_UINT32 | GGUF_TYPE_INT32 | GGUF_TYPE_FLOAT32 => Some(4),
        GGUF_TYPE_UINT64 | GGUF_TYPE_INT64 | GGUF_TYPE_FLOAT64 => Some(8),
        _ => None,
    }
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_i32<R: Read>(r: &mut R) -> Result<i32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(i32::from_le_bytes(buf))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

fn read_i64<R: Read>(r: &mut R) -> Result<i64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(i64::from_le_bytes(buf))
}

fn read_bounded_string<R:Read>(r:&mut R,limit:u64)->Result<String>{
    let len=read_u64(r)?;
    ensure!(len<=limit,"GGUF string length {len} exceeds safety limit");
    let mut buf=vec![0u8;usize::try_from(len)?];r.read_exact(&mut buf)?;
    Ok(String::from_utf8(buf).context("GGUF string is invalid UTF-8")?)
}
fn read_string<R:Read>(r:&mut R)->Result<String>{read_bounded_string(r,MAX_STRING_BYTES)}
fn read_key<R:Read>(r:&mut R)->Result<String>{read_bounded_string(r,MAX_KEY_BYTES)}
fn skip_bytes<R:Seek>(r:&mut R,n:u64)->Result<()> {
    r.seek(SeekFrom::Current(i64::try_from(n).context("GGUF skip size overflow")?))?;
    Ok(())
}

fn read_int_like<R: Read + Seek>(r: &mut R, vtype: u32) -> Result<Option<u64>> {
    let val = match vtype {
        GGUF_TYPE_UINT32 => Some(read_u32(r)? as u64),
        GGUF_TYPE_INT32 => {
            let v = read_i32(r)?;
            if v >= 0 { Some(v as u64) } else { None }
        }
        GGUF_TYPE_UINT64 => Some(read_u64(r)?),
        GGUF_TYPE_INT64 => {
            let v = read_i64(r)?;
            if v >= 0 { Some(v as u64) } else { None }
        }
        _ => {
            skip_value(r, vtype)?;
            None
        }
    };
    Ok(val)
}

fn skip_value<R:Read+Seek>(r:&mut R,vtype:u32)->Result<()>{
    if vtype==GGUF_TYPE_STRING{
        let len=read_u64(r)?;ensure!(len<=MAX_STRING_BYTES,"GGUF skipped string exceeds limit");
        return skip_bytes(r,len);
    }
    if vtype==GGUF_TYPE_ARRAY{
        let elem=read_u32(r)?;let count=read_u64(r)?;
        ensure!(count<=MAX_ARRAY_ITEMS,"GGUF array exceeds item limit");
        if let Some(sz)=scalar_size(elem){return skip_bytes(r,count.checked_mul(sz).context("GGUF array size overflow")?);}
        ensure!(elem==GGUF_TYPE_STRING,"unsupported nested or unknown GGUF array element");
        for _ in 0..count{let len=read_u64(r)?;ensure!(len<=MAX_STRING_BYTES,"GGUF skipped array string exceeds limit");skip_bytes(r,len)?;}
        return Ok(());
    }
    if let Some(sz)=scalar_size(vtype){return skip_bytes(r,sz);}
    bail!("unsupported GGUF value type {vtype}")
}

fn read_string_array<R:Read+Seek>(r:&mut R,limit:u64)->Result<Vec<String>>{
    let elem=read_u32(r)?;let n=read_u64(r)?;
    ensure!(elem==GGUF_TYPE_STRING&&n<=limit,"invalid or oversized GGUF string array");
    let mut out=Vec::with_capacity(usize::try_from(n)?);
    let mut aggregate=0u64;
    for _ in 0..n{let s=read_string(r)?;aggregate=aggregate.checked_add(s.len() as u64).context("GGUF string array size overflow")?;
        ensure!(aggregate<=128*1024*1024,"GGUF tokenizer string array exceeds total byte budget");out.push(s);}
    Ok(out)
}

fn read_i32_array<R:Read+Seek>(r:&mut R)->Result<Vec<i32>>{
    let elem=read_u32(r)?;let n=read_u64(r)?;
    ensure!(matches!(elem,GGUF_TYPE_INT32|GGUF_TYPE_UINT32|GGUF_TYPE_UINT8|GGUF_TYPE_INT8)&&n<=MAX_VOCAB_ITEMS,
        "invalid or oversized GGUF token type array");
    let mut out=Vec::with_capacity(usize::try_from(n)?);
    for _ in 0..n{
        let v=match elem{GGUF_TYPE_INT32=>read_i32(r)?,GGUF_TYPE_UINT32=>i32::try_from(read_u32(r)?)?,
            _=>{let mut b=[0u8];r.read_exact(&mut b)?;if elem==GGUF_TYPE_INT8{i32::from(b[0] as i8)}else{i32::from(b[0])}}};
        ensure!((0..=6).contains(&v),"invalid GGUF token type");out.push(v);
    }
    Ok(out)
}
fn optional_u32(v:Option<u64>)->Result<Option<u32>>{v.map(u32::try_from).transpose().context("GGUF metadata integer exceeds u32")}
fn required_special_id<R:Read+Seek>(r:&mut R,vtype:u32)->Result<Option<u32>>{
    let id=read_int_like(r,vtype)?.context("invalid GGUF declared special token integer")?;
    Ok(Some(u32::try_from(id).context("GGUF special token id overflow")?))
}

/// Parse tokenizer vocabulary, merges, token types, special ids, and chat template
/// directly from a GGUF v2/v3 file header without loading any tensor weights.
pub fn parse_gguf_vocab(path: impl AsRef<Path>) -> Result<VocabData> {
    let p = path.as_ref();
    let file = File::open(p).with_context(|| format!("open GGUF {}", p.display()))?;
    let mut r = BufReader::with_capacity(256 * 1024, BoundedHeader::new(file)?);

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)
        .with_context(|| format!("read GGUF magic from {}", p.display()))?;
    if &magic != GGUF_MAGIC {
        bail!("invalid GGUF magic in {}: {:?}", p.display(), magic);
    }
    let version = read_u32(&mut r)?;
    if version != 2 && version != 3 {
        bail!("unsupported GGUF version {} in {}", version, p.display());
    }
    let _n_tensors = read_u64(&mut r)?;
    let n_kv = read_u64(&mut r)?;
    ensure!(n_kv<=MAX_METADATA_KEYS,"GGUF metadata key count exceeds limit");
    let mut seen=HashSet::new();
    let mut geometry=HashMap::new();

    let mut data = VocabData::default();

    for _ in 0..n_kv {
        let key = read_key(&mut r)?;
        ensure!(seen.insert(key.clone()),"duplicate GGUF metadata key {key}");
        let vtype = read_u32(&mut r)?;

        match key.as_str() {
            "general.architecture" if vtype == GGUF_TYPE_STRING => {
                let s = read_string(&mut r)?;
                data.architecture = Some(s);
            }
            "tokenizer.ggml.tokens" if vtype == GGUF_TYPE_ARRAY => {
                data.tokens = read_string_array(&mut r,MAX_VOCAB_ITEMS)?;
            }
            "tokenizer.ggml.merges" if vtype == GGUF_TYPE_ARRAY => {
                data.merges = read_string_array(&mut r,MAX_ARRAY_ITEMS)?;
            }
            "tokenizer.ggml.token_type" if vtype == GGUF_TYPE_ARRAY => {
                data.token_types = read_i32_array(&mut r)?;
            }
            "tokenizer.ggml.bos_token_id" => {
                data.bos_token_id = required_special_id(&mut r,vtype)?;
            }
            "tokenizer.ggml.eos_token_id" => {
                data.eos_token_id = required_special_id(&mut r,vtype)?;
            }
            "tokenizer.ggml.padding_token_id" => {
                data.pad_token_id = required_special_id(&mut r,vtype)?;
            }
            "tokenizer.chat_template" if vtype == GGUF_TYPE_STRING => {
                data.chat_template = Some(read_string(&mut r)?);
            }
            "tokenizer.ggml.pre" if vtype == GGUF_TYPE_STRING => {
                data.pre_tokenizer = Some(read_string(&mut r)?);
            }
            k if k.ends_with(".context_length")||k.ends_with(".embedding_length")=>{
                geometry.insert(key.clone(),read_int_like(&mut r,vtype)?);
            }
            _ => {
                skip_value(&mut r, vtype)?;
            }
        }
    }

    ensure!(!data.tokens.is_empty(),"GGUF tokenizer vocabulary missing or empty");
    ensure!(data.token_types.is_empty()||data.token_types.len()==data.tokens.len(),"GGUF token type count mismatch");
    for id in [data.bos_token_id,data.eos_token_id,data.pad_token_id].into_iter().flatten(){
        ensure!((id as usize)<data.tokens.len(),"GGUF declared special token id outside vocabulary");
    }
    if let Some(arch)=data.architecture.as_ref(){
        data.context_length=geometry.get(&format!("{arch}.context_length")).copied().flatten();
        data.embedding_length=geometry.get(&format!("{arch}.embedding_length")).copied().flatten();
    }
    Ok(data)
}

/// Lightweight GGUF header probe for mmproj discovery (does not load token arrays).
#[derive(Debug, Clone, Default)]
pub struct GgufQuickMeta {
    pub architecture: Option<String>,
    pub proj_dim: Option<u32>,
    pub n_blocks: Option<u32>,
    pub patch_size: Option<u32>,
    pub spatial_merge_size: Option<u32>,
    pub projector_type: Option<String>,
    pub context_length: Option<u64>,
    pub embedding_length: Option<u64>,
}

pub fn probe_gguf_quick_meta(path: impl AsRef<Path>) -> Result<GgufQuickMeta> {
    let p = path.as_ref();
    let file = File::open(p).with_context(|| format!("open GGUF {}", p.display()))?;
    let mut r = BufReader::with_capacity(64 * 1024, BoundedHeader::new(file)?);

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != GGUF_MAGIC {
        bail!("invalid GGUF magic in {}", p.display());
    }
    let version = read_u32(&mut r)?;
    if version != 2 && version != 3 {
        bail!("unsupported GGUF version {}", version);
    }
    let _n_tensors = read_u64(&mut r)?;
    let n_kv = read_u64(&mut r)?;
    ensure!(n_kv<=MAX_METADATA_KEYS,"GGUF metadata key count exceeds limit");
    let mut seen=HashSet::new();
    let mut geometry=HashMap::new();

    let mut meta = GgufQuickMeta::default();
    for _ in 0..n_kv {
        let key = read_key(&mut r)?;
        ensure!(seen.insert(key.clone()),"duplicate GGUF metadata key {key}");
        let vtype = read_u32(&mut r)?;
        match key.as_str() {
            "general.architecture" if vtype == GGUF_TYPE_STRING => {
                let s = read_string(&mut r)?;
                meta.architecture = Some(s);
            }
            "clip.vision.projection_dim" => {
                meta.proj_dim = optional_u32(read_int_like(&mut r,vtype)?)?;
            }
            "clip.vision.block_count" => {
                meta.n_blocks = optional_u32(read_int_like(&mut r,vtype)?)?;
            }
            "clip.vision.patch_size" => {
                meta.patch_size = optional_u32(read_int_like(&mut r,vtype)?)?;
            }
            "clip.vision.spatial_merge_size" => {
                meta.spatial_merge_size = optional_u32(read_int_like(&mut r,vtype)?)?;
            }
            "clip.projector_type" if vtype == GGUF_TYPE_STRING => {
                meta.projector_type = Some(read_string(&mut r)?);
            }
            k if k.ends_with(".context_length")||k.ends_with(".embedding_length")=>{
                geometry.insert(key.clone(),read_int_like(&mut r,vtype)?);
            }
            _ => {
                skip_value(&mut r, vtype)?;
            }
        }
    }
    if let Some(arch)=meta.architecture.as_ref(){
        meta.context_length=geometry.get(&format!("{arch}.context_length")).copied().flatten();
        meta.embedding_length=geometry.get(&format!("{arch}.embedding_length")).copied().flatten();
    }
    Ok(meta)
}

#[cfg(test)]
mod tests{
    use super::*;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64,Ordering};
    static SEQ:AtomicU64=AtomicU64::new(0);
    struct Fixture(std::path::PathBuf);
    impl Fixture{
        fn new(entries:Vec<Vec<u8>>,declared:u64)->Self{
            let path=std::env::temp_dir().join(format!("maxnova-gguf-vocab-{}-{}-{}",std::process::id(),
                std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos(),
                SEQ.fetch_add(1,Ordering::Relaxed)));
            let mut f=std::fs::OpenOptions::new().write(true).create_new(true).open(&path).unwrap();
            f.write_all(b"GGUF").unwrap();f.write_all(&3u32.to_le_bytes()).unwrap();
            f.write_all(&0u64.to_le_bytes()).unwrap();f.write_all(&declared.to_le_bytes()).unwrap();
            for bytes in entries{f.write_all(&bytes).unwrap();}
            Self(path)
        }
    }
    impl Drop for Fixture{fn drop(&mut self){let _=std::fs::remove_file(&self.0);}}
    fn str_bytes(v:&[u8])->Vec<u8>{let mut s=(v.len() as u64).to_le_bytes().to_vec();s.extend(v);s}
    fn entry(k:&str,kind:u32,value:&[u8])->Vec<u8>{
        let mut out=str_bytes(k.as_bytes());out.extend(kind.to_le_bytes());out.extend(value);out
    }
    fn vocab()->Vec<u8>{
        let mut data=GGUF_TYPE_STRING.to_le_bytes().to_vec();data.extend(2u64.to_le_bytes());data.extend(str_bytes(b"a"));data.extend(str_bytes(b"<|im_end|>"));
        entry("tokenizer.ggml.tokens",GGUF_TYPE_ARRAY,&data)
    }
    #[test]
    fn real_metadata_order_and_exact_ids_for_bounded_vocab(){
        let f=Fixture::new(vec![
            entry("qwen4exp.context_length",GGUF_TYPE_UINT64,&1048576u64.to_le_bytes()),
            entry("qwen4exp.embedding_length",GGUF_TYPE_UINT32,&2048u32.to_le_bytes()),
            entry("general.architecture",GGUF_TYPE_STRING,&str_bytes(b"qwen4exp")),vocab(),
            entry("tokenizer.ggml.eos_token_id",GGUF_TYPE_UINT32,&1u32.to_le_bytes())
        ],5);
        let data=parse_gguf_vocab(&f.0).unwrap();assert_eq!(data.tokens,["a","<|im_end|>"]);
        assert_eq!(data.eos_token_id,Some(1));assert_eq!(data.context_length,Some(1048576));assert_eq!(data.embedding_length,Some(2048));
        let quick=probe_gguf_quick_meta(&f.0).unwrap();assert_eq!(quick.context_length,Some(1048576));assert_eq!(quick.embedding_length,Some(2048));
    }
    #[test]
    fn malformed_metadata_no_unbounded_skip_or_alloc(){
        let f=Fixture::new(vec![],u64::MAX);assert!(parse_gguf_vocab(&f.0).is_err());assert!(probe_gguf_quick_meta(&f.0).is_err());
        for (elem,n) in [(GGUF_TYPE_STRING,u64::MAX),(GGUF_TYPE_ARRAY,1),(GGUF_TYPE_UINT64,u64::MAX)]{
            let mut a=elem.to_le_bytes().to_vec();a.extend(n.to_le_bytes());
            let f=Fixture::new(vec![vocab(),entry("other",GGUF_TYPE_ARRAY,&a)],2);
            assert!(parse_gguf_vocab(&f.0).is_err());assert!(probe_gguf_quick_meta(&f.0).is_err());
        }
        let bad_string=u64::MAX.to_le_bytes();
        let f=Fixture::new(vec![vocab(),entry("other",GGUF_TYPE_STRING,&bad_string)],2);
        assert!(parse_gguf_vocab(&f.0).is_err());assert!(probe_gguf_quick_meta(&f.0).is_err());
        let f=Fixture::new(vec![vocab(),entry("other",GGUF_TYPE_STRING,&4096u64.to_le_bytes())],2);
        assert!(parse_gguf_vocab(&f.0).is_err());assert!(probe_gguf_quick_meta(&f.0).is_err());
        let f=Fixture::new(vec![vocab(),vocab()],2);
        assert!(parse_gguf_vocab(&f.0).is_err());assert!(probe_gguf_quick_meta(&f.0).is_err());
    }
    #[test]
    fn invalid_gguf_eos_cannot_be_wrapped_or_silently_replaced(){
        for (kind,bytes) in [(GGUF_TYPE_UINT64,4294967297u64.to_le_bytes().to_vec()),
            (GGUF_TYPE_UINT32,2u32.to_le_bytes().to_vec()),
            (GGUF_TYPE_INT64,(-1i64).to_le_bytes().to_vec()),
            (GGUF_TYPE_STRING,str_bytes(b"1"))]{
            let f=Fixture::new(vec![vocab(),entry("tokenizer.ggml.eos_token_id",kind,&bytes)],2);
            assert!(parse_gguf_vocab(&f.0).is_err(),"accepted invalid id kind={kind}");
        }
        let mut wrong_types=GGUF_TYPE_INT32.to_le_bytes().to_vec();wrong_types.extend(1u64.to_le_bytes());wrong_types.extend(1i32.to_le_bytes());
        let f=Fixture::new(vec![vocab(),entry("tokenizer.ggml.token_type",GGUF_TYPE_ARRAY,&wrong_types)],2);
        assert!(parse_gguf_vocab(&f.0).is_err());
    }
}
