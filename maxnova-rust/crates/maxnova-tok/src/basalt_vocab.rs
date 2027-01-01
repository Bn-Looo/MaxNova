//! Bounded BASALTMF v2/v3 single-file tokenizer reader. Read the table and
//! authenticated tokenizer sections through the same file handle; never read
//! weight payloads. Multipart support must be explicit, not offset aliasing.
use crate::gguf::VocabData;
use anyhow::{ensure,Context,Result};
use serde::de::{self,Deserializer,MapAccess,Visitor};
use serde_json::Value;
use sha2::{Digest,Sha256};
use std::collections::{HashMap,HashSet};
use std::fmt;
use std::fs::File;
use std::io::{Read,Seek,SeekFrom};
use std::path::Path;

pub const BASALT_MAGIC:&[u8;8]=b"BASALTMF";
const HEADER_BYTES:u64=64*1024;
const ALIGN:u64=2*1024*1024;
const MAX_SECTIONS:u32=((HEADER_BYTES-64)/128) as u32;
const MAX_TOKENS:usize=1_048_576;
const MAX_TEXT_SECTION:u64=32*1024*1024;
const MAX_TEXT_TOTAL:u64=96*1024*1024;

#[derive(Debug,Clone)]
pub struct BasaltSection{
    pub name:String,
    pub offset:u64,
    pub nbytes:u64,
    sha256:[u8;32],
}

fn read_table(f:&mut File)->Result<(u32,Vec<BasaltSection>)>{
    let actual=f.metadata()?;
    ensure!(actual.is_file()&&actual.len()>=HEADER_BYTES,"truncated BASALTMF file");
    let mut hdr=[0u8;64];f.read_exact(&mut hdr)?;
    ensure!(&hdr[..8]==BASALT_MAGIC,"invalid BASALTMF magic");
    let version=u32::from_le_bytes(hdr[8..12].try_into().unwrap());
    let n=u32::from_le_bytes(hdr[12..16].try_into().unwrap());
    let declared=u64::from_le_bytes(hdr[16..24].try_into().unwrap());
    ensure!(matches!(version,2|3),"unsupported BASALTMF version {version}");
    ensure!(hdr[24]==0&&hdr[25]==0&&hdr[32..64].iter().all(|b|*b==0),
        "multipart BASALTMF not supported by this tokenizer reader");
    ensure!((1..=MAX_SECTIONS).contains(&n)&&declared==actual.len(),"invalid section count or declared file length");
    let mut names=HashSet::new();let mut sections=Vec::with_capacity(n as usize);
    let mut ranges=Vec::with_capacity(n as usize);
    let mut ent=[0u8;128];
    for _ in 0..n{
        f.read_exact(&mut ent).context("truncated BASALTMF section entry")?;
        let end=ent[..64].iter().position(|&b|b==0).unwrap_or(64);
        ensure!(end>0&&ent[end..64].iter().all(|b|*b==0),"invalid section name padding");
        let name=std::str::from_utf8(&ent[..end])?.to_owned();
        ensure!(names.insert(name.clone()),"duplicate BASALTMF section {name}");
        let offset=u64::from_le_bytes(ent[64..72].try_into().unwrap());
        let nbytes=u64::from_le_bytes(ent[72..80].try_into().unwrap());
        let finish=offset.checked_add(nbytes).context("section offset overflow")?;
        ensure!(ent[112]==0&&offset>=HEADER_BYTES&&offset%ALIGN==0&&finish<=declared,
            "BASALTMF section {name} outside declared file/alignment");
        let sha256=ent[80..112].try_into().unwrap();
        if nbytes>0{ranges.push((offset,finish));}
        sections.push(BasaltSection{name,offset,nbytes,sha256});
    }
    ranges.sort_unstable();
    ensure!(ranges.windows(2).all(|r|r[0].1<=r[1].0),"overlapping BASALTMF sections");
    Ok((version,sections))
}

pub fn read_basalt_sections(path:impl AsRef<Path>)->Result<(u32,Vec<BasaltSection>)>{
    let mut f=File::open(path.as_ref())?;read_table(&mut f)
}

fn read_section_bytes(f:&mut File,sec:&BasaltSection,total:&mut u64)->Result<Vec<u8>>{
    ensure!(sec.nbytes<=MAX_TEXT_SECTION,"tokenizer section {} exceeds text budget",sec.name);
    *total=total.checked_add(sec.nbytes).context("tokenizer text budget overflow")?;
    ensure!(*total<=MAX_TEXT_TOTAL,"tokenizer aggregate text budget exceeded");
    f.seek(SeekFrom::Start(sec.offset))?;
    let mut buf=vec![0u8;usize::try_from(sec.nbytes)?];
    f.read_exact(&mut buf)?;
    let digest:[u8;32]=Sha256::digest(&buf).into();
    ensure!(digest==sec.sha256,"tokenizer section {} SHA256 mismatch",sec.name);
    Ok(buf)
}

/// serde's normal map accepts duplicate keys and loses evidence. Stream
/// records into an explicitly bounded id table before allocating by max id.
#[derive(Debug)]
struct VocabMap(HashMap<String,usize>);
impl<'de> serde::Deserialize<'de> for VocabMap{
    fn deserialize<D:Deserializer<'de>>(de:D)->std::result::Result<Self,D::Error>{
        struct V;
        impl<'de> Visitor<'de> for V{
            type Value=VocabMap;
            fn expecting(&self,f:&mut fmt::Formatter)->fmt::Result{f.write_str("unique bounded token-to-id mapping")}
            fn visit_map<M:MapAccess<'de>>(self,mut m:M)->std::result::Result<VocabMap,M::Error>{
                let mut tokens=HashMap::new();let mut ids=HashSet::new();
                while let Some((text,id))=m.next_entry::<String,i64>()?{
                    if text.is_empty()||id<0||id as u64>=MAX_TOKENS as u64||tokens.len()>=MAX_TOKENS||
                        !ids.insert(id as usize)||tokens.insert(text,id as usize).is_some(){
                        return Err(de::Error::custom("invalid, duplicate or unbounded tokenizer token/id"));
                    }
                }
                if tokens.is_empty(){return Err(de::Error::custom("empty tokenizer vocabulary"));}
                Ok(VocabMap(tokens))
            }
        }
        de.deserialize_map(V)
    }
}

pub fn parse_basalt_vocab(path:impl AsRef<Path>)->Result<VocabData>{
    let p=path.as_ref();
    let mut f=File::open(p)?;
    let (_,sections)=read_table(&mut f)?;
    let has_vision=sections.iter().any(|s|s.name.starts_with("vision/"));
    let sec_map:HashMap<_,_>=sections.into_iter().map(|s|(s.name.clone(),s)).collect();
    let mut total=0;
    let vocab_sec=sec_map.get("tokenizer/vocab.json").context("missing tokenizer/vocab.json")?;
    let bytes=read_section_bytes(&mut f,vocab_sec,&mut total)?;
    let VocabMap(vocab)=serde_json::from_slice(&bytes).with_context(||format!("parse tokenizer/vocab.json in {}",p.display()))?;
    let max_id=*vocab.values().max().context("empty vocabulary")?;
    // No sparse-id memory amplification or silently fabricated token entries.
    ensure!(max_id+1==vocab.len(),"non-contiguous tokenizer IDs");
    let mut tokens=vec![String::new();max_id+1];
    for (tok,tid) in vocab{tokens[tid]=tok;}
    let mut data=VocabData{tokens,has_embedded_vision:has_vision,..Default::default()};
    if let Some(sec)=sec_map.get("tokenizer/merges.txt"){
        let bytes=read_section_bytes(&mut f,sec,&mut total)?;
        let text=std::str::from_utf8(&bytes)?;
        data.merges=text.lines().filter(|line|!line.is_empty()&&!line.starts_with("#version:")).map(str::to_owned).collect();
        ensure!(data.merges.len()<=MAX_TOKENS*2,"too many tokenizer merges");
    }
    if let Some(sec)=sec_map.get("tokenizer/token_type.json"){
        let bytes=read_section_bytes(&mut f,sec,&mut total)?;
        data.token_types=serde_json::from_slice(&bytes).context("invalid tokenizer types")?;
        ensure!(data.token_types.len()==data.tokens.len()&&data.token_types.iter().all(|v|(0..=6).contains(v)),"tokenizer type cardinality/value mismatch");
    }
    if let Some(sec)=sec_map.get("tokenizer/tokenizer.json"){
        let bytes=read_section_bytes(&mut f,sec,&mut total)?;
        let v:Value=serde_json::from_slice(&bytes)?;
        ensure!(v.is_object(),"invalid tokenizer configuration");
        if let Some(pre)=v.get("pre"){data.pre_tokenizer=Some(pre.as_str().context("invalid tokenizer pre")?.to_owned());}
        if let Some(n)=v.get("vocab_size"){ensure!(n.as_u64()==Some(data.tokens.len() as u64),"tokenizer declared vocab_size mismatch");}
        if let Some(sp)=v.get("special_ids"){
            let sp=sp.as_object().context("invalid special_ids object")?;
            let get=|k:&str|->Result<Option<u32>>{
                let Some(value)=sp.get(k) else{return Ok(None)};
                let id=value.as_u64().context("invalid declared special token id")?;
                ensure!(id<(data.tokens.len() as u64),"declared special token id outside vocabulary");
                Ok(Some(u32::try_from(id)?))
            };
            data.eos_token_id=get("tokenizer.ggml.eos_token_id")?;
            data.bos_token_id=get("tokenizer.ggml.bos_token_id")?;
            data.pad_token_id=get("tokenizer.ggml.padding_token_id")?;
        }
    }
    if let Some(sec)=sec_map.get("tokenizer/chat_template.jinja"){
        let bytes=read_section_bytes(&mut f,sec,&mut total)?;
        data.chat_template=Some(String::from_utf8(bytes)?);
    }
    Ok(data)
}

pub fn basalt_has_embedded_vision(path:impl AsRef<Path>)->bool{
    read_basalt_sections(path).map(|(_,s)|s.iter().any(|x|x.name.starts_with("vision/"))).unwrap_or(false)
}

#[cfg(test)]
mod tests{
    use super::*;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64,Ordering};
    static SEQ:AtomicU64=AtomicU64::new(0);
    struct Fixture(std::path::PathBuf);
    impl Fixture{
        fn new(version:u32,sections:&[(&str,&[u8])])->Self{
            let path=std::env::temp_dir().join(format!("maxnova-basalt-vocab-{}-{}-{}",
                std::process::id(),std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos(),
                SEQ.fetch_add(1,Ordering::Relaxed)));
            let mut f=std::fs::OpenOptions::new().create_new(true).read(true).write(true).open(&path).unwrap();
            let size=(sections.len() as u64+1)*ALIGN;
            f.set_len(size).unwrap();
            let mut h=vec![0u8;HEADER_BYTES as usize];
            h[..8].copy_from_slice(BASALT_MAGIC);h[8..12].copy_from_slice(&version.to_le_bytes());
            h[12..16].copy_from_slice(&(sections.len() as u32).to_le_bytes());h[16..24].copy_from_slice(&size.to_le_bytes());
            for (i,(name,bytes)) in sections.iter().enumerate(){
                let off=(i as u64+1)*ALIGN;let entry=64+i*128;
                h[entry..entry+name.len()].copy_from_slice(name.as_bytes());
                h[entry+64..entry+72].copy_from_slice(&off.to_le_bytes());
                h[entry+72..entry+80].copy_from_slice(&(bytes.len() as u64).to_le_bytes());
                h[entry+80..entry+112].copy_from_slice(&Sha256::digest(bytes));
                f.seek(SeekFrom::Start(off)).unwrap();f.write_all(bytes).unwrap();
            }
            f.seek(SeekFrom::Start(0)).unwrap();f.write_all(&h).unwrap();drop(f);Self(path)
        }
        fn mutate(&self,offset:u64,value:&[u8]){
            let mut f=std::fs::OpenOptions::new().write(true).open(&self.0).unwrap();
            f.seek(SeekFrom::Start(offset)).unwrap();f.write_all(value).unwrap();
        }
        fn with_vocab(bytes:&[u8])->Self{
            Self::new(2,&[("tokenizer/vocab.json",bytes)])
        }
    }
    impl Drop for Fixture{fn drop(&mut self){let _=std::fs::remove_file(&self.0);}}
    #[test]
    fn exact_v2_v3_tokenizer_sha_config_and_template(){
        for version in [2,3]{
            let f=Fixture::new(version,&[
                ("tokenizer/vocab.json",br#"{"a":0,"<|im_end|>":1}"#),
                ("tokenizer/token_type.json",b"[1,3]"),
                ("tokenizer/merges.txt",b"#version: 0.2\n"),
                ("tokenizer/tokenizer.json",br#"{"vocab_size":2,"pre":"qwen4","special_ids":{"tokenizer.ggml.eos_token_id":1}}"#),
                ("tokenizer/chat_template.jinja",b"{{ messages }}"),
                ("vision/mmproj",b"not a tokenizer payload")
            ]);
            let (v,table)=read_basalt_sections(&f.0).unwrap();assert_eq!(v,version);assert_eq!(table.len(),6);
            let data=parse_basalt_vocab(&f.0).unwrap();assert_eq!(data.tokens,["a","<|im_end|>"]);
            assert_eq!(data.eos_token_id,Some(1));assert_eq!(data.chat_template.as_deref(),Some("{{ messages }}"));
            assert_eq!(data.pre_tokenizer.as_deref(),Some("qwen4"));assert!(data.has_embedded_vision);
            f.mutate(6*ALIGN,b"X"); // weight/vision payload is deliberately not read by this tokenizer
            assert!(parse_basalt_vocab(&f.0).is_ok());
            f.mutate(ALIGN,b"X");assert!(parse_basalt_vocab(&f.0).unwrap_err().to_string().contains("SHA256"));
        }
    }
    #[test]
    fn malformed_table_never_allocates_or_reinterprets_weight_offset(){
        for (at,data) in [
            (8u64,1u32.to_le_bytes().to_vec()),(12,u32::MAX.to_le_bytes().to_vec()),
            (16,0u64.to_le_bytes().to_vec()),(24,vec![1]),(25,vec![1]),
            (64+64,0u64.to_le_bytes().to_vec()),(64+72,u64::MAX.to_le_bytes().to_vec()),
            (64+112,vec![1]),(64,vec![0xff])
        ]{
            let f=Fixture::with_vocab(br#"{"a":0}"#);f.mutate(at,&data);
            assert!(read_basalt_sections(&f.0).is_err(),"accepted bad table at {at}");
        }
        let f=Fixture::new(2,&[("tokenizer/vocab.json",br#"{"a":0}"#),("tokenizer/vocab.json",br#"{"b":0}"#)]);
        assert!(parse_basalt_vocab(&f.0).is_err());
        let f=Fixture::new(2,&[("tokenizer/vocab.json",br#"{"a":0}"#),("tensor",b"bytes")]);
        f.mutate(64+128+64,&ALIGN.to_le_bytes());assert!(parse_basalt_vocab(&f.0).is_err());
    }
    #[test]
    fn malicious_vocab_ids_and_metadata_fail_without_fabrication(){
        for raw in [br#"{"a":9223372036854775807}"#.as_slice(),br#"{"a":-1}"#,br#"{"a":0,"b":0}"#,
            br#"{"a":0,"a":1}"#,br#"{"a":0,"b":2}"#,br#"{}"#,br#"{"":0}"#]{
            let f=Fixture::with_vocab(raw);assert!(parse_basalt_vocab(&f.0).is_err(),"accepted bad {raw:?}");
        }
        for (section,raw) in [
            ("tokenizer/token_type.json",b"[1,3]".as_slice()),
            ("tokenizer/token_type.json",b"[9]"),
            ("tokenizer/tokenizer.json",br#"{"special_ids":{"tokenizer.ggml.eos_token_id":4294967296}}"#),
            ("tokenizer/tokenizer.json",br#"{"vocab_size":999}"#),
            ("tokenizer/merges.txt",b"\xff")
        ]{
            let f=Fixture::new(2,&[("tokenizer/vocab.json",br#"{"a":0}"#),(section,raw)]);
            assert!(parse_basalt_vocab(&f.0).is_err(),"accepted metadata {raw:?}");
        }
    }
}
