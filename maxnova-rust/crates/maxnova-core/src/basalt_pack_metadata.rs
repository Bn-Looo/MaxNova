//! Strict read-only BASALTMF v2/v3 metadata inspection. Container contract
//! independently implemented from the recovered MIT Basalt documented
//! include/basalt/core/model_format.hpp and tools/model_file.py.
//! No engine startup, tensor payload reads, or quality claim.
use anyhow::{ensure,Context,Result};
use serde::de::{self,DeserializeSeed,MapAccess,SeqAccess,Visitor};
use serde_json::Value;
use sha2::{Digest,Sha256};
use std::{cell::Cell,collections::{BTreeMap,BTreeSet},fmt,fs::{self,File,OpenOptions},
    io::{Read,Seek,SeekFrom},path::Path};

const HDR:usize=64*1024;
const FILE_HEAD:usize=64;
const ENTRY:usize=128;
const PART_ENTRY:usize=40;
const ALIGN:u64=2*1024*1024;
const META_LIMIT:u64=32*1024*1024;
const MAX_SECTIONS:usize=(HDR-FILE_HEAD)/ENTRY;
const MAX_EXTRA:u8=98; // writer supports at most 99 parts
const MAX_JSON_NODES:usize=2_000_000;

#[derive(Debug,Clone)]
pub(crate) struct BasaltMeta{
    pub(crate) arch:String,
    pub(crate) embd:Option<u32>,
    pub(crate) layers:Option<u32>,
    pub(crate) context:Option<u32>,
    pub(crate) experts:Option<u32>,
    pub(crate) parts:u32,
    pub(crate) total_bytes:u64,
    pub(crate) has_vision:bool,
    pub(crate) backend_candidate:bool,
    pub(crate) reason:&'static str,
}
#[derive(Debug,Clone,PartialEq,Eq)]
struct Section{name:String,part:u8,offset:u64,bytes:u64,sha:[u8;32]}
struct Header{version:u32,part:u8,extra:u8,bytes:u64,id:[u8;32],entries:Vec<Section>,later:Vec<(u64,[u8;32])>}
struct ModelPart{file:File,header:Header,modified:std::time::SystemTime}
fn le64(s:&[u8])->u64{u64::from_le_bytes(s.try_into().expect("fixed checked header extent"))}
fn le32(s:&[u8])->u32{u32::from_le_bytes(s.try_into().expect("fixed checked header extent"))}
fn plain(path:&Path)->Result<File>{
    let before=fs::symlink_metadata(path)?;
    ensure!(before.is_file(),"Basalt path is not a regular file");
    #[cfg(windows)]{
        use std::os::windows::fs::{MetadataExt,OpenOptionsExt};
        ensure!(before.file_attributes()&0x400==0,"Basalt reparse point refused");
        let f=OpenOptions::new().read(true).custom_flags(0x00200000).open(path)?;
        let m=f.metadata()?;
        ensure!(m.is_file()&&m.file_attributes()&0x400==0,"Basalt opened object is not regular");
        Ok(f)
    }
    #[cfg(target_os="linux")]{
        use std::os::unix::fs::{MetadataExt,OpenOptionsExt};
        let f=OpenOptions::new().read(true).custom_flags(0x20000|0x800).open(path)?;
        let m=f.metadata()?;
        ensure!(m.is_file()&&(m.dev(),m.ino())==(before.dev(),before.ino()),"Basalt opened object changed");
        Ok(f)
    }
    #[cfg(not(any(windows,target_os="linux")))]{
        let f=OpenOptions::new().read(true).open(path)?;
        ensure!(f.metadata()?.is_file(),"Basalt opened object is not regular");Ok(f)
    }
}
fn header(path:&Path)->Result<ModelPart>{
    let mut f=plain(path)?;
    let m=f.metadata()?;
    ensure!(m.len()>=HDR as u64,"truncated BASALTMF directory");
    let mut h=vec![0u8;HDR];f.read_exact(&mut h)?;
    ensure!(&h[..8]==b"BASALTMF","BASALTMF magic");
    let version=le32(&h[8..12]);let count=le32(&h[12..16]) as usize;
    let bytes=le64(&h[16..24]);let part=h[24];let extra=h[25];let id:[u8;32]=h[32..64].try_into()?;
    ensure!(matches!(version,2|3)&&count>0&&count<=MAX_SECTIONS&&extra<=MAX_EXTRA&&part<=extra&&bytes==m.len(),
        "invalid Basalt version/count/part/file length");
    ensure!(h[26..32].iter().all(|v|*v==0),"unknown Basalt header flags");
    ensure!((version!=2||extra==0)&&(extra!=0||id==[0;32])&&(extra==0||id!=[0;32]),"inconsistent Basalt part identity");
    let table_end=FILE_HEAD+count*ENTRY;
    let later_count=if part==0{extra as usize}else{0};
    ensure!(table_end+later_count*PART_ENTRY<=HDR,"Basalt section/part table overflow");
    let mut entries=Vec::with_capacity(count);let mut names=BTreeSet::new();
    for e in h[FILE_HEAD..table_end].chunks_exact(ENTRY){
        let end=e[..64].iter().position(|b|*b==0).context("unterminated Basalt section name")?;
        let name=std::str::from_utf8(&e[..end])?;
        ensure!(!name.is_empty()&&name.bytes().all(|b|b.is_ascii_alphanumeric()||matches!(b,b'_'|b'-'|b'.'|b'/'))&&
            name.split('/').all(|s|!s.is_empty()&&s!="."&&s!="..")&&
            e[end..64].iter().all(|b|*b==0)&&names.insert(name.to_string()),"invalid or duplicate Basalt section name");
        let offset=le64(&e[64..72]);let bytes=le64(&e[72..80]);let sha=e[80..112].try_into()?;
        let owner=e[112];
        ensure!(owner<=extra&&(part==0||owner==part)&&e[113..128].iter().all(|b|*b==0)&&
            offset>=ALIGN&&offset%ALIGN==0&&offset.checked_add(bytes).is_some(),
            "invalid Basalt section extent/owner");
        entries.push(Section{name:name.into(),part:owner,offset,bytes,sha});
    }
    let mut later=Vec::with_capacity(later_count);
    for b in h[table_end..table_end+later_count*PART_ENTRY].chunks_exact(PART_ENTRY){
        let size=le64(&b[..8]);let pid=b[8..40].try_into()?;
        ensure!(size>=HDR as u64&&pid==id,"wrong later-part identity");
        later.push((size,pid));
    }
    Ok(ModelPart{file:f,header:Header{version,part,extra,bytes,id,entries,later},modified:m.modified()?})
}
fn directory_id(entries:&[Section])->[u8;32]{
    let mut h=Sha256::new();
    for s in entries{h.update(s.name.as_bytes());h.update([0,s.part]);h.update(s.offset.to_le_bytes());
        h.update(s.bytes.to_le_bytes());h.update(s.sha);}
    h.finalize().into()
}
fn bounds(entries:&[Section],sizes:&[u64])->Result<()>{
    let mut ranges=(0..sizes.len()).map(|_|vec![]).collect::<Vec<Vec<(u64,u64)>>>();
    for s in entries{
        let end=s.offset.checked_add(s.bytes).context("Basalt section arithmetic overflow")?;
        let size=*sizes.get(s.part as usize).context("Basalt section part range")?;
        ensure!(end<=size,"Basalt section outside actual part: {}",s.name);
        if s.bytes>0{ranges[s.part as usize].push((s.offset,end));}
    }
    for mut r in ranges{r.sort_unstable();let mut end=HDR as u64;
        for (a,b) in r{ensure!(a>=end,"overlapping Basalt sections");end=b;}}
    Ok(())
}

/// Bounded duplicate-key-free JSON, same key and recursion constraints for
/// actual metadata parser as for discovery. A malicious meta with distinct
/// parser interpretations is never accepted as a Qwen candidate.
struct Seed<'a>(&'a Cell<usize>);
impl<'de> DeserializeSeed<'de> for Seed<'_>{
    type Value=Value;
    fn deserialize<D:de::Deserializer<'de>>(self,d:D)->std::result::Result<Value,D::Error>{
        let n=self.0.get();if n==0{return Err(de::Error::custom("Basalt metadata node limit"))}
        self.0.set(n-1);d.deserialize_any(JV(self.0))
    }
}
struct JV<'a>(&'a Cell<usize>);
impl<'de> Visitor<'de> for JV<'_>{
    type Value=Value;
    fn expecting(&self,f:&mut fmt::Formatter<'_>)->fmt::Result{f.write_str("bounded unique-key JSON")}
    fn visit_unit<E:de::Error>(self)->std::result::Result<Value,E>{Ok(Value::Null)}
    fn visit_bool<E:de::Error>(self,v:bool)->std::result::Result<Value,E>{Ok(v.into())}
    fn visit_i64<E:de::Error>(self,v:i64)->std::result::Result<Value,E>{Ok(v.into())}
    fn visit_u64<E:de::Error>(self,v:u64)->std::result::Result<Value,E>{Ok(v.into())}
    fn visit_f64<E:de::Error>(self,v:f64)->std::result::Result<Value,E>{
        Ok(Value::Number(serde_json::Number::from_f64(v).ok_or_else(||E::custom("nonfinite metadata"))?))
    }
    fn visit_str<E:de::Error>(self,v:&str)->std::result::Result<Value,E>{Ok(v.into())}
    fn visit_string<E:de::Error>(self,v:String)->std::result::Result<Value,E>{Ok(v.into())}
    fn visit_seq<A:SeqAccess<'de>>(self,mut a:A)->std::result::Result<Value,A::Error>{
        let mut out=vec![];while let Some(v)=a.next_element_seed(Seed(self.0))?{out.push(v);}Ok(out.into())
    }
    fn visit_map<A:MapAccess<'de>>(self,mut a:A)->std::result::Result<Value,A::Error>{
        let mut out=serde_json::Map::new();
        while let Some(k)=a.next_key::<String>()?{
            if k.len()>4096||k.contains('\0')||out.contains_key(&k){return Err(de::Error::custom("ambiguous Basalt meta key"));}
            out.insert(k,a.next_value_seed(Seed(self.0))?);
        }Ok(out.into())
    }
}
fn unique_json(raw:&[u8])->Result<Value>{
    let mut d=serde_json::Deserializer::from_slice(raw);
    let count=Cell::new(MAX_JSON_NODES);
    let v=Seed(&count).deserialize(&mut d)?;d.end()?;Ok(v)
}
fn arch_name(meta:&Value)->Result<String>{
    let valid=|v:&str|!v.is_empty()&&v.len()<=64&&v.bytes().all(|b|b.is_ascii_alphanumeric()||b==b'_'||b==b'-');
    let explicit=meta.get("arch").filter(|v|!v.is_null()).map(|v|v.as_str().context("invalid Basalt arch")).transpose()?;
    let declared=meta.get("gguf_kv").and_then(|x|x.get("general.architecture"))
        .map(|v|v.as_str().context("invalid Basalt GGUF arch")).transpose()?;
    ensure!(explicit.is_none_or(valid)&&declared.is_none_or(valid),"invalid Basalt arch");
    if let(Some(a),Some(b))=(explicit,declared){
        ensure!(a==b||matches!((a,b),("hy4flash","hy_v4_flash")),"conflicting Basalt architecture");
    }
    explicit.or(declared).map(String::from).context("Basalt meta missing architecture")
}
fn dimension(v:Option<&Value>,allow_zero:bool)->Option<u32>{v.and_then(Value::as_u64).and_then(|x|u32::try_from(x).ok()).filter(|n|*n>0||allow_zero)}
fn geometry(meta:&Value,arch:&str,key:&str)->Result<Option<u32>>{
    let kv=meta.get("gguf_kv").and_then(|x|x.get(format!("{arch}.{key}")));
    let fallback=meta.get("geometry").and_then(|x|x.get(key));
    let primary=dimension(kv,key=="expert_count");let other=dimension(fallback,key=="expert_count");
    ensure!(kv.is_none()||primary.is_some(),"invalid Basalt geometry {key}");
    ensure!(fallback.is_none()||other.is_some(),"invalid Basalt geometry {key}");
    ensure!(primary.is_none()||other.is_none()||primary==other,"conflicting Basalt geometry {key}");
    Ok(primary.or(other))
}

// GGML block geometry used by recovered Basalt's gguf_reader.py and
// model loader. Reject unknown types in our known Qwen candidate; no guess.
fn block_geometry(id:u64)->Option<(u64,u64)>{
    Some(match id{
        0=>(1,4),1|30=>(1,2),2=>(32,18),3=>(32,20),6=>(32,22),7=>(32,24),
        8=>(32,34),9=>(32,36),10=>(256,84),11=>(256,110),12=>(256,144),
        13=>(256,176),14=>(256,210),15=>(256,292),16=>(256,66),17=>(256,74),
        18=>(256,98),19=>(256,50),20=>(32,18),21=>(256,110),22=>(256,82),
        23=>(256,136),24=>(1,1),25=>(1,2),26=>(1,4),27|28=>(1,8),29=>(256,56),
        39=>(32,17),40|45=>(64,36),42=>(64,18),43|44=>(1,1),46=>(128,132),
        _=>return None,
    })
}
struct Catalog{names:BTreeSet<String>,layers:[bool;40]}
fn note_layer(name:&str,layers:&mut [bool;40]){
    if let Some(i)=name.strip_prefix("blk.").and_then(|n|n.split('.').next()).and_then(|i|i.parse::<usize>().ok()){
        if i<40{layers[i]=true;}
    }
}
fn qwen_catalog(meta:&Value,sections:&[Section])->Result<Catalog>{
    let by_name=sections.iter().map(|s|(s.name.as_str(),s)).collect::<BTreeMap<_,_>>();
    let gguf=by_name.get("gguf").context("Basalt Qwen gguf missing")?;
    let tensors=meta.get("tensors").and_then(Value::as_object).context("Basalt Qwen tensor directory absent")?;
    ensure!((1..=300_000).contains(&tensors.len()),"Basalt Qwen tensor directory extent");
    let mut layer_seen=[false;40];
    for (name,t) in tensors{
        let id=t.get("type_id").and_then(Value::as_u64).context("Basalt tensor type ID")?;
        let (block,block_bytes)=block_geometry(id).context("unknown Basalt Qwen tensor encoding")?;
        let dims=t.get("shape").and_then(Value::as_array).context("Basalt tensor shape")?;
        ensure!((1..=4).contains(&dims.len()),"invalid Basalt tensor rank");
        let values=dims.iter().map(|v|v.as_u64().filter(|n|*n>0).context("Basalt tensor dimension"))
            .collect::<Result<Vec<_>>>()?;
        let count=values.iter().try_fold(1u64,|a,b|a.checked_mul(*b)).context("tensor element overflow")?;
        ensure!(count%block==0,"Basalt tensor block divisibility");
        let expected=(count/block).checked_mul(block_bytes).context("tensor byte overflow")?;
        let bytes=t.get("bytes").and_then(Value::as_u64).context("Basalt tensor byte count")?;
        let off=t.get("offset").and_then(Value::as_u64).context("Basalt tensor offset")?;
        ensure!(bytes==expected&&bytes>0,"Basalt tensor declared byte count mismatch");
        let sec_name=t.get("section").map(|v|v.as_str().context("Basalt tensor section name")).transpose()?.unwrap_or("gguf");
        let sec=by_name.get(sec_name).context("Basalt tensor section absent")?;
        ensure!(sec.part==gguf.part&&off.checked_add(bytes).is_some_and(|end|end<=sec.bytes),"Basalt tensor exceeds actual section extent");
        if name=="token_embd.weight"{ensure!(values==[2048,248320],"not the qualified Qwen4-35B embedding shape");}
        note_layer(name,&mut layer_seen);
    }
    ensure!(tensors.contains_key("token_embd.weight"),"Basalt Qwen embedding missing");
    Ok(Catalog{names:tensors.keys().cloned().collect(),layers:layer_seen})
}

#[derive(Clone,Copy)]
struct DenseRow{width:u64,rows:u64,input_bytes:u64}
fn parse_dense_index(raw:&[u8],dense_bytes:u64)->Result<BTreeMap<String,DenseRow>>{
    let text=std::str::from_utf8(raw)?;
    ensure!(!text.contains('\0'),"dense index contains NUL");
    let mut lines=text.lines();ensure!(lines.next()==Some("# dense index v3"),"unsupported dense index format");
    let head=lines.next().context("missing dense index pool")?.split_ascii_whitespace().collect::<Vec<_>>();
    ensure!(head.len()==7&&head[0]=="#"&&head[1]=="align"&&head[3]=="pool"&&head[5]=="tensors","invalid dense index pool header");
    let align=head[2].parse::<u64>()?;let pool=head[4].parse::<u64>()?;let total=head[6].parse::<usize>()?;
    ensure!(align.is_power_of_two()&&align<=4096&&pool>0&&pool%align==0&&(1..=300_000).contains(&total),"dense index pool geometry");
    let mut entries=BTreeMap::new();let mut outputs=vec![];
    for line in lines{
        if line.is_empty()||line.starts_with('#'){continue;}
        ensure!(line.len()<1024&&entries.len()<total,"dense index line/count bounds");
        let t=line.split_ascii_whitespace().collect::<Vec<_>>();
        ensure!(t.len()==19&&t[0].len()<=255&&t[0].bytes().all(|b|b.is_ascii_alphanumeric()||matches!(b,b'.'|b'_'|b'-')),
            "malformed dense index row");
        ensure!(t[1].parse::<u32>()?==0&&t[2].parse::<u32>()?<=5,"unknown dense index source/kind");
        let off=t[3].parse::<u64>()?;let used=t[4].parse::<u64>()?;
        let dst=t[5].parse::<u64>()?;let amount=t[6].parse::<u64>()?;
        let w=t[7].parse::<u64>()?;let r=t[8].parse::<u64>()?;
        ensure!(w>0&&w.checked_mul(r.max(1)).is_some_and(|n|n<=i64::MAX as u64)&&
            (used==0||off.checked_add(used).is_some_and(|end|end<=dense_bytes))&&
            dst.checked_add(amount).is_some_and(|end|end<=pool),"dense index row extent");
        for v in &t[9..14]{let _=v.parse::<i32>()?;}
        for v in &t[14..17]{let _=v.parse::<u64>()?;}
        for v in &t[17..19]{let _=v.parse::<i32>()?;}
        if amount>0{outputs.push((dst,dst+amount));}
        ensure!(entries.insert(t[0].into(),DenseRow{width:w,rows:r.max(1),input_bytes:used}).is_none(),"duplicate dense index tensor");
    }
    ensure!(entries.len()==total,"incomplete dense index");
    nonoverlap(outputs)?;
    Ok(entries)
}
fn field(v:&Value,key:&str)->Result<u64>{v.get(key).and_then(Value::as_u64).with_context(||format!("missing/invalid optimized Basalt field {key}"))}
fn nonoverlap(mut spans:Vec<(u64,u64)>)->Result<()>{
    spans.sort_unstable();let mut end=0;
    for (a,b) in spans{ensure!(a>=end&&b>a,"optimized Basalt range overlap");end=b;}Ok(())
}
fn optimized_section<'a>(meta:&'a Value,by:&BTreeMap<&str,&Section>,kind:&str)->Result<(&'a Value,u64,u64)>{
    let record=meta.get(kind).context("missing optimized Basalt metadata")?;
    let s=by.get(kind).context("missing optimized Basalt section")?;
    let align=field(record,"align")?;let bytes=field(record,"bytes")?;
    ensure!(record.get("section").and_then(Value::as_str)==Some(kind)&&align.is_power_of_two()&&align<=4096&&bytes==s.bytes&&bytes>0,
        "invalid optimized Basalt section descriptor {kind}");
    Ok((record,bytes,align))
}
fn scaled_spans(off:u64,scale_off:u64,width:u64,rows:u64,scale_width:u64,bytes:u64,align:u64)->Result<[(u64,u64);2]>{
    let codes=width.checked_mul(rows).context("optimized tensor dimension overflow")?;
    let code_end=off.checked_add(codes).context("optimized codes overflow")?;
    let scale_end=scale_off.checked_add(rows.checked_mul(scale_width).context("optimized scales length overflow")?).context("optimized scales overflow")?;
    ensure!(width>0&&rows>0&&off%align==0&&scale_off%align==0&&code_end<=scale_off&&scale_end<=bytes,
        "optimized Basalt codes/scales extent");
    Ok([(off,code_end),(scale_off,scale_end)])
}
fn optimized_qwen(meta:&Value,sections:&[Section],dense_index:&[u8],catalog:&Catalog)->Result<()>{
    // Actual one-copy native converter removes entries served by dense pool,
    // dense_i8/head_i8/hc_fp8 from meta.tensors (owner's Heretic has only 2).
    // Never require GGUF entries for all 40 layers in that real layout.
    let by=sections.iter().map(|s|(s.name.as_str(),s)).collect::<BTreeMap<_,_>>();
    let dense=by.get("dense").context("optimized dense section absent")?;
    let rows=parse_dense_index(dense_index,dense.bytes)?;
    let (di,bytes,align)=optimized_section(meta,&by,"dense_i8")?;
    let sw=match di.get("scale").and_then(Value::as_str){Some("fp32")=>4,Some("fp16")=>2,_=>anyhow::bail!("invalid dense_i8 scale")};
    let ts=di.get("tensors").and_then(Value::as_object).context("dense_i8 tensor directory")?;
    ensure!(!ts.is_empty()&&ts.len()<=300_000,"dense_i8 tensor count");
    let mut ranges=vec![];let mut di_names=BTreeSet::new();
    for (name,t) in ts{
        let w=field(t,"in")?;let r=field(t,"out")?;
        ranges.extend(scaled_spans(field(t,"offset")?,field(t,"scales_offset")?,w,r,sw,bytes,align)?);
        if let Some(index)=rows.get(name){ensure!((index.width,index.rows)==(w,r),"dense_i8/index geometry mismatch");}
        di_names.insert(name.as_str());
    }
    nonoverlap(ranges)?;
    let (head,bytes,align)=optimized_section(meta,&by,"head_i8")?;
    ensure!(field(head,"in")?==2048&&field(head,"out")?==248320&&head.get("scale").and_then(Value::as_str)==Some("fp32"),
        "head_i8 geometry mismatch");
    let _=scaled_spans(0,field(head,"scales_offset")?,2048,248320,4,bytes,align)?;
    let (hc,bytes,align)=optimized_section(meta,&by,"hc_fp8")?;
    ensure!(hc.get("scale").and_then(Value::as_str)==Some("bf16"),"invalid hc_fp8 scale");
    let ts=hc.get("tensors").and_then(Value::as_object).context("hc_fp8 tensor directory")?;
    ensure!((162..=300_000).contains(&ts.len()),"hc_fp8 tensor extent");
    let mut ranges=vec![];
    for t in ts.values(){
        ranges.extend(scaled_spans(field(t,"codes")?,field(t,"scales")?,field(t,"cols")?,field(t,"rows")?,2,bytes,align)?);
    }
    nonoverlap(ranges)?;
    for i in 0..40{
        for half in ["attn","ffn"]{for dir in ["down","up"]{
            ensure!(ts.contains_key(&format!("blk.{i}.hc_{half}_{dir}.weight")),"hc_fp8 missing layer mixing matrix");
        }}
    }
    ensure!(ts.contains_key("output_hc_down.weight")&&ts.contains_key("output_hc_up.weight"),"hc_fp8 output mixer absent");
    let mut covered=catalog.layers;
    for (n,r) in &rows{
        // A zero-byte dense index row is a real native alias/shape, not a
        // tensor. Prove that it has a declared alternative backing section.
        ensure!(r.input_bytes>0||catalog.names.contains(n)||di_names.contains(n.as_str())||
            ts.contains_key(n)||n=="output.weight","dense index row lacks actual backing metadata");
        note_layer(n,&mut covered);
    }
    ensure!(covered.into_iter().all(|v|v),"one-copy dense/index directory lacks layers");
    Ok(())
}
fn read_metadata_section(files:&mut [ModelPart],section:&Section,limit:u64)->Result<Vec<u8>>{
    ensure!((1..=limit).contains(&section.bytes),"Basalt metadata section byte limit");
    let target=&mut files[section.part as usize].file;
    target.seek(SeekFrom::Start(section.offset))?;
    let mut raw=vec![0u8;section.bytes as usize];target.read_exact(&mut raw)?;
    ensure!(<[u8;32]>::from(Sha256::digest(&raw))==section.sha,"Basalt metadata section SHA256 mismatch: {}",section.name);
    Ok(raw)
}

/// Verify all actual directory/part headers and meta payload only. Explicitly
/// no model weight checks, no tokenizer values, no runtime authorization.
pub(crate) fn inspect(path:&Path)->Result<BasaltMeta>{
    let first=header(path)?;
    ensure!(first.header.part==0,"Basalt secondary part is not a launch path");
    let extra=first.header.extra;
    let entries=first.header.entries.clone();
    let pack_id=first.header.id;
    if extra!=0{ensure!(directory_id(&entries)==pack_id,"Basalt pack directory digest mismatch");}
    let mut files=vec![first];
    if extra!=0{
        let filename=path.file_name().and_then(|x|x.to_str()).context("Basalt part filename")?;
        let stem=filename.strip_suffix("-01.basalt").context("Basalt multipart must use exact -01.basalt suffix")?;
        let later=files[0].header.later.clone();
        for part in 1..=extra{
            let p=path.with_file_name(format!("{stem}-{:02}.basalt",u16::from(part)+1));
            let item=header(&p)?;let h=&item.header;
            ensure!(h.version==3&&h.part==part&&h.extra==extra&&h.id==pack_id&&h.bytes==later[part as usize-1].0,
                "Basalt part header/identity mismatch");
            let expected=entries.iter().filter(|s|s.part==part).map(|s|(&s.name,s)).collect::<BTreeMap<_,_>>();
            ensure!(h.entries.len()==expected.len()&&h.entries.iter().all(|s|expected.get(&s.name)==Some(&s)),
                "Basalt part section table mismatch");
            files.push(item);
        }
    }
    let sizes=files.iter().map(|f|f.header.bytes).collect::<Vec<_>>();
    bounds(&entries,&sizes)?;
    let m=entries.iter().find(|s|s.name=="meta").context("Basalt meta absent")?;
    ensure!((2..=META_LIMIT).contains(&m.bytes),"Basalt meta size limit");
    let target=&mut files[m.part as usize].file;
    target.seek(SeekFrom::Start(m.offset))?;
    let mut raw=vec![0u8;m.bytes as usize];target.read_exact(&mut raw)?;
    ensure!(<[u8;32]>::from(Sha256::digest(&raw))==m.sha,"Basalt meta SHA256 mismatch");
    let meta=unique_json(&raw)?;
    ensure!(meta.is_object()&&meta.get("format").is_none_or(|v|v=="basalt")&&
        meta.get("version").is_none_or(|v|matches!(v.as_u64(),Some(2|3))),"Basalt meta format/version");
    let arch=arch_name(&meta)?;
    let embd=geometry(&meta,&arch,"embedding_length")?;
    let layers=geometry(&meta,&arch,"block_count")?;
    let context=geometry(&meta,&arch,"context_length")?;
    let experts=geometry(&meta,&arch,"expert_count")?;
    // Only the existing known 35B-A3B Qwen4 shape is an eligible candidate.
    // Other families (even discovered pack formats) require independently
    // verified tokenizer/engine routing and hardware/quality qualification.
    // The current tokenizer reads single-file offsets only.
    let mandatory=["gguf","dense","dense.index","experts","experts.layout","tokenizer/vocab.json","tokenizer/tokenizer.json"];
    let all_required=mandatory.iter().all(|n|entries.iter().any(|s|s.name==*n&&s.bytes>0));
    let shape=embd==Some(2048)&&layers==Some(40)&&experts==Some(256)&&context.is_some();
    let candidate=extra==0&&arch=="qwen4exp"&&shape&&all_required;
    if candidate{
        let catalog=qwen_catalog(&meta,&entries)?;
        if !catalog.layers.into_iter().all(|v|v){
            let index=entries.iter().find(|s|s.name=="dense.index").context("optimized dense index missing")?;
            let raw=read_metadata_section(&mut files,index,8*1024*1024)?;
            optimized_qwen(&meta,&entries,&raw,&catalog)?;
        }
    }
    let reason=if extra!=0{"multipart tokenizer/serve route not qualified"}
        else if arch!="qwen4exp"{"family native runtime/quality not qualified"}
        else if !shape{"Qwen4 known 35B shape geometry mismatch"}
        else if !all_required{"Qwen4 required section absent or empty"}
        else{"known 35B metadata candidate only; backend and hardware gates still required"};
    let has_vision=entries.iter().any(|s|s.name=="vision/mmproj"&&s.bytes>0);
    let total=sizes.into_iter().try_fold(0u64,|a,b|a.checked_add(b)).context("Basalt part total overflow")?;
    for f in &files{let md=f.file.metadata()?;
        ensure!(md.len()==f.header.bytes&&md.modified()?==f.modified,"Basalt part changed during inspection");}
    Ok(BasaltMeta{arch,embd,layers,context,experts,parts:u32::from(extra)+1,total_bytes:total,has_vision,
        backend_candidate:candidate,reason})
}

#[cfg(test)]
mod tests{
    use super::*;
    use serde_json::json;
    use std::{io::Write,path::PathBuf};
    struct Temp(PathBuf);
    impl Temp{fn new()->Self{
        let p=std::env::temp_dir().join(format!("mte-basalt-dir-{}",uuid::Uuid::new_v4()));fs::create_dir(&p).unwrap();Self(p)
    }}
    impl Drop for Temp{fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}}
    fn profile(arch:&str,embd:u32)->Vec<u8>{
        serde_json::to_vec(&json!({"format":"basalt","version":2,"arch":arch,
            "gguf_kv":{"general.architecture":arch,format!("{arch}.embedding_length"):embd,
            format!("{arch}.block_count"):40,format!("{arch}.expert_count"):256,
            format!("{arch}.context_length"):32768}})).unwrap()
    }
    fn section(name:&str,part:u8,offset:u64,data:&[u8])->Section{
        Section{name:name.into(),part,offset,bytes:data.len() as u64,sha:Sha256::digest(data).into()}
    }
    fn first_entries(meta:&[u8],part:u8)->Vec<(Section,Vec<u8>)>{
        let mut records=vec![(section("meta",part,ALIGN,meta),meta.to_vec())];
        for (index,name) in ["gguf","dense","dense.index","experts","experts.layout","tokenizer/vocab.json","tokenizer/tokenizer.json","vision/mmproj"].into_iter().enumerate(){
            let data=vec![index as u8+1];records.push((section(name,0,ALIGN*(index as u64+2),&data),data));
        }
        // Empty merge list is valid for some formats.
        records.push((section("tokenizer/merges.txt",0,ALIGN*9,&[]),vec![]));
        records
    }
    fn encode(part:u8,extra:u8,id:[u8;32],bytes:u64,entries:&[Section],later:&[u64])->Vec<u8>{
        let mut hdr=vec![0u8;HDR];hdr[..8].copy_from_slice(b"BASALTMF");
        hdr[8..12].copy_from_slice(&(if extra==0{2u32}else{3}).to_le_bytes());
        hdr[12..16].copy_from_slice(&(entries.len() as u32).to_le_bytes());hdr[16..24].copy_from_slice(&bytes.to_le_bytes());
        hdr[24]=part;hdr[25]=extra;hdr[32..64].copy_from_slice(&id);
        for (i,s) in entries.iter().enumerate(){
            let p=FILE_HEAD+i*ENTRY;hdr[p..p+s.name.len()].copy_from_slice(s.name.as_bytes());
            hdr[p+64..p+72].copy_from_slice(&s.offset.to_le_bytes());hdr[p+72..p+80].copy_from_slice(&s.bytes.to_le_bytes());
            hdr[p+80..p+112].copy_from_slice(&s.sha);hdr[p+112]=s.part;
        }
        for (i,n) in later.iter().enumerate(){
            let p=FILE_HEAD+entries.len()*ENTRY+i*PART_ENTRY;hdr[p..p+8].copy_from_slice(&n.to_le_bytes());hdr[p+8..p+40].copy_from_slice(&id);
        }
        hdr
    }
    fn write_part(path:&Path,head:&[u8],bytes:u64,records:&[(Section,Vec<u8>)],owner:u8){
        let mut f=File::create(path).unwrap();f.write_all(head).unwrap();f.set_len(bytes).unwrap();
        for (s,raw) in records.iter().filter(|(s,_)|s.part==owner){
            f.seek(SeekFrom::Start(s.offset)).unwrap();f.write_all(raw).unwrap();
        }
    }
    fn write_single(path:&Path,records:&[(Section,Vec<u8>)]){
        let entries=records.iter().map(|r|r.0.clone()).collect::<Vec<_>>();
        let n=entries.iter().map(|s|s.offset+s.bytes).max().unwrap();
        write_part(path,&encode(0,0,[0;32],n,&entries,&[]),n,records,0);
    }

    // A fixture is NOT a real model. The embedding extent is sparse on
    // Linux; no tensor values read. On Windows use the in-memory catalog test
    // below and the owner's actual header-only compatibility run, not a huge
    // synthetic model allocation.
    const EMBED_BYTES:u64=2048*248320/256*50;
    fn catalog_profile()->Vec<u8>{
        let mut m:Value=serde_json::from_slice(&profile("qwen4exp",2048)).unwrap();
        m["arch"]=Value::Null;
        let mut tensors=serde_json::Map::new();
        tensors.insert("token_embd.weight".into(),json!({"type_id":19,"shape":[2048,248320],"bytes":EMBED_BYTES,"offset":0}));
        for i in 0..40u64{
            tensors.insert(format!("blk.{i}.fixture_only.weight"),json!({"type_id":0,"shape":[1],"bytes":4,"offset":EMBED_BYTES+i*4}));
        }
        m["tensors"]=Value::Object(tensors);serde_json::to_vec(&m).unwrap()
    }
    fn catalog_entry()->Section{let mut s=section("gguf",0,ALIGN*10,b"");s.bytes=EMBED_BYTES+40*4;s}
    #[test]fn qwen_catalog_requires_real_geometry_type_extents_and_every_layer(){
        let m:Value=serde_json::from_slice(&catalog_profile()).unwrap();let sections=[catalog_entry()];
        assert!(qwen_catalog(&m,&sections).unwrap().layers.into_iter().all(|v|v));
        for mode in 0..5{
            let mut bad=m.clone();
            match mode{
                0=>{bad["tensors"]["token_embd.weight"]["shape"]=json!([2048,1]);},
                1=>{bad["tensors"]["blk.39.fixture_only.weight"]["offset"]=json!(u64::MAX);},
                2=>{bad["tensors"]["token_embd.weight"]["type_id"]=json!(999);},
                3=>{bad["tensors"].as_object_mut().unwrap().remove("blk.39.fixture_only.weight");},
                _=>{bad["tensors"]["blk.39.fixture_only.weight"]["bytes"]=json!(1);},
            }
            if mode==3{assert!(!qwen_catalog(&bad,&sections).unwrap().layers.into_iter().all(|v|v));}
            else{assert!(qwen_catalog(&bad,&sections).is_err());}
        }
    }
    #[test]fn one_copy_heretic_catalog_can_omit_layer_tensors_but_not_actual_optimized_backing(){
        let mut m:Value=serde_json::from_slice(&catalog_profile()).unwrap();
        m["tensors"].as_object_mut().unwrap().retain(|n,_|n=="token_embd.weight");
        m["tensors"]["per_layer_token_embd.weight"]=json!({"type_id":0,"shape":[1],"bytes":4,"offset":EMBED_BYTES});
        let (mut di,mut hc)=(serde_json::Map::new(),serde_json::Map::new());
        let mut idx=String::from("# dense index v3\n# align 256 pool 10240 tensors 40\n");
        for i in 0..40u64{
            let n=format!("blk.{i}.fixture_projection.weight");
            di.insert(n.clone(),json!({"in":2,"out":2,"offset":i*512,"scales_offset":i*512+256}));
            idx.push_str(&format!("{n} 0 0 0 0 {} 4 2 2 0 0 1 0 0 0 0 0 0 0\n",i*256));
        }
        let mut names=vec![];
        for i in 0..40{for half in ["attn","ffn"]{for dir in ["down","up"]{names.push(format!("blk.{i}.hc_{half}_{dir}.weight"));}}}
        names.extend(["output_hc_down.weight".into(),"output_hc_up.weight".into()]);
        for (i,n) in names.into_iter().enumerate(){hc.insert(n,json!({"rows":2,"cols":2,"codes":i*512,"scales":i*512+256}));}
        let head_codes=2048u64*248320;let head_bytes=head_codes+248320u64*4;
        m["dense_i8"]=json!({"section":"dense_i8","align":256,"bytes":40*512,"scale":"fp32","tensors":di});
        m["head_i8"]=json!({"section":"head_i8","align":256,"bytes":head_bytes,"scale":"fp32","in":2048,"out":248320,"scales_offset":head_codes});
        m["hc_fp8"]=json!({"section":"hc_fp8","align":256,"bytes":162*512,"scale":"bf16","tensors":hc});
        let mut sections=vec![catalog_entry()];
        for (n,b) in [("dense",4),("dense_i8",40*512),("head_i8",head_bytes),("hc_fp8",162*512)]{
            let mut s=section(n,0,ALIGN,b"");s.bytes=b;sections.push(s);
        }
        let catalog=qwen_catalog(&m,&sections).unwrap();assert_eq!(catalog.names.len(),2);
        assert!(!catalog.layers.into_iter().all(|v|v));
        assert!(optimized_qwen(&m,&sections,idx.as_bytes(),&catalog).is_ok());
        for i in 0..5{
            let mut bad=m.clone();
            match i{
                0=>{bad.as_object_mut().unwrap().remove("hc_fp8");},
                1=>{bad["dense_i8"]["tensors"]["blk.0.fixture_projection.weight"]["scales_offset"]=json!(0);},
                2=>{bad["head_i8"]["out"]=json!(1);},
                3=>{bad["hc_fp8"]["tensors"].as_object_mut().unwrap().remove("blk.39.hc_ffn_up.weight");},
                _=>{bad["dense_i8"]["tensors"].as_object_mut().unwrap().remove("blk.39.fixture_projection.weight");},
            }
            assert!(optimized_qwen(&bad,&sections,idx.as_bytes(),&catalog).is_err());
        }
        let bad=idx.replace("blk.39.fixture_projection.weight","blk.38.fixture_projection.weight");
        assert!(optimized_qwen(&m,&sections,bad.as_bytes(),&catalog).is_err());
    }
    #[cfg(unix)]
    #[test]fn valid_qwen_metadata_candidate_not_quality_and_bad_family_not_launchable(){
        let tmp=Temp::new();let a=tmp.0.join("unknown-filename.basalt");let b=tmp.0.join("fake-qwen4.basalt");
        let mut fixture=first_entries(&catalog_profile(),0);
        let gguf=fixture.iter_mut().find(|r|r.0.name=="gguf").unwrap();gguf.0=catalog_entry();gguf.1.clear();
        write_single(&a,&fixture);write_single(&b,&first_entries(&profile("mistral5",3072),0));
        let v=inspect(&a).unwrap();assert_eq!((v.arch.as_str(),v.embd,v.context,v.parts),("qwen4exp",Some(2048),Some(32768),1));
        assert!(v.backend_candidate&&v.has_vision);
        assert!(!inspect(&b).unwrap().backend_candidate);
        assert!(crate::models::validate_launch_model(&a).is_ok()&&crate::models::validate_launch_model(&b).is_err());
        assert_eq!(crate::models::model_context_ceiling(&a),32768);
        assert!(crate::models::basalt_has_embedded_vision(&a));
        let all=crate::models::scan_local_models(&[tmp.0.clone()]);
        assert_eq!(all.len(),2);assert_eq!(all.iter().filter(|m|m.loadable).count(),1);
        assert!(all.iter().all(|m|matches!(m.stage.as_str(),"metadata_candidate"|"discovered_only")));
    }
    #[test]fn magic_only_unknown_shape_duplicate_json_hash_and_overlaps_fail_closed(){
        let tmp=Temp::new();let p=tmp.0.join("candidate.basalt");
        let mut bad=vec![0u8;192];bad[..8].copy_from_slice(b"BASALTMF");fs::write(&p,bad).unwrap();
        assert!(inspect(&p).is_err());
        write_single(&p,&first_entries(&profile("qwen4exp",3072),0));
        assert!(!inspect(&p).unwrap().backend_candidate);
        let mut missing=first_entries(&profile("qwen4exp",2048),0);missing.retain(|x|x.0.name!="experts");
        write_single(&p,&missing);assert!(!inspect(&p).unwrap().backend_candidate);
        write_single(&p,&first_entries(br#"{"arch":"qwen4exp","\u0061rch":"mistral5","gguf_kv":{"general.architecture":"qwen4exp"}}"#,0));
        assert!(inspect(&p).is_err());
        write_single(&p,&first_entries(br#"{"arch":"qwen4exp","gguf_kv":{"general.architecture":"mistral5"}}"#,0));
        assert!(inspect(&p).is_err());
        let mut bad=first_entries(&profile("qwen4exp",2048),0);bad[0].1[0]=b'!';
        write_single(&p,&bad);assert!(inspect(&p).unwrap_err().to_string().contains("SHA256"));
        let mut bad=first_entries(&profile("qwen4exp",2048),0);bad[1].0.offset=ALIGN;
        write_single(&p,&bad);assert!(inspect(&p).is_err());
        let mut bad=first_entries(&profile("qwen4exp",2048),0);bad[1].0.name="meta".into();
        write_single(&p,&bad);assert!(inspect(&p).is_err());
        let mut bad=first_entries(&profile("qwen4exp",2048),0);bad[1].0.name="../escape".into();
        write_single(&p,&bad);assert!(inspect(&p).is_err());
    }
    #[test]fn multipart_meta_in_second_part_actual_header_digest_and_missing_part(){
        let tmp=Temp::new();let p=tmp.0.join("pack-01.basalt");let q=tmp.0.join("pack-02.basalt");
        let rec=first_entries(&profile("qwen4exp",2048),1);
        let entries=rec.iter().map(|r|r.0.clone()).collect::<Vec<_>>();
        let id=directory_id(&entries);let all0=entries.iter().filter(|s|s.part==0).map(|s|s.offset+s.bytes).max().unwrap();
        let all1=entries.iter().filter(|s|s.part==1).map(|s|s.offset+s.bytes).max().unwrap();
        let only=entries.iter().filter(|s|s.part==1).cloned().collect::<Vec<_>>();
        write_part(&p,&encode(0,1,id,all0,&entries,&[all1]),all0,&rec,0);
        write_part(&q,&encode(1,1,id,all1,&only,&[]),all1,&rec,1);
        let v=inspect(&p).unwrap();assert_eq!((v.parts,v.total_bytes,v.context),(2,all0+all1,Some(32768)));
        assert!(!v.backend_candidate);assert!(inspect(&q).is_err());
        assert!(crate::models::validate_launch_model(&p).is_err());
        let mut changed=only.clone();changed[0].sha=[7;32];
        write_part(&q,&encode(1,1,id,all1,&changed,&[]),all1,&rec,1);
        assert!(inspect(&p).is_err());fs::remove_file(&q).unwrap();assert!(inspect(&p).is_err());
    }
    #[test]fn malformed_counts_version_and_oversized_meta_never_read_payload(){
        let tmp=Temp::new();let p=tmp.0.join("bounds.basalt");
        let rec=first_entries(&profile("qwen4exp",2048),0);write_single(&p,&rec);
        let edit=|offset:u64,raw:&[u8]|{let mut f=OpenOptions::new().write(true).open(&p).unwrap();f.seek(SeekFrom::Start(offset)).unwrap();f.write_all(raw).unwrap();};
        edit(12,&u32::MAX.to_le_bytes());assert!(inspect(&p).is_err());
        write_single(&p,&rec);edit(8,&1u32.to_le_bytes());assert!(inspect(&p).is_err());
        write_single(&p,&rec);edit(8,&4u32.to_le_bytes());assert!(inspect(&p).is_err());
        write_single(&p,&rec);edit(64+72,&u64::MAX.to_le_bytes());assert!(inspect(&p).is_err());
        let size=META_LIMIT+1;let mut sections=vec![section("meta",0,ALIGN,b"a")];sections[0].bytes=size;
        write_part(&p,&encode(0,0,[0;32],ALIGN+size,&sections,&[]),ALIGN+size,&[],0);
        assert!(inspect(&p).unwrap_err().to_string().contains("size limit"));
    }
    /// Actual owner's two existing pack directory/metadata descriptors;
    /// extracted and SHA-verified on Windows read-only, no weight payload.
    /// This test checks the same catalog functions as inspect() without ever
    /// synthesizing a model-sized file or requiring a real GPU.
    #[test]
    #[ignore="explicit owner-approved local Basalt model metadata only; never loads weights or GPU"]
    fn actual_owner_basalt_pack_header_and_metadata_readonly(){
        let mut n=0;
        for key in ["MAXNOVA_COMPAT_BASALT1","MAXNOVA_COMPAT_BASALT2"]{
            if let Some(p)=std::env::var_os(key){
                let p=std::path::PathBuf::from(p);assert!(p.is_file());
                let m=inspect(&p).expect("actual owner pack header/catalog validation");
                assert_eq!(m.arch,"qwen4exp");assert_eq!(m.embd,Some(2048));assert_eq!(m.layers,Some(40));
                assert_eq!(m.experts,Some(256));assert_eq!(m.context,Some(1_048_576));
                assert_eq!(m.parts,1);assert!(m.backend_candidate,"{}",m.reason);
                assert!(crate::models::validate_launch_model(&p).is_ok());
                println!("actual owner read-only BASALTMF: {} bytes, arch={}, layers={:?}, backend_candidate={} (not hardware qualified)",
                    m.total_bytes,m.arch,m.layers,m.backend_candidate);n+=1;
            }
        }
        assert_eq!(n,2,"both explicit owner Basalt metadata paths required");
    }

    #[test]
    #[ignore="requires exact owner-provided private descriptor-only JSON"]
    fn actual_owner_basalt_catalog_descriptor_only(){
        let p=std::env::var_os("MTE_ACTUAL_BASALT_PACK_DESCRIPTOR").expect("exact descriptor-only path");
        let mut f=plain(Path::new(&p)).unwrap();
        assert_eq!(f.metadata().unwrap().len(),469364);
        let mut raw=Vec::with_capacity(469364);f.read_to_end(&mut raw).unwrap();
        assert_eq!(hex::encode(Sha256::digest(&raw)),"b357510145f372deb69bd3bc312f7d807783bd01ca467933b8086b720556e3a0");
        let j=unique_json(&raw).unwrap();let rows=j["rows"].as_array().unwrap();assert_eq!(rows.len(),2);
        for owner in rows{
            let label=owner["model_label"].as_str().unwrap();
            let h=&owner["header"];assert_eq!((h["version"].as_u64(),h["part"].as_u64(),h["extra"].as_u64()),(Some(2),Some(0),Some(0)));
            assert_eq!(h["pack_id"],"0".repeat(64));
            let sections=owner["sections"].as_object().unwrap().iter().map(|(name,v)|Section{
                name:name.clone(),part:u8::try_from(v["part"].as_u64().unwrap()).unwrap(),
                offset:v["offset"].as_u64().unwrap(),bytes:v["bytes"].as_u64().unwrap(),
                sha:hex::decode(v["sha256"].as_str().unwrap()).unwrap().try_into().unwrap(),
            }).collect::<Vec<_>>();
            assert_eq!(h["n"].as_u64(),Some(sections.len() as u64));
            bounds(&sections,&[h["declared_bytes"].as_u64().unwrap()]).unwrap();
            let mut meta=owner["meta_catalog"].clone();meta["gguf_kv"]=owner["geometry"].clone();
            assert_eq!(arch_name(&meta).unwrap(),"qwen4exp");
            assert_eq!(geometry(&meta,"qwen4exp","embedding_length").unwrap(),Some(2048));
            assert_eq!(geometry(&meta,"qwen4exp","block_count").unwrap(),Some(40));
            assert_eq!(geometry(&meta,"qwen4exp","expert_count").unwrap(),Some(256));
            let actual=qwen_catalog(&meta,&sections).unwrap_or_else(|e|panic!("{label}: actual Qwen catalog: {e:#}"));
            let raw=owner["dense_index"].as_str().unwrap().as_bytes();
            let index=sections.iter().find(|s|s.name=="dense.index").unwrap();
            assert_eq!(index.bytes,raw.len() as u64);assert_eq!(index.sha,<[u8;32]>::from(Sha256::digest(raw)));
            let dense=sections.iter().find(|s|s.name=="dense").unwrap();
            let index_rows=parse_dense_index(raw,dense.bytes).unwrap_or_else(|e|panic!("{label}: actual dense index: {e:#}"));
            if !actual.layers.into_iter().all(|v|v){
                optimized_qwen(&meta,&sections,raw,&actual).unwrap_or_else(|e|panic!("{label}: actual optimized catalog: {e:#}"));
                assert_eq!((actual.names.len(),index_rows.len()),(2,739));
                // Actual descriptor only is privately supplied. Corrupt copies
                // never touch either original file or a single weight byte.
                let mut edited=meta.clone();edited["head_i8"]["out"]=json!(248319);
                assert!(optimized_qwen(&edited,&sections,raw,&actual).is_err());
                let mut edited=meta.clone();edited["dense_i8"]["tensors"]["blk.17.attn_gate.weight"]["scales_offset"]=json!(0);
                assert!(optimized_qwen(&edited,&sections,raw,&actual).is_err());
                let mut edited=meta.clone();edited["hc_fp8"]["tensors"].as_object_mut().unwrap().remove("blk.39.hc_ffn_up.weight");
                assert!(optimized_qwen(&edited,&sections,raw,&actual).is_err());
                println!("actual Heretic descriptor: {} meta tensors, {} dense rows, {} dense_i8, {} hc_fp8 records, full one-copy validator PASS",
                    actual.names.len(),index_rows.len(),meta["dense_i8"]["tensors"].as_object().unwrap().len(),
                    meta["hc_fp8"]["tensors"].as_object().unwrap().len());
            }else{
                assert_eq!((actual.names.len(),index_rows.len()),(902,901));
                println!("actual NVFP4 descriptor: {} meta tensors, {} dense rows, full catalog PASS",actual.names.len(),index_rows.len());
            }
            let mut edited=meta.clone();edited["tensors"]["token_embd.weight"]["bytes"]=json!(540344321);
            assert!(qwen_catalog(&edited,&sections).is_err());
            let mut broken=sections.clone();let first=broken[0].offset;broken[1].offset=first;
            assert!(bounds(&broken,&[h["declared_bytes"].as_u64().unwrap()]).is_err());
        }
    }
    #[cfg(unix)]#[test]fn symlink_is_not_a_model(){
        let tmp=Temp::new();let p=tmp.0.join("true.basalt");let q=tmp.0.join("alias.basalt");
        write_single(&p,&first_entries(&profile("qwen4exp",2048),0));
        std::os::unix::fs::symlink(&p,&q).unwrap();assert!(inspect(&q).is_err());
    }
}
