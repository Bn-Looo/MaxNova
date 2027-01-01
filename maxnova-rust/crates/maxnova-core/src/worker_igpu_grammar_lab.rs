// SPDX-License-Identifier: AGPL-3.0-only
//! Private native grammar experiment wire. No API capability or default path.
//! Old workers ignore unknown GEN suffixes. Never generate ordinary GEN when
//! requesting a grammar; JGEN following the exact JINFO LAB_V1 receipt is
//! mandatory. A lab receipt means metadata was checked, not GPU validation.

pub const LAB_PROBE: &str = "JINFO\n";
const MAX_LINE_BYTES: usize=8*1024*1024;

#[derive(Debug,Clone,PartialEq,Eq)]
pub struct LabReceipt {
    width: usize,
    eos: [i32;2],
}
impl LabReceipt {
    pub fn parse(reply: &str) -> Result<Self,&'static str> {
        let reply=reply.strip_suffix('\n').unwrap_or(reply);
        if reply.contains(['\r','\n']) {return Err("malformed JINFO lab receipt");}
        let f:Vec<_>=reply.split_ascii_whitespace().collect();
        if f.len()!=5 || f[0]!="JINFO" || f[1]!="LAB_V1" {
            return Err("worker has no negotiated JGRAMMAR lab");
        }
        let width=f[2].parse::<usize>().map_err(|_|"invalid lab vocab width")?;
        let a=f[3].parse::<i32>().map_err(|_|"invalid lab EOS")?;
        let b=f[4].parse::<i32>().map_err(|_|"invalid lab EOS")?;
        if width==0 || width>1_000_000 || a<0 || b<=a || b as usize>=width {
            return Err("invalid lab vocabulary identity");
        }
        Ok(Self{width,eos:[a,b]})
    }
    pub fn vocab_width(&self)->usize{self.width}
    pub fn eos_ids(&self)->[i32;2]{self.eos}
}

#[derive(Debug,Clone,Copy)]
pub enum LabGrammar<'a> {Object, Schema(&'a str)}

fn finite(v: &str)->Result<f64,&'static str>{
    let v=v.parse::<f64>().map_err(|_|"invalid JGEN numeric field")?;
    if !v.is_finite(){return Err("nonfinite JGEN numeric field");}
    Ok(v)
}

// Reuse the exact normal Fusion GEN serializer, but only for its numeric
// prefix/supported sampler knobs. Validates the whole serialized line and
// converts verb to JGEN. No caller may turn errors into fallback to GEN.
// Caller obtains the receipt on the current owned worker immediately before
// constructing JGEN; stale receipts/other processes are not transferable.
pub fn build_lab_request(receipt:&LabReceipt, base_gen:&str, grammar:LabGrammar<'_>)
    ->Result<String,&'static str>{
    if base_gen.len()>MAX_LINE_BYTES{return Err("JGEN line size limit");}
    let base=base_gen.strip_suffix('\n').ok_or("GEN line missing terminator")?;
    if base.contains(['\r','\n']) {return Err("GEN line injection");}
    let mut f=base.split_ascii_whitespace();
    if f.next()!=Some("GEN"){return Err("expected GEN serializer output");}
    let mut next=||f.next().ok_or("missing GEN field");
    let req=next()?.parse::<u64>().map_err(|_|"invalid request id")?;
    let budget=next()?.parse::<u32>().map_err(|_|"invalid token budget")?;
    if req==0 || req>i64::MAX as u64 || budget==0 || budget>i32::MAX as u32{return Err("invalid request id or budget");}
    if next()? != "2" {return Err("JGEN requires exactly negotiated EOS");}
    let mut eos=[next()?.parse::<i32>().map_err(|_|"invalid EOS")?,next()?.parse::<i32>().map_err(|_|"invalid EOS")?];
    eos.sort_unstable();
    if eos!=receipt.eos{return Err("JGEN requires negotiated EOS");}
    let count=next()?.parse::<usize>().map_err(|_|"invalid prompt length")?;
    if count==0 || count>i32::MAX as usize{return Err("invalid prompt count");}
    for _ in 0..count {
        let id=next()?.parse::<usize>().map_err(|_|"invalid prompt id")?;
        if id>=receipt.width{return Err("prompt id outside negotiated vocabulary");}
    }
    if next()? != "0" {return Err("JGEN requires explicit serial drafter 0");}
    let mut seen=std::collections::HashSet::new();
    while let Some(opt)=f.next() {
        if !seen.insert(opt){return Err("duplicate JGEN option");}
        let mut field=||f.next().ok_or("missing sampler field");
        match opt {
            "SAMPLE"=>{
                let t=finite(field()?)?;
                let k=field()?.parse::<i32>().map_err(|_|"invalid top_k")?;
                let p=finite(field()?)?;
                let m=finite(field()?)?;
                field()?.parse::<u64>().map_err(|_|"invalid seed")?;
                if t<=0.0 || k<0 || !(0.0..=1.0).contains(&p) || !(0.0..=1.0).contains(&m) {
                    return Err("invalid JGEN sampler range");
                }
            }
            "SEEDED"=>{},
            "PENALTY"=>{finite(field()?)?;finite(field()?)?;},
            "REPEAT"=>{
                let n=field()?.parse::<i32>().map_err(|_|"invalid repeat window")?;
                let r=finite(field()?)?;
                if n < -1 || r<=0.0{return Err("invalid repeat penalty");}
            }
            _=>return Err("unsupported JGEN option (images, tools and other special modes disabled)"),
        }
    }
    let mut out=String::with_capacity(base.len()+64);
    out.push_str("JGEN");
    // Normalize separators rather than preserve unknown whitespace from wire.
    for field in base.split_ascii_whitespace().skip(1) {out.push(' ');out.push_str(field);}
    match grammar {
        LabGrammar::Object=>out.push_str(" JGRAMMAR OBJECT"),
        LabGrammar::Schema(text)=>{
            if text.is_empty()||text.len()>65536{return Err("schema byte size limit");}
            out.push_str(" JGRAMMAR SCHEMA ");
            const HEX:&[u8;16]=b"0123456789abcdef";
            for &b in text.as_bytes(){out.push(HEX[(b>>4)as usize]as char);out.push(HEX[(b&15)as usize]as char);}
        }
    }
    out.push('\n');
    if out.len()>MAX_LINE_BYTES{return Err("JGEN line size limit");}
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn receipt()->LabReceipt{LabReceipt::parse("JINFO LAB_V1 248320 248044 248046\n").unwrap()}
    #[test] fn negotiate_only_exact_lab_receipt(){
        assert_eq!(receipt().vocab_width(),248320);
        assert_eq!(receipt().eos_ids(),[248044,248046]);
        for bad in ["I 1 1 4096 1","I META {\"grammar\":true}","JINFO OFF",
            "JINFO LAB_V1 248320 248046 248044","JINFO LAB_V1 3 1 3","JINFO LAB_V1 0 1 2",
            "JINFO LAB_V1 3 1 1","JINFO LAB_V1 3 1 2\nJINFO OFF","LAB_V1 3 1 2"]{
            assert!(LabReceipt::parse(bad).is_err(),"{bad}");
        }
    }
    #[test] fn valid_serial_request_is_dedicated_verb(){
        let base="GEN 7 128 2 248044 248046 3 9 8 7 0 SAMPLE 0.7 20 0.95 0 42 SEEDED\n";
        let got=build_lab_request(&receipt(),base,LabGrammar::Object).unwrap();
        assert_eq!(got,"JGEN 7 128 2 248044 248046 3 9 8 7 0 SAMPLE 0.7 20 0.95 0 42 SEEDED JGRAMMAR OBJECT\n");
        let s=build_lab_request(&receipt(),base,LabGrammar::Schema("{\"type\":\"object\"}")).unwrap();
        assert!(s.ends_with(" JGRAMMAR SCHEMA 7b2274797065223a226f626a656374227d\n"));
    }
    #[test] fn reject_old_worker_fallback_and_incompatible_options(){
        let pre="GEN 7 128 2 248044 248046 1 9";
        for suffix in [""," 4"," 0 MROPE 1 1 2 2"," 0 VIMG 1"," 0 LOGPROBS"," 0 WHATEVER",
            " 0 SAMPLE NaN 20 0.95 0 42"," 0 SAMPLE 0.7 -1 0.95 0 42",
            " 0 SAMPLE 0.7 20 2 0 42"," 0 JGRAMMAR OBJECT"," 0\nGEN 9"," 0 0"]{
            assert!(build_lab_request(&receipt(),&format!("{pre}{suffix}\n"),LabGrammar::Object).is_err(),"{suffix}");
        }
        for bad in ["GEN 7 0 2 248044 248046 1 9 0\n","GEN 7 128 2 0 248046 1 9 0\n",
            "GEN 7 128 1 248046 1 9 0\n","GEN 7 128 2 248044 248046 1 248320 0\n"]{
            assert!(build_lab_request(&receipt(),bad,LabGrammar::Object).is_err(),"{bad}");
        }
        let base=format!("{pre} 0\n");
        assert!(build_lab_request(&receipt(),&base,LabGrammar::Schema("")).is_err());
        assert!(build_lab_request(&receipt(),&base,LabGrammar::Schema(&"x".repeat(65537))).is_err());
    }
}
