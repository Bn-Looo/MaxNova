//! Strict OV59-v6 private lab wire. No legacy MTE_READY or generic API support.
#[derive(Debug,Clone,PartialEq,Eq)]
pub struct DualReady {pub uuid:String,pub ctx:u32,pub split:u32,pub tail:u32,pub free_bytes:u64,pub allocated_bytes:u64}
#[derive(Debug,Clone,PartialEq,Eq)]
pub struct DualDone {pub forward_calls:u64,pub async_calls:u64,pub pos:u32,pub free_bytes:u64}
fn num<T:std::str::FromStr>(s:&str)->Result<T,String>{if s.is_empty()||!s.bytes().all(|b|b.is_ascii_digit()){return Err("bad unsigned receipt value".into());}s.parse().map_err(|_|"receipt value overflow".into())}
fn field<'a>(s:&'a str,key:&str)->Result<&'a str,String>{s.strip_prefix(key).ok_or_else(||format!("missing ordered receipt field {key}"))}
pub fn valid_uuid(s:&str)->bool{s.len()==40&&s.starts_with("GPU-")&&s.bytes().enumerate().skip(4).all(|(j,b)|if matches!(j,12|17|22|27){b==b'-'}else{b.is_ascii_digit()||(b'a'..=b'f').contains(&b)})&&s.as_bytes()[4..].iter().any(|&b|b!=b'0'&&b!=b'-')}
impl DualReady {
    pub fn parse(s:&str,uuid:&str,ctx:u32,reserve_mib:u32)->Result<Self,String>{Self::parse_wire(s,uuid,ctx,reserve_mib,"2")}
    pub fn parse_v3(s:&str,uuid:&str,ctx:u32,reserve_mib:u32)->Result<Self,String>{Self::parse_wire(s,uuid,ctx,reserve_mib,"3")}
    fn parse_wire(s:&str,uuid:&str,ctx:u32,reserve_mib:u32,version:&str)->Result<Self,String>{let p=s.split_ascii_whitespace().collect::<Vec<_>>();
        if p.len()!=9||p[..3]!=["MTE_READY","V6_DUAL",version]||!valid_uuid(uuid)||p[3]!=uuid||!(2048..=65536).contains(&ctx){return Err("wrong exact v6 dual startup receipt".into())}
        let r=Self{uuid:uuid.into(),ctx:num(p[4])?,split:num(p[5])?,tail:num(p[6])?,free_bytes:num(p[7])?,allocated_bytes:num(p[8])?};
        if r.ctx!=ctx||!(2..40).contains(&r.split)||r.tail!=40-r.split||r.free_bytes<u64::from(reserve_mib.max(1536))*1048576||r.allocated_bytes==0{return Err("dual startup readback refused".into())}Ok(r)
    }
}
impl DualDone {
    pub fn parse(s:&str,ready:&DualReady,prompt_len:usize,observed:u32,max_new:u32,last:u32,reserve_mib:u32)->Result<Self,String>{
        let p=s.split_ascii_whitespace().collect::<Vec<_>>();
        if p.len()!=15||p[0]!="DONE"||num::<u32>(p[1])?!=observed||observed==0||observed>max_new||last>=248320||observed<max_new&&!matches!(last,248044|248046)||p[4..8]!=["draft_prop=0","draft_acc=0","spec_rounds=0","mode=t1_greedy"] {return Err("not an exact completed greedy request".into())}
        for v in &p[2..4]{let x=v.parse::<f64>().map_err(|_|"bad timing".to_owned())?;if !x.is_finite()||x<0.{return Err("bad timing".into())}}
        let r=Self{forward_calls:num(field(p[8],"tail_forward=")?)?,async_calls:num(field(p[9],"tail_async=")?)?,pos:num(field(p[10],"tail_pos=")?)?,free_bytes:num(field(p[11],"free_bytes=")?)?};
        let pos=prompt_len.checked_add(observed as usize).and_then(|x|x.checked_sub(1)).ok_or("position overflow")?;
        if r.forward_calls<u64::from(observed)||r.async_calls>r.forward_calls||r.pos as usize!=pos||r.free_bytes<u64::from(reserve_mib.max(1536))*1048576||field(p[12],"uuid=")?!=ready.uuid||num::<u32>(field(p[13],"split=")?)?!=ready.split||num::<u32>(field(p[14],"tail=")?)?!=ready.tail{return Err("actual dual tail result not confirmed".into())}Ok(r)
    }
}
#[cfg(test)] mod tests {use super::*;const U:&str="GPU-475849f4-9851-e1a9-b8cf-e07ded4ab348";
fn ready()->DualReady{DualReady::parse(&format!("MTE_READY V6_DUAL 2 {U} 8192 29 11 2147483648 1073741824"),U,8192,1536).unwrap()}
fn done()->String{format!("DONE 2 20.00 10.00 draft_prop=0 draft_acc=0 spec_rounds=0 mode=t1_greedy tail_forward=3 tail_async=1 tail_pos=5 free_bytes=2147483648 uuid={U} split=29 tail=11")}
#[test]fn valid_ready_done(){assert_eq!(DualDone::parse(&done(),&ready(),4,2,2,123,1536).unwrap().forward_calls,3);}
#[test]fn reject_legacy_and_wrong_identity(){assert!(DualReady::parse("MTE_READY",U,8192,1536).is_err());for s in [format!("MTE_READY V6_DUAL 2 {U} 8192 40 0 2147483648 1"),format!("MTE_READY V6_DUAL 2 {U} 8192 29 11 1 1073741824"),format!("MTE_READY V6_DUAL 2 {U} 4096 29 11 2147483648 1")]{assert!(DualReady::parse(&s,U,8192,1536).is_err());}assert!(!valid_uuid("GPU-fake"));}
#[test]fn reject_missing_native_evidence(){let r=ready();for(a,b) in [("tail_forward=3","tail_forward=0"),("tail_async=1","tail_async=9"),("tail_pos=5","tail_pos=6"),("free_bytes=2147483648","free_bytes=1000"),("split=29","split=28"),("tail=11","tail=10"),("draft_acc=0","draft_acc=1"),("mode=t1_greedy","mode=mtp"),("20.00","nan"),("DONE 2","DONE 3"),(U,"GPU-00000000-0000-0000-0000-000000000000")]{assert!(DualDone::parse(&done().replace(a,b),&r,4,2,2,123,1536).is_err());}assert!(DualDone::parse(&done(),&r,4,2,3,123,1536).is_err());assert!(DualDone::parse(&done(),&r,4,2,2,248320,1536).is_err());assert!(DualDone::parse(&done(),&r,4,2,3,248044,1536).is_ok());}}
