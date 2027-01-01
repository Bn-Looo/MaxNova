//! Private OV59 wire-v3 challenge/response. The actual controller generates
//! fresh request nonce + monotonic sequence and verifies EVERY frame before
//! releasing held tokens. No inference, GPU startup or public admission.
use anyhow::{bail,ensure,Context,Result};
#[derive(Debug,Clone,PartialEq,Eq)]
pub(super) struct Challenge{seq:u64,nonce:String}
pub(super) enum CorrelatedFrame{Token(u32),Done(String),Error(String)}
fn strict_decimal<T:std::str::FromStr>(s:&str)->Result<T>{
    ensure!(!s.is_empty()&&!(s.len()>1&&s.starts_with('0'))&&s.bytes().all(|b|b.is_ascii_digit()),"malformed ABI3 decimal");
    s.parse().map_err(|_|anyhow::anyhow!("ABI3 decimal overflow"))
}
fn nonce_ok(s:&str)->bool{s.len()==32&&s.bytes().all(|b|b.is_ascii_digit()||(b'a'..=b'f').contains(&b))&&s.bytes().any(|b|b!=b'0')}
impl Challenge{
    pub(super) fn fresh(seq:u64)->Result<Self>{
        let nonce=uuid::Uuid::new_v4().simple().to_string();
        ensure!(seq>0&&nonce_ok(&nonce),"invalid generated ABI3 challenge");
        Ok(Self{seq,nonce})
    }
    pub(super) fn command_prefix(&self,max_new:u32)->String{format!("GENV3 {} {} {max_new} 0",self.seq,self.nonce)}
    pub(super) fn parse_frame(&self,line:&str)->Result<CorrelatedFrame>{
        ensure!(!line.is_empty()&&line.len()<=16384&&line.bytes().all(|b|(32..=126).contains(&b)),"malformed ABI3 frame text");
        let mut parts=line.splitn(4,' ');
        let verb=parts.next().context("ABI3 verb missing")?;
        let seq=strict_decimal::<u64>(parts.next().context("ABI3 sequence missing")?)?;
        let nonce=parts.next().context("ABI3 nonce missing")?;
        ensure!(seq==self.seq&&nonce_ok(nonce)&&nonce==self.nonce,"uncorrelated ABI3 frame");
        let rest=parts.next().context("ABI3 payload missing")?;
        ensure!(!rest.is_empty(),"empty ABI3 payload");
        match verb{
            "TOKV3"=>{let id=strict_decimal::<u32>(rest)?;ensure!(id<248320,"ABI3 token outside model vocabulary");Ok(CorrelatedFrame::Token(id))},
            "DONEV3"=>{ensure!(rest.len()<=4096&&!rest.starts_with(' ')&&!rest.ends_with(' '),"malformed ABI3 terminal payload");Ok(CorrelatedFrame::Done(format!("DONE {rest}")))},
            "ERRV3"=>{ensure!(rest.len()<=256,"ABI3 refusal detail exceeds bound");Ok(CorrelatedFrame::Error(rest.to_owned()))},
            _=>bail!("unexpected ABI3 frame kind"),
        }
    }
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test]fn exact_dynamic_challenge_rejects_old_wrong_noncanonical_and_legacy_frames(){
        let a=Challenge::fresh(1).unwrap();let b=Challenge::fresh(2).unwrap();
        assert!(a.nonce!=b.nonce);
        let tok=format!("TOKV3 1 {} 42",a.nonce);assert!(matches!(a.parse_frame(&tok),Ok(CorrelatedFrame::Token(42))));
        assert!(b.parse_frame(&tok).is_err());
        for bad in [format!("TOKV3 01 {} 42",a.nonce),format!("TOKV3 1 {} 042",a.nonce),format!("TOKV3 1 {} 248320",a.nonce),
            format!("TOKV3 1 {} 4 2",a.nonce),format!("TOKV3 2 {} 42",a.nonce),format!("TOKV3 1 {} 42",b.nonce),
            format!("TOKV3 1 {} 42\n",a.nonce),"TOK 42".into(),format!("DONEV3 1 {} ",a.nonce)]{assert!(a.parse_frame(&bad).is_err(),"{bad}");}
        assert!(matches!(a.parse_frame(&format!("ERRV3 1 {} verified refusal",a.nonce)),Ok(CorrelatedFrame::Error(_))));
        match a.parse_frame(&format!("DONEV3 1 {} 1 2 3",a.nonce)).unwrap(){CorrelatedFrame::Done(s)=>assert_eq!(s,"DONE 1 2 3"),_=>panic!("wrong kind")}
    }
}
