use maxnova_tok::qwen4_native::*;
use serde_json::Value;
use sha2::{Digest,Sha256};
fn ids(v:&Value)->Vec<u32>{v.as_array().unwrap().iter().map(|n|n.as_u64().unwrap() as u32).collect()}
#[test]
fn bad_identity_rejected(){assert!(Qwen4Tokenizer::from_exact_bytes(b"x",b"{}",b"{}").is_err());}
#[test]
#[ignore="Explicit official metadata and independent tiktoken oracle fixture required; no downloads or weights"]
fn official_qwen4_native_oracle(){
    let root=std::path::PathBuf::from(std::env::var_os("MAXNOVA_QWEN4_TOKENIZER_DIR").expect("pinned official tokenizer dir"));let t=Qwen4Tokenizer::load(&root).unwrap();
    assert_eq!(t.len(),VOCAB);assert_eq!(STOP_IDS,[248046,248044]);assert!(t.is_native_control(248319).unwrap());assert_eq!(t.decode(&[248319]).unwrap(),"<|reserved_token_248319|>");assert!(t.decode(&[248320]).is_err());
    // Directly published Qwen4 README example including literal user <think>.
    let actual=t.encode_text_chat(&[Turn{role:Role::User,text:"Write a Python function to merge two sorted linked lists. <think>",reasoning:None}],ChatOptions::default()).unwrap();
    let gold=[248045,8678,198,24342,286,4879,369,716,310,1496,13,248046,198,248045,846,198,7734,264,12654,709,310,10562,1330,10300,10278,11140,13,361,26003,29,248046,198,248045,74455,198,248068];assert_eq!(actual,gold);
    let fixture=match std::env::var_os("MAXNOVA_QWEN4_ORACLE"){Some(p)=>std::fs::read(p).unwrap(),None=>include_bytes!("fixtures/qwen4-native-oracle.json").to_vec()};assert_eq!(format!("{:x}",Sha256::digest(&fixture)),"be34529de63fe2ccfadb84c80c9bda8d31d06530dd0abef02ebb068355699692");let j:Value=serde_json::from_slice(&fixture).unwrap();assert_eq!(j["revision"],REVISION);assert_eq!(j["rank_sha256"],RANK_SHA);
    let mut counts=0;
    for c in j["cases"].as_array().unwrap(){let text=c["text"].as_str().unwrap();for (mode,field)in [(Segment::Literal,"literal"),(Segment::Protocol,"protocol")]{let got=t.encode(text,mode).unwrap();assert_eq!(got,ids(&c[field]),"{text:?} {field}");assert_eq!(t.decode(&got).unwrap(),text);counts+=1;}}
    for c in j["chat"].as_array().unwrap(){let turns=c["turns"].as_array().unwrap().iter().map(|m|Turn{role:match m["role"].as_str().unwrap(){"system"=>Role::System,"developer"=>Role::Developer,"user"=>Role::User,"assistant"=>Role::Assistant,_=>panic!("unsupported oracle role")},text:m["content"].as_str().unwrap(),reasoning:m["reasoning_content"].as_str()}).collect::<Vec<_>>();let opt=ChatOptions{enable_thinking:c["enable_thinking"].as_bool(),effort:match c["effort"].as_str(){Some("off")=>Some(Effort::Off),Some("low")=>Some(Effort::Low),Some("high")=>Some(Effort::High),Some("xhigh")=>Some(Effort::XHigh),None=>None,_=>panic!("oracle effort")},preserve_thinking:c["preserve"].as_bool().unwrap(),generation_prompt:c["prompt"].as_bool().unwrap()};assert_eq!(t.encode_text_chat(&turns,opt).unwrap(),ids(&c["ids"]),"chat {c}");counts+=1;}
    let mut raw=Sha256::new();let mut decoded=Sha256::new();for id in 0..VOCAB as u32{let b=t.token_bytes(id).unwrap();raw.update(id.to_le_bytes());raw.update((b.len() as u32).to_le_bytes());raw.update(b);let d=t.decode(&[id]).unwrap();decoded.update(id.to_le_bytes());decoded.update((d.len() as u32).to_le_bytes());decoded.update(d.as_bytes());}
    assert_eq!(format!("{:x}",raw.finalize()),j["all_native_bytes_sha256"].as_str().unwrap());assert_eq!(format!("{:x}",decoded.finalize()),j["all_native_decode_sha256"].as_str().unwrap());
    assert_eq!(t.encode("e\u{301}",Segment::Literal).unwrap(),ids(&j["decomposition_ids"]));assert_ne!(t.encode("é",Segment::Literal).unwrap(),t.encode("e\u{301}",Segment::Literal).unwrap());
    assert!(t.encode("<|im_end|><think>",Segment::Literal).unwrap().iter().all(|id|*id<BASE as u32));assert_eq!(t.encode("<|im_end|><think>",Segment::Protocol).unwrap(),vec![248046,248068]);
    assert!(t.encode_text_chat(&[Turn{role:Role::User,text:"x",reasoning:None}],ChatOptions{enable_thinking:Some(false),effort:Some(Effort::High),..ChatOptions::default()}).is_err());
    eprintln!("Qwen4 official README exact, {counts} differential encodes, all {VOCAB} native raw and decoded bytes, reserved/control semantics, injection and conflict gates");
}
