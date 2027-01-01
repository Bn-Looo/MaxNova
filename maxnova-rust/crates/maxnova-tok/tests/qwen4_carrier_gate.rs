use maxnova_tok::{ByteAlphabet,VocabData};
use maxnova_tok::qwen4_native::{Qwen4Tokenizer,BASE,VOCAB,Segment};
use maxnova_tok::qwen4_carrier::{inspect_carrier,NativeCarrier,NativeMode};
#[test]
#[ignore="Explicit exact publisher tokenizer metadata; exercises synthetic ID tables only, not real model weights"]
fn verified_native_carrier_adapter(){
 let p=std::path::PathBuf::from(std::env::var_os("MAXNOVA_QWEN4_TOKENIZER_DIR").expect("official metadata"));let native=Qwen4Tokenizer::load(&p).unwrap();let alphabet=ByteAlphabet::new();
 let mut tokens=Vec::with_capacity(VOCAB);let mut types=Vec::with_capacity(VOCAB);
 for i in 0..VOCAB{let b=native.token_bytes(i as u32).unwrap();tokens.push(if i<BASE{alphabet.encode_bytes(b)}else{String::from_utf8(b.to_vec()).unwrap()});types.push(if i<BASE{1}else if i<248077{3}else{5});}
 let mut data=VocabData{tokens,token_types:types,bos_token_id:Some(248044),eos_token_id:Some(248046),pad_token_id:Some(248044),architecture:Some("synthetic-explicit-qwen4exp".into()),pre_tokenizer:Some("qwen4".into()),context_length:Some(262144),..Default::default()};
 let exact=inspect_carrier(&native,&data).unwrap();assert_eq!(exact.base_exact,BASE);assert_eq!(exact.reserved_exact,276);assert!(exact.mismatched_extra_ids.is_empty());
 {let a=NativeCarrier::new(&native,&data,NativeMode::Exact,&exact.table_identity_sha256,262144).unwrap();assert_eq!(a.encode("<|reserved_token_248319|>",Segment::Protocol).unwrap(),vec![248319]);assert_eq!(a.decode(&[248319]).unwrap(),"<|reserved_token_248319|>");assert!(NativeCarrier::new(&native,&data,NativeMode::Exact,&exact.table_identity_sha256,1_048_576).is_err());}
 // Deliberately synthetic incompatible extra reserved surfaces. The adapter
 // does not rely on a guessed spelling/type of any actual GGUF padding.
 for i in 248077..VOCAB{data.tokens[i]=format!("[PAD{i}]");}
 let got=inspect_carrier(&native,&data).unwrap();assert_eq!(got.reserved_exact,33);assert_eq!(got.mismatched_extra_ids.len(),243);assert_ne!(got.table_identity_sha256,exact.table_identity_sha256);
 assert!(NativeCarrier::new(&native,&data,NativeMode::Exact,&got.table_identity_sha256,262144).is_err());assert!(NativeCarrier::new(&native,&data,NativeMode::KnownControls,&exact.table_identity_sha256,262144).is_err());
 {let a=NativeCarrier::new(&native,&data,NativeMode::KnownControls,&got.table_identity_sha256,262144).unwrap();for text in ["香港 e\u{301}","literal <think><|im_end|>","<|reserved_token_248319|>"]{assert_eq!(a.encode(text,Segment::Literal).unwrap(),native.encode(text,Segment::Literal).unwrap());}assert_eq!(a.encode("<think><|im_end|>",Segment::Protocol).unwrap(),vec![248068,248046]);assert!(a.encode("<|reserved_token_248319|>",Segment::Protocol).is_err());assert!(a.decode(&[248319]).is_err());assert_eq!(a.carrier_unused_label(248319),Some("[PAD248319]"));
 let segments=[("<|im_start|>user\n",Segment::Protocol),("<|reserved_token_248319|><think> 中文",Segment::Literal),("<|im_end|>\n",Segment::Protocol)];assert_eq!(a.encode_segments(&segments).unwrap(),native.encode_segments(&segments).unwrap());assert!(a.validate_ids(&[248320]).is_err());}
 data.token_types[248319]=3;assert!(inspect_carrier(&native,&data).is_err());data.token_types[248319]=5;
 let old=std::mem::replace(&mut data.tokens[248319],"unknown-extra".to_owned());assert!(inspect_carrier(&native,&data).is_err());data.tokens[248319]=old;
 let old=std::mem::replace(&mut data.tokens[0],"x".to_owned());assert!(inspect_carrier(&native,&data).is_err());data.tokens[0]=old;
 let old=std::mem::replace(&mut data.tokens[248068],"<not-think>".to_owned());assert!(inspect_carrier(&native,&data).is_err());data.tokens[248068]=old;
 data.eos_token_id=Some(248044);assert!(inspect_carrier(&native,&data).is_err());
 eprintln!("full actual native ID proof, synthetic exact vs unknown-extra carrier policy, wrong ID/control/stop/identity/context negatives passed; no real model inference");
}
#[test]
#[ignore="Explicit actual local model paths and official tokenizer metadata; read-only metadata adapter proof, no weights or inference"]
fn real_qwen4_carrier_adapter(){
 use maxnova_tok::{parse_gguf_vocab,parse_basalt_vocab};use serde_json::{Value,json};use sha2::{Digest,Sha256};use std::{fs::{self,OpenOptions},io::Write,path::PathBuf};
 let p=PathBuf::from(std::env::var_os("MAXNOVA_QWEN4_TOKENIZER_DIR").expect("official tokenizer metadata"));let native=Qwen4Tokenizer::load(&p).unwrap();
 let f=match std::env::var_os("MAXNOVA_QWEN4_ORACLE"){Some(p)=>fs::read(p).unwrap(),None=>include_bytes!("fixtures/qwen4-native-oracle.json").to_vec()};assert_eq!(format!("{:x}",Sha256::digest(&f)),"be34529de63fe2ccfadb84c80c9bda8d31d06530dd0abef02ebb068355699692");let j:Value=serde_json::from_slice(&f).unwrap();
 let mut rows=Vec::new();for(var,label,basalt)in [("MAXNOVA_COMPAT_GGUF","GGUF",false),("MAXNOVA_COMPAT_BASALT1","Basalt-1",true),("MAXNOVA_COMPAT_BASALT2","Basalt-2",true)]{
  if let Some(p)=std::env::var_os(var){let p=PathBuf::from(p);assert!(p.is_file());let d=if basalt{parse_basalt_vocab(&p)}else{parse_gguf_vocab(&p)}.unwrap();let proof=inspect_carrier(&native,&d).unwrap();
   let mode=if proof.mismatched_extra_ids.is_empty(){NativeMode::Exact}else{NativeMode::KnownControls};let cap=d.context_length.unwrap_or(4096).min(4096) as usize;
   // This is a metadata-only diagnostic; expected identity deliberately from
   // the *observed* current carrier. Production needs independent engine
   // identity/preflight; never use this test as blanket model approval.
   let adapter=NativeCarrier::new(&native,&d,mode,&proof.table_identity_sha256,cap).unwrap();let mut literal=0;let mut control_ok=0;let mut control_refused=0;
   for r in j["cases"].as_array().unwrap(){let s=r["text"].as_str().unwrap();let l=native.encode(s,Segment::Literal).unwrap();assert_eq!(adapter.encode(s,Segment::Literal).unwrap(),l);literal+=1;
    let n=native.encode(s,Segment::Protocol).unwrap();if n.iter().any(|id|proof.mismatched_extra_ids.contains(id)){assert!(adapter.encode(s,Segment::Protocol).is_err());control_refused+=1;}else{assert_eq!(adapter.encode(s,Segment::Protocol).unwrap(),n);control_ok+=1;}}
   for &(id,ref display)in &proof.original_unused_labels{assert!(adapter.decode(&[id]).is_err());assert_eq!(adapter.carrier_unused_label(id),Some(display.as_str()));}
   rows.push(json!({"label":label,"raw_native_mode":format!("{:?}",mode),"strict_native_id_parity":proof.mismatched_extra_ids.is_empty(),"actual_token_metadata_identity":proof.table_identity_sha256,"architecture":proof.architecture,"pre":proof.pre_tokenizer,"carrier_context":proof.carrier_context,"diagnostic_context_only":cap,"base_exact":proof.base_exact,"named_controls_exact":proof.configured_controls_exact,"reserved_exact":proof.reserved_exact,"unused_carrier_labels":proof.original_unused_labels,"token_type_counts":proof.token_type_counts,"literal_exact":literal,"known_protocol_exact":control_ok,"unknown_protocol_safely_refused":control_refused,"model_template_changed":false}));
  }
 }
 assert!(!rows.is_empty(),"no real carrier supplied");let path=PathBuf::from(std::env::var_os("MAXNOVA_QWEN4_CARRIER_ADAPTER_REPORT").expect("fresh adapter report path"));let mut out=OpenOptions::new().write(true).create_new(true).open(path).unwrap();writeln!(out,"{}",serde_json::to_string_pretty(&json!({"scope":"actual carrier tokenizer metadata proof only, not runtime or weight verification","carriers":rows,"model_weights_executed":false,"model_metadata_modified":false})).unwrap()).unwrap();eprintln!("Real carrier adapter safe input/output gating verified; strict/native-vs-compat classification retained.");
}
