//! Read-only comparison. Native official Qwen4 tiktoken is the reference;
//! GGUF/BASALT are separate carrier formats/compatibility algorithms. A
//! metadata mismatch or tokenization mismatch is evidence, not "passed by
//! roundtrip". No tensor weights, runtime process, GPU or service accessed.
use maxnova_tok::{parse_gguf_vocab,parse_basalt_vocab,ByteAlphabet,Tokenizer,VocabData};
use maxnova_tok::qwen4_native::{Qwen4Tokenizer,Segment,BASE,VOCAB,REVISION,RANK_SHA};
use serde_json::{json,Value};
use sha2::{Digest,Sha256};
use std::{collections::HashSet,fs::{self,OpenOptions},io::Write,path::PathBuf};
fn add_bytes(h:&mut Sha256,id:u32,b:&[u8]){h.update(id.to_le_bytes());h.update((b.len() as u32).to_le_bytes());h.update(b);}
fn hexhash(b:&[u8])->String{format!("{:x}",Sha256::digest(b))}
fn compare(native:&Qwen4Tokenizer,data:VocabData,cases:&Value,label:&str)->Value{
    let alphabet=ByteAlphabet::new();let architecture=data.architecture.clone();let pre=data.pre_tokenizer.clone();
    let declared=(data.bos_token_id,data.eos_token_id,data.pad_token_id);let token_types=data.token_types.len();let merge_rows=data.merges.len();let count=data.tokens.len();
    let mut base_ok=0usize;let mut reserved_ok=0usize;let mut noncanonical_base=0usize;let mut base_bad=vec![];let mut reserved_bad=vec![];let mut raw=Sha256::new();
    for (i,s) in data.tokens.iter().enumerate(){
        let b=if i<BASE{let b=alphabet.decode_str(s);if alphabet.encode_bytes(&b)!=*s{noncanonical_base+=1;}b}else{s.as_bytes().to_vec()};
        add_bytes(&mut raw,i as u32,&b);
        let expected=native.token_bytes(i as u32).ok();
        if expected==Some(b.as_slice()){if i<BASE{base_ok+=1}else{reserved_ok+=1}}
        else{let row=json!({"id":i,"compat_byte_sha256":hexhash(&b),"native_byte_sha256":expected.map(hexhash)});let list=if i<BASE{&mut base_bad}else{&mut reserved_bad};if list.len()<32{list.push(row);}}
    }
    let tok=Tokenizer::from_vocab_data(data);let exclude:HashSet<u32>=(0..tok.vocab_size() as u32).filter(|&i|tok.is_special_token(i)).collect();
    let mut ids_exact=[0u64;2];let mut rt_exact=[0u64;2];let mut failures=vec![];let mut n=0u64;
    for c in cases.as_array().unwrap(){let s=c["text"].as_str().unwrap();let results=[tok.encode_with_options(s,Some(&exclude)),tok.encode(s)];n+=1;
        for(i,mode)in [Segment::Literal,Segment::Protocol].into_iter().enumerate(){let actual=&results[i];let gold=native.encode(s,mode).unwrap();let rt=tok.decode_with_options(actual,false)==s;let equal=*actual==gold;if rt{rt_exact[i]+=1;}if equal{ids_exact[i]+=1;}
            if (!equal||!rt)&&failures.len()<64{failures.push(json!({"case":n-1,"mode":if i==0{"literal"}else{"protocol"},"text":s,"native_ids":gold,"compat_ids":actual,"roundtrip":rt}));}
        }
    }
    let missing_base=BASE.saturating_sub(count.min(BASE));let missing_reserved=VOCAB.saturating_sub(count.max(BASE).min(VOCAB));
    let stop=tok.verified_qwen_stop_ids().ok();
    // `token_bytes` is a streaming convenience that intentionally hides EOS;
    // compare raw table above, never mistake an EOS-dropped helper for raw ID.
    let eos_helper=tok.token_bytes(248046);let bos_helper=tok.token_bytes(248044);
    let strict=count==VOCAB&&base_ok==BASE&&reserved_ok==VOCAB-BASE&&noncanonical_base==0&&ids_exact==[n,n]&&rt_exact==[n,n]&&stop.as_deref()==Some(&[248044,248046]);
    json!({"carrier":label,"architecture":architecture,"pre_tokenizer":pre,"declared_bos_eos_pad":[declared.0,declared.1,declared.2],"resolved_stop_ids":stop,"vocab_count":count,"token_types_count":token_types,"merge_rows":merge_rows,"base_bytes_exact":base_ok,"base_expected":BASE,"missing_base_ids":missing_base,"noncanonical_base_surface":noncanonical_base,"reserved_bytes_exact":reserved_ok,"reserved_expected":VOCAB-BASE,"missing_reserved_ids":missing_reserved,"raw_carrier_digest":format!("{:x}",raw.finalize()),"base_difference_sample":base_bad,"reserved_difference_sample":reserved_bad,"native_literal_id_exact":ids_exact[0],"native_protocol_id_exact":ids_exact[1],"literal_roundtrip_exact":rt_exact[0],"protocol_roundtrip_exact":rt_exact[1],"encoding_cases":n,"first_case_differences":failures,"streaming_eos_helper_bytes":eos_helper.len(),"streaming_bos_helper_bytes":bos_helper.len(),"strict_native_parity":strict,"weights_executed":false})
}
fn native_and_cases()->(Qwen4Tokenizer,Value){let p=PathBuf::from(std::env::var_os("MAXNOVA_QWEN4_TOKENIZER_DIR").expect("official native rank metadata directory required"));let tok=Qwen4Tokenizer::load(&p).expect("pinned native metadata");let f=match std::env::var_os("MAXNOVA_QWEN4_ORACLE"){Some(p)=>fs::read(p).expect("explicit official oracle byte file"),None=>include_bytes!("fixtures/qwen4-native-oracle.json").to_vec()};assert_eq!(hexhash(&f),"be34529de63fe2ccfadb84c80c9bda8d31d06530dd0abef02ebb068355699692");let j:Value=serde_json::from_slice(&f).unwrap();assert_eq!(j["revision"],REVISION);assert_eq!(j["rank_sha256"],RANK_SHA);(tok,j)}
fn save(report:&Value,key:&str){let path=PathBuf::from(std::env::var_os(key).expect("explicit fresh report output path"));let mut f=OpenOptions::new().write(true).create_new(true).open(path).expect("fresh report, never overwrite user files");writeln!(f,"{}",serde_json::to_string_pretty(report).unwrap()).unwrap();}
#[test]
#[ignore="Explicit actual GGUF/Basalt metadata paths and official rank metadata required; no downloads or model inference"]
fn real_qwen4_compat_vs_native(){
    let (native,j)=native_and_cases();let mut rows=vec![];
    for (var,label,basalt)in [("MAXNOVA_COMPAT_GGUF","GGUF",false),("MAXNOVA_COMPAT_BASALT1","Basalt-1",true),("MAXNOVA_COMPAT_BASALT2","Basalt-2",true)]{
        if let Some(path)=std::env::var_os(var){let path=PathBuf::from(path);assert!(path.is_file(),"explicit model metadata source missing");let metadata=if basalt{parse_basalt_vocab(&path)}else{parse_gguf_vocab(&path)}.expect("real carrier metadata parse refused");rows.push(compare(&native,metadata,&j["cases"],label));}
    }
    assert!(!rows.is_empty(),"no real carrier inspected");let strict=rows.iter().all(|r|r["strict_native_parity"]==true);let report=json!({"scope":"actual user carrier tokenizer metadata only, no tensor reads/weights, independent native official reference","native_revision":REVISION,"native_rank_sha256":RANK_SHA,"all_carriers_strict_native":strict,"carriers":rows});save(&report,"MAXNOVA_QWEN4_COMPAT_REPORT");eprintln!("Native differential receipt saved; strict={strict}, differences retained");assert!(strict,"actual carrier compatibility differs from native tokenizer; see receipt (not hardware/model quality)");
}
#[test]
#[ignore="Explicit official compatibility JSON metadata source; CPU only, not a real GGUF/Basalt test"]
fn published_qwen4_compat_json_vs_native(){
    let(native,j)=native_and_cases();let path=PathBuf::from(std::env::var_os("MAXNOVA_QWEN4_PUBLISHED_COMPAT").expect("official compatibility JSON"));let b=fs::read(path).unwrap();assert_eq!(hexhash(&b),"acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e");let c:Value=serde_json::from_slice(&b).unwrap();let vocab=c["model"]["vocab"].as_object().unwrap();let added=c["added_tokens"].as_array().unwrap();let mut tokens=vec![String::new();BASE+added.len()];let mut types=vec![1;tokens.len()];for(s,v)in vocab{let id=v.as_u64().unwrap() as usize;assert!(tokens[id].is_empty());tokens[id]=s.clone()}for a in added{let id=a["id"].as_u64().unwrap() as usize;assert!(tokens[id].is_empty());tokens[id]=a["content"].as_str().unwrap().to_owned();types[id]=if a["special"]==true{3}else{6};}
    assert!(tokens.iter().all(|t|!t.is_empty()));let merges=c["model"]["merges"].as_array().unwrap().iter().map(|m|m.as_str().unwrap().to_owned()).collect();let data=VocabData{tokens,merges,token_types:types,bos_token_id:Some(248044),eos_token_id:Some(248046),pad_token_id:Some(248044),pre_tokenizer:Some("qwen4".into()),architecture:Some("official-compat-json-not-carrier".into()),..Default::default()};let r=compare(&native,data,&j["cases"],"Published compatibility JSON (not local carrier)");let strict=r["strict_native_parity"]==true;save(&r,"MAXNOVA_QWEN4_PUBLISHED_REPORT");assert!(strict,"publisher's compatibility JSON is not complete native tokenizer; see receipt");
}
