//! Actual owned CPU subprocess and actual EngineManager dispatch; no model GPU.
use super::*;
use std::{fs,process::Command};
const U:&str="GPU-475849f4-9851-e1a9-b8cf-e07ded4ab348";
fn header()->Vec<u8>{fn s(o:&mut Vec<u8>,s:&str){o.extend((s.len() as u64).to_le_bytes());o.extend(s.as_bytes());}let mut o=b"GGUF".to_vec();o.extend(3u32.to_le_bytes());o.extend(0u64.to_le_bytes());o.extend(4u64.to_le_bytes());s(&mut o,"general.architecture");o.extend(8u32.to_le_bytes());s(&mut o,"qwen4exp");for(k,v)in[("block_count",40u32),("embedding_length",2048),("context_length",8192)]{s(&mut o,&format!("qwen4exp.{k}"));o.extend(4u32.to_le_bytes());o.extend(v.to_le_bytes());}o}
struct Temp(PathBuf);impl Temp{fn new()->Self{let d=std::env::temp_dir().join(format!("maxnova-dual-mgr-{}",uuid::Uuid::new_v4()));fs::create_dir(&d).unwrap();Self(d)}}impl Drop for Temp{fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}}
fn request(id:&str,marker:i32)->GenRequest {GenRequest{request_id:Some(id.into()),prompt_ids:vec![47,marker],max_tokens:2,enable_thinking:false,..Default::default()}}
fn fixture(temp:&Temp)->EngineManager{
 let m=EngineManager::new_at(temp.0.clone(),18199,Some(temp.0.join("profile.json")));
 let mut c=Command::new("/bin/sh");c.arg("-c").arg(format!("printf '%s\\n' $$ > '{}' ; echo 'MTE_READY V6_DUAL 2 {U} 8192 29 11 2147483648 1073741824'; while IFS= read -r q;do case \"$q\" in 'GEN 2 0 47 12') echo 'TOK 19'; echo 'TOK 8'; echo 'DONE 2 2.5 4.7 draft_prop=0 draft_acc=0 spec_rounds=0 mode=t1_greedy tail_forward=2 tail_async=0 tail_pos=3 free_bytes=2147483648 uuid={U} split=29 tail=11';; 'GEN 2 0 47 13') echo 'TOK 19'; read another;; *) exit 31;; esac;done",temp.0.join("pid").display()));
 let w=crate::dual_gguf_launch::StrictDualWorker::cpu_fixture(&temp.0,c,U);let mut p=m.active_profile();p.mode="dual_gguf".into();p.model_path=w.model.to_string_lossy().into_owned();p.igpu_max_ctx=w.max_ctx;
 {let mut rt=m.inner.runtime.lock();rt.epoch=1;rt.worker=Some(Arc::new(ActiveWorker::StrictDual(w)));rt.profile=Some(p);rt.phase="Ready";}
 *m.inner.active_mode.lock()="dual_gguf".into();m.inner.scheduler.set_max_concurrency(1);m
}
#[test] fn exact_force_dual_and_profile_normalization(){let t=Temp::new();let m=EngineManager::new_at(t.0.clone(),18199,Some(t.0.join("profile.json")));let mut p=m.active_profile();p.mode="dual_gguf".into();p.model_path="model.gguf".into();let v=m.save_profile_checked(&json!(p),ProfileSaveGuard::Matches(json!(m.active_profile())),false,false).unwrap().body;assert_eq!(v["profile"]["mode"],"dual_gguf");p.mode="auto".into();let v=m.save_profile_checked(&json!(p),ProfileSaveGuard::Matches(json!(m.active_profile())),false,false).unwrap().body;assert_eq!(v["profile"]["mode"],"auto");p.mode="malformed".into();assert!(m.save_profile_checked(&json!(p),ProfileSaveGuard::Matches(json!(m.active_profile())),false,false).is_err());assert_eq!(exact_launch_mode("auto","igpu","dual","m.gguf").unwrap(),"dual_gguf");assert!(exact_launch_mode("igpu","igpu","dual","m.gguf").is_err());assert_eq!(exact_launch_mode("auto","dual_gguf","auto","m.gguf").unwrap(),"dual_gguf");assert!(exact_launch_mode("dual_gguf","igpu","igpu","m.gguf").is_err());assert_eq!(exact_launch_mode("auto","igpu","auto","m.gguf").unwrap(),"auto");}
#[tokio::test(flavor="multi_thread",worker_threads=2)] async fn force_dual_hold_and_stale_profile_never_take_current_owned_worker(){let t=Temp::new();let m=fixture(&t);let fake=t.0.join("model.gguf");fs::write(&fake,header()).unwrap();let mut p=m.active_profile();p.mode="auto".into();p.dual_gguf="dual".into();p.model_path=fake.to_string_lossy().to_string();m.save_profile_checked(&json!(p),ProfileSaveGuard::Matches(json!(m.active_profile())),false,false).unwrap();let epoch=m.engine_generation();
 for mode in ["auto","igpu","dual_gguf"]{let e=m.start_service(Some(mode.into()),Some(p.model_path.clone())).await.unwrap_err().to_string();assert!(e.contains("双卡")||e.contains("HOLD"),"{e}");assert_eq!(m.engine_generation(),epoch);assert!(m.is_running());}
 assert!(m.start_service_for_profile(Some("igpu".into()),Some(p.model_path.clone()),Some("stale-profile".into()),false).await.is_err());assert_eq!(m.engine_generation(),epoch);assert!(m.is_running());m.try_stop_service().await.unwrap();}
#[tokio::test(flavor="multi_thread",worker_threads=3)] async fn actual_manager_strict_wire_one_shot_proof_retired_no_fallback(){
 let t=Temp::new();let m=fixture(&t);
 let before=m.build_status_json();assert_eq!(before["mode"],"dual_gguf");assert_eq!(before["native_dual_receipt"]["native_ready"],true);assert_eq!(before["native_dual_receipt"]["native_terminal_verified"],false);assert_eq!(before["native_dual_receipt"]["one_request_per_worker"],true);assert_eq!(before["capabilities"]["dual_gguf_supported"],false);
 let previous=m.inner.runtime.lock().worker.clone().unwrap();
 let mut r=m.generate_stream(request("good",12));assert!(matches!(r.recv().await,Some(GenEvent::Prefill{total:2,cached:Some(0)})));
 for want in [19,8]{assert!(matches!(r.recv().await,Some(GenEvent::TokenId{token_id,..}) if token_id==want));}
 assert!(matches!(r.recv().await,Some(GenEvent::Done{completion_tokens:2,finish_reason,..}) if finish_reason=="length"));
 let after=m.build_status_json();assert_eq!(after["capabilities"]["dual_gguf_supported"],false);assert!(!m.is_running());
 let ActiveWorker::StrictDual(old)=previous.as_ref() else{panic!("wrong fixture worker")};
 let terminal=old.status();assert_eq!(terminal["native_ready"],false);assert_eq!(terminal["native_terminal_verified"],false);
 assert_eq!(terminal["historical_terminal_verified"],true);assert_eq!(terminal["last_native_terminal"]["forward_calls"],2);
 // Completed ABI2 worker is no longer active/eligible. Production status
 // must not call the historical terminal a current native receipt.
 assert!(after["native_dual_receipt"].is_null());
 let mut next=m.generate_stream(request("new",12));assert!(matches!(next.recv().await,Some(GenEvent::Error{..})));
 let pid=fs::read_to_string(t.0.join("pid")).unwrap();assert!(!PathBuf::from(format!("/proc/{}",pid.trim())).exists());
 m.try_stop_service().await.unwrap();assert_eq!(m.inner.history.lock().len(),1);
}
#[tokio::test(flavor="multi_thread",worker_threads=3)] async fn actual_manager_strict_stalled_independent_child_queue_scoped_cancel_no_fallback(){
 let t=Temp::new();let m=fixture(&t);
 let mut slow=m.generate_stream(request("active-stall",13));tokio::time::timeout(Duration::from_secs(2),async{while m.inner.scheduler.status().active_count!=1{tokio::time::sleep(Duration::from_millis(5)).await;}}).await.unwrap();
 let mut queued=m.generate_stream(request("queued",12));assert!(m.cancel_request("queued"));assert!(matches!(tokio::time::timeout(Duration::from_secs(2),queued.recv()).await.unwrap(),Some(GenEvent::Error{..})));
 assert!(m.is_running());assert!(tokio::time::timeout(Duration::from_millis(100),slow.recv()).await.is_err());assert!(m.cancel_request("active-stall"));
 assert!(matches!(tokio::time::timeout(Duration::from_secs(3),slow.recv()).await.unwrap(),Some(GenEvent::Error{..})));assert!(!m.is_running());
 let mut next=m.generate_stream(request("new",12));assert!(matches!(next.recv().await,Some(GenEvent::Error{..})));m.try_stop_service().await.unwrap();
 let pid=fs::read_to_string(t.0.join("pid")).unwrap();assert!(!PathBuf::from(format!("/proc/{}",pid.trim())).exists());assert_eq!(m.inner.history.lock().len(),0);
}
