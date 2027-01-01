//! The actual EngineManager and Axum router, not a mock backend. No GPU or child worker.
use axum::{body::{Body,to_bytes},http::Request};
use maxnova_core::EngineManager;
use maxnova_server::{build_router_with_port,EngineManagerBackend};
use serde_json::{json,Value};
use std::{path::PathBuf,sync::Arc};
use tower::ServiceExt;

struct Temp(PathBuf);
impl Drop for Temp {fn drop(&mut self){let _=std::fs::remove_dir_all(&self.0);}}
async fn request(router:&axum::Router, method:&str,path:&str,body:Value)->(u16,Value){
    let b=if method=="GET"{Body::empty()}else{Body::from(body.to_string())};
    let req=Request::builder().method(method).uri(path).header("host","127.0.0.1:18198").header("content-type","application/json").body(b).unwrap();
    let res=router.clone().oneshot(req).await.unwrap();let status=res.status().as_u16();
    let bytes=to_bytes(res.into_body(),1<<20).await.unwrap();
    (status,serde_json::from_slice(&bytes).unwrap_or_else(|_|json!({"raw":String::from_utf8_lossy(&bytes)})))
}
#[tokio::test]
async fn preview_rejects_real_native_operations_and_lan_without_touching_selected_cache(){
    let temp=Temp(std::env::temp_dir().join(format!("maxnova-preview-test-{}",uuid::Uuid::new_v4())));
    std::fs::create_dir_all(&temp.0).unwrap();
    let cache=temp.0.join("other-model-cache");std::fs::create_dir_all(&cache).unwrap();
    let sentinel=cache.join("must-not-touch.gguf");std::fs::write(&sentinel,b"unrelated sentinel bytes").unwrap();
    let fake_exe=temp.0.join("candidate.exe");std::fs::write(&fake_exe,b"isolated synthetic executable path; never launched").unwrap();
    let owner=maxnova_core::config::PreviewStoreOwner::establish(&fake_exe).unwrap();
    let mgr=Arc::new(EngineManager::new_control_plane(temp.0.clone(),18198,owner));
    let router=build_router_with_port(Arc::new(EngineManagerBackend::new(mgr.clone())),temp.0.clone(),18198,None);
    assert!(mgr.control_plane_only());assert!(mgr.scan_models().is_empty());
    let (_,before)=request(&router,"GET","/api/profiles",json!(null)).await;
    let id=before["active_profile_id"].as_str().unwrap();let mut prof=before["profiles"].as_array().unwrap().iter().find(|p|p["id"]==id).unwrap().clone();
    let expected=prof.clone();prof["model_path"]=json!(sentinel.to_string_lossy());prof["kv_cache_dir"]=json!(cache.to_string_lossy());
    let (status,saved)=request(&router,"POST","/api/profiles/save",json!({"profile":prof,"expected_profile":expected,"activate":true,"apply_reload":true})).await;
    assert_eq!(status,200,"{saved}");assert_eq!(saved["reload_state"],"blocked_control_plane_only");assert!(saved["operation_id"].is_null());
    let (status,state)=request(&router,"GET","/api/status",json!(null)).await;assert_eq!(status,200);assert_eq!(state["control_plane_only"],true);assert_eq!(state["native_workers_enabled"],false);
    let before_epoch=mgr.engine_generation();
    for (path,body) in [
        ("/api/service/start",json!({"profile_id":"not-a-profile"})),
        ("/api/service/start",json!({"wait":true})),
        ("/api/load",json!({"model":sentinel.to_string_lossy()})),
        ("/api/mode",json!({"mode":"dual_gguf"})),
        ("/api/kv-cache/clear",json!({"scope":"all","expected_profile_id":id})),
        ("/api/kv-cache/evict",json!({"quota_mib":0,"expected_profile_id":id})),
        ("/api/kv-cache/expand",json!({"mib":2048,"expected_profile_id":id})),
        ("/api/lan/enable",json!({"address":"192.168.1.99","port":18199})),
        ("/v1/chat/completions",json!({"model":"MaxNova","messages":[{"role":"user","content":"test"}],"max_tokens":1})),
    ] { let (status,data)=request(&router,"POST",path,body).await;assert!((400..600).contains(&status),"{path} {status} {data}"); }
    let (_,lan)=request(&router,"GET","/api/lan/status",json!(null)).await;assert_eq!(lan["enabled"],false);
    let (_,after)=request(&router,"GET","/api/profiles",json!(null)).await;assert_eq!(after["active_profile_id"],id);assert!(after["model_contexts"][sentinel.to_string_lossy().as_ref()].is_null());
    assert_eq!(mgr.engine_generation(),before_epoch);assert!(!mgr.is_running());assert_eq!(std::fs::read(&sentinel).unwrap(),b"unrelated sentinel bytes");
    let (_,stop)=request(&router,"POST","/api/service/stop",json!({})).await;assert_eq!(stop["ok"],true);
}

#[tokio::test]
async fn profile_bound_config_envelope_and_preview_reload_receipts(){
    let temp=Temp(std::env::temp_dir().join(format!("maxnova-config-test-{}",uuid::Uuid::new_v4())));std::fs::create_dir(&temp.0).unwrap();
    let exe=temp.0.join("candidate.exe");std::fs::write(&exe,b"never launch fixture").unwrap();let owner=maxnova_core::config::PreviewStoreOwner::establish(&exe).unwrap();
    let mgr=Arc::new(EngineManager::new_control_plane(temp.0.clone(),18198,owner));let router=build_router_with_port(Arc::new(EngineManagerBackend::new(mgr.clone())),temp.0.clone(),18198,None);
    let (_,before)=request(&router,"GET","/api/config",json!(null)).await;let id=before["active_profile_id"].as_str().unwrap();
    let (st,ack)=request(&router,"POST","/api/config",json!({"expected_profile_id":id,"igpu_max_ctx":8192,"apply_reload":true})).await;assert_eq!(st,200,"{ack}");assert_eq!(ack["active_profile_id"],id);assert_eq!(ack["saved"],true);assert_eq!(ack["config"]["igpu_max_ctx"],8192);assert_eq!(ack["reload_state"],"blocked_control_plane_only");assert!(ack["operation_id"].is_null());assert_eq!(ack["reloaded"],false);
    let (st,_)=request(&router,"POST","/api/config",json!({"expected_profile_id":"wrong","igpu_max_ctx":4096,"apply_reload":false})).await;assert_eq!(st,409);
    let (st,_)=request(&router,"POST","/api/config",json!({"expected_profile_id":id,"igpu_max_ctx":4096,"apply_reload":"true"})).await;assert_eq!(st,400);
    let (_,after)=request(&router,"GET","/api/config",json!(null)).await;assert_eq!(after["active_profile_id"],id);assert_eq!(after["config"]["igpu_max_ctx"],8192);assert!(!mgr.is_running());
}

#[tokio::test]
async fn actual_preview_model_selection_never_saves_unregistered_path_or_starts(){let t=Temp(std::env::temp_dir().join(format!("maxnova-selection-preview-{}",uuid::Uuid::new_v4())));std::fs::create_dir(&t.0).unwrap();let exe=t.0.join("candidate.exe");std::fs::write(&exe,b"isolated never execute").unwrap();let owner=maxnova_core::config::PreviewStoreOwner::establish(&exe).unwrap();let mgr=Arc::new(EngineManager::new_control_plane(t.0.clone(),18198,owner));let app=build_router_with_port(Arc::new(EngineManagerBackend::new(mgr.clone())),t.0.clone(),18198,None);let(_,before)=request(&app,"GET","/api/profiles",json!(null)).await;let id=before["active_profile_id"].as_str().unwrap();let epoch=mgr.engine_generation();for apply in [true,false]{let(st,body)=request(&app,"POST","/api/load",json!({"model_path":t.0.join("unregistered.gguf"),"mode":"igpu","expected_profile_id":id,"apply_reload":apply,"wait":false})).await;assert_eq!(st,503,"{body}");assert!(body.get("operation_id").is_none());}let(_,after)=request(&app,"GET","/api/profiles",json!(null)).await;assert_eq!(before["profiles"],after["profiles"]);assert_eq!(mgr.engine_generation(),epoch);assert!(!mgr.is_running());}


#[tokio::test(flavor="multi_thread",worker_threads=4)]
async fn actual_profile_cas_race_guarded_creation_and_truthful_saved_running_modes(){
 let t=Temp(std::env::temp_dir().join(format!("maxnova-profile-cas-{}",uuid::Uuid::new_v4())));std::fs::create_dir(&t.0).unwrap();let exe=t.0.join("candidate.exe");std::fs::write(&exe,b"fixture never executed").unwrap();let owner=maxnova_core::config::PreviewStoreOwner::establish(&exe).unwrap();let cfg=owner.config_path();let mgr=Arc::new(EngineManager::new_control_plane(t.0.clone(),18198,owner));let app=build_router_with_port(Arc::new(EngineManagerBackend::new(mgr.clone())),t.0.clone(),18198,None);
 let (_,before)=request(&app,"GET","/api/profiles",Value::Null).await;assert_eq!(before["profile_save_cas_supported"],true);assert!(before["running_mode"].is_null());let id=before["active_profile_id"].as_str().unwrap().to_string();let p=before["profiles"].as_array().unwrap().iter().find(|p|p["id"]==id).unwrap().clone();let mut a=p.clone();a["name"]=json!("CAS one");a["mode"]=json!("igpu");let mut b=p.clone();b["name"]=json!("CAS two");b["mode"]=json!("igpu");let start=Arc::new(tokio::sync::Barrier::new(3));let tasks=[a,b].into_iter().map(|profile|{let app=app.clone();let start=start.clone();let p=p.clone();tokio::spawn(async move{start.wait().await;request(&app,"POST","/api/profiles/save",json!({"profile":profile,"expected_profile":p,"activate":true,"apply_reload":true})).await})}).collect::<Vec<_>>();start.wait().await;let mut results=vec![];for task in tasks{results.push(task.await.unwrap());}assert_eq!(results.iter().filter(|(s,_)|*s==200).count(),1,"{results:?}");assert_eq!(results.iter().filter(|(s,_)|*s==409).count(),1,"{results:?}");let win=results.iter().find(|(s,_)|*s==200).unwrap().1.clone();assert_eq!(win["saved"],true);assert_eq!(win["compare_and_swap"],true);assert_eq!(win["active_profile_id"],id);assert_eq!(win["configured_mode"],"igpu");assert!(win["running_mode"].is_null());assert_eq!(win["reload_state"],"blocked_control_plane_only");assert!(win["operation_id"].is_null());let persisted:Value=serde_json::from_slice(&std::fs::read(&cfg).unwrap()).unwrap();assert_eq!(persisted["profiles"].as_array().unwrap().iter().find(|p|p["id"]==id).unwrap(),&win["profile"]);
 let (_,read)=request(&app,"GET","/api/profiles",Value::Null).await;assert_eq!(read["mode"],"igpu");assert_eq!(read["configured_mode"],"igpu");assert!(read["running_mode"].is_null());let first=win["profile"].clone();let mut stale=first.clone();stale["name"]=json!("stale draft");assert_eq!(request(&app,"POST","/api/config",json!({"expected_profile_id":id,"igpu_prefill_chunk":1024})).await.0,200);let bytes=std::fs::read(&cfg).unwrap();assert_eq!(request(&app,"POST","/api/profiles/save",json!({"profile":stale,"expected_profile":first,"activate":true})).await.0,409);assert_eq!(request(&app,"POST","/api/profiles/save",json!({"profile":stale,"activate":true})).await.0,428);assert_eq!(std::fs::read(&cfg).unwrap(),bytes);
 let current=json!(mgr.active_profile());let (st,idem)=request(&app,"POST","/api/profiles/save",current.clone()).await;assert_eq!(st,200,"{idem}");assert_eq!(idem["legacy_guard"],"idempotent");assert_eq!(idem["compare_and_swap"],false);let mut next=current.clone();next["id"]=json!("guarded-create");assert_eq!(request(&app,"POST","/api/profiles/save",json!({"profile":next})).await.0,428);let (st,new)=request(&app,"POST","/api/profiles/save",json!({"profile":next,"expected_absent":true,"activate":true})).await;assert_eq!(st,200,"{new}");assert_eq!(new["active_profile_id"],"guarded-create");assert_eq!(request(&app,"POST","/api/profiles/save",json!({"profile":next,"expected_absent":true})).await.0,409);assert_eq!(request(&app,"POST","/api/profiles/delete",json!({"id":"guarded-create"})).await.0,200);assert_eq!(request(&app,"POST","/api/profiles/save",json!({"profile":next,"expected_profile":new["profile"]})).await.0,409);assert_eq!(request(&app,"POST","/api/profiles/save",json!({"profile":next})).await.0,428);
 let current=json!(mgr.active_profile());let mut partial=current.clone();partial["sampling_defaults"].as_object_mut().unwrap().remove("top_p");assert_eq!(request(&app,"POST","/api/profiles/save",json!({"profile":current,"expected_profile":partial})).await.0,400);assert_eq!(request(&app,"POST","/api/profiles/save",json!({"profile":current,"expected_profile":current,"expected_absent":true})).await.0,400);
 let duplicate=format!("{{\"profile\":{},\"expected_profile\":{},\"expected_profile\":{}}}",current,current,current);let req=Request::builder().method("POST").uri("/api/profiles/save").header("host","127.0.0.1:18198").header("content-type","application/json").body(Body::from(duplicate)).unwrap();assert_eq!(app.clone().oneshot(req).await.unwrap().status(),400);let (_,final_read)=request(&app,"GET","/api/profiles",Value::Null).await;assert!(final_read["running_mode"].is_null());assert!(final_read["profiles"].as_array().unwrap().iter().all(|p|p["id"]!="guarded-create"));assert!(!mgr.is_running());drop(app);drop(mgr);
 let owner=maxnova_core::config::PreviewStoreOwner::establish(&exe).unwrap();let rebooted=EngineManager::new_control_plane(t.0.clone(),18198,owner);assert_eq!(json!(rebooted.active_profile()),current);assert_eq!(rebooted.get_profiles_json()["configured_mode"],current["mode"]);assert!(rebooted.get_profiles_json()["running_mode"].is_null());
}
