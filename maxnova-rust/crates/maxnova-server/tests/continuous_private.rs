//! HTTP-local routing and actual control-plane HOLD; positive contract uses
//! a CPU-only explicitly attached substitute, never a native model or GPU.
use axum::{body::{Body,to_bytes},http::{Request,StatusCode}};
use maxnova_core::{EngineManager,GenEvent,Timings,worker_igpu::BatchPhase};
use maxnova_server::{BackendError,BoxFuture,CoreBackend,GenerateHandle,GenerateRequest,EngineManagerBackend,build_router_with_port,continuous_routes::{PrivateContinuousBackend,StartRequest,GenerateBody,ControlBody,Control,StreamHandle}};
use std::{path::PathBuf,sync::{Arc,atomic::{AtomicBool,Ordering}},collections::HashMap};
use parking_lot::Mutex;
use serde_json::{Value,json};
use tokio::sync::mpsc;
use tower::ServiceExt;
const BASE:&str="/api/private/continuous/";
struct Temp(PathBuf);impl Drop for Temp{fn drop(&mut self){let _=std::fs::remove_dir_all(&self.0);}}
struct CpuBackend{running:AtomicBool,requests:Mutex<HashMap<String,(BatchPhase,mpsc::Sender<GenEvent>)>>}
impl CpuBackend{fn new()->Self{Self{running:AtomicBool::new(false),requests:Default::default()}}}
// A call to an ordinary inference/control path from the private routes is an
// immediate test failure. No normal GEN fallback exists in this substitute.
macro_rules! forbidden_value {($($f:ident),*)=>{$(fn $f(&self)->Value{panic!(concat!("ordinary backend unexpectedly called: ",stringify!($f)))})*};}
macro_rules! forbidden_arg {($($f:ident),*)=>{$(fn $f(&self,_:Value)->Result<Value,BackendError>{panic!(concat!("ordinary backend unexpectedly called: ",stringify!($f)))})*};}
macro_rules! forbidden_async_arg {($($f:ident),*)=>{$(fn $f(&self,_:Value)->BoxFuture<'_,Result<Value,BackendError>>{panic!(concat!("ordinary backend unexpectedly called: ",stringify!($f)))})*};}
impl CoreBackend for CpuBackend{
    fn active_mode(&self)->String{"fixture".into()}fn model_name(&self)->String{"isolated-cpu".into()}fn is_loading(&self)->bool{false}fn is_alive(&self)->bool{self.running.load(Ordering::Acquire)}
    fn get_ping(&self)->Value{json!({"ok":true})}fn get_health(&self)->(u16,Value){(200,json!({}))}
    fn private_continuous(&self)->Option<&dyn PrivateContinuousBackend>{Some(self)}
    forbidden_value!(get_v1_models,get_models,get_telemetry,get_profiles,get_config,get_agent_status,get_queue_status,get_vision_status,get_kv_cache_status,get_history,get_logs);
    fn get_status(&self,_:u16)->Value{panic!("ordinary status")}
    fn stop_service(&self)->BoxFuture<'_,Result<Value,BackendError>>{panic!("ordinary stop")}
    forbidden_async_arg!(start_service,update_config,switch_mode,load_model);
    fn cancel_request(&self,_:&str)->Result<bool,BackendError>{panic!("ordinary cancel")}
    forbidden_arg!(save_profile,activate_profile,delete_profile,configure_agent,update_preferences);
    fn clear_history(&self)->Result<Value,BackendError>{panic!("ordinary history")}
    fn clear_kv_cache(&self,_:&str)->Result<Value,BackendError>{panic!("ordinary cache")}
    fn evict_kv_cache(&self,_:Option<i64>)->Result<Value,BackendError>{panic!("ordinary cache")}
    fn expand_kv_cache(&self,_:Option<i64>)->Result<Value,BackendError>{panic!("ordinary cache")}
    fn count_tokens(&self,_:&Value,_:bool)->Result<usize,BackendError>{panic!("ordinary tokenizer")}
    fn generate(&self,_:GenerateRequest)->BoxFuture<'_,Result<GenerateHandle,BackendError>>{panic!("ordinary generation")}
}
impl PrivateContinuousBackend for CpuBackend{
    fn status(&self)->Result<Value,BackendError>{let ready=self.running.load(Ordering::Acquire);let active=self.requests.lock();Ok(json!({"fixture":true,"generation":if ready{2}else{1},"ready":ready,"native_resident_slots":if ready{Some(16)}else{None},"packed_sampling_launch_enabled":if ready{Some(false)}else{None},"requests":active.keys().collect::<Vec<_>>()}))}
    fn start(&self,b:StartRequest)->BoxFuture<'_,Result<Value,BackendError>>{Box::pin(async move{
        if b.expected_generation!=1||b.expected_profile_id!="p1"||b.resident_slots!=16||b.pool_tokens!=65536||!b.physical_offload||b.packed_sampling||self.running.swap(true,Ordering::AcqRel){return Err(BackendError::new(409,"fixture mismatch"));}self.status()
    })}
    fn generate(&self,b:GenerateBody)->BoxFuture<'_,Result<StreamHandle,BackendError>>{Box::pin(async move{
        if b.generation!=2||!self.running.load(Ordering::Acquire){return Err(BackendError::new(409,"stale fixture"));}
        let(tx,rx)=mpsc::channel(8);tx.try_send(GenEvent::Prefill{total:2,cached:Some(0)}).unwrap();tx.try_send(GenEvent::TokenId{token_id:b.prompt_ids[0],logprob:0.}).unwrap();
        if b.request_id=="done"{tx.try_send(GenEvent::Done{finish_reason:"length".into(),timings:Timings::compute(1.,0.,1.,2,0,1,0,0,0,"cpu_fixture","none","length"),cached_tokens:0,completion_tokens:1,prompt_tokens:2}).unwrap();}
        else if b.request_id=="pending"{self.requests.lock().insert(b.request_id,(BatchPhase::Running,tx));}
        Ok(StreamHandle{rx,guard:None,permit:None})
    })}
    fn control(&self,b:ControlBody,c:Control)->Result<BatchPhase,BackendError>{
        if b.generation!=2{return Err(BackendError::new(409,"stale fixture"));}
        let mut all=self.requests.lock();let (phase,tx)=all.get_mut(&b.request_id).ok_or_else(||BackendError::new(409,"not active"))?;
        let observed=*phase;match c{
            Control::Pause{spill}=>*phase=if spill{BatchPhase::Offloaded}else{BatchPhase::Paused},Control::Resume=>*phase=BatchPhase::Running,
            Control::Cancel=>{tx.try_send(GenEvent::Error{message:"CPU substitute cancelled".into()}).unwrap();all.remove(&b.request_id);}
        }Ok(observed)
    }
}
async fn req(router:&axum::Router,method:&str,path:&str,nonce:Option<&str>,body:Value)->axum::response::Response{
    let mut b=Request::builder().method(method).uri(path).header("host","127.0.0.1:18198").header("content-type","application/json");if let Some(n)=nonce{b=b.header("x-maxnova-instance-nonce",n);}
    router.clone().oneshot(b.body(if method=="GET"{Body::empty()}else{Body::from(body.to_string())}).unwrap()).await.unwrap()
}
async fn data(r:axum::response::Response)->Value{serde_json::from_slice(&to_bytes(r.into_body(),1<<20).await.unwrap()).unwrap()}
async fn nonce(router:&axum::Router)->String{data(req(router,"GET","/api/ping",None,json!(null)).await).await["instance_nonce"].as_str().unwrap().into()}
fn start_body()->Value{json!({"expected_profile_id":"p1","expected_generation":1,"resident_slots":16,"pool_tokens":65536,"physical_offload":true})}
fn gen_body(id:&str)->Value{json!({"generation":2,"request_id":id,"priority":2,"prompt_ids":[123,456],"eos_ids":[9],"max_tokens":1})}
#[tokio::test]
async fn private_http_nonce_bounds_stream_and_generation_controls(){
    let backend=Arc::new(CpuBackend::new());let router=build_router_with_port(backend.clone(),PathBuf::from("nonexistent-fixture-web"),18198,None);let n=nonce(&router).await;
    let path=|s:&str|format!("{BASE}{s}");
    assert_eq!(req(&router,"POST",&path("start"),None,start_body()).await.status(),403);
    assert_eq!(req(&router,"POST",&path("start"),Some("stale"),start_body()).await.status(),403);
    let mut extra=start_body();extra["exe"]=json!("never-run.exe");assert_eq!(req(&router,"POST",&path("start"),Some(&n),extra).await.status(),422);
    let mut bad=start_body();bad["resident_slots"]=json!(17);assert_eq!(req(&router,"POST",&path("start"),Some(&n),bad).await.status(),400);
    let r=req(&router,"POST",&path("start"),Some(&n),start_body()).await;assert_eq!(r.status(),200);assert_eq!(data(r).await["native_resident_slots"],16);
    let mut stale=gen_body("done");stale["generation"]=json!(1);assert_eq!(req(&router,"POST",&path("generate"),Some(&n),stale).await.status(),409);
    let mut bad=gen_body("done");bad["priority"]=json!(3);assert_eq!(req(&router,"POST",&path("generate"),Some(&n),bad).await.status(),400);
    let r=req(&router,"POST",&path("generate"),Some(&n),gen_body("done")).await;assert_eq!(r.status(),200);assert_eq!(r.headers()["content-type"],"text/event-stream");
    let body=String::from_utf8(to_bytes(r.into_body(),1<<20).await.unwrap().to_vec()).unwrap();assert!(body.contains("event: prefill")&&body.contains("event: token")&&body.contains("\"token_id\":123")&&body.contains("event: done"));assert_eq!(body.matches("event: done").count(),1);
    let r=req(&router,"POST",&path("generate"),Some(&n),gen_body("lost")).await;let body=String::from_utf8(to_bytes(r.into_body(),1<<20).await.unwrap().to_vec()).unwrap();assert!(body.contains("native stream closed without terminal receipt"));assert!(!body.contains("event: done"));
    let stream=req(&router,"POST",&path("generate"),Some(&n),gen_body("pending")).await;assert_eq!(stream.status(),200);
    let r=req(&router,"POST",&path("pause"),Some(&n),json!({"generation":1,"request_id":"pending","spill":true})).await;assert_eq!(r.status(),409);
    let r=req(&router,"POST",&path("pause"),Some(&n),json!({"generation":2,"request_id":"pending","spill":true})).await;assert_eq!(r.status(),202);let ack=data(r).await;assert_eq!(ack["observed_phase"],"running");assert_eq!(ack["terminal_confirmed"],false);
    let r=req(&router,"POST",&path("resume"),Some(&n),json!({"generation":2,"request_id":"pending"})).await;assert_eq!(r.status(),202);assert_eq!(data(r).await["observed_phase"],"offloaded");
    let r=req(&router,"POST",&path("cancel"),Some(&n),json!({"generation":2,"request_id":"pending"})).await;assert_eq!(r.status(),202);assert_eq!(data(r).await["terminal_confirmed"],false);
    let bytes=to_bytes(stream.into_body(),1<<20).await.unwrap();assert!(String::from_utf8_lossy(&bytes).contains("event: error"));assert!(backend.requests.lock().is_empty());
    // Real loopback TCP listener, not merely Router oneshot, with nonce and
    // exact HTTP backend. Only this ephemeral listener is opened.
    let listener=tokio::net::TcpListener::bind(("127.0.0.1",0)).await.unwrap();let addr=listener.local_addr().unwrap();let(tx,rx)=tokio::sync::watch::channel(false);
    let server=tokio::spawn(maxnova_server::serve_bound_listener(listener,router,rx));
    let mut sock=tokio::net::TcpStream::connect(addr).await.unwrap();use tokio::io::{AsyncReadExt,AsyncWriteExt};
    sock.write_all(format!("GET {BASE}status HTTP/1.1\r\nHost: {addr}\r\nx-maxnova-instance-nonce: {n}\r\nConnection: close\r\n\r\n").as_bytes()).await.unwrap();let mut text=String::new();tokio::time::timeout(std::time::Duration::from_secs(3),sock.read_to_string(&mut text)).await.unwrap().unwrap();assert!(text.contains("200 OK")&&text.contains("\"fixture\":true"));tx.send(true).unwrap();server.await.unwrap().unwrap();
}
#[tokio::test]
async fn actual_preview_private_routes_remain_hold_and_preserve_files(){
    let tmp=Temp(std::env::temp_dir().join(format!("mn-cont-http-{}",uuid::Uuid::new_v4())));std::fs::create_dir(&tmp.0).unwrap();let exe=tmp.0.join("fake.exe");std::fs::write(&exe,b"never executable").unwrap();
    let owner=maxnova_core::config::PreviewStoreOwner::establish(&exe).unwrap();let mgr=Arc::new(EngineManager::new_control_plane(tmp.0.clone(),18198,owner));let router=build_router_with_port(Arc::new(EngineManagerBackend::new(mgr.clone())),tmp.0.clone(),18198,None);
    let n=nonce(&router).await;let before=mgr.engine_generation();let st=data(req(&router,"GET",&format!("{BASE}status"),Some(&n),json!(null)).await).await;assert_eq!(st["ready"],false);assert_eq!(st["hardware_qualified"],false);assert_eq!(st["packed_sampling_hardware_qualified"],false);assert!(st["packed_sampling_launch_enabled"].is_null());assert!(st["native_resident_slots"].is_null());assert!(st["queue"].is_null());
    for (path,body) in [("start",start_body()),("generate",gen_body("done")),("pause",json!({"generation":before,"request_id":"x","spill":true})),("resume",json!({"generation":before,"request_id":"x"})),("cancel",json!({"generation":before,"request_id":"x"}))]{
        let r=req(&router,"POST",&format!("{BASE}{path}"),Some(&n),body).await;assert_eq!(r.status(),StatusCode::FORBIDDEN,"{path}");
    }
    assert!(!mgr.is_running());assert_eq!(mgr.engine_generation(),before);assert_eq!(std::fs::read(exe).unwrap(),b"never executable");
}
