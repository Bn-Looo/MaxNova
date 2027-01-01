//! Explicit local-only raw-token continuous-batch LAB interface. No implicit
//! ordinary GEN, grammar, multimodal, or LAN route. A matching per-instance
//! nonce authorizes local controller requests (not a remote bearer/API key).
use crate::{AppState,BackendError,BoxFuture,EngineManagerBackend,valid_request_id};
use axum::{Json,extract::State,http::{HeaderMap,StatusCode},response::{IntoResponse,Response,sse::{Event,Sse}}};
use maxnova_core::{GenEvent,GenRequest,worker_igpu::BatchPhase};
use serde::Deserialize;
use serde_json::{Value,json};
use std::{convert::Infallible,path::PathBuf};
use subtle::ConstantTimeEq;
use tokio::sync::{mpsc,OwnedRwLockReadGuard,OwnedSemaphorePermit};

#[derive(Debug,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StartRequest {
    pub expected_profile_id:String,pub expected_generation:u64,
    pub resident_slots:u32,pub pool_tokens:u32,pub physical_offload:bool,
    #[serde(default)]pub packed_sampling:bool,
}
impl StartRequest {fn valid(&self)->bool{valid_request_id(&self.expected_profile_id)&&
    (2..=16).contains(&self.resident_slots)&&(256..=1_048_576).contains(&self.pool_tokens)&&self.pool_tokens%256==0}}
#[derive(Debug,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GenerateBody {
    pub generation:u64,pub request_id:String,pub priority:i8,pub prompt_ids:Vec<i32>,
    pub eos_ids:Vec<i32>,pub max_tokens:u32,pub temperature:Option<f64>,pub top_p:Option<f64>,pub top_k:Option<i32>,pub seed:Option<i64>,
}
impl GenerateBody {fn valid(&self)->bool{valid_request_id(&self.request_id)&&(-2..=2).contains(&self.priority)&&
    (1..=4096).contains(&self.max_tokens)&&!self.prompt_ids.is_empty()&&self.prompt_ids.len()<=1_048_576&&self.eos_ids.len()<=64&&
    self.prompt_ids.iter().chain(&self.eos_ids).all(|v|*v>=0)&&self.temperature.is_none_or(|v|v.is_finite()&&(0.0..=2.0).contains(&v))&&
    self.top_p.is_none_or(|v|v.is_finite()&&(0.0..=1.0).contains(&v))&&self.top_k.is_none_or(|v|(0..=65536).contains(&v))&&self.seed.is_none_or(|v|v>=0)}}
#[derive(Debug,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ControlBody{pub generation:u64,pub request_id:String}
#[derive(Debug,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PauseBody{pub generation:u64,pub request_id:String,pub spill:bool}
#[derive(Debug,Clone,Copy)]
pub enum Control{Pause{spill:bool},Resume,Cancel}

pub struct StreamHandle {
    pub rx:mpsc::Receiver<GenEvent>,
    pub guard:Option<OwnedRwLockReadGuard<()>>,
    pub permit:Option<OwnedSemaphorePermit>,
}
pub trait PrivateContinuousBackend:Send+Sync {
    fn status(&self)->Result<Value,BackendError>;
    fn start(&self,body:StartRequest)->BoxFuture<'_,Result<Value,BackendError>>;
    fn generate(&self,body:GenerateBody)->BoxFuture<'_,Result<StreamHandle,BackendError>>;
    fn control(&self,body:ControlBody,action:Control)->Result<BatchPhase,BackendError>;
}
fn ready_status(e:anyhow::Error)->BackendError{BackendError::new(409,e.to_string())}
fn sha32(s:&str)->Option<[u8;32]>{
    if s.len()!=64||!s.bytes().all(|b|b.is_ascii_hexdigit()){return None;}
    let mut a=[0;32];for(i,p)in s.as_bytes().chunks_exact(2).enumerate(){a[i]=u8::from_str_radix(std::str::from_utf8(p).ok()?,16).ok()?;}
    a.iter().any(|v|*v!=0).then_some(a)
}
impl PrivateContinuousBackend for EngineManagerBackend {
    fn status(&self)->Result<Value,BackendError>{Ok(self.mgr.private_continuous_status())}
    fn start(&self,b:StartRequest)->BoxFuture<'_,Result<Value,BackendError>>{
        Box::pin(async move{
            if self.mgr.control_plane_only(){return Err(BackendError::new(403,"control-plane preview: private worker startup blocked"));}
            self.mgr.private_continuous_launch_options_allowed(b.physical_offload,b.packed_sampling).map_err(|e|BackendError::unavailable(e.to_string()))?;
            // Never accept an executable path/hash through HTTP. Only the
            // explicit independent launcher supplies its pinned local build.
            let exe=PathBuf::from(std::env::var_os("MAXNOVA_PRIVATE_CONTINUOUS_EXE").ok_or_else(||BackendError::unavailable("dedicated LAB executable not configured"))?);
            let sha=std::env::var("MAXNOVA_PRIVATE_CONTINUOUS_SHA256").ok().and_then(|s|sha32(&s)).ok_or_else(||BackendError::unavailable("dedicated LAB build SHA256 not configured"))?;
            let _guard=self.continuous_router().write_owned().await;
            if self.mgr.engine_generation()!=b.expected_generation||self.mgr.active_profile().id!=b.expected_profile_id{return Err(BackendError::new(409,"engine generation/profile changed"));}
            self.mgr.start_private_continuous_service_options_on(None,b.expected_profile_id.clone(),b.expected_generation,exe,sha,b.resident_slots,b.pool_tokens,b.physical_offload,b.packed_sampling).await.map_err(ready_status)?;
            let status=self.mgr.private_continuous_status();
            if status["ready"]!=true||status["running_profile_id"]!=b.expected_profile_id||status["native_resident_slots"]!=b.resident_slots||status["physical_offload"]!=b.physical_offload||status["packed_sampling_launch_enabled"]!=b.packed_sampling{
                return Err(BackendError::unavailable("private LAB startup did not return matching owned native receipt"));
            }Ok(status)
        })
    }
    fn generate(&self,b:GenerateBody)->BoxFuture<'_,Result<StreamHandle,BackendError>>{
        Box::pin(async move{
            if self.mgr.control_plane_only(){return Err(BackendError::new(403,"control-plane preview: private generation blocked"));}
            let permit=self.continuous_admission().try_acquire_owned().map_err(|_|BackendError::new(429,"local HTTP admission queue full"))?;
            let guard=self.continuous_router().read_owned().await;
            if !self.mgr.private_continuous_ready(b.generation){return Err(BackendError::new(409,"private worker not ready or generation changed"));}
            let req=GenRequest{request_id:Some(b.request_id),prompt_ids:b.prompt_ids,eos_ids:b.eos_ids,max_tokens:b.max_tokens,
                temperature:b.temperature,top_p:b.top_p,top_k:b.top_k,seed:b.seed,enable_thinking:false,..Default::default()};
            let rx=self.mgr.generate_private_continuous_stream(req,b.generation,b.priority);
            Ok(StreamHandle{rx,guard:Some(guard),permit:Some(permit)})
        })
    }
    fn control(&self,b:ControlBody,action:Control)->Result<BatchPhase,BackendError>{
        if self.mgr.control_plane_only(){return Err(BackendError::new(403,"control-plane preview: private generation controls blocked"));}
        match action{Control::Pause{spill}=>self.mgr.pause_private_continuous_request(b.generation,&b.request_id,spill),
            Control::Resume=>self.mgr.resume_private_continuous_request(b.generation,&b.request_id),
            Control::Cancel=>self.mgr.cancel_private_continuous_request(b.generation,&b.request_id)}.map_err(ready_status)
    }
}
fn error(e:BackendError)->Response{(StatusCode::from_u16(e.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),Json(e.to_json())).into_response()}
fn authorized<'a>(st:&'a AppState,headers:&HeaderMap)->Result<&'a dyn PrivateContinuousBackend,BackendError>{
    if st.lan_request{return Err(BackendError::new(403,"private continuous routes are local only"));}
    let all=headers.get_all("x-maxnova-instance-nonce");if all.iter().count()!=1{return Err(BackendError::new(403,"matching local instance nonce required"));}
    if !all.iter().next().and_then(|v|v.to_str().ok()).is_some_and(|s|s.len()==st.instance_nonce.len()&&bool::from(s.as_bytes().ct_eq(st.instance_nonce.as_bytes()))){
        return Err(BackendError::new(403,"matching local instance nonce required"));
    }
    st.backend.private_continuous().ok_or_else(||BackendError::unavailable("private continuous backend is not attached"))
}
fn response(result:Result<Value,BackendError>)->Response{match result{Ok(v)=>Json(v).into_response(),Err(e)=>error(e)}}
pub async fn status(State(st):State<AppState>,headers:HeaderMap)->Response{response(authorized(&st,&headers).and_then(|b|b.status()))}
pub async fn start(State(st):State<AppState>,headers:HeaderMap,Json(body):Json<StartRequest>)->Response{
    let b=match authorized(&st,&headers){Ok(v)=>v,Err(e)=>return error(e)};
    if !body.valid(){return error(BackendError::bad_request("invalid independent launch parameters"));}response(b.start(body).await)
}
pub async fn generate(State(st):State<AppState>,headers:HeaderMap,Json(body):Json<GenerateBody>)->Response{
    let b=match authorized(&st,&headers){Ok(v)=>v,Err(e)=>return error(e)};
    if !body.valid(){return error(BackendError::bad_request("invalid bounded raw-token request/priority"));}
    let generation=body.generation;let request_id=body.request_id.clone();
    let h=match b.generate(body).await{Ok(v)=>v,Err(e)=>return error(e)};
    // Stream owns gateway read lock and admission lease until terminal or
    // actual HTTP disconnect. Dropping receiver triggers manager cancellation.
    let stream=futures_util::stream::unfold((h,generation,request_id,false),|(mut h,generation,request_id,finished)|async move{
        if finished{return None;}
        let ev=h.rx.recv().await.unwrap_or_else(||GenEvent::Error{message:"native stream closed without terminal receipt".into()});
        let terminal=matches!(ev,GenEvent::Done{..}|GenEvent::Error{..});
        let name=match ev{GenEvent::Prefill{..}=>"prefill",GenEvent::TokenId{..}=>"token",GenEvent::Done{..}=>"done",GenEvent::Error{..}=>"error",GenEvent::NativeJson{..}|GenEvent::NativeJsonChunk{..}=>"error"};
        let ev=if matches!(ev,GenEvent::NativeJson{..}|GenEvent::NativeJsonChunk{..}){GenEvent::Error{message:"foreign JGEN result on continuous LAB".into()}}else{ev};
        let terminal=terminal||matches!(ev,GenEvent::Error{..});
        let payload=json!({"generation":generation,"request_id":request_id,"event":ev});
        Some((Ok::<_,Infallible>(Event::default().event(name).data(payload.to_string())),(h,generation,request_id,terminal)))
    });
    Sse::new(stream).into_response()
}
fn phase_name(phase:BatchPhase)->&'static str{match phase{BatchPhase::New=>"new",BatchPhase::Queued=>"queued",BatchPhase::Running=>"running",BatchPhase::PauseRequested=>"pause_requested",BatchPhase::Paused=>"paused",BatchPhase::Resuming=>"resuming",BatchPhase::PauseUnsupported=>"pause_unsupported",BatchPhase::Finished=>"finished",BatchPhase::Cancelled=>"cancelled",BatchPhase::Failed=>"failed",BatchPhase::Offloaded=>"offloaded",BatchPhase::SpillRequested=>"spill_requested"}}
fn change(st:&AppState,headers:&HeaderMap,body:ControlBody,action:Control)->Response{
    let backend=match authorized(st,headers){Ok(v)=>v,Err(e)=>return error(e)};
    if !valid_request_id(&body.request_id){return error(BackendError::bad_request("invalid request id"));}
    let generation=body.generation;let id=body.request_id.clone();
    match backend.control(body,action){Ok(p)=>(StatusCode::ACCEPTED,Json(json!({"accepted":true,"generation":generation,"request_id":id,"observed_phase":phase_name(p),
        "terminal_confirmed":false,"source":"desired_control_accepted_observed_phase_not_confirmation"}))).into_response(),Err(e)=>error(e)}
}
pub async fn pause(State(st):State<AppState>,headers:HeaderMap,Json(body):Json<PauseBody>)->Response{
    change(&st,&headers,ControlBody{generation:body.generation,request_id:body.request_id},Control::Pause{spill:body.spill})
}
pub async fn resume(State(st):State<AppState>,headers:HeaderMap,Json(body):Json<ControlBody>)->Response{change(&st,&headers,body,Control::Resume)}
pub async fn cancel(State(st):State<AppState>,headers:HeaderMap,Json(body):Json<ControlBody>)->Response{change(&st,&headers,body,Control::Cancel)}
