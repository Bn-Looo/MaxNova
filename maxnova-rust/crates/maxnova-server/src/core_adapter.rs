//! Production adapter wiring `maxnova-core::EngineManager` + `maxnova-tok::Tokenizer`
//! + `maxnova-vision::VisionCache` into `maxnova-server::CoreBackend`.
//! Zero Python, zero mock fallback when an engine/model is configured.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use maxnova_core::{EngineManager, GenEvent, GenRequest, ENGINE_NAME, ENGINE_VERSION};
use maxnova_tok::{
    encode_chat_messages_qwen, encode_chat_messages_qwen_with_cuts, inject_vision_pad_blocks_verified, parse_chat_messages, reject_raw_media_tokens, ChatMessage, StreamingTokenDecoder,
    TemplateOptions, Tokenizer,
};
use maxnova_vision::{
    extract_video_keyframes, load_image_source, resolve_tier_px, rgb24_to_png_bytes,
    transcribe_audio_source, VisionCache,
};
use parking_lot::Mutex;
use serde_json::{json, Value};
use tokio::sync::mpsc;

use crate::backend::{
    BackendError, BoxFuture, CoreBackend, DoneMetrics, GenerateEvent, GenerateHandle,
    GenerateRequest,
};
use crate::gateway::Registry;
use crate::backend::RouteLease;
use tokio::sync::{RwLock,Semaphore};

fn split_config_envelope(body:Value)->Result<(Value,Option<String>,bool),BackendError>{
    let mut obj=body.as_object().cloned().ok_or_else(||BackendError::bad_request("configuration body must be an object"))?;
    let apply=match obj.remove("apply_reload"){None=>false,Some(Value::Bool(b))=>b,_=>return Err(BackendError::bad_request("apply_reload must be boolean"))};
    let expected=match obj.remove("expected_profile_id"){None=>None,Some(Value::String(id)) if !id.is_empty()&&id.len()<=128=>Some(id),_=>return Err(BackendError::bad_request("expected_profile_id must be a nonempty string"))};
    if obj.is_empty(){return Err(BackendError::bad_request("configuration patch is empty"));}Ok((Value::Object(obj),expected,apply))
}

pub struct EngineManagerBackend {
    pub mgr: Arc<EngineManager>,
    router: Arc<RwLock<()>>,
    admission: Arc<Semaphore>,
    operations: crate::operations::Operations,
    tokenizers: Mutex<HashMap<String,(u64,Arc<Tokenizer>)>>,
    vision_cache: Arc<VisionCache>,
    status_model_id: Arc<Mutex<Option<(u64, String, String)>>>,
    status_model_id_refreshing: Arc<AtomicBool>,
}

impl EngineManagerBackend {
    pub fn new(mgr: Arc<EngineManager>) -> Self {
        Self {
            mgr,
            router: Arc::new(RwLock::new(())),
            admission: Arc::new(Semaphore::new(64)),
            operations: Default::default(),
            tokenizers: Mutex::new(HashMap::new()),
            vision_cache: Arc::new(VisionCache::new(64)),
            status_model_id: Arc::new(Mutex::new(None)),
            status_model_id_refreshing: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn manager(&self) -> &Arc<EngineManager> {
        &self.mgr
    }
    pub(crate) fn continuous_router(&self)->Arc<RwLock<()>>{self.router.clone()}
    pub(crate) fn continuous_admission(&self)->Arc<Semaphore>{self.admission.clone()}

    /// Lazily load and cache the real GGUF / `.basalt` tokenizer for a model path.
    fn get_or_load_tokenizer(&self, model_path: &str) -> Option<Arc<Tokenizer>> {
        let p = Path::new(model_path);
        let valid_path = p.is_file() || (p.is_dir() && p.join("tokenizer.json").is_file());
        if self.mgr.control_plane_only() || model_path.is_empty() || !valid_path {
            return None;
        }
        let epoch=self.mgr.engine_generation();
        {let map=self.tokenizers.lock();if let Some((cached,t))=map.get(model_path){if *cached==epoch{return Some(t.clone());}}}
        match Tokenizer::from_model_path(model_path) {
            Ok(tok) => {
                let arc = Arc::new(tok);
                if self.mgr.engine_generation()!=epoch||self.mgr.active_model_path()!=model_path{return None;}
                let mut cache=self.tokenizers.lock();cache.retain(|_,(generation,_)|*generation==epoch);cache.insert(model_path.to_owned(),(epoch,arc.clone()));Some(arc)
            }
            Err(_) => None,
        }
    }

    fn resolve_active_tokenizer(&self) -> Option<Arc<Tokenizer>> {
        self.get_or_load_tokenizer(&self.mgr.active_model_path())

    }


}

impl CoreBackend for EngineManagerBackend {
    fn control_plane_only(&self)->bool {self.mgr.control_plane_only()}
    fn private_continuous(&self)->Option<&dyn crate::continuous_routes::PrivateContinuousBackend>{Some(self)}
    fn engine_name(&self) -> &str {
        ENGINE_NAME
    }

    fn version(&self) -> &str {
        ENGINE_VERSION
    }

    fn active_mode(&self) -> String {
        self.mgr.active_mode()
    }

    fn model_name(&self) -> String {
        let p = self.mgr.active_model_path();
        Path::new(&p)
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_default()
    }

    fn is_loading(&self) -> bool {
        self.mgr.is_loading()
    }

    fn is_alive(&self) -> bool {
        self.mgr.is_running()
    }
    fn record_client_handshake(&self) {
        self.mgr.record_client_handshake();
    }

    fn get_ping(&self) -> Value {
        let r=self.mgr.lifecycle_snapshot();
        json!({
            "ok": true, "engine": ENGINE_NAME,"version": ENGINE_VERSION,
            "semver": maxnova_core::SEMVER,"runtime": "rust-native",
            "service_state":r["service_state"],"lifecycle":r["lifecycle"],"ready":r["ready"],
            "worker_process_alive":r["worker_process_alive"],"cleanup_unverified":r["cleanup_unverified"],
        })
    }

    fn get_health(&self) -> (u16, Value) {
        let r=self.mgr.lifecycle_snapshot();let ready=r["ready"]==true;
        let status=if ready{200}else{503};
        let body=json!({"engine":ENGINE_NAME,"version":ENGINE_VERSION,
            "status":if ready{json!("ok")}else{r["service_state"].clone()},
            "lifecycle":r["lifecycle"],"ready":ready,"worker_process_alive":r["worker_process_alive"],
            "cleanup_unverified":r["cleanup_unverified"],"mode":self.mgr.active_mode(),"model":self.model_name()});
        (status, body)
    }

    fn get_v1_models(&self) -> Value {
        let running=if self.mgr.is_running(){self.mgr.active_model_path()}else{String::new()};Registry::new(&self.mgr.scan_models(), &self.mgr.get_profile_bindings_json(), &running).list()

    }

    fn get_models(&self) -> Value {
        self.mgr.get_models_enriched_json(false)
    }

    fn rescan_models(&self) -> Value {
        self.mgr.get_models_enriched_json(true)
    }

    fn get_telemetry(&self) -> Value {
        self.mgr.telemetry_v61()
    }

    fn operation_status(&self,id:&str)->Result<Value,BackendError>{self.operations.status(id)}
    fn get_profiles(&self) -> Value {
        self.mgr.get_profiles_json()
    }

    fn get_config(&self) -> Value {
        self.mgr.get_config_json()
    }

    fn get_agent_status(&self) -> Value {
        self.mgr.agent_status()
    }

    fn get_queue_status(&self) -> Value {
        self.mgr.get_queue_status_json()
    }

    fn get_vision_status(&self) -> Value {
        self.mgr.get_vision_status_json()
    }

    fn get_kv_cache_status(&self) -> Value {
        self.mgr.get_kv_cache_status_json()
    }

    fn get_history(&self) -> Value {
        self.mgr.get_history_json()
    }

    fn get_logs(&self) -> Value {
        self.mgr.get_logs_json()
    }

    fn get_status(&self, port: u16) -> Value {
        let mut st = self.mgr.build_status_json();
        if let Some(obj) = st.as_object_mut() {
            obj.insert("port".to_string(), json!(port));
            obj.insert(
                "api_base_url".to_string(),
                json!(format!("http://127.0.0.1:{port}/v1")),
            );
            obj.insert("runtime".to_string(), json!("rust-native"));
            obj.insert("semver".to_string(), json!(maxnova_core::SEMVER));
            obj.insert("version".to_string(), json!(ENGINE_VERSION));
            obj.insert("fusion_version".to_string(), json!(ENGINE_VERSION));
            let ready = obj.get("ready").and_then(Value::as_bool).unwrap_or(false);
            let epoch = obj.get("engine_generation").and_then(Value::as_u64).unwrap_or(0);
            let current = if ready {
                obj.get("model_path").and_then(Value::as_str).unwrap_or("").to_string()
            } else {
                String::new()
            };
            let id = if current.is_empty() {
                None
            } else {
                let cached = self.status_model_id.try_lock().and_then(|g| {
                    g.as_ref()
                        .filter(|(e, p, _)| *e == epoch && *p == current)
                        .map(|(_, _, id)| id.clone())
                });
                if let Some(hit) = cached {
                    Some(hit)
                } else {
                    // Never block `/api/status` on recursive disk scans (`scan_models`) or
                    // per-profile header reads (`get_profiles_json`). Return a non-IO
                    // immediate fallback ID and refresh the exact registry ID off-thread.
                    let quick = Path::new(&current)
                        .file_name()
                        .and_then(|n| n.to_str())
                        .filter(|s| !s.is_empty())
                        .unwrap_or("MaxNova")
                        .to_string();
                    if self
                        .status_model_id_refreshing
                        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok()
                    {
                        let mgr = self.mgr.clone();
                        let cache = self.status_model_id.clone();
                        let refreshing = self.status_model_id_refreshing.clone();
                        let model_path = current.to_string();
                        std::thread::spawn(move || {
                            let exact = Registry::new(
                                &mgr.scan_models(),
                                &mgr.get_profiles_json(),
                                &model_path,
                            )
                            .public_id(&model_path);
                            *cache.lock() = Some((epoch, model_path, exact));
                            refreshing.store(false, Ordering::Release);
                        });
                    }
                    Some(quick)
                }
            };
            obj.insert("model_gateway".into(),json!({"single_resident_model":true,"active_model_id":id,"request_admission_limit":64,"switch_policy":"exact_registered_id_serialized","native_grammar_lab_ready":self.mgr.native_grammar_ready(None)}));
        }
        st
    }

    fn stop_service(&self) -> BoxFuture<'_, Result<Value, BackendError>> {
        Box::pin(async move {
            self.mgr.try_stop_service().await.map_err(|e|BackendError::internal(format!("engine stop not confirmed: {e}")))?;
            Ok(json!({
                "ok": true,
                "service_state": "stopped",
                "status": "stopped",
            }))
        })
    }

    fn start_service(&self, body: Value) -> BoxFuture<'_, Result<Value, BackendError>> {
        Box::pin(async move {
            self.mgr.require_native_workers().map_err(|e|BackendError::unavailable(e.to_string()))?;
            let private_lab=match body.get("native_grammar_lab"){None=>false,Some(Value::Bool(b))=>*b,_=>return Err(BackendError::bad_request("native_grammar_lab must be boolean"))};
            if private_lab && std::env::var("MAXNOVA_ENABLE_PRIVATE_GRAMMAR_LAB").as_deref()!=Ok("1"){return Err(BackendError::new(403,"private native JGEN launch is not authorized"));}
            let mut expected=match body.get("expected_profile_id"){None=>None,Some(Value::String(id)) if !id.is_empty()&&id.len()<=128=>Some(id.clone()),_=>return Err(BackendError::bad_request("expected_profile_id must be a nonempty string"))};
            if let Some(value)=body.get("profile_id"){let pid=value.as_str().map(str::trim).filter(|s|!s.is_empty()&&s.len()<=128).ok_or_else(||BackendError::bad_request("invalid profile_id"))?;
                if let Some(id)=&expected{if id!=pid{return Err(BackendError::new(409,"profile_id differs from expected_profile_id"));}}else{
                    // Legacy explicit activation only. New expected_id callers
                    // never reactivate a profile after another user changed it.
                    self.mgr.activate_profile(pid).map_err(|e|BackendError::bad_request(e.to_string()))?;expected=Some(pid.into());
                }
            }
            let target_id=expected.unwrap_or_else(||self.mgr.active_profile().id);
            // Capture the actual selection at HTTP admission, not later when
            // an Operations task happens to run after a different UI change.
            let binding=self.mgr.bind_active_selection(target_id.clone()).map_err(|e|BackendError::new(409,e.to_string()))?;
            let mode_override = body
                .get("mode")
                .and_then(|v| v.as_str())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
            let model_override = body
                .get("model")
                .or_else(|| body.get("model_path"))
                .and_then(|v| v.as_str())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());

            // Spawn start asynchronously if requested or await directly?
            // Match mte_server.py: start_service begins loading and returns quickly or awaits ready.
            // Wait: if the caller passes `async: false` or default, let's check mte_server.py behavior:
            // In mte_server.py, /api/service/start launches background load thread and returns 200 {ok: true, service_state: "loading"} immediately so UI polls /api/status!
            let sync_wait=body.get("wait").and_then(Value::as_bool).unwrap_or(false);
            if sync_wait {
                let result=self.mgr.start_bound_service(mode_override,model_override,binding,private_lab).await;
                result.map_err(|e|BackendError::internal(e.to_string()))?;
                Ok(json!({
                    "ok": true,
                    "service_state": "running",
                    "mode": self.mgr.active_mode(),
                    "running_profile_id":self.mgr.build_status_json()["running_profile_id"],
                    "model":self.model_name(),
                }))
            } else {
                let mgr = self.mgr.clone();
                let op=self.operations.start(async move {mgr.start_bound_service(mode_override,model_override,binding,private_lab).await})?;
                Ok(json!({
                    "ok": true,
                    "operation_id": op,"accepted":true,"service_state":"queued","target_profile_id":target_id,
                    "mode": self.mgr.active_mode(),
                }))
            }
        })
    }

    fn cancel_request(&self, request_id: &str) -> Result<bool, BackendError> {
        Ok(self.mgr.cancel_request(request_id))
    }

    fn save_profile(&self,body:Value)->Result<Value,BackendError>{
        use maxnova_core::engine_mgr::{ProfileSaveGuard,ProfileSaveError};
        let obj=body.as_object().ok_or_else(||BackendError::bad_request("profile save requires a JSON object"))?;
        let flag=|k:&str|->Result<bool,BackendError>{match obj.get(k){None=>Ok(false),Some(Value::Bool(v))=>Ok(*v),_=>Err(BackendError::bad_request(format!("{k} must be boolean")))}};
        let activate=flag("activate")?;let apply_reload=flag("apply_reload")?;
        let guard=match(obj.get("expected_profile"),obj.get("expected_absent")){
            (Some(x),None) if x.is_object()=>ProfileSaveGuard::Matches(x.clone()),(None,Some(Value::Bool(true)))=>ProfileSaveGuard::Absent,(None,None)=>ProfileSaveGuard::Legacy,
            _=>return Err(BackendError::bad_request("expected_profile object and expected_absent:true are mutually exclusive guards"))};
        let profile=if let Some(p)=obj.get("profile"){
            if !p.is_object()||obj.keys().any(|k|!matches!(k.as_str(),"profile"|"expected_profile"|"expected_absent"|"activate"|"apply_reload")){return Err(BackendError::bad_request("invalid profile save envelope"));}p.clone()
        }else{let mut p=obj.clone();for k in ["expected_profile","expected_absent","activate","apply_reload"]{p.remove(k);}Value::Object(p)};
        let saved=self.mgr.save_profile_checked(&profile,guard,activate,apply_reload).map_err(|e|{let status=match &e{ProfileSaveError::Conflict(_)=>409,ProfileSaveError::Precondition(_)=>428,ProfileSaveError::Invalid(_)=>400,ProfileSaveError::Save(_)=>500};BackendError::new(status,e.to_string())})?;
        let mut res=saved.body;let mut op=None;let mut err=None;
        let reload_state=if !apply_reload{"not_requested"}else if self.mgr.control_plane_only(){"blocked_control_plane_only"}else if let Err(e)=self.mgr.require_native_workers(){err=Some(e.to_string());"blocked_native_unavailable"}else if let Some(binding)=saved.reload_binding{
            let mgr=self.mgr.clone();match self.operations.start(async move{mgr.start_bound_service(None,None,binding,false).await}){Ok(id)=>{op=Some(id);"queued"},Err(e)=>{err=Some(e.message);"not_queued"}}
        }else{err=Some("saved profile has no reload binding".into());"not_queued"};
        // Save already committed. Queue admission failure must never claim
        // that the saved settings vanished or reroute reload to another profile.
        res["reloaded"]=json!(false);res["reload_requested"]=json!(op.is_some());res["apply_reload_requested"]=json!(apply_reload);res["reload_state"]=json!(reload_state);res["operation_id"]=json!(op);res["accepted"]=json!(op.is_some());res["reload_error"]=json!(err);Ok(res)
    }

    fn activate_profile(&self, body: Value) -> Result<Value, BackendError> {
        let id = body
            .get("id")
            .or_else(|| body.get("profile_id"))
            .and_then(|v| v.as_str())
            .ok_or_else(|| BackendError::bad_request("missing profile id"))?;
        let mut res = self
            .mgr
            .activate_profile(id)
            .map_err(|e| BackendError::not_found(e.to_string()))?;
        let apply_reload = body
            .get("apply_reload")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let op=if apply_reload && self.mgr.is_running(){
            let mgr=self.mgr.clone();Some(self.operations.start(async move{mgr.start_service(None,None).await})?)
        }else{None};
        res["reloaded"]=json!(false);
        res["reload_requested"]=json!(op.is_some());
        res["reload_state"]=json!(if op.is_some(){"queued"}else{"not_requested"});
        res["operation_id"]=json!(op);
        Ok(res)
    }

    fn delete_profile(&self, body: Value) -> Result<Value, BackendError> {
        let id = body
            .get("id")
            .or_else(|| body.get("profile_id"))
            .and_then(|v| v.as_str())
            .ok_or_else(|| BackendError::bad_request("missing profile id"))?;
        self.mgr
            .delete_profile(id)
            .map_err(|e| BackendError::bad_request(e.to_string()))
    }

    fn configure_agent(&self, body: Value) -> Result<Value, BackendError> {
        let target = body
            .get("target")
            .and_then(|v| v.as_str())
            .unwrap_or("default");
        let outcome=self.mgr.agent_configure(target);
        if outcome["action"]=="not_applied" || outcome["ok"]==false{
            return Err(BackendError::with_body(501,"External client configuration not changed",outcome));
        }
        Ok(outcome)
    }

    fn update_preferences(&self, body: Value) -> Result<Value, BackendError> {
        self.mgr
            .update_preferences(&body)
            .map_err(|e| BackendError::bad_request(e.to_string()))
    }

    fn clear_history(&self) -> Result<Value, BackendError> {
        Ok(self.mgr.clear_history())
    }

    fn update_config(&self, body: Value) -> BoxFuture<'_, Result<Value, BackendError>> {
        Box::pin(async move {
            let (patch,expected,apply_reload)=split_config_envelope(body)?;
            let mut res=self.mgr.update_config_json_for_profile(&patch,expected.as_deref()).map_err(|e|{
                if e.to_string().contains("active profile changed"){BackendError::new(409,e.to_string())}else{BackendError::bad_request(e.to_string())}
            })?;
            let mut op=None;let mut state="not_requested";let mut error=None;
            if apply_reload {
                if self.mgr.control_plane_only(){state="blocked_control_plane_only";}
                else if !self.mgr.is_running(){state="not_running";}
                else if let Some(id)=res["active_profile_id"].as_str(){
                    let id=id.to_owned();let mgr=self.mgr.clone();
                    match self.operations.start(async move{mgr.reload_profile(id).await}){Ok(key)=>{op=Some(key);state="queued";},Err(e)=>{state="rejected";error=Some(e.message);}}
                }else{state="rejected";error=Some("保存回执缺少active_profile_id".into());}
            }
            res["reloaded"]=json!(false);res["reload_requested"]=json!(apply_reload);
            res["reload_state"]=json!(state);res["reload_error"]=json!(error);res["operation_id"]=json!(op);Ok(res)
        })
    }

    fn switch_mode(&self,body:Value)->BoxFuture<'_,Result<Value,BackendError>>{
        Box::pin(async move{
            let(id,mode,apply,wait)=crate::gateway::SelectionInput::parse_mode(&body)?;
            let p=self.mgr.active_profile();if p.id!=id{return Err(BackendError::new(409,"active profile changed; mode not selected"));}
            self.load_model(json!({"expected_profile_id":id,"mode":mode,"model_path":p.model_path,"apply_reload":apply,"wait":wait})).await
        })
    }
    fn load_model(&self,body:Value)->BoxFuture<'_,Result<Value,BackendError>>{
        Box::pin(async move{
            let input=crate::gateway::SelectionInput::parse(&body)?;
            self.mgr.require_native_workers().map_err(|e|BackendError::unavailable(e.to_string()))?;
            let mgr=self.mgr.clone();let(id,mode,path)=(input.profile,input.mode,input.path);
            let receipt=tokio::task::spawn_blocking(move||mgr.save_model_selection_for(&id,&mode,&path)).await.map_err(|e|BackendError::internal(e.to_string()))?.map_err(|e|{
                use maxnova_core::engine_mgr::ModelSelectionError::*;match e{Conflict(s)=>BackendError::new(409,s),Invalid(s)=>BackendError::bad_request(s),Unavailable(s)=>BackendError::unavailable(s),Save(e)=>BackendError::internal(format!("model selection not saved: {e}"))}
            })?;
            let mut ack=serde_json::to_value(&receipt).map_err(|e|BackendError::internal(e.to_string()))?;
            ack["ok"]=json!(true);ack["saved"]=json!(true);ack["active_profile_id"]=json!(receipt.target_profile_id);ack["accepted"]=json!(false);ack["reload_requested"]=json!(input.apply_reload);ack["reloaded"]=json!(false);ack["operation_id"]=Value::Null;ack["receipt_scope"]=json!("two_field_selection_at_commit_not_live_readback");ack["reload_state"]=json!("not_requested");
            if !input.apply_reload{return Ok(ack);}
            if input.wait{
                if let Err(e)=self.mgr.start_saved_model_selection(receipt.clone()).await{let msg=format!("模型选择已保存；启动未成功：{e}");ack["ok"]=json!(false);ack["reload_state"]=json!("failed");ack["reload_error"]=json!(msg);ack["error"]=json!(msg);return Err(BackendError::with_body(409,msg,ack));}
                let live=self.mgr.build_status_json();let configured=receipt.configured_mode.as_str();
                let live_mode=live["mode"].as_str().unwrap_or("");
                let mode_matches = match configured {
                    "auto" => true,
                    "igpu" => matches!(live_mode, "igpu" | "exl3"),
                    "egpu" | "dual" | "dual_gpu" => matches!(live_mode, "egpu" | "basalt" | "dual_gguf" | "dual"),
                    other => live_mode == other,
                };
                if live["running_profile_id"]!=receipt.target_profile_id||live["model_path"]!=receipt.configured_model_path||live["ready"]!=true||!mode_matches{let msg="模型选择已保存；未核实一致的运行方案/路径/模式";ack["ok"]=json!(false);ack["reload_state"]=json!("unconfirmed");ack["error"]=json!(msg);return Err(BackendError::with_body(409,msg,ack));}
                ack["accepted"]=json!(true);ack["reloaded"]=json!(true);ack["reload_state"]=json!("running");ack["service_state"]=json!("running");ack["running_profile_id"]=live["running_profile_id"].clone();ack["running_model_path"]=live["model_path"].clone();ack["running_mode"]=live["mode"].clone();return Ok(ack);
            }
            let mgr=self.mgr.clone();match self.operations.start(async move{mgr.start_saved_model_selection(receipt).await}){Ok(op)=>{ack["accepted"]=json!(true);ack["reload_state"]=json!("queued");ack["service_state"]=json!("queued");ack["operation_id"]=json!(op);Ok(ack)},Err(e)=>{let msg=format!("模型选择已保存；启动请求未受理：{}",e.message);ack["ok"]=json!(false);ack["reload_state"]=json!("rejected");ack["reload_error"]=json!(msg);ack["error"]=json!(msg);Err(BackendError::with_body(e.status,msg,ack))}}
        })
    }

    fn clear_kv_cache(&self, scope: &str) -> Result<Value, BackendError> {
        self.mgr.require_native_workers().map_err(|e|BackendError::unavailable(e.to_string()))?;
        let r=self.mgr.clear_kv_cache(scope);
        if r["ok"]==false{return Err(BackendError::with_body(409,"cache clear refused or incomplete",r));}Ok(r)
    }

    fn evict_kv_cache(&self, quota_mib: Option<i64>) -> Result<Value, BackendError> {
        self.mgr.require_native_workers().map_err(|e|BackendError::unavailable(e.to_string()))?;
        if quota_mib.is_some_and(|q|!(0..=65536).contains(&q)){return Err(BackendError::bad_request("invalid cache quota"));}
        let r=self.mgr.evict_kv_cache(quota_mib.map(|q|q as u32));
        if r["ok"]==false{return Err(BackendError::with_body(409,"cache eviction refused or incomplete",r));}Ok(r)
    }

    fn clear_kv_cache_for(&self,scope:&str,expected:&str)->Result<Value,BackendError>{
        self.mgr.require_native_workers().map_err(|e|BackendError::unavailable(e.to_string()))?;
        let r=self.mgr.clear_kv_cache_for(scope,Some(expected));
        if r["ok"]==false{return Err(BackendError::with_body(409,"cache clear refused or incomplete",r));}Ok(r)
    }
    fn evict_kv_cache_for(&self,quota_mib:Option<i64>,expected:&str)->Result<Value,BackendError>{
        self.mgr.require_native_workers().map_err(|e|BackendError::unavailable(e.to_string()))?;
        if quota_mib.is_some_and(|q|!(0..=65536).contains(&q)){return Err(BackendError::bad_request("invalid cache quota"));}
        let mut r=self.mgr.evict_kv_cache_for(quota_mib.map(|q|q as u32),Some(expected));
        if r["ok"]==false{return Err(BackendError::with_body(409,"cache eviction refused or incomplete",r));}r["target_profile_id"]=json!(expected);Ok(r)
    }

    fn expand_kv_cache(&self, mib: Option<i64>) -> Result<Value, BackendError> {
        self.mgr.require_native_workers().map_err(|e|BackendError::unavailable(e.to_string()))?;
        let Some(target)=mib.filter(|v|(512..=65536).contains(v)) else{return Err(BackendError::bad_request("mib must be between 512 and 65536"));};let target=target as u32;
        self.mgr.expand_kv_cache(target).map_err(|e|BackendError::internal(e.to_string()))
    }

    fn expand_kv_cache_for(&self,mib:i64,expected:&str)->Result<Value,BackendError>{
        self.mgr.require_native_workers().map_err(|e|BackendError::unavailable(e.to_string()))?;
        if !(512..=65536).contains(&mib){return Err(BackendError::bad_request("invalid cache quota"));}
        self.mgr.expand_kv_cache_for(mib as u32,expected).map_err(|e|{
            if e.to_string().starts_with("active profile changed;"){BackendError::new(409,e.to_string())}
            else{BackendError::internal(e.to_string())}
        })
    }

    fn max_context_ceiling(&self) -> usize {
        self.mgr.active_context_window() as usize
    }

    fn prepare_route(&self, requested: Option<String>) -> BoxFuture<'_, Result<RouteLease, BackendError>> {
        Box::pin(async move {
            self.mgr.require_native_workers().map_err(|e|BackendError::unavailable(e.to_string()))?;
            let permit=self.admission.clone().try_acquire_owned().map_err(|_|BackendError::new(429,"model request queue full"))?;
            let read=self.router.clone().read_owned().await;
            let epoch=self.mgr.engine_generation();
            let current=self.mgr.active_model_path();
            let req=requested.as_deref().unwrap_or("MaxNova");
            let target=if req=="MaxNova" {
                if (self.mgr.is_running() || self.mgr.has_recoverable_ready_worker()) && !current.is_empty(){current.clone()} else {
                    // Do not silently choose a different model just because a client omitted its ID.
                    return Err(BackendError::unavailable("default model not loaded; select an ID from /v1/models"));
                }
            } else {
                Registry::new(&self.mgr.scan_models(),&self.mgr.get_profile_bindings_json(),if self.mgr.is_running(){&current}else{""}).resolve(req)?
            };
            let (guard,gen)=if target==current && self.mgr.is_running() && !self.mgr.is_loading() {
                (read,epoch)
            }else {
                drop(read);
                let write=self.router.clone().write_owned().await;
                if self.mgr.active_model_path()!=target || !self.mgr.is_running() {
                    let reload_mode = if req == "MaxNova" { self.mgr.active_profile().mode } else { "auto".into() };
                    self.mgr.start_service(Some(reload_mode),Some(target.clone())).await
                        .map_err(|e|BackendError::unavailable(format!("model load failed: {e}")))?;
                }
                let gen=self.mgr.engine_generation();
                if self.mgr.active_model_path()!=target || !self.mgr.is_running(){return Err(BackendError::new(409,"loaded model differed from requested model"));}
                (tokio::sync::OwnedRwLockWriteGuard::downgrade(write),gen)
            };
            if gen!=self.mgr.engine_generation() || target!=self.mgr.active_model_path(){return Err(BackendError::new(409,"model changed during routing"));}
            let id=Registry::new(&self.mgr.scan_models(),&self.mgr.get_profile_bindings_json(),&target).public_id(&target);
            Ok(RouteLease{model:id,generation:Some(gen),_guard:Some(guard),_permit:Some(permit)})
        })
    }

    fn prepare_count_route(&self,requested:Option<String>)->BoxFuture<'_,Result<RouteLease,BackendError>>{
        Box::pin(async move{
            self.mgr.require_native_workers().map_err(|e|BackendError::unavailable(e.to_string()))?;
            let permit=self.admission.clone().try_acquire_owned().map_err(|_|BackendError::new(429,"model request queue full"))?;
            let read=self.router.clone().read_owned().await;let epoch=self.mgr.engine_generation();let current=self.mgr.active_model_path();
            if current.is_empty()||!self.mgr.is_running()||self.mgr.is_loading(){return Err(BackendError::unavailable("token count requires active model tokenizer"));}
            let registry=Registry::new(&self.mgr.scan_models(),&self.mgr.get_profile_bindings_json(),&current);
            if let Some(id)=requested.as_deref().filter(|s|*s!="MaxNova"){if registry.resolve(id)?!=current{return Err(BackendError::new(422,"load requested model before exact token count; no implicit engine switch"));}}
            if epoch!=self.mgr.engine_generation()||current!=self.mgr.active_model_path(){return Err(BackendError::new(409,"model changed during count routing"));}
            Ok(RouteLease{model:registry.public_id(&current),generation:Some(epoch),_guard:Some(read),_permit:Some(permit)})
        })
    }
    fn native_grammar_supported(&self,expected:Option<u64>)->bool{self.mgr.native_grammar_ready(expected)}
    fn native_grammar_streaming_supported(&self,expected:Option<u64>)->bool{self.mgr.native_grammar_ready(expected)}
    fn prepare_route_with_constraint(&self,requested:Option<String>,native:bool)->BoxFuture<'_,Result<RouteLease,BackendError>> {
        if !native{return self.prepare_route(requested);}
        Box::pin(async move {
            self.mgr.require_native_workers().map_err(|e|BackendError::unavailable(e.to_string()))?;
            let permit=self.admission.clone().try_acquire_owned().map_err(|_|BackendError::new(429,"model request queue full"))?;
            let read=self.router.clone().read_owned().await;
            let epoch=self.mgr.engine_generation();let current=self.mgr.active_model_path();
            if !self.mgr.native_grammar_ready(Some(epoch)){return Err(BackendError::new(422,"current worker has no verified active native JGEN lab; start explicitly on loopback"));}
            let req=requested.as_deref().unwrap_or("MaxNova");
            if req!="MaxNova" {
                let target=Registry::new(&self.mgr.scan_models(),&self.mgr.get_profile_bindings_json(),&current).resolve(req)?;
                if target!=current{return Err(BackendError::new(422,"requested model is not the active JGEN-qualified artifact; no implicit reload"));}
            }
            if !self.mgr.native_grammar_ready(Some(epoch))||current!=self.mgr.active_model_path(){return Err(BackendError::new(409,"JGEN model changed during routing"));}
            let id=Registry::new(&self.mgr.scan_models(),&self.mgr.get_profile_bindings_json(),&current).public_id(&current);
            Ok(RouteLease{model:id,generation:Some(epoch),_guard:Some(read),_permit:Some(permit)})
        })
    }
    fn generation_matches(&self,expected:Option<u64>)->bool { expected==Some(self.mgr.engine_generation()) }
    fn count_tokens(&self, oai_req: &Value, enable_thinking: bool) -> Result<usize, BackendError> {
        self.mgr.require_native_workers().map_err(|e|BackendError::unavailable(e.to_string()))?;
        let raw_msgs = oai_req
            .get("messages")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        let chat_msgs = parse_chat_messages(&raw_msgs).map_err(|e|BackendError::bad_request(format!("invalid chat history: {e}")))?;
        if let Some(tok) = self.resolve_active_tokenizer() {
            let model_key = self.mgr.active_model_path();
            let opts = TemplateOptions {
                tools: oai_req
                    .get("tools")
                    .and_then(|v| v.as_array())
                    .cloned(),
                tool_choice: oai_req.get("tool_choice").cloned(),
                response_format: oai_req.get("response_format").cloned(),
                enable_thinking,
                reasoning_effort:crate::protocol::resolve_reasoning_effort(oai_req),
                qwen4_protocol: tok.vocab_size() >= 248_000 || model_key.to_ascii_lowercase().contains("qwen4"),
                ..Default::default()
            };
            encode_chat_messages_qwen(&tok,&chat_msgs,&opts).map(|ids|ids.len()).map_err(|e|BackendError::bad_request(format!("tokenizer validation failed: {e}")))
        } else {
            Err(BackendError::unavailable("active model tokenizer unavailable; not returning an estimate"))
        }
    }

    fn generate(&self, req: GenerateRequest) -> BoxFuture<'_, Result<GenerateHandle, BackendError>> {
        Box::pin(async move {
            self.mgr.require_native_workers().map_err(|e|BackendError::unavailable(e.to_string()))?;
            if !self.mgr.is_running() {
                if self.mgr.is_loading() {
                    return Err(BackendError::unavailable("模型正在加载中，请稍候…"));
                }
                return Err(BackendError::unavailable(
                    "推理服务尚未启动，请先在界面点击「启动服务」或调用 /api/service/start",
                ));
            }

            if !self.generation_matches(req.generation){return Err(BackendError::new(409,"model changed before dispatch"));}
            let dual=self.mgr.active_mode()=="dual_gguf";
            if dual&&(req.stream||req.ignore_eos||req.enable_thinking||!req.stop.is_empty()||!req.image_urls.is_empty()||!req.video_urls.is_empty()||req.native_json.is_some()){return Err(BackendError::new(422,"private OV59 dual worker is bounded text-only greedy, nonstreaming, no custom stop or grammar"));}
            if req.native_json.is_some()!=self.mgr.native_grammar_ready(req.generation){return Err(BackendError::new(422,"request requires a different explicit native worker; no fallback"));}
            if req.stream&&req.native_json.as_ref().is_some_and(|n|n.forced_tool.is_some()){return Err(BackendError::new(422,"native strict function calls require complete nonstreaming validation"));}
            let (cfg,active_model_key)=self.mgr.running_dispatch_snapshot(req.generation)
                .ok_or_else(||BackendError::new(409,"running profile/model generation changed before preprocessing"))?;
            let tok=self.get_or_load_tokenizer(&active_model_key)
                .ok_or_else(|| BackendError::internal("无法从当前模型加载真实词表分词器"))?;

            if let Some(ids)=req.prompt_token_ids.as_deref(){
                if !req.image_urls.is_empty()||!req.video_urls.is_empty(){return Err(BackendError::bad_request("raw prompt IDs cannot carry media frames"));}
                reject_raw_media_tokens(&tok,ids).map_err(|e|BackendError::bad_request(e.to_string()))?;
            }

            // Preprocess multimodal images, video keyframes, and audio in exact message order
            // using zero-Python `maxnova-vision` + Windows Media Foundation + SHA-256 VisionCache.
            let mut mrope_grids: Vec<(u32, u32, u32)> = Vec::new();
            let mut vimg_frames: Vec<Vec<u8>> = Vec::new();
            let mut n_img_list: Vec<usize> = Vec::new();
            let mut cached_imgs: usize = 0;

            let max_px = resolve_tier_px(&cfg.vision_res_tier);
            let mut expanded_messages: Vec<Value> = Vec::with_capacity(req.messages.len());
            for msg in &req.messages {
                let mut msg_clone = msg.clone();
                if let Some(parts) = msg.get("content").and_then(Value::as_array) {
                    let mut new_parts: Vec<Value> = Vec::with_capacity(parts.len());
                    for part in parts {
                        let Some(obj) = part.as_object() else {
                            new_parts.push(part.clone());
                            continue;
                        };
                        let ty = obj.get("type").and_then(Value::as_str).unwrap_or("");
                        if matches!(ty, "image_url" | "input_image") {
                            let src = obj
                                .get("image_url")
                                .and_then(|v| v.as_str().or_else(|| v.get("url").and_then(Value::as_str)))
                                .or_else(|| obj.get("url").and_then(Value::as_str))
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                                .ok_or_else(|| BackendError::bad_request("图片附件缺少有效的 image_url/url"))?;
                            let raw = load_image_source(src).map_err(|e| {
                                BackendError::bad_request(format!("图片解码失败: {e}"))
                            })?;
                            let res = self
                                .vision_cache
                                .get_or_patchify(&raw, max_px, &active_model_key, true)
                                .map_err(|e| {
                                    BackendError::bad_request(format!("视觉网格切分失败: {e}"))
                                })?;
                            if res.cached {
                                cached_imgs += 1;
                            }
                            mrope_grids.push((res.patches.grid_t, res.patches.grid_h, res.patches.grid_w));
                            n_img_list.push(res.patches.n_img);
                            vimg_frames.push(res.patches.pack_vimg_frame());
                            new_parts.push(part.clone());
                        } else if matches!(ty, "video_url" | "input_video") {
                            let src = obj
                                .get("video_url")
                                .and_then(|v| v.as_str().or_else(|| v.get("url").and_then(Value::as_str)))
                                .or_else(|| obj.get("input_video").and_then(|v| v.as_str().or_else(|| v.get("url").and_then(Value::as_str))))
                                .or_else(|| obj.get("url").and_then(Value::as_str))
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                                .ok_or_else(|| BackendError::bad_request("视频附件缺少有效的 video_url/url"))?;
                            let max_vframes = obj
                                .get("max_frames")
                                .and_then(Value::as_u64)
                                .map(|v| (v as usize).clamp(1, 12))
                                .unwrap_or(6);
                            let decoded = extract_video_keyframes(src, max_vframes).map_err(|e| {
                                BackendError::bad_request(format!("视频解码抽帧失败: {e}"))
                            })?;
                            let total_f = decoded.frames.len();
                            new_parts.push(json!({
                                "type": "text",
                                "text": format!("[视频附件 | 时长 {:.2}s | 已真实提取 {} 帧关键画面 ({})]", decoded.duration_sec, total_f, decoded.decoder)
                            }));
                            for (fi, frame) in decoded.frames.iter().enumerate() {
                                let png = rgb24_to_png_bytes(frame.width, frame.height, &frame.rgb24)
                                    .map_err(|e| BackendError::bad_request(format!("视频关键帧编码失败: {e}")))?;
                                let res = self
                                    .vision_cache
                                    .get_or_patchify(&png, max_px.min(672), &active_model_key, true)
                                    .map_err(|e| BackendError::bad_request(format!("视频帧视觉切分失败: {e}")))?;
                                if res.cached {
                                    cached_imgs += 1;
                                }
                                mrope_grids.push((res.patches.grid_t, res.patches.grid_h, res.patches.grid_w));
                                n_img_list.push(res.patches.n_img);
                                vimg_frames.push(res.patches.pack_vimg_frame());
                                new_parts.push(json!({
                                    "type": "text",
                                    "text": format!("[视频帧 {}/{} @ {:.2}s]", fi + 1, total_f, frame.timestamp_sec)
                                }));
                                new_parts.push(json!({
                                    "type": "image_url",
                                    "image_url": { "url": format!("video_frame_{fi}") }
                                }));
                            }
                        } else if matches!(ty, "input_audio" | "audio_url") || obj.contains_key("input_audio") || obj.contains_key("audio_url") {
                            let (src, fmt_hint): (&str, Option<&str>) = if let Some(ia) = obj.get("input_audio") {
                                let data = ia.get("data").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty())
                                    .ok_or_else(|| BackendError::bad_request("音频附件缺少 input_audio.data"))?;
                                let fmt = ia.get("format").and_then(Value::as_str);
                                (data, fmt)
                            } else {
                                let url = obj.get("audio_url")
                                    .and_then(|v| v.as_str().or_else(|| v.get("url").and_then(Value::as_str)))
                                    .or_else(|| obj.get("url").and_then(Value::as_str))
                                    .map(str::trim)
                                    .filter(|s| !s.is_empty())
                                    .ok_or_else(|| BackendError::bad_request("音频附件缺少有效的 audio_url/url"))?;
                                (url, None)
                            };
                            let asr = transcribe_audio_source(src, fmt_hint).map_err(|e| {
                                BackendError::bad_request(format!("音频解码与离线语音识别失败: {e}"))
                            })?;
                            let audio_text = if asr.transcript.is_empty() {
                                format!(
                                    "[音频附件 | 时长 {:.2}s | {}Hz {}ch | 响度 {:.1}dBFS | 引擎 {}]\n语音识别结果：（未检测到可识别的人声语音）",
                                    asr.duration_sec, asr.sample_rate, asr.channels, asr.rms_dbfs, asr.recognizer
                                )
                            } else {
                                format!(
                                    "[音频附件 | 时长 {:.2}s | {}Hz {}ch | 响度 {:.1}dBFS | 引擎 {} | 置信度 {:.2}]\n语音识别转写内容：{}",
                                    asr.duration_sec, asr.sample_rate, asr.channels, asr.rms_dbfs, asr.recognizer, asr.confidence, asr.transcript
                                )
                            };
                            new_parts.push(json!({ "type": "text", "text": audio_text }));
                        } else {
                            new_parts.push(part.clone());
                        }
                    }
                    if let Some(mobj) = msg_clone.as_object_mut() {
                        mobj.insert("content".into(), Value::Array(new_parts));
                    }
                }
                expanded_messages.push(msg_clone);
            }

            let (prompt_u32, prefix_cut): (Vec<u32>, usize) = if let Some(ids) = req.prompt_token_ids.clone() {
                (ids, 0)
            } else {
                let mut chat_msgs = parse_chat_messages(&expanded_messages).map_err(|e|BackendError::bad_request(format!("invalid chat history: {e}")))?;
                let forced=req.native_json.as_ref().and_then(|n|n.forced_tool.as_ref());
                if let Some(name)=forced {
                    let definition=req.tools.as_ref().and_then(|ts|ts.iter().find(|t|t.pointer("/function/name").or_else(||t.get("name")).and_then(Value::as_str)==Some(name.as_str()))).ok_or_else(||BackendError::bad_request("forced tool definition missing"))?;
                    chat_msgs.insert(0,ChatMessage::text("system",format!("Generate ONLY the JSON arguments object for the selected function `{name}`. The application will attach the function name and call ID; do not emit tool tags, prose or a wrapper. Tool definition: {}",definition)));
                }
                let opts = TemplateOptions {
                    tools: if forced.is_some(){None}else{req.tools.clone()},
                    tool_choice: if forced.is_some(){None}else{req.tool_choice.clone()},
                    response_format: req.response_format.clone(),
                    enable_thinking: req.enable_thinking,
                    reasoning_effort: req.reasoning_effort.clone(),
                    inline_vision_markers: !n_img_list.is_empty(),
                    qwen4_protocol: tok.vocab_size() >= 248_000 || active_model_key.to_ascii_lowercase().contains("qwen4"),
                    ..Default::default()
                };
                let (base_ids, cut)=encode_chat_messages_qwen_with_cuts(&tok,&chat_msgs,&opts).map_err(|e|BackendError::bad_request(format!("tokenizer validation failed: {e}")))?;
                if n_img_list.is_empty() {
                    (base_ids, cut)
                } else {
                    (inject_vision_pad_blocks_verified(&tok,&base_ids,&n_img_list).map_err(|e|BackendError::bad_request(format!("vision placeholder validation failed: {e}")))?, 0)
                }
            };

            let prompt_len = prompt_u32.len();
            let prompt_tail = tok.decode_with_options(&prompt_u32[prompt_len.saturating_sub(4)..], false);
            let prompt_opened_think = req.enable_thinking
                && req.native_json.is_none()
                && (prompt_u32.last().copied().is_some_and(|id| tok.token_id("<think>") == Some(id))
                    || prompt_tail.trim_end().ends_with("<think>"));
            if prompt_u32.iter().any(|&id|id as usize>=tok.vocab_size()) {return Err(BackendError::bad_request("token outside loaded vocabulary"));}
            let available=self.max_context_ceiling().saturating_sub(prompt_len).saturating_sub(if dual{16}else{0});
            let explicit=["max_tokens","max_completion_tokens","max_output_tokens"].iter().any(|k|req.raw_body.get(*k).is_some_and(|v|!v.is_null()));
            if available==0 || explicit && req.max_tokens>available {return Err(BackendError::bad_request("prompt plus requested generation exceeds loaded context window"));}
            let allowed_output=req.max_tokens.min(available);
            let prompt_ids: Vec<i32> = prompt_u32.iter().map(|&id| id as i32).collect();

            let s = &req.sampling;
            let num_f = |k: &str| s.get(k).and_then(|v| v.as_f64());
            let num_i = |k: &str| s.get(k).and_then(|v| v.as_i64());

            let eos_ids=if req.ignore_eos {Vec::new()} else {
                tok.verified_qwen_stop_ids().map_err(|e|BackendError::bad_request(
                    format!("loaded model EOS validation failed: {e}")))?
            };

            let core_req = GenRequest {
                request_id: Some(req.request_id.clone()),
                session_id: if req.session_key.is_empty() {
                    None
                } else {
                    Some(req.session_key.clone())
                },
                prompt_ids,
                eos_ids,
                max_tokens: allowed_output as u32,
                temperature: num_f("temperature"),
                top_p: num_f("top_p"),
                top_k: num_i("top_k").map(|v| v as i32),
                min_p: num_f("min_p"),
                repetition_penalty: num_f("repetition_penalty"),
                frequency_penalty: num_f("frequency_penalty"),
                presence_penalty: num_f("presence_penalty"),
                penalty_last_n: num_i("penalty_last_n").map(|v| v as i32),
                seed: num_i("seed"),
                script_filter: s
                    .get("script_filter")
                    .and_then(|v| v.as_str())
                    .map(|x| x.to_string()),
                relaxed_drafting: num_f("relaxed_drafting"),
                enable_thinking: req.enable_thinking,
                mrope_grids,
                vimg_frames,
                native_json:req.native_json.as_ref().map(|n|n.grammar.clone()),
                native_json_stream:req.stream&&req.native_json.is_some(),
                cache_prefix_tokens: prefix_cut,
                shared_prefix_tokens: prefix_cut,
            };

            let generation=req.generation.ok_or_else(||BackendError::new(409,"missing routed engine generation"))?;
            let mut core_rx = self.mgr.generate_stream_on_with_priority(core_req,generation,req.priority);
            let (tx, rx) = mpsc::channel::<GenerateEvent>(256);
            let tok_for_stream = tok.clone();
            let active_mode = self.mgr.active_mode();

            tokio::spawn(async move {
                let _ = tx
                    .send(GenerateEvent::PromptTokens {
                        prompt_tokens: prompt_len,
                    })
                    .await;
                let mut decoder = StreamingTokenDecoder::new(&tok_for_stream);
                let mut gen_count: usize = 0;
                let mut emit_open_think = prompt_opened_think;

                while let Some(ev) = core_rx.recv().await {
                    match ev {
                        GenEvent::Prefill { total, cached } => {
                            if let Some(reused) = cached {
                                if reused > 0 {
                                    let _ = tx
                                        .send(GenerateEvent::Resume {
                                            reused: reused as usize,
                                            prompt_tokens: total as usize,
                                        })
                                        .await;
                                }
                                let _ = tx
                                    .send(GenerateEvent::Prefill {
                                        read: total.saturating_sub(reused) as usize,
                                        total: total as usize,
                                        ms: 0.0,
                                        tok_s: 0.0,
                                    })
                                    .await;
                            }
                        }
                        GenEvent::TokenId { token_id, .. } => {
                            if token_id<0||token_id as usize>=tok_for_stream.vocab_size(){
                                let _=tx.send(GenerateEvent::Error{message:"native engine returned a token outside the selected vocabulary".into()}).await;
                                break; // dropping owned request stream cancels its producer
                            }
                            let tid = token_id as u32;
                            gen_count += 1;
                            let piece = decoder.push(tid);
                            if !piece.is_empty() {
                                if emit_open_think {
                                    emit_open_think = false;
                                    if !piece.trim_start().starts_with("<think>") {
                                        if tx
                                            .send(GenerateEvent::Token {
                                                token_id: None,
                                                text: "<think>".into(),
                                            })
                                            .await
                                            .is_err()
                                        {
                                            break;
                                        }
                                    }
                                }
                                if tx
                                    .send(GenerateEvent::Token {
                                        token_id: Some(tid),
                                        text: piece,
                                    })
                                    .await
                                    .is_err()
                                {
                                    break;
                                }
                            }
                        }
                        GenEvent::NativeJsonChunk{text,tokens_seen}=>{if tx.send(GenerateEvent::NativeJsonChunk{text,tokens_seen}).await.is_err(){break;}}
                        GenEvent::NativeJson{text}=>{
                            if tx.send(GenerateEvent::NativeJson{text}).await.is_err(){break;}
                        }
                        GenEvent::Done {
                            finish_reason,
                            timings,
                            cached_tokens,
                            completion_tokens,
                            prompt_tokens,
                        } => {
                            let tail = decoder.flush();
                            if !tail.is_empty() {
                                let _ = tx
                                    .send(GenerateEvent::Token {
                                        token_id: None,
                                        text: tail,
                                    })
                                    .await;
                            }
                            let metrics = DoneMetrics {
                                prompt_ms: timings.prefill_ms,
                                net_read_ms: timings.net_read_ms,
                                decode_ms: timings.decode_ms,
                                gen_n: if completion_tokens > 0 {
                                    completion_tokens as usize
                                } else {
                                    gen_count
                                },
                                prompt_n: if prompt_tokens > 0 {
                                    prompt_tokens as usize
                                } else {
                                    prompt_len
                                },
                                reused: cached_tokens as usize,
                                read_n: Some(
                                    (prompt_tokens as usize)
                                        .max(prompt_len)
                                        .saturating_sub(cached_tokens as usize),
                                ),
                                drafts_accepted: timings.drafts_accepted as usize,
                                drafts_offered: timings.drafts_offered as usize,
                                spec_mode: if timings.spec_mode.is_empty(){active_mode.clone()}else{timings.spec_mode.clone()},
                                kv_tier: if cached_tokens > 0 {
                                    "l1_prefix".to_string()
                                } else {
                                    "none".to_string()
                                },
                                finish_reason,
                                ..Default::default()
                            };
                            let _ = tx.send(GenerateEvent::Done { metrics }).await;
                            break;
                        }
                        GenEvent::Error { message } => {
                            let _ = tx.send(GenerateEvent::Error { message }).await;
                            break;
                        }
                    }
                }
            });

            let vision_meta = if !req.image_urls.is_empty() {
                Some(json!({
                    "images": req.image_urls.len(),
                    "cached_images": cached_imgs,
                    "visual_tokens": n_img_list.iter().sum::<usize>(),
                }))
            } else {
                None
            };

            Ok(GenerateHandle {
                rx,
                estimated_prompt_tokens: prompt_len,
                vision_meta,
            })
        })
    }

    // ── v6.1 Management hooks wired directly to EngineManager (engine_v61.rs) ─
    fn v61_set_device_mode(&self, device_mode: Option<&str>, smart_hw_switch: Option<bool>) -> Result<Value, BackendError> {
        self.mgr.set_device_mode(device_mode, smart_hw_switch).map_err(|e| BackendError::bad_request(e.to_string()))
    }
    fn v61_quick_switch_ctx(&self, expected_profile_id: &str, ctx_tokens: u32) -> Result<Value, BackendError> {
        self.mgr.quick_switch_ctx(expected_profile_id, ctx_tokens).map_err(|e| BackendError::new(409, e.to_string()))
    }
    fn v61_status(&self) -> Option<Value> { Some(self.mgr.status_v61()) }
    fn v61_telemetry(&self) -> Option<Value> { Some(self.mgr.telemetry_v61()) }
    fn v61_import_model(&self, path: &Path) -> Result<Value, BackendError> {
        self.mgr.import_model(path).map_err(|e| BackendError::bad_request(e.to_string()))
    }
    fn v62_bind_model_sidecar(&self, model: &Path, mmproj: Option<&Path>, dflash2: Option<&Path>) -> Result<Value, BackendError> {
        self.mgr.bind_model_sidecar(model, mmproj, dflash2).map_err(|e| BackendError::bad_request(e.to_string()))
    }
    fn v61_verify_model_integrity(&self, model_id: &str) -> Result<Value, BackendError> {
        self.mgr.verify_model_integrity(model_id).map_err(|e| BackendError::bad_request(e.to_string()))
    }
    fn v61_model_dirs_get(&self) -> Option<Value> { Some(self.mgr.model_dirs_get()) }
    fn v61_model_dirs_update(&self, action: &str, path: &str) -> Result<Value, BackendError> {
        self.mgr.model_dirs_update(action, path).map_err(|e| BackendError::bad_request(e.to_string()))
    }
    fn v61_download_list(&self) -> Option<Value> { Some(self.mgr.download_list()) }
    fn v61_download_start(&self, source: &str, repo_id: &str, filename: Option<&str>) -> Result<Value, BackendError> {
        self.mgr.download_start(source, repo_id, filename).map_err(|e| BackendError::bad_request(e.to_string()))
    }
    fn v61_download_start_json(&self, val: &Value) -> Result<Value, BackendError> {
        self.mgr.download_start_json(val).map_err(|e| BackendError::bad_request(e.to_string()))
    }
    fn v61_download_pause(&self, download_id: &str) -> Result<Value, BackendError> {
        self.mgr.download_pause(download_id).map_err(|e| BackendError::not_found(e.to_string()))
    }
    fn v61_download_resume(&self, download_id: &str) -> Result<Value, BackendError> {
        self.mgr.download_resume(download_id).map_err(|e| BackendError::bad_request(e.to_string()))
    }
    fn v61_download_cancel(&self, download_id: &str) -> Result<Value, BackendError> {
        self.mgr.download_cancel(download_id).map_err(|e| BackendError::not_found(e.to_string()))
    }
    fn v61_tuning_schema(&self) -> Option<Value> { Some(self.mgr.tuning_schema()) }
    fn v61_tuning_state(&self) -> Option<Value> { Some(self.mgr.tuning_state()) }
    fn v61_tuning_validate(&self, req: &Value) -> Option<Value> { Some(self.mgr.tuning_validate(req)) }
    fn v61_tuning_apply(&self, patch: &Value) -> Result<Value, BackendError> {
        self.mgr.tuning_apply(patch).map_err(|e| BackendError::new(409, e.to_string()))
    }
    fn v61_tuning_export(&self) -> Option<Value> { Some(self.mgr.tuning_export()) }
    fn v61_tuning_import(&self, payload: &Value) -> Result<Value, BackendError> {
        self.mgr.tuning_import(payload).map_err(|e| BackendError::bad_request(e.to_string()))
    }
    fn v61_agent_status(&self) -> Option<Value> { Some(self.mgr.agent_status_v61()) }
    fn v61_agent_connect(&self, client: &str) -> Option<Value> { Some(self.mgr.agent_connect(client)) }
    fn v61_agent_disconnect(&self, client: &str) -> Option<Value> { Some(self.mgr.agent_disconnect(client)) }
    fn v61_agent_readback(&self, client: &str) -> Option<Value> { Some(self.mgr.agent_readback(client)) }
    fn v61_agent_restore(&self, client: &str, backup: Option<&str>) -> Option<Value> { Some(self.mgr.agent_restore(client, backup)) }
    fn v61_agent_test(&self, client: &str) -> Option<Value> { Some(self.mgr.agent_test(client)) }
    fn v61_bench_history(&self) -> Option<Value> { Some(self.mgr.bench_history()) }
    fn v61_bench_start(&self, req: &Value) -> Result<Value, BackendError> {
        self.mgr.bench_start(req).map_err(|e| BackendError::bad_request(e.to_string()))
    }
    fn v61_bench_cancel(&self, run_id: &str) -> Option<Value> { Some(self.mgr.bench_cancel(run_id)) }
    fn v61_bench_delete(&self, run_id: &str) -> Result<Value, BackendError> {
        self.mgr.bench_delete(run_id).map_err(|e| BackendError::not_found(e.to_string()))
    }
    fn v61_bench_export(&self) -> Option<Value> { Some(self.mgr.bench_export()) }
    fn v61_logs_query(&self, source: Option<&str>, search: Option<&str>, limit: usize) -> Option<Value> {
        Some(self.mgr.logs_query(source, search, limit))
    }
    fn v61_logs_export(&self) -> Option<Value> { Some(self.mgr.logs_export()) }
    fn v61_logs_rotate(&self) -> Option<Value> { Some(self.mgr.logs_rotate()) }
    fn v61_settings_get(&self) -> Option<Value> { Some(self.mgr.settings_get()) }
    fn v61_settings_set(&self, patch: &Value) -> Result<Value, BackendError> {
        self.mgr.settings_set(patch).map_err(|e| BackendError::bad_request(e.to_string()))
    }
    fn v61_system_env_check(&self) -> Option<Value> { Some(self.mgr.system_env_check()) }
    fn v61_system_version(&self) -> Option<Value> { Some(self.mgr.system_version()) }
    fn v61_system_backup_create(&self) -> Result<Value, BackendError> {
        self.mgr.system_backup_create().map_err(|e| BackendError::internal(e.to_string()))
    }
    fn v61_system_backup_list(&self) -> Option<Value> { Some(self.mgr.system_backup_list()) }
    fn v61_system_backup_restore(&self, name: &str) -> Result<Value, BackendError> {
        self.mgr.system_backup_restore(name).map_err(|e| BackendError::bad_request(e.to_string()))
    }
}

/// Resolve the repository root containing `mte-hip-engine/` and `basalt-twin-lab/` from exe or cwd.
pub fn resolve_repo_root(explicit_web_dir: Option<&Path>) -> PathBuf {
    if let Some(wd) = explicit_web_dir {
        if let Some(parent) = wd.parent().and_then(|p| p.parent()) {
            if parent.join("mte-hip-engine").is_dir() {
                return parent.to_path_buf();
            }
        }
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent().map(|p| p.to_path_buf());
        for _ in 0..6 {
            if let Some(dir) = cur {
                candidates.push(dir.clone());
                cur = dir.parent().map(|p| p.to_path_buf());
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let mut cur = Some(cwd);
        for _ in 0..5 {
            if let Some(dir) = cur {
                candidates.push(dir.clone());
                cur = dir.parent().map(|p| p.to_path_buf());
            }
        }
    }
    for c in &candidates {
        if c.join("mte-hip-engine").join("fusion-v5").is_dir()
            || c.join("basalt-twin-lab").is_dir()
            || c.join("mte-hip-engine").join("web").is_dir()
        {
            return c.clone();
        }
    }
    candidates
        .into_iter()
        .next()
        .unwrap_or_else(|| PathBuf::from("."))
}
