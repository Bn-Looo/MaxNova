//! Production adapter wiring `maxnova-core::EngineManager` + `maxnova-tok::Tokenizer`
//! + `maxnova-vision::VisionCache` into `maxnova-server::CoreBackend`.
//! Zero Python, zero mock fallback when an engine/model is configured.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use maxnova_core::{EngineManager, GenEvent, GenRequest, ENGINE_NAME, ENGINE_VERSION};
use maxnova_tok::{
    format_chat_messages_qwen, inject_vision_pad_blocks, ChatMessage, StreamingTokenDecoder,
    TemplateOptions, Tokenizer,
};
use maxnova_vision::{load_image_source, resolve_tier_px, VisionCache};
use parking_lot::Mutex;
use serde_json::{json, Value};
use tokio::sync::mpsc;

use crate::backend::{
    BackendError, BoxFuture, CoreBackend, DoneMetrics, GenerateEvent, GenerateHandle,
    GenerateRequest,
};
use crate::protocol::estimate_tokens;

pub struct EngineManagerBackend {
    pub mgr: Arc<EngineManager>,
    tokenizers: Mutex<HashMap<String, Arc<Tokenizer>>>,
    vision_cache: Arc<VisionCache>,
}

impl EngineManagerBackend {
    pub fn new(mgr: Arc<EngineManager>) -> Self {
        Self {
            mgr,
            tokenizers: Mutex::new(HashMap::new()),
            vision_cache: Arc::new(VisionCache::new(64)),
        }
    }

    pub fn manager(&self) -> &Arc<EngineManager> {
        &self.mgr
    }

    /// Lazily load and cache the real GGUF / `.basalt` tokenizer for a model path.
    fn get_or_load_tokenizer(&self, model_path: &str) -> Option<Arc<Tokenizer>> {
        if model_path.is_empty() || !Path::new(model_path).is_file() {
            return None;
        }
        {
            let map = self.tokenizers.lock();
            if let Some(t) = map.get(model_path) {
                return Some(t.clone());
            }
        }
        match Tokenizer::from_model_path(model_path) {
            Ok(tok) => {
                let arc = Arc::new(tok);
                self.tokenizers
                    .lock()
                    .insert(model_path.to_string(), arc.clone());
                Some(arc)
            }
            Err(_) => None,
        }
    }

    fn resolve_active_tokenizer(&self) -> Option<Arc<Tokenizer>> {
        let cur = self.mgr.active_model_path();
        if let Some(t) = self.get_or_load_tokenizer(&cur) {
            return Some(t);
        }
        let prof = self.mgr.active_profile();
        if let Some(t) = self.get_or_load_tokenizer(&prof.model_path) {
            return Some(t);
        }
        for m in self.mgr.scan_models() {
            if let Some(t) = self.get_or_load_tokenizer(&m.path) {
                return Some(t);
            }
        }
        None
    }

    fn parse_chat_messages(raw: &[Value]) -> Vec<ChatMessage> {
        raw.iter()
            .filter_map(|v| {
                if let Ok(m) = serde_json::from_value::<ChatMessage>(v.clone()) {
                    Some(m)
                } else {
                    let role = v
                        .get("role")
                        .and_then(|x| x.as_str())
                        .unwrap_or("user")
                        .to_string();
                    let content = v.get("content").cloned().unwrap_or(Value::String(String::new()));
                    Some(ChatMessage {
                        role,
                        content,
                        tool_calls: None,
                        tool_call_id: v
                            .get("tool_call_id")
                            .and_then(|x| x.as_str())
                            .map(|s| s.to_string()),
                        reasoning_content: v
                            .get("reasoning_content")
                            .and_then(|x| x.as_str())
                            .map(|s| s.to_string()),
                    })
                }
            })
            .collect()
    }
}

impl CoreBackend for EngineManagerBackend {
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
            .unwrap_or_else(|| "MaxNova-Qwen4-35B-A3B".to_string())
    }

    fn is_loading(&self) -> bool {
        self.mgr.is_loading()
    }

    fn is_alive(&self) -> bool {
        self.mgr.is_running()
    }

    fn get_ping(&self) -> Value {
        let loading = self.mgr.is_loading();
        let alive = self.mgr.is_running();
        json!({
            "ok": true,
            "engine": ENGINE_NAME,
            "version": ENGINE_VERSION,
            "semver": maxnova_core::SEMVER,
            "runtime": "rust-native",
            "service_state": if loading { "loading" } else if alive { "running" } else { "stopped" },
        })
    }

    fn get_health(&self) -> (u16, Value) {
        let loading = self.mgr.is_loading();
        let alive = !loading && self.mgr.is_running();
        let status = if alive { 200 } else { 503 };
        let body = json!({
            "engine": ENGINE_NAME,
            "version": ENGINE_VERSION,
            "status": if alive { "ok" } else if loading { "loading" } else { "stopped" },
            "mode": self.mgr.active_mode(),
            "model": self.model_name(),
        });
        (status, body)
    }

    fn get_v1_models(&self) -> Value {
        let mut data = vec![json!({
            "id": self.model_name(),
            "object": "model",
            "owned_by": ENGINE_NAME,
        })];
        for m in self.mgr.scan_models() {
            let id = m.name.clone();
            if !data.iter().any(|d| d.get("id").and_then(|v| v.as_str()) == Some(id.as_str())) {
                data.push(json!({
                    "id": id,
                    "object": "model",
                    "owned_by": ENGINE_NAME,
                }));
            }
        }
        json!({ "object": "list", "data": data })
    }

    fn get_models(&self) -> Value {
        json!({
            "models": self.mgr.scan_models(),
            "mode": self.mgr.active_mode(),
        })
    }

    fn get_telemetry(&self) -> Value {
        self.mgr.get_telemetry_json()
    }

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
        }
        st
    }

    fn stop_service(&self) -> BoxFuture<'_, Result<Value, BackendError>> {
        Box::pin(async move {
            self.mgr.stop_service().await;
            Ok(json!({
                "ok": true,
                "service_state": "stopped",
                "status": "stopped",
            }))
        })
    }

    fn start_service(&self, body: Value) -> BoxFuture<'_, Result<Value, BackendError>> {
        Box::pin(async move {
            if let Some(pid) = body.get("profile_id").and_then(|v| v.as_str()) {
                if !pid.trim().is_empty() {
                    let _ = self.mgr.activate_profile(pid.trim());
                }
            }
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
            let sync_wait = body
                .get("wait")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            if sync_wait {
                self.mgr
                    .start_service(mode_override, model_override)
                    .await
                    .map_err(|e| BackendError::internal(e.to_string()))?;
                Ok(json!({
                    "ok": true,
                    "service_state": "running",
                    "mode": self.mgr.active_mode(),
                }))
            } else {
                let mgr = self.mgr.clone();
                tokio::spawn(async move {
                    let _ = mgr.start_service(mode_override, model_override).await;
                });
                Ok(json!({
                    "ok": true,
                    "service_state": "loading",
                    "mode": self.mgr.active_mode(),
                }))
            }
        })
    }

    fn cancel_request(&self, _request_id: &str) -> Result<bool, BackendError> {
        Ok(self.mgr.cancel_active())
    }

    fn save_profile(&self, body: Value) -> Result<Value, BackendError> {
        let profile_val = body.get("profile").cloned().unwrap_or(body.clone());
        let saved = self
            .mgr
            .save_profile(&profile_val)
            .map_err(|e| BackendError::bad_request(e.to_string()))?;
        let activate = body.get("activate").and_then(|v| v.as_bool()).unwrap_or(false);
        if activate {
            if let Some(id) = saved
                .get("profile")
                .and_then(|p| p.get("id"))
                .and_then(|v| v.as_str())
                .or_else(|| saved.get("id").and_then(|v| v.as_str()))
            {
                let _ = self.mgr.activate_profile(id);
            }
        }
        let apply_reload = body
            .get("apply_reload")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let reloaded = if apply_reload {
            let mgr = self.mgr.clone();
            tokio::spawn(async move {
                let _ = mgr.start_service(None, None).await;
            });
            true
        } else {
            false
        };
        let prof_obj = saved.get("profile").cloned().unwrap_or_else(|| saved.clone());
        let all = self.mgr.get_profiles_json();
        Ok(json!({
            "ok": true,
            "profile": prof_obj,
            "profiles": all.get("profiles").cloned().unwrap_or_else(|| json!([])),
            "active_profile_id": all.get("active_profile_id").cloned().unwrap_or_else(|| json!("")),
            "reloaded": reloaded,
        }))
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
        let reloaded = if apply_reload && self.mgr.is_running() {
            let mgr = self.mgr.clone();
            tokio::spawn(async move {
                let _ = mgr.start_service(None, None).await;
            });
            true
        } else {
            false
        };
        if let Some(obj) = res.as_object_mut() {
            obj.insert("reloaded".into(), json!(reloaded));
        }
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
        Ok(self.mgr.agent_configure(target))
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
            let res = self.mgr.update_config_json(&body);
            let apply_reload = body
                .get("apply_reload")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            if apply_reload && self.mgr.is_running() {
                let mgr = self.mgr.clone();
                tokio::spawn(async move {
                    let _ = mgr.start_service(None, None).await;
                });
            }
            Ok(res)
        })
    }

    fn switch_mode(&self, body: Value) -> BoxFuture<'_, Result<Value, BackendError>> {
        Box::pin(async move {
            let mode = body
                .get("mode")
                .and_then(|v| v.as_str())
                .unwrap_or("auto")
                .to_string();
            let sync_wait = body
                .get("wait")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            if sync_wait {
                self.mgr
                    .switch_mode(&mode)
                    .await
                    .map_err(|e| BackendError::internal(e.to_string()))?;
                Ok(json!({ "ok": true, "mode": self.mgr.active_mode() }))
            } else {
                let mgr = self.mgr.clone();
                let m = mode.clone();
                tokio::spawn(async move {
                    let _ = mgr.switch_mode(&m).await;
                });
                Ok(json!({ "ok": true, "mode": mode, "service_state": "loading" }))
            }
        })
    }

    fn load_model(&self, body: Value) -> BoxFuture<'_, Result<Value, BackendError>> {
        Box::pin(async move {
            let model_path = body
                .get("model")
                .or_else(|| body.get("model_path"))
                .and_then(|v| v.as_str())
                .ok_or_else(|| BackendError::bad_request("missing model path"))?
                .to_string();
            let mode = body
                .get("mode")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());
            let sync_wait = body
                .get("wait")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            if sync_wait {
                self.mgr
                    .load_model(&model_path, mode.as_deref())
                    .await
                    .map_err(|e| BackendError::internal(e.to_string()))?;
                Ok(json!({ "ok": true, "model": model_path, "service_state": "running" }))
            } else {
                let mgr = self.mgr.clone();
                let mp = model_path.clone();
                tokio::spawn(async move {
                    let _ = mgr.load_model(&mp, mode.as_deref()).await;
                });
                Ok(json!({ "ok": true, "model": model_path, "service_state": "loading" }))
            }
        })
    }

    fn clear_kv_cache(&self, scope: &str) -> Result<Value, BackendError> {
        Ok(self.mgr.clear_kv_cache(scope))
    }

    fn evict_kv_cache(&self, quota_mib: Option<i64>) -> Result<Value, BackendError> {
        Ok(self.mgr.evict_kv_cache(quota_mib.map(|q| q.max(0) as u32)))
    }

    fn expand_kv_cache(&self, mib: Option<i64>) -> Result<Value, BackendError> {
        let target = mib.unwrap_or(4096).clamp(512, 65536) as u32;
        Ok(self.mgr.expand_kv_cache(target))
    }

    fn max_context_ceiling(&self) -> usize {
        self.mgr.active_context_window().max(8192) as usize
    }

    fn count_tokens(&self, oai_req: &Value, enable_thinking: bool) -> Result<usize, BackendError> {
        let raw_msgs = oai_req
            .get("messages")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        let chat_msgs = Self::parse_chat_messages(&raw_msgs);
        let opts = TemplateOptions {
            tools: oai_req
                .get("tools")
                .and_then(|v| v.as_array())
                .cloned(),
            tool_choice: oai_req.get("tool_choice").cloned(),
            response_format: oai_req.get("response_format").cloned(),
            enable_thinking,
            ..Default::default()
        };
        let rendered = format_chat_messages_qwen(&chat_msgs, &opts);
        if let Some(tok) = self.resolve_active_tokenizer() {
            Ok(tok.encode(&rendered).len())
        } else {
            Ok(estimate_tokens(&rendered))
        }
    }

    fn generate(&self, req: GenerateRequest) -> BoxFuture<'_, Result<GenerateHandle, BackendError>> {
        Box::pin(async move {
            if !self.mgr.is_running() {
                if self.mgr.is_loading() {
                    return Err(BackendError::unavailable("模型正在加载中，请稍候…"));
                }
                return Err(BackendError::unavailable(
                    "推理服务尚未启动，请先在界面点击「启动服务」或调用 /api/service/start",
                ));
            }

            let tok = self
                .resolve_active_tokenizer()
                .ok_or_else(|| BackendError::internal("无法从当前模型加载真实词表分词器"))?;

            let cfg = self.mgr.runtime_config();
            let active_model_key = self.mgr.active_model_path();

            // Preprocess multimodal images using zero-Python `maxnova-vision` + SHA-256 VisionCache
            let mut mrope_grids: Vec<(u32, u32, u32)> = Vec::new();
            let mut vimg_frames: Vec<Vec<u8>> = Vec::new();
            let mut n_img_list: Vec<usize> = Vec::new();
            let mut cached_imgs: usize = 0;

            if !req.image_urls.is_empty() {
                let max_px = resolve_tier_px(&cfg.vision_res_tier);
                for src in &req.image_urls {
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
                }
            }

            let prompt_u32: Vec<u32> = if let Some(ids) = req.prompt_token_ids.clone() {
                ids
            } else {
                let chat_msgs = Self::parse_chat_messages(&req.messages);
                let opts = TemplateOptions {
                    tools: req.tools.clone(),
                    tool_choice: req.tool_choice.clone(),
                    response_format: req.response_format.clone(),
                    enable_thinking: req.enable_thinking,
                    reasoning_effort: req.reasoning_effort.clone(),
                    inline_vision_markers: !n_img_list.is_empty(),
                    ..Default::default()
                };
                let rendered = format_chat_messages_qwen(&chat_msgs, &opts);
                let base_ids = tok.encode(&rendered);
                if n_img_list.is_empty() {
                    base_ids
                } else {
                    inject_vision_pad_blocks(&base_ids, &n_img_list, None, None, None)
                }
            };

            let prompt_len = prompt_u32.len();
            let prompt_ids: Vec<i32> = prompt_u32.iter().map(|&id| id as i32).collect();

            let s = &req.sampling;
            let num_f = |k: &str| s.get(k).and_then(|v| v.as_f64());
            let num_i = |k: &str| s.get(k).and_then(|v| v.as_i64());

            let mut eos_ids = vec![248044i32, 248046i32];
            if let Some(eid) = tok.token_id("<|im_end|>") {
                if !eos_ids.contains(&(eid as i32)) {
                    eos_ids.push(eid as i32);
                }
            }
            if let Some(eid) = tok.token_id("<|endoftext|>") {
                if !eos_ids.contains(&(eid as i32)) {
                    eos_ids.push(eid as i32);
                }
            }
            if req.ignore_eos {
                eos_ids.clear();
            }

            let core_req = GenRequest {
                request_id: Some(req.request_id.clone()),
                session_id: if req.session_key.is_empty() {
                    None
                } else {
                    Some(req.session_key.clone())
                },
                prompt_ids,
                eos_ids,
                max_tokens: req.max_tokens.max(1) as u32,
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
            };

            let mut core_rx = self.mgr.generate_stream(core_req);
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

                while let Some(ev) = core_rx.recv().await {
                    match ev {
                        GenEvent::Prefill { total, cached } => {
                            if cached > 0 {
                                let _ = tx
                                    .send(GenerateEvent::Resume {
                                        reused: cached as usize,
                                        prompt_tokens: total as usize,
                                    })
                                    .await;
                            }
                            let _ = tx
                                .send(GenerateEvent::Prefill {
                                    read: total.saturating_sub(cached) as usize,
                                    total: total as usize,
                                    ms: 0.0,
                                    tok_s: 0.0,
                                })
                                .await;
                        }
                        GenEvent::TokenId { token_id, .. } => {
                            if token_id < 0 {
                                continue;
                            }
                            let tid = token_id as u32;
                            gen_count += 1;
                            let piece = decoder.push(tid);
                            if !piece.is_empty() {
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
                                spec_mode: active_mode.clone(),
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
