//! CoreBackend trait & types decoupling HTTP/SSE server from EngineManager.
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use tokio::sync::mpsc;

/// Boxed `Send` future alias so `Arc<dyn CoreBackend>` is object-safe without `async-trait`.
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Structured error returned by `CoreBackend` methods, mapped directly to HTTP status + JSON.
#[derive(Debug, Clone)]
pub struct BackendError {
    pub status: u16,
    pub message: String,
    pub body: Option<Value>,
}

impl BackendError {
    pub fn new(status: u16, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
            body: None,
        }
    }

    pub fn with_body(status: u16, message: impl Into<String>, body: Value) -> Self {
        Self {
            status,
            message: message.into(),
            body: Some(body),
        }
    }

    pub fn bad_request(message: impl Into<String>) -> Self {
        Self::new(400, message)
    }

    pub fn not_found(message: impl Into<String>) -> Self {
        Self::new(404, message)
    }

    pub fn unavailable(message: impl Into<String>) -> Self {
        Self::new(503, message)
    }

    pub fn internal(message: impl Into<String>) -> Self {
        Self::new(500, message)
    }

    pub fn to_json(&self) -> Value {
        if let Some(ref b) = self.body {
            b.clone()
        } else {
            json!({ "error": self.message })
        }
    }
}

/// Metrics returned at the end of a generation stream.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DoneMetrics {
    pub prompt_ms: f64,
    pub net_read_ms: f64,
    pub decode_ms: f64,
    pub gen_n: usize,
    pub prompt_n: usize,
    pub reused: usize,
    pub read_n: Option<usize>,
    pub drafts_accepted: usize,
    pub drafts_offered: usize,
    pub expert_hits: usize,
    pub expert_lookups: usize,
    pub file_reads: usize,
    pub offloaded: usize,
    pub windows: usize,
    pub spec_mode: String,
    pub kv_tier: String,
    pub finish_reason: String,
}

impl DoneMetrics {
    pub fn to_done_value(&self) -> Value {
        json!({
            "prompt_ms": self.prompt_ms,
            "net_read_ms": self.net_read_ms,
            "decode_ms": self.decode_ms,
            "gen_n": self.gen_n,
            "prompt_n": self.prompt_n,
            "reused": self.reused,
            "read_n": self.read_n,
            "drafts_accepted": self.drafts_accepted,
            "drafts_offered": self.drafts_offered,
            "expert_hits": self.expert_hits,
            "expert_lookups": self.expert_lookups,
            "file_reads": self.file_reads,
            "offloaded": self.offloaded,
            "windows": self.windows,
            "spec_mode": if self.spec_mode.is_empty() { "unknown" } else { &self.spec_mode },
            "kv_tier": if self.kv_tier.is_empty() { "none" } else { &self.kv_tier },
            "finish": if self.finish_reason.is_empty() { "stop" } else { &self.finish_reason },
        })
    }
}

/// Events streamed from `CoreBackend::generate`.
#[derive(Debug, Clone)]
pub enum GenerateEvent {
    PromptTokens {
        prompt_tokens: usize,
    },
    Resume {
        reused: usize,
        prompt_tokens: usize,
    },
    Prefill {
        read: usize,
        total: usize,
        ms: f64,
        tok_s: f64,
    },
    Token {
        token_id: Option<u32>,
        text: String,
    },
    /// Only emitted after real native JGEN raw UTF-8 terminal receipt.
    NativeJson { text:String },
    NativeJsonChunk { text:String,tokens_seen:u64 },
    ToolCall {
        id: String,
        name: String,
        arguments: String,
    },
    Done {
        metrics: DoneMetrics,
    },
    Error {
        message: String,
    },
}

/// Normalized generation request handed to `CoreBackend::generate`.
#[derive(Debug, Clone)]
pub struct GenerateRequest {
    pub request_id: String,
    pub protocol: String,
    pub generation: Option<u64>,
    pub priority: i8,
    pub model: Option<String>,
    pub messages: Vec<Value>,
    pub prompt_token_ids: Option<Vec<u32>>,
    pub tools: Option<Vec<Value>>,
    pub tool_choice: Option<Value>,
    pub response_format: Option<Value>,
    pub native_json: Option<crate::gateway_contract::NativeRequest>,
    pub max_tokens: usize,
    pub stream: bool,
    pub ignore_eos: bool,
    pub stop: Vec<String>,
    pub sampling: Value,
    pub enable_thinking: bool,
    pub reasoning_effort: String,
    pub session_key: String,
    pub image_urls: Vec<String>,
    pub video_urls: Vec<String>,
    pub prediction: Option<crate::structured_output::PredictionSpec>,
    pub raw_body: Value,
}

/// Pins an admitted model identity until HTTP/SSE completion. Core also checks the
/// epoch on dispatch, so desktop controls cannot cause stale-tokenizer execution.
pub struct RouteLease {
    pub model: String,
    pub generation: Option<u64>,
    pub(crate) _guard: Option<tokio::sync::OwnedRwLockReadGuard<()>>,
    pub(crate) _permit: Option<tokio::sync::OwnedSemaphorePermit>,
}

/// Active generation event stream returned by `CoreBackend::generate`.
pub struct GenerateHandle {
    pub rx: mpsc::Receiver<GenerateEvent>,
    pub estimated_prompt_tokens: usize,
    pub vision_meta: Option<Value>,
}

/// Server configuration passed to `build_router` / `serve_loopback`.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub port: u16,
    pub web_dir: PathBuf,
    pub engine_name: String,
    pub version: String,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            port: 18080,
            web_dir: PathBuf::from("web"),
            engine_name: "MaxNova".to_string(),
            version: format!("MaxNova v{}", env!("CARGO_PKG_VERSION")),
        }
    }
}

/// Abstraction implemented by `maxnova-core::EngineManager` (or a mock in tests).
/// Every route in `maxnova-server` delegates state and inference strictly through this trait.
pub trait CoreBackend: Send + Sync + 'static {
    // ── Identity & Readiness ──────────────────────────────────────────────
    fn engine_name(&self) -> &str {
        "MaxNova"
    }
    fn version(&self) -> &str {
        maxnova_core::ENGINE_VERSION
    }
    fn active_mode(&self) -> String;
    fn model_name(&self) -> String;
    fn is_loading(&self) -> bool;
    fn is_alive(&self) -> bool;
    fn record_client_handshake(&self) {}
    fn control_plane_only(&self)->bool {false}
    /// Separate local-only raw-token continuous LAB. Ordinary backend mocks
    /// and LAN never gain this authority by implementing ordinary inference.
    fn private_continuous(&self)->Option<&dyn crate::continuous_routes::PrivateContinuousBackend>{None}

    // ── GET Control / Status / Telemetry / Logs / History ─────────────────
    fn get_ping(&self) -> Value;
    fn get_health(&self) -> (u16, Value);
    fn get_v1_models(&self) -> Value;
    fn get_models(&self) -> Value;
    fn rescan_models(&self) -> Value {
        self.get_models()
    }
    fn get_telemetry(&self) -> Value;
    fn get_profiles(&self) -> Value;
    fn operation_status(&self,_id:&str) -> Result<Value,BackendError> { Err(BackendError::not_found("unknown operation")) }
    fn get_config(&self) -> Value;
    fn get_agent_status(&self) -> Value;
    fn get_queue_status(&self) -> Value;
    fn get_vision_status(&self) -> Value;
    fn get_kv_cache_status(&self) -> Value;
    fn get_history(&self) -> Value;
    fn get_logs(&self) -> Value;
    fn get_status(&self, port: u16) -> Value;

    // ── POST Control / Lifecycle / Config / Profiles / Cache ──────────────
    fn stop_service(&self) -> BoxFuture<'_, Result<Value, BackendError>>;
    fn start_service(&self, body: Value) -> BoxFuture<'_, Result<Value, BackendError>>;
    fn cancel_request(&self, request_id: &str) -> Result<bool, BackendError>;
    fn save_profile(&self, body: Value) -> Result<Value, BackendError>;
    fn activate_profile(&self, body: Value) -> Result<Value, BackendError>;
    fn delete_profile(&self, body: Value) -> Result<Value, BackendError>;
    fn configure_agent(&self, body: Value) -> Result<Value, BackendError>;
    fn update_preferences(&self, body: Value) -> Result<Value, BackendError>;
    fn clear_history(&self) -> Result<Value, BackendError>;
    fn update_config(&self, body: Value) -> BoxFuture<'_, Result<Value, BackendError>>;
    fn switch_mode(&self, body: Value) -> BoxFuture<'_, Result<Value, BackendError>>;
    fn load_model(&self, body: Value) -> BoxFuture<'_, Result<Value, BackendError>>;
    fn clear_kv_cache(&self, scope: &str) -> Result<Value, BackendError>;
    fn evict_kv_cache(&self, quota_mib: Option<i64>) -> Result<Value, BackendError>;
    fn clear_kv_cache_for(&self,_scope:&str,_expected:&str)->Result<Value,BackendError>{Err(BackendError::bad_request("backend does not support profile-bound cache clear"))}
    fn evict_kv_cache_for(&self,_quota_mib:Option<i64>,_expected:&str)->Result<Value,BackendError>{Err(BackendError::bad_request("backend does not support profile-bound cache eviction"))}
    fn expand_kv_cache(&self, mib: Option<i64>) -> Result<Value, BackendError>;
    fn expand_kv_cache_for(&self,_mib:i64,_expected:&str)->Result<Value,BackendError>{Err(BackendError::bad_request("backend does not support profile-bound cache expansion"))}

    // ── Optional hooks for telemetry/history recording after inference ────
    fn record_timings(&self, _timings: &Value, _mode: &str, _model: &str, _sampling: &Value) {}
    fn log_event(&self, _msg: &str) {}
    fn max_context_ceiling(&self) -> usize {
        1_048_576
    }

    // ── Token Counting & Generation ───────────────────────────────────────
    fn prepare_route(&self, requested: Option<String>) -> BoxFuture<'_, Result<RouteLease,BackendError>> {
        Box::pin(async move {
            let model=self.model_name();
            if requested.as_deref().is_some_and(|v|v!="MaxNova" && v!=model) {return Err(BackendError::not_found("unknown model"));}
            if !self.is_alive() || self.is_loading() {return Err(BackendError::unavailable("engine not ready"));}
            Ok(RouteLease{model,generation:None,_guard:None,_permit:None})
        })
    }
    fn prepare_count_route(&self,requested:Option<String>)->BoxFuture<'_,Result<RouteLease,BackendError>>{self.prepare_route(requested)}
    fn native_grammar_supported(&self,_generation:Option<u64>)->bool{false}
    fn native_grammar_streaming_supported(&self,_generation:Option<u64>)->bool{false}
    fn prepare_route_with_constraint(&self,requested:Option<String>,native:bool)->BoxFuture<'_,Result<RouteLease,BackendError>> {
        Box::pin(async move {if native&&!self.native_grammar_supported(None){return Err(BackendError::new(422,"native token-constrained grammar is not confirmed on the current worker"));}let route=self.prepare_route(requested).await?;if native&&!self.native_grammar_supported(route.generation){return Err(BackendError::new(422,"native JGEN route not confirmed"));}Ok(route)})
    }
    fn generation_matches(&self,expected:Option<u64>)->bool {expected.is_none()}
    fn count_tokens(&self, oai_req: &Value, enable_thinking: bool) -> Result<usize, BackendError>;
    fn generate(&self, req: GenerateRequest) -> BoxFuture<'_, Result<GenerateHandle, BackendError>>;

    // ── v6.1 Management hooks (default-implemented so mocks keep compiling) ─
    fn v61_set_device_mode(&self, _device_mode: Option<&str>, _smart_hw_switch: Option<bool>) -> Result<Value, BackendError> {
        Err(BackendError::new(501, "v61_set_device_mode not implemented"))
    }
    fn v61_quick_switch_ctx(&self, _expected_profile_id: &str, _ctx_tokens: u32) -> Result<Value, BackendError> {
        Err(BackendError::new(501, "v61_quick_switch_ctx not implemented"))
    }
    fn v61_status(&self) -> Option<Value> { None }
    fn v61_telemetry(&self) -> Option<Value> { None }
    fn v61_import_model(&self, _path: &std::path::Path) -> Result<Value, BackendError> {
        Err(BackendError::new(501, "v61_import_model not implemented"))
    }
    fn v62_bind_model_sidecar(
        &self,
        _model: &std::path::Path,
        _mmproj: Option<&std::path::Path>,
        _dflash2: Option<&std::path::Path>,
    ) -> Result<Value, BackendError> {
        Err(BackendError::new(501, "v62_bind_model_sidecar not implemented"))
    }
    fn v61_verify_model_integrity(&self, _model_id: &str) -> Result<Value, BackendError> {
        Err(BackendError::new(501, "v61_verify_model_integrity not implemented"))
    }
    fn v61_model_dirs_get(&self) -> Option<Value> { None }
    fn v61_model_dirs_update(&self, _action: &str, _path: &str) -> Result<Value, BackendError> {
        Err(BackendError::new(501, "v61_model_dirs_update not implemented"))
    }
    fn v61_download_list(&self) -> Option<Value> { None }
    fn v61_download_start(&self, _source: &str, _repo_id: &str, _filename: Option<&str>) -> Result<Value, BackendError> {
        Err(BackendError::new(501, "v61_download_start not implemented"))
    }
    fn v61_download_start_json(&self, val: &Value) -> Result<Value, BackendError> {
        let source = val.get("source").and_then(Value::as_str).unwrap_or("");
        let repo_id = val.get("repo_id").and_then(Value::as_str).unwrap_or("");
        let filename = val.get("filename").and_then(Value::as_str);
        self.v61_download_start(source, repo_id, filename)
    }
    fn v61_download_pause(&self, _download_id: &str) -> Result<Value, BackendError> {
        Err(BackendError::new(501, "v61_download_pause not implemented"))
    }
    fn v61_download_resume(&self, _download_id: &str) -> Result<Value, BackendError> {
        Err(BackendError::new(501, "v61_download_resume not implemented"))
    }
    fn v61_download_cancel(&self, _download_id: &str) -> Result<Value, BackendError> {
        Err(BackendError::new(501, "v61_download_cancel not implemented"))
    }
    fn v61_tuning_schema(&self) -> Option<Value> { None }
    fn v61_tuning_state(&self) -> Option<Value> { None }
    fn v61_tuning_validate(&self, _req: &Value) -> Option<Value> { None }
    fn v61_tuning_apply(&self, _patch: &Value) -> Result<Value, BackendError> {
        Err(BackendError::new(501, "v61_tuning_apply not implemented"))
    }
    fn v61_tuning_export(&self) -> Option<Value> { None }
    fn v61_tuning_import(&self, _payload: &Value) -> Result<Value, BackendError> {
        Err(BackendError::new(501, "v61_tuning_import not implemented"))
    }
    fn v61_agent_status(&self) -> Option<Value> { None }
    fn v61_agent_connect(&self, _client: &str) -> Option<Value> { None }
    fn v61_agent_disconnect(&self, _client: &str) -> Option<Value> { None }
    fn v61_agent_readback(&self, _client: &str) -> Option<Value> { None }
    fn v61_agent_restore(&self, _client: &str, _backup: Option<&str>) -> Option<Value> { None }
    fn v61_agent_test(&self, _client: &str) -> Option<Value> { None }
    fn v61_bench_history(&self) -> Option<Value> { None }
    fn v61_bench_start(&self, _req: &Value) -> Result<Value, BackendError> {
        Err(BackendError::new(501, "v61_bench_start not implemented"))
    }
    fn v61_bench_cancel(&self, _run_id: &str) -> Option<Value> { None }
    fn v61_bench_delete(&self, _run_id: &str) -> Result<Value, BackendError> {
        Err(BackendError::new(404, "benchmark run not found"))
    }
    fn v61_bench_export(&self) -> Option<Value> { None }
    fn v61_logs_query(&self, _source: Option<&str>, _search: Option<&str>, _limit: usize) -> Option<Value> { None }
    fn v61_logs_export(&self) -> Option<Value> { None }
    fn v61_logs_rotate(&self) -> Option<Value> { None }
    fn v61_settings_get(&self) -> Option<Value> { None }
    fn v61_settings_set(&self, _patch: &Value) -> Result<Value, BackendError> {
        Err(BackendError::new(501, "v61_settings_set not implemented"))
    }
    fn v61_system_env_check(&self) -> Option<Value> { None }
    fn v61_system_version(&self) -> Option<Value> { None }
    fn v61_system_backup_create(&self) -> Result<Value, BackendError> {
        Err(BackendError::new(501, "v61_system_backup_create not implemented"))
    }
    fn v61_system_backup_list(&self) -> Option<Value> { None }
    fn v61_system_backup_restore(&self, _name: &str) -> Result<Value, BackendError> {
        Err(BackendError::new(501, "v61_system_backup_restore not implemented"))
    }
}
