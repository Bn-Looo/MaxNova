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
    pub model: Option<String>,
    pub messages: Vec<Value>,
    pub prompt_token_ids: Option<Vec<u32>>,
    pub tools: Option<Vec<Value>>,
    pub tool_choice: Option<Value>,
    pub response_format: Option<Value>,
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
    pub raw_body: Value,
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

    // ── GET Control / Status / Telemetry / Logs / History ─────────────────
    fn get_ping(&self) -> Value;
    fn get_health(&self) -> (u16, Value);
    fn get_v1_models(&self) -> Value;
    fn get_models(&self) -> Value;
    fn get_telemetry(&self) -> Value;
    fn get_profiles(&self) -> Value;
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
    fn expand_kv_cache(&self, mib: Option<i64>) -> Result<Value, BackendError>;

    // ── Optional hooks for telemetry/history recording after inference ────
    fn record_timings(&self, _timings: &Value, _mode: &str, _model: &str, _sampling: &Value) {}
    fn log_event(&self, _msg: &str) {}
    fn max_context_ceiling(&self) -> usize {
        1_048_576
    }

    // ── Token Counting & Generation ───────────────────────────────────────
    fn count_tokens(&self, oai_req: &Value, enable_thinking: bool) -> Result<usize, BackendError>;
    fn generate(&self, req: GenerateRequest) -> BoxFuture<'_, Result<GenerateHandle, BackendError>>;
}
