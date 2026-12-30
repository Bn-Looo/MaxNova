//! MaxNova v5.0 Axum + Tokio native HTTP/SSE server replacing `mte_server.py`.
//!
//! Always binds strictly to `127.0.0.1` (loopback-only security invariant).
pub mod backend;
pub mod core_adapter;
pub mod protocol;
pub mod routes_control;
pub mod routes_inference;
pub mod static_files;

pub use backend::{
    BackendError, BoxFuture, CoreBackend, DoneMetrics, GenerateEvent, GenerateHandle,
    GenerateRequest, ServerConfig,
};
pub use core_adapter::{resolve_repo_root, EngineManagerBackend};

use axum::routing::{get, post};
use axum::Router;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::watch;
use tower_http::cors::CorsLayer;

pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Shared state injected into all Axum route handlers.
#[derive(Clone)]
pub struct AppState {
    pub backend: Arc<dyn CoreBackend>,
    pub web_dir: PathBuf,
    pub port: u16,
    pub shutdown_tx: Option<watch::Sender<bool>>,
}

/// Build the complete Axum router with 100% `mte_server.py` route parity and permissive CORS.
pub fn build_router(
    backend: Arc<dyn CoreBackend>,
    web_dir: PathBuf,
    shutdown_tx: Option<watch::Sender<bool>>,
) -> Router {
    build_router_with_port(backend, web_dir, 18080, shutdown_tx)
}

/// Build the complete Axum router with an explicit port for `/api/status` & `/api/open-browser`.
pub fn build_router_with_port(
    backend: Arc<dyn CoreBackend>,
    web_dir: PathBuf,
    port: u16,
    shutdown_tx: Option<watch::Sender<bool>>,
) -> Router {
    let state = AppState {
        backend,
        web_dir,
        port,
        shutdown_tx,
    };

    Router::new()
        // ── Static frontend assets ────────────────────────────────────────
        .route("/", get(static_files::get_index))
        .route("/chat", get(static_files::get_chat))
        .route("/maxnova.css", get(static_files::get_css))
        .route("/maxnova.js", get(static_files::get_maxnova_js))
        .route("/chat.js", get(static_files::get_chat_js))
        .route("/stream_engine.js", get(static_files::get_stream_engine_js))
        .route("/favicon.ico", get(static_files::get_favicon))
        .route("/assets/{*path}", get(static_files::get_asset))
        // ── GET control / status / telemetry / logs / history ─────────────
        .route("/api/ping", get(routes_control::get_ping))
        .route("/health", get(routes_control::get_health))
        .route("/v1/models", get(routes_control::get_v1_models))
        .route("/api/models", get(routes_control::get_models))
        .route("/api/telemetry", get(routes_control::get_telemetry))
        .route("/api/profiles", get(routes_control::get_profiles))
        .route("/api/config", get(routes_control::get_config))
        .route("/api/agent/status", get(routes_control::get_agent_status))
        .route("/api/queue/status", get(routes_control::get_queue_status))
        .route("/api/vision/status", get(routes_control::get_vision_status))
        .route("/api/kv-cache/status", get(routes_control::get_kv_cache_status))
        .route("/api/history", get(routes_control::get_history))
        .route("/api/logs", get(routes_control::get_logs))
        .route("/api/status", get(routes_control::get_status))
        // ── POST control / lifecycle / config / profiles / cache ──────────
        .route("/shutdown", post(routes_control::post_shutdown))
        .route("/api/open-browser", post(routes_control::post_open_browser))
        .route("/api/service/start", post(routes_control::post_service_start))
        .route("/api/service/stop", post(routes_control::post_service_stop))
        .route("/api/chat/cancel", post(routes_control::post_chat_cancel))
        .route("/api/profiles/save", post(routes_control::post_profiles_save))
        .route("/api/profiles/activate", post(routes_control::post_profiles_activate))
        .route("/api/profiles/delete", post(routes_control::post_profiles_delete))
        .route("/api/agent/configure", post(routes_control::post_agent_configure))
        .route("/api/preferences", post(routes_control::post_preferences))
        .route("/api/history/clear", post(routes_control::post_history_clear))
        .route("/api/config", post(routes_control::post_config))
        .route("/api/mode", post(routes_control::post_mode))
        .route("/api/load", post(routes_control::post_load))
        .route("/api/kv-cache/clear", post(routes_control::post_kv_cache_clear))
        .route("/api/kv-cache/evict", post(routes_control::post_kv_cache_evict))
        .route("/api/kv-cache/expand", post(routes_control::post_kv_cache_expand))
        // ── Inference & multimodal protocol routes ────────────────────────
        .route("/v1/chat/completions", post(routes_inference::post_chat_completions))
        .route("/v1/responses", post(routes_inference::post_responses))
        .route("/v1/messages", post(routes_inference::post_messages))
        .route(
            "/v1/messages/count_tokens",
            post(routes_inference::post_messages_count_tokens),
        )
        .layer(CorsLayer::permissive())
        .with_state(state)
}

/// Bind and serve strictly on `127.0.0.1:<port>` until `shutdown_rx` receives `true`.
pub async fn serve_loopback(
    port: u16,
    router: Router,
    mut shutdown_rx: watch::Receiver<bool>,
) -> anyhow::Result<()> {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!("MaxNova HTTP/SSE server listening on http://{addr}");
    axum::serve(listener, router)
        .with_graceful_shutdown(async move {
            loop {
                if *shutdown_rx.borrow() {
                    break;
                }
                if shutdown_rx.changed().await.is_err() {
                    break;
                }
            }
        })
        .await?;
    Ok(())
}
