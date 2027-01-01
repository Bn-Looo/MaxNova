//! MaxNova v5.0 Axum + Tokio native HTTP/SSE server replacing `mte_server.py`.
//!
//! Always binds strictly to `127.0.0.1` (loopback-only security invariant).
pub mod backend;
pub mod core_adapter;
pub mod continuous_routes;
mod gateway;
mod gateway_contract;
pub use gateway_contract::NativeRequest;
pub mod operations;
pub mod lan;
pub mod protocol;
pub mod routes_control;
pub mod routes_inference;
pub mod routes_v61;
pub mod routes_v62;
pub mod static_files;
pub mod structured_output;
pub mod thinking_guard;

pub use backend::{
    BackendError, BoxFuture, CoreBackend, DoneMetrics, GenerateEvent, GenerateHandle,
    GenerateRequest, ServerConfig,
};
pub use core_adapter::{resolve_repo_root, EngineManagerBackend};

use axum::routing::{delete, get, post};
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
    pub(crate) static_web: static_files::StaticWeb,
    pub port: u16,
    pub(crate) instance_nonce: Arc<str>,
    pub(crate) in_flight: Arc<parking_lot::Mutex<std::collections::HashSet<String>>>,
    pub(crate) lan_request: bool,
    pub(crate) lan: Arc<lan::LanController>,
    pub shutdown_tx: Option<watch::Sender<bool>>,
}

/// Build the loopback control plane. Browser origins are checked before dispatch.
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
    let static_web=static_files::StaticWeb::new(&web_dir,backend.control_plane_only());
    let state = AppState {
        backend,
        web_dir,
        static_web,
        lan: Default::default(),
        lan_request: false,
        in_flight:Default::default(),
        instance_nonce: uuid::Uuid::new_v4().simple().to_string().into(),
        port,
        shutdown_tx,
    };

    router_from_state(state)
}

fn router_from_state(state:AppState)->Router {
    Router::new()
        // ── Static frontend assets (legacy web/ + v6.1 web-v61/) ─────────
        .route("/", get(static_files::get_index))
        .route("/index.html", get(static_files::get_index))
        .route("/chat", get(static_files::get_chat))
        .route("/maxnova.css", get(static_files::get_css))
        .route("/styles.css", get(static_files::get_v61_styles_css))
        .route("/api.js", get(static_files::get_v61_api_js))
        .route("/app.js", get(static_files::get_v61_app_js))
        .route("/icons.js", get(static_files::get_v61_icons_js))
        .route("/icons/{*path}", get(static_files::get_icon_asset))
        .route("/pages/{*path}", get(static_files::get_v61_page_js))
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
        .route("/api/operations/{id}", get(routes_control::get_operation))
        .route("/api/lan", get(lan::status))
        .route("/api/lan/status",get(lan::status))
        .route("/api/lan/enable",post(lan::enable))
        .route("/api/lan/rotate",post(lan::rotate))
        .route("/api/lan/disable",post(lan::disable))
        .route("/api/remote", get(lan::remote_status))
        .route("/api/remote/status", get(lan::remote_status))
        .route("/api/remote/enable", post(lan::enable))
        .route("/api/remote/disable", post(lan::disable))
        .route("/api/remote/revoke-all", post(lan::disable))
        .route("/api/remote/keys", get(lan::remote_list_keys))
        .route("/api/remote/keys/create", post(lan::remote_create_key))
        .route("/api/remote/keys/rotate", post(lan::remote_rotate_key))
        .route("/api/remote/keys/revoke", post(lan::remote_revoke_key))
        .route("/api/remote/audit", get(lan::remote_audit))
        .route("/api/remote/tls/configure", post(lan::remote_tls_configure))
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
        .route("/api/shutdown", post(routes_control::post_shutdown))
        .route("/api/open-browser", post(routes_control::post_open_browser))
        .route("/api/service/start", post(routes_control::post_service_start))
        // Explicit private 16-slot/physical checkpoint lab; never on LAN.
        .route("/api/private/continuous/status",get(continuous_routes::status))
        .route("/api/private/continuous/start",post(continuous_routes::start))
        .route("/api/private/continuous/generate",post(continuous_routes::generate))
        .route("/api/private/continuous/pause",post(continuous_routes::pause))
        .route("/api/private/continuous/resume",post(continuous_routes::resume))
        .route("/api/private/continuous/cancel",post(continuous_routes::cancel))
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
        // ── v6.1 management routes (loopback-only, API-CONTRACT-V61.md) ───
        .route("/api/device-mode", post(routes_v61::post_device_mode))
        .route("/api/ctx/quick-switch", post(routes_v61::post_ctx_quick_switch))
        .route("/api/models/scan", post(routes_v61::post_models_scan))
        .route("/api/models/import", post(routes_v61::post_models_import))
        .route("/api/models/sidecar/bind", post(routes_v62::post_models_sidecar_bind))
        .route("/api/models/search", get(routes_v61::get_models_search))
        .route("/api/models/integrity", post(routes_v61::post_models_integrity))
        .route("/api/models/unload", post(routes_v61::post_models_unload))
        .route("/api/models/download", post(routes_v61::post_models_download))
        .route("/api/models/downloads", get(routes_v61::get_models_downloads))
        .route("/api/models/downloads/cancel", post(routes_v61::post_models_downloads_cancel))
        .route("/api/models/dirs", get(routes_v61::get_models_dirs).post(routes_v61::post_models_dirs))
        .route("/api/tuning/schema", get(routes_v61::get_tuning_schema))
        .route("/api/tuning/state", get(routes_v61::get_tuning_state))
        .route("/api/tuning/validate", post(routes_v61::post_tuning_validate))
        .route("/api/tuning/apply", post(routes_v61::post_tuning_apply))
        .route("/api/tuning/export", get(routes_v61::get_tuning_export))
        .route("/api/tuning/import", post(routes_v61::post_tuning_import))
        .route("/api/agent/connect", post(routes_v61::post_agent_connect))
        .route("/api/agent/disconnect", post(routes_v61::post_agent_disconnect))
        .route("/api/agent/restore", post(routes_v61::post_agent_restore))
        .route("/api/agent/readback", post(routes_v61::post_agent_readback))
        .route("/api/agent/test", post(routes_v61::post_agent_test))
        .route("/api/bench/run", post(routes_v61::post_bench_run))
        .route("/api/bench/cancel", post(routes_v61::post_bench_cancel))
        .route("/api/bench/history", get(routes_v61::get_bench_history))
        .route("/api/bench/export", get(routes_v61::get_bench_export))
        .route("/api/bench/history/{run_id}", delete(routes_v61::delete_bench_history))
        .route("/api/logs/export", get(routes_v61::get_logs_export))
        .route("/api/logs/rotate", post(routes_v61::post_logs_rotate))
        .route("/api/settings", get(routes_v61::get_settings).post(routes_v61::post_settings))
        .route("/api/system/env-check", get(routes_v61::get_system_env_check))
        .route("/api/system/version", get(routes_v61::get_system_version))
        .route("/api/system/backup", post(routes_v61::post_system_backup))
        .route("/api/system/backups", get(routes_v61::get_system_backups))
        .route("/api/system/restore", post(routes_v61::post_system_restore))
        // ── v6.2 management routes (loopback-only, never mounted on LAN) ─
        .route("/api/env-check", get(routes_v62::get_env_check))
        .route("/api/clients", get(routes_v62::get_clients))
        .route("/api/clients/detect", post(routes_v62::post_clients_detect))
        .route("/api/clients/preview", post(routes_v62::post_clients_preview))
        .route("/api/clients/apply", post(routes_v62::post_clients_apply))
        .route("/api/clients/restore", post(routes_v62::post_clients_restore))
        .route("/api/clients/verify", post(routes_v62::post_clients_verify))
        .route("/api/downloads/catalog", get(routes_v62::get_downloads_catalog))
        .route("/api/downloads/list", get(routes_v62::get_downloads_list))
        .route("/api/downloads/start", post(routes_v62::post_downloads_start))
        .route("/api/downloads/pause", post(routes_v62::post_downloads_pause))
        .route("/api/downloads/resume", post(routes_v62::post_downloads_resume))
        .route("/api/downloads/cancel", post(routes_v62::post_downloads_cancel))
        .route("/api/updater/status", get(routes_v62::get_updater_status))
        .route("/api/updater/check", post(routes_v62::post_updater_check))
        .route("/api/updater/download", post(routes_v62::post_updater_download))
        .route("/api/updater/verify", post(routes_v62::post_updater_verify))
        .route("/api/updater/apply", post(routes_v62::post_updater_apply))
        .route("/api/updater/rollback", post(routes_v62::post_updater_rollback))
        .route("/api/system/pick-directory", post(routes_v62::post_system_pick_directory))
        .route("/api/system/pick-file", post(routes_v62::post_system_pick_file))
        .route("/api/bench/status", get(routes_v62::get_bench_status))
        .route("/api/bench/recommend", post(routes_v62::post_bench_recommend))
        // ── Inference & multimodal protocol routes (32 MiB body limit for 1M context & base64 media) ─
        .merge(
            Router::new()
                .route("/v1/chat/completions", post(routes_inference::post_chat_completions))
                .route("/v1/responses", post(routes_inference::post_responses))
                .route("/v1/messages", post(routes_inference::post_messages))
                .route(
                    "/v1/messages/count_tokens",
                    post(routes_inference::post_messages_count_tokens),
                )
                .layer(axum::extract::DefaultBodyLimit::max(
                    crate::gateway_contract::MAX_INFERENCE_BODY_BYTES,
                )),
        )
        .layer(CorsLayer::new().allow_origin(tower_http::cors::AllowOrigin::predicate(|origin,_| lan::local_origin(origin))).allow_methods(tower_http::cors::Any).allow_headers(tower_http::cors::Any))
        .layer(axum::middleware::from_fn(lan::protect_local))
        .with_state(state)
}

/// Bind and serve strictly on `127.0.0.1:<port>` until `shutdown_rx` receives `true`.
pub async fn serve_loopback(
    port: u16,
    router: Router,
    shutdown_rx: watch::Receiver<bool>,
) -> anyhow::Result<()> {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let listener = tokio::net::TcpListener::bind(addr).await?;
    serve_bound_listener(listener, router, shutdown_rx).await
}

/// Consume the already reserved loopback listener without a probe/close/rebind race.
pub async fn serve_bound_listener(listener:tokio::net::TcpListener,router: Router,mut shutdown_rx:watch::Receiver<bool>)->anyhow::Result<()> {
    let addr=listener.local_addr()?;
    anyhow::ensure!(addr.ip().is_loopback(),"administrative server requires a loopback listener");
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

pub(crate) fn valid_request_id(s:&str)->bool {
    !s.is_empty() && s.len()<=128 && s.bytes().all(|b|b.is_ascii_alphanumeric() || b"-_:.".contains(&b))
}
