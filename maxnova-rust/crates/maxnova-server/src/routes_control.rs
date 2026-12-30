//! Control, status, config, profile, cache, vision, telemetry, log & history HTTP handlers.
use crate::backend::BackendError;
use crate::AppState;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};

fn err_response(err: BackendError) -> Response {
    let status = StatusCode::from_u16(err.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    (status, Json(err.to_json())).into_response()
}

fn parse_optional_json(bytes: &Bytes) -> Value {
    if bytes.is_empty() {
        return json!({});
    }
    serde_json::from_slice(bytes).unwrap_or_else(|_| json!({}))
}

fn parse_required_json(bytes: &Bytes) -> Result<Value, Response> {
    if bytes.is_empty() {
        return Err((StatusCode::BAD_REQUEST, Json(json!({ "error": "invalid JSON body" }))).into_response());
    }
    serde_json::from_slice(bytes)
        .map_err(|e| (StatusCode::BAD_REQUEST, Json(json!({ "error": format!("invalid JSON body: {e}") }))).into_response())
}

// ── GET routes ────────────────────────────────────────────────────────────────

pub async fn get_ping(State(state): State<AppState>) -> Response {
    Json(state.backend.get_ping()).into_response()
}

pub async fn get_health(State(state): State<AppState>) -> Response {
    let (code, body) = state.backend.get_health();
    let status = StatusCode::from_u16(code).unwrap_or(StatusCode::SERVICE_UNAVAILABLE);
    (status, Json(body)).into_response()
}

pub async fn get_v1_models(State(state): State<AppState>) -> Response {
    Json(state.backend.get_v1_models()).into_response()
}

pub async fn get_models(State(state): State<AppState>) -> Response {
    Json(state.backend.get_models()).into_response()
}

pub async fn get_telemetry(State(state): State<AppState>) -> Response {
    Json(state.backend.get_telemetry()).into_response()
}

pub async fn get_profiles(State(state): State<AppState>) -> Response {
    Json(state.backend.get_profiles()).into_response()
}

pub async fn get_config(State(state): State<AppState>) -> Response {
    Json(state.backend.get_config()).into_response()
}

pub async fn get_agent_status(State(state): State<AppState>) -> Response {
    Json(state.backend.get_agent_status()).into_response()
}

pub async fn get_queue_status(State(state): State<AppState>) -> Response {
    Json(state.backend.get_queue_status()).into_response()
}

pub async fn get_vision_status(State(state): State<AppState>) -> Response {
    Json(state.backend.get_vision_status()).into_response()
}

pub async fn get_kv_cache_status(State(state): State<AppState>) -> Response {
    Json(state.backend.get_kv_cache_status()).into_response()
}

pub async fn get_history(State(state): State<AppState>) -> Response {
    Json(state.backend.get_history()).into_response()
}

pub async fn get_logs(State(state): State<AppState>) -> Response {
    Json(state.backend.get_logs()).into_response()
}

pub async fn get_status(State(state): State<AppState>) -> Response {
    Json(state.backend.get_status(state.port)).into_response()
}

// ── POST routes ───────────────────────────────────────────────────────────────

pub async fn post_shutdown(State(state): State<AppState>) -> Response {
    let backend = state.backend.clone();
    let shutdown_tx = state.shutdown_tx.clone();
    tokio::spawn(async move {
        let _ = backend.stop_service().await;
        if let Some(tx) = shutdown_tx {
            let _ = tx.send(true);
        }
    });
    Json(json!({ "status": "stopping" })).into_response()
}

pub async fn post_open_browser(State(state): State<AppState>) -> Response {
    let url = format!("http://127.0.0.1:{}/chat", state.port);
    #[cfg(windows)]
    {
        match std::process::Command::new("cmd")
            .args(["/C", "start", "", &url])
            .spawn()
        {
            Ok(_) => Json(json!({ "status": "opened", "url": url })).into_response(),
            Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": e.to_string() }))).into_response(),
        }
    }
    #[cfg(not(windows))]
    {
        Json(json!({ "status": "opened", "url": url })).into_response()
    }
}

pub async fn post_service_stop(State(state): State<AppState>) -> Response {
    match state.backend.stop_service().await {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_response(e),
    }
}

pub async fn post_service_start(State(state): State<AppState>, body: Bytes) -> Response {
    let val = parse_optional_json(&body);
    match state.backend.start_service(val).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_response(e),
    }
}

pub async fn post_chat_cancel(State(state): State<AppState>, body: Bytes) -> Response {
    let val = parse_optional_json(&body);
    let rid = val
        .get("request_id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    match state.backend.cancel_request(&rid) {
        Ok(cancelled) => {
            state.backend.log_event(&format!("[MaxNova] explicit cancel rid={rid} cancelled={cancelled}"));
            Json(json!({
                "ok": true,
                "status": "ok",
                "request_id": rid,
                "cancelled": cancelled,
            }))
            .into_response()
        }
        Err(e) => err_response(e),
    }
}

pub async fn post_profiles_save(State(state): State<AppState>, body: Bytes) -> Response {
    let val = match parse_required_json(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    match state.backend.save_profile(val) {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_response(e),
    }
}

pub async fn post_profiles_activate(State(state): State<AppState>, body: Bytes) -> Response {
    let val = match parse_required_json(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    match state.backend.activate_profile(val) {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_response(e),
    }
}

pub async fn post_profiles_delete(State(state): State<AppState>, body: Bytes) -> Response {
    let val = match parse_required_json(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    match state.backend.delete_profile(val) {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_response(e),
    }
}

pub async fn post_agent_configure(State(state): State<AppState>, body: Bytes) -> Response {
    let val = match parse_required_json(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    match state.backend.configure_agent(val) {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_response(e),
    }
}

pub async fn post_preferences(State(state): State<AppState>, body: Bytes) -> Response {
    let val = match parse_required_json(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    match state.backend.update_preferences(val) {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_response(e),
    }
}

pub async fn post_history_clear(State(state): State<AppState>) -> Response {
    match state.backend.clear_history() {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_response(e),
    }
}

pub async fn post_config(State(state): State<AppState>, body: Bytes) -> Response {
    let val = match parse_required_json(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    match state.backend.update_config(val).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_response(e),
    }
}

pub async fn post_mode(State(state): State<AppState>, body: Bytes) -> Response {
    let val = match parse_required_json(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    match state.backend.switch_mode(val).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_response(e),
    }
}

pub async fn post_load(State(state): State<AppState>, body: Bytes) -> Response {
    let val = match parse_required_json(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    match state.backend.load_model(val).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_response(e),
    }
}

pub async fn post_kv_cache_clear(State(state): State<AppState>, body: Bytes) -> Response {
    let val = parse_optional_json(&body);
    let scope = val
        .get("scope")
        .and_then(Value::as_str)
        .unwrap_or("all");
    match state.backend.clear_kv_cache(scope) {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_response(e),
    }
}

pub async fn post_kv_cache_evict(State(state): State<AppState>, body: Bytes) -> Response {
    let val = parse_optional_json(&body);
    let quota_mib = val.get("quota_mib").and_then(Value::as_i64);
    match state.backend.evict_kv_cache(quota_mib) {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_response(e),
    }
}

pub async fn post_kv_cache_expand(State(state): State<AppState>, body: Bytes) -> Response {
    let val = parse_optional_json(&body);
    let mib = val.get("mib").and_then(Value::as_i64);
    match state.backend.expand_kv_cache(mib) {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_response(e),
    }
}
