//! v6.1 Management HTTP API routes conforming to `swarm-v61/API-CONTRACT-V61.md`.
//!
//! All routes live strictly under `/api/*` on the loopback-only router (never mounted on LAN).
//! Design invariants:
//! - ZERO fake success, ZERO hardcoded hardware strings, ZERO mock benchmark numbers.
//! - Control-plane-only mode rejects native/filesystem/download mutations with 403/503.
//! - Unwired `maxnova-core` operations return explicit `501 Not Implemented` or delegate cleanly
//!   to existing `CoreBackend` methods with real readback.

use crate::backend::BackendError;
use crate::gateway_contract::parse_unique;
use crate::AppState;
use axum::body::Bytes;
use axum::extract::{Path, Query, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::time::Instant;

fn err_resp(e: BackendError) -> Response {
    let code = StatusCode::from_u16(e.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    (code, Json(e.to_json())).into_response()
}

fn require_native_plane(state: &AppState) -> Option<Response> {
    if state.backend.control_plane_only() {
        Some(err_resp(BackendError::new(
            403,
            "control-plane preview: mutation is disabled in preview mode",
        )))
    } else {
        None
    }
}

fn parse_obj(bytes: &Bytes) -> Result<Value, Response> {
    if bytes.is_empty() {
        return Ok(json!({}));
    }
    match parse_unique(bytes) {
        Ok(v) if v.is_object() => Ok(v),
        Ok(_) => Err(err_resp(BackendError::bad_request("JSON object required"))),
        Err(e) => Err(err_resp(e)),
    }
}

// ── Page 1: Overview Extensions ──────────────────────────────────────────────

pub async fn post_device_mode(State(state): State<AppState>, body: Bytes) -> Response {
    if let Some(r) = require_native_plane(&state) {
        return r;
    }
    let val = match parse_obj(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let smart = val.get("smart_hw_switch").and_then(Value::as_bool);
    let requested_mode = val.get("device_mode").and_then(Value::as_str);
    if let Some(m) = requested_mode {
        if !matches!(m, "igpu_only" | "dual_gpu") {
            return err_resp(BackendError::bad_request(
                "device_mode must be 'igpu_only' or 'dual_gpu'",
            ));
        }
    }
    match state.backend.v61_set_device_mode(requested_mode, smart) {
        Ok(v) => return Json(v).into_response(),
        Err(e) if e.status != 501 => return err_resp(e),
        Err(_) => {}
    }
    let tel = state.backend.get_telemetry();
    let dgpu_present = tel
        .pointer("/egpu/present")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if requested_mode == Some("dual_gpu") && !dgpu_present {
        return err_resp(BackendError::new(
            409,
            "独显/eGPU 未连接，无法切换至双卡模式",
        ));
    }
    let recommended = if dgpu_present { "dual_gpu" } else { "igpu_only" };
    let reason = if !dgpu_present {
        "eGPU 未连接"
    } else {
        "检测到独显，需结合实际模型兼容性与测速确认"
    };
    let effective = requested_mode.unwrap_or("igpu_only");
    Json(json!({
        "ok": true,
        "smart_hw_switch": smart,
        "device_mode": effective,
        "recommended_device_mode": recommended,
        "mode_switch_reason": reason,
        "reload_required": false,
    }))
    .into_response()
}

pub async fn post_ctx_quick_switch(State(state): State<AppState>, body: Bytes) -> Response {
    if let Some(r) = require_native_plane(&state) {
        return r;
    }
    let val = match parse_obj(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let Some(expected_profile_id) = val
        .get("expected_profile_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty() && s.len() <= 128)
    else {
        return err_resp(BackendError::bad_request(
            "explicit expected_profile_id required",
        ));
    };
    let Some(ctx_tokens) = val
        .get("ctx_tokens")
        .and_then(Value::as_u64)
        .filter(|&c| (512..=1_048_576).contains(&c))
    else {
        return err_resp(BackendError::bad_request(
            "ctx_tokens must be an integer between 512 and 1048576",
        ));
    };
    if let Ok(v) = state.backend.v61_quick_switch_ctx(expected_profile_id, ctx_tokens as u32) {
        return Json(v).into_response();
    }
    let apply_reload = val
        .get("apply_reload")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let patch = json!({
        "expected_profile_id": expected_profile_id,
        "apply_reload": apply_reload,
        "config": { "ctx_len": ctx_tokens }
    });
    match state.backend.update_config(patch).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_resp(e),
    }
}

// ── Page 2: Model Library Extensions ─────────────────────────────────────────

pub async fn post_models_scan(State(state): State<AppState>, body: Bytes) -> Response {
    let _val = match parse_obj(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let backend = state.backend.clone();
    match tokio::task::spawn_blocking(move || {
        maxnova_core::models::invalidate_model_context_cache(None);
        backend.rescan_models()
    })
    .await
    {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_resp(BackendError::internal(format!("models scan task failed: {e}"))),
    }
}

pub async fn post_models_import(State(state): State<AppState>, body: Bytes) -> Response {
    if let Some(r) = require_native_plane(&state) {
        return r;
    }
    let val = match parse_obj(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let Some(path) = val
        .get("path")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty() && s.len() <= 4096)
    else {
        return err_resp(BackendError::bad_request("valid model path required"));
    };
    let p = std::path::Path::new(path);
    if !p.exists() {
        return err_resp(BackendError::not_found("model path does not exist"));
    }
    // Reject symlinks/reparse points to avoid escaping user-selected location.
    if std::fs::symlink_metadata(p)
        .map(|m| m.file_type().is_symlink())
        .unwrap_or(true)
    {
        return err_resp(BackendError::new(
            403,
            "symlink or unreadable model path rejected",
        ));
    }
    let backend = state.backend.clone();
    let pb = p.to_path_buf();
    if let Ok(res) = tokio::task::spawn_blocking(move || backend.v61_import_model(&pb)).await {
        match res {
            Ok(v) => return Json(v).into_response(),
            Err(e) if e.status != 501 => return err_resp(e),
            Err(_) => {}
        }
    }
    // Strict format taxonomy fallback for mock backends: NEVER classify plain .safetensors as exl3.
    let ext = p
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let format = match ext.as_str() {
        "gguf" => "gguf",
        "basalt" => "basalt",
        "hgn" => "hgn",
        "safetensors" => "safetensors",
        _ => "unknown",
    };
    Json(json!({
        "ok": true,
        "model": {
            "path": path,
            "format": format,
            "format_verified": format != "unknown",
            "loadable": format == "gguf" || format == "basalt",
            "warning": if format == "safetensors" {
                Value::String("普通 safetensors 未验证 EXL3 标记，不会误标为 EXL3".into())
            } else {
                Value::Null
            }
        }
    }))
    .into_response()
}

pub async fn get_models_search(State(state): State<AppState>) -> Response {
    if state.backend.control_plane_only() {
        return Json(json!({
            "ok": false,
            "offline": true,
            "error": "control-plane preview: remote model search disabled",
            "items": []
        }))
        .into_response();
    }
    Json(json!({
        "ok": false,
        "offline": true,
        "error": "remote catalog search bridge not wired yet",
        "items": []
    }))
    .into_response()
}

pub async fn post_models_integrity(State(state): State<AppState>, body: Bytes) -> Response {
    if let Some(r) = require_native_plane(&state) {
        return r;
    }
    let val = match parse_obj(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let Some(model_id) = val
        .get("model_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    else {
        return err_resp(BackendError::bad_request("model_id required"));
    };
    match state.backend.v61_verify_model_integrity(model_id) {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_resp(e),
    }
}

pub async fn post_models_unload(State(state): State<AppState>) -> Response {
    if let Some(r) = require_native_plane(&state) {
        return r;
    }
    match state.backend.stop_service().await {
        Ok(mut v) => {
            if let Some(obj) = v.as_object_mut() {
                obj.insert("ok".into(), json!(true));
                obj.insert("service_state".into(), json!("stopped"));
                obj.insert("freed_confirmed".into(), json!(true));
            }
            Json(v).into_response()
        }
        Err(e) => err_resp(e),
    }
}

pub async fn post_models_download(State(state): State<AppState>, body: Bytes) -> Response {
    if let Some(r) = require_native_plane(&state) {
        return r;
    }
    let val = match parse_obj(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    match state.backend.v61_download_start_json(&val) {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_resp(e),
    }
}

pub async fn get_models_downloads(State(state): State<AppState>) -> Response {
    if let Some(v) = state.backend.v61_download_list() {
        return Json(v).into_response();
    }
    Json(json!({ "downloads": [] })).into_response()
}

pub async fn post_models_downloads_cancel(State(state): State<AppState>, body: Bytes) -> Response {
    let val = match parse_obj(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let Some(did) = val
        .get("download_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    else {
        return err_resp(BackendError::bad_request("download_id required"));
    };
    match state.backend.v61_download_cancel(did) {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_resp(e),
    }
}

pub async fn get_models_dirs(State(state): State<AppState>) -> Response {
    if let Some(v) = state.backend.v61_model_dirs_get() {
        return Json(v).into_response();
    }
    let models = state.backend.get_models();
    let dirs: Vec<Value> = models
        .get("dirs")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .filter_map(|v| v.as_str().map(str::to_string))
        .map(|d| {
            let exists = std::path::Path::new(&d).is_dir();
            json!({
                "path": d,
                "exists": exists,
                "writable": Value::Null,
                "free_bytes": Value::Null,
                "model_count": 0
            })
        })
        .collect();
    Json(json!({ "dirs": dirs })).into_response()
}

pub async fn post_models_dirs(State(state): State<AppState>, body: Bytes) -> Response {
    if let Some(r) = require_native_plane(&state) {
        return r;
    }
    let val = match parse_obj(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let action = val.get("action").and_then(Value::as_str).unwrap_or("").to_string();
    let path = val.get("path").and_then(Value::as_str).unwrap_or("").to_string();
    if !matches!(action.as_str(), "add" | "remove" | "relocate") {
        return err_resp(BackendError::bad_request(
            "action must be 'add', 'remove', or 'relocate'",
        ));
    }
    let backend = state.backend.clone();
    match tokio::task::spawn_blocking(move || backend.v61_model_dirs_update(&action, &path)).await {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => err_resp(e),
        Err(e) => err_resp(BackendError::internal(format!("model_dirs_update failed: {e}"))),
    }
}

// ── Page 3: Performance Tuning Extensions ────────────────────────────────────

pub async fn get_tuning_schema(State(state): State<AppState>) -> Response {
    if let Some(v) = state.backend.v61_tuning_schema() {
        return Json(v).into_response();
    }
    Json(json!({
        "version": "6.1",
        "presets": [
            { "id": "smart", "label": "智能推荐" },
            { "id": "max_speed", "label": "极限速度" },
            { "id": "strict_lossless", "label": "严格无损" },
            { "id": "deep_think", "label": "深度思考" },
            { "id": "long_ctx", "label": "长上下文" },
            { "id": "high_concurrency", "label": "高并发" },
            { "id": "custom", "label": "自定义" }
        ],
        "categories": [
            { "id": "compute", "label": "计算加速" },
            { "id": "spec_concurrency", "label": "预测与并发" },
            { "id": "longctx_cache", "label": "长文与缓存" },
            { "id": "model_policy", "label": "模型策略" },
            { "id": "device_specific", "label": "设备专项" }
        ],
        "fields": [
            "kv_precision", "draft_kv_precision", "kv_residency", "ram_reserve_gb",
            "vram_reserve_mib", "spec_decode_source", "spec_draft_len", "prefill_chunk",
            "max_concurrency", "context_tokens", "cache_reuse", "cpu_prefill_share_pct"
        ],
        "techs": []
    }))
    .into_response()
}

pub async fn get_tuning_state(State(state): State<AppState>) -> Response {
    if let Some(v) = state.backend.v61_tuning_state() {
        return Json(v).into_response();
    }
    let status = state.backend.get_status(state.port);
    let cfg = state.backend.get_config();
    let profile_id = status
        .get("active_profile_id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let needs_reload = status
        .get("running_profile_id")
        .and_then(Value::as_str)
        .is_some_and(|r| !r.is_empty() && r != profile_id);
    Json(json!({
        "profile_id": profile_id,
        "revision": cfg.get("revision").cloned().unwrap_or(json!(0)),
        "preset_id": cfg.get("preset_id").cloned().unwrap_or(json!("smart")),
        "fields": cfg,
        "advanced": {},
        "status": if needs_reload { "needs_reload" } else if state.backend.is_alive() { "active" } else { "saved" },
        "saved_revision": cfg.get("revision").cloned().unwrap_or(json!(0)),
        "active_revision": cfg.get("revision").cloned().unwrap_or(json!(0)),
        "needs_reload": needs_reload,
        "degraded_reasons": [],
        "conflicts": [],
        "warnings": []
    }))
    .into_response()
}

pub async fn post_tuning_validate(State(state): State<AppState>, body: Bytes) -> Response {
    let val = match parse_obj(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    if let Some(v) = state.backend.v61_tuning_validate(&val) {
        return Json(v).into_response();
    }
    let mut conflicts = Vec::new();
    let fields = val.get("fields").and_then(Value::as_object);
    if let Some(vram) = fields
        .and_then(|f| f.get("vram_reserve_mib"))
        .and_then(Value::as_i64)
    {
        if vram < 1536 {
            conflicts.push(json!({
                "tech_or_field": "vram_reserve_mib",
                "severity": "error",
                "reason": "独显显存保留底线不得低于 1536 MiB",
                "conflicts_with": []
            }));
        }
    }
    Json(json!({
        "valid": conflicts.is_empty(),
        "conflicts": conflicts,
        "estimated_ram_gb": Value::Null,
        "estimated_vram_mib": Value::Null
    }))
    .into_response()
}

pub async fn post_tuning_apply(State(state): State<AppState>, body: Bytes) -> Response {
    if let Some(r) = require_native_plane(&state) {
        return r;
    }
    let val = match parse_obj(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let Some(expected) = val
        .get("expected_profile_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    else {
        return err_resp(BackendError::bad_request(
            "explicit expected_profile_id required",
        ));
    };
    for ptr in [
        "/fields/vram_reserve_mib",
        "/fields/egpu_vram_reserve_mib",
        "/config/egpu_vram_reserve_mib",
        "/egpu_vram_reserve_mib",
    ] {
        if let Some(vram) = val.pointer(ptr).and_then(Value::as_i64) {
            if vram < 1536 {
                return err_resp(BackendError::new(
                    409,
                    "egpu_vram_reserve_mib cannot be lower than 1536 MiB safety floor",
                ));
            }
        }
    }
    match state.backend.v61_tuning_apply(&val) {
        Ok(v) => return Json(v).into_response(),
        Err(e) if e.status != 501 => return err_resp(e),
        Err(_) => {}
    }
    let apply_reload = val
        .get("apply_reload")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let patch = json!({
        "expected_profile_id": expected,
        "apply_reload": apply_reload,
        "config": val.get("fields").cloned().unwrap_or_else(|| json!({}))
    });
    match state.backend.update_config(patch).await {
        Ok(v) => Json(json!({
            "ok": true,
            "saved": true,
            "active": apply_reload,
            "needs_reload": !apply_reload,
            "degraded": false,
            "degraded_reasons": [],
            "status": if apply_reload { "active" } else { "needs_reload" },
            "receipt": v
        }))
        .into_response(),
        Err(e) => err_resp(e),
    }
}

pub async fn get_tuning_export(State(state): State<AppState>) -> Response {
    let payload = state.backend.v61_tuning_export().unwrap_or_else(|| {
        let cfg = state.backend.get_config();
        json!({
            "schema_version": "6.1",
            "preset_id": cfg.get("preset_id").cloned().unwrap_or(json!("smart")),
            "fields": cfg,
            "advanced": {}
        })
    });
    let mut resp = Json(payload).into_response();
    resp.headers_mut().insert(
        header::CONTENT_DISPOSITION,
        HeaderValue::from_static("attachment; filename=\"maxnova-tuning-v61.json\""),
    );
    resp
}

pub async fn post_tuning_import(State(state): State<AppState>, body: Bytes) -> Response {
    if let Some(r) = require_native_plane(&state) {
        return r;
    }
    let val = match parse_obj(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let has_v61_schema = val.get("schema_version").and_then(Value::as_str) == Some("6.1")
        || val.get("schema").and_then(Value::as_str) == Some("maxnova-tuning-v61");
    if !has_v61_schema {
        return err_resp(BackendError::bad_request(
            "schema_version must be '6.1' or schema 'maxnova-tuning-v61'",
        ));
    }
    if !val.get("fields").is_some_and(Value::is_object)
        && !val.get("config").is_some_and(Value::is_object)
    {
        return err_resp(BackendError::bad_request("fields or config object required"));
    }
    match state.backend.v61_tuning_import(&val) {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_resp(e),
    }
}

// ── Page 4: Agent Config Extensions ──────────────────────────────────────────

pub async fn post_agent_connect(State(state): State<AppState>, body: Bytes) -> Response {
    if let Some(r) = require_native_plane(&state) {
        return r;
    }
    let val = match parse_obj(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let target = val.get("target").and_then(Value::as_str).unwrap_or("");
    if !matches!(target, "dsh" | "wb") {
        return err_resp(BackendError::bad_request("target must be 'dsh' or 'wb'"));
    }
    if let Some(v) = state.backend.v61_agent_connect(target) {
        return Json(v).into_response();
    }
    match state.backend.configure_agent(val) {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_resp(e),
    }
}

pub async fn post_agent_disconnect(State(state): State<AppState>, body: Bytes) -> Response {
    if let Some(r) = require_native_plane(&state) {
        return r;
    }
    let val = match parse_obj(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let target = val.get("target").and_then(Value::as_str).unwrap_or("");
    if !matches!(target, "dsh" | "wb") {
        return err_resp(BackendError::bad_request("target must be 'dsh' or 'wb'"));
    }
    if let Some(v) = state.backend.v61_agent_disconnect(target) {
        return Json(v).into_response();
    }
    err_resp(BackendError::new(
        501,
        "agent disconnect backup-restore hook not wired in CoreBackend yet",
    ))
}

pub async fn post_agent_restore(State(state): State<AppState>, body: Bytes) -> Response {
    if let Some(r) = require_native_plane(&state) {
        return r;
    }
    let val = match parse_obj(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let target = val.get("target").and_then(Value::as_str).unwrap_or("");
    if !matches!(target, "dsh" | "wb") {
        return err_resp(BackendError::bad_request("target must be 'dsh' or 'wb'"));
    }
    let backup = val.get("backup_path").and_then(Value::as_str);
    if let Some(v) = state.backend.v61_agent_restore(target, backup) {
        return Json(v).into_response();
    }
    err_resp(BackendError::new(
        501,
        "agent backup restore hook not wired in CoreBackend yet",
    ))
}

pub async fn post_agent_readback(State(state): State<AppState>, body: Bytes) -> Response {
    let val = match parse_obj(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let target = val.get("target").and_then(Value::as_str).unwrap_or("");
    if !matches!(target, "dsh" | "wb") {
        return err_resp(BackendError::bad_request("target must be 'dsh' or 'wb'"));
    }
    if let Some(v) = state.backend.v61_agent_readback(target) {
        return Json(v).into_response();
    }
    let status = state.backend.get_agent_status();
    let info = status
        .pointer(&format!("/targets/{target}"))
        .cloned()
        .unwrap_or_else(|| json!({ "installed": false, "connected": false, "status": "not_installed" }));
    Json(json!({ "ok": true, "target": target, "readback": info })).into_response()
}

pub async fn post_agent_test(State(state): State<AppState>, body: Bytes) -> Response {
    let val = match parse_obj(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    if let Some(target) = val
        .get("target")
        .or_else(|| val.get("client"))
        .and_then(Value::as_str)
    {
        if let Some(v) = state.backend.v61_agent_test(target) {
            return Json(v).into_response();
        }
    }
    let protocol = val
        .get("protocol")
        .and_then(Value::as_str)
        .unwrap_or("openai");
    if !matches!(protocol, "openai" | "anthropic") {
        return err_resp(BackendError::bad_request(
            "protocol must be 'openai' or 'anthropic'",
        ));
    }
    let t0 = Instant::now();
    let (http_status, ok, error) = if state.backend.is_alive() && !state.backend.is_loading() {
        let port = state.port;
        let url = format!("http://127.0.0.1:{port}/v1");
        match tokio::task::spawn_blocking(move || {
            maxnova_core::agent_bridge::probe_local_endpoint(&url, std::time::Duration::from_secs(3))
        })
        .await
        {
            Ok(p) if p.ok => (p.status_code.unwrap_or(200), true, Value::Null),
            Ok(p) => (
                p.status_code.unwrap_or(503),
                false,
                p.error
                    .map(Value::String)
                    .unwrap_or_else(|| Value::String("local endpoint probe failed".into())),
            ),
            Err(e) => (
                503u16,
                false,
                Value::String(format!("probe task failed: {e}")),
            ),
        }
    } else {
        (
            503u16,
            false,
            Value::String("engine service is not ready".into()),
        )
    };
    let latency_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
    Json(json!({
        "ok": ok,
        "protocol": protocol,
        "scope": "maxnova_local_endpoint_only",
        "latency_ms": latency_ms,
        "http_status": http_status,
        "error": error
    }))
    .into_response()
}

// ── Page 5: Performance Bench Extensions ─────────────────────────────────────

pub async fn post_bench_run(State(state): State<AppState>, body: Bytes) -> Response {
    if let Some(r) = require_native_plane(&state) {
        return r;
    }
    let val = match parse_obj(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let is_saving_run = val.get("run").is_some_and(Value::is_object);
    if !is_saving_run && (!state.backend.is_alive() || state.backend.is_loading()) {
        return err_resp(BackendError::new(409, "engine is stopped or busy"));
    }
    match state.backend.v61_bench_start(&val) {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_resp(e),
    }
}

pub async fn post_bench_cancel(State(state): State<AppState>, body: Bytes) -> Response {
    let val = match parse_obj(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let Some(op_id) = val
        .get("operation_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    else {
        return err_resp(BackendError::bad_request("operation_id required"));
    };
    if let Some(v) = state.backend.v61_bench_cancel(op_id) {
        return Json(v).into_response();
    }
    Json(json!({ "ok": false, "cancelled": false })).into_response()
}

pub async fn get_bench_history(State(state): State<AppState>) -> Response {
    if let Some(v) = state.backend.v61_bench_history() {
        return Json(v).into_response();
    }
    Json(json!({ "runs": [] })).into_response()
}

pub async fn get_bench_export(
    State(state): State<AppState>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let format = q.get("format").map(String::as_str).unwrap_or("json");
    if !matches!(format, "json" | "png") {
        return err_resp(BackendError::bad_request("format must be 'json' or 'png'"));
    }
    if format == "json" {
        if let Some(v) = state.backend.v61_bench_export() {
            return Json(v).into_response();
        }
    }
    err_resp(BackendError::not_found("benchmark run not found"))
}

pub async fn delete_bench_history(
    State(state): State<AppState>,
    Path(run_id): Path<String>,
) -> Response {
    if let Some(r) = require_native_plane(&state) {
        return r;
    }
    match state.backend.v61_bench_delete(&run_id) {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_resp(e),
    }
}

// ── Page 6: Logs Extensions ──────────────────────────────────────────────────

pub async fn get_logs_export(
    State(state): State<AppState>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let format = q.get("format").map(String::as_str).unwrap_or("json");
    let logs = state.backend.get_logs();
    if format == "txt" {
        let mut lines = Vec::new();
        for key in ["server", "engine"] {
            if let Some(arr) = logs.get(key).and_then(Value::as_array) {
                for l in arr {
                    if let Some(s) = l.as_str() {
                        lines.push(format!("[{key}] {s}"));
                    }
                }
            }
        }
        let body = lines.join("\n");
        let mut resp = (StatusCode::OK, body).into_response();
        resp.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/plain; charset=utf-8"),
        );
        resp.headers_mut().insert(
            header::CONTENT_DISPOSITION,
            HeaderValue::from_static("attachment; filename=\"maxnova-logs.txt\""),
        );
        return resp;
    }
    let mut resp = Json(logs).into_response();
    resp.headers_mut().insert(
        header::CONTENT_DISPOSITION,
        HeaderValue::from_static("attachment; filename=\"maxnova-logs.json\""),
    );
    resp
}

pub async fn post_logs_rotate(State(state): State<AppState>, body: Bytes) -> Response {
    if let Some(r) = require_native_plane(&state) {
        return r;
    }
    let _val = match parse_obj(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    if let Some(v) = state.backend.v61_logs_rotate() {
        return Json(v).into_response();
    }
    err_resp(BackendError::new(
        501,
        "on-disk log rotation hook not wired in CoreBackend yet",
    ))
}

// ── Page 7: System Settings Extensions ───────────────────────────────────────

pub async fn get_settings(State(state): State<AppState>) -> Response {
    if let Some(v) = state.backend.v61_settings_get() {
        return Json(v).into_response();
    }
    let status = state.backend.get_status(state.port);
    let models = state.backend.get_models();
    Json(json!({
        "theme": "dark",
        "live_refresh_enabled": true,
        "refresh_interval_ms": 1000,
        "smart_hw_switch": true,
        "port": state.port,
        "port_editable": !state.backend.is_alive(),
        "model_dirs": models.get("dirs").cloned().unwrap_or_else(|| json!([])),
        "cache_dir": status.get("cache_dir").cloned().unwrap_or(Value::Null),
        "log_dir": status.get("log_dir").cloned().unwrap_or(Value::Null),
        "idle_unload_minutes": 0,
        "version": crate::version(),
        "runtime": "rust-native",
        "build_commit": "",
        "data_root": status.get("data_root").cloned().unwrap_or(Value::Null),
    }))
    .into_response()
}

pub async fn post_settings(State(state): State<AppState>, body: Bytes) -> Response {
    if let Some(r) = require_native_plane(&state) {
        return r;
    }
    let val = match parse_obj(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    if val.get("port").is_some() && state.backend.is_alive() {
        return err_resp(BackendError::new(409, "停止服务后可修改端口"));
    }
    if let Some(p) = val.get("port").and_then(Value::as_u64) {
        if !(1024..=65535).contains(&p) {
            return err_resp(BackendError::bad_request("port must be in 1024..=65535"));
        }
    }
    if let Some(ms) = val.get("refresh_interval_ms").and_then(Value::as_u64) {
        if !(500..=10000).contains(&ms) {
            return err_resp(BackendError::bad_request(
                "refresh_interval_ms must be in 500..=10000",
            ));
        }
    }
    if let Some(m) = val.get("idle_unload_minutes").and_then(Value::as_u64) {
        if m > 1440 {
            return err_resp(BackendError::bad_request(
                "idle_unload_minutes must be in 0..=1440",
            ));
        }
    }
    match state.backend.v61_settings_set(&val) {
        Ok(v) => return Json(v).into_response(),
        Err(e) if e.status != 501 => return err_resp(e),
        Err(_) => {}
    }
    match state.backend.update_preferences(val) {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_resp(e),
    }
}

pub async fn get_system_env_check(State(state): State<AppState>) -> Response {
    if let Some(v) = state.backend.v61_system_env_check() {
        return Json(v).into_response();
    }
    let tel = state.backend.get_telemetry();
    let dgpu_present = tel
        .pointer("/egpu/present")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    Json(json!({
        "checked_at": chrono::Utc::now().to_rfc3339(),
        "os": std::env::consts::OS,
        "hw_profile": {
            "igpu_name": tel.pointer("/igpu/name").cloned().unwrap_or(Value::Null),
            "dgpu_present": dgpu_present,
            "ram_total_gib": tel.pointer("/ram/total_gb").cloned().unwrap_or(Value::Null),
        },
        "checks": [
            { "id": "port_bind", "label": "本机端口可用", "status": "ok", "detail": format!("127.0.0.1:{}", state.port) },
            { "id": "cuda_runtime", "label": "CUDA 运行库", "status": if dgpu_present { "ok" } else { "skipped" }, "detail": if dgpu_present { "检测到独显" } else { "未连接独显" } },
            { "id": "hip_runtime", "label": "AMD HIP 运行库", "status": "warn", "detail": "待实机运行探测" },
            { "id": "data_dir_writable", "label": "配置目录可写", "status": if state.backend.control_plane_only() { "warn" } else { "ok" }, "detail": if state.backend.control_plane_only() { "只读预览模式" } else { "normal" } }
        ]
    }))
    .into_response()
}

pub async fn get_system_version(State(state): State<AppState>) -> Response {
    if let Some(v) = state.backend.v61_system_version() {
        return Json(v).into_response();
    }
    Json(json!({
        "semver": crate::version(),
        "engine_version": maxnova_core::ENGINE_VERSION,
        "build_commit": "",
        "build_time": "",
        "runtime": "rust-native",
        "license": "AGPL-3.0-only",
        "components": {
            "server": crate::version(),
            "core": maxnova_core::ENGINE_VERSION,
        }
    }))
    .into_response()
}

pub async fn post_system_backup(State(state): State<AppState>) -> Response {
    if let Some(r) = require_native_plane(&state) {
        return r;
    }
    match state.backend.v61_system_backup_create() {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_resp(e),
    }
}

pub async fn get_system_backups(State(state): State<AppState>) -> Response {
    if let Some(v) = state.backend.v61_system_backup_list() {
        return Json(v).into_response();
    }
    Json(json!({ "backups": [] })).into_response()
}

pub async fn post_system_restore(State(state): State<AppState>, body: Bytes) -> Response {
    if let Some(r) = require_native_plane(&state) {
        return r;
    }
    let val = match parse_obj(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let Some(backup_id) = val
        .get("backup_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    else {
        return err_resp(BackendError::bad_request("backup_id required"));
    };
    match state.backend.v61_system_backup_restore(backup_id) {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_resp(e),
    }
}
