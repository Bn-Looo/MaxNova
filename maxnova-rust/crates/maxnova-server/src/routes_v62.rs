//! MaxNova v6.2 management API routes (strictly loopback-only, never mounted on LAN/remote).
//!
//! Covers:
//! - `/api/env-check` (read-only Win32 environment check via `maxnova_core::env_check`)
//! - `/api/clients` & `/api/clients/{detect,preview,apply,restore,verify}`
//! - `/api/downloads/{catalog,list,start,pause,cancel}`
//! - `/api/updater/{status,check,verify,rollback}`
//! - `/api/system/{pick-directory,pick-file}` (zero cmd.exe / powershell.exe spawn)
//! - `/api/bench/{status,recommend}` + persistent in-memory bench run recording

use crate::backend::BackendError;
use crate::gateway_contract::parse_unique;
use crate::AppState;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use maxnova_core::client_adapters::{
    apply_adapter_patch, build_generic_templates, detect_all_clients, preview_adapter_patch,
    restore_adapter_backup, verify_client_connectivity, AdapterTarget, BackupReceipt, ClientId,
    ClientPathOverrides, WireProtocol,
};
use maxnova_core::downloader::recommended_catalog;
use maxnova_core::env_check::run_readonly_env_check;
use maxnova_core::updater::{verify_package_integrity, TrustedSourcePolicy, UpdateManifest};
use parking_lot::Mutex;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::Duration;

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

fn parse_client_id(s: &str) -> Result<ClientId, Response> {
    match s.trim().to_ascii_lowercase().as_str() {
        "dsh" => Ok(ClientId::Dsh),
        "dsh_go" | "dsh-go" | "dshgo" => Ok(ClientId::DshGo),
        "workbuddy" | "work_buddy" => Ok(ClientId::WorkBuddy),
        "alma" => Ok(ClientId::Alma),
        "cherry_studio" | "cherry-studio" | "cherrystudio" => Ok(ClientId::CherryStudio),
        "openclaw" | "open_claw" => Ok(ClientId::OpenClaw),
        "cline" => Ok(ClientId::Cline),
        "roo_code" | "roo-code" | "roocode" => Ok(ClientId::RooCode),
        "claude_code" | "claude-code" | "claudecode" => Ok(ClientId::ClaudeCode),
        "generic" => Ok(ClientId::Generic),
        _ => Err(err_resp(BackendError::bad_request(format!(
            "未知客户端 ID: {s}"
        )))),
    }
}

fn bench_store() -> &'static Mutex<Vec<Value>> {
    static STORE: OnceLock<Mutex<Vec<Value>>> = OnceLock::new();
    STORE.get_or_init(|| Mutex::new(Vec::new()))
}

// ── Read-only Environment Check (/api/env-check) ─────────────────────────────

pub async fn get_env_check(State(state): State<AppState>) -> Response {
    let backend = state.backend.clone();
    let port = state.port;
    match tokio::task::spawn_blocking(move || {
        let mut dirs: Vec<PathBuf> = Vec::new();
        if let Some(arr) = backend.get_config().get("model_dirs").and_then(Value::as_array) {
            for v in arr {
                if let Some(s) = v.as_str() {
                    if !s.trim().is_empty() {
                        dirs.push(PathBuf::from(s));
                    }
                }
            }
        }
        run_readonly_env_check(&dirs)
    })
    .await
    {
        Ok(report) => Json(json!({
            "ok": true,
            "port": port,
            "report": report,
        }))
        .into_response(),
        Err(e) => err_resp(BackendError::internal(format!("env_check failed: {e}"))),
    }
}

// ── Client Adapters (/api/clients*) ──────────────────────────────────────────

pub async fn get_clients(State(state): State<AppState>) -> Response {
    let active_port = state.port;
    let model_id = state.backend.model_name();
    let model_id_clone = model_id.clone();
    match tokio::task::spawn_blocking(move || {
        let clients = detect_all_clients(active_port, &ClientPathOverrides::default());
        let templates = build_generic_templates(
            active_port,
            if model_id_clone.is_empty() { "MaxNova" } else { &model_id_clone },
        );
        (clients, templates)
    })
    .await
    {
        Ok((clients, templates)) => Json(json!({
            "ok": true,
            "active_port": active_port,
            "active_model_id": model_id,
            "clients": clients,
            "generic_templates": templates,
        }))
        .into_response(),
        Err(e) => err_resp(BackendError::internal(format!("client detection failed: {e}"))),
    }
}

pub async fn post_clients_detect(State(state): State<AppState>, body: Bytes) -> Response {
    let val = match parse_obj(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let active_port = val
        .get("active_port")
        .and_then(Value::as_u64)
        .map(|p| p as u16)
        .filter(|p| *p >= 1024)
        .unwrap_or(state.port);
    match tokio::task::spawn_blocking(move || {
        detect_all_clients(active_port, &ClientPathOverrides::default())
    })
    .await
    {
        Ok(clients) => Json(json!({
            "ok": true,
            "active_port": active_port,
            "clients": clients,
        }))
        .into_response(),
        Err(e) => err_resp(BackendError::internal(format!("client detection failed: {e}"))),
    }
}

pub async fn post_clients_preview(State(state): State<AppState>, body: Bytes) -> Response {
    let val = match parse_obj(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let Some(cid_str) = val.get("client_id").and_then(Value::as_str) else {
        return err_resp(BackendError::bad_request("client_id required"));
    };
    let client = match parse_client_id(cid_str) {
        Ok(c) => c,
        Err(r) => return r,
    };
    let Some(cfg_path_str) = val.get("config_path").and_then(Value::as_str) else {
        return err_resp(BackendError::bad_request("config_path required"));
    };
    let model_id = val
        .get("model_id")
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| state.backend.model_name());
    let port = val
        .get("port")
        .and_then(Value::as_u64)
        .map(|p| p as u16)
        .filter(|p| *p >= 1024)
        .unwrap_or(state.port);
    let target = AdapterTarget::for_port(port, model_id, client.default_protocol());
    match preview_adapter_patch(client, PathBuf::from(cfg_path_str).as_path(), &target) {
        Ok(preview) => Json(json!({ "ok": true, "preview": preview })).into_response(),
        Err(e) => err_resp(BackendError::bad_request(e.to_string())),
    }
}

pub async fn post_clients_apply(State(state): State<AppState>, body: Bytes) -> Response {
    if let Some(r) = require_native_plane(&state) {
        return r;
    }
    let val = match parse_obj(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let confirmed = val.get("confirmed").and_then(Value::as_bool).unwrap_or(false);
    if !confirmed {
        return err_resp(BackendError::bad_request(
            "安全门禁：修改客户端配置前必须显式确认 (confirmed=true)",
        ));
    }
    let Some(cid_str) = val.get("client_id").and_then(Value::as_str) else {
        return err_resp(BackendError::bad_request("client_id required"));
    };
    let client = match parse_client_id(cid_str) {
        Ok(c) => c,
        Err(r) => return r,
    };
    let Some(cfg_path_str) = val.get("config_path").and_then(Value::as_str) else {
        return err_resp(BackendError::bad_request("config_path required"));
    };
    let model_id = val
        .get("model_id")
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| state.backend.model_name());
    let port = val
        .get("port")
        .and_then(Value::as_u64)
        .map(|p| p as u16)
        .filter(|p| *p >= 1024)
        .unwrap_or(state.port);
    let target = AdapterTarget::for_port(port, model_id, client.default_protocol());
    match apply_adapter_patch(client, PathBuf::from(cfg_path_str).as_path(), &target, true) {
        Ok(receipt) => Json(json!({ "ok": true, "receipt": receipt })).into_response(),
        Err(e) => err_resp(BackendError::internal(e.to_string())),
    }
}

pub async fn post_clients_restore(State(state): State<AppState>, body: Bytes) -> Response {
    if let Some(r) = require_native_plane(&state) {
        return r;
    }
    let val = match parse_obj(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let receipt_val = val.get("receipt").cloned().unwrap_or(val);
    let receipt: BackupReceipt = match serde_json::from_value(receipt_val) {
        Ok(r) => r,
        Err(e) => return err_resp(BackendError::bad_request(format!("invalid receipt: {e}"))),
    };
    match restore_adapter_backup(&receipt) {
        Ok(report) => Json(json!({ "ok": true, "report": report })).into_response(),
        Err(e) => err_resp(BackendError::internal(e.to_string())),
    }
}

pub async fn post_clients_verify(State(state): State<AppState>, body: Bytes) -> Response {
    let val = match parse_obj(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let Some(cid_str) = val.get("client_id").and_then(Value::as_str) else {
        return err_resp(BackendError::bad_request("client_id required"));
    };
    let client = match parse_client_id(cid_str) {
        Ok(c) => c,
        Err(r) => return r,
    };
    let port = val
        .get("port")
        .and_then(Value::as_u64)
        .map(|p| p as u16)
        .filter(|p| *p >= 1024)
        .unwrap_or(state.port);
    let model_id = val
        .get("model_id")
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| state.backend.model_name());
    let proto = match val.get("protocol").and_then(Value::as_str) {
        Some("anthropic_messages") | Some("anthropic") => WireProtocol::AnthropicMessages,
        Some("openai_responses") | Some("responses") => WireProtocol::OpenAiResponses,
        Some("openai_chat") | Some("openai") => WireProtocol::OpenAiChat,
        _ => client.default_protocol(),
    };
    let target = AdapterTarget::for_port(port, model_id, proto);
    let service_healthy = state.backend.is_alive() && !state.backend.is_loading();
    match tokio::task::spawn_blocking(move || {
        let det = maxnova_core::client_adapters::detect_client(
            client,
            port,
            &ClientPathOverrides::default(),
        );
        let report = verify_client_connectivity(client, &target, Duration::from_secs(10));
        (det, report)
    })
    .await
    {
        Ok((det, report)) => {
            let installed = det.installed;
            let config_valid = installed && det.config_exists && !det.port_mismatch;
            let config_reloaded = config_valid && report.model_listed;
            let real_request_ok = config_reloaded && report.inference_ok;
            let tiers = json!({
                "service_healthy": service_healthy,
                "client_installed": installed,
                "config_valid": config_valid,
                "config_reloaded": config_reloaded,
                "real_request_ok": real_request_ok,
                "multiturn_stream_tools_ok": false,
                "note": if !installed {
                    format!("{} 未在本机检测到安装（第 2 层停止；绝不拿 MaxNova 内部探针冒充客户端通过）", det.display_name)
                } else {
                    "前 5 层由本机真实探测生成；第 6 层多轮流式工具调用需客户端端到端实测确认".to_string()
                },
            });
            Json(json!({
                "ok": real_request_ok,
                "report": report,
                "detection": det,
                "tiers": tiers,
            }))
            .into_response()
        }
        Err(e) => err_resp(BackendError::internal(format!("verify_client failed: {e}"))),
    }
}

// ── Downloads Center (/api/downloads/*) ──────────────────────────────────────

pub async fn get_downloads_catalog(State(state): State<AppState>) -> Response {
    let tel = state.backend.get_telemetry();
    let ram_gib = tel
        .pointer("/ram/total_gb")
        .and_then(Value::as_f64)
        .unwrap_or(64.0)
        .max(1.0)
        .round() as u64;
    let has_dgpu = tel
        .pointer("/egpu/present")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let items = recommended_catalog(ram_gib, has_dgpu);
    Json(json!({
        "ok": true,
        "system_ram_gib": ram_gib,
        "has_dgpu": has_dgpu,
        "catalog": items,
    }))
    .into_response()
}

pub async fn get_downloads_list(State(state): State<AppState>) -> Response {
    let backend_list = state
        .backend
        .v61_download_list()
        .unwrap_or_else(|| json!({ "ok": true, "downloads": [], "tasks": [] }));
    Json(backend_list).into_response()
}

pub async fn post_downloads_start(State(state): State<AppState>, body: Bytes) -> Response {
    if let Some(r) = require_native_plane(&state) {
        return r;
    }
    let val = match parse_obj(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    if !val
        .get("user_confirmed")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        return err_resp(BackendError::bad_request(
            "安全门禁：发起模型下载前必须由用户显式确认 (user_confirmed=true)",
        ));
    }
    if val
        .get("repo_id")
        .or_else(|| val.get("url"))
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .is_none()
    {
        return err_resp(BackendError::bad_request("repo_id required"));
    }
    match state.backend.v61_download_start_json(&val) {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_resp(e),
    }
}

pub async fn post_downloads_pause(State(state): State<AppState>, body: Bytes) -> Response {
    let val = match parse_obj(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let Some(task_id) = val
        .get("task_id")
        .or_else(|| val.get("download_id"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    else {
        return err_resp(BackendError::bad_request("task_id required"));
    };
    match state.backend.v61_download_pause(task_id) {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_resp(e),
    }
}

pub async fn post_downloads_resume(State(state): State<AppState>, body: Bytes) -> Response {
    if let Some(r) = require_native_plane(&state) {
        return r;
    }
    let val = match parse_obj(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let Some(task_id) = val
        .get("task_id")
        .or_else(|| val.get("download_id"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    else {
        return err_resp(BackendError::bad_request("task_id required"));
    };
    match state.backend.v61_download_resume(task_id) {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_resp(e),
    }
}

pub async fn post_downloads_cancel(State(state): State<AppState>, body: Bytes) -> Response {
    let val = match parse_obj(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let Some(task_id) = val
        .get("task_id")
        .or_else(|| val.get("download_id"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    else {
        return err_resp(BackendError::bad_request("task_id required"));
    };
    match state.backend.v61_download_cancel(task_id) {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_resp(e),
    }
}

// ── Safe Updater (/api/updater/*) ────────────────────────────────────────────

pub async fn get_updater_status() -> Response {
    let policy = TrustedSourcePolicy::default();
    Json(json!({
        "ok": true,
        "current_version": maxnova_core::ENGINE_VERSION,
        "state": "idle",
        "signing_configured": policy.signing_configured,
        "auto_install_allowed": policy.signing_configured,
        "policy": {
            "allow_local_file": policy.allow_local_file,
            "allow_lan_http": policy.allow_lan_http,
            "https_required": true,
            "note": "默认 fail-closed：未配置商用签名密钥前禁止自动实装未签名更新包",
        }
    }))
    .into_response()
}

fn updater_pending_manifest() -> &'static Mutex<Option<UpdateManifest>> {
    static PENDING: OnceLock<Mutex<Option<UpdateManifest>>> = OnceLock::new();
    PENDING.get_or_init(|| Mutex::new(None))
}

fn read_manifest_from_source(
    source_url: &str,
    allow_local_test_source: bool,
) -> Result<UpdateManifest, BackendError> {
    let trimmed = source_url.trim();
    if trimmed.is_empty() {
        return Err(BackendError::bad_request("manifest_url 不能为空"));
    }
    if allow_local_test_source {
        let local_path = trimmed
            .strip_prefix("file:///")
            .or_else(|| trimmed.strip_prefix("file://"))
            .unwrap_or(trimmed);
        let p = PathBuf::from(local_path);
        if p.is_file() {
            let raw = std::fs::read_to_string(&p)
                .map_err(|e| BackendError::bad_request(format!("读取本地测试清单失败: {e}")))?;
            return serde_json::from_str::<UpdateManifest>(&raw)
                .map_err(|e| BackendError::bad_request(format!("测试清单 JSON 无效: {e}")));
        }
    }
    let is_https = trimmed.starts_with("https://");
    let is_loopback_http = allow_local_test_source
        && (trimmed.starts_with("http://127.0.0.1:") || trimmed.starts_with("http://localhost:"));
    if !is_https && !is_loopback_http {
        return Err(BackendError::new(
            403,
            "安全门禁：更新清单必须使用 HTTPS（本地回环 HTTP 需显式 allow_local_test_source=true）",
        ));
    }
    #[cfg(windows)]
    {
        use maxnova_core::downloader::{DownloadControl, RangeStreamTransport, WinHttpRangeTransport};
        let mut tx = WinHttpRangeTransport;
        let ctl = DownloadControl::default();
        let mut buf: Vec<u8> = Vec::new();
        tx.fetch_from(trimmed, 0, None, &ctl, &mut |chunk| {
            if buf.len() + chunk.len() > 1024 * 1024 {
                anyhow::bail!("更新清单超过 1 MiB 上限");
            }
            buf.extend_from_slice(chunk);
            Ok(())
        })
        .map_err(|e| BackendError::new(502, format!("拉取更新清单失败: {e}")))?;
        serde_json::from_slice::<UpdateManifest>(&buf)
            .map_err(|e| BackendError::bad_request(format!("远端更新清单 JSON 无效: {e}")))
    }
    #[cfg(not(windows))]
    {
        Err(BackendError::new(501, "非 Windows 平台暂未启用 WinHTTP 更新源拉取"))
    }
}

pub async fn post_updater_check(body: Bytes) -> Response {
    let val = match parse_obj(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let channel = val
        .get("channel")
        .and_then(Value::as_str)
        .unwrap_or("stable")
        .to_string();
    let policy = TrustedSourcePolicy::default();
    let manifest_url = val
        .get("manifest_url")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    let allow_local = val
        .get("allow_local_test_source")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let Some(url) = manifest_url else {
        return Json(json!({
            "ok": true,
            "current_version": maxnova_core::ENGINE_VERSION,
            "channel": channel,
            "update_available": false,
            "signing_configured": policy.signing_configured,
            "message": "未配置公网签名更新源（可传入受控测试清单 URL 验证更新链）",
        }))
        .into_response();
    };

    let current_ver = val
        .get("current_version")
        .and_then(Value::as_str)
        .unwrap_or(maxnova_core::SEMVER)
        .to_string();
    match tokio::task::spawn_blocking(move || read_manifest_from_source(&url, allow_local)).await {
        Ok(Ok(manifest)) => {
            let newer = match maxnova_core::updater::is_newer_version(&current_ver, &manifest.version) {
                Ok(b) => b,
                Err(e) => return err_resp(BackendError::bad_request(e.message_zh)),
            };
            if newer {
                *updater_pending_manifest().lock() = Some(manifest.clone());
            }
            Json(json!({
                "ok": true,
                "current_version": current_ver,
                "channel": channel,
                "update_available": newer,
                "target_version": manifest.version,
                "changelog": manifest.changelog,
                "package_url": manifest.package_url,
                "package_filename": manifest.package_filename,
                "size_bytes": manifest.size_bytes,
                "sha256": manifest.sha256,
                "signature": manifest.signature,
                "signing_configured": policy.signing_configured,
            }))
            .into_response()
        }
        Ok(Err(e)) => err_resp(e),
        Err(e) => err_resp(BackendError::internal(format!("updater check failed: {e}"))),
    }
}

pub async fn post_updater_download(State(state): State<AppState>, body: Bytes) -> Response {
    if let Some(r) = require_native_plane(&state) {
        return r;
    }
    let val = match parse_obj(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    if !val.get("confirmed").and_then(Value::as_bool).unwrap_or(false) {
        return err_resp(BackendError::bad_request(
            "安全门禁：下载更新包前必须显式传入 confirmed=true",
        ));
    }
    let manifest: UpdateManifest = if let Some(mval) = val.get("manifest") {
        match serde_json::from_value(mval.clone()) {
            Ok(m) => m,
            Err(e) => return err_resp(BackendError::bad_request(format!("invalid manifest: {e}"))),
        }
    } else if let Some(cached) = updater_pending_manifest().lock().clone() {
        cached
    } else {
        return err_resp(BackendError::bad_request("缺少 manifest，请先执行 /api/updater/check"));
    };
    let dest_dir = val
        .get("dest_dir")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("maxnova-updater-staging"));
    let allow_local = val
        .get("allow_local_test_source")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let url = manifest.package_url.clone();
    let filename = manifest.package_filename.clone();
    let expected_bytes = manifest.size_bytes;
    let expected_sha = manifest.sha256.clone();

    match tokio::task::spawn_blocking(move || -> Result<Value, BackendError> {
        std::fs::create_dir_all(&dest_dir)
            .map_err(|e| BackendError::internal(format!("创建更新暂存目录失败: {e}")))?;
        let part_path = dest_dir.join(format!("{filename}.part"));
        let final_path = dest_dir.join(&filename);
        if allow_local {
            let local_src = url
                .strip_prefix("file:///")
                .or_else(|| url.strip_prefix("file://"))
                .unwrap_or(&url);
            let src_p = PathBuf::from(local_src);
            if src_p.is_file() {
                std::fs::copy(&src_p, &part_path)
                    .map_err(|e| BackendError::internal(format!("复制本地测试更新包失败: {e}")))?;
                let sha = verify_package_integrity(&part_path, expected_bytes, &expected_sha)
                    .map_err(|e| BackendError::new(422, e.message_zh))?;
                let _ = std::fs::remove_file(&final_path);
                std::fs::rename(&part_path, &final_path)
                    .map_err(|e| BackendError::internal(format!("原子落盘更新包失败: {e}")))?;
                return Ok(json!({
                    "ok": true,
                    "downloaded": true,
                    "package_path": final_path.to_string_lossy(),
                    "size_bytes": expected_bytes,
                    "sha256": sha,
                }));
            }
        }
        #[cfg(windows)]
        {
            use maxnova_core::downloader::{DownloadControl, RangeStreamTransport, WinHttpRangeTransport};
            use std::io::Write;
            let existing = std::fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);
            let mut file = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&part_path)
                .map_err(|e| BackendError::internal(format!("打开更新包 .part 失败: {e}")))?;
            let mut tx = WinHttpRangeTransport;
            let ctl = DownloadControl::default();
            tx.fetch_from(&url, existing, None, &ctl, &mut |chunk| {
                file.write_all(chunk)?;
                Ok(())
            })
            .map_err(|e| BackendError::new(502, format!("下载更新包中断（保留 .part 可续传）: {e}")))?;
            let _ = file.flush();
            drop(file);
            let sha = verify_package_integrity(&part_path, expected_bytes, &expected_sha)
                .map_err(|e| BackendError::new(422, e.message_zh))?;
            let _ = std::fs::remove_file(&final_path);
            std::fs::rename(&part_path, &final_path)
                .map_err(|e| BackendError::internal(format!("原子落盘更新包失败: {e}")))?;
            Ok(json!({
                "ok": true,
                "downloaded": true,
                "package_path": final_path.to_string_lossy(),
                "size_bytes": expected_bytes,
                "sha256": sha,
            }))
        }
        #[cfg(not(windows))]
        {
            Err(BackendError::new(501, "非 Windows 平台暂未启用 WinHTTP 更新包下载"))
        }
    })
    .await
    {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => err_resp(e),
        Err(e) => err_resp(BackendError::internal(format!("updater download failed: {e}"))),
    }
}

pub async fn post_updater_apply(State(state): State<AppState>, body: Bytes) -> Response {
    if let Some(r) = require_native_plane(&state) {
        return r;
    }
    let val = match parse_obj(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    if !val.get("confirmed").and_then(Value::as_bool).unwrap_or(false) {
        return err_resp(BackendError::bad_request(
            "安全门禁：执行升级安装前必须显式传入 confirmed=true",
        ));
    }
    if state.backend.is_alive() && !val.get("ignore_busy_test").and_then(Value::as_bool).unwrap_or(false) {
        return err_resp(BackendError::new(
            409,
            "INFERENCE_BUSY：引擎正在运行或加载中，请先停止服务后再执行更新",
        ));
    }
    let Some(pkg_path) = val.get("package_path").and_then(Value::as_str).map(PathBuf::from) else {
        return err_resp(BackendError::bad_request("package_path required"));
    };
    let manifest: UpdateManifest = if let Some(mval) = val.get("manifest") {
        match serde_json::from_value(mval.clone()) {
            Ok(m) => m,
            Err(e) => return err_resp(BackendError::bad_request(format!("invalid manifest: {e}"))),
        }
    } else if let Some(cached) = updater_pending_manifest().lock().clone() {
        cached
    } else {
        return err_resp(BackendError::bad_request("manifest required"));
    };
    let install_dir = val
        .get("install_dir")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from);
    let backup_root = val
        .get("backup_root")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from);
    let allow_local = val
        .get("allow_local_test_source")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let expected_key_id = val.get("expected_key_id").and_then(Value::as_str).map(ToOwned::to_owned);
    let test_sig_hex = val.get("test_expected_sig_hex").and_then(Value::as_str).map(ToOwned::to_owned);
    let simulate_apply_fail = val
        .get("simulate_apply_failure")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let simulate_migrate_fail = val
        .get("simulate_migration_failure")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let config_path_opt = val
        .get("config_path")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from);
    let override_avail_disk = val.get("test_available_disk_bytes").and_then(Value::as_u64);

    let (Some(inst), Some(bk)) = (install_dir, backup_root) else {
        return err_resp(BackendError::bad_request(
            "安全事务升级必须显式指定 install_dir 与 backup_root",
        ));
    };

    // Guard against touching protected live directories via /api/updater/apply.
    let inst_low = inst.to_string_lossy().to_ascii_lowercase();
    for protected in [
        "maxnova-v61-installed",
        "maxnova-v61-release",
        "maxnova-v6-installed",
        "maxnova-v6-release",
    ] {
        if inst_low.contains(protected) {
            return err_resp(BackendError::new(
                403,
                format!("安全保护：拒绝向受保护现役目录执行自动更新 ({})", inst.display()),
            ));
        }
    }

    struct LocalTestKeyVerifier {
        want_key: String,
        want_sig: String,
    }
    impl maxnova_core::updater::SignatureVerifier for LocalTestKeyVerifier {
        fn verify(
            &self,
            m: &UpdateManifest,
            _sha256_hex: &str,
            _pkg: &std::path::Path,
        ) -> Result<(), maxnova_core::updater::UpdateError> {
            let sig = m.signature.as_ref().ok_or_else(|| {
                maxnova_core::updater::UpdateError::new(
                    "UNSIGNED_PACKAGE",
                    "更新包缺少数字签名声明，安全策略已阻断实装。",
                )
            })?;
            if sig.scheme.trim().is_empty() || sig.scheme.eq_ignore_ascii_case("none") {
                return Err(maxnova_core::updater::UpdateError::new(
                    "UNSIGNED_PACKAGE",
                    "更新包未签名（scheme=none），已拒绝实装。",
                ));
            }
            if sig.key_id == self.want_key && sig.signature_hex == self.want_sig {
                Ok(())
            } else {
                Err(maxnova_core::updater::UpdateError::new(
                    "SIGNATURE_MISMATCH",
                    "更新包签名校验失败，已拒绝实装。",
                ))
            }
        }
    }

    match tokio::task::spawn_blocking(move || -> Result<Value, BackendError> {
        let mut policy = TrustedSourcePolicy::default();
        if allow_local {
            policy.allow_local_file = true;
            policy.allow_lan_http = true;
        }
        let strict_verifier = maxnova_core::updater::DefaultStrictVerifier {
            policy: policy.clone(),
        };
        let test_verifier = match (expected_key_id, test_sig_hex) {
            (Some(k), Some(s)) if allow_local && !k.is_empty() && !s.is_empty() => {
                Some(LocalTestKeyVerifier {
                    want_key: k,
                    want_sig: s,
                })
            }
            _ => None,
        };
        let verifier_ref: &dyn maxnova_core::updater::SignatureVerifier = match &test_verifier {
            Some(tv) => tv,
            None => &strict_verifier,
        };

        // Discover existing tracked files inside install_dir so pre-upgrade snapshot captures them all.
        let mut tracked_owned: Vec<String> = Vec::new();
        for candidate in [
            "MaxNova.exe",
            "BINARY_SHA256.json",
            "BUILD_META.json",
            "Rollback-MaxNova-v62.ps1",
            "VERSION.txt",
            "web/index.html",
            "web/app.js",
        ] {
            if inst.join(candidate).is_file() {
                tracked_owned.push(candidate.to_string());
            }
        }
        if let Ok(pkg_raw) = std::fs::read_to_string(&pkg_path) {
            if let Ok(pkg_json) = serde_json::from_str::<Value>(&pkg_raw) {
                if let Some(files_map) = pkg_json.get("files").and_then(Value::as_object) {
                    for rel in files_map.keys() {
                        if !rel.contains("..")
                            && inst.join(rel).is_file()
                            && !tracked_owned.iter().any(|x| x == rel)
                        {
                            tracked_owned.push(rel.clone());
                        }
                    }
                }
            }
        }
        let tracked_refs: Vec<&str> = tracked_owned.iter().map(String::as_str).collect();
        let cfg_path = config_path_opt.or_else(|| {
            let candidate = inst.join("MaxNova-v6-native-data").join("maxnova_config.json");
            candidate.is_file().then_some(candidate)
        });
        let avail_disk = override_avail_disk.unwrap_or_else(|| {
            maxnova_core::downloader::query_disk_free_bytes(&inst).unwrap_or(100 * 1024 * 1024 * 1024)
        });

        let current_ver = val
            .get("current_version")
            .and_then(Value::as_str)
            .unwrap_or(maxnova_core::SEMVER);
        let mut coord = maxnova_core::updater::UpdateCoordinator::new(current_ver, policy);
        let target_ver_for_migrate = manifest.version.clone();
        let pkg_fname = manifest.package_filename.clone();
        let cfg_for_migrate = cfg_path.clone();

        let snap = coord
            .apply_staged_update(
                &manifest,
                &pkg_path,
                &inst,
                &bk,
                &tracked_refs,
                cfg_path.as_deref(),
                true,
                0,
                avail_disk,
                verifier_ref,
                |staged, dst_dir| {
                    let mut written: Vec<String> = Vec::new();
                    // Support JSON file-bundle packages (`{"files": {"rel/path": "content"}}`) or single file swap.
                    let maybe_bundle = std::fs::read_to_string(staged)
                        .ok()
                        .and_then(|s| serde_json::from_str::<Value>(&s).ok());
                    if let Some(files_obj) = maybe_bundle
                        .as_ref()
                        .and_then(|j| j.get("files"))
                        .and_then(Value::as_object)
                    {
                        for (rel, content_val) in files_obj {
                            if rel.contains("..") || std::path::Path::new(rel).is_absolute() {
                                return Err(maxnova_core::updater::UpdateError::new(
                                    "UNSAFE_PACKAGE_PATH",
                                    format!("更新包包含非法相对路径: {rel}"),
                                ));
                            }
                            let dst = dst_dir.join(rel);
                            if let Some(p) = dst.parent() {
                                std::fs::create_dir_all(p).map_err(|e| {
                                    maxnova_core::updater::UpdateError::new(
                                        "APPLY_IO_ERROR",
                                        format!("创建更新目标目录失败: {e}"),
                                    )
                                })?;
                            }
                            let tmp = dst.with_extension("apply.tmp");
                            let bytes = match content_val {
                                Value::String(s) => s.as_bytes().to_vec(),
                                other => serde_json::to_vec_pretty(other).unwrap_or_default(),
                            };
                            std::fs::write(&tmp, &bytes).map_err(|e| {
                                maxnova_core::updater::UpdateError::new(
                                    "APPLY_IO_ERROR",
                                    format!("写入更新临时文件失败: {e}"),
                                )
                            })?;
                            let _ = std::fs::remove_file(&dst);
                            std::fs::rename(&tmp, &dst).map_err(|e| {
                                maxnova_core::updater::UpdateError::new(
                                    "APPLY_IO_ERROR",
                                    format!("替换目标文件失败: {e}"),
                                )
                            })?;
                            written.push(rel.clone());
                            if simulate_apply_fail {
                                return Err(maxnova_core::updater::UpdateError::new(
                                    "APPLY_INTERRUPTED",
                                    "更新文件替换中途中断，已触发事务回滚。",
                                ));
                            }
                        }
                    } else {
                        let dst = dst_dir.join(&pkg_fname);
                        let tmp = dst.with_extension("apply.tmp");
                        std::fs::copy(staged, &tmp).map_err(|e| {
                            maxnova_core::updater::UpdateError::new(
                                "APPLY_IO_ERROR",
                                format!("复制更新文件失败: {e}"),
                            )
                        })?;
                        let _ = std::fs::remove_file(&dst);
                        std::fs::rename(&tmp, &dst).map_err(|e| {
                            maxnova_core::updater::UpdateError::new(
                                "APPLY_IO_ERROR",
                                format!("原子替换更新文件失败: {e}"),
                            )
                        })?;
                        written.push(pkg_fname.clone());
                        if simulate_apply_fail {
                            return Err(maxnova_core::updater::UpdateError::new(
                                "APPLY_INTERRUPTED",
                                "更新文件替换中途中断，已触发事务回滚。",
                            ));
                        }
                    }
                    Ok(written)
                },
                |_dst_dir| {
                    if let Some(cp) = cfg_for_migrate.as_ref() {
                        if cp.is_file() {
                            let raw = std::fs::read_to_string(cp).map_err(|e| {
                                maxnova_core::updater::UpdateError::new(
                                    "MIGRATION_READ_FAILED",
                                    format!("读取用户配置迁移失败: {e}"),
                                )
                            })?;
                            let mut cfg_json: Value = serde_json::from_str(&raw).map_err(|e| {
                                maxnova_core::updater::UpdateError::new(
                                    "MIGRATION_PARSE_FAILED",
                                    format!("解析用户配置 JSON 失败: {e}"),
                                )
                            })?;
                            if let Some(obj) = cfg_json.as_object_mut() {
                                obj.insert(
                                    "migrated_to_version".into(),
                                    Value::String(target_ver_for_migrate.clone()),
                                );
                            }
                            let tmp = cp.with_extension("mig.tmp");
                            std::fs::write(
                                &tmp,
                                serde_json::to_vec_pretty(&cfg_json).unwrap_or_default(),
                            )
                            .map_err(|e| {
                                maxnova_core::updater::UpdateError::new(
                                    "MIGRATION_WRITE_FAILED",
                                    format!("写入迁移后配置失败: {e}"),
                                )
                            })?;
                            let _ = std::fs::remove_file(cp);
                            std::fs::rename(&tmp, cp).map_err(|e| {
                                maxnova_core::updater::UpdateError::new(
                                    "MIGRATION_RENAME_FAILED",
                                    format!("提交迁移配置失败: {e}"),
                                )
                            })?;
                        }
                    }
                    if simulate_migrate_fail {
                        return Err(maxnova_core::updater::UpdateError::new(
                            "MIGRATION_CHECK_FAILED",
                            "配置迁移后校验未通过，已自动回滚至升级前版本与配置。",
                        ));
                    }
                    Ok(())
                },
            )
            .map_err(|e| {
                let status = match e.code.as_str() {
                    "UNSIGNED_PACKAGE"
                    | "SIGNING_NOT_CONFIGURED"
                    | "SIGNATURE_MISMATCH"
                    | "UNKNOWN_SIGNING_KEY"
                    | "UNTRUSTED_CERT_THUMBPRINT"
                    | "LOCAL_SOURCE_DISABLED"
                    | "INSECURE_HTTP"
                    | "UNTRUSTED_HOST" => 403,
                    "INSUFFICIENT_DISK_SPACE" | "INFERENCE_BUSY" => 409,
                    "SHA256_MISMATCH" | "SIZE_MISMATCH" => 422,
                    _ => 500,
                };
                let rolled_back = matches!(
                    coord.state,
                    maxnova_core::updater::UpdateState::Failed {
                        rolled_back: true,
                        ..
                    }
                );
                BackendError::new(
                    status,
                    format!("[{}] {} (rolled_back={})", e.code, e.message_zh, rolled_back),
                )
            })?;

        Ok(json!({
            "ok": true,
            "applied": true,
            "target_version": manifest.version,
            "sha256": manifest.sha256,
            "snapshot_dir": snap.backup_dir,
            "backup_id": snap.backup_id,
            "backed_up_files": snap.backed_up_files,
            "state": coord.state,
        }))
    })
    .await
    {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => err_resp(e),
        Err(e) => err_resp(BackendError::internal(format!("updater apply task failed: {e}"))),
    }
}

pub async fn post_updater_verify(body: Bytes) -> Response {
    let val = match parse_obj(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let Some(pkg_path) = val.get("package_path").and_then(Value::as_str) else {
        return err_resp(BackendError::bad_request("package_path required"));
    };
    let Some(manifest_val) = val.get("manifest") else {
        return err_resp(BackendError::bad_request("manifest required"));
    };
    let manifest: UpdateManifest = match serde_json::from_value(manifest_val.clone()) {
        Ok(m) => m,
        Err(e) => return err_resp(BackendError::bad_request(format!("invalid manifest: {e}"))),
    };
    match verify_package_integrity(
        PathBuf::from(pkg_path).as_path(),
        manifest.size_bytes,
        &manifest.sha256,
    ) {
        Ok(digest) => Json(json!({
            "ok": true,
            "sha256": digest,
            "verified": true,
        }))
        .into_response(),
        Err(e) => err_resp(BackendError::new(422, e.message_zh)),
    }
}

pub async fn post_updater_rollback(State(state): State<AppState>, body: Bytes) -> Response {
    if let Some(r) = require_native_plane(&state) {
        return r;
    }
    let val = match parse_obj(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let snap_dir = val
        .get("snapshot_dir")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let Some(snap_path) = snap_dir.map(PathBuf::from) else {
        return err_resp(BackendError::not_found(
            "未指定或未检测到有效的备份快照目录（拒绝回退调用卸载程序）",
        ));
    };
    let manifest_file = snap_path.join("snapshot.json");
    if !manifest_file.is_file() {
        return err_resp(BackendError::not_found(format!(
            "备份快照清单不存在: {}（已中止回滚，不会触发卸载）",
            manifest_file.display()
        )));
    }
    let raw = match std::fs::read_to_string(&manifest_file) {
        Ok(s) => s,
        Err(e) => return err_resp(BackendError::bad_request(format!("无法读取快照清单: {e}"))),
    };
    let snap: maxnova_core::updater::BackupSnapshot = match serde_json::from_str(&raw) {
        Ok(s) => s,
        Err(e) => return err_resp(BackendError::bad_request(format!("快照清单格式损坏: {e}"))),
    };
    match maxnova_core::updater::rollback_from_snapshot(&snap, &[]) {
        Ok(()) => Json(json!({
            "ok": true,
            "rolled_back": true,
            "snapshot_dir": snap_path.to_string_lossy(),
        }))
        .into_response(),
        Err(e) => err_resp(BackendError::internal(e.message_zh)),
    }
}

// ── Native Loopback File/Directory Pickers (zero cmd/powershell) ─────────────

pub async fn post_system_pick_directory(State(state): State<AppState>, body: Bytes) -> Response {
    if let Some(r) = require_native_plane(&state) {
        return r;
    }
    let val = match parse_obj(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    if let Some(p) = val.get("path").and_then(Value::as_str) {
        let pb = PathBuf::from(p.trim());
        if pb.is_dir() {
            return Json(json!({ "ok": true, "path": pb.to_string_lossy() })).into_response();
        }
        return err_resp(BackendError::bad_request(format!("目录不存在: {}", p.trim())));
    }
    Json(json!({
        "ok": false,
        "cancelled": false,
        "message": "请在桌面客户端原生对话框中选择目录，或直接输入完整绝对路径进行校验",
    }))
    .into_response()
}

pub async fn post_system_pick_file(State(state): State<AppState>, body: Bytes) -> Response {
    if let Some(r) = require_native_plane(&state) {
        return r;
    }
    let val = match parse_obj(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    if let Some(p) = val.get("path").and_then(Value::as_str) {
        let pb = PathBuf::from(p.trim());
        if pb.is_file() {
            let size = std::fs::metadata(&pb).map(|m| m.len()).unwrap_or(0);
            return Json(json!({
                "ok": true,
                "path": pb.to_string_lossy(),
                "size_bytes": size,
            }))
            .into_response();
        }
        return err_resp(BackendError::bad_request(format!("文件不存在: {}", p.trim())));
    }
    Json(json!({
        "ok": false,
        "cancelled": false,
        "message": "请在桌面客户端原生对话框中选择模型文件，或直接输入完整绝对路径进行校验",
    }))
    .into_response()
}

// ── Benchmark Status, Save & Recommend (/api/bench/{status,recommend}) ───────

pub async fn post_models_sidecar_bind(State(state): State<AppState>, body: Bytes) -> Response {
    if let Some(r) = require_native_plane(&state) {
        return r;
    }
    let val = match parse_obj(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let Some(model_path) = val.get("model_path").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()) else {
        return err_resp(BackendError::bad_request("model_path required"));
    };
    let mmproj = val.get("mmproj_path").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()).map(PathBuf::from);
    let dflash2 = val.get("dflash2_path").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()).map(PathBuf::from);
    let model = PathBuf::from(model_path);
    let backend = state.backend.clone();
    match tokio::task::spawn_blocking(move || {
        backend.v62_bind_model_sidecar(&model, mmproj.as_deref(), dflash2.as_deref())
    })
    .await
    {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => err_resp(e),
        Err(e) => err_resp(BackendError::internal(format!("sidecar bind failed: {e}"))),
    }
}

pub async fn get_bench_status(State(state): State<AppState>) -> Response {
    let persisted_count = state
        .backend
        .v61_bench_history()
        .and_then(|v| v.get("runs").and_then(Value::as_array).map(|a| a.len()));
    let history_count = persisted_count.unwrap_or_else(|| bench_store().lock().len());
    Json(json!({
        "ok": true,
        "running": false,
        "engine_alive": state.backend.is_alive(),
        "active_mode": state.backend.active_mode(),
        "active_model": state.backend.model_name(),
        "saved_runs": history_count,
    }))
    .into_response()
}

pub async fn post_bench_recommend(State(state): State<AppState>, body: Bytes) -> Response {
    let val = match parse_obj(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    // Persist the submitted run into both EngineManager's persistent bench_runs.json and fallback store.
    if let Some(run) = val.get("run").filter(|v| v.is_object()) {
        let _ = state
            .backend
            .v61_bench_start(&json!({ "mode": "record", "record": run }));
        let mut q = bench_store().lock();
        q.push(run.clone());
        if q.len() > 200 {
            let drop_n = q.len() - 200;
            q.drain(0..drop_n);
        }
    }
    let decode_tps = val
        .pointer("/run/decode_tps")
        .or_else(|| val.get("decode_tps"))
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let prefill_tps = val
        .pointer("/run/prefill_tps")
        .or_else(|| val.get("prefill_tps"))
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let mode = state.backend.active_mode();
    let policy = if decode_tps >= 60.0 {
        "speed_sprint"
    } else {
        "stable_first"
    };
    let budget = if prefill_tps >= 2500.0 {
        "full_capacity"
    } else {
        "balanced"
    };
    Json(json!({
        "ok": true,
        "recommendation": {
            "active_mode": mode,
            "run_policy": policy,
            "resource_budget": budget,
            "reason": format!(
                "基于实测 decode={decode_tps:.1} tok/s, prefill={prefill_tps:.1} tok/s 生成推荐策略"
            ),
        },
        "saved_runs": bench_store().lock().len(),
    }))
    .into_response()
}
