//! Control, status, config, profile, cache, vision, telemetry, log & history HTTP handlers.
use crate::backend::BackendError;
use crate::AppState;
use axum::body::Bytes;
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};
use std::collections::HashMap;

fn err_response(err: BackendError) -> Response {
    let status = StatusCode::from_u16(err.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    (status, Json(err.to_json())).into_response()
}

fn parse_optional_json(bytes: &Bytes) -> Result<Value, Response> {
    if bytes.is_empty() {
        return Ok(json!({}));
    }
    parse_required_json(bytes)
}

fn parse_required_json(bytes: &Bytes) -> Result<Value, Response> {
    if bytes.is_empty() {
        return Err((StatusCode::BAD_REQUEST, Json(json!({ "error": "invalid JSON body" }))).into_response());
    }
    serde_json::from_slice::<Value>(bytes)
        .and_then(|v| if v.is_object(){Ok(v)} else {Err(<serde_json::Error as serde::de::Error>::custom("JSON object required"))})
        .map_err(|e| (StatusCode::BAD_REQUEST, Json(json!({ "error": format!("invalid JSON body: {e}") }))).into_response())
}

// ── GET routes ────────────────────────────────────────────────────────────────

pub async fn get_ping(State(state): State<AppState>) -> Response {
    let mut b=state.backend.get_ping(); add_identity(&state,&mut b); Json(b).into_response()
}

pub async fn get_health(State(state): State<AppState>) -> Response {
    let (code, mut body) = state.backend.get_health(); add_identity(&state,&mut body);
    let status = StatusCode::from_u16(code).unwrap_or(StatusCode::SERVICE_UNAVAILABLE);
    (status, Json(body)).into_response()
}

pub async fn get_v1_models(State(state): State<AppState>) -> Response {
    let backend = state.backend.clone();
    match tokio::task::spawn_blocking(move || backend.get_v1_models()).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_response(BackendError::internal(format!("model discovery failed: {e}"))),
    }
}

pub async fn get_models(State(state): State<AppState>) -> Response {
    let backend = state.backend.clone();
    match tokio::task::spawn_blocking(move || backend.get_models()).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_response(BackendError::internal(format!("get_models failed: {e}"))),
    }
}

pub async fn get_telemetry(State(state): State<AppState>) -> Response {
    let backend = state.backend.clone();
    match tokio::task::spawn_blocking(move || backend.get_telemetry()).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_response(BackendError::internal(format!("get_telemetry failed: {e}"))),
    }
}

pub async fn get_profiles(State(state): State<AppState>) -> Response {
    let backend = state.backend.clone();
    match tokio::task::spawn_blocking(move || backend.get_profiles()).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_response(BackendError::internal(format!("get_profiles failed: {e}"))),
    }
}

pub async fn get_config(State(state): State<AppState>) -> Response {
    let backend = state.backend.clone();
    match tokio::task::spawn_blocking(move || backend.get_config()).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_response(BackendError::internal(format!("get_config failed: {e}"))),
    }
}

pub async fn get_agent_status(State(state): State<AppState>) -> Response {
    let backend = state.backend.clone();
    match tokio::task::spawn_blocking(move || backend.get_agent_status()).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_response(BackendError::internal(format!("get_agent_status failed: {e}"))),
    }
}

pub async fn get_queue_status(State(state): State<AppState>) -> Response {
    Json(state.backend.get_queue_status()).into_response()
}

pub async fn get_vision_status(State(state): State<AppState>) -> Response {
    let backend = state.backend.clone();
    match tokio::task::spawn_blocking(move || backend.get_vision_status()).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_response(BackendError::internal(format!("get_vision_status failed: {e}"))),
    }
}

pub async fn get_kv_cache_status(State(state): State<AppState>) -> Response {
    let backend = state.backend.clone();
    match tokio::task::spawn_blocking(move || backend.get_kv_cache_status()).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_response(BackendError::internal(format!("get_kv_cache_status failed: {e}"))),
    }
}

pub async fn get_history(State(state): State<AppState>) -> Response {
    let backend = state.backend.clone();
    match tokio::task::spawn_blocking(move || backend.get_history()).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_response(BackendError::internal(format!("get_history failed: {e}"))),
    }
}

const LOGS_MAX_ENTRIES: usize = 500;

fn classify_log_category(msg: &str, source: &str) -> &'static str {
    let t = msg.to_ascii_lowercase();
    if t.contains("error")
        || t.contains("fail")
        || t.contains("exception")
        || t.contains("panic")
        || msg.contains("报错")
        || msg.contains("失败")
        || msg.contains("错误")
    {
        return "错误";
    }
    if t.contains("fallback")
        || t.contains("degrade")
        || msg.contains("降级")
        || msg.contains("回退")
    {
        return "回退";
    }
    if t.contains("gpu")
        || t.contains("igpu")
        || t.contains("egpu")
        || t.contains("dgpu")
        || t.contains("device")
        || t.contains("vram")
        || msg.contains("显存")
        || msg.contains("设备")
    {
        return "设备";
    }
    if t.contains("config")
        || t.contains("profile")
        || t.contains("tuning")
        || t.contains("settings")
        || msg.contains("配置")
    {
        return "配置";
    }
    if t.contains("chatcmpl")
        || t.contains("post /v1")
        || t.contains("/v1/")
        || t.contains("request")
        || msg.contains("请求")
    {
        return "请求";
    }
    if t.contains("load")
        || t.contains("unload")
        || t.contains("model")
        || t.contains("exl3")
        || t.contains("gguf")
        || msg.contains("模型")
    {
        return "模型";
    }
    if source == "engine" {
        "模型"
    } else {
        "服务"
    }
}

fn looks_like_rfc3339_prefix(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() >= 19
        && b[0].is_ascii_digit()
        && b[4] == b'-'
        && b[7] == b'-'
        && (b[10] == b'T' || b[10] == b' ')
        && b[13] == b':'
        && b[16] == b':'
}

fn looks_like_hms_prefix(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() >= 8
        && b[0].is_ascii_digit()
        && b[1].is_ascii_digit()
        && b[2] == b':'
        && b[3].is_ascii_digit()
        && b[4].is_ascii_digit()
        && b[5] == b':'
        && b[6].is_ascii_digit()
        && b[7].is_ascii_digit()
}

fn parse_log_line(raw: &str, source: &str) -> (String, String, &'static str) {
    let trimmed = raw.trim();
    let (ts, msg) = if let Some(rest) = trimmed.strip_prefix('[') {
        if let Some(end) = rest.find(']') {
            let inside = &rest[..end];
            if looks_like_rfc3339_prefix(inside) || looks_like_hms_prefix(inside) {
                (inside.to_string(), rest[end + 1..].trim_start().to_string())
            } else {
                (String::new(), trimmed.to_string())
            }
        } else {
            (String::new(), trimmed.to_string())
        }
    } else if looks_like_rfc3339_prefix(trimmed) {
        let end = trimmed.find(' ').unwrap_or(trimmed.len());
        let ts_part = &trimmed[..end];
        let msg_part = trimmed[end..].trim_start();
        (ts_part.to_string(), msg_part.to_string())
    } else {
        (String::new(), trimmed.to_string())
    };
    let cat = classify_log_category(&msg, source);
    (ts, msg, cat)
}

pub async fn get_logs(
    State(state): State<AppState>,
    Query(params): Query<HashMap<String, String>>,
) -> Response {
    let source = params
        .get("source")
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| matches!(s.as_str(), "all" | "server" | "engine"));
    let category = params
        .get("category")
        .map(|s| s.trim())
        .filter(|s| !s.is_empty() && *s != "全部");
    let query = params
        .get("q")
        .or_else(|| params.get("search"))
        .or_else(|| params.get("keyword"))
        .map(|s| s.trim())
        .filter(|s| !s.is_empty());
    let limit = params
        .get("limit")
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(250)
        .clamp(1, LOGS_MAX_ENTRIES);

    let raw = state
        .backend
        .v61_logs_query(source.as_deref(), query, limit)
        .unwrap_or_else(|| state.backend.get_logs());

    let want_server = source.is_none() || source.as_deref() == Some("all") || source.as_deref() == Some("server");
    let want_engine = source.is_none() || source.as_deref() == Some("all") || source.as_deref() == Some("engine");
    let q_lower = query.map(|s| s.to_ascii_lowercase());

    let mut server_out: Vec<String> = Vec::new();
    let mut engine_out: Vec<String> = Vec::new();
    let mut entries: Vec<Value> = Vec::new();

    for (src_name, enabled) in [("server", want_server), ("engine", want_engine)] {
        if !enabled {
            continue;
        }
        let Some(arr) = raw.get(src_name).and_then(Value::as_array) else {
            continue;
        };
        for item in arr {
            let Some(line) = item.as_str() else {
                continue;
            };
            let (ts, msg, cat) = parse_log_line(line, src_name);
            if let Some(want_cat) = category {
                if cat != want_cat {
                    continue;
                }
            }
            if let Some(ref ql) = q_lower {
                if !line.to_ascii_lowercase().contains(ql)
                    && !msg.to_ascii_lowercase().contains(ql)
                    && !cat.to_ascii_lowercase().contains(ql)
                {
                    continue;
                }
            }
            if src_name == "server" {
                server_out.push(line.to_string());
            } else {
                engine_out.push(line.to_string());
            }
            entries.push(json!({
                "timestamp": ts,
                "source": src_name,
                "category": cat,
                "message": msg,
            }));
        }
    }

    // Sort newest-first; RFC 3339 strings sort lexicographically accurately across midnight.
    // Empty timestamps sink to the bottom.
    entries.sort_by(|a, b| {
        let ta = a.get("timestamp").and_then(Value::as_str).unwrap_or("");
        let tb = b.get("timestamp").and_then(Value::as_str).unwrap_or("");
        match (ta.is_empty(), tb.is_empty()) {
            (true, true) => std::cmp::Ordering::Equal,
            (true, false) => std::cmp::Ordering::Greater,
            (false, true) => std::cmp::Ordering::Less,
            (false, false) => tb.cmp(ta),
        }
    });
    if entries.len() > limit {
        entries.truncate(limit);
    }
    let total = entries.len();

    Json(json!({
        "ok": true,
        "server": server_out,
        "engine": engine_out,
        "entries": entries,
        "total": total,
        "count": total,
        "max_entries": LOGS_MAX_ENTRIES,
    }))
    .into_response()
}

pub async fn get_status(State(state): State<AppState>) -> Response {
    let backend = state.backend.clone();
    let port = state.port;
    match tokio::task::spawn_blocking(move || backend.get_status(port)).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_response(BackendError::internal(format!("get_status failed: {e}"))),
    }
}

// ── POST routes ───────────────────────────────────────────────────────────────

fn add_identity(st:&AppState,b:&mut Value){b["pid"]=json!(std::process::id());b["instance_nonce"]=json!(st.instance_nonce.as_ref()); b["version"]=json!(crate::version());}

pub async fn post_shutdown(State(state): State<AppState>, body:Bytes) -> Response {
    let nonce=serde_json::from_slice::<Value>(&body).ok();
    if state.lan_request || nonce.as_ref().and_then(|b|b["instance_nonce"].as_str()) != Some(state.instance_nonce.as_ref()){
        return (StatusCode::FORBIDDEN,Json(json!({"error":"local matching instance_nonce required"}))).into_response()
    }
    let Some(tx)=state.shutdown_tx.clone() else{return err_response(BackendError::unavailable("no shutdown controller is attached"))};
    let backend=state.backend.clone();
    // Own the shutdown once authorized even if the client disconnects, but never claim success
    // or remove the controller if the worker/process-tree cleanup failed.
    let stop=tokio::spawn(async move{
        backend.stop_service().await?;
        tx.send(true).map_err(|_|BackendError::unavailable("shutdown controller is no longer attached"))?;
        Ok::<(),BackendError>(())
    });
    match stop.await{
        Ok(Ok(()))=>Json(json!({"status":"stopping","engine_stop_confirmed":true})).into_response(),
        Ok(Err(e))=>err_response(e),Err(e)=>err_response(BackendError::internal(format!("shutdown failed: {e}")))
    }
}

#[cfg(windows)]
fn open_url_shell_execute(url: &str) -> Result<(), String> {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;

    #[link(name = "shell32")]
    extern "system" {
        fn ShellExecuteW(
            hwnd: isize,
            lp_operation: *const u16,
            lp_file: *const u16,
            lp_parameters: *const u16,
            lp_directory: *const u16,
            n_show_cmd: i32,
        ) -> isize;
    }

    const SW_SHOWNORMAL: i32 = 1;
    let op: Vec<u16> = OsStr::new("open").encode_wide().chain(Some(0)).collect();
    let target: Vec<u16> = OsStr::new(url).encode_wide().chain(Some(0)).collect();
    let rc = unsafe {
        ShellExecuteW(
            0,
            op.as_ptr(),
            target.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            SW_SHOWNORMAL,
        )
    };
    if rc > 32 {
        Ok(())
    } else {
        Err(format!("ShellExecuteW failed with code {rc}"))
    }
}

pub async fn post_open_browser(State(state): State<AppState>) -> Response {
    let url = format!("http://127.0.0.1:{}/", state.port);
    #[cfg(windows)]
    {
        match open_url_shell_execute(&url) {
            Ok(()) => Json(json!({ "status": "opened", "url": url })).into_response(),
            Err(e) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": e })),
            )
                .into_response(),
        }
    }
    #[cfg(not(windows))]
    {
        (StatusCode::NOT_IMPLEMENTED, Json(json!({ "error": "native browser launch is Windows-only", "url": url }))).into_response()
    }
}

pub async fn post_service_stop(State(state): State<AppState>) -> Response {
    match state.backend.stop_service().await {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_response(e),
    }
}

pub async fn post_service_start(State(state): State<AppState>, body: Bytes) -> Response {
    let val = match parse_optional_json(&body) {Ok(v)=>v,Err(e)=>return e};
    match state.backend.start_service(val).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_response(e),
    }
}

pub async fn post_chat_cancel(State(state): State<AppState>, body: Bytes) -> Response {
    let val = match parse_optional_json(&body) {Ok(v)=>v,Err(e)=>return e};
    let rid = val
        .get("request_id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    if !crate::valid_request_id(&rid) {return err_response(BackendError::bad_request("valid request_id required"));}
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
    // The CAS envelope and nested snapshots cannot use duplicate keys to
    // alter the comparison or activate/reload target during deserialization.
    let val=match crate::gateway_contract::parse_unique(&body){Ok(v) if v.is_object()=>v,Ok(_)=>return err_response(BackendError::bad_request("profile save requires object")),Err(e)=>return err_response(e)};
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
    let val=match crate::gateway_contract::parse_unique(&body){Ok(v)=>v,Err(e)=>return err_response(e)};
    if let Err(e)=crate::gateway::SelectionInput::parse_mode(&val){return err_response(e);}
    match state.backend.switch_mode(val).await {Ok(v)=>Json(v).into_response(),Err(e)=>err_response(e)}
}
pub async fn post_load(State(state): State<AppState>, body: Bytes) -> Response {
    let val=match crate::gateway_contract::parse_unique(&body){Ok(v)=>v,Err(e)=>return err_response(e)};
    if let Err(e)=crate::gateway::SelectionInput::parse(&val){return err_response(e);}
    match state.backend.load_model(val).await {Ok(v)=>Json(v).into_response(),Err(e)=>err_response(e)}
}

pub async fn post_kv_cache_clear(State(state): State<AppState>, body: Bytes) -> Response {
    let val = match parse_required_json(&body) {Ok(v)=>v,Err(e)=>return e};
    let Some(scope)=val.get("scope").and_then(Value::as_str).map(|s|s.trim().to_ascii_lowercase()).filter(|s|matches!(s.as_str(),"all"|"gguf"|"basalt")) else {
        return err_response(BackendError::bad_request("explicit cache scope must be all, gguf or basalt"));
    };
    let Some(expected)=val.get("expected_profile_id").and_then(Value::as_str).filter(|id|!id.is_empty()&&id.len()<=256&&id.trim()==*id) else {
        return err_response(BackendError::bad_request("explicit expected_profile_id required"));
    };
    match state.backend.clear_kv_cache_for(&scope,expected) {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_response(e),
    }
}

pub async fn post_kv_cache_evict(State(state): State<AppState>, body: Bytes) -> Response {
    let val = match parse_required_json(&body) {Ok(v)=>v,Err(e)=>return e};
    let Some(quota_mib)=val.get("quota_mib").and_then(Value::as_i64).filter(|q|(0..=65536).contains(q)) else {
        return err_response(BackendError::bad_request("explicit quota_mib integer required"));
    };
    let Some(expected)=val.get("expected_profile_id").and_then(Value::as_str).filter(|id|!id.is_empty()&&id.len()<=256&&id.trim()==*id) else {
        return err_response(BackendError::bad_request("explicit expected_profile_id required"));
    };
    match state.backend.evict_kv_cache_for(Some(quota_mib),expected) {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_response(e),
    }
}

pub async fn post_kv_cache_expand(State(state): State<AppState>, body: Bytes) -> Response {
    let val=match parse_required_json(&body){Ok(v)=>v,Err(e)=>return e};
    let Some(mib)=val.get("mib").and_then(Value::as_i64).filter(|q|(512..=65536).contains(q)) else{
        return err_response(BackendError::bad_request("explicit mib integer between 512 and 65536 required"));
    };
    let Some(expected)=val.get("expected_profile_id").and_then(Value::as_str).filter(|id|!id.is_empty()&&id.len()<=256&&id.trim()==*id) else{
        return err_response(BackendError::bad_request("explicit expected_profile_id required"));
    };
    match state.backend.expand_kv_cache_for(mib,expected){
        Ok(v)=>Json(v).into_response(),Err(e)=>err_response(e)
    }
}

pub async fn get_operation(State(state):State<AppState>,axum::extract::Path(id):axum::extract::Path<String>) -> Response {
    match state.backend.operation_status(&id) {Ok(v)=>Json(v).into_response(),Err(e)=>err_response(e)}
}
