//! Static frontend asset routes with strict path-traversal protection and proper headers.
use crate::AppState;
use axum::extract::{Path, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use serde_json::json;
use std::path::{Component, Path as FsPath};

async fn send_file(path: &FsPath, content_type: &'static str, cache_control: Option<&'static str>) -> Response {
    match tokio::fs::read(path).await {
        Ok(bytes) => {
            let mut builder = Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, content_type);
            if let Some(cc) = cache_control {
                builder = builder.header(header::CACHE_CONTROL, cc);
            }
            builder.body(axum::body::Body::from(bytes)).unwrap()
        }
        Err(_) => (StatusCode::NOT_FOUND, axum::Json(json!({ "error": "not found" }))).into_response(),
    }
}

async fn send_text_unified(path: &FsPath, content_type: &'static str, cache_control: Option<&'static str>) -> Response {
    match tokio::fs::read_to_string(path).await {
        Ok(text) => {
            let unified = text
                .replace("MaxNova v4.2", "MaxNova v5.0")
                .replace("MaxNova v4.1", "MaxNova v5.0");
            let mut builder = Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, content_type);
            if let Some(cc) = cache_control {
                builder = builder.header(header::CACHE_CONTROL, cc);
            }
            builder.body(axum::body::Body::from(unified)).unwrap()
        }
        Err(_) => (StatusCode::NOT_FOUND, axum::Json(json!({ "error": "not found" }))).into_response(),
    }
}

pub async fn get_index(State(state): State<AppState>) -> Response {
    send_text_unified(&state.web_dir.join("index.html"), "text/html; charset=utf-8", Some("no-cache")).await
}

pub async fn get_chat(State(state): State<AppState>) -> Response {
    let chat = state.web_dir.join("chat.html");
    let target = if chat.is_file() {
        chat
    } else {
        state.web_dir.join("index.html")
    };
    send_text_unified(&target, "text/html; charset=utf-8", Some("no-cache")).await
}

pub async fn get_css(State(state): State<AppState>) -> Response {
    send_file(&state.web_dir.join("maxnova.css"), "text/css; charset=utf-8", Some("no-cache")).await
}

pub async fn get_maxnova_js(State(state): State<AppState>) -> Response {
    send_text_unified(&state.web_dir.join("maxnova.js"), "application/javascript; charset=utf-8", Some("no-cache")).await
}

pub async fn get_chat_js(State(state): State<AppState>) -> Response {
    send_file(&state.web_dir.join("chat.js"), "application/javascript; charset=utf-8", Some("no-cache")).await
}

pub async fn get_stream_engine_js(State(state): State<AppState>) -> Response {
    send_file(&state.web_dir.join("stream_engine.js"), "application/javascript; charset=utf-8", Some("no-cache")).await
}

pub async fn get_favicon(State(state): State<AppState>) -> Response {
    send_file(&state.web_dir.join("assets").join("maxnova.ico"), "image/x-icon", None).await
}

pub async fn get_asset(State(state): State<AppState>, Path(rel): Path<String>) -> Response {
    let normalized = rel.replace('\\', "/");
    if normalized.is_empty()
        || normalized.contains("..")
        || normalized.contains('/')
        || normalized.starts_with('.')
    {
        return (StatusCode::FORBIDDEN, axum::Json(json!({ "error": "forbidden" }))).into_response();
    }
    let rel_path = FsPath::new(&normalized);
    if rel_path
        .components()
        .any(|c| !matches!(c, Component::Normal(_)))
    {
        return (StatusCode::FORBIDDEN, axum::Json(json!({ "error": "forbidden" }))).into_response();
    }
    let full = state.web_dir.join("assets").join(rel_path);
    let ext = rel_path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let ctype = match ext.as_str() {
        "png" => "image/png",
        "ico" => "image/x-icon",
        "svg" => "image/svg+xml",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        _ => "application/octet-stream",
    };
    send_file(&full, ctype, None).await
}
