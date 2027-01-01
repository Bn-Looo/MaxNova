//! Static frontend asset routes. A control-plane preview captures its nine
//! packaged assets once, before publication; no later GET opens a path.
use crate::AppState;
use axum::extract::{Path, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use maxnova_core::config::{
    read_checked_static_asset, MAX_CHECKED_STATIC_BYTES, PREVIEW_WEB_ASSETS,
};
use serde_json::json;
use std::collections::BTreeMap;
use std::io;
use std::path::{Component, Path as FsPath};
use std::sync::Arc;

const MAX_PREVIEW_FILE: u64 = 4 * 1024 * 1024;
const MAX_PREVIEW_TOTAL: usize = 16 * 1024 * 1024;

#[derive(Clone)]
pub(crate) enum StaticWeb {
    // Entire preview snapshot is valid, or none of it is published. No
    // native/disk fallback can occur for a failed preview.
    Preview(Option<Arc<BTreeMap<&'static str, Bytes>>>),
    Native,
}

impl StaticWeb {
    pub(crate) fn new(root: &FsPath, preview: bool) -> Self {
        if !preview {
            return Self::Native;
        }
        match Self::capture(root) {
            Ok(v) => Self::Preview(Some(Arc::new(v))),
            Err(e) => {
                tracing::warn!("preview packaged assets unavailable: {e}");
                Self::Preview(None)
            }
        }
    }
    fn capture(root: &FsPath) -> io::Result<BTreeMap<&'static str, Bytes>> {
        let mut total = 0usize;
        let mut loaded = BTreeMap::new();
        for name in PREVIEW_WEB_ASSETS {
            let bytes = read_checked_static_asset(root, FsPath::new(name), MAX_PREVIEW_FILE)?;
            // Basic asset envelope sanity (not a complete media decoder).
            let valid = if name.ends_with(".png") {
                bytes.len() >= 24 && bytes.starts_with(b"\x89PNG\r\n\x1a\n")
            } else if name.ends_with(".ico") {
                bytes.len() >= 6 && bytes.starts_with(&[0, 0, 1, 0])
            } else {
                std::str::from_utf8(&bytes).is_ok()
            };
            if !valid {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid packaged asset: {name}"),
                ));
            }
            total = total
                .checked_add(bytes.len())
                .ok_or_else(|| io::Error::other("preview asset size overflow"))?;
            if total > MAX_PREVIEW_TOTAL {
                return Err(io::Error::other("preview asset total exceeds limit"));
            }
            loaded.insert(name, Bytes::from(bytes));
        }
        Ok(loaded)
    }
    async fn read(&self, root: &FsPath, name: &str) -> io::Result<Bytes> {
        match self {
            Self::Preview(Some(snapshot)) => snapshot.get(name).cloned().ok_or_else(|| {
                io::Error::new(io::ErrorKind::NotFound, "asset not in packaged preview")
            }),
            Self::Preview(None) => Err(io::Error::new(
                io::ErrorKind::NotFound,
                "preview packaged assets unavailable",
            )),
            Self::Native => {
                let root = root.to_owned();
                let name = name.to_owned();
                // Native keeps its existing configurable web directory and
                // dynamic reads, but never follows linked/reparse assets.
                tokio::task::spawn_blocking(move || {
                    read_checked_static_asset(&root, FsPath::new(&name), MAX_CHECKED_STATIC_BYTES)
                        .map(Bytes::from)
                })
                .await
                .map_err(io::Error::other)?
            }
        }
    }
    fn native(&self) -> bool {
        matches!(self, Self::Native)
    }
}

fn response(
    bytes: Bytes,
    content_type: &'static str,
    cache_control: Option<&'static str>,
) -> Response {
    let mut builder = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, content_type);
    if let Some(cc) = cache_control {
        builder = builder.header(header::CACHE_CONTROL, cc);
    }
    builder.body(axum::body::Body::from(bytes)).unwrap()
}
fn missing(web: &StaticWeb) -> Response {
    let message = if matches!(web, StaticWeb::Preview(None)) {
        "preview packaged assets unavailable; reinstall intact candidate files"
    } else {
        "not found"
    };
    (StatusCode::NOT_FOUND, axum::Json(json!({"error":message}))).into_response()
}
async fn send_asset(
    state: &AppState,
    name: &str,
    content_type: &'static str,
    cache_control: Option<&'static str>,
) -> Response {
    match state.static_web.read(&state.web_dir, name).await {
        Ok(bytes) => response(bytes, content_type, cache_control),
        Err(_) => missing(&state.static_web),
    }
}

pub async fn get_index(State(state): State<AppState>) -> Response {
    send_asset(
        &state,
        "index.html",
        "text/html; charset=utf-8",
        Some("no-cache"),
    )
    .await
}
pub async fn get_chat(State(state): State<AppState>) -> Response {
    match state.static_web.read(&state.web_dir, "chat.html").await {
        Ok(bytes) => response(bytes, "text/html; charset=utf-8", Some("no-cache")),
        // Preserve native legacy fallback only for a truly missing chat file;
        // preview always requires chat and never falls back.
        Err(e) if state.static_web.native() && e.kind() == io::ErrorKind::NotFound => {
            send_asset(
                &state,
                "index.html",
                "text/html; charset=utf-8",
                Some("no-cache"),
            )
            .await
        }
        Err(_) => missing(&state.static_web),
    }
}
pub async fn get_css(State(state): State<AppState>) -> Response {
    send_asset(
        &state,
        "maxnova.css",
        "text/css; charset=utf-8",
        Some("no-cache"),
    )
    .await
}
pub async fn get_v61_styles_css(State(state): State<AppState>) -> Response {
    send_asset(
        &state,
        "styles.css",
        "text/css; charset=utf-8",
        Some("no-cache"),
    )
    .await
}
pub async fn get_v61_api_js(State(state): State<AppState>) -> Response {
    send_asset(
        &state,
        "api.js",
        "application/javascript; charset=utf-8",
        Some("no-cache"),
    )
    .await
}
pub async fn get_v61_app_js(State(state): State<AppState>) -> Response {
    send_asset(
        &state,
        "app.js",
        "application/javascript; charset=utf-8",
        Some("no-cache"),
    )
    .await
}
pub async fn get_v61_page_js(State(state): State<AppState>, Path(rel): Path<String>) -> Response {
    let normalized = rel.replace('\\', "/");
    if normalized.is_empty()
        || normalized.contains("..")
        || normalized.contains('/')
        || normalized.contains(':')
        || normalized.starts_with('.')
        || !normalized.ends_with(".js")
    {
        return (
            StatusCode::FORBIDDEN,
            axum::Json(json!({ "error": "forbidden" })),
        )
            .into_response();
    }
    let rel_path = FsPath::new(&normalized);
    if rel_path
        .components()
        .any(|c| !matches!(c, Component::Normal(_)))
    {
        return (
            StatusCode::FORBIDDEN,
            axum::Json(json!({ "error": "forbidden" })),
        )
            .into_response();
    }
    send_asset(
        &state,
        &format!("pages/{normalized}"),
        "application/javascript; charset=utf-8",
        Some("no-cache"),
    )
    .await
}
pub async fn get_maxnova_js(State(state): State<AppState>) -> Response {
    send_asset(
        &state,
        "maxnova.js",
        "application/javascript; charset=utf-8",
        Some("no-cache"),
    )
    .await
}
pub async fn get_chat_js(State(state): State<AppState>) -> Response {
    send_asset(
        &state,
        "chat.js",
        "application/javascript; charset=utf-8",
        Some("no-cache"),
    )
    .await
}
pub async fn get_stream_engine_js(State(state): State<AppState>) -> Response {
    send_asset(
        &state,
        "stream_engine.js",
        "application/javascript; charset=utf-8",
        Some("no-cache"),
    )
    .await
}
pub async fn get_v61_icons_js(State(state): State<AppState>) -> Response {
    send_asset(
        &state,
        "icons.js",
        "application/javascript; charset=utf-8",
        Some("no-cache"),
    )
    .await
}
pub async fn get_icon_asset(State(state): State<AppState>, Path(rel): Path<String>) -> Response {
    let normalized = rel.replace('\\', "/");
    if normalized.is_empty()
        || normalized.contains("..")
        || normalized.contains('/')
        || normalized.contains(':')
        || normalized.starts_with('.')
    {
        return (
            StatusCode::FORBIDDEN,
            axum::Json(json!({ "error": "forbidden" })),
        )
            .into_response();
    }
    let rel_path = FsPath::new(&normalized);
    if rel_path
        .components()
        .any(|c| !matches!(c, Component::Normal(_)))
    {
        return (
            StatusCode::FORBIDDEN,
            axum::Json(json!({ "error": "forbidden" })),
        )
            .into_response();
    }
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
    let resp = send_asset(&state, &format!("icons/{normalized}"), ctype, None).await;
    if resp.status() == StatusCode::NOT_FOUND {
        return send_asset(&state, &format!("assets/{normalized}"), ctype, None).await;
    }
    resp
}
pub async fn get_favicon(State(state): State<AppState>) -> Response {
    let resp = send_asset(&state, "assets/maxnova.ico", "image/x-icon", None).await;
    if resp.status() == StatusCode::NOT_FOUND {
        return send_asset(&state, "icons/maxnova.ico", "image/x-icon", None).await;
    }
    resp
}

pub async fn get_asset(State(state): State<AppState>, Path(rel): Path<String>) -> Response {
    let normalized = rel.replace('\\', "/");
    if normalized.is_empty()
        || normalized.contains("..")
        || normalized.contains('/')
        || normalized.contains(':')
        || normalized.starts_with('.')
    {
        return (
            StatusCode::FORBIDDEN,
            axum::Json(json!({ "error": "forbidden" })),
        )
            .into_response();
    }
    let rel_path = FsPath::new(&normalized);
    if rel_path
        .components()
        .any(|c| !matches!(c, Component::Normal(_)))
    {
        return (
            StatusCode::FORBIDDEN,
            axum::Json(json!({ "error": "forbidden" })),
        )
            .into_response();
    }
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
    send_asset(&state, &format!("assets/{normalized}"), ctype, None).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    struct Temp(PathBuf);
    impl Temp {
        fn new() -> Self {
            let p = std::env::temp_dir().join(format!("mn-static-{}", uuid::Uuid::new_v4()));
            fs::create_dir(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    fn assets(root: &FsPath) -> BTreeMap<&'static str, Vec<u8>> {
        fs::create_dir(root).unwrap();
        fs::create_dir(root.join("assets")).unwrap();
        let mut map = BTreeMap::new();
        for name in PREVIEW_WEB_ASSETS {
            let mut data = if name.ends_with(".png") {
                let mut x = b"\x89PNG\r\n\x1a\n".to_vec();
                x.resize(24, 1);
                x
            } else if name.ends_with(".ico") {
                vec![0, 0, 1, 0, 1, 0]
            } else {
                Vec::new()
            };
            data.extend(name.as_bytes());
            let dest = root.join(name);
            if let Some(parent) = dest.parent() {
                fs::create_dir_all(parent).unwrap();
            }
            fs::write(dest, &data).unwrap();
            map.insert(name, data);
        }
        map
    }
    #[tokio::test]
    async fn sealed_preview_never_reopens_changed_asset_paths() {
        let d = Temp::new();
        let web = d.0.join("web");
        let original = assets(&web);
        let snapshot = StaticWeb::new(&web, true);
        for (k, v) in &original {
            assert_eq!(snapshot.read(&web, k).await.unwrap().as_ref(), v);
        }
        let secret = d.0.join("external-model");
        fs::write(&secret, b"private sentinel").unwrap();
        fs::write(web.join("index.html"), b"different runtime bytes").unwrap();
        let link_target = PREVIEW_WEB_ASSETS
            .iter()
            .copied()
            .find(|n| n.ends_with(".js"))
            .unwrap();
        fs::remove_file(web.join(link_target)).unwrap();
        fs::hard_link(&secret, web.join(link_target)).unwrap();
        fs::rename(web.join("assets"), web.join("archived-assets")).unwrap();
        let outside = d.0.join("outside-assets");
        fs::create_dir(&outside).unwrap();
        fs::write(outside.join("maxnova.ico"), b"private sentinel").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&outside, web.join("assets")).unwrap();
        #[cfg(not(unix))]
        fs::rename(&outside, web.join("assets")).unwrap();
        for (k, v) in &original {
            assert_eq!(snapshot.read(&web, k).await.unwrap().as_ref(), v);
        }
        assert!(snapshot.read(&web, "assets/new-model").await.is_err());
        assert!(matches!(
            StaticWeb::new(&web, true),
            StaticWeb::Preview(None)
        ));
        assert_eq!(fs::read(secret).unwrap(), b"private sentinel");
    }
    #[tokio::test]
    async fn missing_corrupt_oversized_preview_never_falls_back_to_native() {
        let d = Temp::new();
        let web = d.0.join("web");
        let orig = assets(&web);
        let rm_target = PREVIEW_WEB_ASSETS
            .iter()
            .copied()
            .find(|n| *n != "index.html" && n.ends_with(".js"))
            .unwrap();
        fs::remove_file(web.join(rm_target)).unwrap();
        let missing = StaticWeb::new(&web, true);
        assert!(missing.read(&web, "index.html").await.is_err());
        fs::write(web.join(rm_target), &orig[rm_target]).unwrap();
        fs::write(web.join("assets/maxnova-logo.png"), b"not png").unwrap();
        assert!(matches!(
            StaticWeb::new(&web, true),
            StaticWeb::Preview(None)
        ));
        fs::write(
            web.join("assets/maxnova-logo.png"),
            &orig["assets/maxnova-logo.png"],
        )
        .unwrap();
        let f = fs::OpenOptions::new()
            .write(true)
            .open(web.join(rm_target))
            .unwrap();
        f.set_len(MAX_PREVIEW_FILE + 1).unwrap();
        drop(f);
        assert!(matches!(
            StaticWeb::new(&web, true),
            StaticWeb::Preview(None)
        ));
    }
    #[tokio::test]
    async fn native_dynamic_read_works_and_never_follows_linked_asset() {
        let d = Temp::new();
        let web = d.0.join("web");
        assets(&web);
        let native = StaticWeb::new(&web, false);
        fs::write(web.join("index.html"), b"new native").unwrap();
        assert_eq!(
            native.read(&web, "index.html").await.unwrap().as_ref(),
            b"new native"
        );
        let secret = d.0.join("old");
        fs::write(&secret, b"secret").unwrap();
        fs::remove_file(web.join("index.html")).unwrap();
        fs::hard_link(&secret, web.join("index.html")).unwrap();
        assert!(native.read(&web, "index.html").await.is_err());
        #[cfg(unix)]
        {
            fs::remove_file(web.join("index.html")).unwrap();
            std::os::unix::fs::symlink(&secret, web.join("index.html")).unwrap();
            assert!(native.read(&web, "index.html").await.is_err());
        }
        assert_eq!(fs::read(secret).unwrap(), b"secret");
    }
}
