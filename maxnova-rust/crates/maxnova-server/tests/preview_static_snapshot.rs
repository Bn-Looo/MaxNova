//! Real EngineManagerBackend + Axum router with isolated preview owner.
//! No native worker, no user assets or data. Static HTTP proof after mutation.
use axum::{
    body::{to_bytes, Body},
    http::Request,
};
use maxnova_core::{
    config::{PreviewStoreOwner, PREVIEW_WEB_ASSETS},
    EngineManager,
};
use maxnova_server::{build_router_with_port, EngineManagerBackend};
use std::{fs, path::PathBuf, sync::Arc};
use tower::ServiceExt;
struct Temp(PathBuf);
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
async fn get(r: &axum::Router, path: &str) -> (u16, Vec<u8>) {
    let resp = r
        .clone()
        .oneshot(
            Request::builder()
                .uri(path)
                .header("host", "127.0.0.1:18198")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    (
        resp.status().as_u16(),
        to_bytes(resp.into_body(), 1 << 20).await.unwrap().to_vec(),
    )
}
#[tokio::test]
async fn actual_preview_http_is_immutable_and_never_reopens_or_falls_back() {
    let temp =
        Temp(std::env::temp_dir().join(format!("mn-preview-static-{}", uuid::Uuid::new_v4())));
    fs::create_dir(&temp.0).unwrap();
    let exe = temp.0.join("fake-candidate.exe");
    fs::write(&exe, b"fixture").unwrap();
    let owner = PreviewStoreOwner::establish(&exe).unwrap();
    let web = temp.0.join("web");
    fs::create_dir(&web).unwrap();
    fs::create_dir(web.join("assets")).unwrap();
    for name in PREVIEW_WEB_ASSETS {
        let mut bytes = if name.ends_with(".png") {
            let mut a = b"\x89PNG\r\n\x1a\n".to_vec();
            a.resize(24, 1);
            a
        } else if name.ends_with(".ico") {
            vec![0, 0, 1, 0, 1, 0]
        } else {
            Vec::new()
        };
        bytes.extend(name.as_bytes());
        let dest = web.join(name);
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(dest, bytes).unwrap();
    }
    let mgr = Arc::new(EngineManager::new_control_plane(
        temp.0.clone(),
        18198,
        owner.clone(),
    ));
    let router = build_router_with_port(
        Arc::new(EngineManagerBackend::new(mgr.clone())),
        web.clone(),
        18198,
        None,
    );
    let paths: Vec<String> = std::iter::once("/".to_string())
        .chain(PREVIEW_WEB_ASSETS.iter().map(|n| format!("/{n}")))
        .collect();
    let mut original = Vec::new();
    for path in &paths {
        let r = get(&router, path).await;
        assert_eq!(r.0, 200, "path={path}");
        assert!(!r.1.is_empty());
        original.push(r.1);
    }
    let private = temp.0.join("private-file.gguf");
    fs::write(&private, b"private external sentinel").unwrap();
    fs::write(web.join("index.html"), b"changed after startup").unwrap();
    let link_target = PREVIEW_WEB_ASSETS
        .iter()
        .copied()
        .find(|n| n.ends_with(".js"))
        .unwrap();
    fs::remove_file(web.join(link_target)).unwrap();
    fs::hard_link(&private, web.join(link_target)).unwrap();
    fs::rename(web.join("assets"), web.join("old-assets")).unwrap();
    let foreign = temp.0.join("foreign-assets");
    fs::create_dir(&foreign).unwrap();
    fs::write(foreign.join("maxnova.ico"), b"private external sentinel").unwrap();
    fs::write(foreign.join("unknown.png"), b"private external sentinel").unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(&foreign, web.join("assets")).unwrap();
    #[cfg(not(unix))]
    fs::rename(&foreign, web.join("assets")).unwrap();
    for (i, path) in paths.iter().enumerate() {
        assert_eq!(get(&router, path).await, (200, original[i].clone()));
    }
    assert_eq!(get(&router, "/assets/unknown.png").await.0, 404);
    assert_eq!(get(&router, "/assets/name:stream").await.0, 403);
    let broken = build_router_with_port(Arc::new(EngineManagerBackend::new(mgr)), web, 18198, None);
    assert_eq!(get(&broken, "/").await.0, 404);
    assert_eq!(get(&broken, "/chat").await.0, 404);
    assert_eq!(get(&broken, "/api/status").await.0, 200);
    assert_eq!(fs::read(private).unwrap(), b"private external sentinel");
}
