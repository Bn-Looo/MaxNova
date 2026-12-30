//! Full production embedded Axum 0.8 + Tokio + `maxnova-core::EngineManager` server
//! running in-process inside `MaxNova-Rust.exe` (zero Python, zero C#/.NET).

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use maxnova_core::EngineManager;
use maxnova_server::{build_router_with_port, resolve_repo_root, serve_loopback, EngineManagerBackend};
use tokio::sync::watch;

#[allow(dead_code)]
pub const ENGINE_VERSION: &str = maxnova_core::ENGINE_VERSION;
#[allow(dead_code)]
pub const SEMVER: &str = maxnova_core::SEMVER;

pub struct EmbeddedServerHandle {
    pub port: u16,
    #[allow(dead_code)]
    pub base_url: String,
    #[allow(dead_code)]
    pub mode: String,
    mgr: Arc<EngineManager>,
    shutdown_tx: watch::Sender<bool>,
    task: tokio::task::JoinHandle<()>,
}

impl EmbeddedServerHandle {
    pub fn request_service_start(&self) {
        let mgr = self.mgr.clone();
        let mode = if self.mode.is_empty() || self.mode == "auto" {
            None
        } else {
            Some(self.mode.clone())
        };
        tokio::spawn(async move {
            let _ = mgr.start_service(mode, None).await;
        });
    }

    pub fn request_service_stop(&self) {
        let mgr = self.mgr.clone();
        tokio::spawn(async move {
            mgr.stop_service().await;
        });
    }

    pub fn subscribe_shutdown(&self) -> watch::Receiver<bool> {
        self.shutdown_tx.subscribe()
    }

    pub async fn shutdown(self) {
        self.mgr.stop_service().await;
        let _ = self.shutdown_tx.send(true);
        let _ = tokio::time::timeout(std::time::Duration::from_secs(4), self.task).await;
    }

    pub fn signal_shutdown(&self) {
        let mgr = self.mgr.clone();
        let tx = self.shutdown_tx.clone();
        tokio::spawn(async move {
            mgr.stop_service().await;
            let _ = tx.send(true);
        });
    }
}

fn resolve_web_dir(repo_root: &PathBuf, explicit: Option<PathBuf>) -> PathBuf {
    if let Some(d) = explicit {
        if d.is_dir() {
            return d;
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join("web");
            if sibling.is_dir() {
                return sibling;
            }
        }
    }
    let mte_web = repo_root.join("mte-hip-engine").join("web");
    if mte_web.is_dir() {
        return mte_web;
    }
    PathBuf::from("web")
}

/// Start the full production Axum + Tokio + `EngineManager` server on `127.0.0.1:<port>`.
pub async fn start_embedded_server(
    port: u16,
    mode: String,
    web_dir: Option<PathBuf>,
    mut external_shutdown_rx: watch::Receiver<bool>,
) -> Result<EmbeddedServerHandle> {
    let repo_root = resolve_repo_root(web_dir.as_deref());
    let resolved_web_dir = resolve_web_dir(&repo_root, web_dir);

    let mgr = Arc::new(EngineManager::new(repo_root, port));
    mgr.spawn_background_tasks();

    let backend = Arc::new(EngineManagerBackend::new(mgr.clone()));
    let (internal_tx, internal_rx) = watch::channel(false);

    // Bridge external shutdown signal into internal shutdown channel
    let tx_bridge = internal_tx.clone();
    let mgr_for_shutdown = mgr.clone();
    tokio::spawn(async move {
        if external_shutdown_rx.changed().await.is_ok() && *external_shutdown_rx.borrow() {
            mgr_for_shutdown.stop_service().await;
            let _ = tx_bridge.send(true);
        }
    });

    let router = build_router_with_port(backend, resolved_web_dir, port, Some(internal_tx.clone()));

    // Bind & run Axum strictly on 127.0.0.1:<port>
    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel::<Result<()>>();
    let task = tokio::spawn(async move {
        let addr = format!("127.0.0.1:{port}");
        match tokio::net::TcpListener::bind(&addr).await {
            Ok(listener) => {
                let _ = ready_tx.send(Ok(()));
                drop(listener);
                // Re-bind via serve_loopback immediately (port is free right here)
                let _ = serve_loopback(port, router, internal_rx).await;
            }
            Err(e) => {
                let _ = ready_tx.send(Err(anyhow::anyhow!("failed to bind {addr}: {e}")));
            }
        }
    });

    ready_rx
        .await
        .map_err(|_| anyhow::anyhow!("embedded server startup channel dropped"))??;

    // Brief yield so `serve_loopback` completes its bind before WebView navigates
    tokio::time::sleep(std::time::Duration::from_millis(35)).await;

    Ok(EmbeddedServerHandle {
        port,
        base_url: format!("http://127.0.0.1:{port}"),
        mode,
        mgr,
        shutdown_tx: internal_tx,
        task,
    })
}
