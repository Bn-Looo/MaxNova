//! Full production embedded Axum 0.8 + Tokio + `maxnova-core::EngineManager` server
//! running in-process inside `MaxNova-Rust.exe` (zero Python, zero C#/.NET).

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use maxnova_core::EngineManager;
use maxnova_server::{build_router_with_port, resolve_repo_root, serve_bound_listener, EngineManagerBackend};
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
            if let Err(e) = mgr.start_service(mode, None).await { tracing::error!("service start failed: {e:#}"); }
        });
    }

    pub fn request_service_stop(&self) {
        let mgr = self.mgr.clone();
        tokio::spawn(async move {
            if let Err(err)=mgr.try_stop_service().await {
                tracing::error!("service stop not verified: {err:#}");
            }
        });
    }

    pub fn subscribe_shutdown(&self) -> watch::Receiver<bool> {
        self.shutdown_tx.subscribe()
    }

    pub async fn shutdown(&mut self) -> Result<()> {
        // Do not drop the manager or report success if the owned Job could not
        // confirm its exit. The GUI keeps the control plane available to retry.
        self.mgr.try_stop_service().await?;
        let _ = self.shutdown_tx.send(true);
        tokio::time::timeout(std::time::Duration::from_secs(4), &mut self.task)
            .await.map_err(|_| anyhow::anyhow!("HTTP listener did not finish before shutdown deadline"))??;
        Ok(())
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
    mgr:Arc<EngineManager>,
    port: u16,
    mode: String,
    web_dir: Option<PathBuf>,
    mut external_shutdown_rx: watch::Receiver<bool>,
) -> Result<EmbeddedServerHandle> {
    let (repo_root,resolved_web_dir)=if !maxnova_core::config::native_workers_enabled(){
        // Re-check exact packaged assets; never resolve a historic WebUI path.
        let web=maxnova_core::config::prepare_preview_web_dir(&std::env::current_exe()?,web_dir.as_deref())?;
        let root=web.parent().ok_or_else(||anyhow::anyhow!("preview asset directory lacks parent"))?.to_path_buf();
        (root,web)
    }else{
        let root=resolve_repo_root(web_dir.as_deref());let web=resolve_web_dir(&root,web_dir);(root,web)
    };

    if !mgr.storage_ready(){anyhow::bail!("candidate data root not exclusively owned");}
    let _=repo_root;
    mgr.spawn_background_tasks();

    let backend = Arc::new(EngineManagerBackend::new(mgr.clone()));
    let (internal_tx, internal_rx) = watch::channel(false);

    // Bridge external shutdown signal into internal shutdown channel
    let tx_bridge = internal_tx.clone();
    let mgr_for_shutdown = mgr.clone();
    tokio::spawn(async move {
        if external_shutdown_rx.changed().await.is_ok() && *external_shutdown_rx.borrow() {
            match mgr_for_shutdown.try_stop_service().await {
                Ok(()) => { let _=tx_bridge.send(true); }
                Err(e) => tracing::error!("external shutdown not verified: {e:#}"),
            }
        }
    });

    let router = build_router_with_port(backend, resolved_web_dir, port, Some(internal_tx.clone()));

    // Retain the actual bound socket. Never report ready then release the port.
    let addr = format!("127.0.0.1:{port}");
    let listener = tokio::net::TcpListener::bind(&addr).await.map_err(|e| {
        anyhow::anyhow!(
            "无法绑定唯一生效地址 {addr}: {e}（请检查端口是否被占用或修改 maxnova_config.json 的 app.listen_port）"
        )
    })?;
    let bound_port = listener.local_addr().map(|a| a.port()).unwrap_or(port);
    let task = tokio::spawn(async move {
        if let Err(e) = serve_bound_listener(listener, router, internal_rx).await {
            tracing::error!("embedded server stopped: {e:#}");
        }
    });

    Ok(EmbeddedServerHandle {
        port: bound_port,
        base_url: format!("http://127.0.0.1:{bound_port}"),
        mode,
        mgr,
        shutdown_tx: internal_tx,
        task,
    })
}
