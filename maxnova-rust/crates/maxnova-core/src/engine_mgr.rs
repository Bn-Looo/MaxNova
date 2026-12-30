//! Unified `EngineManager` orchestrating:
//! - Active worker lifecycle (`MaxNovaFusionWorker` for iGPU v5 `.gguf` and `BasaltServeWorker` for dual-GPU `.basalt`)
//! - Service start/stop, mode switch, model load, cancel active request
//! - Async streaming generation returning `tokio::sync::mpsc::Receiver<GenEvent>`
//! - Full `/api/status`, `/api/telemetry`, `/api/config`, `/api/profiles`, `/api/models`,
//!   `/api/queue/status`, `/api/kv-cache/*`, `/api/history`, `/api/logs`, `/api/agent/*`, `/api/vision/status`
//! - Idle auto-stop watchdog task
//! ZERO Python runtime calls.

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

use crate::cache::{
    clear_disk_kv_cache, evict_disk_kv_cache_lru, get_disk_kv_cache_info, SessionPrefixManager,
};
use crate::config::{
    load_user_store, resolve_v5_mode, save_user_store, user_config_path, vision_res_max_px,
    Profile, RuntimeConfig, UserStore, CTX_1M, DEFAULT_PORT, ENGINE_NAME, ENGINE_VERSION,
    LOOPBACK_HOST,
};
use crate::models::{
    discover_standard_model_dirs, find_basalt_profile_path, find_basalt_vision_exe,
    find_dflash2_path, find_hip_vision_daemon_exe, find_mmproj_for_model, find_repo_root,
    model_context_ceiling, resolve_basalt_012_exe, resolve_basalt_kernel, resolve_basalt_twin_exe,
    resolve_fusion_exe, scan_local_models, LocalModelInfo,
};
use crate::policy::{
    backend_label, detect_hardware_tier, select_auto_policy, AutoPolicyInput,
};
use crate::scheduler::{compute_session_key, NovaConcurrentScheduler};
use crate::telemetry::{
    detect_igpu_name, detect_system_ram_tier, TelemetryStore,
};
use crate::think_guard::{
    ActiveRequestState, HistoryEntry, LogBuffer, RequestCancelHandle, SessionTotals, Timings,
};
use crate::worker_basalt::{
    BasaltSamplingParams, BasaltServeWorker, BasaltStreamEvent, BasaltWorkerConfig,
};
use crate::worker_igpu::{
    FusionSamplingParams, FusionStreamEvent, FusionWorkerConfig, MaxNovaFusionWorker,
};

pub const MODEL_ID: &str = "MaxNova-Qwen4-35B-A3B";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenRequest {
    pub request_id: Option<String>,
    pub session_id: Option<String>,
    pub prompt_ids: Vec<i32>,
    pub eos_ids: Vec<i32>,
    pub max_tokens: u32,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<i32>,
    pub min_p: Option<f64>,
    pub repetition_penalty: Option<f64>,
    pub frequency_penalty: Option<f64>,
    pub presence_penalty: Option<f64>,
    pub penalty_last_n: Option<i32>,
    pub seed: Option<i64>,
    pub script_filter: Option<String>,
    pub relaxed_drafting: Option<f64>,
    pub enable_thinking: bool,
    pub mrope_grids: Vec<(u32, u32, u32)>,
    pub vimg_frames: Vec<Vec<u8>>,
}

impl Default for GenRequest {
    fn default() -> Self {
        Self {
            request_id: None,
            session_id: None,
            prompt_ids: Vec::new(),
            eos_ids: vec![248044, 248046],
            max_tokens: 512,
            temperature: Some(0.0),
            top_p: Some(0.95),
            top_k: Some(20),
            min_p: Some(0.0),
            repetition_penalty: Some(1.0),
            frequency_penalty: Some(0.0),
            presence_penalty: Some(0.0),
            penalty_last_n: Some(64),
            seed: None,
            script_filter: None,
            relaxed_drafting: None,
            enable_thinking: true,
            mrope_grids: Vec::new(),
            vimg_frames: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum GenEvent {
    Prefill {
        total: u64,
        cached: u64,
    },
    TokenId {
        token_id: i32,
        logprob: f64,
    },
    Done {
        finish_reason: String,
        timings: Timings,
        cached_tokens: u64,
        completion_tokens: u64,
        prompt_tokens: u64,
    },
    Error {
        message: String,
    },
}

enum ActiveWorker {
    Fusion(MaxNovaFusionWorker),
    Basalt(BasaltServeWorker),
}

impl ActiveWorker {
    fn alive(&mut self) -> bool {
        match self {
            Self::Fusion(w) => w.alive(),
            Self::Basalt(w) => w.alive(),
        }
    }

    fn stop(&mut self) {
        match self {
            Self::Fusion(w) => w.stop(),
            Self::Basalt(w) => w.stop(),
        }
    }

    fn mode(&self) -> &'static str {
        match self {
            Self::Fusion(_) => "igpu",
            Self::Basalt(_) => "egpu",
        }
    }

    fn model_path(&self) -> PathBuf {
        match self {
            Self::Fusion(w) => w.model.clone(),
            Self::Basalt(w) => w.cfg.model.clone(),
        }
    }

    fn max_ctx(&self) -> u32 {
        match self {
            Self::Fusion(w) => w.max_ctx,
            Self::Basalt(w) => w.max_ctx,
        }
    }

    fn stderr_snapshot(&self, n: usize) -> Vec<String> {
        match self {
            Self::Fusion(w) => w.stderr_snapshot(n),
            Self::Basalt(w) => w.stderr_snapshot(n),
        }
    }
}

struct ManagerInner {
    repo_root: PathBuf,
    config_path: PathBuf,
    scan_dirs: Vec<PathBuf>,
    port: u16,
    store: Mutex<UserStore>,
    worker: Mutex<Option<ActiveWorker>>,
    loading: AtomicBool,
    loading_error: Mutex<String>,
    stop_generation: AtomicU64,
    active_mode: Mutex<String>,
    active_request: Mutex<ActiveRequestState>,
    active_cancel: Mutex<Option<RequestCancelHandle>>,
    last_timings: Mutex<Option<Timings>>,
    history: Mutex<VecDeque<HistoryEntry>>,
    totals: Mutex<SessionTotals>,
    logs: LogBuffer,
    telemetry: Mutex<TelemetryStore>,
    scheduler: NovaConcurrentScheduler,
    sessions: Mutex<SessionPrefixManager>,
    models_cache: Mutex<(Instant, Vec<LocalModelInfo>)>,
}

/// Thread-safe handle to the unified MaxNova v5.0 engine manager.
#[derive(Clone)]
pub struct EngineManager {
    inner: Arc<ManagerInner>,
}

impl EngineManager {
    pub fn new(repo_root: PathBuf, port: u16) -> Self {
        let root = find_repo_root(&repo_root);
        let scan_dirs = discover_standard_model_dirs(&root);
        let models = scan_local_models(&scan_dirs);
        let default_basalt = models
            .iter()
            .find(|m| m.format == "basalt")
            .map(|m| m.path.clone())
            .unwrap_or_default();
        let default_gguf = models
            .iter()
            .find(|m| m.format == "gguf" && m.loadable)
            .map(|m| m.path.clone())
            .unwrap_or_default();
        let ram_tier = detect_system_ram_tier();
        let cfg_path = user_config_path();
        let store = load_user_store(&cfg_path, &default_basalt, &default_gguf, ram_tier.tier == "128g");
        let active_mode = store.active_profile().mode.clone();
        let max_conc = store.active_profile().max_concurrency as usize;

        let logs = LogBuffer::new(500);
        logs.push(format!("[MaxNova] 引擎管理器初始化完成 ({ENGINE_VERSION})"));

        Self {
            inner: Arc::new(ManagerInner {
                repo_root: root,
                config_path: cfg_path,
                scan_dirs,
                port: if port == 0 { DEFAULT_PORT } else { port },
                store: Mutex::new(store),
                worker: Mutex::new(None),
                loading: AtomicBool::new(false),
                loading_error: Mutex::new(String::new()),
                stop_generation: AtomicU64::new(0),
                active_mode: Mutex::new(active_mode),
                active_request: Mutex::new(ActiveRequestState::default()),
                active_cancel: Mutex::new(None),
                last_timings: Mutex::new(None),
                history: Mutex::new(VecDeque::with_capacity(80)),
                totals: Mutex::new(SessionTotals::default()),
                logs,
                telemetry: Mutex::new(TelemetryStore::new()),
                scheduler: NovaConcurrentScheduler::new(max_conc, 64),
                sessions: Mutex::new(SessionPrefixManager::new(16, 512)),
                models_cache: Mutex::new((Instant::now(), models)),
            }),
        }
    }

    pub fn spawn_background_tasks(&self) {
        let mgr = self.clone();
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_millis(1250)).await;
                let m2 = mgr.clone();
                let res = tokio::task::spawn_blocking(crate::telemetry::collect_hw_telemetry_raw).await;
                if let Ok((egpu, ram, cpu)) = res {
                    let ar = m2.inner.active_request.lock().clone();
                    let lt = m2.inner.last_timings.lock().clone();
                    let dec_now = if ar.active && ar.phase == "decode" { ar.live_tg_tok_s } else { 0.0 };
                    let pp_now = if ar.active && ar.phase == "prefill" { ar.prefill_tok_s } else { 0.0 };
                    let ctx_used = if ar.active {
                        ar.context_used
                    } else {
                        lt.map(|t| t.prompt_tokens + t.completion_tokens).unwrap_or(0)
                    };
                    m2.inner
                        .telemetry
                        .lock()
                        .record_sample(egpu, ram, cpu, dec_now, pp_now, ctx_used);
                }
            }
        });

        let mgr_idle = self.clone();
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(10)).await;
                let mins = mgr_idle.inner.store.lock().app.auto_stop_minutes;
                if mins == 0 {
                    continue;
                }
                let busy = mgr_idle.inner.active_request.lock().active;
                let loading = mgr_idle.inner.loading.load(Ordering::Acquire);
                if busy || loading {
                    continue;
                }
                let idle_s = mgr_idle.inner.telemetry.lock().idle_seconds();
                if idle_s >= (mins as u64) * 60 && mgr_idle.is_running() {
                    mgr_idle
                        .inner
                        .logs
                        .push(format!("[MaxNova] 空闲已达 {mins} 分钟，自动停止引擎并释放显存/内存"));
                    mgr_idle.stop_service().await;
                }
            }
        });
    }

    pub fn repo_root(&self) -> &Path {
        &self.inner.repo_root
    }

    pub fn scan_models(&self) -> Vec<LocalModelInfo> {
        {
            let guard = self.inner.models_cache.lock();
            if guard.0.elapsed() < Duration::from_secs(15) {
                return guard.1.clone();
            }
        }
        let fresh = scan_local_models(&self.inner.scan_dirs);
        *self.inner.models_cache.lock() = (Instant::now(), fresh.clone());
        fresh
    }

    pub fn active_profile(&self) -> Profile {
        self.inner.store.lock().active_profile().clone()
    }

    pub fn runtime_config(&self) -> RuntimeConfig {
        self.active_profile().runtime_config()
    }

    pub fn active_mode(&self) -> String {
        self.inner.active_mode.lock().clone()
    }

    pub fn is_running(&self) -> bool {
        let mut g = self.inner.worker.lock();
        g.as_mut().map(|w| w.alive()).unwrap_or(false)
    }

    pub fn is_loading(&self) -> bool {
        self.inner.loading.load(Ordering::Acquire)
    }

    pub fn active_model_path(&self) -> String {
        let g = self.inner.worker.lock();
        if let Some(w) = g.as_ref() {
            w.model_path().to_string_lossy().into_owned()
        } else {
            self.active_profile().model_path
        }
    }

    pub fn active_context_window(&self) -> u32 {
        let mut g = self.inner.worker.lock();
        if let Some(w) = g.as_mut() {
            if w.alive() {
                return w.max_ctx();
            }
        }
        let prof = self.active_profile();
        if self.active_mode() == "egpu" {
            prof.egpu_max_ctx
        } else {
            prof.igpu_max_ctx
        }
    }

    pub async fn start_service(&self, mode_override: Option<String>, model_override: Option<String>) -> anyhow::Result<()> {
        if self.inner.loading.swap(true, Ordering::AcqRel) {
            anyhow::bail!("引擎正在加载中，请稍候");
        }
        *self.inner.loading_error.lock() = String::new();
        self.stop_worker_sync();
        let my_gen = self.inner.stop_generation.load(Ordering::Acquire);

        let prof = self.active_profile();
        let all_models = self.scan_models();
        let req_mode_raw = mode_override
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(prof.mode.as_str())
            .to_ascii_lowercase();

        let explicit_model = model_override
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.trim().to_string());

        let target_mode = if let Some(ref mp) = explicit_model {
            let low = mp.to_ascii_lowercase();
            if low.ends_with(".gguf") || low.ends_with(".hgn") {
                "igpu".to_string()
            } else if low.ends_with(".basalt") {
                "egpu".to_string()
            } else if req_mode_raw == "egpu" {
                "egpu".to_string()
            } else {
                "igpu".to_string()
            }
        } else if req_mode_raw == "igpu" || req_mode_raw == "amd" {
            "igpu".to_string()
        } else if req_mode_raw == "egpu" || req_mode_raw == "nvidia" || req_mode_raw == "dual" {
            "egpu".to_string()
        } else {
            // Resolve "auto" from live eGPU availability (>= 1024 MiB) + basalt availability
            let hw = self.get_telemetry_json();
            let eg_ok = hw["egpu"]["present"].as_bool().unwrap_or(false)
                && hw["egpu"]["vram_free_mib"].as_u64().unwrap_or(0) >= 1024
                && all_models.iter().any(|m| m.format == "basalt");
            if eg_ok { "egpu".to_string() } else { "igpu".to_string() }
        };

        let mut model_path = explicit_model.unwrap_or_else(|| prof.model_path.clone());
        let mp_low = model_path.to_ascii_lowercase();
        let need_gguf = target_mode == "igpu" && !(mp_low.ends_with(".gguf") || mp_low.ends_with(".hgn"));
        let need_basalt = target_mode == "egpu" && !mp_low.ends_with(".basalt");
        if need_gguf {
            let profiles_snapshot = self.inner.store.lock().profiles.clone();
            if let Some(p_gguf) = profiles_snapshot.iter().find(|p| {
                let l = p.model_path.to_ascii_lowercase();
                (l.ends_with(".gguf") || l.ends_with(".hgn")) && Path::new(&p.model_path).is_file()
            }) {
                model_path = p_gguf.model_path.clone();
            } else if let Some(m) = all_models.iter().find(|m| (m.format == "gguf" || m.format == "hgn") && m.loadable) {
                model_path = m.path.clone();
            }
        } else if need_basalt {
            let profiles_snapshot = self.inner.store.lock().profiles.clone();
            if let Some(p_bas) = profiles_snapshot.iter().find(|p| {
                p.model_path.to_ascii_lowercase().ends_with(".basalt") && Path::new(&p.model_path).is_file()
            }) {
                model_path = p_bas.model_path.clone();
            } else if let Some(m) = all_models.iter().find(|m| m.format == "basalt") {
                model_path = m.path.clone();
            }
        }
        let repo_root = self.inner.repo_root.clone();
        let scan_dirs = self.inner.scan_dirs.clone();
        let inner = self.inner.clone();

        let res = tokio::task::spawn_blocking(move || -> anyhow::Result<ActiveWorker> {
            let model_pb = PathBuf::from(&model_path);
            if !model_pb.is_file() {
                anyhow::bail!("模型文件不存在: {model_path}");
            }
            if target_mode == "egpu" {
                let (exe_opt, k_tag) = resolve_basalt_kernel(
                    &repo_root,
                    &prof.egpu_engine_kernel,
                    &prof.egpu_kv_format,
                    prof.max_concurrency,
                    false,
                );
                let exe = exe_opt.ok_or_else(|| anyhow::anyhow!("未找到 basalt.exe 后端可执行文件"))?;
                let cfg = BasaltWorkerConfig {
                    exe,
                    model: model_pb,
                    profile_path: find_basalt_profile_path(&repo_root),
                    repo_root: repo_root.clone(),
                    kernel_tag: k_tag.to_string(),
                    max_ctx: prof.egpu_max_ctx,
                    kv_format: prof.egpu_kv_format.clone(),
                    kv_resident: prof.egpu_kv_resident,
                    vram_reserve_mib: prof.egpu_vram_reserve_mib,
                    ram_reserve_mib: prof.egpu_ram_reserve_mib,
                    conv_cache_mib: prof.egpu_conv_cache_mib,
                    conv_cache_disk_mib: prof.egpu_conv_cache_disk_mib,
                    conv_cache_dir: PathBuf::from(&prof.kv_cache_dir),
                    spec_decode: prof.spec_decode,
                    spec_win: prof.egpu_spec_win,
                    suffix_draft: prof.egpu_suffix_draft,
                    prefill_limit: prof.egpu_prefill_limit,
                    prefill_cpu_share: prof.egpu_prefill_cpu_share,
                    prefill_max_rows: prof.egpu_prefill_max_rows,
                    adapt_swaps: prof.egpu_adapt_swaps,
                    pool_workers: prof.egpu_pool_workers,
                    prompt_cache: prof.egpu_prompt_cache,
                    lent_experts: prof.egpu_lent_experts,
                    cpu_tiny_max: 0,
                    mode_override: prof.egpu_mode_override.clone(),
                    max_concurrency: prof.max_concurrency,
                };
                let mut w = BasaltServeWorker::new(cfg);
                w.start(Duration::from_secs(180))?;
                Ok(ActiveWorker::Basalt(w))
            } else {
                let exe = resolve_fusion_exe(&repo_root)
                    .ok_or_else(|| anyhow::anyhow!("未找到 maxnova-igpu-engine.exe 核显融合引擎"))?;
                let preset = resolve_v5_mode(&prof.v5_mode);
                let cfg = FusionWorkerConfig {
                    exe,
                    model: model_pb,
                    repo_root: repo_root.clone(),
                    scan_dirs,
                    max_ctx: prof.igpu_max_ctx,
                    chunk: preset.prefill_chunk,
                    preferred_port: 8730,
                    v5_mode: prof.v5_mode.clone(),
                    draft_mode: prof.igpu_mtp_mode.clone(),
                    parallel_slots: prof.max_concurrency,
                    kv_paged: true,
                    kvsnap_enabled: prof.disk_kv_cache,
                    kvsnap_dir: prof.kv_cache_dir.clone(),
                    cvec_path: prof.cvec_path.clone(),
                    cvec_mode: prof.cvec_mode.clone(),
                    cvec_scale: prof.cvec_scale,
                    cvec_layers: prof.cvec_layers.clone(),
                };
                let mut w = MaxNovaFusionWorker::new(cfg);
                w.start(Duration::from_secs(180), None)?;
                Ok(ActiveWorker::Fusion(w))
            }
        })
        .await;

        self.inner.loading.store(false, Ordering::Release);
        match res {
            Ok(Ok(worker)) => {
                if inner.stop_generation.load(Ordering::Acquire) != my_gen {
                    let mut w = worker;
                    w.stop();
                    anyhow::bail!("启动已被取消");
                }
                let m = worker.mode().to_string();
                *inner.active_mode.lock() = m.clone();
                *inner.last_timings.lock() = None;
                *inner.worker.lock() = Some(worker);
                inner.telemetry.lock().touch_activity();
                inner.logs.push(format!("[MaxNova] 引擎就绪 (mode={m})"));
                Ok(())
            }
            Ok(Err(e)) => {
                let msg = e.to_string();
                *inner.loading_error.lock() = msg.clone();
                inner.logs.push(format!("[MaxNova] 引擎启动失败: {msg}"));
                Err(e)
            }
            Err(join_err) => {
                let msg = format!("启动任务异常: {join_err}");
                *inner.loading_error.lock() = msg.clone();
                inner.logs.push(format!("[MaxNova] {msg}"));
                Err(anyhow::anyhow!(msg))
            }
        }
    }

    fn stop_worker_sync(&self) {
        self.inner.stop_generation.fetch_add(1, Ordering::AcqRel);
        if let Some(ch) = self.inner.active_cancel.lock().take() {
            ch.cancel();
        }
        let old = self.inner.worker.lock().take();
        if let Some(mut w) = old {
            w.stop();
        }
    }

    pub async fn stop_service(&self) {
        let this = self.clone();
        let _ = tokio::task::spawn_blocking(move || this.stop_worker_sync()).await;
        self.inner.logs.push("[MaxNova] 引擎已停止并释放资源");
    }

    pub async fn switch_mode(&self, mode: &str) -> anyhow::Result<()> {
        let norm = match mode.trim().to_ascii_lowercase().as_str() {
            "egpu" => "egpu",
            _ => "igpu",
        };
        let model_path = {
            let mut st = self.inner.store.lock();
            st.active_profile_mut().mode = norm.to_string();
            let p = st.active_profile().model_path.clone();
            let _ = save_user_store(&self.inner.config_path, &st);
            p
        };
        self.start_service(Some(norm.to_string()), Some(model_path)).await
    }

    pub async fn load_model(&self, model_path: &str, mode: Option<&str>) -> anyhow::Result<()> {
        let inferred_mode = if let Some(m) = mode {
            m.to_string()
        } else if model_path.to_ascii_lowercase().ends_with(".basalt") {
            "egpu".to_string()
        } else {
            "igpu".to_string()
        };
        {
            let mut st = self.inner.store.lock();
            let ap = st.active_profile_mut();
            ap.model_path = model_path.to_string();
            ap.mode = inferred_mode.clone();
            ap.sanitize();
            let _ = save_user_store(&self.inner.config_path, &st);
        }
        self.start_service(Some(inferred_mode), Some(model_path.to_string()))
            .await
    }

    pub fn cancel_active(&self) -> bool {
        if let Some(ch) = self.inner.active_cancel.lock().as_ref() {
            ch.cancel();
            return true;
        }
        false
    }

    /// Execute an async streaming generation request returning a `mpsc::Receiver<GenEvent>`.
    pub fn generate_stream(&self, req: GenRequest) -> mpsc::Receiver<GenEvent> {
        let (tx, rx) = mpsc::channel(256);
        let mgr = self.clone();
        tokio::spawn(async move {
            let rid = req
                .request_id
                .clone()
                .unwrap_or_else(|| format!("chatcmpl-{}", &uuid::Uuid::new_v4().simple().to_string()[..12]));
            let skey = compute_session_key(req.session_id.as_deref().unwrap_or(""), "");
            let cancel = RequestCancelHandle::new();
            *mgr.inner.active_cancel.lock() = Some(cancel.clone());
            mgr.inner.telemetry.lock().touch_activity();

            let ticket = match mgr
                .inner
                .scheduler
                .acquire(rid.clone(), skey, Some(cancel.raw()))
                .await
            {
                Ok(t) => t,
                Err(e) => {
                    let _ = tx.send(GenEvent::Error { message: e.to_string() }).await;
                    return;
                }
            };

            let start_t = Instant::now();
            let prompt_len = req.prompt_ids.len() as u64;
            {
                let mut ar = mgr.inner.active_request.lock();
                *ar = ActiveRequestState {
                    active: true,
                    request_id: rid.clone(),
                    phase: "prefill".into(),
                    prompt_tokens: prompt_len,
                    prefill_total: prompt_len,
                    ..Default::default()
                };
            }

            let inner = mgr.inner.clone();
            let tx_c = tx.clone();
            let cancel_flag = cancel.raw();
            let req_c = req.clone();
            let run_res = tokio::task::spawn_blocking(move || {
                let mut worker_guard = inner.worker.lock();
                let Some(worker) = worker_guard.as_mut() else {
                    anyhow::bail!("引擎未启动，请先启动服务");
                };
                if !worker.alive() {
                    anyhow::bail!("引擎进程已退出");
                }
                let mode = worker.mode().to_string();
                let model_name = worker
                    .model_path()
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or(MODEL_ID)
                    .to_string();

                let mut emitted = 0u64;
                match worker {
                    ActiveWorker::Fusion(fw) => {
                        let temp = req_c.temperature.unwrap_or(0.0);
                        let fs = FusionSamplingParams {
                            sample: temp > 0.0,
                            temp,
                            top_k: req_c.top_k.unwrap_or(0),
                            top_p: req_c.top_p.unwrap_or(0.0),
                            min_p: req_c.min_p.unwrap_or(0.0),
                            seed: req_c.seed.filter(|&s| s >= 0).map(|s| s as u64).unwrap_or(0),
                            seeded: req_c.seed.map(|s| s >= 0).unwrap_or(false),
                            presence: req_c.presence_penalty.unwrap_or(0.0),
                            frequency: req_c.frequency_penalty.unwrap_or(0.0),
                            llama_penalties: req_c
                                .repetition_penalty
                                .map(|r| (r - 1.0).abs() > 1e-6)
                                .unwrap_or(false),
                            repeat_last_n: req_c.penalty_last_n.unwrap_or(64),
                            repeat_penalty: req_c.repetition_penalty.unwrap_or(1.0),
                            logprobs: false,
                            enable_thinking: req_c.enable_thinking,
                            mrope_grids: req_c.mrope_grids.clone(),
                            vimg_frames: req_c.vimg_frames.clone(),
                        };
                        let done = fw.generate_blocking(
                            &req_c.prompt_ids,
                            req_c.max_tokens,
                            &req_c.eos_ids,
                            &fs,
                            Some(&cancel_flag),
                            |ev| match ev {
                                FusionStreamEvent::Prefill { total, cached } => {
                                    let mut ar = inner.active_request.lock();
                                    ar.prefill_total = total;
                                    ar.prefill_read = cached;
                                    ar.reused_tokens = cached;
                                    if total > 0 {
                                        ar.kv_hit_pct =
                                            ((cached as f64 * 1000.0 / total as f64).round()) / 10.0;
                                    }
                                    let _ = tx_c.blocking_send(GenEvent::Prefill { total, cached });
                                    true
                                }
                                FusionStreamEvent::Token { token_id, logprob } => {
                                    emitted += 1;
                                    let mut ar = inner.active_request.lock();
                                    ar.phase = "decode".into();
                                    ar.emitted_tokens = emitted;
                                    ar.context_used = prompt_len + emitted;
                                    ar.elapsed_ms = start_t.elapsed().as_secs_f64() * 1000.0;
                                    tx_c.blocking_send(GenEvent::TokenId { token_id, logprob }).is_ok()
                                }
                                FusionStreamEvent::Done(_) => true,
                            },
                        )?;
                        let sm = match done.drafter {
                            0 => "serial",
                            1 => "mtp",
                            2 => "dflash2",
                            _ => fw.draft_mode.as_str(),
                        };
                        let finish = if done.reason == "length" { "length" } else { "stop" };
                        let timings = Timings::compute(
                            done.prefill_ms,
                            0.0,
                            done.decode_ms,
                            done.n_prompt.max(prompt_len),
                            done.n_cached,
                            done.n_gen.max(emitted),
                            done.commit,
                            done.proposed,
                            done.rounds,
                            sm,
                            if done.n_cached > 0 { "l0" } else { "none" },
                            finish,
                        );
                        Ok((mode, model_name, timings, finish.to_string()))
                    }
                    ActiveWorker::Basalt(bw) => {
                        let bs = BasaltSamplingParams {
                            temperature: req_c.temperature,
                            top_p: req_c.top_p,
                            top_k: req_c.top_k,
                            min_p: req_c.min_p,
                            repetition_penalty: req_c.repetition_penalty,
                            frequency_penalty: req_c.frequency_penalty,
                            presence_penalty: req_c.presence_penalty,
                            penalty_last_n: req_c.penalty_last_n,
                            seed: req_c.seed,
                            script_filter: req_c.script_filter.clone(),
                            relaxed_drafting: req_c.relaxed_drafting,
                        };
                        let done = bw.generate_ids_blocking(
                            &req_c.prompt_ids,
                            req_c.max_tokens,
                            &bs,
                            Some(&cancel_flag),
                            |ev| match ev {
                                BasaltStreamEvent::Prefill { read, total } => {
                                    let mut ar = inner.active_request.lock();
                                    ar.prefill_read = read;
                                    ar.prefill_total = total;
                                    let _ = tx_c.blocking_send(GenEvent::Prefill {
                                        total,
                                        cached: read,
                                    });
                                    true
                                }
                                BasaltStreamEvent::TokenId(tid) => {
                                    emitted += 1;
                                    let mut ar = inner.active_request.lock();
                                    ar.phase = "decode".into();
                                    ar.emitted_tokens = emitted;
                                    ar.context_used = prompt_len + emitted;
                                    ar.elapsed_ms = start_t.elapsed().as_secs_f64() * 1000.0;
                                    tx_c.blocking_send(GenEvent::TokenId {
                                        token_id: tid,
                                        logprob: 0.0,
                                    })
                                    .is_ok()
                                }
                                BasaltStreamEvent::TokenText(_) | BasaltStreamEvent::Done(_) => true,
                            },
                        )?;
                        let timings = Timings::compute(
                            done.prompt_ms,
                            0.0,
                            done.decode_ms,
                            prompt_len,
                            done.reused,
                            done.gen_n.max(emitted),
                            done.drafts_accepted,
                            done.drafts_offered,
                            done.windows,
                            &done.spec_mode,
                            if done.reused > 0 { "l1" } else { "none" },
                            &done.finish,
                        );
                        Ok((mode, model_name, timings, done.finish))
                    }
                }
            })
            .await;

            {
                let mut ar = mgr.inner.active_request.lock();
                ar.active = false;
                ar.phase = "idle".into();
            }
            *mgr.inner.active_cancel.lock() = None;
            mgr.inner.telemetry.lock().touch_activity();

            match run_res {
                Ok(Ok((mode, model_name, timings, finish_reason))) => {
                    *mgr.inner.last_timings.lock() = Some(timings.clone());
                    {
                        let mut h = mgr.inner.history.lock();
                        if h.len() >= 80 {
                            h.pop_front();
                        }
                        h.push_back(HistoryEntry {
                            ts: chrono::Local::now().format("%H:%M:%S").to_string(),
                            mode,
                            model: model_name,
                            sampling: json!({
                                "temperature": req.temperature,
                                "top_p": req.top_p,
                                "top_k": req.top_k,
                            }),
                            timings: timings.clone(),
                        });
                    }
                    {
                        let mut tot = mgr.inner.totals.lock();
                        tot.requests += 1;
                        tot.prompt_tokens += timings.prompt_tokens;
                        tot.reused_tokens += timings.reused_tokens;
                        tot.completion_tokens += timings.completion_tokens;
                        if timings.prefill_tok_s > tot.peak_pp_tok_s {
                            tot.peak_pp_tok_s = timings.prefill_tok_s;
                        }
                        if timings.decode_tok_s > tot.peak_tg_tok_s {
                            tot.peak_tg_tok_s = timings.decode_tok_s;
                        }
                    }
                    let _ = tx
                        .send(GenEvent::Done {
                            finish_reason,
                            cached_tokens: timings.reused_tokens,
                            completion_tokens: timings.completion_tokens,
                            prompt_tokens: timings.prompt_tokens,
                            timings,
                        })
                        .await;
                    drop(ticket);
                }
                Ok(Err(e)) => {
                    let _ = tx.send(GenEvent::Error { message: e.to_string() }).await;
                    ticket.mark_failed();
                }
                Err(e) => {
                    let _ = tx.send(GenEvent::Error { message: e.to_string() }).await;
                    ticket.mark_failed();
                }
            }
        });
        rx
    }

    pub fn get_config_json(&self) -> Value {
        json!({
            "config": self.runtime_config(),
            "mode": self.active_mode(),
        })
    }

    pub fn update_config_json(&self, patch: &Value) -> Value {
        let mut st = self.inner.store.lock();
        let ap = st.active_profile_mut();
        if let Some(obj) = patch.as_object() {
            if let Some(v) = obj.get("egpu_max_ctx").and_then(Value::as_u64) { ap.egpu_max_ctx = v as u32; }
            if let Some(v) = obj.get("igpu_max_ctx").and_then(Value::as_u64) { ap.igpu_max_ctx = v as u32; }
            if let Some(v) = obj.get("igpu_prefill_chunk").and_then(Value::as_u64) { ap.igpu_prefill_chunk = v as u32; }
            if let Some(v) = obj.get("egpu_kv_format").and_then(Value::as_str) { ap.egpu_kv_format = v.to_string(); }
            if let Some(v) = obj.get("egpu_kv_resident").and_then(Value::as_u64) { ap.egpu_kv_resident = v as u32; }
            if let Some(v) = obj.get("egpu_vram_reserve_mib").and_then(Value::as_u64) { ap.egpu_vram_reserve_mib = v as u32; }
            if let Some(v) = obj.get("egpu_ram_reserve_mib").and_then(Value::as_u64) { ap.egpu_ram_reserve_mib = v as u32; }
            if let Some(v) = obj.get("max_concurrency").and_then(Value::as_u64) { ap.max_concurrency = v as u32; }
            if let Some(v) = obj.get("thinking_max_codeblocks").and_then(Value::as_u64) { ap.thinking_max_codeblocks = v as u32; }
            if let Some(v) = obj.get("v5_mode").and_then(Value::as_str) { ap.v5_mode = v.to_string(); }
            if let Some(v) = obj.get("igpu_mtp_mode").and_then(Value::as_str) { ap.igpu_mtp_mode = v.to_string(); }
            if let Some(v) = obj.get("vision_res_tier").and_then(Value::as_str) { ap.vision_res_tier = v.to_string(); }
            if let Some(v) = obj.get("disk_kv_cache").and_then(Value::as_bool) { ap.disk_kv_cache = v; }
            if let Some(v) = obj.get("kv_disk_cache_mib").and_then(Value::as_u64) { ap.kv_disk_cache_mib = v as u32; }
            if let Some(v) = obj.get("spec_decode").and_then(Value::as_bool) { ap.spec_decode = v; }
            if let Some(v) = obj.get("dual_gguf").and_then(Value::as_str) { ap.dual_gguf = v.to_string(); }
            if let Some(v) = obj.get("egpu_engine_kernel").and_then(Value::as_str) { ap.egpu_engine_kernel = v.to_string(); }
            if let Some(v) = obj.get("cvec_path").and_then(Value::as_str) { ap.cvec_path = v.to_string(); }
            if let Some(v) = obj.get("cvec_mode").and_then(Value::as_str) { ap.cvec_mode = v.to_string(); }
            if let Some(v) = obj.get("cvec_scale").and_then(Value::as_f64) { ap.cvec_scale = v; }
            if let Some(v) = obj.get("cvec_layers").and_then(Value::as_str) { ap.cvec_layers = v.to_string(); }
        }
        ap.sanitize();
        let new_conc = ap.max_concurrency as usize;
        let cfg = ap.runtime_config();
        let _ = save_user_store(&self.inner.config_path, &st);
        self.inner.scheduler.set_max_concurrency(new_conc);
        json!({ "ok": true, "config": cfg, "mode": self.active_mode() })
    }

    pub fn get_profiles_json(&self) -> Value {
        let (profiles, active_profile_id, app) = {
            let st = self.inner.store.lock();
            (
                st.profiles.clone(),
                st.active_profile_id.clone(),
                st.app.clone(),
            )
        };
        let mut model_contexts = serde_json::Map::new();
        for p in &profiles {
            let ctx = model_context_ceiling(Path::new(&p.model_path));
            model_contexts.insert(p.model_path.clone(), json!(ctx));
        }
        json!({
            "profiles": profiles,
            "context_ceiling": CTX_1M,
            "model_contexts": model_contexts,
            "active_profile_id": active_profile_id,
            "app": app,
            "mode": self.active_mode(),
            "active_model": self.active_model_path(),
        })
    }

    pub fn save_profile(&self, profile_val: &Value) -> anyhow::Result<Value> {
        let mut p: Profile = serde_json::from_value(profile_val.clone())?;
        p.sanitize();
        let mut st = self.inner.store.lock();
        if let Some(pos) = st.profiles.iter().position(|x| x.id == p.id) {
            st.profiles[pos] = p.clone();
        } else {
            st.profiles.push(p.clone());
        }
        save_user_store(&self.inner.config_path, &st)?;
        Ok(json!({ "ok": true, "profile": p, "active_profile_id": st.active_profile_id }))
    }

    pub fn activate_profile(&self, id: &str) -> anyhow::Result<Value> {
        let mut st = self.inner.store.lock();
        if !st.profiles.iter().any(|x| x.id == id) {
            anyhow::bail!("未找到方案: {id}");
        }
        st.active_profile_id = id.to_string();
        let conc = st.active_profile().max_concurrency as usize;
        save_user_store(&self.inner.config_path, &st)?;
        self.inner.scheduler.set_max_concurrency(conc);
        Ok(json!({ "ok": true, "active_profile_id": id, "profiles": st.profiles }))
    }

    pub fn delete_profile(&self, id: &str) -> anyhow::Result<Value> {
        let mut st = self.inner.store.lock();
        if st.profiles.len() <= 1 {
            anyhow::bail!("至少保留一个方案");
        }
        st.profiles.retain(|p| p.id != id);
        if st.active_profile_id == id {
            st.active_profile_id = st.profiles[0].id.clone();
        }
        save_user_store(&self.inner.config_path, &st)?;
        Ok(json!({ "ok": true, "active_profile_id": st.active_profile_id, "profiles": st.profiles }))
    }

    pub fn update_preferences(&self, patch: &Value) -> anyhow::Result<Value> {
        let mut st = self.inner.store.lock();
        if let Some(obj) = patch.as_object() {
            if let Some(v) = obj.get("auto_stop_minutes").and_then(Value::as_u64) {
                st.app.auto_stop_minutes = v as u32;
            }
            if let Some(v) = obj.get("open_webui_on_start").and_then(Value::as_bool) {
                st.app.open_webui_on_start = v;
            }
            if let Some(v) = obj.get("close_behavior").and_then(Value::as_str) {
                st.app.close_behavior = v.to_string();
            }
            if let Some(v) = obj.get("start_engine_on_launch").and_then(Value::as_bool) {
                st.app.start_engine_on_launch = v;
            }
            if let Some(v) = obj.get("default_mode").and_then(Value::as_str) {
                st.app.default_mode = v.to_string();
            }
            if let Some(ap) = obj.get("appearance").and_then(Value::as_object) {
                if let Some(v) = ap.get("theme").and_then(Value::as_str) { st.app.appearance.theme = v.to_string(); }
                if let Some(v) = ap.get("card_style").and_then(Value::as_str) { st.app.appearance.card_style = v.to_string(); }
                if let Some(v) = ap.get("card_opacity").and_then(Value::as_u64) { st.app.appearance.card_opacity = v as u32; }
                if let Some(v) = ap.get("bg_mood").and_then(Value::as_str) { st.app.appearance.bg_mood = v.to_string(); }
                if let Some(v) = ap.get("zoom").and_then(Value::as_u64) { st.app.appearance.zoom = v as u32; }
            }
        }
        save_user_store(&self.inner.config_path, &st)?;
        Ok(json!({ "ok": true, "app": st.app }))
    }

    pub fn get_telemetry_json(&self) -> Value {
        let (egpu, ram, cpu, ts, series) = self.inner.telemetry.lock().latest();
        let idle_seconds = self.inner.telemetry.lock().idle_seconds();
        let ar = self.inner.active_request.lock().clone();
        let lt = self.inner.last_timings.lock().clone();
        let alive = self.is_running();
        let mode = self.active_mode();
        let svc_state = if self.is_loading() {
            "loading"
        } else if alive {
            "running"
        } else {
            "stopped"
        };
        let ctx_max = self.active_context_window();
        let ctx_used = if ar.active {
            ar.context_used
        } else {
            lt.as_ref().map(|t| t.prompt_tokens + t.completion_tokens).unwrap_or(0)
        };
        let igpu_name = detect_igpu_name();
        json!({
            "egpu": egpu,
            "igpu": {
                "name": igpu_name,
                "engine": "MaxNova v5.0",
                "unified_ram_gb": ram.total_gb,
                "active": alive,
                "role": if mode == "egpu" { "协算副卡 (冷专家+WMMA)" } else { "独立主算 (纯核显 HIP)" },
            },
            "ram": ram,
            "cpu": cpu,
            "mode": mode,
            "service_state": svc_state,
            "context_used": ctx_used,
            "context_max": ctx_max,
            "last_timings": lt,
            "active_request": ar,
            "session_totals": self.inner.totals.lock().clone(),
            "series": series,
            "idle_seconds": idle_seconds,
            "ts": ts,
        })
    }

    pub fn get_queue_status_json(&self) -> Value {
        let st = self.inner.scheduler.status();
        json!({ "ok": true, "active_count": st.active_count, "queued_count": st.queued_count,
                "max_concurrency": st.max_concurrency, "completed_total": st.completed_total,
                "cancelled_total": st.cancelled_total, "failed_total": st.failed_total,
                "avg_queue_wait_ms": st.avg_queue_wait_ms, "slots": st.slots })
    }

    pub fn get_kv_cache_status_json(&self) -> Value {
        let prof = self.active_profile();
        let info = get_disk_kv_cache_info(
            Path::new(&prof.kv_cache_dir),
            prof.disk_kv_cache,
            prof.kv_disk_cache_mib,
        );
        json!({
            "ok": true,
            "enabled": info.enabled,
            "dir": info.dir,
            "exists": info.exists,
            "file_count": info.file_count,
            "size_mb": info.size_mb,
            "size_bytes": info.size_bytes,
            "quota_mib": info.quota_mib,
            "quota_bytes": info.quota_bytes,
            "usage_pct": info.usage_pct,
            "gguf_files": info.gguf_files,
            "gguf_bytes": info.gguf_bytes,
            "basalt_files": info.basalt_files,
            "basalt_bytes": info.basalt_bytes,
            "unified": info.unified,
            "legacy_dirs": info.legacy_dirs,
        })
    }

    pub fn clear_kv_cache(&self, scope: &str) -> Value {
        let prof = self.active_profile();
        let r = clear_disk_kv_cache(Path::new(&prof.kv_cache_dir), scope);
        json!(r)
    }

    pub fn evict_kv_cache(&self, quota_mib: Option<u32>) -> Value {
        let prof = self.active_profile();
        let q = quota_mib.unwrap_or(prof.kv_disk_cache_mib);
        let r = evict_disk_kv_cache_lru(Path::new(&prof.kv_cache_dir), q);
        json!(r)
    }

    pub fn expand_kv_cache(&self, new_quota_mib: u32) -> Value {
        let clamped = new_quota_mib.clamp(512, 65536);
        let mut st = self.inner.store.lock();
        let ap = st.active_profile_mut();
        ap.kv_disk_cache_mib = clamped;
        ap.egpu_conv_cache_disk_mib = clamped;
        let _ = save_user_store(&self.inner.config_path, &st);
        json!({ "ok": true, "quota_mib": clamped })
    }

    pub fn get_history_json(&self) -> Value {
        let hist: Vec<HistoryEntry> = self.inner.history.lock().iter().cloned().collect();
        let tots = self.inner.totals.lock().clone();
        json!({ "history": hist, "totals": tots })
    }

    pub fn clear_history(&self) -> Value {
        self.inner.history.lock().clear();
        *self.inner.totals.lock() = SessionTotals::default();
        json!({ "ok": true })
    }

    pub fn get_logs_json(&self) -> Value {
        let server = self.inner.logs.tail(250);
        let engine = self
            .inner
            .worker
            .lock()
            .as_ref()
            .map(|w| w.stderr_snapshot(150))
            .unwrap_or_default();
        json!({ "server": server, "engine": engine })
    }

    pub fn get_vision_status_json(&self) -> Value {
        let prof = self.active_profile();
        let cur_model = self.active_model_path();
        let mm = find_mmproj_for_model(Path::new(&cur_model), &self.inner.scan_dirs);
        let bv = find_basalt_vision_exe(&self.inner.repo_root);
        let hv = find_hip_vision_daemon_exe(&self.inner.repo_root);
        json!({
            "ok": true,
            "available": mm.is_some() || bv.is_some() || hv.is_some(),
            "mmproj_path": mm.map(|p| p.to_string_lossy().into_owned()).unwrap_or_default(),
            "vision_res_tier": prof.vision_res_tier,
            "vision_max_px": vision_res_max_px(&prof.vision_res_tier),
            "basalt_vision_exe": bv.map(|p| p.to_string_lossy().into_owned()).unwrap_or_default(),
            "hip_vision_daemon_exe": hv.map(|p| p.to_string_lossy().into_owned()).unwrap_or_default(),
        })
    }

    pub fn agent_status(&self) -> Value {
        let prof = self.active_profile();
        let cur_ctx = if self.active_mode() == "egpu" {
            prof.egpu_max_ctx
        } else {
            prof.igpu_max_ctx
        };
        let model_file = Path::new(&self.active_model_path())
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(MODEL_ID)
            .to_string();
        let model_name = model_file
            .trim_end_matches(".basalt")
            .trim_end_matches(".gguf")
            .to_string();
        let home = std::env::var("USERPROFILE").unwrap_or_default();
        let wb_models = PathBuf::from(&home).join(".workbuddy").join("models.json");
        let wb_configured = std::fs::read_to_string(&wb_models)
            .map(|s| s.contains(&format!(":{}", self.inner.port)) || s.contains(MODEL_ID))
            .unwrap_or(false);
        json!({
            "api_base_url": format!("http://{LOOPBACK_HOST}:{}/v1", self.inner.port),
            "api_key": "local",
            "model_id": MODEL_ID,
            "model_name": model_name,
            "max_context": cur_ctx,
            "dsh": { "installed": false, "configured": false, "providers": [] },
            "workbuddy": { "installed": wb_models.parent().map(|p| p.is_dir()).unwrap_or(false), "configured": wb_configured, "path": wb_models.to_string_lossy() },
        })
    }

    pub fn agent_configure(&self, target: &str) -> Value {
        let st = self.agent_status();
        json!({ "ok": true, "target": target, "status": st })
    }

    /// Build the complete `/api/status` payload matching `mte_server.py::do_GET("/api/status")`.
    pub fn build_status_json(&self) -> Value {
        let hw = self.get_telemetry_json();
        let alive = self.is_running();
        let loading = self.is_loading();
        let st_code = if loading {
            "loading"
        } else if alive {
            "ready"
        } else {
            "stopped"
        };
        let svc_state = if loading {
            "loading"
        } else if alive {
            "running"
        } else {
            "stopped"
        };
        let eg_present = hw["egpu"]["present"].as_bool().unwrap_or(false);
        let eg_name = hw["egpu"]["name"].as_str().unwrap_or("").to_string();
        let eg_free = hw["egpu"]["vram_free_mib"].as_u64().unwrap_or(0) as u32;
        let igpu_name = detect_igpu_name();
        let basalt_v17 = resolve_basalt_twin_exe(&self.inner.repo_root);
        let basalt_012 = resolve_basalt_012_exe();
        let v17_marker = self
            .inner
            .repo_root
            .join("evidence/maxnova-v5-fusion-20261230-0742/dualgpu-live/dualgpu_v17_live_results.json");
        let hw_tier = detect_hardware_tier(
            &igpu_name,
            &eg_name,
            eg_present,
            eg_free,
            basalt_v17.is_some(),
            Some(&v17_marker),
        );
        let prof = self.active_profile();
        let cur_model = self.active_model_path();
        let mode = self.active_mode();
        let lbl = backend_label(&mode, &eg_name, &igpu_name);
        let ram_info = detect_system_ram_tier();
        let df2 = find_dflash2_path(&self.inner.repo_root, &self.inner.scan_dirs);
        let fusion_exe = resolve_fusion_exe(&self.inner.repo_root);
        let v5_preset = resolve_v5_mode(&prof.v5_mode);
        let ar = self.inner.active_request.lock().clone();
        let lt = self.inner.last_timings.lock().clone();
        let tots = self.inner.totals.lock().clone();
        let app = self.inner.store.lock().app.clone();
        let auto_policy = select_auto_policy(&AutoPolicyInput {
            requested_mode: prof.mode.clone(),
            model_format: if cur_model.to_ascii_lowercase().ends_with(".basalt") {
                "basalt".into()
            } else {
                "gguf".into()
            },
            loaded_mode: if alive { mode.clone() } else { String::new() },
            egpu_available: hw_tier.egpu_available,
            egpu_free_mib: eg_free,
            ..Default::default()
        });
        let (engine_backend, spec_mode, active_kernel, disk_warn, paged_kv_val) = {
            let g = self.inner.worker.lock();
            match g.as_ref() {
                Some(ActiveWorker::Fusion(fw)) => (
                    Some("maxnova_fusion_v5"),
                    fw.active_spec_mode.lock().clone(),
                    String::new(),
                    Value::Null,
                    json!(fw.paged_kv_snapshot()),
                ),
                Some(ActiveWorker::Basalt(bw)) => (
                    Some("basalt_egpu"),
                    bw.active_spec_mode.clone(),
                    bw.kernel_tag.clone(),
                    serde_json::to_value(bw.disk_cache_warning()).unwrap_or(Value::Null),
                    json!({}),
                ),
                None => (None, "stopped".into(), String::new(), Value::Null, json!({})),
            }
        };
        let prefill_progress = if ar.prefill_total > 0 {
            Some(((ar.prefill_read as f64 * 1000.0 / ar.prefill_total as f64).round()) / 10.0)
        } else {
            None
        };
        let kv_hit_pct = if ar.active {
            Some(ar.kv_hit_pct)
        } else {
            lt.as_ref().map(|t| t.kv_hit_pct)
        };
        json!({
            "engine": ENGINE_NAME,
            "version": ENGINE_VERSION,
            "status": st_code,
            "service_state": svc_state,
            "loading_error": self.inner.loading_error.lock().clone(),
            "mode": mode,
            "backend_label": lbl,
            "backend": lbl,
            "capabilities": {
                "sampling_supported": true,
                "draft_telemetry_supported": true,
                "expert_telemetry_supported": mode == "egpu",
                "kv_reuse_supported": mode == "egpu" || prof.disk_kv_cache,
                "stop_sequences_supported": true,
                "tools_supported": true,
                "json_mode_supported": true,
                "vision_supported": true,
                "video_input_supported": true,
                "anthropic_messages_supported": true,
                "count_tokens_supported": true,
                "openai_responses_supported": true,
                "think_guard_supported": true,
                "fusion_version": ENGINE_VERSION,
                "fusion_engine_available": fusion_exe.is_some(),
                "v5_modes": ["auto", "exact_lowmem", "turbo"],
                "hardware_tier": hw_tier,
                "asymmetric_kv_supported": basalt_012.is_some(),
                "concurrency_supported": true,
                "dual_gguf_supported": true,
                "engine_label": lbl,
            },
            "config": self.runtime_config(),
            "spec_mode": spec_mode,
            "mtp_launch_enabled": alive && prof.spec_decode,
            "paged_kv": paged_kv_val,
            "dflash2_available": df2.is_some(),
            "dflash2_path": df2.map(|p| p.to_string_lossy().into_owned()).unwrap_or_default(),
            "kv_session": self.inner.sessions.lock().summary(),
            "auto_policy": auto_policy,
            "active_profile_id": prof.id,
            "active_profile_name": prof.name,
            "app": app,
            "api_base_url": format!("http://{LOOPBACK_HOST}:{}/v1", self.inner.port),
            "egpu_available": hw_tier.egpu_available,
            "basalt_engine_available": basalt_v17.is_some() || basalt_012.is_some(),
            "basalt_012_available": basalt_012.is_some(),
            "active_egpu_kernel": active_kernel,
            "disk_cache_warning": disk_warn,
            "egpu_name": eg_name,
            "egpu_free_mib": eg_free,
            "igpu_name": igpu_name,
            "ram_total_gib": ram_info.total_gib,
            "ram_tier": ram_info.tier,
            "memory_advisory": ram_info.advisory,
            "model_name": Path::new(&cur_model).file_name().and_then(|s| s.to_str()).unwrap_or(""),
            "model_path": cur_model,
            "max_ctx": self.active_context_window(),
            "configured_ctx": if prof.mode == "egpu" { prof.egpu_max_ctx } else { prof.igpu_max_ctx },
            "running_ctx": if alive { Some(self.active_context_window()) } else { None },
            "context_ceiling": CTX_1M,
            "prefill_chunk": if mode == "egpu" { prof.egpu_prefill_limit } else { prof.igpu_prefill_chunk },
            "port": self.inner.port,
            "idle_seconds": hw["idle_seconds"],
            "context_used": hw["context_used"],
            "context_max": hw["context_max"],
            "last_timings": lt,
            "session_totals": tots,
            "active_request": ar,
            "scheduler": self.inner.scheduler.status(),
            "vision": self.get_vision_status_json(),
            // v5.0 fields from get_v5_status_fields()
            "engine_backend": engine_backend,
            "fusion_version": ENGINE_VERSION,
            "fusion_engine_available": fusion_exe.is_some(),
            "v5_mode": v5_preset.mode,
            "v5_mode_label": v5_preset.label,
            "hardware_tier": hw_tier,
            "parallel_slots": prof.max_concurrency,
            "draft_mode": prof.igpu_mtp_mode,
            "draft_accept_pct": lt.as_ref().and_then(|t| t.draft_accept_pct),
            "cache_hit_pct": kv_hit_pct,
            "prefill_progress": prefill_progress,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engine_manager_status_json_has_all_required_v5_fields() {
        let mgr = EngineManager::new(PathBuf::from("."), 18098);
        let st = mgr.build_status_json();
        assert_eq!(st["engine"], "MaxNova");
        assert_eq!(st["version"], "MaxNova v5.0");
        assert_eq!(st["status"], "stopped");
        assert!(st.get("hardware_tier").is_some());
        assert!(st.get("auto_policy").is_some());
        assert!(st.get("capabilities").is_some());
        assert!(st.get("config").is_some());
        assert!(st.get("scheduler").is_some());
        assert!(st.get("vision").is_some());
        assert!(st.get("fusion_version").is_some());
        assert_eq!(st["context_ceiling"], json!(CTX_1M));
    }
}
