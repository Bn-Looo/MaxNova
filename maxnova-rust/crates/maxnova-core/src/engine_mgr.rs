//! Unified `EngineManager` orchestrating:
//! - Active worker lifecycle (`MaxNovaFusionWorker` for iGPU v5 `.gguf` and `BasaltServeWorker` for dual-GPU `.basalt`)
//! - Service start/stop, mode switch, model load, cancel active request
//! - Async streaming generation returning `tokio::sync::mpsc::Receiver<GenEvent>`
//! - Full `/api/status`, `/api/telemetry`, `/api/config`, `/api/profiles`, `/api/models`,
//!   `/api/queue/status`, `/api/kv-cache/*`, `/api/history`, `/api/logs`, `/api/agent/*`, `/api/vision/status`
//! - Idle auto-stop watchdog task
//! ZERO Python runtime calls.

use anyhow::Context;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

use crate::cache::{OwnedDiskCache,NativeCacheLease,SessionPrefixManager};
use crate::config::{
    resolve_v5_mode, vision_res_max_px, PreviewStoreOwner, NativeStoreOwner,
    Profile, RuntimeConfig, UserStore, CTX_1M, DEFAULT_PORT, ENGINE_NAME, ENGINE_VERSION,
    LOOPBACK_HOST,
};
use crate::models::{
    discover_standard_model_dirs, find_basalt_profile_path, find_basalt_vision_exe,
    find_hip_vision_daemon_exe, find_repo_root,
    model_context_ceiling, resolve_basalt_012_exe, resolve_basalt_kernel, resolve_basalt_twin_exe,
    resolve_exl3_exe, resolve_fusion_exe, scan_local_models, LocalModelInfo,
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
use crate::worker_exl3::{
    CrucibleExl3Worker, Exl3SamplingParams, Exl3StreamEvent, Exl3WorkerConfig,
};
use crate::worker_igpu::{BatchCapabilities,BatchPhase,BatchRequestControl,ContinuousLaunch};
use crate::worker_igpu::{
    FusionDraftControls, FusionSamplingParams, FusionStreamEvent, FusionWorkerConfig, MaxNovaFusionWorker,
};

pub const MODEL_ID: &str = "MaxNova-Qwen4-35B-A3B";

fn cleanup_unverified(e:&anyhow::Error)->bool {
    e.is::<crate::job::CleanupUnverified>()||e.chain().any(|c|{
        c.is::<crate::job::CleanupUnverified>()||c.downcast_ref::<std::io::Error>().and_then(|io|io.get_ref())
            .is_some_and(|inner|inner.is::<crate::job::CleanupUnverified>())
    })
}

#[derive(Clone)]
struct CapFiles {
    sampled: Instant, model: String, profile_id: String, mode: String, basalt_twin: bool, basalt_012: bool, fusion: bool,
    dflash:Option<PathBuf>, mmproj:Option<PathBuf>, basalt_vision:Option<PathBuf>, hip_vision:Option<PathBuf>,
    sidecar_declarations:Value,
}


#[derive(Debug,Clone,Serialize,Deserialize)]
#[serde(tag="type",rename_all="snake_case")]
pub enum NativeJsonConstraint { Object, Schema { schema:String } }
impl NativeJsonConstraint {
    pub fn validate(&self)->anyhow::Result<()> {
        crate::worker_igpu::validate_native_grammar(match self{
            Self::Object=>crate::worker_igpu::grammar_lab::LabGrammar::Object,
            Self::Schema{schema}=>crate::worker_igpu::grammar_lab::LabGrammar::Schema(schema)
        })
    }
    pub fn validate_output(&self,text:&str)->anyhow::Result<()> {
        crate::worker_igpu::validate_native_grammar_output(match self{Self::Object=>crate::worker_igpu::grammar_lab::LabGrammar::Object,Self::Schema{schema}=>crate::worker_igpu::grammar_lab::LabGrammar::Schema(schema)},text)
    }
}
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
    #[serde(default)] pub native_json:Option<NativeJsonConstraint>,
    #[serde(default)] pub native_json_stream:bool,
    #[serde(default)] pub cache_prefix_tokens: usize,
    #[serde(default)] pub shared_prefix_tokens: usize,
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
            native_json:None,native_json_stream:false,
            cache_prefix_tokens: 0,
            shared_prefix_tokens: 0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum GenEvent {
    Prefill {
        total: u64,
        cached: Option<u64>,
    },
    TokenId {
        token_id: i32,
        logprob: f64,
    },
    // Raw UTF-8 from current JGEN receipt, only after complete validated
    // per-token constrained generation; never reconstruct via ordinary GEN.
    NativeJson { text:String },
    // Provisional native raw-piece UTF-8 delta. This is never terminal JSON.
    NativeJsonChunk { text:String, tokens_seen:u64 },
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

fn compute_prefill_tok_s(delta_tokens: u64, elapsed_s: f64) -> Option<f64> {
    if delta_tokens == 0 || !elapsed_s.is_finite() || elapsed_s <= 0.0 {
        return None;
    }
    let v = (delta_tokens as f64) / elapsed_s;
    v.is_finite().then(|| (v * 10.0).round() / 10.0)
}

fn compute_kv_hit_pct(total: u64, cached: Option<u64>) -> Option<f64> {
    let c = cached?;
    if total == 0 {
        return None;
    }
    Some(((c.min(total) as f64 * 1000.0) / total as f64).round() / 10.0)
}

fn verify_grammar_artifact(p:&Path,expected:&str)->anyhow::Result<std::fs::File> {
    use sha2::{Sha256,Digest};use std::io::Read;
    anyhow::ensure!(expected.len()==64&&expected.bytes().all(|b|b.is_ascii_digit()||(b'a'..=b'f').contains(&b)),"需要实际编译LAB SHA256");
    let before=std::fs::symlink_metadata(p)?;anyhow::ensure!(before.is_file()&&!before.file_type().is_symlink()&&before.len()>0&&before.len()<=536870912,"LAB artifact不合格");
    let mut opts=std::fs::OpenOptions::new();opts.read(true);
    #[cfg(windows)] {use std::os::windows::fs::OpenOptionsExt;opts.share_mode(1).custom_flags(0x00200000);}
    #[cfg(target_os="linux")] {use std::os::unix::fs::OpenOptionsExt;opts.custom_flags(0x20000|0x80000);}
    let mut f=opts.open(p)?;anyhow::ensure!(f.metadata()?.is_file()&&f.metadata()?.len()==before.len(),"LAB artifact changed");
    #[cfg(windows)] {use std::os::windows::fs::MetadataExt;anyhow::ensure!(f.metadata()?.file_attributes()&0x400==0,"LAB artifact reparse point");}
    let mut h=Sha256::new();let mut b=[0u8;65536];
    loop{let n=f.read(&mut b)?;if n==0{break;}h.update(&b[..n]);}
    anyhow::ensure!(hex::encode(h.finalize())==expected,"LAB executable SHA256 不匹配");Ok(f)
}

// A force-dual profile remains force-dual even for the gateway's default
// `auto` selection. Explicit conflicting controls are errors, not fallback.
fn exact_launch_mode(requested:&str,profile:&str,dual_pref:&str,path:&str)->anyhow::Result<String>{
    let m=requested.trim().to_ascii_lowercase();let gguf=path.to_ascii_lowercase().ends_with(".gguf");
    if m=="dual" {
        return Ok(if gguf { "dual_gguf".into() } else { "egpu".into() });
    }
    if gguf&&dual_pref=="dual" {anyhow::ensure!(matches!(m.as_str(),"auto"|"dual_gguf"),"强制双卡方案与所选后端冲突；禁止隐式核显回退");return Ok("dual_gguf".into());}
    if (m=="igpu"||m=="auto") && Path::new(path).is_dir() && crate::worker_exl3::validate_exl3_model_dir(Path::new(path)).is_ok() {
        return Ok("exl3".into());
    }
    if m=="auto"&&profile=="dual_gguf" {return Ok("dual_gguf".into());}
    if m=="dual_gguf"&&dual_pref=="igpu"{anyhow::bail!("方案指定纯核显，须显式修改双卡偏好");}
    Ok(m)
}

#[derive(Clone)]
struct PrivateContinuousStart {exe:PathBuf, launch:ContinuousLaunch, expected_generation:Option<u64>}
/// Receipt for two-field selection persisted under the active-profile lock.
/// It never indicates that an engine has been started.
#[derive(Debug,Clone,Serialize)]
pub struct ModelSelectionReceipt {pub target_profile_id:String,pub configured_mode:String,pub configured_model_path:String}
#[derive(Debug)]pub enum ModelSelectionError{Conflict(String),Invalid(String),Unavailable(String),Save(std::io::Error)}
impl std::fmt::Display for ModelSelectionError{fn fmt(&self,f:&mut std::fmt::Formatter<'_>)->std::fmt::Result{match self{Self::Conflict(s)|Self::Invalid(s)|Self::Unavailable(s)=>f.write_str(s),Self::Save(e)=>write!(f,"model selection save failed: {e}")}}}
impl std::error::Error for ModelSelectionError{}
#[derive(Clone)]
pub struct StartBinding {id:String,pair:(String,String),exact_snapshot:Option<Value>}
impl StartBinding {
    fn matches_profile(&self,p:&Profile)->bool{p.id==self.id&&p.mode==self.pair.0&&p.model_path==self.pair.1&&self.exact_snapshot.as_ref().is_none_or(|want|serde_json::to_value(p).is_ok_and(|actual|same_profile_json(&actual,want)))}
    fn matches_store(&self,s:&UserStore)->bool{s.active_profile_id==self.id&&self.matches_profile(s.active_profile())}
}
/// Public profile writes either compare a full last-read snapshot, assert
/// absence, or are harmless legacy create/idempotent operations. No blind
/// replacement of an existing profile is permitted.
#[derive(Debug,Clone)]pub enum ProfileSaveGuard{Matches(Value),Absent,Legacy}
#[derive(Debug)]pub enum ProfileSaveError{Conflict(String),Precondition(String),Invalid(String),Save(std::io::Error)}
impl std::fmt::Display for ProfileSaveError{fn fmt(&self,f:&mut std::fmt::Formatter<'_>)->std::fmt::Result{match self{Self::Conflict(s)|Self::Precondition(s)|Self::Invalid(s)=>f.write_str(s),Self::Save(e)=>write!(f,"profile persistence failed: {e}")}}}
impl std::error::Error for ProfileSaveError{}
pub struct ProfileSaveReceipt{pub body:Value,pub reload_binding:Option<StartBinding>}
// Check complete recursive object shape before serde canonicalization. The
// latter handles browser JSON's 0 versus Rust f64 0.0 without accepting a
// partial snapshot that serde defaults could silently fill.
fn complete_profile_shape(value:&Value,schema:&Value)->bool{match(value,schema){(Value::Object(a),Value::Object(b))=>a.len()==b.len()&&b.iter().all(|(k,v)|a.get(k).is_some_and(|x|complete_profile_shape(x,v))),(Value::Array(a),Value::Array(b))=>a.len()==b.len()&&a.iter().zip(b).all(|(x,y)|complete_profile_shape(x,y)),(Value::Number(_),Value::Number(_))|(Value::String(_),Value::String(_))|(Value::Bool(_),Value::Bool(_))|(Value::Null,Value::Null)=>true,_=>false}}
// JSON round trips through the browser may express integral floating values
// as integer tokens. Compare these mathematically only when the integer is
// safely exactly representable; never collapse distinct large seed values.
fn same_profile_json(a:&Value,b:&Value)->bool{if a==b{return true;}match(a,b){(Value::Object(a),Value::Object(b))=>a.len()==b.len()&&a.iter().all(|(k,v)|b.get(k).is_some_and(|x|same_profile_json(v,x))),(Value::Array(a),Value::Array(b))=>a.len()==b.len()&&a.iter().zip(b).all(|(x,y)|same_profile_json(x,y)),(Value::Number(a),Value::Number(b))=>{let safe=|n:&serde_json::Number|n.is_f64()||n.as_i64().is_some_and(|x|x.unsigned_abs()<=9_007_199_254_740_991)||n.as_u64().is_some_and(|x|x<=9_007_199_254_740_991);safe(a)&&safe(b)&&a.as_f64()==b.as_f64()},_=>false}}


enum ActiveWorker {
    Fusion(MaxNovaFusionWorker),
    Basalt(BasaltServeWorker),
    StrictDual(crate::dual_gguf_launch::StrictDualWorker),
    InstalledWire3(crate::dual_gguf_launch::InstalledWire3Worker),
    Exl3(CrucibleExl3Worker),
}

impl ActiveWorker {
    fn alive(&self) -> bool {
        match self {
            Self::Fusion(w) => w.alive(),
            Self::Basalt(w) => w.alive(),
            Self::StrictDual(w) => w.alive(),
            Self::InstalledWire3(w) => w.alive(),
            Self::Exl3(w) => w.alive(),
        }
    }

    fn stop_checked(&self)->anyhow::Result<()>{match self {Self::Fusion(f)=>f.stop_checked(),Self::Basalt(b)=>b.stop_checked(),Self::StrictDual(w)=>w.stop_checked(),Self::InstalledWire3(w)=>w.stop_checked(),Self::Exl3(e)=>e.stop_checked()}}
    fn grammar_lab_ready(&self)->bool {matches!(self,Self::Fusion(f) if f.grammar_lab_ready())}
    fn continuous_caps(&self)->Option<BatchCapabilities>{match self{Self::Fusion(f)=>f.continuous_batch_capabilities(),_=>None}}
    fn continuous_scheduler(&self)->Option<NovaConcurrentScheduler>{match self{Self::Fusion(f)=>f.continuous_batch_scheduler(),_=>None}}
    fn continuous_start(&self)->Option<PrivateContinuousStart>{
        match self{Self::Fusion(f)=>Some(PrivateContinuousStart{exe:f.exe.clone(),launch:f.continuous_launch_receipt()?,expected_generation:None}),_=>None}
    }
    fn offloaded_count(&self)->usize{match self{Self::Fusion(f)=>f.continuous_offloaded_requests(),_=>0}}
    fn mode(&self) -> &'static str {
        match self {
            Self::Fusion(_) => "igpu",
            Self::Basalt(_) => "egpu",
            Self::StrictDual(_) | Self::InstalledWire3(_) => "dual_gguf",
            Self::Exl3(_) => "exl3",
        }
    }

    fn model_path(&self) -> PathBuf {
        match self {
            Self::Fusion(w) => w.model.clone(),
            Self::Basalt(w) => w.cfg.model.clone(),
            Self::StrictDual(w) => w.model.clone(),
            Self::InstalledWire3(w) => w.model.clone(),
            Self::Exl3(w) => w.model.clone(),
        }
    }

    fn max_ctx(&self) -> u32 {
        match self {
            Self::Fusion(w) => w.max_ctx,
            Self::Basalt(w) => w.max_ctx,
            Self::StrictDual(w) => w.max_ctx,
            Self::InstalledWire3(w) => w.max_ctx,
            Self::Exl3(w) => w.max_ctx,
        }
    }

    fn stderr_snapshot(&self, n: usize) -> Vec<String> {
        match self {
            Self::Fusion(w) => w.stderr_snapshot(n),
            Self::Basalt(w) => w.stderr_snapshot(n),
            Self::StrictDual(w) => w.stderr_snapshot(n),
            Self::InstalledWire3(w) => w.stderr_snapshot(n),
            Self::Exl3(w) => w.stderr_snapshot(n),
        }
    }
}

#[derive(Default)]
struct Runtime {
    epoch: u64,
    phase: &'static str,
    worker: Option<Arc<ActiveWorker>>,
    profile: Option<Profile>,
    startup: Option<Arc<AtomicBool>>,
    cleanup_error:Option<String>,
    model_declared_context:Option<u32>,
}

struct Inflight {
    token: RequestCancelHandle,
    state: ActiveRequestState,
    generation:u64,
    continuous:Option<Arc<BatchRequestControl>>,
}
impl Inflight {
    fn observed(&self)->ActiveRequestState{
        let mut out=self.state.clone();
        if let Some(c)=&self.continuous {
            // Never replace desired pause with observed success. Native P
            // acknowledgement is the only source for paused/offloaded phases.
            let p=match c.phase(){
                BatchPhase::New|BatchPhase::Queued if out.active=>Some("native_queued_or_prefill"),
                BatchPhase::PauseRequested=>Some("pause_requested"),
                BatchPhase::Paused=>Some("paused"),
                BatchPhase::SpillRequested=>Some("spill_requested"),
                BatchPhase::Offloaded=>Some("offloaded"),
                BatchPhase::Resuming=>Some("resuming"),
                BatchPhase::PauseUnsupported=>Some("pause_unsupported"),
                _=>None,
            };
            if let Some(p)=p{out.phase=p.into();}
        }
        out
    }
    fn cancel(&self){self.token.cancel();if let Some(c)=&self.continuous{c.cancel();}}
}

struct RequestLease {
    inner: Arc<ManagerInner>, rid: String, token: RequestCancelHandle,
}
impl Drop for RequestLease {
    fn drop(&mut self) {
        let now_empty = {
            let mut all = self.inner.requests.lock();
            if all.get(&self.rid).is_some_and(|e| Arc::ptr_eq(&e.token.raw(), &self.token.raw())) {
                if let Some(req)=all.remove(&self.rid){if let Some(c)=req.continuous{
                    let terminal=c.native_terminal_receipt();
                    let outcome=terminal.unwrap_or(if !c.dispatch_started(){"no_native_dispatch"}else{"no_native_terminal_receipt"});
                    let mut receipts=self.inner.continuous_receipts.lock();if receipts.len()>=128{receipts.pop_front();}
                    receipts.push_back(json!({"generation":req.generation,"request_id":self.rid,"outcome":outcome,
                        "native_terminal_confirmed":terminal.is_some(),"source":"validated_owned_socket_D_or_explicit_absence"}));
                }}
            }
            all.is_empty()
        };
        if now_empty {
            self.inner.telemetry.lock().touch_activity();
        }
    }
}

fn emit(tx: &mpsc::Sender<GenEvent>, mut ev: GenEvent, cancelled: &AtomicBool) -> bool {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if cancelled.load(Ordering::Acquire) {return false;}
        match tx.try_send(ev) {
            Ok(()) => return true,
            Err(mpsc::error::TrySendError::Full(e)) if Instant::now() < deadline => {ev=e; std::thread::sleep(Duration::from_millis(10));}
            Err(_) => {cancelled.store(true, Ordering::Release);return false;}
        }
    }
}

/// Store access is chosen once at process startup, never from a HTTP request
/// or profile. Generic path I/O is reserved for isolated unit fixtures.
enum StoreOwner {
    Preview(PreviewStoreOwner),
    Native(NativeStoreOwner),
    #[cfg(test)] Fixture(PathBuf),
    Unavailable(String),
}
impl StoreOwner {
    fn preview_only(&self)->bool {matches!(self,Self::Preview(_) | Self::Unavailable(_))}
    fn config_path(&self)->Option<PathBuf>{match self {
        Self::Preview(o)=>Some(o.config_path()),Self::Native(o)=>Some(o.config_path()),
        #[cfg(test)] Self::Fixture(p)=>Some(p.clone()),Self::Unavailable(_)=>None
    }}
    fn root(&self)->Option<&Path>{match self {
        Self::Preview(o)=>Some(o.root()),Self::Native(o)=>Some(o.root()),
        #[cfg(test)] Self::Fixture(p)=>p.parent(),Self::Unavailable(_)=>None
    }}
    fn load(&self,basalt:&str,gguf:&str,big:bool)->std::io::Result<UserStore>{match self {
        Self::Preview(o)=>crate::config::load_preview_user_store(o,basalt,gguf,big),
        Self::Native(o)=>crate::config::load_native_user_store(o,basalt,gguf,big),
        #[cfg(test)] Self::Fixture(p)=>Ok(crate::config::load_user_store(p,basalt,gguf,big)),
        Self::Unavailable(e)=>Err(std::io::Error::other(e.clone()))
    }}
    fn acquire_runtime(&self)->std::io::Result<Option<crate::config::RuntimeStoreLease>> {match self {
        Self::Preview(o)=>crate::config::acquire_preview_runtime(o).map(Some),
        Self::Native(o)=>crate::config::acquire_native_runtime(o).map(Some),
        #[cfg(test)] Self::Fixture(_)=>Ok(None),
        Self::Unavailable(e)=>Err(std::io::Error::other(e.clone()))
    }}
    fn save(&self,store:&UserStore)->std::io::Result<()>{match self {
        Self::Preview(o)=>crate::config::save_preview_user_store(o,store),
        Self::Native(o)=>crate::config::save_native_user_store(o,store),
        #[cfg(test)] Self::Fixture(p)=>crate::config::save_user_store(p,store),
        Self::Unavailable(e)=>Err(std::io::Error::other(e.clone()))
    }}
}
struct ManagerInner {
    repo_root: PathBuf,
    storage:StoreOwner,
    storage_lease:Option<crate::config::RuntimeStoreLease>,
    storage_ready:bool,
    scan_dirs: Vec<PathBuf>,
    port: u16,
    instance_id: String,
    control_plane_only: bool,
    store: Mutex<UserStore>,
    runtime: Mutex<Runtime>,
    // Only transitions wait here. Status and generation never do.
    transition: tokio::sync::Mutex<()>,
    io_epoch: parking_lot::RwLock<()>,
    stop_gate:tokio::sync::Mutex<()>,
    loading: AtomicBool,
    loading_error: Mutex<String>,
    last_failure: Mutex<Option<crate::proc_diag::WorkerFailureDiag>>,
    last_client_handshake_ms: std::sync::atomic::AtomicU64,

    active_mode: Mutex<String>,
    requests: Mutex<BTreeMap<String, Inflight>>,
    continuous_receipts:Mutex<VecDeque<Value>>,
    last_timings: Mutex<Option<Timings>>,
    history: Mutex<VecDeque<HistoryEntry>>,
    totals: Mutex<SessionTotals>,
    logs: LogBuffer,
    telemetry: Mutex<TelemetryStore>,
    scheduler: NovaConcurrentScheduler,
    sessions: Mutex<SessionPrefixManager>,
    models_cache: Mutex<(Instant, Vec<LocalModelInfo>)>,
    model_scan_inflight: AtomicBool,
    downloads: Arc<crate::downloader::DownloadManager>,
    bench_runs: Mutex<Vec<Value>>,
    bench_runs_path: Option<PathBuf>,
    last_basalt_dual_gpu: Arc<Mutex<Option<crate::worker_basalt::BasaltDualGpuTelemetry>>>,
    cap_files:Mutex<Option<CapFiles>>,
    // Retain bounded path/ancestor leases for the entire manager lifetime.
    // Never release a lease early when native job cleanup is uncertain.
    native_cache_leases:Mutex<BTreeMap<PathBuf,Arc<NativeCacheLease>>>,
    #[cfg(test)] fixture_exe:Option<PathBuf>,
    #[cfg(test)] fixture_verify_sidecars:AtomicBool,
}

/// Thread-safe handle to the unified MaxNova v5.0 engine manager.
#[derive(Clone)]
pub struct EngineManager {
    inner: Arc<ManagerInner>,
}

impl EngineManager {
    fn active_request(&self) -> ActiveRequestState {
        self.inner.requests.lock().values().find(|v| v.state.active).map(|v|v.observed()).unwrap_or_default()
    }
    pub fn engine_generation(&self) -> u64 {self.inner.runtime.lock().epoch}
    pub fn download_manager(&self) -> Arc<crate::downloader::DownloadManager> {
        self.inner.downloads.clone()
    }
    pub fn storage_root(&self) -> Option<PathBuf> {
        self.inner
            .storage
            .config_path()
            .and_then(|p| p.parent().map(|d| d.to_path_buf()))
    }
    pub fn effective_scan_dirs(&self) -> Vec<PathBuf> {
        let (custom, removed) = {
            let st = self.inner.store.lock();
            (
                st.app.custom_model_dirs.clone(),
                st.app.removed_default_dirs.clone(),
            )
        };
        let mut out: Vec<PathBuf> = Vec::new();
        for p in &self.inner.scan_dirs {
            let s = p.to_string_lossy().into_owned();
            if !removed.iter().any(|r| r.eq_ignore_ascii_case(&s)) {
                out.push(p.clone());
            }
        }
        for s in custom {
            let pb = PathBuf::from(&s);
            if !out
                .iter()
                .any(|e| e.to_string_lossy().eq_ignore_ascii_case(&s))
            {
                out.push(pb);
            }
        }
        out
    }
    fn worker(&self) -> Option<Arc<ActiveWorker>> {self.inner.runtime.lock().worker.clone()}
    fn current_scheduler(&self)->NovaConcurrentScheduler{
        self.worker().as_ref().and_then(|w|w.continuous_scheduler()).unwrap_or_else(||self.inner.scheduler.clone())
    }

    /// Alpha builds are control-plane previews unless a controlled hardware
    /// run explicitly enables native workers before this manager is created.
    pub fn new(repo_root: PathBuf, port: u16) -> Self {
        let owner=std::env::current_exe().and_then(|exe|{
            if crate::config::native_workers_enabled(){NativeStoreOwner::establish_from_env(&exe).map(StoreOwner::Native)}
            else{PreviewStoreOwner::establish(&exe).map(StoreOwner::Preview)}
        }).unwrap_or_else(|e|StoreOwner::Unavailable(format!("候选数据目录所有权校验失败：{e}")));
        Self::new_at_policy(repo_root,port,owner)
    }
    /// Explicit owned preview; caller must establish a genuine independent
    /// root before constructing this manager. No arbitrary config path.
    pub fn new_control_plane(repo_root:PathBuf,port:u16,owner:PreviewStoreOwner)->Self {
        Self::new_at_policy(repo_root,port,StoreOwner::Preview(owner))
    }
    #[cfg(test)]
    fn new_at(repo_root: PathBuf, port:u16, isolated_config:Option<PathBuf>)->Self {
        let p=isolated_config.unwrap_or_else(||repo_root.join("fixture-config.json"));
        Self::new_at_policy(repo_root,port,StoreOwner::Fixture(p))
    }
    fn new_at_policy(repo_root: PathBuf, port:u16, storage:StoreOwner)->Self {
        let (storage,storage_lease)=match storage.acquire_runtime(){
            Ok(lease)=>(storage,lease),Err(e)=>(StoreOwner::Unavailable(e.to_string()),None)
        };
        let mut control_plane_only=storage.preview_only();
        let ram_tier = detect_system_ram_tier();
        let cfg_path=storage.config_path().unwrap_or_default();
        let (mut store,storage_error)=match storage.load("","",ram_tier.tier=="128g") {
            Ok(v)=>(v,None),Err(e)=>{
                // No verified owner: do not start workers or read/write a fallback path.
                control_plane_only=true;
                (UserStore::default_store("","",ram_tier.tier=="128g"),Some(e.to_string()))
            }
        };
        let fresh=storage_error.is_none() && !cfg_path.is_file();
        let root = if control_plane_only {repo_root.clone()} else {find_repo_root(&repo_root)};
        #[cfg(test)] let fixture=matches!(&storage,StoreOwner::Fixture(_));
        #[cfg(not(test))] let fixture=false;
        let scan_dirs = if control_plane_only{vec![]}else if fixture{vec![root.clone()]} else {discover_standard_model_dirs(&root)};
        // Defer full recursive model scan off the synchronous pre-bind path in production
        // so `/api/ping` binds in <500ms; `spawn_background_tasks()` warms `models_cache` immediately.
        let (models, models_cache_ts) = if fixture && !control_plane_only {
            (scan_local_models(&scan_dirs), Instant::now())
        } else {
            (Vec::new(), Instant::now().checked_sub(Duration::from_secs(3600)).unwrap_or_else(Instant::now))
        };
        #[cfg(test)] let fixture_exe=fixture.then(||root.join("mte-hip-engine/maxnova-igpu-engine.exe"));
        if fresh && storage_error.is_none() {
            if !control_plane_only {
                let basalt=models.iter().find(|m|m.format=="basalt"&&m.loadable).map(|m|m.path.as_str()).unwrap_or("");
                let gguf=models.iter().find(|m|m.format=="gguf"&&m.loadable).map(|m|m.path.as_str()).unwrap_or("");
                store=UserStore::default_store(basalt,gguf,ram_tier.tier=="128g");
                if let Some(exl3)=models.iter().find(|m|m.format=="exl3"&&m.loadable){
                    let mut p4=store.profiles[2].clone();
                    p4.id="igpu-8060s-exl3".into();
                    p4.name="核显极速 EXL3 35B".into();
                    p4.mode="exl3".into();
                    p4.model_path=exl3.path.clone();
                    p4.igpu_max_ctx=65536;
                    p4.igpu_prefill_chunk=4096;
                    p4.igpu_mtp_mode="mtp".into();
                    p4.igpu_prompt_lookup=true;
                    p4.spec_decode=true;
                    p4.dual_gguf="igpu".into();
                    store.profiles.push(p4);
                    if basalt.is_empty() {
                        store.active_profile_id = "igpu-8060s-exl3".into();
                    }
                }
                if !fixture && store.active_profile_id == "egpu-v16-balanced" && !crate::telemetry::query_egpu_nvidia_smi().present {
                    store.active_profile_id = "igpu-default-balanced".into();
                }
            }
            if let Some(dir)=storage.root(){for prof in &mut store.profiles{prof.kv_cache_dir=dir.join("kv-cache").to_string_lossy().into_owned();}}
        }
        let active_mode = store.active_profile().mode.clone();
        let max_conc = store.active_profile().max_concurrency as usize;

        let logs = LogBuffer::new(500);
        logs.push(format!("[MaxNova] 引擎管理器初始化完成 ({ENGINE_VERSION})"));

        let storage_root_dir = storage.config_path().and_then(|p| p.parent().map(|d| d.to_path_buf()));
        let downloads = match storage_root_dir.as_ref() {
            Some(d) => Arc::new(crate::downloader::DownloadManager::with_persistence(
                d.join("downloads_state.json"),
            )),
            None => Arc::new(crate::downloader::DownloadManager::new()),
        };
        let bench_runs_path = storage_root_dir.as_ref().map(|d| d.join("bench_runs.json"));
        let bench_runs = bench_runs_path
            .as_ref()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .and_then(|raw| serde_json::from_str::<Vec<Value>>(&raw).ok())
            .unwrap_or_default();

        let mgr = Self {
            inner: Arc::new(ManagerInner {
                repo_root: root,
                storage,
                storage_lease,
                storage_ready:storage_error.is_none(),
                scan_dirs,
                port: if port == 0 { DEFAULT_PORT } else { port },
                instance_id: uuid::Uuid::new_v4().to_string(),
                control_plane_only,
                store: Mutex::new(store),
                runtime: Mutex::new(Runtime { phase: "Stopped", ..Default::default() }),
                transition: tokio::sync::Mutex::new(()),
                io_epoch: parking_lot::RwLock::new(()),
                stop_gate:tokio::sync::Mutex::new(()),
                loading: AtomicBool::new(false),
                loading_error: Mutex::new(storage_error.unwrap_or_default()),
                last_failure: Mutex::new(None),
                last_client_handshake_ms: std::sync::atomic::AtomicU64::new(0),

                active_mode: Mutex::new(active_mode),
                requests: Mutex::new(BTreeMap::new()),
                continuous_receipts:Mutex::new(VecDeque::with_capacity(128)),
                last_timings: Mutex::new(None),
                history: Mutex::new(VecDeque::with_capacity(80)),
                totals: Mutex::new(SessionTotals::default()),
                logs,
                telemetry: Mutex::new(TelemetryStore::new()),
                scheduler: NovaConcurrentScheduler::new(max_conc, 64),
                sessions: Mutex::new(SessionPrefixManager::new(16, 512)),
                downloads,
                bench_runs: Mutex::new(bench_runs),
                bench_runs_path,
                last_basalt_dual_gpu: Arc::new(Mutex::new(None)),
                models_cache: Mutex::new((models_cache_ts, models)),
                model_scan_inflight: AtomicBool::new(false),
                cap_files:Mutex::new(None),
                native_cache_leases:Mutex::new(BTreeMap::new()),
                #[cfg(test)] fixture_exe,
                #[cfg(test)] fixture_verify_sidecars:AtomicBool::new(false),
            }),
        };
        if !control_plane_only && !fixture {
            let _ = mgr.scan_models();
            // Wave 8: Background prewarm unique configured profile model context ceilings.
            let unique_paths: std::collections::BTreeSet<String> = mgr
                .inner
                .store
                .lock()
                .profiles
                .iter()
                .map(|p| p.model_path.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            if !unique_paths.is_empty() {
                let _ = std::thread::Builder::new()
                    .name("maxnova-ctx-prewarm".into())
                    .spawn(move || {
                        for path in unique_paths {
                            let _ = model_context_ceiling(Path::new(&path));
                        }
                    });
            }
        }
        mgr
    }

    pub fn control_plane_only(&self)->bool {self.inner.control_plane_only}
    pub fn storage_ready(&self)->bool {self.inner.storage_ready}
    pub fn instance_id(&self) -> &str { &self.inner.instance_id }

    /// Record a verified client handshake / inference request timestamp for P0-1 five-state readiness.
    pub fn record_client_handshake(&self) {
        if let Ok(d) = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
            if let Ok(ms) = u64::try_from(d.as_millis()) {
                self.inner.last_client_handshake_ms.store(ms, Ordering::Release);
            }
        }
    }

    pub fn set_last_failure_diag(&self, diag: Option<crate::proc_diag::WorkerFailureDiag>) {
        *self.inner.last_failure.lock() = diag;
    }

    pub fn last_failure_diag(&self) -> Option<crate::proc_diag::WorkerFailureDiag> {
        self.inner.last_failure.lock().clone()
    }

    /// Return P0-1 five-state separation snapshot distinguishing port liveness from model readiness.
    pub fn readiness_snapshot(&self, nonce: &str) -> crate::proc_diag::FiveStateReadiness {
        let rt = self.inner.runtime.lock();
        let backend_ready = rt.worker.as_ref().is_some_and(|w| w.alive());
        let active_model_id = if backend_ready {
            rt.profile
                .as_ref()
                .map(|p| p.model_path.clone())
                .filter(|s| !s.is_empty())
        } else {
            None
        };
        drop(rt);
        let last_ms = self.inner.last_client_handshake_ms.load(Ordering::Acquire);
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .ok()
            .and_then(|d| u64::try_from(d.as_millis()).ok())
            .unwrap_or(0);
        let client_connected_recent = last_ms > 0 && now_ms.saturating_sub(last_ms) <= 300_000;
        crate::proc_diag::FiveStateReadiness {
            process_alive: true,
            port_listening: true,
            backend_ready,
            model_generatable: backend_ready && !self.control_plane_only(),
            client_connected_recent,
            last_client_handshake_ms: (last_ms > 0).then_some(last_ms),
            instance_id: self.inner.instance_id.clone(),
            nonce: nonce.to_string(),
            build_version: ENGINE_VERSION.to_string(),
            active_model_id,
            effective_port: self.inner.port,
            effective_base_url: format!("http://{LOOPBACK_HOST}:{}/v1", self.inner.port),
        }
    }
    fn verify_storage_lease(&self)->std::io::Result<()> {
        if !self.storage_ready(){return Err(std::io::Error::other("候选数据目录未取得独占所有权"));}
        if let Some(lease)=&self.inner.storage_lease {lease.verify()?;}
        Ok(())
    }
    fn save_config(&self,store:&UserStore)->std::io::Result<()> {
        self.verify_storage_lease()?;
        if self.control_plane_only() && matches!(&self.inner.storage,StoreOwner::Native(_)) {
            return Err(std::io::Error::other("native data owner validation failed; restart after inspecting candidate data"));
        }
        self.inner.storage.save(store)
    }
    pub fn require_native_workers(&self)->anyhow::Result<()> {
        anyhow::ensure!(!self.control_plane_only(),"控制面候选：原生推理未授权，不能启动、加载或执行模型");
        anyhow::ensure!(!crate::worker_igpu::model_cleanup_unverified(),"曾有归属模型进程退出未核实，拒绝继续原生启动");
        self.verify_storage_lease()?;
        if crate::telemetry::driver_probe_cleanup_unverified(){
            anyhow::bail!("自有硬件读取进程退出未核实，拒绝原生启动：{}",crate::telemetry::driver_probe_cleanup_detail().unwrap_or_default());
        }
        match &self.inner.storage {
            StoreOwner::Native(o)=>crate::config::verify_native_store_owner(o)?,
            #[cfg(test)] StoreOwner::Fixture(_)=>{},
            _=>anyhow::bail!("没有已验证的原生候选目录所有权"),
        }
        Ok(())
    }
    // Windows canonicalize returns a verbatim drive prefix, whereas normal
    // profile input is a DOS drive path. Only normalize that exact local-drive
    // spelling; never canonicalize a caller-supplied path through a junction.
    // Reconstruct under the verified canonical owner before the existing
    // handle/no-reparse cache lease walks every component.
    #[cfg(windows)]
    fn cache_local_drive_spelling(path:&Path)->anyhow::Result<PathBuf> {
        use std::path::{Component,Prefix};
        let mut parts=path.components();
        let drive=match parts.next(){
            Some(Component::Prefix(p))=>match p.kind(){Prefix::Disk(d)|Prefix::VerbatimDisk(d)=>d.to_ascii_uppercase(),_=>anyhow::bail!("缓存仅支持本地磁盘路径")},
            _=>anyhow::bail!("缺少本地磁盘前缀"),
        };
        anyhow::ensure!(matches!(parts.next(),Some(Component::RootDir)),"缓存路径必须是本地绝对路径");
        let mut clean=PathBuf::from(format!("{}:\\",drive as char));
        for part in parts {
            let Component::Normal(n)=part else{anyhow::bail!("缓存路径包含相对或特殊组件")};
            let text=n.to_str().ok_or_else(||anyhow::anyhow!("缓存路径编码无法验证"))?;
            anyhow::ensure!(!text.is_empty()&&!text.ends_with(['.',' '])&&!text.chars().any(|ch|ch.is_control()||matches!(ch,':'|'<'|'>'|'"'|'|'|'?'|'*'|'/'|'\\')),"缓存路径含DOS歧义组件");
            let stem=text.split('.').next().unwrap_or("").to_ascii_uppercase();
            let reserved=matches!(stem.as_str(),"CON"|"PRN"|"AUX"|"NUL"|"CLOCK$"|"CONIN$"|"CONOUT$") ||
                ((stem.starts_with("COM")||stem.starts_with("LPT")) && matches!(stem.chars().nth(3),Some('1'..='9'|'¹'|'²'|'³')) && stem.chars().count()==4);
            anyhow::ensure!(!reserved,"缓存路径含Windows设备别名");
            clean.push(n);
        }
        Ok(clean)
    }
    fn cache_location(&self,prof:&Profile,sub:&str)->anyhow::Result<(PathBuf,PathBuf,String)> {
        self.require_native_workers()?;
        anyhow::ensure!(matches!(sub,"gguf"|"basalt-v011"|"basalt-v012"),"未知缓存后端目录");
        let root=self.inner.storage.root().ok_or_else(||anyhow::anyhow!("缺少已认领候选目录"))?;
        let root=std::fs::canonicalize(root)?;
        let base=PathBuf::from(prof.kv_cache_dir.trim());
        anyhow::ensure!(base.is_absolute(),"缓存路径必须是候选数据目录内的绝对子目录");
        #[cfg(windows)]
        let rel={
            let root_alias=Self::cache_local_drive_spelling(&root)?;
            let base_alias=Self::cache_local_drive_spelling(&base)?;
            let r_comps:Vec<_>=root_alias.components().collect();
            let b_comps:Vec<_>=base_alias.components().collect();
            let matched=b_comps.len()>=r_comps.len() && r_comps.iter().zip(&b_comps).all(|(a,b)|{
                a.as_os_str().to_string_lossy().eq_ignore_ascii_case(&b.as_os_str().to_string_lossy())
            });
            anyhow::ensure!(matched,"缓存路径不属于当前候选数据目录；原缓存保持只读，请选择新的专属目录");
            b_comps[r_comps.len()..].iter().collect::<PathBuf>()
        };
        #[cfg(not(windows))]
        let rel=base.strip_prefix(&root).map_err(|_|anyhow::anyhow!("缓存路径不属于当前候选数据目录；原缓存保持只读，请选择新的专属目录"))?.to_owned();
        anyhow::ensure!(!rel.as_os_str().is_empty() && rel.components().all(|c|match c {
            std::path::Component::Normal(n)=>{
                let n=n.to_string_lossy().to_ascii_lowercase();
                !n.starts_with('.')&&!matches!(n.as_str(),"webview2data-rust"|"maxnova_config.json"|"maxnova-v6-preview-data")
            },_=>false
        }),"缓存子目录必须独立且不得与配置、浏览器或旧数据混用");
        let owner=format!("maxnova-v6-candidate-cache:{}",root.to_str().ok_or_else(||anyhow::anyhow!("候选目录编码无法验证"))?);
        let owned_path=root.join(&rel).join(sub);
        Ok((root,owned_path,owner))
    }
    fn prepare_native_cache(&self,prof:&Profile,mode:&str,tag:&str)->anyhow::Result<Option<(Arc<NativeCacheLease>,&'static str)>> {
        let (sub,backend)=match mode {
            "igpu" if prof.disk_kv_cache&&prof.kv_disk_cache_mib>0=>("gguf","gguf"),
            // A kernel tag/path is not a trusted build/format receipt. No
            // actual v0.11 native binary has been qualified in this candidate.
            // Even the v17-derived route begins in an independently empty dir;
            // do not silently reuse BCS bytes based only on a tag.
            "egpu" if prof.egpu_conv_cache_disk_mib>0 && tag=="v16_twin"=>("basalt-v011","basalt"),
            "egpu" if prof.egpu_conv_cache_disk_mib>0 && tag=="basalt_012"=>("basalt-v012","basalt"),
            _=>return Ok(None),
        };
        let (root,dir,owner)=self.cache_location(prof,sub)?;
        let mut held=self.inner.native_cache_leases.lock();
        if let Some(lease)=held.get(&dir){lease.verify(backend)?;return Ok(Some((lease.clone(),backend)));}
        anyhow::ensure!(held.len()<32,"本候选缓存目录租约已达上限；退出候选后可重新选择");
        let owned=OwnedDiskCache::claim(&root,&dir,&owner)?;
        let lease=Arc::new(owned.acquire_for_native(backend)?);
        held.insert(dir,lease.clone());Ok(Some((lease,backend)))
    }
    fn open_cache_if_exists(&self,prof:&Profile,sub:&str)->anyhow::Result<Option<OwnedDiskCache>> {
        let (root,dir,owner)=self.cache_location(prof,sub)?;
        match OwnedDiskCache::open(&root,&dir,&owner) {
            Ok(v)=>Ok(Some(v)),
            Err(e) if e.chain().any(|v|v.downcast_ref::<std::io::Error>().is_some_and(|x|x.kind()==std::io::ErrorKind::NotFound))=>{
                // A missing ownership marker inside an existing directory is
                // not an uninitialized cache. Never hide that refusal.
                match std::fs::symlink_metadata(&dir){
                    Err(m) if m.kind()==std::io::ErrorKind::NotFound=>Ok(None),
                    _=>Err(e),
                }
            },
            Err(e)=>Err(e),
        }
    }
    fn cache_mutation_gate(&self)->anyhow::Result<tokio::sync::MutexGuard<'_,()>> {
        self.require_native_workers()?;
        let guard=self.inner.transition.try_lock().map_err(|_|anyhow::anyhow!("引擎状态切换中；缓存未清理"))?;
        let rt=self.inner.runtime.lock();
        anyhow::ensure!(rt.phase=="Stopped"&&rt.worker.is_none()&&rt.startup.is_none()&&rt.cleanup_error.is_none(),
            "必须先核实本候选所有原生进程已停止，才能清理或驱逐缓存");
        drop(rt);Ok(guard)
    }
    pub fn spawn_background_tasks(&self) {
        if self.control_plane_only(){return;} // preview never starts native telemetry helpers
        let warm_mgr = self.clone();
        tokio::task::spawn_blocking(move || {
            let _ = warm_mgr.scan_models();
        });
        let mgr = self.clone();
        tokio::spawn(async move {
            let mut first = true;
            loop {
                if !first {
                    let poll_ms = if mgr.is_running() || mgr.is_loading() { 1000 } else { 2500 };
                    tokio::time::sleep(Duration::from_millis(poll_ms)).await;
                }
                first = false;
                let m2 = mgr.clone();
                let res = tokio::task::spawn_blocking(||{
                    let (egpu,ram,cpu)=crate::telemetry::collect_hw_telemetry_raw();
                    (egpu,ram,cpu,crate::capacity_admission::sample_host_capacity())
                }).await;
                if let Ok((egpu, ram, cpu, host_capacity)) = res {
                    // Read exact global Windows host pressure. Missing/transient
                    // samples are not synthetic low memory or a reason to kill.
                    // Confirmed reserve breach stops the same owned epoch only.
                    let fault = {let rt=m2.inner.runtime.lock();rt.worker.as_deref().and_then(|w| {
                        let reserve=match w {ActiveWorker::Fusion(_)|ActiveWorker::Exl3(_)=>crate::capacity_admission::HOST_FLOOR,
                            ActiveWorker::Basalt(_)|ActiveWorker::StrictDual(_)|ActiveWorker::InstalledWire3(_)=>rt.profile.as_ref().map(|p|u64::from(p.egpu_ram_reserve_mib)*crate::capacity_admission::MIB)
                                .unwrap_or(crate::capacity_admission::HOST_FLOOR).max(crate::capacity_admission::HOST_FLOOR)};
                        if host_capacity.is_some_and(|h|h.source==crate::capacity_admission::HostSource::WindowsPerformanceInfo &&
                            (h.available_physical<reserve || h.commit_available().is_some_and(|v|v<reserve))){
                            return Some((rt.epoch,"系统物理内存/提交余量已低于保留值"));
                        }
                        // Never stop an iGPU worker because an unrelated NVIDIA adapter is busy.
                        match w {
                        ActiveWorker::Basalt(b)=> b.device_uuid.as_deref().and_then(|id| {
                            if egpu.probe_status=="no_rows" {Some("已确认 NVIDIA 设备列表为空")}
                            else if egpu.telemetry_ok && egpu.uuid!=id {Some("目标 NVIDIA UUID 已改变")}
                            else if egpu.telemetry_ok && egpu.vram_free_mib.is_some_and(|v|v<1024) {Some("NVIDIA 实测空闲显存低于 1024 MiB")}
                            else {None}
                        }).map(|reason|(rt.epoch,reason)),
                        ActiveWorker::StrictDual(d)=>{let reason=if egpu.probe_status=="no_rows"{Some("双卡 NVIDIA 设备已消失")}else if egpu.telemetry_ok&&egpu.uuid!=d.device_uuid{Some("双卡目标 NVIDIA UUID 已改变")}else if egpu.telemetry_ok&&egpu.vram_free_mib.is_some_and(|v|v<d.reserve){Some("双卡实际显存低于独立保留线")}else{None};reason.map(|r|(rt.epoch,r))},
                        ActiveWorker::InstalledWire3(d)=>{let reason=if egpu.probe_status=="no_rows"{Some("双卡 NVIDIA 设备已消失")}else if egpu.telemetry_ok&&egpu.uuid!=d.device_uuid{Some("双卡目标 NVIDIA UUID 已改变")}else if egpu.telemetry_ok&&egpu.vram_free_mib.is_some_and(|v|v<crate::dual_gguf_launch::HARD_FLOOR_MIB){Some("双卡实际空闲显存低于 1024 MiB 硬保护线")}else{None};reason.map(|r|(rt.epoch,r))}, _=>None}})};
                    let ar = m2.active_request();
                    let lt = m2.inner.last_timings.lock().clone();
                    let dec_now = if ar.active && ar.phase == "decode" { ar.live_tg_tok_s } else { 0.0 };
                    let pp_now = if ar.active && ar.phase == "prefill" {
                        ar.prefill_tok_s.unwrap_or(0.0)
                    } else {
                        0.0
                    };
                    let ctx_used = if ar.active {
                        ar.context_used
                    } else {
                        lt.map(|t| t.prompt_tokens + t.completion_tokens).unwrap_or(0)
                    };
                    m2.inner
                        .telemetry
                        .lock()
                        .record_sample(egpu, ram, cpu, dec_now, pp_now, ctx_used);
                    if crate::telemetry::driver_probe_cleanup_unverified(){
                        let detail=crate::telemetry::driver_probe_cleanup_detail().unwrap_or_default();
                        *m2.inner.loading_error.lock()=format!("自有硬件读取进程退出未核实：{detail}");
                        let epoch={let r=m2.inner.runtime.lock();r.worker.as_ref().map(|_|r.epoch)};
                        if let Some(epoch)=epoch {let _=m2.stop_guarded(Some(epoch),false,Some("自有硬件读取进程退出未核实")).await;}
                    }else if let Some((epoch,reason))=fault {let _=m2.stop_guarded(Some(epoch),false,Some(reason)).await;}
                    else {
                        // Capacity sampler only for the explicitly enabled
                        // same Fusion worker. Existing private Job probe gate
                        // bounds its OS helper; native telemetry is read-only.
                        let owner={let rt=m2.inner.runtime.lock();
                            rt.worker.as_ref().filter(|w|matches!(w.as_ref(),ActiveWorker::Fusion(f) if f.capacity_lab_enabled()))
                                .map(|w|(rt.epoch,w.clone()))};
                        if let Some((epoch,owner))=owner{
                            let mc=m2.clone();
                            let observed=tokio::task::spawn_blocking(move||{
                                let Some(_gate)=mc.inner.io_epoch.try_read() else{return Ok(None);};
                                if mc.engine_generation()!=epoch{return Ok(None);}
                                match owner.as_ref(){ActiveWorker::Fusion(f)=>f.poll_capacity_lab(epoch),_=>Ok(None)}
                            }).await;
                            if crate::telemetry::driver_probe_cleanup_unverified(){
                                let _=m2.stop_guarded(Some(epoch),false,Some("容量只读查询子进程退出未核实")).await;
                            }else if matches!(observed,Ok(Ok(Some(crate::capacity_admission::PressureDecision::StopOwned)))){
                                let _=m2.stop_guarded(Some(epoch),false,Some("已核实原生容量跌破硬保护余量")).await;
                            }
                        }
                    }
                }
            }
        });

        let mgr_idle = self.clone();
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(10)).await;
                let epoch=mgr_idle.engine_generation();
                let mins = mgr_idle.inner.store.lock().app.auto_stop_minutes;
                if mins == 0 {
                    continue;
                }
                let busy = !mgr_idle.inner.requests.lock().is_empty();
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
                    let _=mgr_idle.stop_guarded(Some(epoch),true,None).await;
                }
            }
        });
    }

    pub fn repo_root(&self) -> &Path {
        &self.inner.repo_root
    }

    pub fn invalidate_models_cache(&self) {
        let expired = Instant::now()
            .checked_sub(Duration::from_secs(3600))
            .unwrap_or_else(Instant::now);
        self.inner.models_cache.lock().0 = expired;
        *self.inner.cap_files.lock() = None;
    }

    fn collect_effective_models(inner: &ManagerInner) -> Vec<LocalModelInfo> {
        let (custom, removed, imported) = {
            let st = inner.store.lock();
            (
                st.app.custom_model_dirs.clone(),
                st.app.removed_default_dirs.clone(),
                st.app.imported_models.clone(),
            )
        };
        let mut dirs: Vec<PathBuf> = Vec::new();
        for p in &inner.scan_dirs {
            let s = p.to_string_lossy().into_owned();
            if !removed.iter().any(|r| r.eq_ignore_ascii_case(&s)) {
                dirs.push(p.clone());
            }
        }
        for s in custom {
            let pb = PathBuf::from(&s);
            if !dirs
                .iter()
                .any(|e| e.to_string_lossy().eq_ignore_ascii_case(&s))
            {
                dirs.push(pb);
            }
        }
        if let Some(dl_dir) = inner
            .storage
            .config_path()
            .and_then(|p| p.parent().map(|d| d.join("downloads")))
        {
            if dl_dir.is_dir() && !dirs.iter().any(|e| e == &dl_dir) {
                dirs.push(dl_dir);
            }
        }
        let mut fresh = scan_local_models(&dirs);
        for imp in imported {
            let p = Path::new(imp.trim());
            if !p.exists() {
                continue;
            }
            let imp_canon = std::fs::canonicalize(p)
                .unwrap_or_else(|_| p.to_path_buf())
                .to_string_lossy()
                .to_ascii_lowercase();
            let already = fresh.iter().any(|m| {
                std::fs::canonicalize(&m.path)
                    .unwrap_or_else(|_| PathBuf::from(&m.path))
                    .to_string_lossy()
                    .to_ascii_lowercase()
                    == imp_canon
            });
            if !already {
                if let Ok(info) = crate::models::import_model_path(p) {
                    fresh.push(info);
                }
            }
        }
        fresh
    }

    pub fn refresh_models_now(&self) -> Vec<LocalModelInfo> {
        if self.control_plane_only() {
            return Vec::new();
        }
        let fresh = Self::collect_effective_models(&self.inner);
        *self.inner.models_cache.lock() = (Instant::now(), fresh.clone());
        *self.inner.cap_files.lock() = None;
        fresh
    }

    pub fn get_models_enriched_json(&self, force_refresh: bool) -> Value {
        let list = if force_refresh {
            self.refresh_models_now()
        } else {
            self.scan_models()
        };
        let items: Vec<Value> = list
            .into_iter()
            .map(|m| {
                let is_fast_placeholder = m.stage == "configured_fast_path";
                let mut v = serde_json::to_value(&m).unwrap_or_else(|_| json!({}));
                if !is_fast_placeholder {
                    let ctx = model_context_ceiling(Path::new(&m.path));
                    if let Some(obj) = v.as_object_mut() {
                        obj.insert("context_length".into(), json!(ctx));
                    }
                }
                v
            })
            .collect();
        json!({
            "models": items,
            "mode": self.active_mode(),
        })
    }

    pub fn scan_models(&self) -> Vec<LocalModelInfo> {
        if self.control_plane_only(){return Vec::new();}
        let (cached, is_stale) = {
            let guard = self.inner.models_cache.lock();
            (guard.1.clone(), guard.0.elapsed() >= Duration::from_secs(120))
        };
        if !is_stale {
            return cached;
        }
        // BB-BLK-01 + Wave 5: Never block cold `/v1/models` HTTP responses on a recursive disk walk,
        // and deduplicate background refreshes with an atomic in-flight guard so concurrent polls
        // never spawn duplicate scan threads.
        if self
            .inner
            .model_scan_inflight
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            struct ScanInflightGuard(Arc<ManagerInner>);
            impl Drop for ScanInflightGuard {
                fn drop(&mut self) {
                    self.0.model_scan_inflight.store(false, Ordering::Release);
                }
            }
            let inner = self.inner.clone();
            if std::thread::Builder::new()
                .name("maxnova-model-scan".into())
                .spawn(move || {
                    let _guard = ScanInflightGuard(inner.clone());
                    let fresh = EngineManager::collect_effective_models(&inner);
                    *inner.models_cache.lock() = (Instant::now(), fresh);
                    *inner.cap_files.lock() = None;
                })
                .is_err()
            {
                self.inner.model_scan_inflight.store(false, Ordering::Release);
            }
        }
        if !cached.is_empty() {
            return cached;
        }
        let configured = self.active_profile().model_path;
        if !configured.is_empty() {
            let p = Path::new(&configured);
            if p.exists() {
                let name = p
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("active-model")
                    .to_string();
                let ext = p
                    .extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let format = if p.is_dir() {
                    "exl3".to_string()
                } else if !ext.is_empty() {
                    ext
                } else {
                    "unknown".to_string()
                };
                return vec![LocalModelInfo {
                    name,
                    path: configured,
                    format,
                    arch: None,
                    embd: None,
                    size_gb: 0.0,
                    loadable: true,
                    shards: 1,
                    stage: "configured_fast_path".into(),
                    note: Some("后台扫描中，暂返回当前已配置模型".into()),
                }];
            }
        }
        Vec::new()
    }

    pub fn active_profile(&self) -> Profile {
        self.inner.store.lock().active_profile().clone()
    }

    pub fn runtime_config(&self) -> RuntimeConfig {
        self.active_profile().runtime_config()
    }

    /// Request preprocessing must use the profile snapshot attached to the
    /// routed worker generation, never a newly saved/selected profile.
    /// This is the launch configuration, not a claim about native readback.
    pub fn running_dispatch_snapshot(&self,expected:Option<u64>)->Option<(RuntimeConfig,String)> {
        let epoch=expected?;
        let (profile,worker)={let rt=self.inner.runtime.lock();
            if rt.epoch!=epoch||rt.phase!="Ready"||rt.cleanup_error.is_some(){return None;}
            (rt.profile.clone()?,rt.worker.clone()?)
        };
        if !worker.alive()||crate::telemetry::driver_probe_cleanup_unverified()||self.engine_generation()!=epoch {return None;}
        let model=profile.model_path.clone();
        Some((profile.runtime_config(),model))
    }

    pub fn active_mode(&self) -> String {
        self.inner.active_mode.lock().clone()
    }

    /// Readiness is distinct from a child handle still being alive.
    pub fn is_running(&self) -> bool {
        let rt=self.inner.runtime.lock();
        !crate::telemetry::driver_probe_cleanup_unverified()&&rt.cleanup_error.is_none()&&rt.phase=="Ready"&&rt.worker.as_ref().is_some_and(|w|w.alive())
    }
    pub fn has_recoverable_ready_worker(&self) -> bool {
        let rt=self.inner.runtime.lock();
        !crate::telemetry::driver_probe_cleanup_unverified()&&rt.cleanup_error.is_none()&&rt.phase=="Ready"&&rt.worker.is_some()
    }
    pub fn lifecycle_snapshot(&self)->Value {
        let rt=self.inner.runtime.lock();
        let physical=rt.worker.as_ref().is_some_and(|w|w.alive());
        let uncertain=rt.cleanup_error.is_some()||crate::telemetry::driver_probe_cleanup_unverified();
        let ready=!uncertain&&rt.phase=="Ready"&&physical;
        let phase=if uncertain||(rt.phase=="Ready"&&!physical){"Failed"}else if ready&&self.active_request().active{"Generating"}else{rt.phase};
        let service_state=if ready{"running".to_owned()}else{phase.to_ascii_lowercase()};
        json!({"lifecycle":phase,"service_state":service_state,"ready":ready,"owned_worker_present":rt.worker.is_some(),"worker_process_alive":physical,"cleanup_unverified":uncertain})
    }

    pub fn is_loading(&self) -> bool {
        self.inner.loading.load(Ordering::Acquire)
    }

    pub fn active_model_path(&self) -> String {
        let g = self.worker();
        if let Some(w) = g.as_ref() {
            w.model_path().to_string_lossy().into_owned()
        } else {
            self.active_profile().model_path
        }
    }

    pub fn active_context_window(&self) -> u32 {
        let g = self.worker();
        if let Some(w) = g.as_ref() {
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

    fn fusion_executable(&self)->Option<PathBuf>{
        // CPU regression tests with an isolated manager never honor an external engine path.
        #[cfg(test)] if let Some(exe)=&self.inner.fixture_exe{return exe.is_file().then(||exe.clone());}
        resolve_fusion_exe(&self.inner.repo_root)
    }
    fn private_grammar_executable(&self)->anyhow::Result<PathBuf> {
        anyhow::ensure!(std::env::var("MAXNOVA_ENABLE_PRIVATE_GRAMMAR_LAB").as_deref()==Ok("1"),"本机未明确启用独立 JGEN 实验许可");
        let p=PathBuf::from(std::env::var_os("MAXNOVA_PRIVATE_GRAMMAR_EXE").ok_or_else(||anyhow::anyhow!("未设置独立JGEN可执行文件"))?);
        let expected=std::env::var("MAXNOVA_PRIVATE_GRAMMAR_SHA256")?.to_ascii_lowercase();
        let p=p.canonicalize()?; let root=self.inner.repo_root.canonicalize()?;
        anyhow::ensure!(p.starts_with(&root)&&p.file_name().and_then(|n|n.to_str())==Some("maxnova-igpu-engine-r6-jgrammar-lab.exe")&&p.parent().and_then(|n|n.file_name()).and_then(|n|n.to_str())==Some("bin")&&p.parent().and_then(|n|n.parent()).and_then(|n|n.file_name()).and_then(|n|n.to_str())==Some("json-grammar-lab"),"JGEN exe必须属于授权候选的独立LAB目录");
        verify_grammar_artifact(&p,&expected)?;Ok(p)
    }
    pub fn native_grammar_ready(&self,expected:Option<u64>)->bool {
        let rt=self.inner.runtime.lock();rt.phase=="Ready"&&rt.cleanup_error.is_none()&&expected.is_none_or(|e|e==rt.epoch)&&rt.worker.as_ref().is_some_and(|w|w.grammar_lab_ready())
    }
    /// Local, explicit candidate-only continuous launch. No automatic route
    /// or generic profile may opt in. All current device latches remain HOLD.
    pub async fn start_private_continuous_service(&self,model:Option<String>,expected_profile:String,
        exe:PathBuf,exe_sha256:[u8;32],resident_slots:u32,pool_tokens:u32,offload:bool)->anyhow::Result<()>{
        self.start_private_continuous_service_on(model,expected_profile,self.engine_generation(),exe,exe_sha256,resident_slots,pool_tokens,offload).await
    }
    pub fn private_continuous_launch_allowed(&self,offload:bool)->anyhow::Result<()> {
        self.private_continuous_launch_options_allowed(offload,false)
    }
    pub fn private_continuous_launch_options_allowed(&self,offload:bool,packed_sampling:bool)->anyhow::Result<()> {
        self.require_native_workers()?;
        anyhow::ensure!(std::env::var("MAXNOVA_ENABLE_PRIVATE_CONTINUOUS_LAB").as_deref()==Ok("1"),
            "未明确授权独立连续批实验");
        anyhow::ensure!(crate::worker_igpu::continuous_real_hardware_qualified()&&
            (!offload||crate::worker_igpu::continuous_offload_real_hardware_qualified())&&
            (!packed_sampling||crate::worker_igpu::continuous_packed_sampling_real_hardware_qualified()),
            "连续批/物理KV挂起真实硬件资格未通过（HOLD）；保留原模型");Ok(())
    }
    pub async fn start_private_continuous_service_on(&self,model:Option<String>,expected_profile:String,expected_generation:u64,
        exe:PathBuf,exe_sha256:[u8;32],resident_slots:u32,pool_tokens:u32,offload:bool)->anyhow::Result<()>{
        self.start_private_continuous_service_options_on(model,expected_profile,expected_generation,exe,exe_sha256,resident_slots,pool_tokens,offload,false).await
    }
    pub async fn start_private_continuous_service_options_on(&self,model:Option<String>,expected_profile:String,expected_generation:u64,
        exe:PathBuf,exe_sha256:[u8;32],resident_slots:u32,pool_tokens:u32,offload:bool,packed_sampling:bool)->anyhow::Result<()>{
        self.private_continuous_launch_options_allowed(offload,packed_sampling)?;
        anyhow::ensure!(self.engine_generation()==expected_generation,"启动请求世代已过期");
        let exe=crate::worker_igpu::verify_continuous_exe(&exe,&self.inner.repo_root,exe_sha256)?;
        let next=PrivateContinuousStart{exe,launch:ContinuousLaunch{slots:resident_slots,pool_tokens,exe_sha256,offload,packed_sampling},expected_generation:Some(expected_generation)};
        let binding=self.bind_active_selection(expected_profile)?;let this=self.clone();
        tokio::spawn(async move{this.start_with_recovery_extended(Some("igpu".into()),model,false,false,Some(binding),Some(next)).await}).await?
    }
    pub async fn start_private_grammar_service(&self,mode:Option<String>,model:Option<String>)->anyhow::Result<()> {
        self.start_service_for_profile(mode,model,None,true).await
    }
    pub async fn start_service_for_profile(&self,mode:Option<String>,model:Option<String>,expected:Option<String>,grammar_lab:bool)->anyhow::Result<()> {
        let binding=self.bind_active_selection(expected.unwrap_or_else(||self.active_profile().id))?;
        self.start_bound_service(mode,model,binding,grammar_lab).await
    }
    pub async fn start_bound_service(&self,mode:Option<String>,model:Option<String>,binding:StartBinding,grammar_lab:bool)->anyhow::Result<()> {
        if grammar_lab{self.require_native_workers()?;self.private_grammar_executable()?;}
        let this=self.clone();tokio::spawn(async move{this.start_with_recovery_kind(mode,model,false,grammar_lab,Some(binding)).await}).await?
    }
    pub fn bind_active_selection(&self,id:String)->anyhow::Result<StartBinding>{let s=self.inner.store.lock();anyhow::ensure!(s.active_profile_id==id,"活动方案已改变；未启动旧选择");let p=s.active_profile();Ok(StartBinding{id,pair:(p.mode.clone(),p.model_path.clone()),exact_snapshot:None})}
    pub async fn reload_profile(&self,expected:String)->anyhow::Result<()> {
        anyhow::ensure!(self.worker().as_ref().and_then(|w|w.continuous_start()).is_none(),
            "独立连续批实验必须明确重启其私有配置，不自动变回普通模式");
        let this=self.clone();let lab=self.native_grammar_ready(None);let binding=self.bind_active_selection(expected)?;tokio::spawn(async move{this.start_with_recovery_kind(None,None,false,lab,Some(binding)).await}).await?
    }
    pub async fn start_service(&self, mode_override: Option<String>, model_override: Option<String>) -> anyhow::Result<()> {
        let this=self.clone();
        // A client disconnect must not drop a half-published transition.
        tokio::spawn(async move { this.start_with_recovery(mode_override,model_override,false).await }).await?
    }
    async fn start_with_recovery(&self, mode: Option<String>, model: Option<String>, persist: bool)->anyhow::Result<()> {
        self.start_with_recovery_kind(mode,model,persist,false,None).await
    }
    async fn start_with_recovery_kind(&self, mode: Option<String>, model: Option<String>, persist: bool,grammar_lab:bool,expected:Option<StartBinding>)->anyhow::Result<()> {
        self.start_with_recovery_extended(mode,model,persist,grammar_lab,expected,None).await
    }
    async fn start_with_recovery_extended(&self,mode:Option<String>,model:Option<String>,persist:bool,
        grammar_lab:bool,expected:Option<StartBinding>,continuous:Option<PrivateContinuousStart>)->anyhow::Result<()>{
        let (prior_epoch,prior,prior_lab,prior_continuous,prior_sidecars)={let rt=self.inner.runtime.lock();
            (rt.epoch,rt.profile.clone().filter(|_|rt.worker.as_ref().is_some_and(|w|w.alive())),
            rt.worker.as_ref().is_some_and(|w|w.grammar_lab_ready()),rt.worker.as_ref().and_then(|w|w.continuous_start()),
            match rt.worker.as_deref(){Some(ActiveWorker::Fusion(f))=>f.model_sidecar_lease(),_=>None})};
        let Err(err)=self.start_owned(mode,model,persist,None,grammar_lab,expected,continuous,None).await else{return Ok(())};
        if cleanup_unverified(&err) {return Err(err);}
        let Some(prior)=prior else{return Err(err)};
        let failed=prior_epoch.wrapping_add(1);
        if !{let rt=self.inner.runtime.lock();rt.epoch==failed && rt.phase=="Failed"} {return Err(err);}
        // Old hardware released before replacement; only a failed start that
        // still owns the epoch may restore the exact former profile/model.
        let recovery=self.start_owned(Some(prior.mode.clone()),Some(prior.model_path.clone()),false,Some((failed,prior)),prior_lab,None,prior_continuous,prior_sidecars).await;
        match recovery {
            Ok(())=>Err(anyhow::anyhow!("切换失败：{err}；已重新启动原模型")),
            Err(r)=>Err(anyhow::anyhow!("切换失败：{err}；恢复未完成：{r}")),
        }
    }
    async fn start_owned(&self, mode_override: Option<String>, model_override: Option<String>, save:bool, recovery:Option<(u64,Profile)>, grammar_lab:bool, expected_profile:Option<StartBinding>,continuous:Option<PrivateContinuousStart>,recovery_sidecars:Option<Arc<crate::model_sidecars::VerifiedSidecars>>) -> anyhow::Result<()> {
        self.require_native_workers()?;
        if let Some(c)=&continuous{
            anyhow::ensure!(!grammar_lab&&!save&&crate::worker_igpu::continuous_real_hardware_qualified()&&
                (!c.launch.offload||crate::worker_igpu::continuous_offload_real_hardware_qualified())&&
                (!c.launch.packed_sampling||crate::worker_igpu::continuous_packed_sampling_real_hardware_qualified()),
                "私有连续批HOLD或模式冲突；不修改当前服务");
            crate::worker_igpu::verify_continuous_exe(&c.exe,&self.inner.repo_root,c.launch.exe_sha256)?;
        }
        let _transition=self.inner.transition.try_lock().map_err(|_|anyhow::anyhow!("引擎状态切换中"))?;
        let abort=Arc::new(AtomicBool::new(false));
        let (observed,prev_phase) = {let mut rt=self.inner.runtime.lock();
            if let Some(failure)=&rt.cleanup_error{anyhow::bail!("原实例退出未核实，拒绝启动新引擎：{failure}");}
            if recovery.as_ref().is_some_and(|(e,_)|rt.epoch!=*e||rt.phase!="Failed"){anyhow::bail!("恢复已被新操作取代");}
            if continuous.as_ref().and_then(|c|c.expected_generation).is_some_and(|e|e!=rt.epoch){anyhow::bail!("连续批启动请求世代已过期");}
            if rt.phase=="Stopping" {anyhow::bail!("引擎正在停止");}
            let old=rt.phase; rt.phase="Validating";rt.startup=Some(abort.clone());(rt.epoch,old)};
        let prof=recovery.map(|(_,p)|p).unwrap_or_else(||self.active_profile());
        if expected_profile.as_ref().is_some_and(|e|!e.matches_profile(&prof)){let mut rt=self.inner.runtime.lock();if rt.epoch==observed{rt.phase=prev_phase;rt.startup=None;}anyhow::bail!("活动方案或所选模型/模式已切换，未启动旧选择");}
        let mode = mode_override.as_deref().unwrap_or(&prof.mode);
        let explicit_native=mode_override.as_deref()!=Some("auto");
        let model_path=model_override.unwrap_or_else(||prof.model_path.clone());
        let validation=(|| -> anyhow::Result<(String,Option<PathBuf>,String,String,Option<(Arc<NativeCacheLease>,&'static str)>)> {
            crate::models::validate_launch_model(Path::new(&model_path))?;
            // An unknown host reading is not fixable merely by destroying
            // a running worker; refuse before stopping a recoverable model.
            if crate::capacity_admission::sample_host_capacity().is_none() {
                anyhow::bail!("系统物理内存/提交容量无法核实；保留当前模型并拒绝启动");
            }
            let route_mode=exact_launch_mode(mode,&prof.mode,&prof.dual_gguf,&model_path)?;
            let installed_wire3_dir = if route_mode == "dual_gguf" {
                crate::dual_gguf_launch::locate_verified_installed_wire3(&self.inner.repo_root)
            } else {
                None
            };
            let dual_gguf_qualified = installed_wire3_dir.is_some() || crate::dual_gguf_launch::DUAL_REAL_HARDWARE_QUALIFIED;
            if route_mode=="dual_gguf" {
                if installed_wire3_dir.is_some() {
                    anyhow::ensure!(!grammar_lab&&(2048..=65536).contains(&prof.igpu_max_ctx),"双卡 Wire3 GGUF 仅支持 2048..=65536 上下文且不与 JGEN 混用；请调整上下文或切换纯核显");
                } else {
                    anyhow::ensure!(explicit_native,"双卡 ABI2 实验仅允许本机明确启动；网关不能隐式启动或降级");
                    anyhow::ensure!(crate::dual_gguf_launch::DUAL_REAL_HARDWARE_QUALIFIED,"双卡真实硬件资格未通过（HOLD）；原模型保持不变");
                    anyhow::ensure!(!grammar_lab&&prof.igpu_mtp_mode=="off"&&!prof.spec_decode&&!prof.disk_kv_cache&&prof.max_concurrency==1&&prof.cvec_path.is_empty()&&(2048..=65536).contains(&prof.igpu_max_ctx)&&(1..=2048).contains(&prof.igpu_prefill_chunk),"ABI2双卡仅独立单槽、禁草稿/图/磁盘缓存/CVEC、上下文<=64K、预填块<=2048；不自动改方案");
                }
            }
            let (eg,_,_,ts,_)=self.inner.telemetry.lock().latest();
            let now=std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs_f64();
            let fresh=eg.telemetry_ok && eg.present && !eg.uuid.is_empty() && (0.0..=8.0).contains(&(now-ts));
            let routed=crate::policy::plan_model_route(&route_mode,&model_path,fresh,eg.vram_free_mib.unwrap_or(0),dual_gguf_qualified,prof.egpu_vram_reserve_mib)
                .map_err(anyhow::Error::msg)?;
            if grammar_lab {
                anyhow::ensure!(routed=="igpu"&&model_path.to_ascii_lowercase().ends_with(".gguf")&&prof.igpu_mtp_mode=="off"&&!prof.disk_kv_cache&&prof.cvec_path.is_empty()&&prof.max_concurrency==1,"独立JGEN只支持纯GGUF、草稿关闭、磁盘KV关闭、无CVEC、单槽；不自动修改方案");
            }
            if let Some(c)=&continuous{
                let x=c.launch;
                anyhow::ensure!(routed=="igpu"&&model_path.to_ascii_lowercase().ends_with(".gguf")&&
                    !prof.disk_kv_cache&&prof.cvec_path.is_empty()&&matches!(prof.igpu_mtp_mode.as_str(),"off"|"mtp")&&
                    (!x.offload||prof.igpu_mtp_mode=="off")&&
                    (!x.packed_sampling||prof.igpu_mtp_mode=="off"||!prof.spec_decode)&&
                    (2..=16).contains(&x.slots)&&x.pool_tokens>=prof.igpu_max_ctx&&x.pool_tokens<=1_048_576&&
                    x.pool_tokens%256==0&&u64::from(x.pool_tokens)<=u64::from(prof.igpu_max_ctx)*u64::from(x.slots),
                    "私有连续批方案不支持当前设置；不自动改模型/精度、草稿或KV预算");
            }
            let (exe,tag)=match routed {
                "igpu" if continuous.is_some()=>(continuous.as_ref().map(|c|c.exe.clone()),String::new()),
                "igpu" if grammar_lab=>(Some(self.private_grammar_executable()?),String::new()),
                "igpu" => (self.fusion_executable(),String::new()),
                "exl3" => (resolve_exl3_exe(&self.inner.repo_root), "crucible_qwen4_exl3".into()),
                "egpu" => {let (e,t)=resolve_basalt_kernel(&self.inner.repo_root,&prof.egpu_engine_kernel,&prof.egpu_kv_format,prof.max_concurrency,false);(e,t.to_string())},
                "dual_gguf" => (installed_wire3_dir.clone(), if installed_wire3_dir.is_some() { "ov59_v6_wire3".into() } else { "ov59_v6_abi2".into() }),
                other => anyhow::bail!("此 Rust 构建没有已验证的执行路径: {other}"),
            };
            let exe=if routed=="dual_gguf"{exe}else{Some(exe.filter(|p|p.is_file()).ok_or_else(||anyhow::anyhow!("未找到所选模式的后端可执行文件: {routed}"))?)};
            if routed=="egpu" { crate::worker_basalt::validate_kernel_kv(&tag,&prof.egpu_kv_format)?; if !crate::worker_basalt::valid_uuid(&eg.uuid){anyhow::bail!("GPU UUID 无效");} }
            let cache=if continuous.is_some(){None}else{self.prepare_native_cache(&prof,routed,&tag)?};
            Ok((routed.into(),exe,tag,eg.uuid,cache))
        })();
        let (target_mode,exe,k_tag,uuid,native_cache)=match validation {
            Ok(v)=>v,Err(e)=>{let mut rt=self.inner.runtime.lock(); if rt.epoch==observed {rt.phase=prev_phase;rt.startup=None; *self.inner.loading_error.lock()=e.to_string();} return Err(e)}
        };
        // Expensive full model/runtime SHA reads take place on CPU blocking
        // lane before touching the old worker; stop cancels the verification.
        let dual_plan=if target_mode=="dual_gguf" && exe.is_none() {
            let root=self.inner.repo_root.clone();let model=PathBuf::from(&model_path);let id=uuid.clone();let a=abort.clone();
            match tokio::task::spawn_blocking(move||crate::dual_gguf_launch::DualLaunchPlan::prepare(&root,&model,&id,&a)).await.map_err(anyhow::Error::from).and_then(|r|r){
                Ok(plan)=>Some(plan),Err(e)=>{let mut rt=self.inner.runtime.lock();if rt.epoch==observed{rt.phase=prev_phase;rt.startup=None;*self.inner.loading_error.lock()=e.to_string();}return Err(e)}
            }
        }else{None};
        // Verify all selected model artifacts before releasing the old
        // worker. Recovery holds its prior exact binding Arc, never discovers
        // a new sibling/manifest instead of the former model. Fixture-only
        // Managers have an exact private CPU executable and tiny headers;
        // that explicit test route never starts/reads a real model.
        #[cfg(test)] let fixture=self.inner.fixture_exe.is_some()&&!self.inner.fixture_verify_sidecars.load(Ordering::Acquire);
        #[cfg(not(test))] let fixture=false;
        let fusion_sidecars=if target_mode=="igpu"&&!fixture{
            let model=PathBuf::from(&model_path);let a=abort.clone();
            let policy=crate::worker_igpu::fusion_sidecar_policy(&prof.igpu_mtp_mode,prof.spec_decode,grammar_lab,continuous.is_some());
            let previous=recovery_sidecars;
            let storage_root_opt = self.storage_root();
            match tokio::task::spawn_blocking(move||->anyhow::Result<Arc<crate::model_sidecars::VerifiedSidecars>>{
                if a.load(Ordering::Acquire){anyhow::bail!("sidecar validation cancelled");}
                if let Some(l)=previous {l.verify_unchanged(&model)?;crate::worker_igpu::check_bound_sidecar_policy(&l,&policy)?;Ok(l)}
                else{
                    let managed = storage_root_opt
                        .as_deref()
                        .map(|r| crate::model_sidecars::managed_manifest_path_for(r, &model))
                        .filter(|p| p.is_file());
                    Ok(Arc::new(crate::model_sidecars::verify(&model,managed.as_deref(),policy,Some(&a)).context("model sidecar binding preflight failed")?))
                }
            }).await.map_err(anyhow::Error::from).and_then(|r|r){
                Ok(plan)=>Some(plan),Err(e)=>{let mut rt=self.inner.runtime.lock();if rt.epoch==observed {rt.phase=prev_phase;rt.startup=None;*self.inner.loading_error.lock()=e.to_string();}return Err(e)}
            }
        }else{None};
        let model_declared_context=Some(model_context_ceiling(Path::new(&model_path))).filter(|n|*n>0);
        let (my_gen,old)={
            let mut rt=self.inner.runtime.lock();
            if rt.epoch!=observed {anyhow::bail!("启动已被取消");}
            if expected_profile.as_ref().is_some_and(|e|!e.matches_store(&self.inner.store.lock())){rt.phase=prev_phase;rt.startup=None;anyhow::bail!("活动方案或所选模型/模式已切换，未启动旧选择");}
            rt.epoch=rt.epoch.wrapping_add(1); rt.phase="Loading"; rt.startup=Some(abort.clone());
            for r in self.inner.requests.lock().values() {r.cancel();}
            rt.profile=None; rt.model_declared_context=None;
            self.inner.loading.store(true, Ordering::Release);
            *self.inner.loading_error.lock()=String::new();
            (rt.epoch,rt.worker.take())
        };
        let inner=self.inner.clone();
        let repo_root=inner.repo_root.clone(); let scan_dirs=inner.scan_dirs.clone();
        let mut running_profile=prof.clone(); running_profile.model_path=model_path.clone(); running_profile.mode=target_mode.clone();
        let persist_args = save.then(||(prof.id.clone(),if target_mode=="dual_gguf" {target_mode.clone()}else{mode.to_owned()},model_path.clone()));
        let fence=inner.clone();
        let res = tokio::task::spawn_blocking(move || -> anyhow::Result<ActiveWorker> {
            if let Some(old)=old {old.stop_checked()?;}
            let _drain=fence.io_epoch.write();
            if abort.load(Ordering::Acquire) {anyhow::bail!("启动已被取消");}
            // After the previous worker exits, revalidate the same held
            // directory identity and strict backend contents before spawn.
            if let Some((lease,backend))=&native_cache {lease.verify(backend)?;}
            let cache_path=native_cache.as_ref().map(|(lease,_)|lease.path().to_path_buf()).unwrap_or_default();
            // A fresh exact physical-host read AFTER releasing the previous
            // worker. This enforces only the OS reserve; it is not a complete
            // model allocation approval and does not replace device guards.
            let user_ram_reserve_bytes = u64::from(prof.ram_reserve_gb.max(2)) * 1_073_741_824u64;
            let host_reserve=if target_mode=="igpu"||target_mode=="exl3" {crate::model_budget::IGPU_HOST_RESERVE_BYTES.max(user_ram_reserve_bytes)}
                else if target_mode=="dual_gguf" {crate::model_budget::IGPU_HOST_RESERVE_BYTES.max(u64::from(prof.egpu_ram_reserve_mib.max(1024))*crate::model_budget::MIB).max(user_ram_reserve_bytes)} else {u64::from(prof.egpu_ram_reserve_mib.max(1024))*crate::model_budget::MIB.max(1)};
            // Global Windows commit and OS-visible physical bytes are distinct
            // limits. No simulated tier or process-relative pagefile estimate.
            let host=crate::capacity_admission::sample_host_capacity();
            if !crate::capacity_admission::host_launch_reserve(host,host_reserve) {
                anyhow::bail!("系统物理内存或提交余量不足/未知；拒绝启动（physical={:?}, commit={:?}, reserve={host_reserve}）",
                    host.map(|m|m.available_physical),host.and_then(|m|m.commit_available()));
            }
            if let Some(m)=host {
                let phys_gib = (m.available_physical as f64) / 1_073_741_824.0;
                let res_gib = (host_reserve.max(crate::capacity_admission::HOST_FLOOR) as f64) / 1_073_741_824.0;
                let commit_txt = match m.commit_available() {
                    Some(c) => format!("{:.1} GiB", (c as f64) / 1_073_741_824.0),
                    None => "未知".to_string(),
                };
                fence.logs.push(format!("[memory] 物理可用 {phys_gib:.1} GiB · 提交可用 {commit_txt} · 保护预留 {res_gib:.1} GiB"));
            }
            let model_pb=PathBuf::from(&model_path);
            if target_mode == "exl3" {
                let ram_gib = detect_system_ram_tier().total_gib;
                let auto_cache_mib = if prof.kv_disk_cache_mib == 0 {
                    0
                } else if ram_gib >= 96.0 {
                    prof.kv_disk_cache_mib.min(16384)
                } else if ram_gib >= 56.0 {
                    prof.kv_disk_cache_mib.min(8192)
                } else {
                    prof.kv_disk_cache_mib.min(2048)
                };
                let cfg = Exl3WorkerConfig {
                    exe: exe.context("missing EXL3 exe")?,
                    model_dir: model_pb,
                    repo_root: repo_root.clone(),
                    max_ctx: prof.igpu_max_ctx.clamp(4096, CTX_1M),
                    // Use Crucible `--prefill 0` auto (16384+3584) when profile keeps the stock 4096 default (#249/#258).
                    prefill_chunk: if prof.igpu_prefill_chunk == 4096 { 0 } else { prof.igpu_prefill_chunk },
                    draft_mode: prof.igpu_mtp_mode.clone(),
                    spec_decode: prof.spec_decode,
                    prompt_lookup: prof.igpu_prompt_lookup,
                    cache_mib: if prof.disk_kv_cache { auto_cache_mib } else { 0 },
                };
                let mut w = CrucibleExl3Worker::new(cfg);
                w.start_cancellable(Duration::from_secs(180), Some(&abort))?;
                Ok(ActiveWorker::Exl3(w))
            } else if target_mode=="dual_gguf" {
                if let Some(engines_dir)=exe {
                    let w=crate::dual_gguf_launch::InstalledWire3Worker::start(&engines_dir,model_pb,prof.igpu_max_ctx,prof.igpu_prefill_chunk,prof.egpu_vram_reserve_mib,&abort)?;
                    Ok(ActiveWorker::InstalledWire3(w))
                } else {
                    let plan=dual_plan.context("missing exact private dual plan")?;
                    let w=crate::dual_gguf_launch::StrictDualWorker::start(plan,model_pb,prof.igpu_max_ctx,prof.igpu_prefill_chunk,prof.egpu_vram_reserve_mib,&abort)?;
                    Ok(ActiveWorker::StrictDual(w))
                }
            } else if target_mode == "egpu" {
                let cfg = BasaltWorkerConfig {
                    exe:exe.context("missing Basalt exe")?,
                    model: model_pb,
                    profile_path: find_basalt_profile_path(&repo_root),
                    repo_root: repo_root.clone(),
                    kernel_tag: k_tag.to_string(),
                    max_ctx: prof.egpu_max_ctx,
                    kv_format: prof.egpu_kv_format.clone(),
                    kv_resident: prof.egpu_kv_resident,
                    vram_reserve_mib: prof.egpu_vram_reserve_mib,
                    ram_reserve_mib: prof.egpu_ram_reserve_mib.max(prof.ram_reserve_gb.saturating_mul(1024)),
                    conv_cache_mib: prof.egpu_conv_cache_mib,
                    conv_cache_disk_mib: prof.egpu_conv_cache_disk_mib,
                    conv_cache_dir: cache_path.clone(),
                    spec_decode: prof.spec_decode,
                    spec_win: if prof.spec_draft_len != 8 { prof.spec_draft_len } else { prof.egpu_spec_win },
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
                w.device_uuid=Some(uuid);
                if let Some((lease,backend))=&native_cache{w.attach_native_cache_lease(lease.clone(),backend)?;}
                w.start_cancellable(Duration::from_secs(180), Some(&abort))?;
                Ok(ActiveWorker::Basalt(w))
            } else {
                let cfg = FusionWorkerConfig {
                    exe:exe.context("missing Fusion exe")?,
                    model: model_pb,
                    repo_root: repo_root.clone(),
                    scan_dirs,
                    max_ctx: prof.igpu_max_ctx,
                    chunk: prof.igpu_prefill_chunk,
                    preferred_port: 8730,
                    v5_mode: prof.v5_mode.clone(),
                    draft_mode: prof.igpu_mtp_mode.clone(),
                    draft_controls:FusionDraftControls{spec_decode:prof.spec_decode,prompt_lookup:prof.igpu_prompt_lookup,draft_graph:prof.igpu_draft_graph},
                    parallel_slots: prof.max_concurrency,
                    kv_paged: true,
                    kvsnap_enabled: prof.disk_kv_cache&&prof.kv_disk_cache_mib>0,
                    kvsnap_quota_mib:prof.kv_disk_cache_mib,
                    kvsnap_dir: cache_path.to_string_lossy().into_owned(),
                    cvec_path: prof.cvec_path.clone(),
                    cvec_mode: prof.cvec_mode.clone(),
                    cvec_scale: prof.cvec_scale,
                    cvec_layers: prof.cvec_layers.clone(),
                };
                let mut w = MaxNovaFusionWorker::new(cfg).with_kv_quant(&prof.igpu_kv_quant);
                if let Some(binding)=fusion_sidecars{w.attach_verified_sidecars(binding)?;}
                if let Some((lease,backend))=&native_cache{w.attach_native_cache_lease(lease.clone(),backend)?;}
                if let Some(c)=continuous{
                    w.start_continuous_batch_options_lab(true,c.launch.slots,c.launch.pool_tokens,c.launch.exe_sha256,c.launch.offload,c.launch.packed_sampling,Duration::from_secs(180),Some(&abort))?;
                }else if grammar_lab {
                    let hash=std::env::var("MAXNOVA_PRIVATE_GRAMMAR_SHA256")?.to_ascii_lowercase();
                    let _exe_lease=verify_grammar_artifact(&w.exe,&hash)?;
                    w.start_grammar_lab(true,Duration::from_secs(180),Some(&abort))?;
                }else{
                    #[cfg(test)] {if let Some(exe)=&fence.fixture_exe{w.start_cpu_fixture(exe,Duration::from_secs(180),Some(&abort))?;}else{w.start(Duration::from_secs(180),Some(&abort))?;}}
                    #[cfg(not(test))] {w.start(Duration::from_secs(180),Some(&abort))?;}
                }
                Ok(ActiveWorker::Fusion(w))
            }
        })
        .await;

        // A blocking launch JoinError may occur after an owned process was
        // created or an old process was taken. It is not proof of cleanup.
        let result=res.map_err(|e|anyhow::Error::new(crate::job::CleanupUnverified(
            format!("启动线程异常，无法核实自有Job已清理：{e}")))).and_then(|x|x).and_then(|mut w|{
            if let ActiveWorker::Basalt(worker)=&mut w {
                worker.summary_sink = Some(inner.last_basalt_dual_gpu.clone());
                *inner.last_basalt_dual_gpu.lock() = Some(worker.dual_gpu_telemetry());
                let (sample,_,_,ts,_)=inner.telemetry.lock().latest();
                let elapsed=crate::telemetry::unix_ts_sec()-ts;
                if !sample.telemetry_ok || !(0.0..=8.).contains(&elapsed) || Some(&sample.uuid)!=worker.device_uuid.as_ref() || sample.vram_free_mib.is_none_or(|v|v<1024) {
                    worker.stop_checked()?;anyhow::bail!("启动后未确认同一 NVIDIA 设备或可用显存低于 1024 MiB，已回收本实例");
                }
            }
            Ok(w)
        });
        // Recheck the exact saved selection all the way through publication.
        // The store lock protects profile ID + model/mode, but unrelated saves
        // remain independent. If changed while the loader ran, discard only
        // the newly-owned worker; never overwrite or reactivate the old choice.
        let mut stale_result = None;
        let mut persist_check = None;
        {
            let mut rt=inner.runtime.lock();
            if rt.epoch!=my_gen {drop(rt);
                let cleaned=match result{Ok(w)=>w.stop_checked(),Err(e) if cleanup_unverified(&e)=>Err(e),_=>Ok(())};
                if let Err(e)=cleaned{let mut state=inner.runtime.lock();state.cleanup_error=Some(e.to_string());return Err(e);}
                anyhow::bail!("启动已被取消");
            }
            let store=inner.store.lock();
            let changed=expected_profile.as_ref().is_some_and(|e|!e.matches_store(&store));
            rt.startup=None;inner.loading.store(false,Ordering::Release);
            if changed {
                // Do not advertise Ready while privately cleaning the stale
                // new worker. Leave Stopped after confirmed cleanup, so the
                // generic failure recovery cannot implicitly reload another model.
                rt.phase="Stopping";
                stale_result = Some(result);
            }else{
                match result {
                    Ok(w)=>{
                        let m=w.mode().to_string();*inner.active_mode.lock()=m.clone();
                        let limit=match &w {ActiveWorker::Fusion(f)=>f.parallel_slots as usize,_=>1};
                        // Private LAB owns its verified scheduler; do not take ordinary permits twice.
                        if w.continuous_scheduler().is_none(){inner.scheduler.set_max_concurrency(limit);}
                        let published = Arc::new(w);
                        rt.worker=Some(published);rt.profile=Some(running_profile);rt.model_declared_context=model_declared_context;rt.phase="Ready";
                        *inner.last_timings.lock()=None;inner.telemetry.lock().touch_activity();inner.logs.push(format!("[MaxNova] 引擎就绪 (mode={m})"));
                        persist_check = Some(persist_args);
                    }
                    Err(e)=>{if cleanup_unverified(&e){rt.cleanup_error=Some(e.to_string());}rt.phase="Failed";*inner.loading_error.lock()=e.to_string();inner.logs.push(format!("[MaxNova] 启动失败: {e}"));return Err(e)}
                }
            }
        }
        if let Some(args) = persist_check {
            if let Some((id,selection,path)) = args {
                if let Err(e)=self.persist_selection(&id,&selection,&path,expected_profile.as_ref()){
                    let msg=format!("保存新选择失败，正在回滚 Ready 状态：{e}");
                    let rollback_worker={
                        let mut rt=inner.runtime.lock();
                        if rt.epoch==my_gen {
                            rt.phase="Stopping";rt.profile=None;rt.model_declared_context=None;
                            rt.worker.take()
                        }else{None}
                    };
                    let cleanup=if let Some(rw)=rollback_worker{
                        tokio::task::spawn_blocking(move||rw.stop_checked())
                            .await.map_err(|je|anyhow::Error::new(crate::job::CleanupUnverified(format!("save-error rollback join failed: {je}"))))
                            .and_then(|r|r)
                    }else{Ok(())};
                    let mut rt=inner.runtime.lock();
                    if let Err(ce)=cleanup{
                        rt.cleanup_error=Some(ce.to_string());
                        if rt.epoch==my_gen {rt.phase="Failed";}
                        *inner.loading_error.lock()=format!("{msg}; 回滚清理未核实: {ce}");
                        return Err(ce);
                    }
                    if rt.epoch==my_gen {
                        rt.phase="Failed";
                        *inner.active_mode.lock()=self.active_profile().mode;
                    }
                    *inner.loading_error.lock()=msg.clone();
                    inner.logs.push(format!("[MaxNova] {msg}"));
                    return Err(anyhow::anyhow!("引擎已切换，但保存失败：{e}"));
                }
            }
            return Ok(());
        }
        let result = stale_result.expect("changed branch populates stale_result");
        let cleanup=tokio::task::spawn_blocking(move||->anyhow::Result<()>{match result{Ok(w)=>w.stop_checked(),Err(e) if cleanup_unverified(&e)=>Err(e),_=>Ok(())}})
            .await.map_err(|e|anyhow::Error::new(crate::job::CleanupUnverified(format!("stale new worker cleanup task failed: {e}")))).and_then(|r|r);
        let mut rt=inner.runtime.lock();if let Err(e)=cleanup{rt.cleanup_error=Some(e.to_string());if rt.epoch==my_gen{rt.phase="Failed";}*inner.loading_error.lock()=e.to_string();return Err(e)}
        if rt.epoch==my_gen {rt.phase="Stopped";}
        anyhow::bail!("加载期间活动方案或所选模型/模式改变；旧请求未发布，已核实清理本次新进程")
    }

    pub async fn stop_service(&self){let _=self.try_stop_service().await;}
    pub async fn try_stop_service(&self)->anyhow::Result<()>{
        self.stop_guarded(Some(self.engine_generation()),false,None).await?;
        if crate::telemetry::driver_probe_cleanup_unverified(){return Err(anyhow::Error::new(crate::job::CleanupUnverified(format!("自有硬件读取进程退出未核实：{}",crate::telemetry::driver_probe_cleanup_detail().unwrap_or_default()))));}
        if crate::worker_igpu::model_cleanup_unverified(){return Err(anyhow::Error::new(crate::job::CleanupUnverified("model-bound worker cleanup unverified; retained read-only leases".into())));}
        Ok(())
    }
    async fn stop_guarded(&self, expected:Option<u64>, idle_only:bool, fault:Option<&'static str>)->anyhow::Result<()> {
        let mgr=self.clone();
        tokio::spawn(async move{
            let _serial=mgr.inner.stop_gate.lock().await;
            let (epoch,old)={let mut rt=mgr.inner.runtime.lock();
                if let Some(error)=&rt.cleanup_error{
                    if rt.worker.is_none() && rt.startup.is_none(){anyhow::bail!("先前退出未核实，不能把重复停止当作成功：{error}");}
                    // Still attempt checked cleanup of a currently held own
                    // worker; never clear the prior uncertainty automatically.
                }
                if expected.is_some_and(|e|e!=rt.epoch) {
                    if rt.phase=="Stopped" {return Ok(());}
                    anyhow::bail!("停止请求已过期，未操作新一代引擎");
                }
                if idle_only && (!mgr.inner.requests.lock().is_empty() || rt.phase!="Ready"){return Ok(());}
                if rt.phase=="Stopped" && rt.worker.is_none() && rt.startup.is_none(){return Ok(());}
                if let Some(reason)=fault {*mgr.inner.loading_error.lock()=reason.into();mgr.inner.logs.push(format!("[MaxNova] {reason}；只停止本实例"));}
                rt.epoch=rt.epoch.wrapping_add(1);rt.phase="Stopping";rt.profile=None;rt.model_declared_context=None;
                if let Some(abort)=rt.startup.take(){abort.store(true,Ordering::Release);}
                for r in mgr.inner.requests.lock().values(){r.cancel();}
                mgr.inner.loading.store(false,Ordering::Release);(rt.epoch,rt.worker.take())
            };
            let owner=mgr.inner.clone();
            let cleanup=tokio::task::spawn_blocking(move||->anyhow::Result<()>{
                if let Some(w)=old {w.stop_checked()?;}let _drained=owner.io_epoch.write();Ok(())
            }).await.map_err(anyhow::Error::from).and_then(|r|r);
            let _op=mgr.inner.transition.lock().await;
            let mut rt=mgr.inner.runtime.lock();
            let cleanup=cleanup.and_then(|_|rt.cleanup_error.as_ref().map_or(Ok(()),|e|Err(anyhow::anyhow!(e.clone()))));
            if rt.epoch==epoch {rt.phase=if cleanup.is_ok() && fault.is_none(){"Stopped"}else{"Failed"};}
            if cleanup.is_ok(){
                *mgr.inner.active_mode.lock()=mgr.active_profile().mode;
                *mgr.inner.last_timings.lock()=None;
                *mgr.inner.cap_files.lock()=None;
            }
            if let Err(e)=&cleanup{rt.cleanup_error=Some(e.to_string());let msg=format!("未能核实本实例全部退出：{e}");*mgr.inner.loading_error.lock()=msg.clone();mgr.inner.logs.push(msg);}
            cleanup
        }).await?
    }

    /// Only known registered paths and an explicit active profile ID may
    /// update the two selection fields. Everything else is copied from the
    /// *current* store under its lock, not a stale frontend profile object.
    pub fn save_model_selection_for(&self,expected:&str,mode:&str,path:&str)->Result<ModelSelectionReceipt,ModelSelectionError>{
        self.require_native_workers().map_err(|e|ModelSelectionError::Unavailable(e.to_string()))?;
        if expected.is_empty()||expected.len()>128||expected.trim()!=expected||!matches!(mode,"igpu"|"egpu"|"auto"|"dual"|"dual_gguf"|"exl3")||path.is_empty()||path.len()>4096||path.trim()!=path||!Path::new(path).is_absolute(){return Err(ModelSelectionError::Invalid("explicit active profile, valid mode and absolute registered model path required".into()));}
        if self.active_profile().id!=expected{return Err(ModelSelectionError::Conflict("活动方案已改变；未保存模型选择".into()));}
        let models=self.scan_models();let mut matches=models.iter().filter(|m|m.loadable&&m.path==path);
        let Some(model)=matches.next() else{return Err(ModelSelectionError::Invalid("模型不在当前可加载注册清单中；未保存".into()));};
        if matches.next().is_some(){return Err(ModelSelectionError::Invalid("模型身份不唯一；未保存".into()));}
        crate::models::validate_launch_model(Path::new(&model.path)).map_err(|e|ModelSelectionError::Invalid(e.to_string()))?;
        let mut current=self.inner.store.lock();if current.active_profile_id!=expected{return Err(ModelSelectionError::Conflict("活动方案已改变；未保存模型选择".into()));}
        let mut next=current.clone();let ap=next.active_profile_mut();
        let route=exact_launch_mode(mode,&ap.mode,&ap.dual_gguf,&model.path).map_err(|e|ModelSelectionError::Invalid(e.to_string()))?;
        let wire3_qualified = crate::dual_gguf_launch::locate_verified_installed_wire3(&self.inner.repo_root).is_some()
            || crate::dual_gguf_launch::DUAL_REAL_HARDWARE_QUALIFIED;
        if route=="dual_gguf"&&(!matches!(mode,"dual"|"dual_gguf")||!wire3_qualified){return Err(ModelSelectionError::Unavailable("双卡资格未通过或未明确选择双卡；未保存，不会降级".into()));}
        // Only test format/mode compatibility here. Device availability is
        // NOT fabricated: real launch repeats the live hardware gate later.
        crate::policy::plan_model_route(&route,&model.path,true,u32::MAX,wire3_qualified,ap.egpu_vram_reserve_mib).map_err(ModelSelectionError::Invalid)?;
        // BB-BLK-02: Persist normalized route (e.g. `"exl3"` when user sends `"igpu"` for an EXL3 directory)
        // so configured_mode matches running_mode cleanly on `/api/load`.
        ap.mode=route;ap.model_path=model.path.clone();let receipt=ModelSelectionReceipt{target_profile_id:ap.id.clone(),configured_mode:ap.mode.clone(),configured_model_path:ap.model_path.clone()};
        self.save_config(&next).map_err(ModelSelectionError::Save)?;*current=next;Ok(receipt)
    }
    pub async fn start_saved_model_selection(&self,receipt:ModelSelectionReceipt)->anyhow::Result<()> {
        self.require_native_workers()?;
        let binding=StartBinding{id:receipt.target_profile_id,pair:(receipt.configured_mode.clone(),receipt.configured_model_path.clone()),exact_snapshot:None};
        {let current=self.inner.store.lock();anyhow::ensure!(binding.matches_store(&current),"活动方案或模型选择已改变；未启动旧选择");}
        let mgr=self.clone();let path=receipt.configured_model_path.clone();
        tokio::task::spawn_blocking(move||->anyhow::Result<()>{anyhow::ensure!(mgr.scan_models().iter().any(|m|m.loadable&&m.path==path),"模型已不在可加载注册清单，未启动旧选择");crate::models::validate_launch_model(Path::new(&path))}).await??;
        let this=self.clone();tokio::spawn(async move{this.start_with_recovery_kind(Some(receipt.configured_mode),Some(receipt.configured_model_path),false,false,Some(binding)).await}).await?
    }

    fn persist_selection(&self, target_id:&str, mode: &str, path: &str,binding:Option<&StartBinding>) -> anyhow::Result<()> {
        let mut current=self.inner.store.lock(); let mut next=current.clone();
        anyhow::ensure!(next.active_profile_id==target_id&&binding.is_none_or(|b|b.matches_store(&next)),"活动方案或模型选择已变，未覆盖新选择");
        let normalized=match mode.trim().to_ascii_lowercase().as_str(){"igpu"|"amd"=>"igpu","egpu"|"nvidia"|"dual"=>"egpu","auto"=>"auto","dual_gguf"=>"dual_gguf","exl3"=>"exl3",_=>anyhow::bail!("无法保存未知运行模式")};
        let ap=next.active_profile_mut();ap.mode=normalized.into();ap.model_path=path.into();
        self.save_config(&next)?; *current=next; Ok(())
    }

    pub async fn switch_mode(&self, mode:&str) -> anyhow::Result<()> {
        let p=self.active_profile();let binding=StartBinding{id:p.id,pair:(p.mode,p.model_path.clone()),exact_snapshot:None};let mode=mode.to_owned();let this=self.clone();
        tokio::spawn(async move{this.start_with_recovery_kind(Some(mode),Some(p.model_path),true,false,Some(binding)).await}).await?
    }
    pub async fn load_model(&self, path:&str, mode:Option<&str>) -> anyhow::Result<()> {
        let this=self.clone(); let mode=mode.unwrap_or("auto").to_owned(); let path=path.to_owned();let binding=self.bind_active_selection(self.active_profile().id)?;
        tokio::spawn(async move {this.start_with_recovery_kind(Some(mode),Some(path),true,false,Some(binding)).await}).await?
    }

    pub fn cancel_request(&self, id:&str) -> bool {
        let all=self.inner.requests.lock();
        if let Some(item)=all.get(id) {item.cancel();true} else {false}
    }
    pub fn cancel_active(&self) -> bool {
        let all=self.inner.requests.lock();
        if all.len()==1 {all.values().next().unwrap().cancel();true} else {false}
    }

    pub fn private_continuous_ready(&self,generation:u64)->bool{
        let rt=self.inner.runtime.lock();rt.epoch==generation&&rt.phase=="Ready"&&rt.cleanup_error.is_none()&&
            rt.worker.as_ref().is_some_and(|w|w.continuous_caps().is_some()&&w.continuous_scheduler().is_some())
    }
    pub fn private_continuous_status(&self)->Value{
        let rt=self.inner.runtime.lock();
        let worker=rt.worker.as_ref().filter(|_|rt.phase=="Ready"&&rt.cleanup_error.is_none());
        let cap=worker.and_then(|w|w.continuous_caps());
        let scheduler=worker.and_then(|w|w.continuous_scheduler()).map(|q|q.status());
        let requests=self.inner.requests.lock().values().filter(|r|r.generation==rt.epoch&&r.continuous.is_some()).map(|r|r.observed()).collect::<Vec<_>>();
        json!({"generation":rt.epoch,"ready":cap.is_some()&&scheduler.is_some(),"running_profile_id":rt.profile.as_ref().map(|p|p.id.as_str()),
            "hardware_qualified":crate::worker_igpu::continuous_real_hardware_qualified(),"offload_hardware_qualified":crate::worker_igpu::continuous_offload_real_hardware_qualified(),
            "native_resident_slots":cap.map(|c|c.resident_slots()),"kernel_segments":cap.map(|c|c.kernel_segments()),
            "physical_offload":cap.map(|c|c.offload()),"packed_sampling_launch_enabled":cap.map(|c|c.packed_sampling()),
            "packed_sampling_hardware_qualified":crate::worker_igpu::continuous_packed_sampling_real_hardware_qualified(),"packed_runtime_usage_verified":false,"offloaded_requests":worker.map(|w|w.offloaded_count()).unwrap_or(0),
            "queue":scheduler,"requests":requests,"recent_terminal_receipts":self.inner.continuous_receipts.lock().clone(),"source":"owned_native_batchinfo_and_request_phase_readback"})
    }
    pub fn cancel_private_continuous_request(&self,expected_generation:u64,id:&str)->anyhow::Result<BatchPhase>{
        self.require_native_workers()?;
        let rt=self.inner.runtime.lock();
        anyhow::ensure!(rt.epoch==expected_generation&&rt.phase=="Ready"&&rt.cleanup_error.is_none()&&rt.worker.as_ref().is_some_and(|w|w.continuous_caps().is_some()),"连续请求世代已变或工作器未就绪");
        let all=self.inner.requests.lock();let item=all.get(id).filter(|v|v.generation==expected_generation)
            .ok_or_else(||anyhow::anyhow!("请求不存在或已结束"))?;
        let c=item.continuous.as_ref().ok_or_else(||anyhow::anyhow!("普通生成请求不支持此控制"))?;
        item.cancel();Ok(c.phase()) // Not cancellation confirmation: wait for D.
    }
    pub fn pause_private_continuous_request(&self,expected_generation:u64,id:&str,spill:bool)->anyhow::Result<BatchPhase>{
        self.require_native_workers()?;
        let rt=self.inner.runtime.lock();
        anyhow::ensure!(rt.epoch==expected_generation&&rt.phase=="Ready"&&rt.cleanup_error.is_none(),"连续请求世代已变");
        let caps=rt.worker.as_ref().and_then(|w|w.continuous_caps()).ok_or_else(||anyhow::anyhow!("无独立连续批工作器"))?;
        anyhow::ensure!(matches!(rt.worker.as_deref(),Some(ActiveWorker::Fusion(f)) if f.draft_mode=="off"||!f.draft_controls.spec_decode),"当前MTP连续解码尚不支持暂停；不伪造checkpoint");
        anyhow::ensure!(!spill||caps.offload(),"当前运行工作器未批准物理KV offload");
        let all=self.inner.requests.lock();let item=all.get(id).filter(|v|v.generation==expected_generation)
            .ok_or_else(||anyhow::anyhow!("请求不存在或已结束"))?;
        let c=item.continuous.as_ref().ok_or_else(||anyhow::anyhow!("普通生成请求不支持此控制"))?;
        anyhow::ensure!(!item.token.is_cancelled(),"请求已取消");
        if spill{c.spill_pause();}else{c.pause();}
        Ok(c.phase()) // Desired action is not a native acknowledgement.
    }
    pub fn resume_private_continuous_request(&self,expected_generation:u64,id:&str)->anyhow::Result<BatchPhase>{
        self.require_native_workers()?;
        let rt=self.inner.runtime.lock();
        anyhow::ensure!(rt.epoch==expected_generation&&rt.phase=="Ready"&&rt.cleanup_error.is_none(),"连续请求世代已变");
        let all=self.inner.requests.lock();let item=all.get(id).filter(|v|v.generation==expected_generation)
            .ok_or_else(||anyhow::anyhow!("请求不存在或已结束"))?;
        let c=item.continuous.as_ref().ok_or_else(||anyhow::anyhow!("普通生成请求不支持此控制"))?;
        anyhow::ensure!(!item.token.is_cancelled(),"请求已取消");c.resume();Ok(c.phase())
    }
    pub fn generate_private_continuous_stream(&self,req:GenRequest,expected_generation:u64,priority:i8)->mpsc::Receiver<GenEvent>{
        self.generate_stream_kind(req,expected_generation,priority,true)
    }

    /// Execute an async streaming generation request returning a `mpsc::Receiver<GenEvent>`.
    pub fn generate_stream(&self, req: GenRequest) -> mpsc::Receiver<GenEvent> {
        self.generate_stream_on(req,self.engine_generation())
    }
    pub fn generate_stream_on(&self, req:GenRequest, expected_generation:u64)->mpsc::Receiver<GenEvent> {
        self.generate_stream_on_with_priority(req,expected_generation,0)
    }
    pub fn generate_stream_on_with_priority(&self,req:GenRequest,expected_generation:u64,priority:i8)->mpsc::Receiver<GenEvent>{
        self.generate_stream_kind(req,expected_generation,priority,false)
    }
    fn generate_stream_kind(&self,req:GenRequest,expected_generation:u64,priority:i8,continuous:bool)->mpsc::Receiver<GenEvent>{
        let (tx,rx)=mpsc::channel(256);
        if let Err(e)=self.require_native_workers(){let _=tx.try_send(GenEvent::Error{message:e.to_string()});return rx;}
        if req.native_json_stream&&req.native_json.is_none(){let _=tx.try_send(GenEvent::Error{message:"native JSON stream requires token constraint".into()});return rx;}
        if let Some(ref c)=req.native_json {
            if req.max_tokens==0||req.max_tokens>4096||req.prompt_ids.len()>131072||req.enable_thinking||!req.mrope_grids.is_empty()||!req.vimg_frames.is_empty(){let _=tx.try_send(GenEvent::Error{message:"JGEN实验请求上下文/模式/输出预算不支持".into()});return rx;}
            if let Err(e)=c.validate(){let _=tx.try_send(GenEvent::Error{message:e.to_string()});return rx;}
        }
        let accepted_t=Instant::now();
        let rid=req.request_id.clone().unwrap_or_else(||format!("chatcmpl-{}",uuid::Uuid::new_v4().simple()));
        let cancel=RequestCancelHandle::new();
        let control=continuous.then(||Arc::new(BatchRequestControl::default()));
        if let Some(c)=&control {if let Err(e)=c.claim_queue(){let _=tx.try_send(GenEvent::Error{message:e});return rx;}}
        let worker={let rt=self.inner.runtime.lock();
            let mut all=self.inner.requests.lock();
            if rid.is_empty() || rid.len()>256 || all.contains_key(&rid) || all.len()>=72 || rt.epoch!=expected_generation || rt.worker.is_none() || rt.cleanup_error.is_some() || rt.phase!="Ready" {
                let _=tx.try_send(GenEvent::Error{message:"请求 ID 无效/重复、队列已满、引擎未就绪或模型已切换".into()}); return rx;
            }
            let w=rt.worker.as_ref().unwrap();
            if continuous!=w.continuous_caps().is_some()||
               (continuous&&(req.native_json.is_some()||!req.mrope_grids.is_empty()||!req.vimg_frames.is_empty())){
                let _=tx.try_send(GenEvent::Error{message:"连续LAB与普通/语法/视觉请求不可混用".into()});return rx;
            }
            if let ActiveWorker::StrictDual(d)=w.as_ref(){if let Err(e)=crate::dual_gguf_launch::validate_request(&req,d.max_ctx){let _=tx.try_send(GenEvent::Error{message:e.to_string()});return rx;}}
            if let ActiveWorker::InstalledWire3(d)=w.as_ref(){if let Err(e)=crate::dual_gguf_launch::validate_request(&req,d.max_ctx){let _=tx.try_send(GenEvent::Error{message:e.to_string()});return rx;}}
            if req.native_json.is_some()!=w.grammar_lab_ready() {let _=tx.try_send(GenEvent::Error{message:"本次请求与实际JGEN/普通引擎类型不一致，拒绝回退".into()});return rx;}
            all.insert(rid.clone(),Inflight {token:cancel.clone(),generation:expected_generation,continuous:control.clone(),state:ActiveRequestState {request_id:rid.clone(),phase:"queued".into(),..Default::default()}});
            w.clone()
        };
        let lease=RequestLease {inner:self.inner.clone(),rid:rid.clone(),token:cancel.clone()};
        let mgr=self.clone();
        tokio::spawn(async move {
            let _lease=lease;
            let skey=compute_session_key(req.session_id.as_deref().unwrap_or(""), "");
            mgr.inner.telemetry.lock().touch_activity();
            let mut closed=Box::pin(tx.closed());
            let scheduler=worker.continuous_scheduler().unwrap_or_else(||mgr.inner.scheduler.clone());
            let admission_worker=worker.clone();
            let acquire=scheduler.acquire_with_native_offload(rid.clone(),skey,Some(cancel.raw()),priority,move||admission_worker.offloaded_count()>0);
            tokio::pin!(acquire);
            let ticket = match tokio::select! {r=&mut acquire=>r, _=&mut closed=>{cancel.cancel(); let _=acquire.await; return;}} {
                Ok(t)=>t, Err(e)=>{let _=tx.send(GenEvent::Error{message:e.to_string()}).await;return;}
            };
            if cancel.is_cancelled() || mgr.engine_generation()!=expected_generation { ticket.mark_cancelled(); let _=tx.send(GenEvent::Error{message:"请求已取消或模型已切换".into()}).await;return; }
            let start_t = Instant::now();
            let prompt_len = req.prompt_ids.len() as u64;
            {
                let mut all=mgr.inner.requests.lock();
                let ar=&mut all.get_mut(&rid).unwrap().state;
                *ar = ActiveRequestState {
                    active: true,
                    request_id: rid.clone(),
                    phase: "prefill".into(),
                    prompt_tokens: prompt_len,
                    prefill_total: prompt_len,
                    context_used: prompt_len,
                    ..Default::default()
                };
            }

            let inner = mgr.inner.clone();
            let tx_c = tx.clone();
            let cancel_flag = cancel.raw();
            let req_c = req;
            let sample_record=json!({"temperature":req_c.temperature,"top_p":req_c.top_p,"top_k":req_c.top_k});
            let rid_w=rid.clone();
            let observed_control=control.clone();
            let mut run = tokio::task::spawn_blocking(move || {
                let _gate=inner.io_epoch.read();
                if cancel_flag.load(Ordering::Acquire) || inner.runtime.lock().epoch != expected_generation {anyhow::bail!("stale engine generation");}
                let worker=worker.as_ref();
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
                let mut last_state_sync = start_t;
                let mut first_raw_token_at=None;
                let mut first_valid_delta_at=None;
                match worker {
                    ActiveWorker::InstalledWire3(dw)=>{
                        let result=dw.generate(&req_c,&cancel_flag,|token_id|{
                            if emitted==0 {if !emit(&tx_c,GenEvent::Prefill{total:prompt_len,cached:Some(0)},&cancel_flag){anyhow::bail!("wire3 dual output cancelled");}}
                            if token_id>=0{first_raw_token_at.get_or_insert_with(Instant::now);}
                            emitted+=1;
                            let now = Instant::now();
                            if emitted == 1 || emitted % 8 == 0 || now.duration_since(last_state_sync) >= Duration::from_millis(100) {
                                last_state_sync = now;
                                let mut live_tg = 0.0f64;
                                {
                                    let mut all=inner.requests.lock();
                                    let ar=&mut all.get_mut(&rid_w).unwrap().state;
                                    ar.prefill_total=prompt_len;
                                    ar.prefill_read=0;
                                    if ar.phase != "decode" { ar.phase.clear(); ar.phase.push_str("decode"); }
                                    ar.emitted_tokens=emitted;
                                    ar.context_used=prompt_len+emitted;
                                    ar.elapsed_ms=now.duration_since(start_t).as_secs_f64()*1000.;
                                    if let Some(ft) = first_raw_token_at {
                                        if ar.ttft_ms.is_none() {
                                            ar.ttft_ms = Some((ft.duration_since(start_t).as_secs_f64() * 100000.0).round() / 100.0);
                                        }
                                        let dec_s = now.duration_since(ft).as_secs_f64();
                                        if emitted > 1 && dec_s > 1e-3 {
                                            live_tg = ((emitted - 1) as f64) / dec_s;
                                            ar.live_tg_tok_s = live_tg;
                                        }
                                    }
                                }
                                if live_tg > 0.0 && live_tg.is_finite() {
                                    let mut tot = inner.totals.lock();
                                    if live_tg > tot.peak_tg_tok_s { tot.peak_tg_tok_s = live_tg; }
                                }
                            }
                            anyhow::ensure!(emit(&tx_c,GenEvent::TokenId{token_id,logprob:0.},&cancel_flag),"wire3 dual output cancelled");Ok(())
                        })?;
                        let r=result.receipt;let finish=result.finish;
                        inner.logs.push(format!("[dual-wire3] terminal proof calls={} pos={} vram_free={}",result.proof.forward_calls,result.proof.pos,result.proof.free_bytes));
                        anyhow::ensure!(u64::from(r.generated)==emitted,"wire3 dual delivery token mismatch");
                        let timings=Timings::compute(r.prefill_ms,0.,r.decode_ms,prompt_len,0,emitted,0,0,0,"ov59_wire3_dual_greedy","none",finish).with_request_observation(accepted_t,start_t,first_raw_token_at,None);
                        Ok((mode,model_name,timings,finish.into()))
                    }
                    ActiveWorker::StrictDual(dw)=>{
                        let result=dw.generate(&req_c,&cancel_flag,|token_id|{
                            if emitted==0 {if !emit(&tx_c,GenEvent::Prefill{total:prompt_len,cached:Some(0)},&cancel_flag){anyhow::bail!("native dual output cancelled");}}
                            if token_id>=0{first_raw_token_at.get_or_insert_with(Instant::now);}
                            emitted+=1;
                            let now = Instant::now();
                            if emitted == 1 || emitted % 8 == 0 || now.duration_since(last_state_sync) >= Duration::from_millis(100) {
                                last_state_sync = now;
                                let mut live_tg = 0.0f64;
                                {
                                    let mut all=inner.requests.lock();
                                    let ar=&mut all.get_mut(&rid_w).unwrap().state;
                                    ar.prefill_total=prompt_len;
                                    ar.prefill_read=0;
                                    if ar.phase != "decode" { ar.phase.clear(); ar.phase.push_str("decode"); }
                                    ar.emitted_tokens=emitted;
                                    ar.context_used=prompt_len+emitted;
                                    ar.elapsed_ms=now.duration_since(start_t).as_secs_f64()*1000.;
                                    if let Some(ft) = first_raw_token_at {
                                        if ar.ttft_ms.is_none() {
                                            ar.ttft_ms = Some((ft.duration_since(start_t).as_secs_f64() * 100000.0).round() / 100.0);
                                        }
                                        let dec_s = now.duration_since(ft).as_secs_f64();
                                        if emitted > 1 && dec_s > 1e-3 {
                                            live_tg = ((emitted - 1) as f64) / dec_s;
                                            ar.live_tg_tok_s = live_tg;
                                        }
                                    }
                                }
                                if live_tg > 0.0 && live_tg.is_finite() {
                                    let mut tot = inner.totals.lock();
                                    if live_tg > tot.peak_tg_tok_s { tot.peak_tg_tok_s = live_tg; }
                                }
                            }
                            anyhow::ensure!(emit(&tx_c,GenEvent::TokenId{token_id,logprob:0.},&cancel_flag),"native dual output cancelled");Ok(())
                        })?;
                        let r=result.receipt;let finish=result.finish;
                        inner.logs.push(format!("[dual-abi2] terminal proof calls={} pos={} vram_free={}",result.proof.forward_calls,result.proof.pos,result.proof.free_bytes));
                        anyhow::ensure!(u64::from(r.generated)==emitted,"strict dual delivery token mismatch");
                        let timings=Timings::compute(r.prefill_ms,0.,r.decode_ms,prompt_len,0,emitted,0,0,0,"ov59_abi2_dual_greedy","none",finish).with_request_observation(accepted_t,start_t,first_raw_token_at,None);
                        Ok((mode,model_name,timings,finish.into()))
                    }
                    ActiveWorker::Fusion(fw) => {
                        // Match Qwen4 generation_config.json: explicit temperature=0 stays
                        // bit-exact greedy; omitted temperature defaults to (1.0, top_p=0.95, top_k=20).
                        let temp = req_c.temperature.unwrap_or(1.0);
                        let fs = FusionSamplingParams {
                            sample: temp > 0.0,
                            temp,
                            top_k: req_c.top_k.unwrap_or(20),
                            top_p: req_c.top_p.unwrap_or(0.95),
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
                        if let Some(constraint)=req_c.native_json.as_ref(){
                            let grammar=match constraint{NativeJsonConstraint::Object=>crate::worker_igpu::grammar_lab::LabGrammar::Object,NativeJsonConstraint::Schema{schema}=>crate::worker_igpu::grammar_lab::LabGrammar::Schema(schema)};
                            let out=if req_c.native_json_stream {fw.generate_grammar_lab_stream_blocking(&req_c.prompt_ids,req_c.max_tokens,&fs,grammar,&cancel_flag,Duration::from_secs(600),|text,tokens_seen|{
                                anyhow::ensure!(!cancel_flag.load(Ordering::Acquire)&&inner.runtime.lock().epoch==expected_generation,"stale native JSON stream");
                                first_valid_delta_at.get_or_insert_with(Instant::now);
                                {let mut all=inner.requests.lock();let ar=&mut all.get_mut(&rid_w).context("native JSON request no longer owned")?.state;ar.phase="decode".into();ar.emitted_tokens=tokens_seen;ar.context_used=prompt_len+tokens_seen;ar.elapsed_ms=start_t.elapsed().as_secs_f64()*1000.;}
                                anyhow::ensure!(emit(&tx_c,GenEvent::NativeJsonChunk{text:text.into(),tokens_seen},&cancel_flag),"native JSON stream delivery cancelled");Ok(())
                            })?}else{fw.generate_grammar_lab_blocking(&req_c.prompt_ids,req_c.max_tokens,&fs,grammar,&cancel_flag,Duration::from_secs(600))?};
                            if cancel_flag.load(Ordering::Acquire)||inner.runtime.lock().epoch!=expected_generation{anyhow::bail!("stale native grammar request");}
                            if !emit(&tx_c,GenEvent::NativeJson{text:out.json},&cancel_flag){anyhow::bail!("native grammar delivery cancelled");}
                            let finish=if out.finish_reason=="length"{"length"}else{"stop"};
                            let timings=Timings::compute(out.prefill_ms,0.,out.decode_ms,out.prompt_tokens,out.cached_tokens,out.generated_tokens,0,0,0,"jgen_native_serial",if out.cached_tokens>0{"l0"}else{"none"},finish).with_request_observation(accepted_t,start_t,None,first_valid_delta_at);
                            return Ok((mode,model_name,timings,finish.into()));
                        }
                        // Explicit capacity LAB only: reserve complete request
                        // pages before dispatch, release solely after the
                        // verified native terminal. Timeout/error conservatively
                        // retains pending reservation until owned worker retired.
                        let capacity_key=if control.is_some(){None}else{fw.reserve_capacity_pages(expected_generation,&rid_w,
                            u32::try_from(req_c.prompt_ids.len())?,req_c.max_tokens,
                            !req_c.vimg_frames.is_empty()||!req_c.mrope_grids.is_empty())?};
                        let mut callback=|ev|match ev{
                                FusionStreamEvent::Prefill { total, cached } => {
                                    let mut all=inner.requests.lock(); let ar=&mut all.get_mut(&rid_w).unwrap().state;
                                    ar.prefill_total = total;
                                    ar.prefill_read = cached;
                                    ar.reused_tokens = Some(cached);
                                    ar.kv_hit_pct = compute_kv_hit_pct(total, Some(cached));
                                    drop(all); emit(&tx_c, GenEvent::Prefill {total,cached:Some(cached)},&cancel_flag)
                                }
                                FusionStreamEvent::Token { token_id, logprob } => {
                                    if token_id>=0{first_raw_token_at.get_or_insert_with(Instant::now);}
                                    emitted += 1;
                                    // Throttle `requests` mutex updates under 16-way concurrent SSE
                                    // (first token, every 8 tokens, or >=100ms) & avoid re-allocating "decode".
                                    let now = Instant::now();
                                    if emitted == 1 || emitted % 8 == 0 || now.duration_since(last_state_sync) >= Duration::from_millis(100) {
                                        last_state_sync = now;
                                        let mut live_tg = 0.0f64;
                                        {
                                            let mut all=inner.requests.lock();
                                            let ar=&mut all.get_mut(&rid_w).unwrap().state;
                                            if ar.phase != "decode" { ar.phase.clear(); ar.phase.push_str("decode"); }
                                            ar.emitted_tokens = emitted;
                                            ar.context_used = prompt_len + emitted;
                                            ar.elapsed_ms = now.duration_since(start_t).as_secs_f64() * 1000.0;
                                            if let Some(ft) = first_raw_token_at {
                                                if ar.ttft_ms.is_none() {
                                                    ar.ttft_ms = Some((ft.duration_since(start_t).as_secs_f64() * 100000.0).round() / 100.0);
                                                }
                                                let dec_s = now.duration_since(ft).as_secs_f64();
                                                if emitted > 1 && dec_s > 1e-3 {
                                                    live_tg = ((emitted - 1) as f64) / dec_s;
                                                    ar.live_tg_tok_s = live_tg;
                                                }
                                            }
                                        }
                                        if live_tg > 0.0 && live_tg.is_finite() {
                                            let mut tot = inner.totals.lock();
                                            if live_tg > tot.peak_tg_tok_s { tot.peak_tg_tok_s = live_tg; }
                                        }
                                    }
                                    emit(&tx_c,GenEvent::TokenId{token_id,logprob},&cancel_flag)
                                }
                                FusionStreamEvent::Done(_) => true,
                            };
                        let done=if let Some(ctl)=&control{
                            let _registered=fw.register_continuous_control(rid_w.clone(),priority,ctl.clone())?;
                            // The outer acquire already took this exact worker
                            // scheduler permit. Never call queued() here again.
                            let out=fw.generate_continuous_lab_blocking(&req_c.prompt_ids,req_c.max_tokens,&req_c.eos_ids,&fs,
                                priority,ctl,Some(&cancel_flag),Duration::from_secs(1800),&mut callback)?;
                            if out.reason=="cancel"{cancel_flag.store(true,Ordering::Release);anyhow::bail!("连续LAB请求取消或期限到达（真实native terminal）");}
                            out
                        }else{fw.generate_blocking(&req_c.prompt_ids,req_c.max_tokens,&req_c.eos_ids,&fs,Some(&cancel_flag),&mut callback)?};
                        if let Some(key)=capacity_key {
                            anyhow::ensure!(fw.release_capacity_terminal(key,&rid_w),
                                "capacity terminal reservation identity changed");
                        }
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
                        ).with_request_observation(accepted_t,start_t,first_raw_token_at,None);
                        Ok((mode, model_name, timings, finish.to_string()))
                    }
                    ActiveWorker::Exl3(ew) => {
                        // Match Qwen4 `generation_config.json` & Qwenox `/health`:
                        // explicit `temperature: 0` stays bit-exact greedy, while omitted
                        // `temperature` uses Qwen-default sampling (temp 1.0, top_p 0.95, top_k 20)
                        // to prevent greedy non-thinking repetition loops in agent clients.
                        let es = Exl3SamplingParams {
                            temperature: req_c.temperature.unwrap_or(1.0),
                            top_p: req_c.top_p.unwrap_or(0.95),
                            top_k: req_c.top_k.unwrap_or(20),
                            min_p: req_c.min_p.unwrap_or(0.0),
                            repetition_penalty: req_c.repetition_penalty.unwrap_or(1.0),
                            frequency_penalty: req_c.frequency_penalty.unwrap_or(0.0),
                            presence_penalty: req_c.presence_penalty.unwrap_or(0.0),
                            seed: req_c.seed.filter(|&s| s >= 0).map(|s| s as u64).unwrap_or(42),
                            stop_ids: req_c.eos_ids.iter().map(|&x| x as i32).collect(),
                            cache_prefix_tokens: req_c.cache_prefix_tokens,
                            shared_prefix_tokens: req_c.shared_prefix_tokens,
                        };
                        let done = ew.generate_ids_blocking(
                            &req_c.prompt_ids,
                            req_c.max_tokens,
                            &es,
                            Some(&cancel_flag),
                            |ev| match ev {
                                Exl3StreamEvent::PrefillStart { prompt_total, cached_tokens } => {
                                    let mut all = inner.requests.lock();
                                    if let Some(entry) = all.get_mut(&rid_w) {
                                        entry.state.prefill_total = prompt_total;
                                        entry.state.reused_tokens = cached_tokens;
                                        entry.state.kv_hit_pct = compute_kv_hit_pct(prompt_total, cached_tokens);
                                        entry.state.prefill_read = cached_tokens.unwrap_or(0);
                                        entry.state.context_used = prompt_total.max(prompt_len);
                                        entry.state.elapsed_ms = start_t.elapsed().as_secs_f64() * 1000.0;
                                    }
                                    drop(all);
                                    emit(&tx_c, GenEvent::Prefill { total: prompt_total, cached: cached_tokens }, &cancel_flag)
                                }
                                Exl3StreamEvent::PrefillProgress {
                                    prompt_done,
                                    prompt_total,
                                    prefill_tokens_done,
                                    prefill_seconds,
                                    cached_tokens,
                                } => {
                                    let pp_tps = prefill_seconds.and_then(|s| compute_prefill_tok_s(prefill_tokens_done, s));
                                    {
                                        let mut all = inner.requests.lock();
                                        if let Some(entry) = all.get_mut(&rid_w) {
                                            entry.state.prefill_total = prompt_total;
                                            entry.state.prefill_read = prompt_done;
                                            if cached_tokens.is_some() {
                                                entry.state.reused_tokens = cached_tokens;
                                                entry.state.kv_hit_pct = compute_kv_hit_pct(prompt_total, cached_tokens);
                                            }
                                            if let Some(pp) = pp_tps {
                                                entry.state.prefill_tok_s = Some(pp);
                                            }
                                            entry.state.context_used = prompt_done.max(prompt_len);
                                            entry.state.elapsed_ms = start_t.elapsed().as_secs_f64() * 1000.0;
                                        }
                                    }
                                    if let Some(pp) = pp_tps {
                                        {
                                            let mut tot = inner.totals.lock();
                                            if pp > tot.peak_pp_tok_s { tot.peak_pp_tok_s = pp; }
                                        }
                                        inner.telemetry.lock().record_completed_speed(
                                            0.0,
                                            pp,
                                            prompt_done.max(prompt_len),
                                            prefill_seconds.unwrap_or(0.0) * 1000.0,
                                            0.0,
                                        );
                                    }
                                    true
                                }
                                Exl3StreamEvent::PrefillDone {
                                    prompt_total,
                                    prefill_tokens_done,
                                    prefill_seconds,
                                    cached_tokens,
                                } => {
                                    let delta = prefill_tokens_done
                                        .or_else(|| cached_tokens.map(|c| prompt_total.saturating_sub(c)))
                                        .unwrap_or(0);
                                    let pp_tps = prefill_seconds.and_then(|s| compute_prefill_tok_s(delta, s));
                                    {
                                        let mut all = inner.requests.lock();
                                        if let Some(entry) = all.get_mut(&rid_w) {
                                            entry.state.prefill_total = prompt_total;
                                            entry.state.prefill_read = prompt_total;
                                            if cached_tokens.is_some() {
                                                entry.state.reused_tokens = cached_tokens;
                                                entry.state.kv_hit_pct = compute_kv_hit_pct(prompt_total, cached_tokens);
                                            }
                                            if let Some(pp) = pp_tps {
                                                entry.state.prefill_tok_s = Some(pp);
                                            }
                                            entry.state.context_used = prompt_total.max(prompt_len);
                                            entry.state.elapsed_ms = start_t.elapsed().as_secs_f64() * 1000.0;
                                        }
                                    }
                                    if let Some(pp) = pp_tps {
                                        {
                                            let mut tot = inner.totals.lock();
                                            if pp > tot.peak_pp_tok_s { tot.peak_pp_tok_s = pp; }
                                        }
                                        inner.telemetry.lock().record_completed_speed(
                                            0.0,
                                            pp,
                                            prompt_total.max(prompt_len),
                                            prefill_seconds.unwrap_or(0.0) * 1000.0,
                                            0.0,
                                        );
                                    }
                                    true
                                }
                                Exl3StreamEvent::Prefill { total, cached } => {
                                    let mut all = inner.requests.lock();
                                    if let Some(entry) = all.get_mut(&rid_w) {
                                        entry.state.prefill_total = total;
                                        entry.state.reused_tokens = cached;
                                        entry.state.kv_hit_pct = compute_kv_hit_pct(total, cached);
                                        if let Some(c) = cached {
                                            entry.state.prefill_read = c;
                                        }
                                        entry.state.context_used = total.max(prompt_len);
                                    }
                                    drop(all);
                                    emit(&tx_c, GenEvent::Prefill { total, cached }, &cancel_flag)
                                }
                                Exl3StreamEvent::Token { token_id } => {
                                    if token_id >= 0 {
                                        first_raw_token_at.get_or_insert_with(Instant::now);
                                    }
                                    emitted += 1;
                                    let now = Instant::now();
                                    if emitted == 1 || emitted % 8 == 0 || now.duration_since(last_state_sync) >= Duration::from_millis(100) {
                                        last_state_sync = now;
                                        let mut live_tg = 0.0f64;
                                        {
                                            let mut all = inner.requests.lock();
                                            if let Some(entry) = all.get_mut(&rid_w) {
                                                if entry.state.phase != "decode" { entry.state.phase.clear(); entry.state.phase.push_str("decode"); }
                                                entry.state.emitted_tokens = emitted;
                                                entry.state.context_used = prompt_len + emitted;
                                                entry.state.elapsed_ms = now.duration_since(start_t).as_secs_f64() * 1000.0;
                                                if let Some(ft) = first_raw_token_at {
                                                    if entry.state.ttft_ms.is_none() {
                                                        entry.state.ttft_ms = Some((ft.duration_since(start_t).as_secs_f64() * 100000.0).round() / 100.0);
                                                    }
                                                    let dec_s = now.duration_since(ft).as_secs_f64();
                                                    if emitted > 1 && dec_s > 1e-3 {
                                                        live_tg = ((emitted - 1) as f64) / dec_s;
                                                        entry.state.live_tg_tok_s = live_tg;
                                                    }
                                                }
                                            }
                                        }
                                        if live_tg > 0.0 && live_tg.is_finite() {
                                            let mut tot = inner.totals.lock();
                                            if live_tg > tot.peak_tg_tok_s { tot.peak_tg_tok_s = live_tg; }
                                        }
                                    }
                                    emit(&tx_c, GenEvent::TokenId { token_id, logprob: 0.0 }, &cancel_flag)
                                }
                            },
                        )?;
                        let timings = Timings::compute(
                            done.prefill_ms.unwrap_or(0.0),
                            0.0,
                            done.decode_ms,
                            done.prompt_tokens.max(prompt_len as usize) as u64,
                            done.cached_tokens.unwrap_or(0),
                            done.completion_tokens.max(emitted as usize) as u64,
                            0,
                            0,
                            0,
                            &done.spec_mode,
                            if done.cached_tokens.is_some_and(|c| c > 0) { "l0" } else { "none" },
                            &done.finish_reason,
                        )
                        .with_known_cached(done.cached_tokens, done.prefill_ms)
                        .with_request_observation(accepted_t, start_t, first_raw_token_at, None);
                        Ok((mode, model_name, timings, done.finish_reason))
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
                                    let mut all=inner.requests.lock(); let ar=&mut all.get_mut(&rid_w).unwrap().state;
                                    ar.prefill_read = read;
                                    ar.prefill_total = total;
                                    drop(all); emit(&tx_c,GenEvent::Prefill {total,cached:Some(read)},&cancel_flag)
                                }
                                BasaltStreamEvent::TokenId(tid) => {
                                    if tid>=0{first_raw_token_at.get_or_insert_with(Instant::now);}
                                    emitted += 1;
                                    let now = Instant::now();
                                    if emitted == 1 || emitted % 8 == 0 || now.duration_since(last_state_sync) >= Duration::from_millis(100) {
                                        last_state_sync = now;
                                        let mut live_tg = 0.0f64;
                                        {
                                            let mut all=inner.requests.lock();
                                            let ar=&mut all.get_mut(&rid_w).unwrap().state;
                                            if ar.phase != "decode" { ar.phase.clear(); ar.phase.push_str("decode"); }
                                            ar.emitted_tokens = emitted;
                                            ar.context_used = prompt_len + emitted;
                                            ar.elapsed_ms = now.duration_since(start_t).as_secs_f64() * 1000.0;
                                            if let Some(ft) = first_raw_token_at {
                                                if ar.ttft_ms.is_none() {
                                                    ar.ttft_ms = Some((ft.duration_since(start_t).as_secs_f64() * 100000.0).round() / 100.0);
                                                }
                                                let dec_s = now.duration_since(ft).as_secs_f64();
                                                if emitted > 1 && dec_s > 1e-3 {
                                                    live_tg = ((emitted - 1) as f64) / dec_s;
                                                    ar.live_tg_tok_s = live_tg;
                                                }
                                            }
                                        }
                                        if live_tg > 0.0 && live_tg.is_finite() {
                                            let mut tot = inner.totals.lock();
                                            if live_tg > tot.peak_tg_tok_s { tot.peak_tg_tok_s = live_tg; }
                                        }
                                    }
                                    emit(&tx_c,GenEvent::TokenId{token_id:tid,logprob:0.0},&cancel_flag)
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
                        ).with_request_observation(accepted_t,start_t,first_raw_token_at,None);
                        Ok((mode, model_name, timings, done.finish))
                    }
                }
            });
            let run_res=tokio::select!{out=&mut run=>out,_=tx.closed()=>{cancel.cancel();run.await}};
            // Record uncertain cleanup before the stale/cancel branch can
            // discard its receipt. No new request/cache mutation/user-visible
            // Stopped acknowledgement is allowed until actual cleanup proof.
            let uncertain=match &run_res {
                Ok(Err(e)) if cleanup_unverified(e)=>Some(e.to_string()),
                Err(e)=>Some(format!("推理执行线程异常，无法核实自有Job状态：{e}")),
                _=>None,
            };
            if let Some(reason)=uncertain {
                let mut rt=mgr.inner.runtime.lock();
                rt.cleanup_error=Some(reason.clone());
                if rt.epoch==expected_generation {rt.phase="Failed";}
                for req in mgr.inner.requests.lock().values(){req.cancel();}
                drop(rt);*mgr.inner.loading_error.lock()=reason.clone();
                mgr.inner.logs.push(format!("[MaxNova] 自有进程退出未核实：{reason}"));
                ticket.mark_failed();let _=tx.try_send(GenEvent::Error{message:reason});return;
            }
            let stale=mgr.engine_generation()!=expected_generation;
            if cancel.is_cancelled() || stale {
                if observed_control.as_ref().and_then(|c|c.native_terminal_receipt())==Some("completed"){ticket.mark_completed();}else{ticket.mark_cancelled();}
                let _=tx.try_send(GenEvent::Error {message:"请求结束：已取消、客户端过慢或模型已切换".into()});return;
            }
            mgr.inner.telemetry.lock().touch_activity();

            match run_res {
                Ok(Ok((mode, model_name, timings, finish_reason))) => {
                    {let rt=mgr.inner.runtime.lock();
                    if rt.epoch!=expected_generation || cancel.is_cancelled(){drop(rt); ticket.mark_cancelled(); let _=tx.try_send(GenEvent::Error{message:"stale engine generation".into()});return;}
                    *mgr.inner.last_timings.lock() = Some(timings.clone());
                    {
                        let mut h = mgr.inner.history.lock();
                        if h.len() >= 80 {
                            h.pop_front();
                        }
                        h.push_back(HistoryEntry {
                            request_id:rid.clone(),engine_generation:expected_generation,
                            ts: chrono::Local::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, false),
                            mode,
                            model: model_name,
                            sampling: sample_record,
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
                    mgr.inner.telemetry.lock().record_completed_speed(
                        timings.decode_tok_s,
                        timings.prefill_tok_s,
                        timings.prompt_tokens + timings.completion_tokens,
                        timings.prefill_ms,
                        timings.decode_ms,
                    );
                    }
                    drop(ticket);
                    let _ = tokio::time::timeout(Duration::from_secs(3),tx.send(GenEvent::Done {
                            finish_reason,
                            cached_tokens: timings.reused_tokens,
                            completion_tokens: timings.completion_tokens,
                            prompt_tokens: timings.prompt_tokens,
                            timings,
                        })).await;
                }
                Ok(Err(e)) => {
                    ticket.mark_failed();
                    let _=tokio::time::timeout(Duration::from_secs(3),tx.send(GenEvent::Error{message:e.to_string()})).await;
                }
                Err(e) => {
                    ticket.mark_failed();
                    let _=tokio::time::timeout(Duration::from_secs(3),tx.send(GenEvent::Error{message:e.to_string()})).await;
                }
            }
        });
        rx
    }

    pub fn get_config_json(&self) -> Value {
        let (config,id)={let st=self.inner.store.lock();(st.active_profile().runtime_config(),st.active_profile_id.clone())};
        json!({"config":config,"active_profile_id":id,"mode":self.active_mode()})
    }

    pub fn update_config_json(&self, patch: &Value) -> anyhow::Result<Value> {
        self.update_config_json_for_profile(patch,None)
    }
    pub fn update_config_json_for_profile(&self,patch:&Value,expected:Option<&str>)->anyhow::Result<Value> {
        let mut dest=self.inner.store.lock();
        anyhow::ensure!(expected.is_none_or(|id|id==dest.active_profile_id),"active profile changed; configuration not saved");
        let mut st=dest.clone();
        let ap = st.active_profile_mut();
        let obj=patch.as_object().filter(|v|!v.is_empty()).ok_or_else(||anyhow::anyhow!("需要非空的配置对象"))?;
        let mut merged=serde_json::to_value(&*ap)?;
        // Use the typed schema instead of lossy u64->u32 casts; no silent no-ops.
        for (key,val) in obj {
            if matches!(key.as_str(),"id"|"name"|"model_path"|"mode"|"sampling_defaults") || merged.get(key).is_none() {
                anyhow::bail!("未知或不可在此修改的配置项：{key}");}
            merged[key]=val.clone();
        }
        *ap=serde_json::from_value(merged)?;
        ap.sanitize();

        let cfg = ap.runtime_config();
        self.save_config(&st)?; *dest=st.clone();

        Ok(json!({ "ok":true,"saved":true,"effective":"on_next_engine_start","config":cfg,"active_profile_id":st.active_profile_id,"mode":self.active_mode() }))
    }

    fn profile_running_readback(&self)->(Option<String>,Option<String>,Option<String>){
        let rt=self.inner.runtime.lock();
        if rt.phase=="Ready"&&rt.cleanup_error.is_none()&&!crate::telemetry::driver_probe_cleanup_unverified(){if let Some(w)=rt.worker.as_ref().filter(|w|w.alive()){return(Some(w.mode().to_owned()),rt.profile.as_ref().map(|p|p.id.clone()),Some(w.model_path().to_string_lossy().into_owned()));}}
        (None,None,None)
    }
    /// Pure in-memory profile ID/model_path bindings for `/v1/models` with zero disk I/O.
    pub fn get_profile_bindings_json(&self) -> Value {
        let st = self.inner.store.lock();
        let profiles: Vec<Value> = st
            .profiles
            .iter()
            .map(|p| json!({ "id": p.id, "model_path": p.model_path }))
            .collect();
        json!({ "profiles": profiles })
    }

    pub fn get_profiles_json(&self) -> Value {
        let (profiles,active_profile_id,app,configured_mode,configured_model)={let st=self.inner.store.lock();(st.profiles.clone(),st.active_profile_id.clone(),st.app.clone(),st.active_profile().mode.clone(),st.active_profile().model_path.clone())};
        // Wave 8: Deduplicate non-empty model_path lookups so N profiles sharing a model parse once.
        let mut model_contexts=serde_json::Map::new();
        for p in &profiles{
            if p.model_path.trim().is_empty() || model_contexts.contains_key(&p.model_path) {
                continue;
            }
            let ctx=if self.control_plane_only(){None}else{Some(model_context_ceiling(Path::new(&p.model_path)))};
            model_contexts.insert(p.model_path.clone(),json!(ctx));
        }
        let(running_mode,running_profile_id,running_model)=self.profile_running_readback();
        json!({"profiles":profiles,"context_ceiling":CTX_1M,"model_contexts":model_contexts,"active_profile_id":active_profile_id,"app":app,
            "mode":running_mode.as_deref().unwrap_or(&configured_mode),"active_model":running_model.as_deref().unwrap_or(&configured_model),"configured_mode":configured_mode,"configured_model_path":configured_model,"running_mode":running_mode,"running_profile_id":running_profile_id,"running_model_path":running_model,"profile_save_cas_supported":true})
    }

    /// Legacy direct callers are subject to the same create/idempotent gate.
    pub fn save_profile(&self, profile_val:&Value)->anyhow::Result<Value>{Ok(self.save_profile_checked(profile_val,ProfileSaveGuard::Legacy,false,false)?.body)}
    /// Compare, persist and optionally activate under one store lock. The
    /// returned reload binding carries the *exact* persisted snapshot (pair
    /// only is still used by ordinary model selection/normal starts).
    pub fn save_profile_checked(&self,profile_val:&Value,guard:ProfileSaveGuard,activate:bool,reload:bool)->Result<ProfileSaveReceipt,ProfileSaveError>{
        let invalid=|e:&str|ProfileSaveError::Invalid(e.to_owned());
        let mut p:Profile=serde_json::from_value(profile_val.clone()).map_err(|e|ProfileSaveError::Invalid(format!("invalid profile: {e}")))?;
        if !matches!(guard,ProfileSaveGuard::Legacy)&&(p.id.is_empty()||p.id.trim()!=p.id){return Err(invalid("guarded profile save requires exact nonempty ID"));}
        let generated_id=p.id.trim().is_empty();let submitted_shape=serde_json::to_value(&p).map_err(|e|ProfileSaveError::Invalid(e.to_string()))?;
        p.sanitize();if p.mode=="invalid"||p.id.len()>128||p.id.trim()!=p.id{return Err(invalid("invalid profile ID or engine mode; nothing saved"));}
        let mut p_json=serde_json::to_value(&p).map_err(|e|ProfileSaveError::Invalid(e.to_string()))?;
        let mut dest=self.inner.store.lock();let pos=dest.profiles.iter().position(|x|x.id==p.id);
        let current=pos.map(|i|serde_json::to_value(&dest.profiles[i])).transpose().map_err(|e|ProfileSaveError::Invalid(e.to_string()))?;
        let cas=match &guard{
            ProfileSaveGuard::Matches(expected)=>{
                let exp:Profile=serde_json::from_value(expected.clone()).map_err(|_|invalid("expected_profile must be a complete last-read profile"))?;
                if exp.id!=p.id{return Err(invalid("expected_profile.id does not match submitted profile.id"));}
                let exp=serde_json::to_value(exp).map_err(|e|ProfileSaveError::Invalid(e.to_string()))?;
                if !complete_profile_shape(expected,&exp)||!complete_profile_shape(profile_val,&submitted_shape){return Err(invalid("guarded replacement requires complete profile and expected_profile snapshots"));}
                if !current.as_ref().is_some_and(|x|same_profile_json(x,&exp)){return Err(ProfileSaveError::Conflict("profile changed or was deleted; refresh before saving".into()));}true
            }
            ProfileSaveGuard::Absent=>{if current.is_some(){return Err(ProfileSaveError::Conflict("profile ID already exists; refresh before saving".into()));}true}
            ProfileSaveGuard::Legacy=>{match (pos,current.as_ref()){
                (Some(i),Some(old)) if !generated_id&&same_profile_json(old,&p_json)=>{p=dest.profiles[i].clone();p_json=old.clone();}
                (None,None) if generated_id=>{},
                (Some(_),_) if generated_id=>return Err(ProfileSaveError::Conflict("generated profile ID already exists; retry creation".into())),
                (Some(_),_)=>return Err(ProfileSaveError::Precondition("existing profile changed; refresh and provide expected_profile before replacing".into())),
                _=>return Err(ProfileSaveError::Precondition("explicit new profile ID requires expected_absent:true; refresh if it was deleted".into()))
            }false}
        };
        if reload&&!activate&&dest.active_profile_id!=p.id{return Err(invalid("reload requires the saved target profile to be active or activate:true"));}
        let mut st=dest.clone();if let Some(i)=pos{st.profiles[i]=p.clone()}else{st.profiles.push(p.clone())}if activate{st.active_profile_id=p.id.clone();}
        let binding=reload.then(||StartBinding{id:p.id.clone(),pair:(p.mode.clone(),p.model_path.clone()),exact_snapshot:Some(p_json.clone())});
        self.save_config(&st).map_err(ProfileSaveError::Save)?;*dest=st.clone();drop(dest);
        let(running_mode,running_profile_id,running_model)=self.profile_running_readback();
        let configured=st.active_profile();
        Ok(ProfileSaveReceipt{body:json!({"ok":true,"saved":true,"compare_and_swap":cas,"legacy_guard":if cas{None}else if pos.is_none(){Some("create_only")}else{Some("idempotent")},"profile":p_json,"profiles":st.profiles,"target_profile_id":p.id,"active_profile_id":st.active_profile_id,"configured_mode":configured.mode,"configured_model_path":configured.model_path,"running_mode":running_mode,"running_profile_id":running_profile_id,"running_model_path":running_model,"profile_save_cas_supported":true}),reload_binding:binding})
    }

    pub fn activate_profile(&self, id: &str) -> anyhow::Result<Value> {
        let mut dest = self.inner.store.lock(); let mut st=dest.clone();
        if !st.profiles.iter().any(|x| x.id == id) {
            anyhow::bail!("未找到方案: {id}");
        }
        st.active_profile_id = id.to_string();

        let (next_mode, next_conc) = {
            let ap = st.active_profile();
            (ap.mode.clone(), ap.max_concurrency as usize)
        };
        self.save_config(&st)?; *dest=st.clone(); drop(dest);
        if !self.is_running() {
            *self.inner.active_mode.lock() = next_mode;
            self.inner.scheduler.set_max_concurrency(next_conc);
            *self.inner.cap_files.lock() = None;
        }

        Ok(json!({ "ok": true, "active_profile_id": id, "profiles": st.profiles }))
    }

    pub fn delete_profile(&self, id: &str) -> anyhow::Result<Value> {
        let mut dest = self.inner.store.lock(); let mut st=dest.clone();
        if st.profiles.len() <= 1 {
            anyhow::bail!("至少保留一个方案");
        }
        if !st.profiles.iter().any(|p|p.id==id){anyhow::bail!("未找到方案: {id}");}
        st.profiles.retain(|p| p.id != id);
        if st.active_profile_id == id {
            st.active_profile_id = st.profiles[0].id.clone();
        }
        self.save_config(&st)?; *dest=st.clone();
        Ok(json!({ "ok": true, "active_profile_id": st.active_profile_id, "profiles": st.profiles }))
    }

    pub fn update_preferences(&self, patch: &Value) -> anyhow::Result<Value> {
        let mut dest = self.inner.store.lock(); let mut st=dest.clone();
        fn merge(dst:&mut Value, patch:&Value)->anyhow::Result<()> {
            let fields=patch.as_object().filter(|x|!x.is_empty()).ok_or_else(||anyhow::anyhow!("需要非空偏好对象"))?;
            for (k,v) in fields {
                let field=dst.get_mut(k).ok_or_else(||anyhow::anyhow!("未知偏好：{k}"))?;
                if field.is_object() {merge(field,v)?;} else {*field=v.clone();}
            }
            Ok(())
        }
        let mut merged=serde_json::to_value(&st.app)?;merge(&mut merged,patch)?;
        st.app=serde_json::from_value(merged)?;
        self.save_config(&st)?; *dest=st.clone();
        Ok(json!({ "ok": true, "app": st.app }))
    }

    pub fn get_telemetry_json(&self) -> Value {
        let (egpu, ram, cpu, ts, series) = self.inner.telemetry.lock().latest();
        let active_count = self.inner.requests.lock().len();
        let ar = self.active_request();
        let is_busy = active_count > 0 || ar.active;
        let idle_seconds = if is_busy {
            0
        } else {
            self.inner.telemetry.lock().idle_seconds()
        };
        let active_elapsed_s = if is_busy {
            Some((ar.elapsed_ms / 100.0).round() / 10.0)
        } else {
            None
        };
        let lt = self.inner.last_timings.lock().clone();
        let alive = self.is_running();
        let mode = self.active_mode();
        let readiness=self.lifecycle_snapshot();
        let svc_state=readiness["service_state"].clone();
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
                "engine": ENGINE_VERSION,
                "unified_ram_gb": ram.total_gb,
                "active": if !alive {Some(false)}else if mode=="igpu"{Some(ar.active)}else{None},
                "role": if !alive {"未加载"} else if mode=="egpu"{"协算候选（无逐卡实时工作量凭据）"}else{"纯核显 HIP"},
            },
            "ram": ram,
            "cpu": cpu,
            "mode": mode,
            "service_state": svc_state,
            "lifecycle":readiness["lifecycle"],"ready":readiness["ready"],"worker_process_alive":readiness["worker_process_alive"],"cleanup_unverified":readiness["cleanup_unverified"],
            "context_used": ctx_used,
            "context_max": ctx_max,
            "last_timings": lt,
            "active_request": ar,
            "session_totals": self.inner.totals.lock().clone(),
            "series": series,
            "idle_seconds": idle_seconds,
            "active_elapsed_s": active_elapsed_s,
            "ts": ts,
        })
    }

    pub fn get_queue_status_json(&self) -> Value {
        let st = self.current_scheduler().status();
        json!({ "ok": true, "active_count": st.active_count, "queued_count": st.queued_count,
                "max_concurrency": st.max_concurrency,
                "native_resident_capacity":st.native_resident_capacity,"private_offload_lab":st.private_offload_lab,
                "offloaded_requests":self.worker().as_ref().map(|w|w.offloaded_count()).unwrap_or(0),
                "completed_total": st.completed_total,
                "cancelled_total": st.cancelled_total, "failed_total": st.failed_total,
                "discipline":st.discipline,"aging_ms":st.aging_ms,"running_preemption":st.running_preemption,
                "running_preemption_reason":crate::preemption_contract::LIVE_PREEMPTION_REASON,
                "checkpoint_resume_protocol":Value::Null,
                "avg_queue_wait_ms": st.avg_queue_wait_ms, "slots": st.slots })
    }

    pub fn get_kv_cache_status_json(&self) -> Value {
        if self.control_plane_only(){return json!({"ok":true,"status":"blocked_control_plane_only","enabled":false,"dir":null,"exists":null,"file_count":null,"size_bytes":null,"size_mb":null,"quota_mib":null,"usage_pct":null});}
        let prof=self.active_profile();let q=prof.kv_disk_cache_mib;
        let mut infos=Vec::new();let mut errors=Vec::new();
        for sub in ["gguf","basalt-v011","basalt-v012"] {
            match self.open_cache_if_exists(&prof,sub).and_then(|v|v.map(|c|c.info((prof.disk_kv_cache&&prof.kv_disk_cache_mib>0)||prof.egpu_conv_cache_disk_mib>0,q)).transpose()) {
                Ok(Some(row))=>{if !row.ok{errors.push(format!("{sub}: {}",row.error.as_deref().unwrap_or("缓存包含未识别项")));}infos.push(row);},
                Ok(None)=>{},Err(e)=>errors.push(format!("{sub}: {e}")),
            }
        }
        let bytes=infos.iter().map(|r|r.size_bytes).sum::<u64>();let qb=u64::from(q)*1048576;
        json!({"ok":errors.is_empty(),"status":if errors.is_empty(){"owned_cache_only"}else{"partial_or_blocked"},"active_profile_id":prof.id,
            "error":if errors.is_empty(){None}else{Some(errors.join("; "))},"coverage_complete":errors.is_empty(),
            "enabled":(prof.disk_kv_cache&&prof.kv_disk_cache_mib>0)||prof.egpu_conv_cache_disk_mib>0,"dir":prof.kv_cache_dir,"exists":!infos.is_empty(),
            "file_count":infos.iter().map(|r|r.file_count).sum::<u64>(),"size_bytes":bytes,"size_mb":((bytes as f64/1048576.0)*100.0).round()/100.0,
            "quota_mib":q,"quota_bytes":qb,"usage_pct":if qb>0{(bytes as f64/qb as f64*10000.0).round()/100.0}else{0.0},
            "gguf_files":infos.iter().map(|r|r.gguf_files).sum::<u64>(),"gguf_bytes":infos.iter().map(|r|r.gguf_bytes).sum::<u64>(),
            "basalt_files":infos.iter().map(|r|r.basalt_files).sum::<u64>(),"basalt_bytes":infos.iter().map(|r|r.basalt_bytes).sum::<u64>(),
            "unverified_entries":infos.iter().map(|r|r.unverified_entries).sum::<u64>(),"unified":false,"legacy_dirs":[],"backend_directories":infos})
    }

    pub fn clear_kv_cache(&self, scope: &str) -> Value {self.clear_kv_cache_for(scope,None)}
    pub fn clear_kv_cache_for(&self,scope:&str,expected:Option<&str>)->Value {
        let norm=scope.trim().to_ascii_lowercase();
        if !matches!(norm.as_str(),"all"|"gguf"|"basalt"){return json!({"ok":false,"error":"未知缓存清理范围"});}
        let _gate=match self.cache_mutation_gate(){Ok(v)=>v,Err(e)=>return json!({"ok":false,"error":e.to_string()})};
        let prof=self.active_profile();
        if expected.is_some_and(|id|id!=prof.id){return json!({"ok":false,"error":"活动方案已改变，未清理其他方案"});}
        let mut caches=Vec::new();
        for sub in ["gguf","basalt-v011","basalt-v012"] {
            if norm!="all"&&(sub=="gguf")!=(norm=="gguf"){continue;}
            match self.open_cache_if_exists(&prof,sub){Ok(Some(c))=>caches.push(c),Ok(None)=>{},Err(e)=>return json!({"ok":false,"error":e.to_string(),"removed_files":0,"freed_bytes":0})}
        }
        let(mut removed,mut freed)=(0u64,0u64);let mut reports=Vec::new();let mut errors=Vec::new();
        for cache in caches {match cache.clear(&norm){
            Ok(r)=>{removed+=r.removed_files;freed+=r.freed_bytes;if !r.ok{errors.push(r.error.clone().unwrap_or_else(||"清理未完全确认".into()));}reports.push(r);},
            Err(e)=>{errors.push(e.to_string());break;}
        }}
        json!({"ok":errors.is_empty(),"error":if errors.is_empty(){None}else{Some(errors.join("; "))},"scope":norm,"target_profile_id":prof.id,"removed_files":removed,"freed_bytes":freed,"freed_mb":((freed as f64/1048576.0)*100.0).round()/100.0,"backend_results":reports})
    }

    pub fn evict_kv_cache(&self, quota_mib: Option<u32>) -> Value {self.evict_kv_cache_for(quota_mib,None)}
    pub fn evict_kv_cache_for(&self,quota_mib:Option<u32>,expected:Option<&str>)->Value {
        let _gate=match self.cache_mutation_gate(){Ok(v)=>v,Err(e)=>return json!({"ok":false,"error":e.to_string()})};
        let prof=self.active_profile();
        if expected.is_some_and(|id|id!=prof.id){return json!({"ok":false,"error":"活动方案已改变，未驱逐其他方案"});}
        let q=quota_mib.unwrap_or(prof.kv_disk_cache_mib);let target=u64::from(q)*1048576;
        let mut gguf=None;let mut other=0u64;let mut total=0u64;
        for sub in ["gguf","basalt-v011","basalt-v012"] {
            match self.open_cache_if_exists(&prof,sub){
                Ok(Some(c))=>match c.info(true,q){Ok(i) if i.coverage_complete=>{total+=i.size_bytes;if sub=="gguf"{gguf=Some(c);}else{other+=i.size_bytes;}},Ok(i)=>return json!({"ok":false,"error":i.error,"quota_met":false}),Err(e)=>return json!({"ok":false,"error":e.to_string(),"quota_met":false})},
                Ok(None)=>{},Err(e)=>return json!({"ok":false,"error":e.to_string(),"quota_met":false}),
            }
        }
        if q==0||total<=target{return json!({"ok":true,"quota_mib":q,"evicted_files":0,"evicted_bytes":0,"remaining_bytes":total,"quota_met":true,"eviction_disabled":q==0});}
        let residual=target.saturating_sub(other)/1048576;
        if residual==0||gguf.is_none(){return json!({"ok":false,"quota_met":false,"error":"Basalt 依赖顺序尚未验证，保留其缓存；需显式清理已确认文件或提高配额","remaining_bytes":total});}
        match gguf.unwrap().evict_lru(residual as u32){
            Ok(r)=>{let remain=other.saturating_add(r.remaining_bytes);let met=r.ok&&r.quota_met&&remain<=target;json!({"ok":met,"quota_met":met,"error":if met{None}else{r.error.clone().or(Some("已确认文件驱逐后仍超额".into()))},"quota_mib":q,"evicted_files":r.evicted_files,"evicted_bytes":r.evicted_bytes,"remaining_bytes":remain,"preserved_basalt_bytes":other})},
            Err(e)=>json!({"ok":false,"quota_met":false,"error":e.to_string()})
        }
    }

    pub fn expand_kv_cache(&self, new_quota_mib: u32) -> anyhow::Result<Value> {
        let expected=self.active_profile().id;
        self.expand_kv_cache_for(new_quota_mib,&expected)
    }

    /// Disk quota is saved for the selected profile only; it is not an allocation
    /// or native runtime receipt. Check selection and persist under one store lock.
    pub fn expand_kv_cache_for(&self,new_quota_mib:u32,expected:&str)->anyhow::Result<Value>{
        self.require_native_workers()?;
        anyhow::ensure!((512..=65536).contains(&new_quota_mib),"cache quota outside 512..65536 MiB");
        let (id,gguf_mib,egpu_mib)={
            let mut dest=self.inner.store.lock();
            anyhow::ensure!(expected==dest.active_profile_id,"active profile changed; cache quota not saved");
            let mut st=dest.clone();
            let ap=st.active_profile_mut();
            ap.kv_disk_cache_mib=new_quota_mib;
            ap.egpu_conv_cache_disk_mib=new_quota_mib;
            self.save_config(&st)?;
            *dest=st;
            let ap=dest.active_profile();
            (ap.id.clone(),ap.kv_disk_cache_mib,ap.egpu_conv_cache_disk_mib)
        };
        // Never acquire lifecycle while holding the store mutex.
        Ok(json!({"ok":true,"quota_mib":gguf_mib,"egpu_conv_cache_disk_mib":egpu_mib,
            "active_profile_id":id,"saved":true,"effective":"on_next_engine_start",
            "requires_reload":self.is_running(),"runtime_quota_verified":false}))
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
            .worker()
            .as_ref()
            .map(|w| w.stderr_snapshot(150))
            .unwrap_or_default();
        json!({ "server": server, "engine": engine })
    }

    fn cap_files(&self, model:&str)->CapFiles {
        let (prof_id, prof_mode) = {
            let st = self.inner.store.lock();
            let ap = st.active_profile();
            (ap.id.clone(), ap.mode.clone())
        };
        if self.control_plane_only(){return CapFiles{sampled:Instant::now(),model:model.to_string(),profile_id:prof_id,mode:prof_mode,basalt_twin:false,basalt_012:false,fusion:false,dflash:None,mmproj:None,basalt_vision:None,hip_vision:None,sidecar_declarations:Value::Null};}
        let previous=self.inner.cap_files.lock().as_ref().filter(|c|c.model==model&&c.profile_id==prof_id&&c.mode==prof_mode).cloned();
        if let Some(found)=previous.as_ref().filter(|c|c.sampled.elapsed()<Duration::from_secs(15)){return found.clone();}
        // Directory walks never hold the worker, scheduler, or request locks.
        let root=&self.inner.repo_root;
        // Bounded declaration/header preview only, never multi-GB SHA on
        // status polling and never interpret a declared path as running.
        let live_binding=self.worker().as_deref().is_some_and(|w|matches!(w,ActiveWorker::Fusion(f) if f.alive()&&f.model.to_string_lossy()==model&&f.model_sidecar_lease().is_some()));
        let (dflash,mmproj,sidecar_declarations)=if live_binding{
            // Do not even reparse a potentially huge GGUF directory during
            // 60s+ generation polling. Existing unverified declaration is
            // merely cached; actual selected roles come from the live lease.
            previous.as_ref().map(|p|(p.dflash.clone(),p.mmproj.clone(),p.sidecar_declarations.clone())).unwrap_or((None,None,Value::Null))
        }else if model.to_ascii_lowercase().ends_with(".gguf"){
            let managed = self
                .storage_root()
                .map(|r| crate::model_sidecars::managed_manifest_path_for(&r, Path::new(model)))
                .filter(|p| p.is_file());
            match crate::model_sidecars::preview(Path::new(model), managed.as_deref()){
                Ok(v)=>(v.declared_dflash2.clone(),v.declared_mmproj.clone(),json!({"source":"manifest_declaration_not_verified_or_loaded","verified":false,
                    "manifest_path":v.manifest_path,"embedded_ple":v.embedded_ple,"external_ple_required":v.external_ple_required,"embedded_mtp":v.embedded_mtp,
                    "declared_ple":v.declared_ple,"declared_mtp":v.declared_mtp,"declared_dflash2":v.declared_dflash2,"declared_mmproj":v.declared_mmproj})),
                Err(e)=>(None,None,json!({"source":"bounded_manifest_preview","verified":false,"error":e.to_string()}))
            }
        }else{(None,None,Value::Null)};
        let cap=CapFiles {model:model.to_string(),profile_id:prof_id,mode:prof_mode,sampled:Instant::now(),basalt_twin:resolve_basalt_twin_exe(root).is_some(),basalt_012:resolve_basalt_012_exe().is_some(),fusion:resolve_fusion_exe(root).is_some(),
            dflash,mmproj,sidecar_declarations,basalt_vision:find_basalt_vision_exe(root),hip_vision:find_hip_vision_daemon_exe(root)};
        *self.inner.cap_files.lock()=Some(cap.clone());cap
    }

    pub fn bind_model_sidecar(
        &self,
        model_first_shard: &Path,
        mmproj: Option<&Path>,
        dflash2: Option<&Path>,
    ) -> anyhow::Result<Value> {
        let storage_root = self
            .storage_root()
            .ok_or_else(|| anyhow::anyhow!("当前预览/无存储根目录模式不支持持久化侧车绑定"))?;
        let manifest_path = crate::model_sidecars::write_managed_sidecar_manifest(
            &storage_root,
            model_first_shard,
            mmproj,
            dflash2,
        )?;
        *self.inner.cap_files.lock() = None;
        Ok(json!({
            "ok": true,
            "manifest_path": manifest_path.to_string_lossy(),
            "model_path": model_first_shard.to_string_lossy(),
            "mmproj": mmproj.map(|p| p.to_string_lossy().into_owned()),
            "dflash2": dflash2.map(|p| p.to_string_lossy().into_owned()),
        }))
    }

    pub fn get_vision_status_json(&self) -> Value {
        let prof = self.active_profile();
        let cur_model = self.active_model_path();
        let files=self.cap_files(&cur_model);
        let (mm,bv,hv)=(files.mmproj,files.basalt_vision,files.hip_vision);
        let (ready,bound,e2e_verified)=match self.worker().as_deref(){
            Some(ActiveWorker::Fusion(f)) if f.alive()=>{
                let path=f.model_sidecar_lease().and_then(|l|l.mmproj_path().map(Path::to_path_buf));
                (f.vision_ready&&path.is_some(),path,f.vision_e2e_verified())
            },
            Some(ActiveWorker::Basalt(b)) if b.alive()=>{
                (false,None,b.vision_e2e_verified())
            },
            _=>(false,None,false)
        };
        json!({
            "ok": true,
            "available":ready,"worker_reports_vision":ready,"image_e2e_verified":e2e_verified,"components_detected":mm.is_some() || bv.is_some() || hv.is_some(),
            "mmproj_path":bound.map(|p|p.to_string_lossy().into_owned()).unwrap_or_default(),
            "declared_mmproj_path":mm.map(|p|p.to_string_lossy().into_owned()),
            "sidecar_declarations":files.sidecar_declarations,
            "vision_res_tier": prof.vision_res_tier,
            "vision_max_px": vision_res_max_px(&prof.vision_res_tier),
            "basalt_vision_exe": bv.map(|p| p.to_string_lossy().into_owned()).unwrap_or_default(),
            "hip_vision_daemon_exe": hv.map(|p| p.to_string_lossy().into_owned()).unwrap_or_default(),
        })
    }

    pub fn agent_status(&self) -> Value {
        self.agent_status_v61()
    }

    pub fn agent_configure(&self, target: &str) -> Value {
        self.agent_connect(target)
    }

    /// Build the complete `/api/status` payload matching `mte_server.py::do_GET("/api/status")`.
    pub fn build_status_json(&self) -> Value {
        let hw = self.get_telemetry_json();
        let (epoch,phase,running_profile,worker,model_declared_context,uncertain)={let rt=self.inner.runtime.lock();(rt.epoch,rt.phase,rt.profile.clone(),rt.worker.clone(),rt.model_declared_context,rt.cleanup_error.is_some()||crate::telemetry::driver_probe_cleanup_unverified()||crate::worker_igpu::model_cleanup_unverified())};
        let physical=worker.as_ref().is_some_and(|w|w.alive());
        let phase=if uncertain || (phase=="Ready"&&!physical){"Failed"}else{phase};
        let alive=phase=="Ready"&&physical;
        let st_code=if alive{"ready".to_owned()}else{phase.to_ascii_lowercase()};
        let svc_state=if alive{"running".to_owned()}else{st_code.clone()};
        let eg_detected=hw["egpu"]["present"].as_bool().unwrap_or(false);
        let eg_present=eg_detected&&hw["egpu"]["telemetry_ok"]==true&&hw["egpu"]["uuid"].as_str().is_some_and(crate::worker_basalt::valid_uuid);
        let eg_name = hw["egpu"]["name"].as_str().unwrap_or("").to_string();
        let eg_free = hw["egpu"]["vram_free_mib"].as_u64().unwrap_or(0) as u32;
        let igpu_name = detect_igpu_name();
        let prof = self.active_profile();
        let cur_model=worker.as_ref().map(|w|w.model_path().to_string_lossy().into_owned()).unwrap_or_else(||prof.model_path.clone());
        let files=self.cap_files(&cur_model);
        let (basalt_v17,basalt_012)=(files.basalt_twin,files.basalt_012);
        let v17_marker = self
            .inner
            .repo_root
            .join("evidence/maxnova-v5-fusion-20261230-0742/dualgpu-live/dualgpu_v17_live_results.json");
        let hw_tier = detect_hardware_tier(
            &igpu_name,
            &eg_name,
            eg_present,
            eg_free,
            basalt_v17,
            Some(&v17_marker),
        );
        let mode=worker.as_ref().map(|w|w.mode().to_owned()).unwrap_or_else(||prof.mode.clone());
        let lbl = backend_label(&mode, &eg_name, &igpu_name);
        let ram_info = detect_system_ram_tier();
        let declared_df2=files.dflash.clone();
        let bound_df2=if alive{match worker.as_deref(){Some(ActiveWorker::Fusion(f))=>f.model_sidecar_lease().and_then(|l|l.dflash2_path().map(Path::to_path_buf)),_=>None}}else{None};
        let fusion_exe=files.fusion;
        let v5_preset = resolve_v5_mode(&prof.v5_mode);
        let ar = self.active_request();
        let lt = self.inner.last_timings.lock().clone();
        let tots = self.inner.totals.lock().clone();
        let app = self.inner.store.lock().app.clone();
        let auto_policy = select_auto_policy(&AutoPolicyInput {
            requested_mode: exact_launch_mode(&prof.mode,&prof.mode,&prof.dual_gguf,&cur_model).unwrap_or_else(|_|"invalid".into()),
            model_format: Path::new(&cur_model).extension().and_then(|e|e.to_str()).filter(|e|!e.is_empty()).unwrap_or("unknown").to_ascii_lowercase(),
            loaded_mode: if alive { mode.clone() } else { String::new() },
            egpu_available: hw_tier.egpu_available,
            egpu_free_mib: eg_free,
            ..Default::default()
        });
        let (engine_backend, spec_mode, active_kernel, disk_warn, paged_kv_val) = {
            match worker.as_deref() {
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
                Some(ActiveWorker::StrictDual(_))=>(Some("ov59_abi2_private_dual"),"ov59_abi2_dual_greedy".into(),"ov59-v6-abi2".into(),Value::Null,json!({})),
                Some(ActiveWorker::InstalledWire3(_))=>(Some("ov59_wire3_installed_dual"),"ov59_wire3_dual_greedy".into(),"ov59-v6-wire3".into(),Value::Null,json!({})),
                Some(ActiveWorker::Exl3(ew)) => (
                    Some("crucible_exl3_win"),
                    ew.effective_spec_mode(),
                    "crucible-qwen4-gfx1151".into(),
                    Value::Null,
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
            ar.kv_hit_pct
        } else {
            lt.as_ref().and_then(|t| t.kv_hit_pct)
        };
        let native_info=if alive {match worker.as_deref(){
            Some(ActiveWorker::Fusion(f))=>f.native_info_receipt, _=>None
        }} else {None};
        let native_info_json=native_info.map(|i|json!({
            "context_tokens":i.context_tokens,"slots":i.slots,
            "slot_context_tokens":i.slot_context_tokens,"pool_tokens":i.pool_tokens,
            "mtp_available":i.mtp_available,"dflash2_available":i.dflash2_available,
            "sampling_supported":i.sampling_supported,
            "repeat_penalties_supported":i.repeat_penalties_supported,
            "source":"owned_worker_INFO"
        }));
        let ready_memory_receipt=if alive {match worker.as_deref(){
            Some(ActiveWorker::Fusion(f))=>f.ready_memory_receipt.map(|(at,m)|json!({
                "sampled_at_unix_ms":at,"source":"owned_worker_MEM_v1_ready",
                "device_current_bytes":m.device_current_bytes,"device_peak_bytes":m.device_peak_bytes,
                "registered_current_bytes":m.registered_current_bytes,
                "pinned_current_bytes":m.pinned_current_bytes,"pinned_peak_bytes":m.pinned_peak_bytes,
                "committed_current_bytes":m.committed_current_bytes,
                "hip_free_bytes":m.hip_free_bytes,"hip_total_bytes":m.hip_total_bytes,
                "hip_delta_bytes":m.hip_delta_bytes,"process_rss_bytes":m.process_rss_bytes,
                "process_locked_bytes":m.process_locked_bytes,
                "scope":"allocation_accounting_not_physical_ram_or_future_peak"
            })), _=>None
        }} else {None};
        let running_slots=if alive {worker.as_deref().map(|w|match w {ActiveWorker::Fusion(f)=>f.parallel_slots as usize,ActiveWorker::Basalt(_)|ActiveWorker::StrictDual(_)|ActiveWorker::InstalledWire3(_)|ActiveWorker::Exl3(_)=>1})} else {None};
        let adaptation_lab=worker.as_deref().and_then(|w|match w{
            ActiveWorker::Fusion(f)=>Some(f.capacity_lab_status()),_=>None});
        let host_capacity_json=crate::capacity_admission::sample_host_capacity().map(|h|json!({
            "source":format!("{:?}",h.source),"physical_total_bytes":h.total_physical,
            "physical_available_bytes":h.available_physical,"commit_limit_bytes":h.commit_limit,
            "commit_charged_bytes":h.commit_charged,"commit_available_bytes":h.commit_available(),
            "commit_is_windows_system_limit":h.source==crate::capacity_admission::HostSource::WindowsPerformanceInfo,
            "scope":"host_os_readback_not_hip_allocation"
        }));
        let sampling_runtime=native_info.map(|i|i.sampling_supported);
        let draft_runtime=native_info.map(|i|i.mtp_available||i.dflash2_available);
        let capabilities=json!({
            "sampling_supported":sampling_runtime.unwrap_or(false),
            "sampling_api_supported":true,
            "sampling_runtime_verified":sampling_runtime,
            "draft_telemetry_supported":draft_runtime.unwrap_or(false),
            "draft_telemetry_api_supported":true,
            "draft_backend_reported":draft_runtime,
            "expert_telemetry_supported": !self.control_plane_only() && mode == "egpu",
            "kv_reuse_supported": !self.control_plane_only() && mode!="dual_gguf" && (mode == "egpu" || prof.disk_kv_cache),
            "stop_sequences_supported": true,
            "tools_supported": alive && worker.as_ref().is_some_and(|w|w.grammar_lab_ready()),
            "native_tools_supported":alive && worker.as_ref().is_some_and(|w|w.grammar_lab_ready()),
            "native_tool_choice_modes":if alive && worker.as_ref().is_some_and(|w|w.grammar_lab_ready()){json!(["forced_single"])}else{json!([])},
            "tool_prompt_adapter":true,
            "json_mode_supported": alive && worker.as_ref().is_some_and(|w|w.grammar_lab_ready()),
            "json_native_streaming":alive && worker.as_ref().is_some_and(|w|w.grammar_lab_ready()),
            "json_object_post_validation":false,
            "vision_supported":alive && matches!(worker.as_deref(),Some(ActiveWorker::Fusion(f)) if f.vision_ready),
            "vision_requires_backend_validation":true,
            "video_input_supported": false,
            "anthropic_messages_supported": true,
            "count_tokens_supported":!self.control_plane_only(),
            "openai_responses_supported": true,
            "think_guard_supported": false, // standalone parser exists; no native forced-close receipt yet
            "fusion_version": ENGINE_VERSION,
            "fusion_engine_available": fusion_exe,
            "exl3_engine_available": resolve_exl3_exe(&self.inner.repo_root).is_some(),
            "v5_modes": ["auto", "exact_lowmem", "turbo"],
            "hardware_tier": hw_tier,
            "asymmetric_kv_supported": basalt_012,
            "concurrency_supported":running_slots.is_some_and(|n|n>1),
            "concurrency_scheduler_supported":true,
            "running_preemption_supported":crate::preemption_contract::LIVE_PREEMPTION_SUPPORTED,
            "running_preemption_reason":crate::preemption_contract::LIVE_PREEMPTION_REASON,
            "checkpoint_resume_protocol":Value::Null,
            "igpu_fast_cache_supported":false, // PLOAD_FAST is a thread count, not a fingerprint cache
            "thinking_max_codeblocks_supported":false, // no verified native guard consumption
            "dual_gguf_supported": crate::dual_gguf_launch::locate_verified_installed_wire3(&self.inner.repo_root).is_some() || (crate::dual_gguf_launch::DUAL_REAL_HARDWARE_QUALIFIED&&alive&&matches!(worker.as_deref(),Some(ActiveWorker::StrictDual(d)) if d.qualified_receipt())),
            "dual_gguf_hardware_qualified":crate::dual_gguf_launch::locate_verified_installed_wire3(&self.inner.repo_root).is_some() || crate::dual_gguf_launch::DUAL_REAL_HARDWARE_QUALIFIED,
            "dual_gguf_requires_local_explicit_launch":true,
            "dual_gguf_streaming_supported":false,
            "engine_label": lbl,
        });
        let disk_cache_launch=json!({
            "configured_quota_mib":prof.kv_disk_cache_mib,
            "worker_launch_quota_mib":worker.as_deref().filter(|_|alive).map(|w|match w{ActiveWorker::Fusion(f)=>if f.kvsnap_enabled{f.kvsnap_quota_mib}else{0},ActiveWorker::Basalt(b)=>b.cfg.conv_cache_disk_mib,ActiveWorker::StrictDual(_)|ActiveWorker::InstalledWire3(_)=>0,ActiveWorker::Exl3(e)=>e.cache_mib}),
            "runtime_quota_verified":false,
            "source":"configured_and_owned_worker_launch_args_not_native_readback"
        });
        let loading_err_str = self.inner.loading_error.lock().clone();
        let last_failure_diag = self.inner.last_failure.lock().clone();
        let lifecycle_state = crate::proc_diag::EngineLifecycleState::from_legacy_phase(
            phase,
            usize::from(ar.active),
            !loading_err_str.is_empty() && !alive && phase == "Failed",
        );
        let readiness = self.readiness_snapshot("");
        let memory_budget=json!({
            "status":"unknown","required_bytes":Value::Null,
            "host_capacity":host_capacity_json,"adaptation_lab":adaptation_lab,
            "reason":"backend has no complete weights+kv+workspace+draft+vision+transient peak plan",
            "native_info_receipt":native_info_json,
            "ready_memory_receipt":ready_memory_receipt
        });
        let mut status=json!({
            "engine": ENGINE_NAME,
            "version": ENGINE_VERSION,
            "status": st_code,
            "service_state": svc_state,
            "ready":alive,"owned_worker_present":worker.is_some(),"worker_process_alive":physical,"cleanup_unverified":uncertain,
            "driver_probe_cleanup_unverified":crate::telemetry::driver_probe_cleanup_unverified(),
            "loading_error": loading_err_str,
            "mode": mode,
            "backend_label": lbl,
            "backend": lbl,
            "capabilities": capabilities,
            "config": self.runtime_config(),
            "running_launch_config":if alive {running_profile.as_ref().map(|p|{
                let mut value=serde_json::to_value(p.runtime_config()).unwrap_or(Value::Null);
                if let Some(fields)=value.as_object_mut(){
                    fields.insert("source".into(),json!("owned_worker_launch_args_not_runtime_proof"));
                    fields.insert("profile_id".into(),json!(p.id));
                    if let Some(ActiveWorker::Exl3(ew))=worker.as_deref(){
                        fields.insert("exl3_effective".into(),ew.effective_launch_summary());
                    }
                }
                value
            }).unwrap_or(Value::Null)} else {Value::Null},
            "native_dual_receipt":if alive{match worker.as_deref(){Some(ActiveWorker::StrictDual(w))=>Some(w.status()),Some(ActiveWorker::InstalledWire3(w))=>Some(w.status()),_=>None}}else{None},
            "spec_mode": spec_mode,
            "mtp_launch_enabled": alive && match worker.as_deref(){Some(ActiveWorker::Fusion(f))=>f.draft_controls.spec_decode&&f.draft_mode!="off",_=>running_profile.as_ref().is_some_and(|p|p.spec_decode)},
            "native_draft_controls":if alive {match worker.as_deref(){Some(ActiveWorker::Fusion(f))=>f.draft_control_receipt(),_=>Value::Null}}else{Value::Null},
            "paged_kv": paged_kv_val,
            "dflash2_available": bound_df2.is_some()&&native_info.is_some_and(|i|i.dflash2_available),
            "dflash2_path": bound_df2.map(|p| p.to_string_lossy().into_owned()).unwrap_or_default(),
            "kv_session": self.inner.sessions.lock().summary(),
            "auto_policy": auto_policy,
            "active_profile_id": prof.id,
            "running_profile_id":running_profile.as_ref().filter(|_|alive).map(|p|&p.id),
            "running_profile_name":running_profile.as_ref().filter(|_|alive).map(|p|&p.name),
            "engine_generation":epoch,
            "control_plane_only":self.control_plane_only(),
            "native_workers_enabled":!self.control_plane_only(),
            "native_hardware_qualified":crate::config::NATIVE_HARDWARE_QUALIFIED,
            "native_hardware_hold":if crate::config::NATIVE_HARDWARE_QUALIFIED{None}else{Some(crate::config::NATIVE_HARDWARE_HOLD_REASON)},
            "storage_ready":self.storage_ready(),
            "lifecycle": if phase=="Ready" && ar.active {"Generating"} else {phase},
            "active_profile_name": prof.name,
            "app": app,
            "api_base_url": format!("http://{LOOPBACK_HOST}:{}/v1", self.inner.port),
            "egpu_detected":eg_detected,
            "egpu_available": hw_tier.egpu_available,
            "basalt_engine_available": basalt_v17 || basalt_012,
            "basalt_012_available": basalt_012,
            "active_egpu_kernel": active_kernel,
            "disk_cache_warning": disk_warn,
            "egpu_name": eg_name,
            "egpu_free_mib":hw["egpu"]["vram_free_mib"],
            "igpu_name": igpu_name,
            "ram_total_gib": ram_info.total_gib,
            "ram_tier": ram_info.tier,
            "ram_tier_source":ram_info.source,
            "memory_advisory": ram_info.advisory,
            "model_name": Path::new(&cur_model).file_name().and_then(|s| s.to_str()).unwrap_or(""),
            "model_path": cur_model,
            "max_ctx": self.active_context_window(),
            "configured_ctx": if prof.mode == "egpu" { prof.egpu_max_ctx } else { prof.igpu_max_ctx },
            "running_ctx":worker.as_ref().filter(|_|alive).map(|w|w.max_ctx()),
            "context_ceiling":CTX_1M, // legacy configuration maximum, not verified model support
            "configuration_context_ceiling":CTX_1M,
            "model_declared_context":if alive {model_declared_context} else {None},
            "prefill_chunk": worker.as_deref().and_then(|w| match w{ActiveWorker::Fusion(f)=>Some(f.chunk), ActiveWorker::Basalt(b)=>Some(b.cfg.prefill_limit.max(2048)),ActiveWorker::StrictDual(d)=>Some(d.chunk),ActiveWorker::InstalledWire3(d)=>Some(d.chunk),ActiveWorker::Exl3(e)=>Some(e.prefill_chunk)}),
            "disk_cache_launch": disk_cache_launch,
            "port": self.inner.port,
            "idle_seconds": hw["idle_seconds"],
            "context_used": hw["context_used"],
            "context_max": hw["context_max"],
            "last_timings": lt,
            "session_totals": tots,
            "active_request": ar,
            "requests":self.inner.requests.lock().values().map(|v|v.observed()).collect::<Vec<_>>(),
            "scheduler":worker.as_ref().and_then(|w|w.continuous_scheduler()).unwrap_or_else(||self.inner.scheduler.clone()).status(),
            "vision": self.get_vision_status_json(),
            // v5.0 fields from get_v5_status_fields()
            "engine_backend": engine_backend,
            "fusion_version": ENGINE_VERSION,
            "fusion_engine_available": fusion_exe,
            "v5_mode": v5_preset.mode,
            "v5_mode_label": v5_preset.label,
            "hardware_tier": hw_tier,
            "parallel_slots":running_slots,
            "memory_budget": memory_budget,
            "draft_mode": prof.igpu_mtp_mode,
            "draft_accept_pct": lt.as_ref().and_then(|t| t.draft_accept_pct),
            "cache_hit_pct": kv_hit_pct,
            "prefill_progress": prefill_progress,
        });
        status["concurrency_telemetry"] = {
            let sched = worker.as_ref().and_then(|w|w.continuous_scheduler()).unwrap_or_else(||self.inner.scheduler.clone()).status();
            let mut wt = if alive {
                match worker.as_deref() {
                    Some(ActiveWorker::Fusion(f)) => f.parallel_telemetry_json(),
                    Some(ActiveWorker::Basalt(b)) => b.parallel_telemetry_json(),
                    _ => json!({
                        "parallel_mechanism": "single_worker_serial_slot",
                        "worker_slots_configured": 1,
                        "busy_slots": 0,
                        "active_inflight_at_dispatch": 0,
                        "peak_inflight_observed": 0,
                        "batched_verify_calls": 0,
                        "batched_verify_avg_rows": 0.0,
                    }),
                }
            } else {
                json!({
                    "parallel_mechanism": "idle",
                    "worker_slots_configured": running_slots,
                    "busy_slots": 0,
                    "active_inflight_at_dispatch": 0,
                    "peak_inflight_observed": 0,
                    "batched_verify_calls": 0,
                    "batched_verify_avg_rows": 0.0,
                })
            };
            if let Some(obj) = wt.as_object_mut() {
                obj.insert("scheduler_active_requests".into(), json!(sched.active_count));
                obj.insert("scheduler_queued_requests".into(), json!(sched.queued_count));
                obj.insert("scheduler_max_concurrency".into(), json!(sched.max_concurrency));
            }
            wt
        };
        status["instance_id"] = json!(self.inner.instance_id);
        status["basalt_dual_gpu"] = if alive {
            match worker.as_deref() {
                Some(ActiveWorker::Basalt(bw)) => serde_json::to_value(bw.dual_gpu_telemetry()).unwrap_or(Value::Null),
                _ => Value::Null,
            }
        } else {
            Value::Null
        };
        status["last_basalt_dual_gpu"] = serde_json::to_value(self.inner.last_basalt_dual_gpu.lock().clone()).unwrap_or(Value::Null);
        status["lifecycle_state"] = json!(lifecycle_state.as_str());
        status["lifecycle_state_label"] = json!(lifecycle_state.label_zh());
        status["readiness"] = json!(readiness);
        status["last_failure_diag"] = json!(last_failure_diag);
        status["configured_profile_id"] = json!(prof.id);
        status["configured_mode"] = json!(prof.mode);
        status["running_mode"] = json!(running_profile.as_ref().filter(|_| alive).map(|_| mode.as_str()));
        status["active_ctx"] = json!(worker.as_ref().filter(|_| alive).map(|w| w.max_ctx()).unwrap_or_else(|| self.active_context_window()));
        status["sidecars"]=json!({"declarations":files.sidecar_declarations,"declared_dflash2_path":declared_df2,"native_model_cleanup_unverified":crate::worker_igpu::model_cleanup_unverified(),
            "running_verified_binding":if alive{match worker.as_deref(){Some(ActiveWorker::Fusion(f))=>f.model_binding_status(),_=>Value::Null}}else{Value::Null}});
        status["continuous_lab"]=json!(worker.as_ref().and_then(|w|w.continuous_caps()).map(|c|json!({
                "native_resident_slots":c.resident_slots(),"kernel_segments":c.kernel_segments(),
                "resident_pause_plain_only":c.resident_pause(),"physical_offload":c.offload(),
                "packed_sampling_launch_enabled":c.packed_sampling(),"packed_sampling_hardware_qualified":crate::worker_igpu::continuous_packed_sampling_real_hardware_qualified(),"packed_runtime_usage_verified":false,
                "current_plain_decode_can_pause":matches!(worker.as_deref(),Some(ActiveWorker::Fusion(f)) if f.draft_mode=="off"||!f.draft_controls.spec_decode),
                "hardware_qualified":crate::worker_igpu::continuous_real_hardware_qualified(),
                "offload_hardware_qualified":crate::worker_igpu::continuous_offload_real_hardware_qualified(),
                "offloaded_requests":worker.as_ref().map(|w|w.offloaded_count()).unwrap_or(0),
                "source":"owned_native_batchinfo_and_request_phase_readback"
            })));
        status
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(windows)]
    #[test]
    fn windows_cache_local_alias_does_not_enable_escape_or_dos_devices() {
        let ordinary=Path::new(r"C:\fixture\candidate\cache");
        let verbatim=Path::new(r"\\?\C:\fixture\candidate\cache");
        assert_eq!(EngineManager::cache_local_drive_spelling(ordinary).unwrap(),EngineManager::cache_local_drive_spelling(verbatim).unwrap());
        for bad in [r"\\server\share\cache",r"\\?\UNC\server\share\cache",r"C:cache",r"C:\fixture\..\other",r"C:\fixture\x:stream",r"\\?\C:\fixture\x. ",r"C:\fixture\CON.txt",r"C:\fixture\COM1"] {
            assert!(EngineManager::cache_local_drive_spelling(Path::new(bad)).is_err(),"accepted {bad}");
        }
    }
    #[test]
    fn cache_guard_requires_owned_candidate_and_stopped_lifecycle() {
        let dir=std::env::temp_dir().join(format!("maxnova-guard-test-{}",uuid::Uuid::new_v4()));
        let other=dir.join("other");let candidate=dir.join("candidate");
        std::fs::create_dir_all(&other).unwrap();std::fs::create_dir_all(&candidate).unwrap();
        let sentinel=other.join("sentinel.txt");std::fs::write(&sentinel,b"unrelated").unwrap();
        let mgr=EngineManager::new_at(candidate.clone(),18199,Some(candidate.join("config.json")));
        let mut prof=mgr.active_profile();prof.disk_kv_cache=true;prof.kv_cache_dir=other.to_string_lossy().into_owned();
        assert!(mgr.prepare_native_cache(&prof,"igpu","").is_err());
        mgr.save_profile_checked(&json!(prof),ProfileSaveGuard::Matches(json!(mgr.active_profile())),false,false).unwrap();assert_eq!(mgr.clear_kv_cache("all")["ok"],false);
        assert_eq!(std::fs::read(&sentinel).unwrap(),b"unrelated");
        prof.kv_cache_dir=candidate.join("kv-cache").to_string_lossy().into_owned();mgr.save_profile_checked(&json!(prof),ProfileSaveGuard::Matches(json!(mgr.active_profile())),false,false).unwrap();
        let lease=mgr.prepare_native_cache(&prof,"igpu","").unwrap().unwrap().0;
        assert!(lease.path().ends_with("kv-cache/gguf"));assert_eq!(mgr.clear_kv_cache("unknown")["ok"],false);
        assert!(mgr.cache_mutation_gate().is_ok());
        for phase in ["Validating","Loading","Ready","Generating","Stopping","Failed"] {
            mgr.inner.runtime.lock().phase=phase;
            assert_eq!(mgr.clear_kv_cache("all")["ok"],false);
            assert_eq!(mgr.evict_kv_cache(Some(1))["ok"],false);
        }
        mgr.inner.runtime.lock().phase="Stopped";mgr.inner.runtime.lock().cleanup_error=Some("not confirmed".into());
        assert_eq!(mgr.clear_kv_cache("all")["ok"],false);
        mgr.inner.runtime.lock().cleanup_error=None;
        let alien=lease.path().join("not-cache.txt");std::fs::write(&alien,b"keep").unwrap();
        assert!(mgr.prepare_native_cache(&prof,"igpu","").is_err());assert_eq!(mgr.clear_kv_cache("all")["ok"],false);assert_eq!(std::fs::read(&alien).unwrap(),b"keep");
        drop(lease);drop(mgr);std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn cache_expand_is_profile_bound_and_saved_without_native_allocation(){
        let root=std::env::temp_dir().join(format!("maxnova-quota-{}",uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        let cfg=root.join("config.json");
        let mgr=EngineManager::new_at(root.clone(),18199,Some(cfg.clone()));
        let a=mgr.active_profile();
        let mut b=a.clone();b.id="quota-other".into();b.name="Quota other".into();
        b.kv_disk_cache_mib=2048;b.egpu_conv_cache_disk_mib=2048;
        mgr.save_profile_checked(&json!(b),ProfileSaveGuard::Absent,false,false).unwrap();
        mgr.activate_profile(&b.id).unwrap();
        let before=std::fs::read(&cfg).unwrap();
        assert!(mgr.expand_kv_cache_for(32768,&a.id).is_err());
        assert!(mgr.expand_kv_cache_for(65537,&b.id).is_err());
        assert_eq!(std::fs::read(&cfg).unwrap(),before);
        let receipt=mgr.expand_kv_cache_for(8192,&b.id).unwrap();
        assert_eq!(receipt["active_profile_id"],b.id);assert_eq!(receipt["quota_mib"],8192);
        assert_eq!(receipt["egpu_conv_cache_disk_mib"],8192);assert_eq!(receipt["runtime_quota_verified"],false);
        let saved:crate::config::UserStore=serde_json::from_slice(&std::fs::read(&cfg).unwrap()).unwrap();
        assert_eq!(saved.profiles.iter().find(|p|p.id==a.id).unwrap().kv_disk_cache_mib,a.kv_disk_cache_mib);
        assert_eq!(saved.profiles.iter().find(|p|p.id==b.id).unwrap().kv_disk_cache_mib,8192);
        assert!(!mgr.is_running());drop(mgr);std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn engine_manager_status_json_has_all_required_v5_fields() {
        let dir=std::env::temp_dir().join(format!("maxnova-status-{}",uuid::Uuid::new_v4()));
        let mgr=EngineManager::new_at(dir.clone(),18098,Some(dir.join("profile.json")));
        let st = mgr.build_status_json();
        assert_eq!(st["engine"], "MaxNova");
        assert_eq!(st["version"], ENGINE_VERSION);
        assert_eq!(st["status"], "stopped");
        assert!(st.get("hardware_tier").is_some());
        assert!(st.get("auto_policy").is_some());
        assert!(st.get("capabilities").is_some());
        assert!(st.get("config").is_some());
        assert!(st["running_launch_config"].is_null());
        assert_eq!(st["capabilities"]["igpu_fast_cache_supported"],false);
        assert!(st.get("scheduler").is_some());
        assert!(st.get("vision").is_some());
        assert!(st.get("fusion_version").is_some());
        assert_eq!(st["context_ceiling"],json!(CTX_1M));
        assert_eq!(st["configuration_context_ceiling"],json!(CTX_1M));
        assert!(st["model_declared_context"].is_null());
        assert_eq!(st["capabilities"]["concurrency_supported"],false);
        assert_eq!(st["capabilities"]["concurrency_scheduler_supported"],true);
        assert_eq!(st["capabilities"]["running_preemption_supported"],false);
        assert!(st["capabilities"]["checkpoint_resume_protocol"].is_null());
        assert_eq!(st["capabilities"]["sampling_supported"],false);
        assert!(st["capabilities"]["sampling_runtime_verified"].is_null());
        assert_eq!(st["memory_budget"]["status"],"unknown");
        assert!(st["memory_budget"]["required_bytes"].is_null());
        assert!(st["memory_budget"]["ready_memory_receipt"].is_null());
    }

    #[test]
    fn persist_selection_accepts_exl3_and_activate_profile_clears_stale_state() {
        let dir = std::env::temp_dir().join(format!("maxnova-exl3-state-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let cfg = dir.join("config.json");
        let mgr = EngineManager::new_at(dir.clone(), 18099, Some(cfg));
        let orig_id = mgr.active_profile().id;
        mgr.persist_selection(&orig_id, "exl3", r"C:\models\exl3-test", None).unwrap();
        assert_eq!(mgr.active_profile().mode, "exl3");

        let mut p2 = mgr.active_profile();
        p2.id = "igpu-clean".into();
        p2.name = "iGPU clean".into();
        p2.mode = "igpu".into();
        p2.max_concurrency = 3;
        mgr.save_profile_checked(&json!(p2), ProfileSaveGuard::Absent, false, false).unwrap();
        *mgr.inner.active_mode.lock() = "egpu".into();
        mgr.activate_profile("igpu-clean").unwrap();
        assert_eq!(mgr.active_mode(), "igpu");
        assert_eq!(mgr.get_queue_status_json()["max_concurrency"], 3);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn telemetry_bug1_to_bug6_invariants() {
        // BUG-1: zero delta or invalid elapsed never fabricates prefill speed.
        assert_eq!(compute_prefill_tok_s(0, 0.05), None);
        assert_eq!(compute_prefill_tok_s(100, 0.0), None);
        assert_eq!(compute_prefill_tok_s(100, -1.0), None);
        assert_eq!(compute_prefill_tok_s(100, f64::NAN), None);
        assert_eq!(compute_prefill_tok_s(500, 0.5), Some(1000.0));

        // BUG-5: unknown cached stays None, known cached computes 1-decimal percentage immediately.
        assert_eq!(compute_kv_hit_pct(1000, None), None);
        assert_eq!(compute_kv_hit_pct(0, Some(0)), None);
        assert_eq!(compute_kv_hit_pct(1000, Some(996)), Some(99.6));

        let dir = std::env::temp_dir().join(format!("maxnova-tele-bugs-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let mgr = EngineManager::new_at(dir.clone(), 18099, Some(dir.join("config.json")));

        // Seed previous round timings with TTFT & kv hit.
        *mgr.inner.last_timings.lock() = Some(
            Timings::compute(100.0, 0.0, 500.0, 1000, 500, 26, 0, 0, 0, "mtp", "l0", "stop")
                .with_request_observation(
                    Instant::now() - Duration::from_millis(800),
                    Instant::now() - Duration::from_millis(800),
                    Some(Instant::now() - Duration::from_millis(200)),
                    None,
                ),
        );

        // Simulate active request in prefill with unknown cached_tokens and no first token yet.
        mgr.inner.requests.lock().insert(
            "req-1".into(),
            Inflight {
                token: RequestCancelHandle::new(),
                generation: mgr.engine_generation(),
                continuous: None,
                state: ActiveRequestState {
                    active: true,
                    request_id: "req-1".into(),
                    phase: "prefill".into(),
                    prompt_tokens: 1024,
                    prefill_total: 1024,
                    elapsed_ms: 2340.0,
                    ..Default::default()
                },
            },
        );
        // BUG-4: active request forces idle_seconds = 0 and exposes active_elapsed_s.
        let t = mgr.telemetry_v61();
        assert_eq!(t["idle_seconds"], 0);
        assert_eq!(t["active_elapsed_s"], 2.3);
        assert_eq!(t["speeds"]["active_elapsed_s"], 2.3);
        // BUG-5: unknown KV hit is null, never 0.0.
        assert!(t["speeds"]["cache_hit_pct"].is_null());
        // BUG-6: active prefill never leaks previous round's ttft_s.
        assert!(t["speeds"]["ttft_s"].is_null());
        assert!(t["speeds"]["last_ttft_s"].is_number());
        // BUG-1: active prefill with no progress is null, never fake speed.
        assert!(t["speeds"]["prefill_tok_s"].is_null());

        // BUG-3: decode_peak_tok_s >= decode_tok_s even before Done.
        {
            let mut all = mgr.inner.requests.lock();
            let ar = &mut all.get_mut("req-1").unwrap().state;
            ar.phase = "decode".into();
            ar.live_tg_tok_s = 62.4;
            ar.ttft_ms = Some(350.0);
        }
        let t2 = mgr.telemetry_v61();
        assert_eq!(t2["speeds"]["decode_tok_s"], 62.4);
        assert!(t2["speeds"]["decode_peak_tok_s"].as_f64().unwrap() >= 62.4);
        assert_eq!(t2["speeds"]["ttft_s"], 0.35);

        // BUG-4: removing active request lets idle_seconds return to normal.
        mgr.inner.requests.lock().remove("req-1");
        let t3 = mgr.telemetry_v61();
        assert!(t3["active_elapsed_s"].is_null());
        assert_eq!(t3["speeds"]["ttft_s"], t3["speeds"]["last_ttft_s"]);

        // Timings::with_known_cached preserves None instead of fabricating 0%.
        let unk = Timings::compute(0.0, 0.0, 100.0, 500, 0, 10, 0, 0, 0, "serial", "none", "stop")
            .with_known_cached(None, None);
        assert_eq!(unk.kv_hit_pct, None);
        assert_eq!(unk.prefill_tok_s, 0.0);

        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[path = "engine_v61.rs"]
mod engine_v61;
pub use engine_v61::classify_model_format;

#[cfg(test)]
#[path = "lane_core_tests.rs"]
mod cpu_tests;

#[cfg(all(test,target_os="linux"))]
#[path = "dual_gguf_manager_tests.rs"]
mod dual_manager_tests;

#[cfg(all(test,target_os="linux"))]
#[path="model_selection_tests.rs"]
mod model_selection_tests;
