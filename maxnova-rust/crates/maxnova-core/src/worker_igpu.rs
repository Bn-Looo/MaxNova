//! Native `MaxNovaFusionWorker` driving `maxnova-igpu-engine.exe` over loopback TCP.
//! Mirrors `mte_server.py::MaxNovaFusionWorker` completely:
//! - Independent child process guarded by Windows `JobGuard`
//! - Injects TheRock HIP runtime DLL dir into child `PATH` ONLY (never global PATH)
//! - Attaches only model-bound verified `--vision-tower <mmproj>`
//! - Supports `PING`, `INFO`, `INFO META`, `MEM`, `WEIGHTS`, `KVSTAT`, `KVDIAG`, `KVSYNC`
//! - Supports `GEN` streaming + binary `VIMG` float32 frames (`0x56494D31`) + `X <req_id>` cancel
//! - Parses `KV_MISS_DIAG` & `KV_PAGED` from stderr
//! - Adaptive per-request `drafter=4` (temp >= 0.3 && sample) vs `drafter=2` (greedy / low-temp)

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::cache::{parse_kv_paged_line,NativeCacheLease};
use crate::config::{resolve_v5_mode, V5ModePreset};
use crate::job::{spawn_owned, stop_owned, JobGuard};
use crate::models::discover_hip_runtime_dirs;
use crate::model_sidecars::{self,SidecarPolicy,RequestMode,VerifiedSidecars};
use crate::policy::choose_fusion_drafter;
use crate::model_budget::{InfoReceipt, MemReceipt};

#[path = "worker_igpu_grammar_lab.rs"]
pub mod grammar_lab;
#[path = "worker_igpu_grammar_transport.rs"]
mod grammar_transport;
pub use grammar_transport::LabJsonResult;
pub fn validate_native_grammar(grammar:grammar_lab::LabGrammar<'_>)->anyhow::Result<()>{grammar_transport::validate_contract(grammar)}
pub fn validate_native_grammar_output(grammar:grammar_lab::LabGrammar<'_>,text:&str)->anyhow::Result<()>{grammar_transport::validate_output_contract(grammar,text)}
#[path = "worker_igpu_capacity.rs"]
mod capacity_worker;
#[path="worker_continuous_lab.rs"]
mod continuous_transport;
pub use continuous_transport::{BatchCapabilities,BatchPhase,BatchRequestControl};
/// Exactly the same role policy is used before retiring an old manager
/// worker and inside the new direct worker (no alternate auto-discovery).
pub(crate) fn fusion_sidecar_policy(draft_mode:&str,spec_decode:bool,grammar:bool,continuous:bool)->SidecarPolicy{
    let draft=if spec_decode{draft_mode}else{"off"};
    let mtp=if grammar{RequestMode::Disabled}else{match draft{"mtp"|"1"|"4"=>RequestMode::Required,"auto" if !continuous=>RequestMode::IfBound,_=>RequestMode::Disabled}};
    let dflash2=if grammar||continuous{RequestMode::Disabled}else{match draft{"dflash2"|"2"=>RequestMode::Required,"auto"=>RequestMode::IfBound,_=>RequestMode::Disabled}};
    SidecarPolicy{external_ple:!grammar,external_mtp:!grammar&&!continuous,mtp,dflash2,
        vision:if grammar||continuous{RequestMode::Disabled}else{RequestMode::IfBound}}
}
pub(crate) fn check_bound_sidecar_policy(lease:&VerifiedSidecars,policy:&SidecarPolicy)->anyhow::Result<()> {
    anyhow::ensure!(policy.external_ple||lease.ple_path().is_none(),"selected route forbids an external PLE table");
    anyhow::ensure!(!lease.external_ple_required||lease.ple_path().is_some(),"required external PLE table not bound");
    anyhow::ensure!(policy.external_mtp||lease.mtp_path().is_none(),"selected route forbids external MTP");
    let allowed=|mode:&RequestMode,present:bool|match mode{RequestMode::Required=>present,RequestMode::Disabled=>!present,RequestMode::IfBound=>true};
    anyhow::ensure!(allowed(&policy.dflash2,lease.dflash2_path().is_some()),"DFlash2 binding contradicts selected draft policy");
    anyhow::ensure!(allowed(&policy.vision,lease.mmproj_path().is_some()),"vision binding contradicts selected route policy");
    anyhow::ensure!(!matches!(policy.mtp,RequestMode::Required)||lease.embedded_mtp||lease.mtp_path().is_some(),"explicit MTP lacks bound/embedded weights");
    anyhow::ensure!(!matches!(policy.mtp,RequestMode::Disabled)||lease.mtp_path().is_none(),"route disables external MTP");
    Ok(())
}
// An uncertain owned Job must not release the last Windows read-only file
// lease even when a direct public worker object is dropped, nor start another
// native worker in this process. Retain only failed exact lease identities.
fn uncertain_model_leases()->&'static Mutex<Vec<Arc<VerifiedSidecars>>>{
    static LEASES:std::sync::OnceLock<Mutex<Vec<Arc<VerifiedSidecars>>>>=std::sync::OnceLock::new();
    LEASES.get_or_init(||Mutex::new(Vec::new()))
}
fn retain_uncertain_model_lease(lease:&Arc<VerifiedSidecars>){let mut all=uncertain_model_leases().lock();if !all.iter().any(|v|Arc::ptr_eq(v,lease)){all.push(lease.clone());}}
pub(crate) fn model_cleanup_unverified()->bool{!uncertain_model_leases().lock().is_empty()}

#[derive(Debug,Clone,Copy)]
pub(crate) struct ContinuousLaunch {pub slots:u32,pub pool_tokens:u32,pub exe_sha256:[u8;32],pub offload:bool,pub packed_sampling:bool}

pub(crate) fn verify_continuous_exe(exe:&Path,project:&Path,expected:[u8;32])->anyhow::Result<PathBuf>{
    use sha2::{Digest,Sha256};
    let exe=exe.canonicalize()?;
    let project=project.canonicalize()?;
    anyhow::ensure!(exe.starts_with(&project)&&
        exe.file_name().and_then(|x|x.to_str())==Some("maxnova-igpu-engine-r6-continuous-lab.exe")&&
        exe.parent().and_then(|x|x.file_name()).and_then(|x|x.to_str())==Some("bin")&&
        exe.parent().and_then(|x|x.parent()).and_then(|x|x.file_name()).and_then(|x|x.to_str())==
        Some("continuous-batch-lab"),"requires the dedicated candidate LAB binary inside the owned project");
    anyhow::ensure!(expected.iter().any(|v|*v!=0),"missing trusted continuous LAB build SHA256");
    let mut file=std::fs::File::open(&exe)?;
    let m=file.metadata()?;
    anyhow::ensure!(m.is_file()&&m.len()>0&&m.len()<=1024*1024*1024,"invalid LAB executable size");
    let mut h=Sha256::new();let mut read=0u64;let mut buf=[0u8;65536];
    loop{
        let n=file.read(&mut buf)?;if n==0{break;}
        read=read.checked_add(n as u64).ok_or_else(||anyhow::anyhow!("LAB executable size overflow"))?;
        anyhow::ensure!(read<=m.len(),"LAB executable changed during verification");
        h.update(&buf[..n]);
    }
    let got:[u8;32]=h.finalize().into();
    anyhow::ensure!(read==m.len()&&got==expected,"continuous LAB executable SHA256 mismatch");
    Ok(exe)
}
pub(crate) fn continuous_real_hardware_qualified()->bool { false } // explicit current HOLD, no env override
pub(crate) fn continuous_offload_real_hardware_qualified()->bool { false } // separate checkpoint quality/device gate
pub(crate) fn continuous_packed_sampling_real_hardware_qualified()->bool { false } // separate real KL/throughput/device gate
fn continuous_info_receipt(info:&str,cap:BatchCapabilities,ctx:u32,c:ContinuousLaunch)->anyhow::Result<InfoReceipt>{
    let i=InfoReceipt::parse_with_slot_limit(info,cap.resident_slots())
        .ok_or_else(||anyhow::anyhow!("continuous LAB INFO receipt invalid"))?;
    anyhow::ensure!(cap.resident_slots()==c.slots&&cap.offload()==c.offload&&cap.packed_sampling()==c.packed_sampling&&i.slots==c.slots&&i.context_tokens==ctx&&
        i.slot_context_tokens==ctx&&i.pool_tokens==u64::from(c.pool_tokens),
        "native LAB actual slots/context/shared pool differ from requested budget");
    Ok(i)
}


pub const VIMG_MAGIC: u32 = 0x5649_4D31; // "VIM1"

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct FusionSamplingParams {
    pub sample: bool,
    pub temp: f64,
    pub top_k: i32,
    pub top_p: f64,
    pub min_p: f64,
    pub seed: u64,
    pub seeded: bool,
    pub presence: f64,
    pub frequency: f64,
    pub llama_penalties: bool,
    pub repeat_last_n: i32,
    pub repeat_penalty: f64,
    pub logprobs: bool,
    pub enable_thinking: bool,
    pub mrope_grids: Vec<(u32, u32, u32)>,
    pub vimg_frames: Vec<Vec<u8>>,
}

#[derive(Debug, Clone)]
pub enum FusionStreamEvent {
    Prefill { total: u64, cached: u64 },
    Token { token_id: i32, logprob: f64 },
    Done(FusionDoneInfo),
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct FusionDoneInfo {
    pub ok: bool,
    pub req_id: u64,
    pub reason: String,
    pub n_prompt: u64,
    pub n_gen: u64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub drafter: i32,
    pub rounds: u64,
    pub commit: u64,
    pub n_cached: u64,
    pub proposed: u64,
    pub ng_rounds: u64,
    pub ng_proposed: u64,
    pub ng_accepted: u64,
}

/// Pack a single binary `VIMG` frame: magic (`0x56494D31`) + u32 n_patches + u64 n_bytes + payload.
pub fn pack_vimg_frame_bytes(raw_f32_bytes: &[u8]) -> Vec<u8> {
    let n_floats = raw_f32_bytes.len() / 4;
    let n_patches = (n_floats / 1536) as u32;
    let mut buf = Vec::with_capacity(16 + raw_f32_bytes.len());
    buf.extend_from_slice(&VIMG_MAGIC.to_le_bytes());
    buf.extend_from_slice(&n_patches.to_le_bytes());
    buf.extend_from_slice(&(raw_f32_bytes.len() as u64).to_le_bytes());
    buf.extend_from_slice(raw_f32_bytes);
    buf
}

fn fmt_g9(v: f64) -> String {
    format!("{v:.9}")
        .trim_end_matches('0')
        .trim_end_matches('.')
        .to_string()
}

/// Build exact `GEN ...` command line matching `igpu-fusion/src/api/engine_client.cpp`.
pub fn build_fusion_gen_request(
    req_id: u64,
    max_tokens: u32,
    eos_ids: &[i32],
    prompt_ids: &[i32],
    drafter: i32,
    s: &FusionSamplingParams,
) -> String {
    use std::fmt::Write as _;
    let cap = 128 + (eos_ids.len() + prompt_ids.len()).saturating_mul(7) + s.mrope_grids.len().saturating_mul(24);
    let mut out = String::with_capacity(cap);
    let _ = write!(out, "GEN {req_id} {max_tokens} {}", eos_ids.len());
    for e in eos_ids {
        let _ = write!(out, " {e}");
    }
    let _ = write!(out, " {}", prompt_ids.len());
    for t in prompt_ids {
        let _ = write!(out, " {t}");
    }
    if drafter >= 0 {
        let _ = write!(out, " {drafter}");
    }
    if s.sample && s.temp > 0.0 {
        let _ = write!(
            out,
            " SAMPLE {} {} {} {} {}",
            fmt_g9(s.temp),
            s.top_k,
            fmt_g9(s.top_p),
            fmt_g9(s.min_p),
            s.seed
        );
        if s.seeded {
            out.push_str(" SEEDED");
        }
    }
    if s.presence.abs() > 0.0 || s.frequency.abs() > 0.0 {
        let _ = write!(out, " PENALTY {} {}", fmt_g9(s.presence), fmt_g9(s.frequency));
    }
    if s.llama_penalties {
        let _ = write!(out, " REPEAT {} {}", s.repeat_last_n, fmt_g9(s.repeat_penalty));
    }
    if s.logprobs {
        out.push_str(" LOGPROBS");
    }
    if !s.mrope_grids.is_empty() {
        let _ = write!(out, " MROPE {}", s.mrope_grids.len());
        for (gt, gh, gw) in &s.mrope_grids {
            let _ = write!(out, " {gt} {gh} {gw}");
        }
    }
    if !s.vimg_frames.is_empty() {
        let _ = write!(out, " VIMG {}", s.vimg_frames.len());
    }
    out.push('\n');
    out
}

/// Experimental native wire constructor; no ordinary generator calls this.
/// Receipt must come from JINFO on the CURRENT owned worker. No public API
/// or production capability uses this until real model/worker gates pass.
pub fn build_fusion_grammar_lab_request(
    receipt: &grammar_lab::LabReceipt,
    req_id: u64,
    max_tokens: u32,
    prompt_ids: &[i32],
    sampling: &FusionSamplingParams,
    grammar: grammar_lab::LabGrammar<'_>,
) -> anyhow::Result<String> {
    if sampling.enable_thinking || sampling.logprobs ||
        !sampling.mrope_grids.is_empty() || !sampling.vimg_frames.is_empty() {
        anyhow::bail!("JGEN lab requires text-only non-thinking serial generation");
    }
    let base=build_fusion_gen_request(req_id,max_tokens,&receipt.eos_ids(),prompt_ids,0,sampling);
    grammar_lab::build_lab_request(receipt,&base,grammar).map_err(|e| anyhow::anyhow!(e))
}

pub fn parse_fusion_done_line(line: &str) -> FusionDoneInfo {
    let toks: Vec<&str> = line.trim().split_whitespace().collect();
    if toks.len() < 3 || toks[0] != "D" {
        return FusionDoneInfo {
            ok: false,
            reason: "error".into(),
            ..Default::default()
        };
    }
    let u = |i: usize| toks.get(i).and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
    let f = |i: usize| toks.get(i).and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
    let iv = |i: usize| toks.get(i).and_then(|s| s.parse::<i32>().ok()).unwrap_or(0);
    let raw_reason = toks[2].trim().to_ascii_lowercase();
    let norm_reason = match raw_reason.as_str() {
        "stop" | "done" | "eos" => "stop".to_string(),
        "length" | "max_tokens" => "length".to_string(),
        "tool_calls" | "tool_use" => "tool_calls".to_string(),
        "cancel" | "cancelled" => "cancel".to_string(),
        other => other.to_string(),
    };
    FusionDoneInfo {
        ok: true,
        req_id: u(1),
        reason: norm_reason,
        n_prompt: u(3),
        n_gen: u(4),
        prefill_ms: f(5),
        decode_ms: f(6),
        drafter: iv(7),
        rounds: u(8),
        commit: u(9),
        n_cached: u(10),
        proposed: u(11),
        ng_rounds: u(12),
        ng_proposed: u(13),
        ng_accepted: u(14),
    }
}

fn parse_runtime_info(line: &str)->anyhow::Result<(u32,u32)> {
    let f:Vec<_>=line.split_whitespace().collect();
    if f.first()!=Some(&"I") || f.len()<12 {anyhow::bail!("INFO 缺少运行时上下文或槽位读回");}
    let ctx:u32=f[3].parse()?; let slots:u32=f[10].parse()?;
    if ctx==0 || !(1..=8).contains(&slots){anyhow::bail!("INFO 运行时上下文或槽位无效");}
    Ok((ctx,slots))
}

// Prevent two simultaneous candidate workers in this process selecting
// the same unbound port between probe and native bind. The real OS probe
// stays open until immediately before spawn, and the logical reservation
// lives until confirmed owned Job exit. External processes can still race
// the unavoidable cross-process bind gap: existing exact peer PID check
// remains mandatory and fails closed, never sends a model request to them.
fn owned_ports()->&'static Mutex<std::collections::BTreeSet<u16>>{
    static PORTS:std::sync::OnceLock<Mutex<std::collections::BTreeSet<u16>>>=std::sync::OnceLock::new();
    PORTS.get_or_init(||Mutex::new(std::collections::BTreeSet::new()))
}
struct OwnedPortLease{port:u16,probe:Option<TcpListener>,release:bool}
impl OwnedPortLease {
    fn reserve(preferred:u16)->anyhow::Result<Self>{
        let mut used=owned_ports().lock();
        // Keep the skipped OS sockets open inside this bounded selection
        // loop so OS ephemeral allocation cannot choose the same skip twice.
        let mut skipped=Vec::new();
        for attempt in 0..33 {
            let requested=if attempt==0&&!used.contains(&preferred){preferred}else{0};
            let listener=match TcpListener::bind(("127.0.0.1",requested)){Ok(v)=>v,Err(_) if requested!=0=>continue,Err(e)=>return Err(e.into())};
            let port=listener.local_addr()?.port();
            if used.insert(port){return Ok(Self{port,probe:Some(listener),release:true});}
            skipped.push(listener);
        }
        anyhow::bail!("could not reserve a distinct owned loopback port")
    }
    fn release_probe_for_spawn(&mut self){let _=self.probe.take();}
    fn retain_on_unverified_exit(&mut self){self.release=false;}
}
impl Drop for OwnedPortLease{
    fn drop(&mut self){let _=self.probe.take();if self.release{owned_ports().lock().remove(&self.port);}}
}

// Native r6 51_host_cfg.inc parses MAX_GB with atof()*1073741824.0.
// MiB/1024 is exactly representable (denominator 2^10); ten decimal places
// are sufficient for every integral MiB, including less than 1 GiB.
const CACHE_CONTROL_KEYS:[&str;3]=["QWENOX_KVSNAP","QWENOX_KVSNAP_DIR","QWENOX_KVSNAP_MAX_GB"];
fn cache_control_key(key:&std::ffi::OsStr)->bool {
    key.to_str().is_some_and(|s|CACHE_CONTROL_KEYS.iter().any(|k|s.eq_ignore_ascii_case(k)))
}
#[derive(Debug,Clone,PartialEq,Eq)]
struct CacheLaunchSettings {enabled:bool,quota_mib:u32,dir:String}
impl CacheLaunchSettings {
    fn from_config(enabled:bool,quota_mib:u32,dir:&str,lab:bool)->anyhow::Result<Self> {
        // The laboratory binary is stricter than normal startup, and disabled
        // or zero-quota settings never inherit the default native directory.
        if lab || !enabled || quota_mib==0 {return Ok(Self{enabled:false,quota_mib:0,dir:String::new()});}
        anyhow::ensure!(quota_mib<=65536,"disk KV cache quota exceeds 65536 MiB");
        let path=Path::new(dir);
        anyhow::ensure!(!dir.contains('\0') && path.is_absolute() && path.components().all(|c|!matches!(c,std::path::Component::ParentDir|std::path::Component::CurDir)),"enabled disk KV cache requires an absolute owned path");
        Ok(Self{enabled:true,quota_mib,dir:dir.into()})
    }
    fn verify_directory(&self)->anyhow::Result<()> {
        if !self.enabled{return Ok(());}
        // The manager holds a verified NativeCacheLease. Do not create a
        // fallback directory here; an absent/replaced path fails the launch.
        let metadata=std::fs::symlink_metadata(&self.dir)?;
        anyhow::ensure!(metadata.is_dir()&&!metadata.file_type().is_symlink(),"disk KV cache directory unavailable or linked");
        #[cfg(windows)] {
            use std::os::windows::fs::MetadataExt;
            anyhow::ensure!(metadata.file_attributes()&0x400==0,"disk KV cache directory is a reparse point");
        }
        Ok(())
    }
    fn env(&self)->[(&'static str,String);3] {
        [(CACHE_CONTROL_KEYS[0],if self.enabled{"1"}else{"0"}.into()),
         (CACHE_CONTROL_KEYS[1],self.dir.clone()),
         (CACHE_CONTROL_KEYS[2],format!("{:.10}",f64::from(self.quota_mib)/1024.0))]
    }
    fn apply(&self,cmd:&mut Command,inherited:impl IntoIterator<Item=std::ffi::OsString>) {
        // On Windows Command env keys compare case-insensitively, whereas the
        // build_env overlay's BTreeMap is case sensitive. Remove inherited and
        // already staged aliases, then apply the three authoritative controls
        // LAST. On Unix aliases are also removed, avoiding misleading receipts.
        let staged=cmd.get_envs().map(|(k,_)|k.to_os_string()).collect::<Vec<_>>();
        for key in inherited.into_iter().chain(staged) {
            if cache_control_key(&key){cmd.env_remove(key);}
        }
        for key in CACHE_CONTROL_KEYS{cmd.env_remove(key);}
        for (key,val) in self.env(){cmd.env(key,val);}
    }
}

/// Exact launch/request controls for r6. The worker's native INFO and DONE
/// receipts, not these requested booleans, prove runtime draft availability/use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FusionDraftControls {
    pub spec_decode: bool,
    pub prompt_lookup: bool,
    pub draft_graph: bool,
}
const DRAFT_CONTROL_KEYS:[&str;11]=[
    "QWENOX_NOSPEC","QWENOX_NOSPEC_SAMPLE","QWENOX_DF2_LOOKUP","QWENOX_DF2_SAMPLE_LOOKUP",
    "QWENOX_DF2_WIDE_COPY","QWENOX_JOINT","QWENOX_JOINT_SAMPLED","QWENOX_MGRAPH","QWENOX_DF2_GRAPH","QWENOX_DFLASH2","QWENOX_DRAFTER",
];
fn managed_draft_key(k:&str)->bool {DRAFT_CONTROL_KEYS.iter().any(|name|k.eq_ignore_ascii_case(name))}
impl FusionDraftControls {
    fn flags(self)->Vec<(&'static str,String)> {
        let mut v=Vec::new();
        if !self.spec_decode {v.push(("QWENOX_NOSPEC","1".into()));v.push(("QWENOX_NOSPEC_SAMPLE","1".into()));}
        let lookup=if self.spec_decode&&self.prompt_lookup {"1"} else {"0"};
        for k in ["QWENOX_DF2_LOOKUP","QWENOX_DF2_SAMPLE_LOOKUP","QWENOX_DF2_WIDE_COPY","QWENOX_JOINT","QWENOX_JOINT_SAMPLED"] {v.push((k,lookup.into()));}
        let graph=if self.spec_decode&&self.draft_graph {"1"} else {"0"};
        for k in ["QWENOX_MGRAPH","QWENOX_DF2_GRAPH"] {v.push((k,graph.into()));}
        v
    }
    fn request_drafter(self,requested:i32)->i32 {
        if !self.spec_decode {return 0;}
        if self.prompt_lookup {return requested;}
        // 3 is ngram-only, 4 is MTP+ngram chain. Explicitly remove all lookup
        // proposals when disabled, while preserving pure MTP in chain mode.
        match requested {3=>0,4=>1,n=>n}
    }
}
// Model/backend parameters are not an OS service environment. Never
// consume old engine/preset/experiment values inherited from a launcher,
// including case aliases on Windows. Do not change the parent environment.
fn owned_launch_env_key(k:&std::ffi::OsStr)->bool{
    let name=k.to_string_lossy().to_ascii_uppercase();
    name.starts_with("QWENOX_")||name.starts_with("MAXNOVA_")||name=="MTE_SIMULATE_TOTAL_RAM_GIB"
}
fn apply_owned_launch_env(cmd:&mut Command,env:&[(String,String)],inherited:impl IntoIterator<Item=std::ffi::OsString>){
    let staged=cmd.get_envs().map(|(k,_)|k.to_os_string()).collect::<Vec<_>>();
    for k in inherited.into_iter().chain(staged){if owned_launch_env_key(&k){cmd.env_remove(k);}}
    cmd.envs(env.iter().cloned());
}

#[derive(Debug, Clone)]
pub struct FusionWorkerConfig {
    pub exe: PathBuf,
    pub model: PathBuf,
    pub repo_root: PathBuf,
    pub scan_dirs: Vec<PathBuf>,
    pub max_ctx: u32,
    pub chunk: u32,
    pub preferred_port: u16,
    pub v5_mode: String,
    pub draft_mode: String,
    pub draft_controls: FusionDraftControls,
    pub parallel_slots: u32,
    pub kv_paged: bool,
    pub kvsnap_enabled: bool,
    pub kvsnap_quota_mib: u32,
    pub kvsnap_dir: String,
    pub cvec_path: String,
    pub cvec_mode: String,
    pub cvec_scale: f64,
    pub cvec_layers: String,
}

pub struct MaxNovaFusionWorker {
    pub exe: PathBuf,
    pub model: PathBuf,
    pub max_ctx: u32,
    pub chunk: u32,
    pub host: String,
    pub port: u16,
    pub v5_profile: V5ModePreset,
    pub draft_mode: String,
    pub draft_controls: FusionDraftControls,
    pub parallel_slots: u32,
    pub kv_paged: bool,
    pub kv_quant: String,
    pub kvsnap_enabled: bool,
    pub kvsnap_quota_mib: u32,
    pub kvsnap_dir: String,
    pub cvec_path: String,
    pub cvec_mode: String,
    pub cvec_scale: f64,
    pub cvec_layers: String,
    pub vision_tower_path: Option<PathBuf>,
    pub vision_ready:bool,
    pub vision_e2e_verified: Arc<AtomicBool>,
    pub native_info_receipt: Option<InfoReceipt>,
    pub ready_memory_receipt: Option<(u64, MemReceipt)>,
    pub active_spec_mode: Arc<Mutex<String>>,
    pub last_kv_miss_diag: Arc<Mutex<String>>,
    pub paged_kv: Arc<Mutex<BTreeMap<String, serde_json::Value>>>,
    pub stderr_tail: Arc<Mutex<VecDeque<String>>>,
    active_inflight: Arc<AtomicUsize>,
    peak_inflight: Arc<AtomicUsize>,
    batched_verify_calls: Arc<AtomicU64>,
    batched_verify_avg_rows_bits: Arc<AtomicU64>,
    proc: Mutex<Option<Child>>,
    _job: Mutex<Option<JobGuard>>,
    stopped: Mutex<Option<Result<(),String>>>,
    _stderr_thread: Mutex<Option<JoinHandle<()>>>,
    req_seq: AtomicU64,
    grammar_artifacts:Mutex<Option<Arc<grammar_transport::LabArtifacts>>>,
    capacity_state:Mutex<capacity_worker::State>,
    continuous_launch:Option<ContinuousLaunch>,
    continuous_capability:Mutex<Option<BatchCapabilities>>,
    continuous_scheduler:Mutex<Option<crate::scheduler::NovaConcurrentScheduler>>,
    continuous_controls:Mutex<BTreeMap<String,(i8,Arc<BatchRequestControl>)>>,
    native_cache_lease:Option<Arc<NativeCacheLease>>,
    owned_port:Mutex<Option<OwnedPortLease>>,
    model_sidecars:Mutex<Option<Arc<VerifiedSidecars>>>,
    #[cfg(test)] cpu_fixture_launch:bool,
    repo_root: PathBuf,
}

pub(crate) struct ContinuousRegistration<'a>{
    worker:&'a MaxNovaFusionWorker,id:String,control:Arc<BatchRequestControl>,victim:Option<Arc<BatchRequestControl>>,
}
impl Drop for ContinuousRegistration<'_>{
    fn drop(&mut self){
        let mut map=self.worker.continuous_controls.lock();
        if map.get(&self.id).is_some_and(|(_,c)|Arc::ptr_eq(c,&self.control)){map.remove(&self.id);}
        // Only undo the automatic action belonging to this urgent task.
        // Explicit user pause/spill/cancel must survive its completion.
        if let Some(c)=self.victim.take(){c.resume_auto_spill();}
    }
}
impl MaxNovaFusionWorker {
    pub fn new(cfg: FusionWorkerConfig) -> Self {
        let v5_profile = resolve_v5_mode(&cfg.v5_mode);
        let dm = cfg.draft_mode.trim().to_ascii_lowercase();
        let draft_mode = if !cfg.draft_controls.spec_decode {"off".into()} else if matches!(dm.as_str(), "auto" | "dflash2" | "mtp" | "off" | "1" | "2" | "3" | "4") {
            dm
        } else {
            "auto".into()
        };
        Self {
            exe: cfg.exe,
            model: cfg.model,
            max_ctx: cfg.max_ctx.max(2048),
            chunk: cfg.chunk.max(512),
            host: "127.0.0.1".into(),
            port: if cfg.preferred_port == 0 { 8730 } else { cfg.preferred_port },
            v5_profile,
            draft_mode: draft_mode.clone(),
            draft_controls: FusionDraftControls{spec_decode:cfg.draft_controls.spec_decode&&draft_mode!="off",..cfg.draft_controls},
            parallel_slots: cfg.parallel_slots.clamp(1, 8),
            kv_paged: cfg.kv_paged,
            kv_quant: "q8v4".into(),
            kvsnap_enabled: cfg.kvsnap_enabled,
            kvsnap_quota_mib: cfg.kvsnap_quota_mib,
            kvsnap_dir: cfg.kvsnap_dir,
            cvec_path: cfg.cvec_path,
            cvec_mode: if cfg.cvec_mode.eq_ignore_ascii_case("add") { "add".into() } else { "project".into() },
            cvec_scale: if cfg.cvec_scale.is_finite() && cfg.cvec_scale > 0.0 { cfg.cvec_scale.clamp(0.05, 10.0) } else { 1.0 },
            cvec_layers: cfg.cvec_layers.trim().to_string(),
            vision_tower_path: None,
            vision_ready:false,
            vision_e2e_verified: Arc::new(AtomicBool::new(false)),
            native_info_receipt:None,
            ready_memory_receipt:None,
            active_spec_mode: Arc::new(Mutex::new(draft_mode)),
            last_kv_miss_diag: Arc::new(Mutex::new(String::new())),
            paged_kv: Arc::new(Mutex::new(BTreeMap::new())),
            stderr_tail: Arc::new(Mutex::new(VecDeque::with_capacity(80))),
            active_inflight: Arc::new(AtomicUsize::new(0)),
            peak_inflight: Arc::new(AtomicUsize::new(0)),
            batched_verify_calls: Arc::new(AtomicU64::new(0)),
            batched_verify_avg_rows_bits: Arc::new(AtomicU64::new(0.0_f64.to_bits())),
            proc: Mutex::new(None),
            _job: Mutex::new(None),
            stopped:Mutex::new(None),
            _stderr_thread: Mutex::new(None),
            req_seq: AtomicU64::new(0),
            grammar_artifacts:Mutex::new(None),
            capacity_state:Mutex::new(capacity_worker::State::default()),
            continuous_launch:None,
            continuous_capability:Mutex::new(None),
            continuous_scheduler:Mutex::new(None),
            continuous_controls:Mutex::new(BTreeMap::new()),
            native_cache_lease:None,
            owned_port:Mutex::new(None),
            model_sidecars:Mutex::new(None),
            #[cfg(test)] cpu_fixture_launch:false,
            repo_root: cfg.repo_root,
        }
    }

    /// Returns `true` only after a real inference request carrying visual frames
    /// (`!vimg_frames.is_empty()`) completed successfully with non-empty generated tokens.
    pub fn with_kv_quant(mut self, q: &str) -> Self {
        let low = q.trim().to_ascii_lowercase();
        if matches!(low.as_str(), "q8_0" | "q8v4" | "fp16" | "bf16") {
            self.kv_quant = low;
        }
        self
    }

    pub fn vision_e2e_verified(&self) -> bool {
        self.vision_e2e_verified.load(Ordering::Acquire)
    }

    /// Honest parallel execution tier telemetry (never conflates HTTP overlap with GPU batching).
    pub fn parallel_telemetry_json(&self) -> serde_json::Value {
        let slots = self.parallel_slots.max(1);
        let continuous_active = self.continuous_launch.is_some();
        let ctrl_inflight = self.continuous_controls.lock().len();
        let stream_inflight = self.active_inflight.load(Ordering::Acquire);
        let active_inflight = ctrl_inflight.max(stream_inflight);
        let peak_inflight = self.peak_inflight.load(Ordering::Acquire).max(active_inflight);
        let verify_calls = self.batched_verify_calls.load(Ordering::Acquire);
        let verify_avg_rows = f64::from_bits(self.batched_verify_avg_rows_bits.load(Ordering::Acquire));
        let mechanism = if continuous_active || (self.kv_paged && slots > 1) || slots > 1 {
            "multi_slot_continuous_batch"
        } else {
            "single_worker_serial_slot"
        };
        serde_json::json!({
            "parallel_mechanism": mechanism,
            "worker_slots_configured": slots,
            "busy_slots": active_inflight,
            "active_inflight_at_dispatch": active_inflight,
            "peak_inflight_observed": peak_inflight,
            "batched_verify_calls": verify_calls,
            "batched_verify_avg_rows": (verify_avg_rows * 100.0).round() / 100.0,
        })
    }

    /// Attach the exact candidate-owned lease before any native launch. The
    /// caller also retains it across the full manager/job lifetime, including
    /// a failed cleanup. A publicly constructed worker cannot enable disk
    /// KV merely by assigning a string path.
    pub(crate) fn attach_native_cache_lease(&mut self,lease:Arc<NativeCacheLease>,verified_backend:&str)->anyhow::Result<()> {
        anyhow::ensure!(self.proc.get_mut().is_none()&&self._job.get_mut().is_none()&&
            self.stopped.get_mut().as_ref().is_none_or(|r|r.is_ok()),"cannot bind a cache during active or unverified worker cleanup");
        anyhow::ensure!(verified_backend=="gguf","Fusion requires a verified GGUF cache backend");
        let cache=CacheLaunchSettings::from_config(self.kvsnap_enabled,self.kvsnap_quota_mib,&self.kvsnap_dir,false)?;
        anyhow::ensure!(cache.enabled&&lease.path()==Path::new(&cache.dir),"disk KV cache lease/path mismatch");
        lease.verify("gguf")?;
        self.native_cache_lease=Some(lease);
        Ok(())
    }
    pub(crate) fn attach_verified_sidecars(&mut self,lease:Arc<VerifiedSidecars>)->anyhow::Result<()> {
        anyhow::ensure!(self.proc.get_mut().is_none()&&self._job.get_mut().is_none()&&self.stopped.get_mut().as_ref().is_none_or(|r|r.is_ok()),"cannot bind model while owned worker active/cleanup unverified");
        lease.verify_unchanged(&self.model)?;
        *self.model_sidecars.get_mut()=Some(lease);Ok(())
    }
    pub(crate) fn model_sidecar_lease(&self)->Option<Arc<VerifiedSidecars>>{self.model_sidecars.lock().clone()}
    fn ensure_model_sidecars(&mut self,grammar:bool,continuous:bool,abort:Option<&AtomicBool>)->anyhow::Result<()> {
        #[cfg(test)] if self.cpu_fixture_launch&&self.model_sidecars.get_mut().is_none(){return Ok(());} // exact owned CPU-only fixture startup below
        anyhow::ensure!(!model_cleanup_unverified(),"previous model worker cleanup unverified; refusing native launch");
        let policy=fusion_sidecar_policy(&self.draft_mode,self.draft_controls.spec_decode,grammar,continuous);
        if let Some(lease)=self.model_sidecars.get_mut().as_ref(){
            lease.verify_unchanged(&self.model)?;check_bound_sidecar_policy(lease,&policy)?;return Ok(());
        }
        // Public low-level launch cannot bypass manager preflight; the
        // module opens exact authorized read-only bindings, hashes only
        // when a sidecar is chosen. No filenames or inherited env guesses.
        let lease=Arc::new(model_sidecars::verify(&self.model,None,policy,abort)?);
        self.attach_verified_sidecars(lease)
    }
    fn apply_bound_vision_arg(&mut self,cmd:&mut Command,lab:bool){
        self.vision_tower_path=None;
        if !lab{if let Some(mm)=self.model_sidecar_lease().as_ref().and_then(|l|l.mmproj_path().map(Path::to_path_buf)){cmd.arg("--vision-tower").arg(&mm);self.vision_tower_path=Some(mm);}}
    }
    pub(crate) fn model_binding_status(&self)->serde_json::Value {
        let lease=self.model_sidecar_lease();
        match lease{Some(l)=>serde_json::json!({"verified_model_binding":true,"source":"held_read_only_model_files_and_verified_selected_manifest_when_present", "manifest_sha256":l.manifest_sha256,
            "embedded_ple":l.embedded_ple,"external_ple_required":l.external_ple_required,"embedded_mtp":l.embedded_mtp,
            "ple_path":l.ple_path(),"mtp_path":l.mtp_path(),"dflash2_path":l.dflash2_path(),"mmproj_path":l.mmproj_path(),
            "native_role_consumption_requires_runtime_readback":true}),None=>serde_json::Value::Null}
    }
    fn verify_cache_launch(&self,cache:&CacheLaunchSettings)->anyhow::Result<()> {
        if cache.enabled {
            let lease=self.native_cache_lease.as_ref().ok_or_else(||anyhow::anyhow!("disk KV cache requires a verified native cache lease"))?;
            anyhow::ensure!(lease.path()==Path::new(&cache.dir),"disk KV cache lease/path changed");
            lease.verify("gguf")?;
        }
        cache.verify_directory()
    }

    fn build_env(&self) -> Vec<(String, String)> {
        self.build_env_from(std::env::vars_os().filter_map(|(k,v)|Some((k.into_string().ok()?,v.into_string().ok()?))))
    }
    fn build_env_from(&self,inherited:impl IntoIterator<Item=(String,String)>)->Vec<(String,String)>{
        let mut map:BTreeMap<String,String>=inherited.into_iter().filter(|(k,_)|!owned_launch_env_key(std::ffi::OsStr::new(k))).collect();
        for (k, v) in &self.v5_profile.env_preset {
            map.insert(k.clone(), v.clone());
        }
        map.insert("MAXNOVA_MODE".into(), self.v5_profile.mode.clone());
        map.insert("QWENOX_PARALLEL".into(), self.parallel_slots.to_string());
        map.insert("QWENOX_KV_PAGED".into(), if self.kv_paged { "1" } else { "0" }.into());
        // Ensure physical KV pool covers the configured max_ctx (prevents kv_prepare_seq pool exhaustion >64K)
        // while keeping small contexts compact (~32 GiB at 32K, ~52 GiB at full 1M Q8 KV).
        map.insert("QWENOX_KV_POOL_TOKENS".into(), self.max_ctx.max(32768).to_string());
        if self.max_ctx > 65536 {
            map.insert("QWENOX_KV_DYNAMIC".into(), "0".into());
        }
        map.insert("QWENOX_DENSE_Q6".into(), self.v5_profile.dense_q6.to_string());
        map.insert("QWENOX_GGUF_DENSE_Q6".into(), self.v5_profile.dense_q6.to_string());
        // The cache controls are applied directly to Command after every
        // preset/environment overlay, with Windows-case alias removal.
        map.retain(|k,_|!cache_control_key(std::ffi::OsStr::new(k))&&!managed_draft_key(k));
        for (key,value) in self.draft_controls.flags(){map.insert(key.into(),value);}
        if !self.cvec_path.is_empty() && Path::new(&self.cvec_path).is_file() {
            map.insert("QWENOX_CVEC".into(), self.cvec_path.clone());
            map.insert("QWENOX_CVEC_MODE".into(), self.cvec_mode.clone());
            map.insert("QWENOX_CVEC_SCALE".into(), format!("{:.3}", self.cvec_scale));
            if !self.cvec_layers.is_empty() {
                map.insert("QWENOX_CVEC_LAYERS".into(), self.cvec_layers.clone());
            }
        }
        // Let MaxNova's per-request drafter router choose between DFlash2 (2) for <think>/greedy
        // and MTP+ngram chain (4) for non-thinking stochastic prose, instead of blind engine override.
        map.insert("QWENOX_DF2_SAMPLE_MTP_TEMP".into(), "0".into());
        // No arbitrary path from V5 preset, parent environment, sibling or
        // grandparent directory. Native gguf_base_setup auto-detects an
        // unbound mtp-*.gguf unless we explicitly pass `none`; embedded MTP
        // remains available when speculation enabled. Only chosen, verified
        // manifest paths may override that value.
        map.retain(|k,_|!["QWENOX_GGUF_PLE","QWENOX_GGUF_MTP","QWENOX_DFLASH2","QWENOX_MMPROJ","QWENOX_VISION_TOWER"].iter().any(|v|k.eq_ignore_ascii_case(v)));
        map.insert("QWENOX_GGUF_MTP".into(),"none".into());
        let bound=self.model_sidecar_lease();
        if let Some(l)=&bound{
            if let Some(ple)=l.ple_path(){map.insert("QWENOX_GGUF_PLE".into(),ple.to_string_lossy().into_owned());}
            if let Some(mtp)=l.mtp_path(){map.insert("QWENOX_GGUF_MTP".into(),mtp.to_string_lossy().into_owned());}
        }
        let default_drafter=match self.draft_mode.as_str(){
            "off"=>"0", "1"=>"mtp", "3" if self.draft_controls.prompt_lookup=>"ngram",
            "3"=>"0", "mtp"|"4" if self.draft_controls.prompt_lookup=>"chain",
            "mtp"|"4"=>"mtp", "dflash2"|"2"=>"dflash2", _=>"chain",
        };
        map.insert("QWENOX_DRAFTER".into(),default_drafter.into());
        if self.draft_controls.spec_decode && matches!(self.draft_mode.as_str(),"auto"|"dflash2"|"2") {
            if let Some(df2)=bound.as_ref().and_then(|l|l.dflash2_path()){
                map.insert("QWENOX_DFLASH2".into(),df2.to_string_lossy().into_owned());
                map.insert("QWENOX_DRAFTER".into(),"dflash2".into());
            }
        }
        // 64GB / 32GB unified-memory hardening (e.g. Ryzen AI Max+ 388 64GB with ~39 GiB free):
        // keep prefill chunk compact (4096 saves ~1.7 GiB vs 8192), reduce arena slack, and cap
        // single-block devarena to real available RAM so 32K/128K/256K load without hipMalloc OOM.
        // A simulated/rounded display tier must never select the native
        // launch memory preset. Only OS physical bytes determine this hint.
        let physical_host=crate::capacity_admission::sample_host_capacity();
        let ram_tier=physical_host.map(|h|h.nominal_tier()).unwrap_or(crate::capacity_admission::RamTier::Unknown);
        let tier_name=match ram_tier{crate::capacity_admission::RamTier::G32=>"32g",
            crate::capacity_admission::RamTier::G64=>"64g",crate::capacity_admission::RamTier::G128=>"128g",_=>"unknown"};
        if ram_tier!=crate::capacity_admission::RamTier::G128 {
            map.entry("QWENOX_ARENA_SLACK_GB".into())
                .or_insert_with(|| "0.75".into());
            // Arena sizing hint only: no 40 GiB fallback for unknown RAM,
            // no 16 GiB floor when less physical memory is actually free.
            if !map.contains_key("QWENOX_ARENA_CAP_GB") {
                if let Some(h) = physical_host.and_then(|m|
                    if m.source==crate::capacity_admission::HostSource::WindowsPerformanceInfo{m.conservative_available()}else{Some(m.available_physical)})
                    .and_then(|a|crate::model_budget::extra_arena_cap_hundredths(a,tier_name))
                {
                    map.insert("QWENOX_ARENA_CAP_GB".into(),format!("{}.{:02}",h/100,h%100));
                }
            }
        }
        // The profile is authoritative; a conservative low-RAM ceiling applies
        // only to the child and its actual effective value is exposed in status.
        let capacity_lab=self.capacity_state.lock().enabled;
        let chunk=if capacity_lab {self.chunk.min(ram_tier.suggested_prefill_limit())}
            else if ram_tier==crate::capacity_admission::RamTier::G128{self.chunk}else{self.chunk.min(4096)};
        map.insert("QWENOX_PREFILL_CHUNK".into(),chunk.to_string());
        if capacity_lab && matches!(ram_tier,crate::capacity_admission::RamTier::G32|crate::capacity_admission::RamTier::G64) && self.kv_paged {
            // Explicit LAB only: no unconditional 32K physical pool floor
            // for a smaller logical window. Keep at least the full requested
            // context, never change model/precision or truncate input.
            // Slots remain requested; native INFO and page admission govern
            // actual concurrent use. No complete peak-plan authorization.
            map.insert("QWENOX_KV_POOL_TOKENS".into(),self.max_ctx.to_string());
            map.insert("QWENOX_KV_DYNAMIC".into(),"0".into());
            map.insert("QWENOX_KV_GROW".into(),"0".into());
        }
        // Inject TheRock / bundled HIP runtime DLL dirs into child PATH only.
        let mut extra_bins: Vec<String> = Vec::new();
        if let Some(exe_dir) = self.exe.parent() {
            if exe_dir.is_dir() {
                extra_bins.push(exe_dir.to_string_lossy().into_owned());
            }
        }
        for d in discover_hip_runtime_dirs(&self.repo_root) {
            let s = d.to_string_lossy().into_owned();
            if !extra_bins.contains(&s) {
                extra_bins.push(s);
            }
        }
        if self.v5_profile.mode == "turbo" {
            map.entry("QWENOX_GG_MT_MIN".into()).or_insert_with(|| "64".into());
        }
        if !extra_bins.is_empty() {
            let cur_path = map
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case("PATH"))
                .map(|(_, v)| v.clone())
                .unwrap_or_default();
            map.retain(|k, _| !k.eq_ignore_ascii_case("PATH"));
            map.insert("PATH".into(), format!("{};{}", extra_bins.join(";"), cur_path));
        }
        map.into_iter().collect()
    }

    pub fn draft_control_receipt(&self)->serde_json::Value {
        serde_json::json!({
            "spec_decode_launch_policy": self.draft_controls.spec_decode && self.draft_mode!="off",
            "effective_draft_mode":self.draft_mode,
            "prompt_lookup_launch_policy":self.draft_controls.spec_decode&&self.draft_controls.prompt_lookup&&self.draft_mode!="off",
            "draft_graph_launch_policy":self.draft_controls.spec_decode&&self.draft_controls.draft_graph&&self.draft_mode!="off",
            "fast_fingerprint_cache_supported":false,
            "source":"owned_worker_launch_policy_and_INFO",
            "native_mtp_available":self.native_info_receipt.map(|i|i.mtp_available),
            "native_dflash2_available":self.native_info_receipt.map(|i|i.dflash2_available),
            "runtime_graph_and_lookup_use_verified":false
        })
    }

    pub fn alive(&self) -> bool {
        if let Some(p) = self.proc.lock().as_mut() {
            matches!(p.try_wait(), Ok(None))
        } else {
            false
        }
    }

    fn owned_socket(&self,timeout:Duration)->anyhow::Result<TcpStream>{
        self.verify_endpoint(self.port,timeout)
    }
    #[cfg(test)] pub(crate) fn owned_socket_for_denial_test(&self,port:u16)->anyhow::Result<TcpStream>{self.verify_endpoint(port,Duration::from_millis(150))}
    fn verify_endpoint(&self,port:u16,timeout:Duration)->anyhow::Result<TcpStream>{
        let addr=format!("{}:{}",self.host,port);
        let s=TcpStream::connect_timeout(&addr.parse()?,timeout)?;
        let deadline=Instant::now()+timeout.min(Duration::from_millis(350));
        loop{
            {
                // Keep the original Child handle while checking ownership. No PID
                // recycling can bridge an exit/stop between identification and lookup.
                let mut child=self.proc.lock();
                let c=child.as_mut().ok_or_else(||anyhow::anyhow!("引擎子进程已退出"))?;
                if !matches!(c.try_wait(),Ok(None)){anyhow::bail!("引擎子进程已退出");}
                if crate::job::peer_is_owned(&s,c.id()){return Ok(s);}
            }
            if Instant::now()>=deadline{anyhow::bail!("不能确认此连接属于已启动的引擎进程；未发送数据");}
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    pub fn send_verb(&self, verb: &str, timeout: Duration) -> anyhow::Result<String> {
        let mut sock = self.owned_socket(timeout)?;
        sock.set_read_timeout(Some(timeout))?;
        sock.set_write_timeout(Some(timeout))?;
        let line = format!("{}\n", verb.trim());
        sock.write_all(line.as_bytes())?;
        sock.flush()?;
        let mut reader = BufReader::new(sock);
        let mut out = String::new();
        reader.read_line(&mut out)?;
        Ok(out.trim().to_string())
    }

    pub fn ping(&self, timeout: Duration) -> bool {
        self.send_verb("PING", timeout)
            .map(|r| r == "PONG")
            .unwrap_or(false)
    }

    pub fn info(&self) -> anyhow::Result<String> {
        self.send_verb("INFO", Duration::from_secs(5))
    }

    pub fn info_meta(&self) -> anyhow::Result<String> {
        self.send_verb("INFO META", Duration::from_secs(5))
    }

    pub fn mem(&self) -> anyhow::Result<String> {
        self.send_verb("MEM", Duration::from_secs(5))
    }

    pub fn weights(&self) -> anyhow::Result<String> {
        self.send_verb("WEIGHTS", Duration::from_secs(5))
    }

    pub fn kv_stat(&self) -> anyhow::Result<String> {
        self.send_verb("KVSTAT", Duration::from_secs(5))
    }

    pub fn kv_diag(&self) -> anyhow::Result<String> {
        self.send_verb("KVDIAG", Duration::from_secs(5))
    }

    pub fn kv_sync(&self) -> anyhow::Result<String> {
        self.send_verb("KVSYNC", Duration::from_secs(30))
    }

    pub fn stderr_snapshot(&self, n: usize) -> Vec<String> {
        let q = self.stderr_tail.lock();
        let skip = q.len().saturating_sub(n);
        q.iter().skip(skip).cloned().collect()
    }

    pub fn paged_kv_snapshot(&self) -> BTreeMap<String, serde_json::Value> {
        self.paged_kv.lock().clone()
    }

    pub fn start(&mut self, startup_timeout: Duration, abort: Option<&AtomicBool>) -> anyhow::Result<()> {
        anyhow::ensure!(crate::config::native_workers_enabled(),"native Fusion launch denied: {}",crate::config::NATIVE_HARDWARE_HOLD_REASON);
        self.start_ordinary_inner(startup_timeout,abort)
    }
    #[cfg(test)]
    pub(crate) fn start_cpu_fixture(&mut self,expected_exe:&Path,startup_timeout:Duration,abort:Option<&AtomicBool>)->anyhow::Result<()>{
        anyhow::ensure!(self.exe==expected_exe&&self.exe.canonicalize()?.starts_with(self.repo_root.canonicalize()?),"isolated CPU fixture executable mismatch");
        self.cpu_fixture_launch=true;
        self.start_ordinary_inner(startup_timeout,abort)
    }
    fn start_ordinary_inner(&mut self,startup_timeout:Duration,abort:Option<&AtomicBool>)->anyhow::Result<()> {
        if self.grammar_artifacts.get_mut().is_some()||self.continuous_launch.is_some(){
            anyhow::bail!("normal startup requires a fresh ordinary worker, not an isolated LAB");
        }
        self.start_inner(startup_timeout,abort,None)
    }

    /// Explicit local experiment only; never called by engine manager or HTTP.
    /// No generic model route may select this worker. Requires the separately
    /// named lab artifact and an isolated pure-GGUF launch configuration.
    pub fn start_grammar_lab(&mut self, explicitly_enabled:bool, startup_timeout:Duration,
        abort:Option<&AtomicBool>)->anyhow::Result<()> {
        anyhow::ensure!(crate::config::native_workers_enabled(),"native grammar launch denied: {}",crate::config::NATIVE_HARDWARE_HOLD_REASON);
        if !explicitly_enabled||self.continuous_launch.is_some(){anyhow::bail!("native grammar experiment is disabled or another LAB was configured");}
        if self.proc.get_mut().is_some() || self._job.get_mut().is_some() ||
            self.grammar_artifacts.get_mut().is_some() ||
            self.stopped.get_mut().as_ref().is_some_and(Result::is_err) {
            anyhow::bail!("stop and verify cleanup of the previous owned worker before starting the lab");
        }
        let exe=self.exe.canonicalize()?;
        if exe.file_name().and_then(|x|x.to_str())!=Some("maxnova-igpu-engine-r6-jgrammar-lab.exe") ||
            exe.parent().and_then(|x|x.file_name()).and_then(|x|x.to_str())!=Some("bin") ||
            exe.parent().and_then(|x|x.parent()).and_then(|x|x.file_name()).and_then(|x|x.to_str())!=Some("json-grammar-lab") {
            anyhow::bail!("explicit lab requires the isolated LAB executable");
        }
        if self.draft_mode!="off" || self.kvsnap_enabled || self.native_cache_lease.is_some() || !self.cvec_path.is_empty() {
            anyhow::bail!("lab requires pure GGUF, draft off, no external PLE/cvec and disk KV disabled");
        }
        self.ensure_model_sidecars(true,false,abort)?;
        let artifacts=Arc::new(grammar_transport::LabArtifacts::open(&self.model)?);
        self.start_inner(startup_timeout,abort,Some(artifacts.clone()))?;
        let probe=self.owned_socket(Duration::from_secs(2))
            .and_then(|s|grammar_transport::probe_owned_socket(s,&artifacts));
        self.finish_startup(probe)
    }
    /// Explicit local continuous-batch experiment. Construction alone never
    /// enables it; neither ordinary HTTP nor normal start calls this entry.
    /// Host preflight/real native arena/READY receipts remain separate from
    /// speed/quality qualification, and no unknown capacity is called proof.
    pub fn start_continuous_batch_lab(&mut self, explicitly_enabled:bool, requested_slots:u32,
        pool_tokens:u32,expected_exe_sha256:[u8;32],startup_timeout:Duration,abort:Option<&AtomicBool>)->anyhow::Result<()>{
        self.start_continuous_kind(explicitly_enabled,requested_slots,pool_tokens,expected_exe_sha256,false,false,startup_timeout,abort)
    }
    pub fn start_continuous_batch_offload_lab(&mut self,explicitly_enabled:bool,requested_slots:u32,
        pool_tokens:u32,expected_exe_sha256:[u8;32],startup_timeout:Duration,abort:Option<&AtomicBool>)->anyhow::Result<()>{
        self.start_continuous_kind(explicitly_enabled,requested_slots,pool_tokens,expected_exe_sha256,true,false,startup_timeout,abort)
    }
    pub fn start_continuous_batch_options_lab(&mut self,explicitly_enabled:bool,requested_slots:u32,pool_tokens:u32,
        expected_exe_sha256:[u8;32],offload:bool,packed_sampling:bool,startup_timeout:Duration,abort:Option<&AtomicBool>)->anyhow::Result<()>{
        self.start_continuous_kind(explicitly_enabled,requested_slots,pool_tokens,expected_exe_sha256,offload,packed_sampling,startup_timeout,abort)
    }
    fn start_continuous_kind(&mut self,explicitly_enabled:bool,requested_slots:u32,pool_tokens:u32,
        expected_exe_sha256:[u8;32],offload:bool,packed_sampling:bool,startup_timeout:Duration,abort:Option<&AtomicBool>)->anyhow::Result<()>{
        anyhow::ensure!(explicitly_enabled&&crate::config::native_workers_enabled(),
            "continuous LAB requires explicit native opt-in; control-only/ordinary launch refused");
        // No hardware qualification exists for this newly compiled path yet.
        // The only existing executions are bounded CPU fixtures; actual
        // native startup must not bypass the user's unresolved safety latch.
        let hardware_qualified=continuous_real_hardware_qualified();
        anyhow::ensure!(hardware_qualified,"continuous LAB awaiting hardware qualification; native launch remains disabled");
        anyhow::ensure!(!offload||continuous_offload_real_hardware_qualified(),
            "offload LAB awaiting separate checkpoint hardware/quality qualification");
        anyhow::ensure!(!packed_sampling||continuous_packed_sampling_real_hardware_qualified(),
            "packed sampling LAB awaiting separate real quality/throughput qualification");
        anyhow::ensure!(!packed_sampling||self.draft_mode=="off"||!self.draft_controls.spec_decode,
            "packed sampling requires plain decoder; do not silently change the selected draft mode");
        anyhow::ensure!(!offload||self.draft_mode=="off",
            "offload LAB only supports plain decode; do not silently change chosen draft mode");
        anyhow::ensure!((2..=16).contains(&requested_slots)&&pool_tokens>=self.max_ctx&&
            pool_tokens<=1_048_576&&pool_tokens%256==0&&
            u64::from(pool_tokens)<=u64::from(self.max_ctx)*u64::from(requested_slots),
            "invalid explicit resident slots or shared page-pool token budget");
        anyhow::ensure!(self.kv_paged&&!self.kvsnap_enabled&&self.native_cache_lease.is_none()&&
            self.cvec_path.is_empty()&&matches!(self.draft_mode.as_str(),"off"|"mtp")&&
            self.grammar_artifacts.get_mut().is_none(),"continuous LAB requires paged pure GGUF text, disk cache/cvec off, no external draft or grammar");
        anyhow::ensure!(self.proc.get_mut().is_none()&&self._job.get_mut().is_none()&&
            self.stopped.get_mut().as_ref().is_none_or(|s|s.is_ok()),"previous owned worker cleanup not verified");
        self.exe=verify_continuous_exe(&self.exe,&self.repo_root,expected_exe_sha256)?;
        anyhow::ensure!(self.model.extension().and_then(|x|x.to_str())==Some("gguf"),"continuous LAB supports only GGUF text");
        crate::models::validate_launch_model(&self.model)?;
        let host=crate::model_budget::host_memory().ok_or_else(||anyhow::anyhow!("native host capacity unknown"))?;
        anyhow::ensure!(host.available_bytes>crate::model_budget::IGPU_HOST_RESERVE_BYTES,"host reserve unavailable");
        self.parallel_slots=requested_slots;
        self.continuous_launch=Some(ContinuousLaunch{slots:requested_slots,pool_tokens,exe_sha256:expected_exe_sha256,offload,packed_sampling});
        *self.continuous_capability.get_mut()=None;
        *self.continuous_scheduler.get_mut()=None;
        self.start_inner(startup_timeout,abort,None)
    }
    pub fn continuous_batch_capabilities(&self)->Option<BatchCapabilities>{
        if !self.alive(){return None;}
        *self.continuous_capability.lock()
    }
    pub fn continuous_batch_scheduler(&self)->Option<crate::scheduler::NovaConcurrentScheduler>{
        self.continuous_batch_capabilities()?;
        self.continuous_scheduler.lock().clone()
    }
    pub(crate) fn continuous_launch_receipt(&self)->Option<ContinuousLaunch>{
        self.continuous_batch_capabilities()?;self.continuous_launch
    }
    pub fn continuous_offloaded_requests(&self)->usize{
        self.continuous_controls.lock().values().filter(|(_,c)|c.phase()==BatchPhase::Offloaded).count()
    }
    // Register exactly one owned admitted request. When the extra logical
    // permit is occupied by a newer urgent request, request an actual native
    // SPILLPAUSE on a lower-priority currently-running plain decoder.
    pub(crate) fn register_continuous_control<'a>(&'a self,id:String,priority:i8,
        control:Arc<BatchRequestControl>)->anyhow::Result<ContinuousRegistration<'a>>{
        let caps=self.continuous_batch_capabilities().ok_or_else(||anyhow::anyhow!("continuous LAB not ready"))?;
        anyhow::ensure!((-2..=2).contains(&priority),"invalid priority");
        let mut active=self.continuous_controls.lock();
        anyhow::ensure!(!active.contains_key(&id),"duplicate continuous request control");
        let mut victim=None;
        if caps.offload()&&active.len()>=caps.resident_slots() as usize {
            let mut choices=active.values().filter(|(p,c)|*p<priority&&c.phase()==BatchPhase::Running).collect::<Vec<_>>();
            choices.sort_by_key(|(p,_)|*p);
            for (_,c) in choices {if c.try_auto_spill(){victim=Some(c.clone());break;}}
        }
        active.insert(id.clone(),(priority,control.clone()));
        Ok(ContinuousRegistration{worker:self,id,control,victim})
    }
    fn start_inner(&mut self,startup_timeout:Duration,abort:Option<&AtomicBool>,
        grammar_artifacts:Option<Arc<grammar_transport::LabArtifacts>>)->anyhow::Result<()> {
        let lab=grammar_artifacts.is_some();
        let continuous=self.continuous_launch;
        anyhow::ensure!(!(lab&&continuous.is_some()),"native LAB modes are mutually exclusive");
        anyhow::ensure!(self.proc.get_mut().is_none()&&self._job.get_mut().is_none()&&
            self.stopped.get_mut().as_ref().is_none_or(|r|r.is_ok()),"worker still active or previous cleanup unverified");
        *self.capacity_state.get_mut()=capacity_worker::State::begin(
            !lab && continuous.is_none() && std::env::var("MAXNOVA_CAPACITY_ADAPT_LAB").as_deref()==Ok("1"));
        if !self.exe.is_file() {
            anyhow::bail!("maxnova-igpu-engine.exe not found: {}", self.exe.display());
        }
        if !self.model.is_file() {
            anyhow::bail!("model not found: {}", self.model.display());
        }
        self.ensure_model_sidecars(lab,continuous.is_some(),abort)?;
        let cache=CacheLaunchSettings::from_config(self.kvsnap_enabled,self.kvsnap_quota_mib,&self.kvsnap_dir,lab||continuous.is_some())?;
        self.verify_cache_launch(&cache)?;
        // Reflect the exact controls being passed, not a native acceptance
        // receipt: the engine can still report cache initialization failure.
        self.kvsnap_enabled=cache.enabled;
        self.kvsnap_quota_mib=cache.quota_mib;
        self.kvsnap_dir=cache.dir.clone();
        self.native_info_receipt=None;
        self.ready_memory_receipt=None;
        anyhow::ensure!(self.owned_port.get_mut().is_none(),"previous worker port reservation has not been released");
        let mut port_lease=OwnedPortLease::reserve(self.port)?;
        self.port=port_lease.port;
        let mut cmd = Command::new(&self.exe);
        cmd.arg(&self.model)
            .args(["--serve", "--host", &self.host, "--port"])
            .arg(self.port.to_string())
            .arg("--maxctx")
            .arg(self.max_ctx.to_string());

        self.apply_bound_vision_arg(&mut cmd,lab||continuous.is_some());
        let exe_dir = self.exe.parent().unwrap_or(Path::new("."));
        let env=self.build_env();
        self.chunk=env.iter().find(|(k,_)| k=="QWENOX_PREFILL_CHUNK").and_then(|(_,v)|v.parse().ok()).unwrap_or(self.chunk);
        cmd.current_dir(exe_dir)
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        apply_owned_launch_env(&mut cmd,&env,std::env::vars_os().map(|(k,_)|k));
        // Ordinary startup must never inherit an experimental opt-in.
        cmd.env_remove("MAXNOVA_ENABLE_JSON_GRAMMAR_LAB");
        // UI simulation cannot leak into a real child process capability.
        cmd.env_remove("MTE_SIMULATE_TOTAL_RAM_GIB");
        cmd.env_remove("MAXNOVA_ENABLE_CAPACITY_RECEIPT");
        if self.capacity_state.get_mut().enabled{cmd.env("MAXNOVA_ENABLE_CAPACITY_RECEIPT","1");}
        // Scrub inherited/overlaid aliases as well. On normal binaries the
        // compile-time gate is also OFF, independent of inherited environment.
        let staged=cmd.get_envs().map(|(k,_)|k.to_os_string()).collect::<Vec<_>>();
        for key in std::env::vars_os().map(|(k,_)|k).chain(staged){
            let n=key.to_string_lossy();
            if n.eq_ignore_ascii_case("MAXNOVA_CONTINUOUS_BATCH_LAB")||n.eq_ignore_ascii_case("MAXNOVA_CONTINUOUS_OFFLOAD_LAB")||n.eq_ignore_ascii_case("MAXNOVA_CONTINUOUS_PACKED_SAMPLING_LAB"){cmd.env_remove(key);}
        }
        if let Some(c)=continuous {
            cmd.env("MAXNOVA_CONTINUOUS_BATCH_LAB","1")
               .env("MAXNOVA_CONTINUOUS_OFFLOAD_LAB",if c.offload{"1"}else{"0"})
               .env("MAXNOVA_CONTINUOUS_PACKED_SAMPLING_LAB",if c.packed_sampling{"1"}else{"0"})
               .env("QWENOX_PARALLEL",c.slots.to_string())
               .env("QWENOX_KV_PAGED","1")
               .env("QWENOX_KV_POOL_TOKENS",c.pool_tokens.to_string())
               .env("QWENOX_KV_DYNAMIC","0").env("QWENOX_KV_GROW","0")
               .env("QWENOX_NO_VR","0").env("QWENOX_VR_RESTORE","1");
        } else if !lab && self.exe.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.to_ascii_lowercase().contains("maxnova-igpu-engine-r7")) {
            // Shipped R7 engine requires explicit MAXNOVA_CONTINUOUS_BATCH_LAB=1 with --serve.
            let par = self.parallel_slots.clamp(2, 16);
            cmd.env("MAXNOVA_CONTINUOUS_BATCH_LAB", "1")
               .env("QWENOX_PARALLEL", par.to_string());
            if self.v5_profile.mode != "exact_lowmem" {
                let kv_type = if self.kv_quant.is_empty() { "q8v4" } else { self.kv_quant.as_str() };
                for (k, v) in [
                    ("QWENOX_KV_PAGED", "1"),
                    ("QWENOX_KV_DYNAMIC", "1"),
                    ("QWENOX_KV_TYPE", kv_type),
                    ("QWENOX_GDN_PIPE2", "1"),
                    ("QWENOX_Q4_HC_V1", "1"),
                    ("QWENOX_Q4_HC_FUSE_P8K", "1"),
                    ("QWENOX_Q4_D9_EXT", "1"),
                    ("QWENOX_Q4_OPROJ_PAD", "1"),
                    ("QWENOX_GG_MT_MIN", "64"),
                    ("QWENOX_PREFILL_TAIL_SLACK", "1024"),
                    ("QWENOX_GDN_PACK_AB", "1"),
                    ("QWENOX_FUSE_SWIGLU", "1"),
                    ("QWENOX_GPU_INPLACE_SAMPLE", "1"),
                    ("QWENOX_SPEC_V61", "1"),
                    ("QWENOX_ASYNC_GEN_GUARD", "1"),
                    ("QWENOX_VGRAPH_BUCKET", "1"),
                ] {
                    cmd.env(k, v);
                }
            }
        }
        if lab {
            cmd.env("MAXNOVA_ENABLE_JSON_GRAMMAR_LAB","1");
            cmd.env("QWENOX_NOSPEC","1"); // explicit lab serial, no unused draft sidecars
        }
        // Removing a key from the overlay map alone leaves the parent's
        // value inherited by Command. An explicit off/MTP choice must not
        // accidentally allocate a DFlash2 sidecar inherited from the parent.
        if matches!(self.draft_mode.as_str(),"off"|"mtp") {cmd.env_remove("QWENOX_DFLASH2");}
        cache.apply(&mut cmd,std::env::vars_os().map(|(k,_)|k));
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x08000000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        // Do not re-use an earlier validation if building the launch command
        // took time. This is the final held-lease check before native spawn.
        self.verify_cache_launch(&cache)?;
        // Recheck handle/path identity after command construction, without
        // rehashing model bytes. Keep the same lease across native lifetime.
        if let Some(l)=self.model_sidecar_lease(){l.verify_unchanged(&self.model)?;}
        if let Some(c)=continuous{
            anyhow::ensure!(crate::config::native_workers_enabled(),"continuous LAB native startup no longer authorized");
            verify_continuous_exe(&self.exe,&self.repo_root,c.exe_sha256)?;
        }
        if abort.is_some_and(|a|a.load(Ordering::Acquire)){anyhow::bail!("fusion worker startup aborted before spawn");}
        *self.stopped.get_mut()=None;
        port_lease.release_probe_for_spawn();
        *self.owned_port.get_mut()=Some(port_lease);
        let (mut child, job) = match spawn_owned(&mut cmd){
            Ok(v)=>v,Err(e)=>{
                if e.is::<crate::job::CleanupUnverified>()||e.chain().any(|c|c.is::<crate::job::CleanupUnverified>()){
                    *self.stopped.get_mut()=Some(Err(e.to_string()));
                    if let Some(p)=self.owned_port.get_mut().as_mut(){p.retain_on_unverified_exit();}
                    if let Some(l)=self.model_sidecars.get_mut().as_ref(){retain_uncertain_model_lease(l);}
                }else{let _=self.owned_port.get_mut().take();let _=self.model_sidecars.get_mut().take();}
                return Err(e);
            }
        };
        let stderr=child.stderr.take();
        *self._job.get_mut() = Some(job);
        *self.proc.get_mut() = Some(child);
        *self.grammar_artifacts.get_mut()=grammar_artifacts;
        let started=(||->anyhow::Result<()> {
        if let Some(stderr) = stderr {
            let tail = self.stderr_tail.clone();
            let diag = self.last_kv_miss_diag.clone();
            let pkv = self.paged_kv.clone();
            let bv_calls = self.batched_verify_calls.clone();
            let bv_avg = self.batched_verify_avg_rows_bits.clone();
            *self._stderr_thread.lock() = Some(std::thread::Builder::new().name("fusion-stderr".into()).spawn(move || {
                let reader = BufReader::new(stderr);
                for line in reader.lines().map_while(Result::ok) {
                    let s = line.trim_end().to_string();
                    if s.is_empty() {
                        continue;
                    }
                    if s.starts_with("KV_MISS_DIAG ") {
                        *diag.lock() = s.clone();
                    }
                    if let Some(parsed) = parse_kv_paged_line(&s) {
                        pkv.lock().extend(parsed);
                    }
                    if let Some(rest) = s.split("batched verify:").nth(1) {
                        let mut it = rest.split_whitespace();
                        if let Some(calls_s) = it.next() {
                            if let Ok(calls) = calls_s.parse::<u64>() {
                                bv_calls.fetch_add(calls, Ordering::AcqRel);
                                // skip "calls,"
                                let _ = it.next();
                                if let Some(avg_s) = it.next() {
                                    if let Ok(avg) = avg_s.parse::<f64>() {
                                        if avg.is_finite() && avg >= 0.0 {
                                            bv_avg.store(avg.to_bits(), Ordering::Release);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    let ts = chrono::Local::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, false);
                    let stamped = format!("[{ts}] {s}");
                    let mut q = tail.lock();
                    if q.len() >= 80 {
                        q.pop_front();
                    }
                    q.push_back(stamped);
                }
            })?);
        }

        let deadline = Instant::now() + startup_timeout;
        while Instant::now() < deadline {
            if abort.map(|a| a.load(Ordering::Acquire)).unwrap_or(false) {
                anyhow::bail!("fusion worker startup aborted");
            }
            if !self.alive() {
                let tail = self.stderr_snapshot(10).join("\n");
                let code = self
                    .proc.get_mut()
                    .as_mut()
                    .and_then(|p| p.try_wait().ok().flatten())
                    .and_then(|s| s.code());
                anyhow::bail!("maxnova-igpu-engine exited early ({code:?}): {tail}");
            }
            if self.ping(Duration::from_millis(500)) {
                // Wire INFO schema: I mtp draft_head ctx ... cache_align kv_slots slot_ctx ...
                let info=self.send_verb("INFO", Duration::from_secs(2))?;
                if let Some(c)=continuous {
                    let receipt=continuous_transport::probe_owned_socket(self.owned_socket(Duration::from_secs(2))?)
                        .map_err(|e|anyhow::anyhow!(e))?;
                    let i=continuous_info_receipt(&info,receipt,self.max_ctx,c)?;
                    self.native_info_receipt=Some(i);
                    *self.continuous_capability.get_mut()=Some(receipt);
                    *self.continuous_scheduler.get_mut()=Some(if c.offload {
                        crate::scheduler::NovaConcurrentScheduler::new_verified_offload_lab(i.slots)?
                    }else{crate::scheduler::NovaConcurrentScheduler::new_verified_continuous_lab(i.slots)?});
                }else{
                    let (ctx,slots)=parse_runtime_info(&info)?;
                    self.native_info_receipt=InfoReceipt::parse(&info);
                    self.max_ctx=self.max_ctx.min(ctx);
                    self.parallel_slots=self.parallel_slots.min(slots);
                }
                // Explicit selected draft modes must really load their
                // required weights; an INFO that does not confirm the mode
                // is a startup failure, not a green but ineffective control.
                if let (Some(l),Some(i))=(self.model_sidecar_lease(),self.native_info_receipt){
                    anyhow::ensure!(!i.dflash2_available||l.dflash2_path().is_some(),"native reports DFlash2 without a verified selected role");
                    anyhow::ensure!(!i.mtp_available||l.embedded_mtp||l.mtp_path().is_some(),"native reports MTP without a verified embedded/external identity");
                }
                let p=fusion_sidecar_policy(&self.draft_mode,self.draft_controls.spec_decode,lab,continuous.is_some());
                if matches!(p.dflash2,RequestMode::Required){anyhow::ensure!(self.native_info_receipt.is_some_and(|i|i.dflash2_available),"verified DFlash2 binding not reported loaded by native worker");}
                if matches!(p.mtp,RequestMode::Required){anyhow::ensure!(self.native_info_receipt.is_some_and(|i|i.mtp_available),"verified MTP binding not reported loaded by native worker");}
                // INFO META only publishes normalization vectors when the native tower initialized.
                self.vision_ready=self.vision_tower_path.is_some()&&self.send_verb("INFO META",Duration::from_millis(500)).ok().and_then(|v|serde_json::from_str::<serde_json::Value>(v.strip_prefix("I META ")?).ok()).is_some_and(|meta|{
                    ["vision_mean","vision_std"].iter().all(|k|meta[*k].as_array().is_some_and(|a|a.len()==3 && a.iter().all(|n|n.as_f64().is_some_and(|f|f.is_finite() && (*k!="vision_std" || f>0.)))))
                });
                // MEM is a one-shot, owned-worker startup receipt. Do not
                // re-query from /api/status or treat this as a new-load estimate.
                if let Some(mem)=self.send_verb("MEM",Duration::from_millis(500)).ok().and_then(|line|MemReceipt::parse(&line)) {
                    if let Ok(t)=std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
                        if let Ok(ms)=u64::try_from(t.as_millis()) { self.ready_memory_receipt=Some((ms,mem)); }
                    }
                }
                if let Some(l)=self.model_sidecar_lease(){l.verify_unchanged(&self.model)?;}
                if continuous.is_some(){
                    let (_,mem)=self.ready_memory_receipt.as_ref().ok_or_else(||anyhow::anyhow!("continuous LAB MEM receipt unknown"))?;
                    anyhow::ensure!(mem.hip_free_bytes.is_some_and(|n|n>0)&&mem.hip_total_bytes.is_some_and(|n|n>0),
                        "continuous LAB native capacity unavailable after startup");
                    let host=crate::model_budget::host_memory().ok_or_else(||anyhow::anyhow!("continuous LAB host sample unavailable"))?;
                    anyhow::ensure!(host.available_bytes>crate::model_budget::IGPU_HOST_RESERVE_BYTES,
                        "continuous LAB host reserve not maintained after startup");
                }
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(250));
        }
        anyhow::bail!("maxnova-igpu-engine did not respond to PING within {startup_timeout:?}")
        })();
        self.finish_startup(started)
    }

    fn finish_startup(&self,started:anyhow::Result<()>)->anyhow::Result<()> {
        match started {
            Ok(())=>Ok(()),
            Err(start)=>match self.stop_checked(){
                Ok(())=>Err(start),
                Err(cleanup)=>Err(anyhow::Error::new(crate::job::CleanupUnverified(format!(
                    "worker startup failed: {start:#}; cleanup unverified: {cleanup:#}")))),
            }
        }
    }

    pub fn stop(&self){let _=self.stop_checked();}
    pub fn stop_checked(&self)->anyhow::Result<()>{
        let mut final_state=self.stopped.lock();
        if let Some(done)=&*final_state {return done.clone().map_err(|e|anyhow::Error::new(crate::job::CleanupUnverified(e)));}
        let child=self.proc.lock().take();let job=self._job.lock().take();
        let outcome=stop_owned(child,job).map_err(|e|e.to_string());
        if outcome.is_ok(){
            if let Some(handle)=self._stderr_thread.lock().take(){let _=handle.join();}
            let _=self.grammar_artifacts.lock().take();
            let _=self.continuous_capability.lock().take();
            let _=self.continuous_scheduler.lock().take();
            let _=self.owned_port.lock().take();let _=self.model_sidecars.lock().take();
        }else{
            if let Some(p)=self.owned_port.lock().as_mut(){p.retain_on_unverified_exit();}
            if let Some(l)=self.model_sidecar_lease(){retain_uncertain_model_lease(&l);}
        }
        *final_state=Some(outcome.clone());outcome.map_err(|e|anyhow::Error::new(crate::job::CleanupUnverified(e)))
    }

    pub fn grammar_lab_ready(&self)->bool {self.grammar_artifacts.lock().is_some()&&self.alive()}

    /// Explicit nonstreaming structured lab request. The same verified
    /// owned socket negotiates exact file identity, submits JGEN, and buffers
    /// raw bytes until a validated native terminal receipt. No ordinary GEN
    /// fallback, no tool/streaming or public-route support.
    pub fn generate_grammar_lab_blocking(&self,prompt_ids:&[i32],max_tokens:u32,
        sampling:&FusionSamplingParams,grammar:grammar_lab::LabGrammar<'_>,
        cancel:&AtomicBool,timeout:Duration)->anyhow::Result<LabJsonResult>{
        self.generate_grammar_lab_stream_blocking(prompt_ids,max_tokens,sampling,grammar,cancel,timeout,|_,_|Ok(()))
    }

    pub fn generate_grammar_lab_stream_blocking<F>(&self,prompt_ids:&[i32],max_tokens:u32,
        sampling:&FusionSamplingParams,grammar:grammar_lab::LabGrammar<'_>,cancel:&AtomicBool,timeout:Duration,on_delta:F)->anyhow::Result<LabJsonResult>
        where F:FnMut(&str,u64)->anyhow::Result<()> {
        let artifacts=self.grammar_artifacts.lock().as_ref().cloned()
            .ok_or_else(||anyhow::anyhow!("explicit owned grammar lab was not started"))?;
        if sampling.enable_thinking || sampling.logprobs ||
            !sampling.mrope_grids.is_empty() || !sampling.vimg_frames.is_empty() {
            anyhow::bail!("grammar lab only supports non-thinking text");
        }
        if prompt_ids.is_empty() || max_tokens==0 ||
            prompt_ids.len().checked_add(max_tokens as usize).is_none_or(|n|n>self.max_ctx as usize) {
            anyhow::bail!("grammar request context exceeded");
        }
        if cancel.load(Ordering::Acquire){anyhow::bail!("grammar request already cancelled");}
        let seq=loop {
            let prior=self.req_seq.load(Ordering::Acquire);
            let next=prior.checked_add(1).filter(|n|*n<=i64::MAX as u64)
                .ok_or_else(||anyhow::anyhow!("request id exhausted"))?;
            if self.req_seq.compare_exchange_weak(prior,next,Ordering::AcqRel,Ordering::Acquire).is_ok(){break next;}
        };
        grammar_transport::run_on_owned_socket_stream(self.owned_socket(Duration::from_secs(2))?,&artifacts,
            seq,prompt_ids.len(),max_tokens,grammar,cancel,timeout,|receipt|
            build_fusion_grammar_lab_request(receipt,seq,max_tokens,prompt_ids,sampling,grammar),on_delta)
    }

    /// Explicit BGEN. Callback uses the actual token receipts, never replayed
    /// prompt tokens. Keep the scheduler permit across a resident pause;
    /// native pages/slot are occupied until terminal D.
    pub(crate) fn generate_continuous_lab_blocking<F>(&self,prompt_ids:&[i32],max_tokens:u32,eos_ids:&[i32],
        sampling:&FusionSamplingParams,priority:i8,control:&BatchRequestControl,
        cancel:Option<&AtomicBool>,timeout:Duration,mut on_event:F)->anyhow::Result<FusionDoneInfo>
    where F:FnMut(FusionStreamEvent)->bool{
        let caps=self.continuous_batch_capabilities().ok_or_else(||anyhow::anyhow!("owned continuous LAB not ready"))?;
        anyhow::ensure!(!prompt_ids.is_empty()&&max_tokens>0&&
            prompt_ids.len().checked_add(max_tokens as usize).is_some_and(|n|n<=self.max_ctx as usize)&&
            eos_ids.len()<=64&&prompt_ids.iter().chain(eos_ids).all(|v|*v>=0)&&
            sampling.vimg_frames.is_empty()&&sampling.mrope_grids.is_empty(),
            "continuous LAB requires bounded text request");
        let req_id=loop{
            let old=self.req_seq.load(Ordering::Acquire);
            let next=old.checked_add(1).filter(|n|*n<=i64::MAX as u64).ok_or_else(||anyhow::anyhow!("request id exhausted"))?;
            if self.req_seq.compare_exchange_weak(old,next,Ordering::AcqRel,Ordering::Acquire).is_ok(){break next;}
        };
        let drafter=self.draft_controls.request_drafter(if self.draft_mode=="off"{0}else{1}); // same model MTP only, honor explicit spec switch
        let base=build_fusion_gen_request(req_id,max_tokens,eos_ids,prompt_ids,drafter,sampling);
        let r=continuous_transport::run_on_owned_socket(
            self.owned_socket(Duration::from_secs(2))?,caps,req_id,&base,priority,
            prompt_ids.len() as u64,max_tokens,drafter==0,control,cancel,timeout,|e|match e{
                continuous_transport::BatchEvent::Prefill{total,cached}=>on_event(FusionStreamEvent::Prefill{total,cached}),
                continuous_transport::BatchEvent::Token{token_id,logprob}=>on_event(FusionStreamEvent::Token{token_id,logprob:logprob.unwrap_or(0.)}),
            });
        match r{
            Ok(terminal)=>{
                let done=parse_fusion_done_line(&terminal.line);
                on_event(FusionStreamEvent::Done(done.clone()));Ok(done)
            }
            Err(e)=>{
                if e.cleanup_unknown{
                    // An unknown generation must not release a permit and
                    // let more work reuse stale KV. Stop only this owned LAB
                    // Job; peers on that same private worker fail explicitly.
                    self.stop_checked().map_err(|cleanup|anyhow::Error::new(crate::job::CleanupUnverified(
                        format!("continuous LAB failed: {e}; cleanup unverified: {cleanup:#}"))))?;
                }
                Err(e.into())
            }
        }
    }

    /// Queue-owned private LAB API. Exactly one scheduler per verified native
    /// instance. A paused request keeps its permit and physical KV; cancellation
    /// before admission never starts BGEN. A dropped async caller requests
    /// native cancellation rather than leaving a background generation.
    pub async fn generate_continuous_lab_queued<F>(self:Arc<Self>,request_id:String,session_key:String,
        prompt_ids:Vec<i32>,max_tokens:u32,eos_ids:Vec<i32>,sampling:FusionSamplingParams,
        priority:i8,control:Arc<BatchRequestControl>,timeout:Duration,on_event:F)->anyhow::Result<FusionDoneInfo>
    where F:FnMut(FusionStreamEvent)->bool+Send+'static{
        let queue=self.continuous_batch_scheduler().ok_or_else(||anyhow::anyhow!("owned continuous LAB scheduler not ready"))?;
        let cancel=control.claim_queue().map_err(|e|anyhow::anyhow!(e))?;
        struct CancelOnDrop {control:Arc<BatchRequestControl>,armed:bool}
        impl Drop for CancelOnDrop{
            fn drop(&mut self){
                if self.armed{self.control.cancel();self.control.queue_failed();}
            }
        }
        let mut drop_cancel=CancelOnDrop{control:control.clone(),armed:true};
        let guard=match queue.acquire_with_native_offload(request_id,session_key,Some(cancel),priority,||self.continuous_offloaded_requests()>0).await{
            Ok(g)=>g,Err(e)=>{control.queue_failed();drop_cancel.armed=false;return Err(e);}
        };
        let worker=self.clone();
        let ctl=control.clone();
        let joined=tokio::task::spawn_blocking(move||{
            let cancelled=guard.cancelled.clone();
            let r=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||{
                let _registered=worker.register_continuous_control(guard.request_id.clone(),priority,ctl.clone())?;
                worker.generate_continuous_lab_blocking(&prompt_ids,max_tokens,&eos_ids,&sampling,priority,
                    &ctl,Some(&cancelled),timeout,on_event)
            }));
            let result=match r{
                Ok(v)=>v,
                Err(_)=>{
                    let cleanup=worker.stop_checked();
                    match cleanup{
                        Ok(())=>Err(anyhow::anyhow!("continuous LAB generation callback panicked; owned worker reclaimed")),
                        Err(e)=>Err(anyhow::Error::new(crate::job::CleanupUnverified(format!("continuous LAB panic; cleanup unverified: {e:#}")))),
                    }
                }
            };
            if result.is_err(){ctl.queue_failed();}
            match &result{
                Ok(v) if matches!(v.reason.as_str(),"cancel"|"cancelled")=>guard.mark_cancelled(),
                Ok(_)=>guard.mark_completed(),
                Err(_) if ctl.phase()==BatchPhase::Cancelled=>guard.mark_cancelled(),
                Err(_)=>guard.mark_failed(),
            }
            result
        }).await;
        drop_cancel.armed=false;
        match joined{
            Ok(v)=>v,
            Err(e)=>{
                self.stop_checked().map_err(|cleanup|anyhow::Error::new(crate::job::CleanupUnverified(
                    format!("continuous LAB task failed: {e}; cleanup unverified: {cleanup:#}"))))?;
                Err(anyhow::anyhow!("continuous LAB task failed: {e}"))
            }
        }
    }

    /// Blocking streaming `GEN` request sending events via callback (runs cleanly in `spawn_blocking`).
    pub fn generate_blocking<F>(
        &self,
        prompt_ids: &[i32],
        max_tokens: u32,
        eos_ids: &[i32],
        sampling: &FusionSamplingParams,
        cancel: Option<&AtomicBool>,
        mut on_event: F,
    ) -> anyhow::Result<FusionDoneInfo>
    where
        F: FnMut(FusionStreamEvent) -> bool,
    {
        if self.grammar_artifacts.lock().is_some()||self.continuous_launch.is_some() {
            anyhow::bail!("isolated LAB worker requires its explicit generation transport");
        }
        if cancel.is_some_and(|f| f.load(Ordering::Acquire)) { anyhow::bail!("request cancelled"); }
        let effective_max_tokens = max_tokens.max(1);
        let total_needed = prompt_ids.len().saturating_add(effective_max_tokens as usize);
        if prompt_ids.is_empty() || total_needed > self.max_ctx as usize {
            anyhow::bail!(
                "输入与输出预算超出当前上下文窗口上限：输入 {} + 输出预留 {} = {} > 窗口上限 {}（禁止静默截断输入，请缩短对话或调高上下文档位）",
                prompt_ids.len(),
                effective_max_tokens,
                total_needed,
                self.max_ctx
            );
        }
        struct InflightGuard<'a>(&'a AtomicUsize);
        impl Drop for InflightGuard<'_> {
            fn drop(&mut self) { self.0.fetch_sub(1, Ordering::AcqRel); }
        }
        let now_inflight = self.active_inflight.fetch_add(1, Ordering::AcqRel) + 1;
        let _inflight_guard = InflightGuard(&self.active_inflight);
        self.peak_inflight.fetch_max(now_inflight, Ordering::AcqRel);
        let req_id = self.req_seq.fetch_add(1, Ordering::Relaxed) + 1;
        let requested = choose_fusion_drafter(
            &self.draft_mode,
            sampling.sample,
            sampling.temp,
            sampling.enable_thinking,
        );
        let mut drafter=self.draft_controls.request_drafter(requested);
        if drafter==2 && !self.native_info_receipt.is_some_and(|i|i.dflash2_available) {
            anyhow::ensure!(self.draft_mode=="auto","explicit DFlash2 requested but the owned worker did not verify it available");
            drafter=if self.native_info_receipt.is_some_and(|i|i.mtp_available){if self.draft_controls.prompt_lookup {4}else{1}}else{0};
        }
        if drafter==1 && !self.native_info_receipt.is_some_and(|i|i.mtp_available) {
            anyhow::ensure!(self.draft_mode=="auto","pure MTP requested but the owned worker did not verify it available");
            drafter=0;
        }
        let req_line = build_fusion_gen_request(req_id, effective_max_tokens, eos_ids, prompt_ids, drafter, sampling);
        let mut sock = self.owned_socket(Duration::from_secs(15))?;
        sock.set_read_timeout(Some(Duration::from_secs(2)))?;
        sock.set_write_timeout(Some(Duration::from_secs(15)))?;
        sock.write_all(req_line.as_bytes())?;
        for frame in &sampling.vimg_frames {
            if frame.len() >= 16 && &frame[0..4] == &0x56494D31u32.to_le_bytes() {
                sock.write_all(frame)?;
            } else {
                let packed = pack_vimg_frame_bytes(frame);
                sock.write_all(&packed)?;
            }
        }
        sock.flush()?;

        let mut cancelled = false;
        let mut buf: Vec<u8> = Vec::with_capacity(65536);
        let mut tmp = [0u8; 65536];
        let mut scan_pos = 0usize;
        let mut deadline = Instant::now() + Duration::from_secs(1800);

        loop {
            if !cancelled && cancel.map(|c| c.load(Ordering::Acquire)).unwrap_or(false) {
                cancelled = true;
                deadline = deadline.min(Instant::now()+Duration::from_secs(3));
                let _ = sock.write_all(format!("X {req_id}\n").as_bytes());
                let _ = sock.flush();
            }
            let newline_rel = buf[scan_pos..].iter().position(|&b| b == b'\n');
            if newline_rel.is_none() {
                if scan_pos > 0 {
                    buf.drain(..scan_pos);
                    scan_pos = 0;
                }
                if Instant::now() > deadline {
                    let _ = sock.write_all(format!("X {req_id}\n").as_bytes());
                    anyhow::bail!("maxnova-igpu-engine GEN timeout");
                }
                match sock.read(&mut tmp) {
                    Ok(0) => anyhow::bail!("maxnova-igpu-engine closed socket mid-GEN"),
                    Ok(n) => { if buf.len()+n>1024*1024 {anyhow::bail!("GEN response line exceeds limit");} buf.extend_from_slice(&tmp[..n]);},
                    Err(e)
                        if matches!(
                            e.kind(),
                            std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                        ) =>
                    {
                        continue;
                    }
                    Err(e) => return Err(e.into()),
                }
                continue;
            }
            let line_end = scan_pos + newline_rel.unwrap();
            let raw_slice = &buf[scan_pos..line_end];
            scan_pos = line_end + 1;
            let s_owned;
            let s = match std::str::from_utf8(raw_slice) {
                Ok(utf8) => utf8.trim(),
                Err(_) => {
                    s_owned = String::from_utf8_lossy(raw_slice);
                    s_owned.trim()
                }
            };
            if s.is_empty() {
                continue;
            }
            let mut it = s.split_ascii_whitespace();
            let Some(verb) = it.next() else { continue; };
            match verb {
                "C" => {
                    let (Some(id_s), Some(tot_s), Some(cac_s)) = (it.next(), it.next(), it.next()) else { continue; };
                    if id_s.parse::<u64>().ok() == Some(req_id) && !cancelled {
                        let total = tot_s.parse::<u64>().unwrap_or(0);
                        let cached = cac_s.parse::<u64>().unwrap_or(0);
                        on_event(FusionStreamEvent::Prefill { total, cached });
                    }
                }
                "T" => {
                    let (Some(id_s), Some(tok_s)) = (it.next(), it.next()) else { continue; };
                    if id_s.parse::<u64>().ok() != Some(req_id) {
                        continue;
                    }
                    let token_id = tok_s.parse::<i32>()?;
                    let logprob = it
                        .next()
                        .and_then(|v| v.parse::<f64>().ok())
                        .unwrap_or(0.0);
                    if !cancelled { deadline = Instant::now() + Duration::from_secs(300); }
                    if !cancelled && !on_event(FusionStreamEvent::Token { token_id, logprob }) {
                        cancelled = true;
                        deadline=deadline.min(Instant::now()+Duration::from_secs(3));
                        let _ = sock.write_all(format!("X {req_id}\n").as_bytes());
                        let _ = sock.flush();
                    }
                }
                "D" => {
                    let info = parse_fusion_done_line(s);
                    if info.req_id == req_id {
                        if !info.ok || !matches!(info.reason.as_str(),"stop"|"done"|"eos"|"length"|"cancel"|"cancelled"|"max_tokens") {anyhow::bail!("GEN failed: {}",info.reason);}
                        let sm = match info.drafter {
                            0 => "serial",
                            1 => "mtp",
                            2 => "dflash2",
                            _ => self.draft_mode.as_str(),
                        };
                        *self.active_spec_mode.lock() = sm.to_string();
                        if !sampling.vimg_frames.is_empty() && info.ok && info.n_gen > 0 {
                            self.vision_e2e_verified.store(true, Ordering::Release);
                        }
                        on_event(FusionStreamEvent::Done(info.clone()));
                        return Ok(info);
                    }
                }
                _ => {}
            }
        }
    }
}

impl Drop for MaxNovaFusionWorker {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concurrent_owned_worker_port_reservation_never_reuses_logical_gap(){
        // Get an OS-assigned private port; never choose or stop a user service.
        let initial=TcpListener::bind(("127.0.0.1",0)).unwrap();let preferred=initial.local_addr().unwrap().port();
        let alien=initial;let mut first=OwnedPortLease::reserve(preferred).unwrap();assert_ne!(first.port,preferred);
        assert!(TcpListener::bind(("127.0.0.1",first.port)).is_err(),"pre-spawn OS probe must still be held");
        first.release_probe_for_spawn();let reserved=first.port;
        let second=OwnedPortLease::reserve(reserved).unwrap();assert_ne!(second.port,reserved,"logical gap remains protected");
        let barrier=Arc::new(std::sync::Barrier::new(24));let(tx,rx)=std::sync::mpsc::channel();let mut threads=Vec::new();
        for _ in 0..24{let b=barrier.clone();let tx=tx.clone();threads.push(std::thread::spawn(move||{b.wait();let mut p=OwnedPortLease::reserve(reserved).unwrap();p.release_probe_for_spawn();tx.send(p).unwrap();}));}
        drop(tx);let all=rx.into_iter().collect::<Vec<_>>();for t in threads{t.join().unwrap();}
        let ports=all.iter().map(|p|p.port).collect::<std::collections::BTreeSet<_>>();assert_eq!(ports.len(),24);assert!(!ports.contains(&reserved));assert!(!ports.contains(&second.port));
        assert_eq!(alien.local_addr().unwrap().port(),preferred);drop(all);drop(second);drop(first);
        // Verified release allows picking the same port again, if the OS
        // still reports it free. Third-party ownership is never overridden.
        if let Ok(check)=TcpListener::bind(("127.0.0.1",reserved)){drop(check);let p=OwnedPortLease::reserve(reserved).unwrap();assert_eq!(p.port,reserved);}
    }
    #[test]
    #[ignore="private owned CPU substitute invoked by continuous_owned_queue_sixteen only"]
    fn continuous_owned_cpu_helper(){
        let Some(file)=std::env::var_os("MAXNOVA_CONTINUOUS_CPU_LISTEN")else{return};
        let offload=std::env::var("MAXNOVA_CONTINUOUS_CPU_OFFLOAD").as_deref()==Ok("1");
        let saw_spill=Arc::new(AtomicBool::new(false));
        let listener=TcpListener::bind(("127.0.0.1",0)).unwrap();
        let mut port=std::fs::OpenOptions::new().write(true).create_new(true).open(file).unwrap();
        writeln!(port,"{}",listener.local_addr().unwrap().port()).unwrap();drop(port);
        listener.set_nonblocking(true).unwrap();
        let deadline=Instant::now()+Duration::from_secs(30);
        while Instant::now()<deadline{
            match listener.accept(){
                Ok((mut stream,_))=>{let saw_spill=saw_spill.clone();std::thread::spawn(move||->std::io::Result<()>{
                    // Winsock accept inherits the listener's nonblocking
                    // flag; Linux accept normally doesn't. Our fixture is a
                    // blocking line protocol and must explicitly restore it.
                    stream.set_nonblocking(false)?;
                    stream.set_read_timeout(Some(Duration::from_secs(8)))?;
                    let mut r=BufReader::new(stream.try_clone()?);
                    let mut line=String::new();r.read_line(&mut line)?;
                    if line.trim()!="BATCHINFO"{return Ok(());}
                    writeln!(stream,"BATCHINFO LAB_V1 resident=16 segments=8 plain=1 resident_pause=1 offload={}",u8::from(offload))?;
                    line.clear();if r.read_line(&mut line)?==0{return Ok(());}
                    let f:Vec<_>=line.split_whitespace().collect();
                    assert_eq!(f[0],"BGEN");
                    let req=f[2].parse::<u64>().unwrap();let max=f[3].parse::<u32>().unwrap();
                    let ne=f[4].parse::<usize>().unwrap();let np=f[5+ne].parse::<u64>().unwrap();
                    let marker=f[6+ne].parse::<i32>().unwrap();
                    if offload&&marker==99{
                        let until=Instant::now()+Duration::from_secs(4);
                        while !saw_spill.load(Ordering::Acquire){
                            assert!(Instant::now()<until,"urgent work did not receive actual spill command");
                            std::thread::sleep(Duration::from_millis(2));
                        }
                        std::thread::sleep(Duration::from_millis(160));
                    }
                    writeln!(stream,"C {req} {np} 0")?;writeln!(stream,"T {req} {marker}")?;
                    if marker==99{
                        writeln!(stream,"T {req} 100\nD {req} length {np} {max} 1 1 0 0 0 0 0")?;
                        return Ok(());
                    }
                    let mut paused=false;let mut spilled=false;
                    loop{
                        line.clear();if r.read_line(&mut line)?==0{return Ok(());}
                        let f:Vec<_>=line.split_whitespace().collect();
                        assert_eq!(f[1].parse::<u64>().unwrap(),req);
                        match f[0]{
                            "PAUSE"=>{paused=true;writeln!(stream,"P {req} paused")?;}
                            "SPILLPAUSE" if offload=>{paused=true;spilled=true;writeln!(stream,"P {req} offloaded")?;saw_spill.store(true,Ordering::Release);}
                            "PSTAT"=>writeln!(stream,"P {req} {}",if spilled{"offloaded"}else if paused{"paused"}else{"running"})?,
                            "RESUME"=>{
                                assert!(paused);writeln!(stream,"P {req} resuming\nT {req} {}\nD {req} length {np} {max} 1 1 0 0 0 0 0",marker+1)?;
                                return Ok(());
                            }
                            "X"=>{writeln!(stream,"D {req} cancel 0 0 0.0 0.0")?;return Ok(());}
                            v=>panic!("unexpected fixture command {v}"),
                        }
                    }
                });}
                Err(e) if e.kind()==std::io::ErrorKind::WouldBlock=>std::thread::sleep(Duration::from_millis(2)),
                Err(e)=>panic!("{e}"),
            }
        }
    }

    #[tokio::test(flavor="multi_thread",worker_threads=4)]
    async fn continuous_owned_queue_sixteen(){continuous_owned_queue(false).await;}
    #[tokio::test(flavor="multi_thread",worker_threads=4)]
    async fn continuous_owned_auto_spill_urgent(){continuous_owned_queue(true).await;}

    async fn continuous_owned_queue(offload:bool){
        let tmp=std::env::temp_dir().join(format!("maxnova-cont-owned-{}",uuid::Uuid::new_v4()));
        std::fs::create_dir(&tmp).unwrap();
        let file=tmp.join("port");
        let mut cmd=Command::new(std::env::current_exe().unwrap());
        cmd.args(["--exact","worker_igpu::tests::continuous_owned_cpu_helper","--ignored","--nocapture"])
            .env("MAXNOVA_CONTINUOUS_CPU_LISTEN",&file)
            .env("MAXNOVA_CONTINUOUS_CPU_OFFLOAD",if offload{"1"}else{"0"})
            .stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
        let (mut child,job)=spawn_owned(&mut cmd).unwrap();
        let now=Instant::now();
        let port=loop{
            if let Some(p)=std::fs::read_to_string(&file).ok().and_then(|s|s.trim().parse::<u16>().ok()){break p;}
            if now.elapsed()>Duration::from_secs(5){
                let _=stop_owned(Some(child),Some(job));panic!("private CPU helper did not bind");
            }
            assert!(child.try_wait().unwrap().is_none());
            tokio::time::sleep(Duration::from_millis(10)).await;
        };
        let mut w=cpu_fixture(port,child,job,&tmp);
        let cap=continuous_transport::probe_owned_socket(w.owned_socket(Duration::from_secs(2)).unwrap()).unwrap();
        assert_eq!(cap.resident_slots(),16);
        assert_eq!(cap.offload(),offload);
        w.continuous_launch=Some(ContinuousLaunch{slots:16,pool_tokens:65536,exe_sha256:[1;32],offload,packed_sampling:false});
        *w.continuous_capability.get_mut()=Some(cap);
        *w.continuous_scheduler.get_mut()=Some(if offload{crate::scheduler::NovaConcurrentScheduler::new_verified_offload_lab(16).unwrap()}
            else{crate::scheduler::NovaConcurrentScheduler::new_verified_continuous_lab(16).unwrap()});
        let w=Arc::new(w);
        let s=w.continuous_batch_scheduler().unwrap();let mut ctrls=Vec::new();let mut tasks=Vec::new();
        for n in 0..16{
            let c=Arc::new(BatchRequestControl::default());if !offload{c.pause();}ctrls.push(c.clone());
            let w=w.clone();
            tasks.push(tokio::spawn(async move{w.generate_continuous_lab_queued(
                format!("fixture-{n}"),"".into(),vec![n+1,2],2,vec![9],FusionSamplingParams::default(),
                0,c,Duration::from_secs(8),|_|true).await}));
        }
        tokio::time::timeout(Duration::from_secs(5),async{
            while ctrls.iter().any(|c|c.phase()!=if offload{BatchPhase::Running}else{BatchPhase::Paused}){
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        }).await.unwrap();
        assert_eq!(s.status().active_count,16);
        let late=tokio::spawn(w.clone().generate_continuous_lab_queued(
            "late".into(),"".into(),vec![99,2],2,vec![9],FusionSamplingParams::default(),2,
            Arc::new(BatchRequestControl::default()),Duration::from_secs(8),|_|true));
        if offload{
            tokio::time::timeout(Duration::from_secs(3),async{
                while w.continuous_offloaded_requests()!=1{tokio::time::sleep(Duration::from_millis(3)).await;}
            }).await.unwrap();
            assert_eq!(s.status().active_count,17);assert_eq!(s.status().native_resident_capacity,Some(16));
            let which=ctrls.iter().position(|c|c.phase()==BatchPhase::Offloaded).unwrap();
            assert_eq!(late.await.unwrap().unwrap().n_gen,2);
            let first=tasks.remove(which).await.unwrap().unwrap();
            assert_eq!(first.reason,"length");ctrls.remove(which);
        }else{
            tokio::time::timeout(Duration::from_secs(2),async{
                while s.status().queued_count!=1{tokio::time::sleep(Duration::from_millis(5)).await;}
            }).await.unwrap();
            assert_eq!(s.status().active_count,16);
            ctrls[0].resume();
            let first=tasks.remove(0).await.unwrap().unwrap();
            assert_eq!(first.n_gen,2);assert_eq!(first.reason,"length");ctrls.remove(0);
            assert_eq!(late.await.unwrap().unwrap().n_gen,2);
        }
        for c in &ctrls{c.cancel();}
        for t in tasks{assert_eq!(t.await.unwrap().unwrap().reason,"cancel");}
        let stats=s.status();
        assert_eq!((stats.active_count,stats.queued_count,stats.completed_total,stats.cancelled_total,stats.failed_total),(0,0,2,15,0));
        w.stop_checked().unwrap();assert!(TcpStream::connect(("127.0.0.1",port)).is_err());
        std::fs::remove_file(file).unwrap();std::fs::remove_dir(tmp).unwrap();
    }

    #[test]
    fn sidecar_policy_exact_mode_and_native_env_binding(){
        let ordinary=fusion_sidecar_policy("dflash2",true,false,false);assert!(matches!(ordinary.dflash2,RequestMode::Required));assert!(ordinary.external_ple&&ordinary.external_mtp);
        let disabled=fusion_sidecar_policy("dflash2",false,false,false);assert!(matches!(disabled.dflash2,RequestMode::Disabled));
        let resident=fusion_sidecar_policy("mtp",true,false,true);assert!(resident.external_ple&&!resident.external_mtp);assert!(matches!(resident.mtp,RequestMode::Required)&&matches!(resident.vision,RequestMode::Disabled));
        let jgen=fusion_sidecar_policy("auto",true,true,false);assert!(!jgen.external_ple&&!jgen.external_mtp&&matches!(jgen.vision,RequestMode::Disabled));
        let tmp=std::env::temp_dir().join(format!("maxnova-sidecar-worker-{}",uuid::Uuid::new_v4()));std::fs::create_dir(&tmp).unwrap();
        let model=crate::model_sidecars::fixture_external_ple(&tmp).unwrap();
        let alien=tmp.join("engram-0-unbound.gguf");std::fs::write(&alien,b"unrelated fixture file").unwrap();
        let lease=Arc::new(model_sidecars::verify(&model,None,fusion_sidecar_policy("off",false,false,true),None).unwrap());
        assert!(lease.external_ple_required&&lease.ple_path().is_some());assert_ne!(lease.ple_path().unwrap(),alien);
        let mut w=MaxNovaFusionWorker::new(FusionWorkerConfig{exe:tmp.join("never-run.exe"),model:model.clone(),repo_root:tmp.clone(),scan_dirs:vec![tmp.clone()],max_ctx:4096,chunk:512,preferred_port:1,v5_mode:"auto".into(),draft_mode:"off".into(),draft_controls:FusionDraftControls{spec_decode:false,prompt_lookup:false,draft_graph:false},parallel_slots:1,kv_paged:true,kvsnap_enabled:false,kvsnap_quota_mib:0,kvsnap_dir:String::new(),cvec_path:String::new(),cvec_mode:"project".into(),cvec_scale:1.,cvec_layers:String::new()});
        w.attach_verified_sidecars(lease.clone()).unwrap();
        let env=w.build_env_from([("QWENOX_GGUF_PLE".into(),alien.to_string_lossy().into_owned()),("QWENOX_GGUF_MTP".into(),alien.to_string_lossy().into_owned()),("MAXNOVA_DFLASH2_GGUF".into(),alien.to_string_lossy().into_owned())]).into_iter().collect::<BTreeMap<_,_>>();
        assert_eq!(env["QWENOX_GGUF_PLE"],lease.ple_path().unwrap().to_string_lossy());assert_eq!(env["QWENOX_GGUF_MTP"],"none");assert!(!env.contains_key("QWENOX_DFLASH2"));
        assert!(check_bound_sidecar_policy(&lease,&fusion_sidecar_policy("off",false,true,false)).is_err(),"JGEN cannot silently remove required external PLE");
        lease.verify_unchanged(&model).unwrap();assert!(!w.alive());assert_eq!(std::fs::read(&alien).unwrap(),b"unrelated fixture file");
        w.stop_checked().unwrap();drop(w);drop(lease);std::fs::remove_dir_all(tmp).unwrap();
    }
    #[test]
    fn sidecar_all_selected_roles_reach_only_verified_native_args(){
        let tmp=std::env::temp_dir().join(format!("maxnova-sidecar-all-worker-{}",uuid::Uuid::new_v4()));std::fs::create_dir(&tmp).unwrap();
        let model=crate::model_sidecars::fixture_all_sidecars(&tmp).unwrap();
        let policy=fusion_sidecar_policy("auto",true,false,false);
        let lease=Arc::new(model_sidecars::verify(&model,None,policy,None).unwrap());
        assert!(lease.ple_path().is_some()&&lease.mtp_path().is_some()&&lease.dflash2_path().is_some()&&lease.mmproj_path().is_some());
        let mut w=MaxNovaFusionWorker::new(FusionWorkerConfig{exe:tmp.join("never-run.exe"),model:model.clone(),repo_root:tmp.clone(),scan_dirs:vec![tmp.clone()],max_ctx:4096,chunk:512,preferred_port:1,v5_mode:"auto".into(),draft_mode:"auto".into(),draft_controls:FusionDraftControls{spec_decode:true,prompt_lookup:true,draft_graph:false},parallel_slots:1,kv_paged:true,kvsnap_enabled:false,kvsnap_quota_mib:0,kvsnap_dir:String::new(),cvec_path:String::new(),cvec_mode:"project".into(),cvec_scale:1.,cvec_layers:String::new()});
        w.attach_verified_sidecars(lease.clone()).unwrap();
        let stale=[("QWENOX_GGUF_PLE","old-ple"),("QWENOX_GGUF_MTP","old-mtp"),("QWENOX_DFLASH2","old-df2"),("MAXNOVA_DFLASH2_GGUF","old-df2-path"),("QWENOX_MMPROJ","old-mmproj"),("QWENOX_VISION_TOWER","old-vision")];
        let env=w.build_env_from(stale.into_iter().map(|(k,v)|(k.into(),v.into()))).into_iter().collect::<BTreeMap<_,_>>();
        assert_eq!(env["QWENOX_GGUF_PLE"],lease.ple_path().unwrap().to_string_lossy());assert_eq!(env["QWENOX_GGUF_MTP"],lease.mtp_path().unwrap().to_string_lossy());assert_eq!(env["QWENOX_DFLASH2"],lease.dflash2_path().unwrap().to_string_lossy());
        assert!(!env.contains_key("QWENOX_MMPROJ")&&!env.contains_key("QWENOX_VISION_TOWER")&&!env.contains_key("MAXNOVA_DFLASH2_GGUF"));
        let mut cmd=Command::new("never-run");w.apply_bound_vision_arg(&mut cmd,false);let args=cmd.get_args().collect::<Vec<_>>();assert_eq!(args,[std::ffi::OsStr::new("--vision-tower"),lease.mmproj_path().unwrap().as_os_str()]);
        let mut lab=Command::new("never-run");w.apply_bound_vision_arg(&mut lab,true);assert_eq!(lab.get_args().count(),0);assert!(w.vision_tower_path.is_none());
        assert_eq!(w.model_binding_status()["verified_model_binding"],true);assert!(w.model_binding_status()["manifest_sha256"].is_string());assert!(check_bound_sidecar_policy(&lease,&fusion_sidecar_policy("off",false,false,true)).is_err());
        w.stop_checked().unwrap();drop(w);drop(lease);std::fs::remove_dir_all(tmp).unwrap();
    }
    #[test]
    fn continuous_direct_public_fusion_entries_cannot_bypass_central_hold(){
        let tmp=std::env::temp_dir().join(format!("maxnova-hold-{}",uuid::Uuid::new_v4()));std::fs::create_dir(&tmp).unwrap();
        let mut w=MaxNovaFusionWorker::new(FusionWorkerConfig{exe:tmp.join("never-run.exe"),model:tmp.join("never-read.gguf"),repo_root:tmp.clone(),scan_dirs:vec![],max_ctx:4096,chunk:512,preferred_port:1,v5_mode:"auto".into(),draft_mode:"off".into(),draft_controls:FusionDraftControls{spec_decode:false,prompt_lookup:false,draft_graph:false},parallel_slots:1,kv_paged:true,kvsnap_enabled:false,kvsnap_quota_mib:0,kvsnap_dir:String::new(),cvec_path:String::new(),cvec_mode:"project".into(),cvec_scale:1.,cvec_layers:String::new()});
        assert!(w.start(Duration::from_secs(1),None).is_err());
        assert!(w.start_grammar_lab(true,Duration::from_secs(1),None).is_err());
        assert!(w.start_continuous_batch_lab(true,16,65536,[1;32],Duration::from_secs(1),None).is_err());
        assert!(!w.alive());assert!(!w.model.exists());assert_eq!(std::fs::read_dir(&tmp).unwrap().count(),0);std::fs::remove_dir(tmp).unwrap();
    }
    #[test]
    fn continuous_start_receipt_requires_exact_actual_pool_slots_and_exe(){
        use sha2::{Digest,Sha256};
        let cap=BatchCapabilities::parse("BATCHINFO LAB_V1 resident=16 segments=8 plain=1 resident_pause=1 offload=0").unwrap();
        let args=ContinuousLaunch{slots:16,pool_tokens:65536,exe_sha256:[1;32],offload:false,packed_sampling:false};
        let good="I 1 0 8192 8 0 0 0 0 0 16 8192 1 1 65536 1";
        assert_eq!(continuous_info_receipt(good,cap,8192,args).unwrap().slots,16);
        let packed=BatchCapabilities::parse("BATCHINFO LAB_V1 resident=16 segments=8 plain=1 resident_pause=1 offload=0 packed=1").unwrap();
        assert!(continuous_info_receipt(good,packed,8192,args).is_err());
        let packed_args=ContinuousLaunch{packed_sampling:true,..args};
        assert!(continuous_info_receipt(good,cap,8192,packed_args).is_err());
        assert!(continuous_info_receipt(good,packed,8192,packed_args).is_ok());
        assert!(continuous_info_receipt(&good.replace("65536","32768"),cap,8192,args).is_err());
        assert!(continuous_info_receipt(&good.replace("16 8192","8 8192"),cap,8192,args).is_err());
        assert!(continuous_info_receipt(good,cap,4096,args).is_err());
        let root=std::env::temp_dir().join(format!("maxnova-cont-id-{}",uuid::Uuid::new_v4()));
        let dir=root.join("continuous-batch-lab/bin");std::fs::create_dir_all(&dir).unwrap();
        let exe=dir.join("maxnova-igpu-engine-r6-continuous-lab.exe");
        std::fs::write(&exe,b"owned synthetic lab candidate, not executable").unwrap();
        let hash:[u8;32]=Sha256::digest(b"owned synthetic lab candidate, not executable").into();
        assert!(verify_continuous_exe(&exe,&root,hash).is_ok());
        assert!(verify_continuous_exe(&exe,&root,[0;32]).is_err());
        assert!(verify_continuous_exe(&exe,&root,[1;32]).is_err());
        std::fs::write(&exe,b"replaced synthetic artifact").unwrap();
        assert!(verify_continuous_exe(&exe,&root,hash).is_err());
        std::fs::remove_file(exe).unwrap();std::fs::remove_dir(dir).unwrap();
        std::fs::remove_dir(root.join("continuous-batch-lab")).unwrap();std::fs::remove_dir(root).unwrap();
    }

    #[test]
    fn cache_controls_scrub_case_aliases_and_use_exact_mib_quota(){
        let dir=std::env::temp_dir().join("owned-cache-example");let dir=dir.to_str().unwrap();
        let aliases=["qwenox_kvsnap","QwEnOx_KvSnAp_DiR","qwenox_kvsnap_max_gb"];
        let config=CacheLaunchSettings::from_config(true,513,dir,false).unwrap();
        let mut cmd=Command::new("never-run");
        for key in aliases{cmd.env(key,"wrong unowned value");}
        cmd.env("KEEP_UNRELATED_ENV","ok");
        config.apply(&mut cmd,aliases.map(std::ffi::OsString::from));
        let env=cmd.get_envs().collect::<Vec<_>>();
        for (k,v) in config.env(){
            let set=env.iter().filter(|(x,y)|x.to_string_lossy().eq_ignore_ascii_case(k)&&y.is_some()).collect::<Vec<_>>();
            assert_eq!(set.len(),1);assert_eq!(set[0].1.unwrap(),std::ffi::OsStr::new(&v));
        }
        assert!(env.iter().any(|(k,v)|*k=="KEEP_UNRELATED_ENV"&&*v==Some(std::ffi::OsStr::new("ok"))));
        for mib in 1..=65536 {
            let v=CacheLaunchSettings::from_config(true,mib,dir,false).unwrap().env()[2].1.parse::<f64>().unwrap();
            assert_eq!(v*1073741824.0,f64::from(mib)*1048576.0);
        }
        assert!(CacheLaunchSettings::from_config(true,65537,dir,false).is_err());
        assert!(CacheLaunchSettings::from_config(true,512,"",false).is_err());
        assert!(CacheLaunchSettings::from_config(true,512,"relative",false).is_err());
        for off in [CacheLaunchSettings::from_config(false,4096,dir,false).unwrap(),
            CacheLaunchSettings::from_config(true,0,dir,false).unwrap(),
            CacheLaunchSettings::from_config(true,4096,dir,true).unwrap()] {
            assert_eq!(off.env()[0].1,"0");assert_eq!(off.env()[1].1,"");assert_eq!(off.env()[2].1,"0.0000000000");
        }
    }

    #[test]
    fn disk_cache_requires_exact_live_lease_before_launch() {
        let root=std::env::temp_dir().join(format!("maxnova-fusion-cache-test-{}",uuid::Uuid::new_v4()));
        std::fs::create_dir(&root).unwrap();let root=root.canonicalize().unwrap();
        let dir=root.join("owned").join("gguf");
        let owned=crate::cache::OwnedDiskCache::claim(&root,&dir,"fusion-fixture").unwrap();
        let lease=Arc::new(owned.acquire_for_native("gguf").unwrap());
        let mut w=MaxNovaFusionWorker::new(FusionWorkerConfig{exe:root.join("never-run"),model:root.join("never-run.gguf"),repo_root:root.clone(),scan_dirs:vec![],max_ctx:8192,chunk:1024,preferred_port:1,v5_mode:"auto".into(),draft_mode:"off".into(),draft_controls:FusionDraftControls{spec_decode:false,prompt_lookup:false,draft_graph:false},parallel_slots:1,kv_paged:false,kvsnap_enabled:true,kvsnap_quota_mib:513,kvsnap_dir:dir.to_str().unwrap().into(),cvec_path:String::new(),cvec_mode:"project".into(),cvec_scale:1.,cvec_layers:String::new()});
        let cache=CacheLaunchSettings::from_config(true,513,dir.to_str().unwrap(),false).unwrap();
        assert!(w.verify_cache_launch(&cache).is_err());
        assert!(w.attach_native_cache_lease(lease.clone(),"basalt").is_err());
        w.kvsnap_dir=root.join("other").to_str().unwrap().into();
        assert!(w.attach_native_cache_lease(lease.clone(),"gguf").is_err());
        w.kvsnap_dir=dir.to_str().unwrap().into();
        w.attach_native_cache_lease(lease.clone(),"gguf").unwrap();
        assert!(w.verify_cache_launch(&cache).is_ok());
        std::fs::write(dir.join("foreign.txt"),"not cache").unwrap();
        assert!(w.verify_cache_launch(&cache).is_err());
        drop(w);drop(lease);std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    #[ignore="owned environment fixture only"]
    fn continuous_owned_launch_env_cpu_helper(){
        for (k,v) in std::env::vars(){
            if k.eq_ignore_ascii_case("QWENOX_CVEC")||k.eq_ignore_ascii_case("QWENOX_ARENA_CAP_GB_OVERRIDE")||
               k.eq_ignore_ascii_case("QWENOX_GGUF_PLE")||k.eq_ignore_ascii_case("QWENOX_UNKNOWN_EXTERNAL_BRIDGE")||
               k.eq_ignore_ascii_case("MAXNOVA_UNKNOWN_LAB")||k.eq_ignore_ascii_case("MAXNOVA_CONTINUOUS_OFFLOAD_LAB")||k.eq_ignore_ascii_case("MAXNOVA_CONTINUOUS_PACKED_SAMPLING_LAB")||
               k.eq_ignore_ascii_case("MTE_SIMULATE_TOTAL_RAM_GIB"){panic!("external launch parameter leaked: {k}={v}");}
        }
        assert_eq!(std::env::var("QWENOX_GGUF_MTP").unwrap(),"none");
        assert_eq!(std::env::var("QWENOX_PARALLEL").unwrap(),"3");
        assert_eq!(std::env::var("QWENOX_NOSPEC").unwrap(),"1");
        assert_eq!(std::env::var("MAXNOVA_MODE").unwrap(),"auto");
        assert_eq!(std::env::var("MAXNOVA_CONTINUOUS_BATCH_LAB").unwrap(),"1");
        assert!(std::env::var_os("PATH").is_some()||std::env::var_os("Path").is_some());
    }
    #[test]
    fn continuous_owned_launch_env_replaces_all_inherited_controls(){
        let tmp=std::env::temp_dir().join(format!("maxnova-env-{}",uuid::Uuid::new_v4()));
        std::fs::create_dir(&tmp).unwrap();
        let w=MaxNovaFusionWorker::new(FusionWorkerConfig{exe:tmp.join("cpu-substitute"),model:tmp.join("no-model.gguf"),repo_root:tmp.clone(),scan_dirs:vec![],max_ctx:4096,chunk:512,preferred_port:1,v5_mode:"auto".into(),draft_mode:"off".into(),draft_controls:FusionDraftControls{spec_decode:false,prompt_lookup:false,draft_graph:false},parallel_slots:3,kv_paged:true,kvsnap_enabled:false,kvsnap_quota_mib:0,kvsnap_dir:String::new(),cvec_path:String::new(),cvec_mode:"project".into(),cvec_scale:1.,cvec_layers:String::new()});
        let old=[("qwEnox_CveC","old-model"),("QWENOX_ARENA_CAP_GB_OVERRIDE","500"),("qwENOX_GGUF_PLE","old-ple"),("QWENOX_UNKNOWN_EXTERNAL_BRIDGE","1"),("maXNova_UNKnown_Lab","1"),("MAXNOVA_CONTINUOUS_OFFLOAD_LAB","1"),("MAXNOVA_CONTINUOUS_PACKED_SAMPLING_LAB","1"),("Mte_simulate_total_ram_gib","128"),("QWENOX_PARALLEL","16"),("MAXNOVA_MODE","old"),("QWENOX_GGUF_MTP","old-wrong.gguf")];
        let mut inherited:Vec<(String,String)>=old.iter().map(|(k,v)|(k.to_string(),v.to_string())).collect();
        if let Some(path)=std::env::var_os("PATH").or_else(||std::env::var_os("Path")){inherited.push(("PATH".into(),path.to_string_lossy().into_owned()));}
        let env=w.build_env_from(inherited);let map:BTreeMap<_,_>=env.iter().cloned().collect();
        for (k,_) in old.iter().take(8){assert!(!map.keys().any(|x|x.eq_ignore_ascii_case(k)));}
        assert_eq!(map["QWENOX_GGUF_MTP"],"none");assert_eq!(map["QWENOX_PARALLEL"],"3");assert_eq!(map["QWENOX_NOSPEC"],"1");assert_eq!(map["MAXNOVA_MODE"],"auto");
        let mut c=Command::new(std::env::current_exe().unwrap());
        c.args(["--exact","worker_igpu::tests::continuous_owned_launch_env_cpu_helper","--ignored","--nocapture"]);
        c.envs(old);apply_owned_launch_env(&mut c,&env,std::env::vars_os().map(|(k,_)|k).chain(old.iter().map(|(k,_)|std::ffi::OsString::from(k))));
        // Known explicit opt-in is applied only after the scrub.
        c.env("MAXNOVA_CONTINUOUS_BATCH_LAB","1").stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
        let (mut child,job)=spawn_owned(&mut c).unwrap();
        let until=Instant::now()+Duration::from_secs(5);
        let status=loop{if let Some(s)=child.try_wait().unwrap(){break s;}if Instant::now()>=until{let _=stop_owned(Some(child),Some(job));panic!("environment fixture timeout");}std::thread::sleep(Duration::from_millis(5));};
        assert!(status.success());stop_owned(Some(child),Some(job)).unwrap();std::fs::remove_dir(tmp).unwrap();
    }

    #[test]
    fn draft_controls_preserve_or_disable_real_native_flags_and_drafter_modes(){
        let enabled=FusionDraftControls{spec_decode:true,prompt_lookup:true,draft_graph:true};
        let off=FusionDraftControls{spec_decode:false,prompt_lookup:true,draft_graph:true};
        let no_lookup=FusionDraftControls{spec_decode:true,prompt_lookup:false,draft_graph:false};
        for n in 0..=4 {assert_eq!(enabled.request_drafter(n),n);assert_eq!(off.request_drafter(n),0);}
        assert_eq!(no_lookup.request_drafter(3),0);assert_eq!(no_lookup.request_drafter(4),1);
        assert_eq!(no_lookup.request_drafter(2),2);assert_eq!(no_lookup.request_drafter(1),1);
        let flags=off.flags().into_iter().collect::<BTreeMap<_,_>>();
        assert_eq!(flags["QWENOX_NOSPEC"],"1");assert_eq!(flags["QWENOX_NOSPEC_SAMPLE"],"1");
        for key in ["QWENOX_DF2_LOOKUP","QWENOX_DF2_SAMPLE_LOOKUP","QWENOX_DF2_WIDE_COPY","QWENOX_JOINT","QWENOX_JOINT_SAMPLED","QWENOX_MGRAPH","QWENOX_DF2_GRAPH"]{assert_eq!(flags[key],"0");}
        let flags=enabled.flags().into_iter().collect::<BTreeMap<_,_>>();assert!(!flags.contains_key("QWENOX_NOSPEC"));assert_eq!(flags["QWENOX_MGRAPH"],"1");
        let flags=no_lookup.flags().into_iter().collect::<BTreeMap<_,_>>();assert!(!flags.contains_key("QWENOX_NOSPEC"));assert_eq!(flags["QWENOX_DF2_WIDE_COPY"],"0");assert_eq!(flags["QWENOX_DF2_GRAPH"],"0");
        assert!(managed_draft_key("qwenoX_noSpec"));assert!(!managed_draft_key("QWENOX_KVSNAP"));
    }

    #[cfg(target_os="linux")]
    #[test]
    fn startup_failure_uses_checked_stop_and_propagates_unverified_cleanup(){
        // Only this test's disposable CPU child, not a model or GPU worker.
        let mut cmd_root=Command::new("/bin/sh");cmd_root.args(["-c","exec sleep 30"]);
        let(child,job)=spawn_owned(&mut cmd_root).unwrap();
        let dir=std::env::temp_dir();let w=cpu_fixture(1,child,job,&dir);
        let error=w.finish_startup(Err(anyhow::anyhow!("bad INFO receipt"))).unwrap_err();
        assert!(error.to_string().contains("bad INFO receipt"));assert!(!w.alive());assert!(w.stop_checked().is_ok());
        // A recorded negative cleanup receipt is a substitute for a failing
        // Windows Job query; prove classification rather than claim real Job verification.
        *w.stopped.lock()=Some(Err("Job query could not confirm zero".into()));
        let error=w.finish_startup(Err(anyhow::anyhow!("bad INFO receipt"))).unwrap_err();
        assert!(error.is::<crate::job::CleanupUnverified>());
        assert!(error.to_string().contains("bad INFO receipt")&&error.to_string().contains("Job query could not confirm zero"));
    }

    #[test]
    fn pack_vimg_frame_header_is_correct() {
        let payload = vec![0u8; 1536 * 4 * 2]; // 2 patches
        let frame = pack_vimg_frame_bytes(&payload);
        assert_eq!(frame.len(), 16 + payload.len());
        assert_eq!(u32::from_le_bytes(frame[0..4].try_into().unwrap()), VIMG_MAGIC);
        assert_eq!(u32::from_le_bytes(frame[4..8].try_into().unwrap()), 2);
        assert_eq!(
            u64::from_le_bytes(frame[8..16].try_into().unwrap()),
            payload.len() as u64
        );
    }

    #[test]
    fn grammar_lab_serial_constructor_never_falls_back() {
        let receipt=grammar_lab::LabReceipt::parse("JINFO LAB_V1 248320 248044 248046").unwrap();
        let mut sampling=FusionSamplingParams{sample:true,temp:0.7,top_k:20,top_p:0.95,
            seed:42,seeded:true,..Default::default()};
        let line=build_fusion_grammar_lab_request(&receipt,7,128,&[1,2,3],&sampling,
            grammar_lab::LabGrammar::Object).unwrap();
        assert_eq!(line,"JGEN 7 128 2 248044 248046 3 1 2 3 0 SAMPLE 0.7 20 0.95 0 42 SEEDED JGRAMMAR OBJECT\n");
        sampling.enable_thinking=true;
        assert!(build_fusion_grammar_lab_request(&receipt,7,128,&[1,2,3],&sampling,
            grammar_lab::LabGrammar::Object).is_err());
    }

    #[test]
    fn build_and_parse_fusion_protocol() {
        let s = FusionSamplingParams {
            sample: true,
            temp: 0.7,
            top_k: 20,
            top_p: 0.95,
            seed: 42,
            seeded: true,
            ..Default::default()
        };
        let req = build_fusion_gen_request(7, 256, &[248044, 248046], &[1, 2, 3], 4, &s);
        assert!(req.starts_with("GEN 7 256 2 248044 248046 3 1 2 3 4 SAMPLE 0.7 20 0.95 0 42 SEEDED\n"));
        let done = parse_fusion_done_line("D 7 eos 128 64 100.5 500.2 2 16 48 96 60 1 2 3");
        assert!(done.ok);
        assert_eq!(done.req_id, 7);
        assert_eq!(done.n_cached, 96);
        assert_eq!(done.commit, 48);
    }
}

#[cfg(test)]
pub(crate) fn verify_continuous_cpu_fixture(w:&mut MaxNovaFusionWorker,offload:bool){
    let cap=continuous_transport::probe_owned_socket(w.owned_socket(Duration::from_secs(2)).unwrap()).unwrap();
    assert_eq!(cap.resident_slots(),16);assert_eq!(cap.offload(),offload);
    w.continuous_launch=Some(ContinuousLaunch{slots:16,pool_tokens:65536,exe_sha256:[1;32],offload,packed_sampling:false});
    *w.continuous_capability.get_mut()=Some(cap);
    w.parallel_slots=cap.resident_slots();
    *w.continuous_scheduler.get_mut()=Some(if offload{crate::scheduler::NovaConcurrentScheduler::new_verified_offload_lab(16).unwrap()}
        else{crate::scheduler::NovaConcurrentScheduler::new_verified_continuous_lab(16).unwrap()});
}

#[cfg(test)]
pub(crate) fn cpu_fixture(port:u16, child: Child, job:JobGuard, root:&Path) -> MaxNovaFusionWorker {
    let mut w=MaxNovaFusionWorker::new(FusionWorkerConfig{exe:root.join("cpu-child"),model:root.join("model.gguf"),repo_root:root.into(),scan_dirs:vec![],max_ctx:8192,chunk:1024,preferred_port:port,v5_mode:"auto".into(),draft_mode:"off".into(),draft_controls:FusionDraftControls{spec_decode:false,prompt_lookup:false,draft_graph:false},parallel_slots:4,kv_paged:false,kvsnap_enabled:false,kvsnap_quota_mib:0,kvsnap_dir:String::new(),cvec_path:String::new(),cvec_mode:"project".into(),cvec_scale:1.,cvec_layers:String::new()});
    *w.proc.get_mut()=Some(child);*w._job.get_mut()=Some(job);w
}
