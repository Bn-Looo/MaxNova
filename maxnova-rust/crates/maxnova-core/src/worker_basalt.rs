//! Native `BasaltServeWorker` driving `basalt-twin-lab/bin-twin/basalt.exe` (v17)
//! or fallback `basalt_012` over stdin/stdout `--serve` protocol.
//! Mirrors ALL flags and environment variables from `mte_server.py::BasaltServeWorker`.

use std::sync::LazyLock;
use parking_lot::Mutex;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::cache::NativeCacheLease;
use crate::job::{spawn_owned, stop_owned, CleanupUnverified, JobGuard};
use crate::models::{
    basalt_has_embedded_vision, discover_basalt_cuda_dirs, discover_hip_runtime_dirs,
    find_basalt_vision_exe,
};
use sha2::{Digest, Sha256};

#[path = "basalt_meta.rs"]
pub mod basalt_meta;

/// SHA-256 of the v6.2-built `mte_hip_experts.dll` (18/18 wire3 ABI exports,
/// includes N=1 FP32-acc GEMV workaround for rocBLAS 5.7.0 gfx1151 bug 218).
pub const PINNED_V62_HIP_HELPER_SHA256: &str =
    "39ea409631f1ba69410e066c947687813a247e32d75bc19876669befc92f5b9b";

/// Compute lowercase hex SHA-256 of a local file without loading arbitrary code.
fn file_sha256_hex(path: &Path) -> std::io::Result<String> {
    let mut f = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Verify that `mte_hip_experts.dll` beside `exe` matches `PINNED_V62_HIP_HELPER_SHA256`.
/// Returns `(helper_path, present, verified_sha256_if_matching)`.
pub fn verify_hip_helper_beside_exe(exe: &Path) -> (PathBuf, bool, Option<String>) {
    let exe_dir = exe.parent().unwrap_or(Path::new("."));
    let helper = exe_dir.join("mte_hip_experts.dll");
    if !helper.is_file() {
        return (helper, false, None);
    }
    let ok = file_sha256_hex(&helper)
        .ok()
        .filter(|actual| actual.eq_ignore_ascii_case(PINNED_V62_HIP_HELPER_SHA256));
    (helper, true, ok)
}

static MIB_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)([0-9]+(?:\.[0-9]+)?)\s*MiB").unwrap());
static SECRET_BEARER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(authorization\s*[:=]\s*bearer\s+|bearer\s+|(?:api[_-]?key|authorization|cookie)\s*[:=]\s*)[^\s,;]+")
        .unwrap()
});
static SECRET_SK_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\bsk-[A-Za-z0-9_-]{8,}\b").unwrap());
static HIP_SUMMARY_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"session summary:.*?abi=(0x[0-9a-fA-F]+).*?cpu_sim=([01]).*?gpu_calls=([0-9]+).*?cpu_fallbacks=([0-9]+)(?:.*?phase_switches=([0-9]+))?").unwrap()
});
static HIP_ACTIVE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\[mte_hip[^\]]*\].*?bridge ACTIVE.*?abi=(0x[0-9a-fA-F]+).*?cpu_sim=([01])").unwrap()
});
static HIP_PATHS_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"prefill paths:\s*single=([0-9]+)\s+dual=([0-9]+)\s+mall2=([0-9]+)\s+overlap=([0-9]+)\s+n_u_min=([0-9-]+)\s+n_u_max=([0-9-]+)").unwrap()
});
static LENT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)lent(?:_experts)?[=\s:]+([0-9]+)").unwrap());
static XGPU_BYTES_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)cross_gpu_bytes[=\s:]+([0-9]+)").unwrap());

/// Honest dual-GPU vs CUDA-only runtime telemetry derived from preflight DLL
/// verification and live engine stderr lines. Never reports dual-GPU synergy
/// unless `mte_hip_experts.dll` actually initialized (non-sim) and ran GPU calls
/// without CPU fallbacks.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BasaltDualGpuTelemetry {
    pub nvidia_uuid: Option<String>,
    pub nvidia_device: Option<String>,
    pub amd_hip_device: Option<String>,
    pub hip_helper_path: Option<String>,
    pub hip_helper_present: bool,
    pub hip_helper_sha256_configured: bool,
    pub hip_bridge_active: bool,
    pub hip_cpu_sim: bool,
    pub abi_version: Option<String>,
    pub gpu_calls: u64,
    pub cpu_fallbacks: u64,
    pub phase_switches: u64,
    pub pf_single_calls: u64,
    pub pf_dual_calls: u64,
    pub pf_mall2_calls: u64,
    pub pf_overlap_calls: u64,
    pub pf_u_min: i32,
    pub pf_u_max: i32,
    pub lent_experts: u64,
    pub cross_gpu_bytes: u64,
    /// One of: `"unknown"`, `"cuda_only"`, `"dual_gpu_ready"`, `"dual_gpu_active"`, `"cpu_fallback_detected"`.
    pub synergy_state: String,
    pub synergy_reason: String,
}

impl BasaltDualGpuTelemetry {
    pub fn recompute_synergy(&mut self) {
        if !self.hip_helper_present {
            self.synergy_state = "cuda_only".into();
            self.synergy_reason = "未部署双卡协算模块 mte_hip_experts.dll，当前仅运行于 NVIDIA CUDA 单卡模式（未进入双卡硬件协同）".into();
        } else if !self.hip_helper_sha256_configured {
            self.synergy_state = "cuda_only".into();
            self.synergy_reason = "未配置有效的 MTE_HIP_HELPER_SHA256 校验值，双卡协算模块未获准加载（未进入双卡硬件协同）".into();
        } else if !self.hip_bridge_active {
            self.synergy_state = "cuda_only".into();
            self.synergy_reason = "mte_hip_experts.dll 未激活，当前仍为 CUDA 单卡模式（未进入双卡硬件协同）".into();
        } else if self.hip_cpu_sim {
            self.synergy_state = "cpu_fallback_detected".into();
            self.synergy_reason = "HIP 桥接处于 CPU 模拟模式（cpu_sim=1），未进入双卡硬件协同".into();
        } else if self.cpu_fallbacks > 0 {
            self.synergy_state = "cpu_fallback_detected".into();
            self.synergy_reason = format!(
                "双卡协算发生 {} 次 CPU 回退（gpu_calls={}），未保持全程双卡硬件协同",
                self.cpu_fallbacks, self.gpu_calls
            );
        } else if self.gpu_calls > 0 {
            self.synergy_state = "dual_gpu_active".into();
            self.synergy_reason = format!(
                "双卡硬件协同已生效（abi={}，gpu_calls={}，cpu_fallbacks=0）",
                self.abi_version.as_deref().unwrap_or("unknown"),
                self.gpu_calls
            );
        } else {
            self.synergy_state = "dual_gpu_ready".into();
            self.synergy_reason = "双卡协算桥接已激活，等待首批专家协同调用".into();
        }
    }
}

fn redact_stderr_line(line: &str) -> String {
    let s = SECRET_BEARER_RE.replace_all(line, "$1[REDACTED]");
    let s = SECRET_SK_RE.replace_all(&s, "sk-[REDACTED]");
    s.chars().take(512).collect()
}

fn decode_windows_exit_code(code: Option<i32>) -> String {
    match code {
        None => "未知（进程尚未返回退出码）".into(),
        Some(c) => {
            let u = c as u32;
            let hint = match u {
                0xC0000135 => " / 缺少依赖 DLL（STATUS_DLL_NOT_FOUND）",
                0xC0000005 => " / 内存访问违例（STATUS_ACCESS_VIOLATION）",
                0xC0000409 => " / 栈缓冲区异常或安全终止（STATUS_STACK_BUFFER_OVERRUN）",
                0xC0000017 => " / 内存不足（STATUS_NO_MEMORY）",
                _ => "",
            };
            if u >= 0x8000_0000 {
                format!("{c} (0x{u:08X}{hint})")
            } else {
                format!("{c}{hint}")
            }
        }
    }
}

fn diagnose_basalt_error_hint(stderr_joined: &str, exit_code: Option<i32>) -> &'static str {
    let low = stderr_joined.to_ascii_lowercase();
    if low.contains("has no dflash2 section") {
        "当前模型不含 dflash2 草稿节；请关闭推测解码或改用模型支持的草稿模式（mtp/off）。"
    } else if low.contains("no expert profile") {
        "缺少与模型架构匹配的专家配置（.prof）；请将 qwen4exp-40x256.prof 放到引擎同级 engines/profiles/ 目录或显式指定 profile_path。"
    } else if low.contains("out of memory") || low.contains("cuda_error_out_of_memory") {
        "显存或系统内存不足；请降低上下文档位、增大显存预留或关闭其他占用显卡的程序。"
    } else if matches!(exit_code.map(|c| c as u32), Some(0xC0000135)) || low.contains("dll") {
        "缺少运行库 DLL；请检查引擎目录及 CUDA/HIP 运行库是否完整。"
    } else {
        "请查看上方脱敏 stderr 末尾日志与退出码定位具体原因。"
    }
}

pub(crate) fn update_dual_gpu_telemetry(line: &str, t: &mut BasaltDualGpuTelemetry) {
    if let Some(rest) = line.strip_prefix("basalt: gpus:") {
        t.nvidia_device = Some(rest.trim().to_string());
    }
    if line.contains("gfx1151") || line.contains("8060S") || line.contains("Radeon") {
        if let Some(pos) = line.find("AMD") {
            t.amd_hip_device = Some(line[pos..].chars().take(80).collect());
        } else if t.amd_hip_device.is_none() && line.contains("gfx1151") {
            t.amd_hip_device = Some("gfx1151".into());
        }
    }
    if let Some(c) = HIP_ACTIVE_RE.captures(line) {
        t.hip_bridge_active = true;
        t.abi_version = Some(c[1].to_string());
        t.hip_cpu_sim = &c[2] == "1";
    }
    if let Some(c) = HIP_SUMMARY_RE.captures(line) {
        t.abi_version = Some(c[1].to_string());
        t.hip_cpu_sim = &c[2] == "1";
        if let Ok(v) = c[3].parse::<u64>() { t.gpu_calls = v; }
        if let Ok(v) = c[4].parse::<u64>() { t.cpu_fallbacks = v; }
        if let Some(m) = c.get(5) {
            if let Ok(v) = m.as_str().parse::<u64>() { t.phase_switches = v; }
        }
        t.hip_bridge_active = true;
    }
    if let Some(c) = HIP_PATHS_RE.captures(line) {
        if let Ok(v) = c[1].parse::<u64>() { t.pf_single_calls = v; }
        if let Ok(v) = c[2].parse::<u64>() { t.pf_dual_calls = v; }
        if let Ok(v) = c[3].parse::<u64>() { t.pf_mall2_calls = v; }
        if let Ok(v) = c[4].parse::<u64>() { t.pf_overlap_calls = v; }
        if let Ok(v) = c[5].parse::<i32>() { t.pf_u_min = v; }
        if let Ok(v) = c[6].parse::<i32>() { t.pf_u_max = v; }
    }
    if let Some(c) = LENT_RE.captures(line) {
        if let Ok(v) = c[1].parse::<u64>() {
            t.lent_experts = t.lent_experts.max(v);
        }
    }
    if let Some(c) = XGPU_BYTES_RE.captures(line) {
        if let Ok(v) = c[1].parse::<u64>() {
            t.cross_gpu_bytes = t.cross_gpu_bytes.max(v);
        }
    }
    if t.cross_gpu_bytes == 0 && t.gpu_calls > 0 && t.pf_u_min > 0 {
        // Guaranteed lower-bound PCIe payload per layer dispatch: h_x_f16 (2048*2B) + idx/w (8*8B) + h_out_bf16 (2048*2B) = 8256 B/tok
        t.cross_gpu_bytes = t.gpu_calls.saturating_mul(t.pf_u_min as u64).saturating_mul(8256);
    }
    t.recompute_synergy();
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiskCacheWarning {
    pub active: bool,
    pub message: String,
    pub needed_mib: u32,
    pub current_mib: u32,
    pub suggested_mib: u32,
    pub ts: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BasaltWorkerConfig {
    pub exe: PathBuf,
    pub model: PathBuf,
    pub profile_path: Option<PathBuf>,
    pub repo_root: PathBuf,
    pub kernel_tag: String,
    pub max_ctx: u32,
    pub kv_format: String,
    pub kv_resident: u32,
    pub vram_reserve_mib: u32,
    pub ram_reserve_mib: u32,
    pub conv_cache_mib: u32,
    pub conv_cache_disk_mib: u32,
    pub conv_cache_dir: PathBuf,
    pub spec_decode: bool,
    pub spec_win: u32,
    pub suffix_draft: u32,
    pub prefill_limit: u32,
    pub prefill_cpu_share: f64,
    pub prefill_max_rows: u32,
    pub adapt_swaps: u32,
    pub pool_workers: u32,
    pub prompt_cache: u32,
    pub lent_experts: u32,
    pub cpu_tiny_max: u32,
    pub mode_override: String,
    pub max_concurrency: u32,
}

#[derive(Debug, Clone, Default)]
pub struct BasaltSamplingParams {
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
}

/// Format sampling key-value arguments matching `BasaltServeWorker._sampling_keys`.
pub fn format_basalt_sampling_keys(s: &BasaltSamplingParams) -> String {
    let mut parts: Vec<String> = Vec::new();
    let has_t = s.temperature.map(|t| t.is_finite() && t >= 0.0).unwrap_or(false);
    let temp_pos = !has_t || s.temperature.unwrap_or(1.0) > 0.0;
    if let Some(t) = s.temperature {
        if has_t {
            parts.push(format!("temperature={t:.6}"));
        }
    }
    if let Some(tp) = s.top_p {
        if tp.is_finite() && tp > 0.0 && tp <= 1.0 {
            parts.push(format!("top_p={tp:.6}"));
        }
    }
    if let Some(tk) = s.top_k {
        if tk >= 0 {
            parts.push(format!("top_k={tk}"));
        }
    }
    if let Some(mp) = s.min_p {
        if mp.is_finite() && (0.0..=1.0).contains(&mp) {
            parts.push(format!("min_p={mp:.6}"));
        }
    }
    let rp_on = s
        .repetition_penalty
        .map(|r| r.is_finite() && (r - 1.0).abs() > 1e-6)
        .unwrap_or(false);
    let pf_on = s
        .frequency_penalty
        .map(|f| f.is_finite() && f.abs() > 1e-6)
        .unwrap_or(false);
    let pp_on = s
        .presence_penalty
        .map(|p| p.is_finite() && p.abs() > 1e-6)
        .unwrap_or(false);
    if rp_on {
        parts.push(format!("penalty_repeat={:.6}", s.repetition_penalty.unwrap()));
    }
    if pf_on {
        parts.push(format!("penalty_freq={:.6}", s.frequency_penalty.unwrap()));
    }
    if pp_on {
        parts.push(format!("penalty_present={:.6}", s.presence_penalty.unwrap()));
    }
    if rp_on || pf_on || pp_on {
        let pln = s.penalty_last_n.filter(|&n| n >= 0).unwrap_or(64);
        parts.push(format!("penalty_last_n={pln}"));
    }
    if let Some(seed) = s.seed {
        if seed >= 0 && temp_pos {
            parts.push(format!("seed={seed}"));
        } else if temp_pos {
            let r: u64 = rand::random::<u64>() & ((1u64 << 62) - 1);
            parts.push(format!("seed={}", r.max(1)));
        }
    }
    if let Some(sf) = &s.script_filter {
        let low = sf.trim().to_ascii_lowercase();
        if matches!(low.as_str(), "off" | "auto" | "ban-cjk" | "ban-latin") {
            parts.push(format!("script_filter={low}"));
        }
    }
    if let Some(rd) = s.relaxed_drafting {
        if rd.is_finite() && rd >= 0.0 && rd <= 1.0 {
            parts.push(format!("relax={rd:.6}"));
        }
    }
    if parts.is_empty() {
        String::new()
    } else {
        format!(" {}", parts.join(" "))
    }
}

#[derive(Debug, Clone)]
pub enum BasaltStreamEvent {
    Prefill { read: u64, total: u64 },
    TokenText(String),
    TokenId(i32),
    Done(BasaltDoneInfo),
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct BasaltDoneInfo {
    pub finish: String,
    pub prompt_ms: f64,
    pub decode_ms: f64,
    pub gen_n: u64,
    pub reused: u64,
    pub read_n: u64,
    pub drafts_accepted: u64,
    pub drafts_offered: u64,
    pub expert_hits: u64,
    pub expert_lookups: u64,
    pub windows: u64,
    pub spec_mode: String,
    /// Actual effective native prompt may differ from submitted ids after an
    /// explicitly reported RESUME/respell. None means historical field absent.
    #[serde(default)] pub prompt_n: Option<u64>,
    #[serde(default)] pub read_n_reported: bool,
    #[serde(default)] pub wire3_correlated: bool,
}

fn parse_disk_cache_warning(line: &str, cur_mib: u32) -> Option<DiskCacheWarning> {
    let low = line.to_ascii_lowercase();
    if !(low.contains("larger than the disk budget")
        || low.contains("exceeds disk budget")
        || (low.contains("conversation cache") && low.contains("disk budget")))
    {
        return None;
    }
    let needed = MIB_RE
        .captures(line)
        .and_then(|c| c[1].parse::<f64>().ok())
        .map(|f| f.ceil() as u32)
        .unwrap_or(0);
    let suggested = if needed > 0 {
        let round = ((needed as f64 * 1.5) / 512.0).ceil() as u32 * 512;
        round.max(4096).max(cur_mib.saturating_mul(2))
    } else {
        4096.max(cur_mib.saturating_mul(2))
    }
    .min(65536);
    Some(DiskCacheWarning {
        active: true,
        message: line.to_string(),
        needed_mib: needed,
        current_mib: cur_mib,
        suggested_mib: suggested,
        ts: chrono::Local::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, false),
    })
}

type PipeWrite=(Vec<u8>,std::sync::mpsc::SyncSender<std::io::Result<()>>);
type BasaltFrame=std::io::Result<Option<String>>; // Some(line), explicit clean EOF, or actual read error
const BASALT_MAX_LINE:usize=64*1024;

fn basalt_number(s:&str)->anyhow::Result<u64>{
    anyhow::ensure!(!s.is_empty()&&s.bytes().all(|b|b.is_ascii_digit()),"invalid Basalt unsigned field");
    Ok(s.parse()?)
}
fn basalt_ms(s:&str)->anyhow::Result<f64>{
    let v:f64=s.parse()?;anyhow::ensure!(v.is_finite()&&v>=0.0,"invalid Basalt finite time/count");Ok(v)
}
fn basalt_finish(s:&str)->anyhow::Result<String>{
    anyhow::ensure!(matches!(s,"stop"|"length"|"cancel"),"native Basalt unsuccessful/unknown finish: {s}");Ok(s.into())
}

/// Real Basalt Request::complete positional schema, with historical trailing
/// extension fields accepted only where the original wire allows them.
/// Historical key/value fixtures remain parseable but cannot silently
/// fabricate absent timings or override actual T receipts.
fn parse_basalt_done(rest:&str,observed:u64,submitted:u64,effective:Option<(u64,u64,u64)>,ctx:u64,max:u64,spec:&str,wire3:bool)->anyhow::Result<BasaltDoneInfo>{
    let fields:Vec<_>=rest.split_ascii_whitespace().collect();
    let mut d=BasaltDoneInfo{spec_mode:spec.into(),wire3_correlated:false,..Default::default()};
    let mut gen=false;let mut reason=false;let mut read=false;
    if fields.first().is_some_and(|f|f.contains('=')){
        anyhow::ensure!(!wire3,"wire3 requires native positional DONE");
        let mut seen=std::collections::HashSet::new();
        for f in fields{
            let (k,v)=f.split_once('=').ok_or_else(||anyhow::anyhow!("mixed DONE formats"))?;
            let k=match k{"reason"=>"finish","pp_ms"=>"prompt_ms","tg_ms"=>"decode_ms","n_gen"=>"gen_n","cached"=>"reused","accepted"=>"drafts_accepted","offered"=>"drafts_offered","spec"=>"spec_mode",other=>other};
            anyhow::ensure!(!k.is_empty()&&!v.is_empty()&&seen.insert(k),"duplicate/empty DONE field");
            match k{
                "finish"=>{d.finish=basalt_finish(v)?;reason=true;},
                "gen_n"=>{d.gen_n=basalt_number(v)?;gen=true;},
                "prompt_ms"=>d.prompt_ms=basalt_ms(v)?,"decode_ms"=>d.decode_ms=basalt_ms(v)?,
                "reused"=>d.reused=basalt_number(v)?,"read_n"=>{d.read_n=basalt_number(v)?;read=true;},
                "drafts_accepted"=>d.drafts_accepted=basalt_number(v)?,"drafts_offered"=>d.drafts_offered=basalt_number(v)?,
                "expert_hits"=>d.expert_hits=basalt_number(v)?,"expert_lookups"=>d.expert_lookups=basalt_number(v)?,
                "windows"=>d.windows=basalt_number(v)?,"spec_mode"=>d.spec_mode=v.into(),_=>{},
            }
        }
    }else{
        anyhow::ensure!((8..=17).contains(&fields.len())&&(!wire3||fields.len()==17),"invalid native positional DONE field count");
        d.gen_n=basalt_number(fields[0])?;gen=true;
        d.prompt_n=Some(basalt_number(fields[1])?);
        d.prompt_ms=basalt_ms(fields[2])?;d.decode_ms=basalt_ms(fields[3])?;d.finish=basalt_finish(fields[4])?;reason=true;
        d.drafts_accepted=basalt_number(fields[5])?;d.drafts_offered=basalt_number(fields[6])?;d.reused=basalt_number(fields[7])?;
        if let Some(v)=fields.get(8){d.expert_hits=basalt_number(v)?;}
        if let Some(v)=fields.get(9){d.expert_lookups=basalt_number(v)?;}
        if let Some(v)=fields.get(10){basalt_number(v)?;}
        if let Some(v)=fields.get(11){basalt_number(v)?;}
        if let Some(v)=fields.get(12){basalt_ms(v)?;}
        if let Some(v)=fields.get(13){d.read_n=basalt_number(v)?;read=true;}
        if let Some(v)=fields.get(14){basalt_number(v)?;}
        if let Some(v)=fields.get(15){d.windows=basalt_number(v)?;}
        if let Some(v)=fields.get(16){basalt_ms(v)?;}
    }
    let n=d.prompt_n.unwrap_or(submitted);
    anyhow::ensure!(reason&&gen&&d.gen_n==observed&&d.gen_n<=max&&n>0&&n<=ctx&&d.reused<=n&&d.drafts_accepted<=d.drafts_offered&&d.expert_hits<=d.expert_lookups,"inconsistent Basalt terminal counts");
    if let Some((rn,capacity,reused))=effective{
        anyhow::ensure!(n==rn&&d.gen_n<=capacity&&d.reused==reused,"DONE disagrees with RESUME");
    }else if d.prompt_n.is_some(){
        // Native can cancel during restore before RESUME, including respell.
        anyhow::ensure!(n==submitted||d.finish=="cancel","unexpected effective prompt without RESUME");
    }
    if d.finish=="length"{anyhow::ensure!(d.gen_n==effective.map(|(_,cap,_)|cap).unwrap_or(max),"premature length terminal");}
    if read {
        anyhow::ensure!(d.read_n<=n-d.reused&&(d.finish=="cancel"||d.read_n==n-d.reused),"DONE prompt read/reuse mismatch");
    }else if d.prompt_n.is_some()&&d.finish!="cancel"{
        d.read_n=n-d.reused; // historical positional protocol omitted this tail field
    }
    d.read_n_reported=read;
    Ok(d)
}
fn basalt_status(s:&str)->bool{
    s.is_empty()||["INFO ","CONV ","REUSED ","PL ","PT ","XSLOT ","XMAP ","XGAP "].iter().any(|p|s.starts_with(p))
}
fn basalt_frame(mut r:impl BufRead)->BasaltFrame{
    let mut b=Vec::new();let n=(&mut r).take((BASALT_MAX_LINE+1) as u64).read_until(b'\n',&mut b)?;
    if n==0{return Ok(None);}
    if n>BASALT_MAX_LINE||b.last()!=Some(&b'\n'){
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,"unterminated/oversized Basalt frame"));
    }
    b.pop();if b.last()==Some(&b'\r'){b.pop();}
    String::from_utf8(b).map(Some).map_err(|e|std::io::Error::new(std::io::ErrorKind::InvalidData,e))
}


pub struct BasaltServeWorker {
    pub cfg: BasaltWorkerConfig,
    pub max_ctx: u32,
    pub device_uuid: Option<String>,
    pub kernel_tag: String,
    pub active_spec_mode: String,
    pub mtp_launch_enabled: bool,
    pub vision_enabled: bool,
    pub vision_e2e_verified: Arc<AtomicBool>,
    pub supports_native_enc: bool,
    pub supports_native_video: bool,
    pub vision_media_cache: bool,
    pub effective_args: Vec<String>,
    pub ready_line: String,
    pub stderr_tail: Arc<Mutex<VecDeque<String>>>,
    pub disk_cache_warning: Arc<Mutex<Option<DiskCacheWarning>>>,
    pub dual_gpu: Arc<Mutex<BasaltDualGpuTelemetry>>,
    pub summary_sink: Option<Arc<Mutex<Option<BasaltDualGpuTelemetry>>>>,
    pub header_probe: Option<basalt_meta::BasaltHeaderProbe>,
    pub resolved_profile: Option<basalt_meta::ResolvedExpertProfile>,
    verified_hip_helper_sha256: Option<String>,
    proc: Mutex<Option<Child>>,
    stdin: Mutex<Option<std::sync::mpsc::SyncSender<PipeWrite>>>,
    stdout: Mutex<Option<std::sync::mpsc::Receiver<BasaltFrame>>>,
    wire3: bool,
    wire3_seq: AtomicU64,
    _job: Mutex<Option<JobGuard>>,
    stopped: Mutex<Option<Result<(),String>>>,
    stderr_thread: Mutex<Option<JoinHandle<()>>>,
    native_cache: Option<(Arc<NativeCacheLease>, String)>,
    #[cfg(test)]
    cleanup_fault: Option<String>,
}

pub(crate) fn valid_uuid(id: &str) -> bool {
    id.strip_prefix("GPU-").is_some_and(|s| uuid::Uuid::parse_str(s).is_ok())
}
pub(crate) fn validate_kernel_kv(tag:&str, kv:&str)->anyhow::Result<()>{
    if tag!="basalt_012" && matches!(kv.trim().to_ascii_lowercase().as_str(),"k8v4"|"k8v5") {anyhow::bail!("此内核不支持 {kv}；未替换已选 KV 格式");}
    Ok(())
}
impl BasaltServeWorker {
    pub fn new(cfg: BasaltWorkerConfig) -> Self {
        let max_ctx = cfg.max_ctx.max(8192);
        let kernel_tag = if cfg.kernel_tag.is_empty() {
            "v16_twin".into()
        } else {
            cfg.kernel_tag.clone()
        };
        Self {
            max_ctx,
            device_uuid: None,
            kernel_tag,
            active_spec_mode: "dflash2".into(),
            mtp_launch_enabled: true,
            vision_enabled: false,
            vision_e2e_verified: Arc::new(AtomicBool::new(false)),
            supports_native_enc: false,
            supports_native_video: false,
            vision_media_cache: false,
            effective_args: Vec::new(),
            ready_line: String::new(),
            stderr_tail: Arc::new(Mutex::new(VecDeque::with_capacity(120))),
            disk_cache_warning: Arc::new(Mutex::new(None)),
            dual_gpu: Arc::new(Mutex::new(BasaltDualGpuTelemetry::default())),
            summary_sink: None,
            header_probe: None,
            resolved_profile: None,
            verified_hip_helper_sha256: None,
            cfg,
            proc: Mutex::new(None),
            stdin: Mutex::new(None),
            stdout: Mutex::new(None),
            wire3:false,
            wire3_seq:AtomicU64::new(0),
            _job: Mutex::new(None),
            stopped:Mutex::new(None),
            stderr_thread: Mutex::new(None),
            native_cache: None,
            #[cfg(test)]
            cleanup_fault: None,
        }
    }

    /// Returns `true` only after a real multimodal request succeeded with non-empty output.
    /// Basalt dual-GPU text route keeps this `false` until a verified vision frame completes.
    pub fn vision_e2e_verified(&self) -> bool {
        self.vision_e2e_verified.load(Ordering::Acquire)
    }

    /// Honest parallel execution tier telemetry for Basalt serve workers.
    pub fn parallel_telemetry_json(&self) -> serde_json::Value {
        serde_json::json!({
            "parallel_mechanism": "single_worker_serial_slot",
            "worker_slots_configured": 1,
            "busy_slots": 0,
            "active_inflight_at_dispatch": 0,
            "peak_inflight_observed": 0,
            "batched_verify_calls": 0,
            "batched_verify_avg_rows": 0.0,
        })
    }

    pub fn build_env(&self) -> Vec<(String, String)> {
        self.build_env_from(std::env::vars_os().filter_map(|(k,v)| Some((k.into_string().ok()?,v.into_string().ok()?))).collect())
    }

    fn build_env_from(&self, mut map: BTreeMap<String,String>) -> Vec<(String,String)> {
        // Windows environment names are case-insensitive. Remove every
        // inherited spelling of arguments we own, even when the option is
        // disabled/absent. Command.env_clear() below makes removal effective.
        const CONTROLLED: &[&str] = &["CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES",
            "ROCR_VISIBLE_DEVICES", "MTE_HIP_CPU_SIM",
            "MTE_HIP_THEROCK_BIN", "MTE_HIP_COLD_EXPERTS", "MTE_HIP_HELPER_SHA256",
            "MTE_HIP_PREFILL_WMMA", "MTE_HIP_PREFILL_MAX_ROWS", "MTE_HIP_LENT_EXPERTS",
            "MTE_HIP_CPU_TINY_MAX", "MTE_HIP_TWIN_MODE"];
        map.retain(|k,_| !CONTROLLED.iter().any(|c| k.eq_ignore_ascii_case(c)));
        if let Some(id) = &self.device_uuid {
            map.insert("CUDA_VISIBLE_DEVICES".to_owned(),id.clone());
        }
        // A production launch may not inherit a developer's CPU-simulation mode.
        map.insert("MTE_HIP_CPU_SIM".into(),"0".into());
        if let Ok(root)=self.cfg.repo_root.canonicalize(){
            // Resolve symlinks and only pass an existing, private runtime directory.
            let exe_dir=self.cfg.exe.parent().unwrap_or(Path::new("."));
            let candidates=[exe_dir.join("runtime-hip"),exe_dir.parent().unwrap_or(exe_dir).join("runtime-hip"),root.join("mte-hip-engine").join("runtime-hip")];
            if let Some(dir)=candidates.iter().filter_map(|d|d.canonicalize().ok()).find(|d|d.starts_with(&root)&&d.is_dir()){
                map.insert("MTE_HIP_THEROCK_BIN".into(),dir.to_string_lossy().into_owned());
            }
        }
        let mut extra_paths: Vec<String> = discover_basalt_cuda_dirs(&self.cfg.repo_root)
            .into_iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect();
        for hd in discover_hip_runtime_dirs(&self.cfg.repo_root.join("mte-hip-engine")) {
            let s = hd.to_string_lossy().into_owned();
            if !extra_paths.contains(&s) {
                extra_paths.push(s);
            }
        }
        if !extra_paths.is_empty() {
            let cur = map.get("PATH").cloned().or_else(|| {
                map.iter().find(|(k,_)| k.eq_ignore_ascii_case("PATH")).map(|(_,v)|v.clone())
            }).unwrap_or_default();
            map.retain(|k,_| !k.eq_ignore_ascii_case("PATH"));
            map.insert("PATH".into(), format!("{};{}", extra_paths.join(";"), cur));
        }
        let mode_low = self.cfg.mode_override.trim().to_ascii_lowercase();
        let force_cuda_only = matches!(mode_low.as_str(), "cuda_only" | "single_cuda");
        if !force_cuda_only {
            if let Some(ref digest) = self.verified_hip_helper_sha256 {
                // AMD amdhip64_7.dll falls back to reading CUDA_VISIBLE_DEVICES when
                // HIP_VISIBLE_DEVICES is unset, hiding the 8060S behind the NVIDIA UUID.
                map.insert("HIP_VISIBLE_DEVICES".into(), "0".into());
                map.insert("MTE_HIP_COLD_EXPERTS".into(), "1".into());
                map.insert("MTE_HIP_HELPER_SHA256".into(), digest.clone());
            } else {
                map.insert("MTE_HIP_COLD_EXPERTS".into(), "0".into());
            }
        } else {
            map.insert("MTE_HIP_COLD_EXPERTS".into(), "0".into());
        }
        map.insert("MTE_HIP_PREFILL_WMMA".into(), "1".into());
        map.insert("MTE_HIP_PREFILL_MAX_ROWS".into(), self.cfg.prefill_max_rows.to_string());
        map.insert("MTE_HIP_LENT_EXPERTS".into(), self.cfg.lent_experts.to_string());
        map.insert("MTE_HIP_CPU_TINY_MAX".into(), self.cfg.cpu_tiny_max.to_string());
        match mode_low.as_str() {
            "mall2" => {
                map.insert("MTE_HIP_TWIN_MODE".into(), "1".into());
            }
            "single_overlap" => {
                map.insert("MTE_HIP_TWIN_MODE".into(), "2".into());
            }
            _ => {
                map.remove("MTE_HIP_TWIN_MODE");
            }
        }
        map.into_iter().collect()
    }

    /// Probe `.basalt` header metadata (64 KiB + bounded meta JSON), validate/resolve
    /// the self-contained expert profile, and build capability-linked CLI flags.
    /// Fails closed with a structured Chinese error when a required `.prof` is missing
    /// or corrupt — never silently omits `--expert-profile` or passes `--drafter dflash2`
    /// for a model that lacks a `dflash2` section.
    pub fn prepare_launch_args(&mut self) -> anyhow::Result<Vec<String>> {
        let probe = basalt_meta::probe_basalt_file(&self.cfg.model).ok();
        let resolved_prof = if let Some(ref p) = probe {
            basalt_meta::resolve_expert_profile(
                self.cfg.profile_path.as_deref(),
                &self.cfg.exe,
                &self.cfg.model,
                p,
            )?
        } else if let Some(ref explicit) = self.cfg.profile_path {
            let header = basalt_meta::validate_expert_profile(explicit, None, None)?;
            Some(basalt_meta::ResolvedExpertProfile {
                path: explicit.clone(),
                header,
                source_tier: "explicit_config".into(),
            })
        } else {
            None
        };
        let args = self.build_args_with_probe(probe.as_ref(), resolved_prof.as_ref());
        self.header_probe = probe;
        self.resolved_profile = resolved_prof;
        Ok(args)
    }

    pub fn build_args(&mut self) -> Vec<String> {
        let probe = basalt_meta::probe_basalt_file(&self.cfg.model).ok();
        let resolved_prof = if let Some(ref p) = probe {
            basalt_meta::resolve_expert_profile(
                self.cfg.profile_path.as_deref(),
                &self.cfg.exe,
                &self.cfg.model,
                p,
            )
            .ok()
            .flatten()
        } else {
            self.cfg
                .profile_path
                .as_ref()
                .filter(|p| p.is_file())
                .map(|p| basalt_meta::ResolvedExpertProfile {
                    path: p.clone(),
                    header: basalt_meta::ExpertProfileHeader {
                        version: 1,
                        layers: 0,
                        experts: 0,
                        n_ranked: 0,
                        n_counts: 0,
                        file_bytes: 0,
                    },
                    source_tier: "explicit_config".into(),
                })
        };
        self.build_args_with_probe(probe.as_ref(), resolved_prof.as_ref())
    }

    pub fn build_args_with_probe(
        &mut self,
        probe: Option<&basalt_meta::BasaltHeaderProbe>,
        resolved_profile: Option<&basalt_meta::ResolvedExpertProfile>,
    ) -> Vec<String> {
        let vram_res = self.cfg.vram_reserve_mib.max(1536);
        let ram_res = self.cfg.ram_reserve_mib.max(1024);
        let mut max_ctx = self.cfg.max_ctx.max(8192);
        if let Some(ceiling) = probe.and_then(|p| p.context).filter(|&c| c > 0) {
            max_ctx = max_ctx.min(ceiling);
        }
        self.max_ctx = max_ctx;
        let prefill_lim = self.cfg.prefill_limit.max(2048);

        let want_spec = self.cfg.spec_decode && self.cfg.spec_win > 1;
        let (has_dflash2, has_mtp) = match probe {
            Some(p) => (p.has_dflash2, p.has_mtp),
            // If header probe was unavailable (e.g., synthetic stub in unit tests),
            // do NOT assume dflash2 exists.
            None => (false, false),
        };
        let (eff_spec_win, eff_drafter, eff_suffix, mode_label) = if !want_spec {
            (0u32, None, 0u32, "off")
        } else if has_dflash2 {
            (self.cfg.spec_win, Some("dflash2"), self.cfg.suffix_draft, "dflash2")
        } else if has_mtp {
            (self.cfg.spec_win, Some("mtp"), self.cfg.suffix_draft, "mtp")
        } else {
            (0u32, None, 0u32, "off")
        };

        self.mtp_launch_enabled = eff_spec_win > 1;
        self.active_spec_mode = mode_label.into();
        let eff_kv = self.cfg.kv_format.trim().to_ascii_lowercase();
        let mut args = vec![
            "--model".into(),
            self.cfg.model.to_string_lossy().into_owned(),
        ];
        if let Some(prof) = resolved_profile {
            args.push("--expert-profile".into());
            args.push(prof.path.to_string_lossy().into_owned());
        } else if let Some(prof) = &self.cfg.profile_path {
            if prof.is_file() {
                args.push("--expert-profile".into());
                args.push(prof.to_string_lossy().into_owned());
            }
        }
        args.extend([
            "--serve".into(),
            "--resident-experts".into(),
            "--vram-reserve-mib".into(),
            vram_res.to_string(),
            "--ram-reserve-mib".into(),
            ram_res.to_string(),
            "--kv".into(),
            eff_kv,
            "--max-context".into(),
            max_ctx.to_string(),
            "--kv-resident".into(),
            self.cfg.kv_resident.to_string(),
            "--prefill".into(),
            format!("auto:{prefill_lim}"),
            "--spec".into(),
            eff_spec_win.to_string(),
            "--suffix-draft".into(),
            eff_suffix.to_string(),
        ]);
        if let Some(drafter) = eff_drafter {
            args.push("--drafter".into());
            args.push(drafter.into());
            args.push("--mtp-max-t".into());
            args.push(eff_spec_win.max(1).to_string());
            args.push("--mtp-window".into());
            args.push(prefill_lim.to_string());
        }
        args.extend([
            "--adapt-swaps".into(),
            self.cfg.adapt_swaps.to_string(),
            "--pool-workers".into(),
            self.cfg.pool_workers.to_string(),
            "--prompt-cache".into(),
            self.cfg.prompt_cache.to_string(),
            "--ple-io".into(),
            "ram".into(),
            "--prefill-cpu-share".into(),
            format!("{}", self.cfg.prefill_cpu_share),
        ]);
        if self.kernel_tag == "basalt_012" && self.cfg.max_concurrency > 1 {
            args.push("--max-running".into());
            args.push(self.cfg.max_concurrency.clamp(1, 4).to_string());
        }
        if self.cfg.conv_cache_mib > 0 {
            args.push("--conversation-cache-mib".into());
            args.push(self.cfg.conv_cache_mib.to_string());
        }
        if self.cfg.conv_cache_disk_mib > 0 {
            args.push("--conversation-cache-disk-mib".into());
            args.push(self.cfg.conv_cache_disk_mib.to_string());
            args.push("--conversation-cache-dir".into());
            args.push(self.cfg.conv_cache_dir.to_string_lossy().into_owned());
        }
        let has_vision = match probe {
            Some(p) => p.has_vision,
            None => basalt_has_embedded_vision(&self.cfg.model),
        };
        if has_vision {
            args.push("--vision".into());
            self.vision_enabled = true;
            self.supports_native_enc = true;
        } else if find_basalt_vision_exe(&self.cfg.repo_root).is_some() {
            args.push("--vision-external".into());
            self.vision_enabled = true;
            self.supports_native_enc = false;
        } else {
            self.vision_enabled = false;
            self.supports_native_enc = false;
        }
        self.effective_args = args.clone();
        args
    }

    pub fn dual_gpu_telemetry(&self) -> BasaltDualGpuTelemetry {
        let mut t = self.dual_gpu.lock().clone();
        t.recompute_synergy();
        t
    }

    fn format_exit_diagnostic(&self, stage: &str, reason: &str) -> String {
        let mut exit_code: Option<i32> = None;
        let deadline = Instant::now() + Duration::from_millis(1500);
        while Instant::now() < deadline {
            let waited = if let Some(p) = self.proc.lock().as_mut() {
                p.try_wait().ok().flatten().map(|s| s.code())
            } else {
                break;
            };
            if let Some(code_opt) = waited {
                exit_code = code_opt;
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        // Give stderr reader a brief opportunity to finish draining last error lines.
        if let Some(handle) = self.stderr_thread.lock().take() {
            let drain_deadline = Instant::now() + Duration::from_millis(400);
            while !handle.is_finished() && Instant::now() < drain_deadline {
                std::thread::sleep(Duration::from_millis(10));
            }
            if handle.is_finished() {
                let _ = handle.join();
            } else {
                *self.stderr_thread.lock() = Some(handle);
            }
        }
        let tail_lines = self.stderr_snapshot(20);
        let tail_joined = tail_lines.join("\n");
        let hint = diagnose_basalt_error_hint(&tail_joined, exit_code);
        let code_desc = decode_windows_exit_code(exit_code);
        if tail_joined.is_empty() {
            format!("{reason}（阶段={stage}，exit_code={code_desc}）；建议：{hint}")
        } else {
            format!(
                "{reason}（阶段={stage}，exit_code={code_desc}）；建议：{hint}\nstderr:\n{tail_joined}"
            )
        }
    }

    pub fn alive(&self) -> bool {
        if let Some(p) = self.proc.lock().as_mut() {
            matches!(p.try_wait(), Ok(None))
        } else {
            false
        }
    }

    pub fn stderr_snapshot(&self, n: usize) -> Vec<String> {
        let q = self.stderr_tail.lock();
        let skip = q.len().saturating_sub(n);
        q.iter().skip(skip).cloned().collect()
    }

    pub fn disk_cache_warning(&self) -> Option<DiskCacheWarning> {
        self.disk_cache_warning.lock().clone()
    }

    /// A path alone is not authorization to start a native cache writer.
    /// Keep the exact verified owned directory lease for the worker lifetime.
    pub(crate) fn attach_native_cache_lease(&mut self, lease: Arc<NativeCacheLease>, verified_backend: &str) -> anyhow::Result<()> {
        anyhow::ensure!(self.proc.get_mut().is_none() && self._job.get_mut().is_none(),
            "cannot change native cache binding while worker is owned");
        anyhow::ensure!(matches!(verified_backend, "basalt" | "basalt-v0.11"),
            "not a verified Basalt cache backend");
        anyhow::ensure!(self.cfg.conv_cache_disk_mib > 0 &&
            self.cfg.conv_cache_dir.is_absolute() &&
            self.cfg.conv_cache_dir.as_path() == lease.path() &&
            self.cfg.conv_cache_dir.to_str().is_some(),
            "native cache binding does not match requested Basalt directory");
        lease.verify(verified_backend)?;
        self.native_cache = Some((lease, verified_backend.to_owned()));
        Ok(())
    }

    fn verify_native_cache(&self) -> anyhow::Result<()> {
        if self.cfg.conv_cache_disk_mib == 0 { return Ok(()); }
        let (lease, backend) = self.native_cache.as_ref()
            .ok_or_else(|| anyhow::anyhow!("Basalt disk cache requires verified owned directory lease"))?;
        anyhow::ensure!(self.cfg.conv_cache_dir.is_absolute() &&
            self.cfg.conv_cache_dir.as_path() == lease.path() &&
            self.cfg.conv_cache_dir.to_str().is_some(),
            "Basalt cache path changed after verification");
        lease.verify(backend)
    }

    /// Never substitute the cleanup error for the actual failure, or hide
    /// an unverified private job behind a normal startup/protocol error.
    fn cleanup_after_error(&self, primary: anyhow::Error) -> anyhow::Error {
        match self.stop_checked() {
            Ok(()) => primary,
            Err(cleanup) => anyhow::Error::new(CleanupUnverified(
                format!("{primary:#}; owned Basalt cleanup not verified: {cleanup:#}"))),
        }
    }

    pub fn start(&mut self, startup_timeout: Duration) -> anyhow::Result<()> { self.start_cancellable(startup_timeout, None) }
    pub fn start_cancellable(&mut self, startup_timeout: Duration, abort: Option<&AtomicBool>) -> anyhow::Result<()> {
        anyhow::ensure!(crate::config::native_workers_enabled(), "native Basalt launch denied: {}",crate::config::NATIVE_HARDWARE_HOLD_REASON);
        self.start_owned_inner(startup_timeout,abort)
    }
    #[cfg(all(test,target_os="linux"))]
    pub(crate) fn start_cpu_fixture(&mut self,root:&Path,timeout:Duration)->anyhow::Result<()>{
        let root=root.canonicalize()?;
        let exe=self.cfg.exe.canonicalize()?;let model=self.cfg.model.canonicalize()?;
        anyhow::ensure!(root.file_name().and_then(|p|p.to_str()).is_some_and(|p|p.starts_with("basalt-owned-"))&&
            self.cfg.repo_root.canonicalize()?==root&&exe.parent()==Some(root.as_path())&&
            exe.file_name().and_then(|p|p.to_str())==Some("basalt-cpu.sh")&&model.parent()==Some(root.as_path())&&
            std::fs::metadata(&exe)?.len()<16384&&std::fs::metadata(&model)?.len()==192,
            "not an owned CPU-only Basalt fixture");
        anyhow::ensure!(std::fs::read(&exe)?.starts_with(b"#!/bin/sh"),"CPU fixture script required");
        self.start_owned_inner(timeout,None)
    }
    fn start_owned_inner(&mut self,startup_timeout:Duration,abort:Option<&AtomicBool>)->anyhow::Result<()> {
        // Repeated start must never overwrite an owned process/job or erase
        // a prior cleanup error. A verified stopped worker may be restarted.
        if let Some(Err(error)) = self.stopped.get_mut().as_ref() {
            return Err(anyhow::Error::new(CleanupUnverified(error.clone())));
        }
        anyhow::ensure!(self.proc.get_mut().is_none() && self._job.get_mut().is_none(),
            "Basalt worker already owns a child; stop it first");
        if abort.is_some_and(|f| f.load(Ordering::Acquire)) {
            anyhow::bail!("basalt startup cancelled before spawn");
        }
        let deadline = Instant::now().checked_add(startup_timeout)
            .ok_or_else(|| anyhow::anyhow!("Basalt startup timeout overflow"))?;
        if !self.cfg.exe.is_file() {
            anyhow::bail!("basalt.exe not found: {}", self.cfg.exe.display());
        }
        if !self.cfg.model.is_file() {
            anyhow::bail!("model not found: {}", self.cfg.model.display());
        }
        validate_kernel_kv(&self.kernel_tag, &self.cfg.kv_format)?;
        if self.device_uuid.as_ref().is_none_or(|id| !valid_uuid(id)) { anyhow::bail!("缺少有效的 NVIDIA 目标设备 UUID"); }
        let args = self.prepare_launch_args()?;
        {
            let (helper, helper_present, verified_sha) = verify_hip_helper_beside_exe(&self.cfg.exe);
            let mode_low = self.cfg.mode_override.trim().to_ascii_lowercase();
            let force_cuda_only = matches!(mode_low.as_str(), "cuda_only" | "single_cuda");
            self.verified_hip_helper_sha256 = if force_cuda_only {
                None
            } else {
                verified_sha.clone()
            };
            let mut dg = self.dual_gpu.lock();
            *dg = BasaltDualGpuTelemetry {
                nvidia_uuid: self.device_uuid.clone(),
                hip_helper_path: Some(helper.to_string_lossy().into_owned()),
                hip_helper_present: helper_present,
                hip_helper_sha256_configured: self.verified_hip_helper_sha256.is_some(),
                ..Default::default()
            };
            dg.recompute_synergy();
        }
        let mut cmd = Command::new(&self.cfg.exe);
        cmd.args(&args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .current_dir(self.cfg.exe.parent().unwrap_or(Path::new(".")))
            .env_clear()
            .envs(self.build_env());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x08000000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        self.verify_native_cache()?;
        if abort.is_some_and(|f| f.load(Ordering::Acquire)) { anyhow::bail!("basalt startup cancelled before spawn"); }
        *self.stopped.get_mut()=None;
        self.ready_line.clear();
        self.wire3=false;self.wire3_seq.store(0,Ordering::Release);
        self.vision_media_cache = false;
        self.supports_native_video = false;
        let (child, job) = match spawn_owned(&mut cmd) {
            Ok(owned) => owned,
            Err(e) => {
                if e.chain().any(|x| x.is::<CleanupUnverified>()) || e.is::<CleanupUnverified>() {
                    *self.stopped.get_mut()=Some(Err(e.to_string()));
                }
                return Err(e);
            }
        };
        // Move both handles into this worker before ANY fallible pipe/thread
        // setup. Every subsequent error exits through checked cleanup.
        *self.proc.get_mut() = Some(child);
        *self._job.get_mut() = Some(job);
        let started = self.install_pipes_and_wait_ready(deadline, abort);
        started.map_err(|e| self.cleanup_after_error(e))
    }

    fn install_pipes_and_wait_ready(&mut self, deadline: Instant, abort: Option<&AtomicBool>) -> anyhow::Result<()> {
        let child = self.proc.get_mut().as_mut()
            .ok_or_else(|| anyhow::anyhow!("owned Basalt child missing"))?;
        if let Some(stderr) = child.stderr.take() {
            let tail = self.stderr_tail.clone();
            let warn_slot = self.disk_cache_warning.clone();
            let dg_slot = self.dual_gpu.clone();
            let cur_mib = self.cfg.conv_cache_disk_mib;
            *self.stderr_thread.lock() = Some(std::thread::Builder::new().name("basalt-stderr".into()).spawn(move || {
                let reader = BufReader::new(stderr);
                for line in reader.lines().map_while(Result::ok) {
                    let s = line.trim_end().to_string();
                    if s.is_empty() {
                        continue;
                    }
                    update_dual_gpu_telemetry(&s, &mut dg_slot.lock());
                    if let Some(w) = parse_disk_cache_warning(&s, cur_mib) {
                        *warn_slot.lock() = Some(w);
                    }
                    let ts = chrono::Local::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, false);
                    let stamped = format!("[{ts}] {}", redact_stderr_line(&s));
                    let mut q = tail.lock();
                    if q.len() >= 120 {
                        q.pop_front();
                    }
                    q.push_back(stamped);
                }
            })?);
        } else { anyhow::bail!("basalt stderr pipe missing"); }
        let mut writer=child.stdin.take().ok_or_else(|| anyhow::anyhow!("basalt stdin pipe missing"))?;
        let (stdin,write_requests)=std::sync::mpsc::sync_channel::<PipeWrite>(2);
        std::thread::Builder::new().name("basalt-stdin".into()).spawn(move || {
            while let Ok((bytes,ack))=write_requests.recv() {
                let result=writer.write_all(&bytes).and_then(|_|writer.flush());let failed=result.is_err();
                let _=ack.try_send(result);if failed{break;}
            }
        })?;
        *self.stdin.get_mut() = Some(stdin);
        let stdout = child.stdout.take().ok_or_else(|| anyhow::anyhow!("basalt stdout pipe missing"))?;
        let (send, lines) = std::sync::mpsc::sync_channel(256);
        std::thread::Builder::new().name("basalt-stdout".into()).spawn(move || {
            let mut r=BufReader::new(stdout);
            loop{
                let frame=basalt_frame(&mut r);
                let terminal=!matches!(&frame,Ok(Some(_)));
                if send.send(frame).is_err()||terminal{break;}
            }
        })?;
        *self.stdout.get_mut() = Some(lines);
        while Instant::now() < deadline {
            if abort.is_some_and(|f| f.load(Ordering::Acquire)) { anyhow::bail!("basalt startup cancelled"); }
            let rx = self.stdout.get_mut().as_ref().ok_or_else(|| anyhow::anyhow!("basalt reader missing"))?;
            let line = match rx.recv_timeout(Duration::from_millis(50)) {
                Ok(Ok(Some(line)))=>line,
                Ok(Err(e))=>anyhow::bail!("{}", self.format_exit_diagnostic("startup_stdout_read", &format!("basalt startup stdout read failed: {e}"))),
                Ok(Ok(None))=>anyhow::bail!("{}", self.format_exit_diagnostic("startup_wait_ready", "basalt exited before READY")),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                Err(_) => {
                    anyhow::bail!("{}", self.format_exit_diagnostic("startup_wait_ready", "basalt exited before READY"));
                }
            };
            let s = line.trim();
            if s.starts_with("INFO ") {
                if s=="INFO mn_wire3=1"{self.wire3=true;}
                if s.contains("media_cache=1") {
                    self.vision_media_cache = true;
                }
                if s.contains("video=1") {
                    self.supports_native_video = true;
                }
            } else if s == "READY" || s.starts_with("READY ") {
                self.ready_line = s.to_string();
                // A READY line from an already exited child is not readiness.
                anyhow::ensure!(self.alive(), "basalt exited at READY");
                return Ok(());
            } else if s.starts_with("ERR ") {
                anyhow::bail!("basalt startup error: {s}");
            }
        }
        anyhow::bail!("basalt timed out waiting for READY")
    }

    /// Execute a `GEN` command over `--serve` stdin/stdout and stream events via callback.
    pub fn generate_ids_blocking<F>(
        &self,
        prompt_ids: &[i32],
        max_tokens: u32,
        sampling: &BasaltSamplingParams,
        cancel: Option<&AtomicBool>,
        mut on_event: F,
    ) -> anyhow::Result<BasaltDoneInfo>
    where
        F: FnMut(BasaltStreamEvent) -> bool,
    {
        anyhow::ensure!(!prompt_ids.is_empty()&&max_tokens>0&&max_tokens<=self.max_ctx&&prompt_ids.len()<=self.max_ctx as usize&&prompt_ids.iter().all(|i|*i>=0),"invalid Basalt token request");
        let ids_str: Vec<String> = prompt_ids.iter().map(|t| t.to_string()).collect();
        let skeys = format_basalt_sampling_keys(sampling);
        // One lane, held across terminal proof and checked owned cleanup.
        let mut reader=loop{
            if cancel.is_some_and(|f|f.load(Ordering::Acquire)){anyhow::bail!("request cancelled");}
            if let Some(g)=self.stdout.try_lock_for(Duration::from_millis(30)){break g;}
        };
        let result=(||->anyhow::Result<(BasaltDoneInfo,Vec<i32>,bool)>{
            let lines=reader.as_ref().ok_or_else(||anyhow::anyhow!("basalt stdout closed"))?;
            let send=|msg:&[u8]|->anyhow::Result<()>{
                let writer=self.stdin.lock().clone().ok_or_else(||anyhow::anyhow!("basalt stdin closed"))?;
                let(ack,done)=std::sync::mpsc::sync_channel(1);
                if writer.try_send((msg.to_vec(),ack)).is_err(){anyhow::bail!("basalt writer unavailable");}
                let start=Instant::now();
                loop{
                    match done.recv_timeout(Duration::from_millis(50)){
                        Ok(Ok(()))=>return Ok(()),Ok(Err(e))=>anyhow::bail!("basalt stdin write failed: {e}"),
                        Err(std::sync::mpsc::RecvTimeoutError::Disconnected)=>anyhow::bail!("basalt writer exited"),
                        Err(std::sync::mpsc::RecvTimeoutError::Timeout)=>{}
                    }
                    if start.elapsed()>Duration::from_secs(30)||(cancel.is_some_and(|f|f.load(Ordering::Acquire))&&start.elapsed()>Duration::from_secs(3)){
                        anyhow::bail!("basalt command pipe timeout");
                    }
                }
            };
            let tag=if self.wire3{
                let seq=self.wire3_seq.load(Ordering::Acquire).checked_add(1).ok_or_else(||anyhow::anyhow!("Basalt wire3 sequence exhausted"))?;self.wire3_seq.store(seq,Ordering::Release);
                Some(format!("{seq} {}",uuid::Uuid::new_v4().simple()))
            }else{None};
            let cmd=match &tag{
                Some(t)=>format!("MN_GEN {t} {max_tokens}{skeys} {}\n",ids_str.join(" ")),
                None=>format!("GEN {max_tokens}{skeys} {}\n",ids_str.join(" ")),
            };
            // Prior late request frames must not be mistaken for replies to
            // this command. Nonce-correlated mode also checks every new frame.
            loop{match lines.try_recv(){
                Ok(Ok(Some(s))) if basalt_status(s.trim())=>continue,
                Ok(_)=>anyhow::bail!("unsolicited Basalt stdout before request"),
                Err(std::sync::mpsc::TryRecvError::Disconnected)=>anyhow::bail!("Basalt reader exited"),
                Err(std::sync::mpsc::TryRecvError::Empty)=>break,
            }}
            // Before command admission there is no native request. Later
            // cancellation is sent only after the correlated BEGIN. No stale
            // global STOP can land on a subsequent nonce.
            anyhow::ensure!(!cancel.is_some_and(|f|f.load(Ordering::Acquire)),"request cancelled before write");
            send(cmd.as_bytes())?;
            let mut sent_stop=false;let mut cancelled=false;let mut begun=tag.is_none();let mut observed=0u64;
            let mut tokens=Vec::new();let mut terminal:Option<BasaltDoneInfo>=None;
            let mut effective:Option<(u64,u64,u64)>=None;
            let mut deadline=Instant::now()+Duration::from_secs(1800);
            loop{
                cancelled|=cancel.is_some_and(|f|f.load(Ordering::Acquire));
                if cancelled&&!sent_stop&&begun{
                    sent_stop=true;
                    if let Some(t)=&tag{
                        // Native reader binds this to the active nonce even
                        // across Request::parse's stop reset. Wait for actual
                        // cancelled/late normal terminal and settled END.
                        send(format!("MN_STOP {t}\n").as_bytes())?;
                        deadline=deadline.min(Instant::now()+Duration::from_secs(10));
                    }else{
                        send(b"STOP\n")?;deadline=Instant::now()+Duration::from_secs(3);
                    }
                }
                anyhow::ensure!(Instant::now()<deadline,"basalt response timed out");
                let line=match lines.recv_timeout(Duration::from_millis(50)){
                    Ok(Ok(Some(line)))=>line,Ok(Err(e))=>anyhow::bail!("{}", self.format_exit_diagnostic("generation_stdout_read", &format!("basalt generation stdout read failed: {e}"))),
                    Ok(Ok(None))|Err(std::sync::mpsc::RecvTimeoutError::Disconnected)=>anyhow::bail!("{}", self.format_exit_diagnostic("generation_eof", "basalt exited mid-generation")),
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout)=>continue,
                };
                let raw=line.trim();
                if raw.starts_with("ERR ")||raw=="ERR"{anyhow::bail!("basalt error: {raw}");}
                if basalt_status(raw){continue;}
                let s=if let Some(t)=&tag{
                    let prefix=format!("MN {t} ");
                    raw.strip_prefix(&prefix).ok_or_else(||anyhow::anyhow!("Basalt wire3 wrong request identity/untagged reply"))?
                }else{raw};
                if tag.is_some()&&s=="BEGIN"{
                    anyhow::ensure!(!begun&&terminal.is_none(),"duplicate Basalt wire3 BEGIN");begun=true;continue;
                }
                anyhow::ensure!(begun,"Basalt wire3 reply before BEGIN");
                if tag.is_some()&&s=="END"{
                    let mut d=terminal.take().ok_or_else(||anyhow::anyhow!("Basalt wire3 END before DONE"))?;
                    anyhow::ensure!(self.alive(),"Basalt worker exited before correlated END");
                    cancelled|=cancel.is_some_and(|f|f.load(Ordering::Acquire))||d.finish=="cancel";
                    d.wire3_correlated=true;return Ok((d,tokens,cancelled));
                }
                anyhow::ensure!(terminal.is_none(),"Basalt response after DONE before END");
                if let Some(rest)=s.strip_prefix("T "){
                    let tid=rest.parse::<i32>()?;
                    anyhow::ensure!(tid>=0&&observed<(max_tokens as u64),"invalid Basalt token/count");
                    observed+=1;
                    if tag.is_some(){
                        if !cancelled&&!on_event(BasaltStreamEvent::TokenId(tid)){cancelled=true;}
                    }else if !cancelled{tokens.push(tid);}
                }else if let Some(rest)=s.strip_prefix("RESUME "){
                    let f:Vec<_>=rest.split_ascii_whitespace().collect();
                    anyhow::ensure!(effective.is_none()&&f.len()==3,"invalid duplicate Basalt RESUME");
                    let reused=basalt_number(f[0])?;let n=basalt_number(f[1])?;let cap=basalt_number(f[2])?;
                    anyhow::ensure!(n>0&&n<=self.max_ctx as u64&&reused<=n&&cap<=max_tokens as u64,"invalid Basalt RESUME counts");
                    effective=Some((n,cap,reused));
                }else if let Some(rest)=s.strip_prefix("PP "){
                    let f:Vec<_>=rest.split_ascii_whitespace().collect();
                    anyhow::ensure!(f.len()==2||f.len()==4,"invalid Basalt PP");
                    let read=basalt_number(f[0])?;let total=basalt_number(f[1])?;
                    if f.len()==4{basalt_ms(f[2])?;basalt_ms(f[3])?;}
                    anyhow::ensure!(read<=total&&total<=self.max_ctx as u64,"inconsistent Basalt PP");
                    if !cancelled&&!on_event(BasaltStreamEvent::Prefill{read,total}){cancelled=true;}
                }else if let Some(rest)=s.strip_prefix("DONE "){
                    let d=parse_basalt_done(rest,observed,prompt_ids.len() as u64,effective,self.max_ctx as u64,max_tokens as u64,&self.active_spec_mode,tag.is_some())?;
                    if tag.is_some(){terminal=Some(d);continue;}
                    // Unqualified legacy compatibility only: no request ID,
                    // so never reuse this native process after a result.
                    // Native QUIT executes after request completion, including
                    // the real post-DONE adaptive refill/slot release path.
                    // Buffer token content until actual EOF + natural exit.
                    send(b"QUIT\n")?;
                    let until=deadline.min(Instant::now()+Duration::from_secs(60));let mut eof=false;let mut exited=false;
                    while !eof||!exited{
                        anyhow::ensure!(Instant::now()<until,"unqualified legacy Basalt clean exit/EOF deadline");
                        if !exited{
                            if let Some(st)=self.proc.lock().as_mut().ok_or_else(||anyhow::anyhow!("owned Basalt child missing"))?.try_wait()?{
                                anyhow::ensure!(st.success(),"Basalt failed after DONE");exited=true;
                            }
                        }
                        if eof{std::thread::sleep(Duration::from_millis(5));continue;}
                        match lines.recv_timeout(Duration::from_millis(20)){
                            Ok(Ok(None))=>eof=true,
                            Ok(Ok(Some(s))) if basalt_status(s.trim())=>{},
                            Ok(Ok(Some(s)))=>anyhow::bail!("unsolicited Basalt stdout after DONE: {}",s.chars().take(128).collect::<String>()),
                            Ok(Err(e))=>anyhow::bail!("Basalt stdout tail failed: {e}"),
                            Err(std::sync::mpsc::RecvTimeoutError::Disconnected)=>anyhow::bail!("Basalt clean EOF not confirmed"),
                            Err(std::sync::mpsc::RecvTimeoutError::Timeout)=>{}
                        }
                    }
                    return Ok((d,tokens,cancelled));
                }else if tag.is_none()&&basalt_status(s){continue;}else{
                    anyhow::bail!("unexpected Basalt reply frame");
                }
            }
        })();
        // Keep reader admission closed until checked retirement. A waiting
        // caller can never write after failure or unqualified legacy DONE.
        if result.is_err()||!self.wire3{drop(reader.take());}
        let result=match result{
            Ok((d,tokens,cancelled))=>{
                if !self.wire3{self.stop_checked()?;}
                if self.wire3&&cancelled{
                    // Proven correlated native terminal plus settled END:
                    // cancellation remains cancellation, but retaining the
                    // exact live worker is safe. No success callback.
                    anyhow::bail!("Basalt wire3 request cancelled; native terminal and END confirmed");
                }
                if !cancelled{for tid in tokens{anyhow::ensure!(on_event(BasaltStreamEvent::TokenId(tid)),"legacy Basalt consumer cancelled");}}
                anyhow::ensure!(d.finish!="cancel"||cancelled,"unexpected native cancellation");
                on_event(BasaltStreamEvent::Done(d.clone()));Ok(d)
            }
            Err(e)=>Err(self.cleanup_after_error(e))
        };
        result
    }

    pub fn stop(&self){let _=self.stop_checked();}
    pub fn stop_checked(&self)->anyhow::Result<()>{
        let mut final_state=self.stopped.lock();
        if let Some(done)=&*final_state {return done.clone().map_err(|e|anyhow::Error::new(crate::job::CleanupUnverified(e)));}
        if let Some(writer) = self.stdin.lock().take() {
            let alive_now = self.proc.lock().as_mut().is_some_and(|p| matches!(p.try_wait(), Ok(None)));
            if alive_now {
                let (ack, done) = std::sync::mpsc::sync_channel(1);
                if writer.try_send((b"QUIT\n".to_vec(), ack)).is_ok() {
                    let _ = done.recv_timeout(Duration::from_millis(500));
                    // Allow full hipHostUnregister (968 cold-expert spans) + cuCtxDestroy (~3-5s on WDDM)
                    // to finish naturally so TerminateJobObject never collides mid-driver teardown.
                    let quit_deadline = Instant::now() + Duration::from_secs(15);
                    while Instant::now() < quit_deadline {
                        let exited = self.proc.lock().as_mut().is_none_or(|p| !matches!(p.try_wait(), Ok(None)));
                        if exited { break; }
                        std::thread::sleep(Duration::from_millis(25));
                    }
                }
            }
            drop(writer);
        }
        if let Some(handle) = self.stderr_thread.lock().take() {
            let drain_deadline = Instant::now() + Duration::from_millis(1000);
            while !handle.is_finished() && Instant::now() < drain_deadline {
                std::thread::sleep(Duration::from_millis(10));
            }
            if handle.is_finished() {
                let _ = handle.join();
            } else {
                *self.stderr_thread.lock() = Some(handle);
            }
        }
        if let Some(sink) = &self.summary_sink {
            *sink.lock() = Some(self.dual_gpu_telemetry());
        }
        // Do not wait for the generation lane (it may itself be handling a
        // broken pipe). Its error path also drops this receiver explicitly.
        if let Some(mut r)=self.stdout.try_lock() { drop(r.take()); }
        let child=self.proc.lock().take();let job=self._job.lock().take();
        let outcome=stop_owned(child,job).map_err(|e|e.to_string());
        #[cfg(test)]
        let outcome=outcome.and_then(|_|self.cleanup_fault.clone().map_or(Ok(()),Err));
        *final_state=Some(outcome.clone());outcome.map_err(|e|anyhow::Error::new(crate::job::CleanupUnverified(e)))
    }
}

impl Drop for BasaltServeWorker {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_positional_done_uses_actual_metrics_and_never_invents_cancelled_read(){
        let exact="1 4 12.0 3.0 length 1 2 2 3 4 0 0 0.0 2 0 1 3.0";
        let good=parse_basalt_done(exact,1,4,Some((4,1,2)),8192,1,"off",true).unwrap();
        assert_eq!((good.finish.as_str(),good.prompt_ms,good.decode_ms,good.prompt_n,good.gen_n,good.reused,good.read_n,good.drafts_accepted,good.expert_hits,good.windows),("length",12.0,3.0,Some(4),1,2,2,1,3,1));
        assert!(good.read_n_reported&&!good.wire3_correlated);
        let cancel=parse_basalt_done("0 4 0.0 0.0 cancel 0 0 0 0 0 0 0 0.0 0 0 0 0.0",0,4,None,8192,1,"off",true).unwrap();
        assert_eq!(cancel.read_n,0);assert!(cancel.read_n_reported);
        let historical=parse_basalt_done("1 4 12 3 length 0 0 2",1,4,None,8192,1,"off",false).unwrap();
        assert_eq!(historical.read_n,2);assert!(!historical.read_n_reported);
        let legacy=parse_basalt_done("finish=stop gen_n=1",1,4,None,8192,1,"off",false).unwrap();
        assert_eq!(legacy.prompt_n,None);assert!(!legacy.read_n_reported);
        for bad in [
          "", "1 4 12 3", "1 4 NaN 3 stop 0 0 0", "1 4 12 Inf stop 0 0 0",
          "1 4 12 3 error 0 0 0", "2 4 12 3 stop 0 0 0", "1 4 12 3 stop 3 1 0",
          "1 4 12 3 stop 0 0 5", "1 4 12 3 stop 0 0 0 2 1", "1 4 12 3 stop 0 0 0 0 0 0 0 0 5",
          "1 4 12 3 stop 0 0 0 0 0 0 0 0 0","finish=stop reason=stop gen_n=1","finish=stop gen_n=99",
          "finish=stop gen_n=1 prompt_ms=NaN","finish=stop gen_n=1 stray", "finish=stop gen_n=+1"
        ]{assert!(parse_basalt_done(bad,1,4,None,8192,1,"off",false).is_err(),"{bad}");}
        assert!(parse_basalt_done(exact,1,4,Some((4,1,1)),8192,1,"off",true).is_err());
        assert!(parse_basalt_done("finish=stop gen_n=1",1,4,None,8192,1,"off",true).is_err());
        assert!(parse_basalt_done("1 4 12 3 length 0 0 0",1,4,None,8192,2,"off",false).is_err());
        let respell=parse_basalt_done("1 5 12 3 length 0 0 2 0 0 0 0 0 3 0 1 12",1,4,Some((5,1,2)),8192,1,"off",true).unwrap();
        assert_eq!(respell.prompt_n,Some(5));assert_eq!(respell.read_n,3);
    }
    #[test]
    fn stdout_frames_distinguish_eof_invalid_and_oversized(){
        let mut c=std::io::Cursor::new(b"T 2\r\n".to_vec());
        assert_eq!(basalt_frame(&mut c).unwrap().as_deref(),Some("T 2"));
        assert!(basalt_frame(&mut c).unwrap().is_none());
        for b in [vec![0xff,b'\n'],b"DONE".to_vec(),vec![b'x';BASALT_MAX_LINE+1]]{
            assert!(basalt_frame(std::io::Cursor::new(b)).is_err());
        }
    }

    #[test]
    fn basalt_sampling_keys_and_warning_parser() {
        let s = BasaltSamplingParams {
            temperature: Some(0.7),
            top_p: Some(0.95),
            top_k: Some(20),
            repetition_penalty: Some(1.05),
            penalty_last_n: Some(64),
            script_filter: Some("auto".into()),
            ..Default::default()
        };
        let keys = format_basalt_sampling_keys(&s);
        assert!(keys.contains("temperature=0.700000"));
        assert!(keys.contains("top_k=20"));
        assert!(keys.contains("penalty_repeat=1.050000"));
        assert!(keys.contains("script_filter=auto"));

        let w = parse_disk_cache_warning("conversation cache 2500 MiB is larger than the disk budget", 1024).unwrap();
        assert_eq!(w.needed_mib, 2500);
        assert!(w.suggested_mib >= 4096);
    }

    fn make_test_worker(exe: PathBuf, model: PathBuf, spec_decode: bool, spec_win: u32, suffix: u32, profile: Option<PathBuf>) -> BasaltServeWorker {
        BasaltServeWorker::new(BasaltWorkerConfig {
            exe,
            model,
            profile_path: profile,
            repo_root: PathBuf::from("."),
            kernel_tag: "v17_twin".into(),
            max_ctx: 1_048_576,
            kv_format: "nvfp4".into(),
            kv_resident: 256,
            vram_reserve_mib: 1536,
            ram_reserve_mib: 1024,
            conv_cache_mib: 0,
            conv_cache_disk_mib: 0,
            conv_cache_dir: PathBuf::from("."),
            spec_decode,
            spec_win,
            suffix_draft: suffix,
            prefill_limit: 2048,
            prefill_cpu_share: 0.5,
            prefill_max_rows: 64,
            adapt_swaps: 0,
            pool_workers: 1,
            prompt_cache: 0,
            lent_experts: 0,
            cpu_tiny_max: 0,
            mode_override: "auto".into(),
            max_concurrency: 1,
        })
    }

    #[test]
    fn args_link_to_dflash2_mtp_and_off_capabilities() {
        let fake_prof = basalt_meta::ResolvedExpertProfile {
            path: PathBuf::from("qwen4exp-40x256.prof"),
            header: basalt_meta::ExpertProfileHeader {
                version: 1,
                layers: 40,
                experts: 256,
                n_ranked: 10240,
                n_counts: 10240,
                file_bytes: 81940,
            },
            source_tier: "exe_engines_profiles".into(),
        };

        // 1. Model WITH dflash2 + spec_decode=true -> passes --drafter dflash2
        let p_df = basalt_meta::BasaltHeaderProbe {
            arch: Some("qwen4exp".into()),
            layers: Some(40),
            experts: Some(256),
            context: Some(131072),
            has_dflash2: true,
            has_mtp: true,
            has_vision: true,
            has_experts: true,
            ..Default::default()
        };
        let mut w = make_test_worker(PathBuf::from("basalt-wire3.exe"), PathBuf::from("heretic.basalt"), true, 8, 3, None);
        let args = w.build_args_with_probe(Some(&p_df), Some(&fake_prof));
        assert!(args.windows(2).any(|p| p == ["--drafter", "dflash2"]));
        assert!(args.windows(2).any(|p| p == ["--spec", "8"]));
        assert!(args.windows(2).any(|p| p == ["--suffix-draft", "3"]));
        assert!(args.windows(2).any(|p| p == ["--max-context", "131072"]));
        assert!(args.windows(2).any(|p| p == ["--expert-profile", "qwen4exp-40x256.prof"]));
        assert!(args.contains(&"--vision".to_string()));
        assert_eq!(w.active_spec_mode, "dflash2");

        // 2. Model WITHOUT dflash2 (has mtp only) + spec_decode=true -> MUST NOT pass dflash2, uses mtp
        let p_mtp = basalt_meta::BasaltHeaderProbe {
            has_dflash2: false,
            has_mtp: true,
            ..p_df.clone()
        };
        let args_mtp = w.build_args_with_probe(Some(&p_mtp), Some(&fake_prof));
        assert!(!args_mtp.iter().any(|a| a == "dflash2"));
        assert!(args_mtp.windows(2).any(|p| p == ["--drafter", "mtp"]));
        assert_eq!(w.active_spec_mode, "mtp");

        // 3. spec_decode=false even when model HAS dflash2 -> --spec 0 --suffix-draft 0, NO --drafter
        let mut w_off = make_test_worker(PathBuf::from("basalt-wire3.exe"), PathBuf::from("heretic.basalt"), false, 8, 3, None);
        let args_off = w_off.build_args_with_probe(Some(&p_df), Some(&fake_prof));
        assert!(!args_off.contains(&"--drafter".to_string()));
        assert!(args_off.windows(2).any(|p| p == ["--spec", "0"]));
        assert!(args_off.windows(2).any(|p| p == ["--suffix-draft", "0"]));
        assert_eq!(w_off.active_spec_mode, "off");
        assert!(!w_off.mtp_launch_enabled);
    }

    #[test]
    fn dual_gpu_telemetry_distinguishes_cuda_only_active_and_fallback() {
        let mut t = BasaltDualGpuTelemetry {
            hip_helper_present: false,
            hip_helper_sha256_configured: false,
            ..Default::default()
        };
        update_dual_gpu_telemetry("basalt: gpus: RTX 5070 Ti Laptop GPU (nvidia-smi 0)", &mut t);
        assert_eq!(t.synergy_state, "cuda_only");
        assert!(t.synergy_reason.contains("未部署"));
        assert_eq!(t.nvidia_device.as_deref(), Some("RTX 5070 Ti Laptop GPU (nvidia-smi 0)"));

        t.hip_helper_present = true;
        t.hip_helper_sha256_configured = true;
        update_dual_gpu_telemetry(
            "[mte_hip_v17] AMD 8060S v17 bridge ACTIVE (abi=0x00010011, dev=0, cpu_sim=0, prefill_only=1)",
            &mut t,
        );
        assert_eq!(t.synergy_state, "dual_gpu_ready");
        assert_eq!(t.abi_version.as_deref(), Some("0x00010011"));

        update_dual_gpu_telemetry(
            "[mte_hip_v17] session summary: abi=0x00010011 cpu_sim=0 gpu_calls=40 cpu_fallbacks=0 phase_switches=12",
            &mut t,
        );
        assert_eq!(t.synergy_state, "dual_gpu_active");
        assert_eq!(t.gpu_calls, 40);
        assert_eq!(t.cpu_fallbacks, 0);
        assert_eq!(t.phase_switches, 12);

        update_dual_gpu_telemetry(
            "[mte_hip_v17] session summary: abi=0x00010011 cpu_sim=0 gpu_calls=10 cpu_fallbacks=2 phase_switches=4",
            &mut t,
        );
        assert_eq!(t.synergy_state, "cpu_fallback_detected");
        assert!(t.synergy_reason.contains("CPU 回退"));
    }

    #[test]
    fn exit_diagnostic_redacts_secrets_and_explains_causes() {
        let line = redact_stderr_line("Authorization: Bearer supersecret123 api_key=sk-abcdefghij123456");
        assert!(!line.contains("supersecret123"));
        assert!(!line.contains("sk-abcdefghij123456"));
        assert!(line.contains("[REDACTED]"));

        assert!(diagnose_basalt_error_hint("has no dflash2 section", Some(1)).contains("dflash2"));
        assert!(diagnose_basalt_error_hint("no expert profile for qwen4exp-40x256", Some(1)).contains("qwen4exp-40x256.prof"));
        assert!(decode_windows_exit_code(Some(0xC0000135u32 as i32)).contains("STATUS_DLL_NOT_FOUND"));
    }

    #[test]
    fn eof_exit_diagnostic_captures_real_child_exit_code_and_stderr() {
        let dir = std::env::temp_dir().join(format!("maxnova-eof-diag-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let w = make_test_worker(dir.join("basalt.exe"), dir.join("m.basalt"), false, 0, 0, None);
        #[cfg(windows)]
        let mut cmd = {
            let mut c = Command::new("cmd.exe");
            c.args(["/C", "echo basalt: error: no expert profile for qwen4exp-40x256 1>&2 & exit /B 7"]);
            c
        };
        #[cfg(not(windows))]
        let mut cmd = {
            let mut c = Command::new("sh");
            c.args(["-c", "echo 'basalt: error: no expert profile for qwen4exp-40x256' >&2; exit 7"]);
            c
        };
        cmd.stderr(Stdio::piped()).stdout(Stdio::piped());
        let mut child = cmd.spawn().unwrap();
        let stderr = child.stderr.take().unwrap();
        let tail = w.stderr_tail.clone();
        *w.stderr_thread.lock() = Some(std::thread::spawn(move || {
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                tail.lock().push_back(redact_stderr_line(&line));
            }
        }));
        *w.proc.lock() = Some(child);
        let msg = w.format_exit_diagnostic("startup_wait_ready", "basalt exited before READY");
        assert!(msg.contains("exit_code=7"), "missing exit code: {msg}");
        assert!(msg.contains("no expert profile"), "missing stderr: {msg}");
        assert!(msg.contains("qwen4exp-40x256.prof"), "missing hint: {msg}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn hip_helper_pinned_sha256_injection_and_tamper_rejection() {
        let dir = std::env::temp_dir().join(format!("maxnova-hip-helper-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let exe = dir.join("basalt-wire3.exe");
        let fake_dll = dir.join("mte_hip_experts.dll");
        std::fs::write(&fake_dll, b"tampered-not-valid-hip-dll").unwrap();

        let (_, present, verified) = verify_hip_helper_beside_exe(&exe);
        assert!(present);
        assert!(verified.is_none(), "tampered DLL must be rejected");

        // Inherited bogus SHA256 must be stripped; unverified helper keeps COLD_EXPERTS=0
        let w = make_test_worker(exe.clone(), dir.join("m.basalt"), false, 0, 0, None);
        let env: BTreeMap<_, _> = w
            .build_env_from([("mte_hip_helper_sha256".into(), "deadbeef".into())].into_iter().collect())
            .into_iter()
            .collect();
        assert!(!env.contains_key("MTE_HIP_HELPER_SHA256"));
        assert_eq!(env.get("MTE_HIP_COLD_EXPERTS").map(String::as_str), Some("0"));

        // Verified helper enables COLD_EXPERTS=1 and injects pinned SHA-256
        let mut w_ok = make_test_worker(exe.clone(), dir.join("m.basalt"), false, 0, 0, None);
        w_ok.verified_hip_helper_sha256 = Some(PINNED_V62_HIP_HELPER_SHA256.into());
        let env_ok: BTreeMap<_, _> = w_ok.build_env_from(BTreeMap::new()).into_iter().collect();
        assert_eq!(env_ok.get("MTE_HIP_COLD_EXPERTS").map(String::as_str), Some("1"));
        assert_eq!(env_ok.get("HIP_VISIBLE_DEVICES").map(String::as_str), Some("0"));
        assert_eq!(
            env_ok.get("MTE_HIP_HELPER_SHA256").map(String::as_str),
            Some(PINNED_V62_HIP_HELPER_SHA256)
        );

        // Explicit cuda_only disables COLD_EXPERTS and suppresses SHA-256 injection
        w_ok.cfg.mode_override = "cuda_only".into();
        let env_cuda: BTreeMap<_, _> = w_ok.build_env_from(BTreeMap::new()).into_iter().collect();
        assert_eq!(env_cuda.get("MTE_HIP_COLD_EXPERTS").map(String::as_str), Some("0"));
        assert!(!env_cuda.contains_key("HIP_VISIBLE_DEVICES"));
        assert!(!env_cuda.contains_key("MTE_HIP_HELPER_SHA256"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(target_os="linux")]
    mod cleanup_fixtures {
        use super::*;
        use std::fs;
        use std::os::unix::fs::PermissionsExt;
        use crate::cache::OwnedDiskCache;

        struct Fixture(PathBuf);
        impl Fixture {
            fn new() -> Self {
                let d=std::env::temp_dir().join(format!("basalt-cleanup-{}",uuid::Uuid::new_v4()));
                fs::create_dir(&d).unwrap(); Self(d)
            }
            fn worker(&self, name:&str) -> BasaltServeWorker {
                let exe=self.0.join(format!("{name}.sh"));
                fs::write(&exe, br#"#!/bin/sh
printf '%s\n' "$$" > "$2.pid"
case "$2" in
  *bad-ready*) printf '\377\n';;
  *eof-ready*) exec 1>&-;;
  *err-ready*) printf 'ERR injected startup rejection\n';;
  *hang-ready*) :;;
  *write-fail*) exec 0<&-; printf 'READY\n'; exec /bin/sleep 60;;
  *) printf 'READY\n';;
esac
while IFS= read -r line; do
 case "$line" in
   'QUIT') exit 0;;
   'GEN '*)
    case "$2" in
      *bad-gen*) printf '\377\n';;
      *eof-gen*) exec 1>&-;;
      *err-gen*) printf 'ERR injected generation rejection\n';;
      *stale-terminal*) printf 'T 202\nDONE 1 1 12.0 3.0 length 0 0 0 0 0 0 0 0.0 1 0 1 12.0\nT 303\nDONE 1 1 12.0 3.0 cancel 0 0 0 0 0 0 0 0.0 1 0 1 12.0\n';;
      *native-pos*) printf 'T 202\nDONE 1 1 12.0 3.0 length 0 0 0 0 0 0 0 0.0 1 0 1 12.0\n';;
      *) printf 'T 202\nDONE finish=stop gen_n=1\n';;
    esac;;
 esac
done
"#).unwrap();
                fs::set_permissions(&exe,fs::Permissions::from_mode(0o700)).unwrap();
                let model=self.0.join(format!("{name}.basalt"));fs::write(&model,[0u8;192]).unwrap();
                let mut w=BasaltServeWorker::new(BasaltWorkerConfig{
                    exe,model,repo_root:self.0.clone(),profile_path:None,
                    kernel_tag:"v16_twin".into(),max_ctx:8192,kv_format:"nvfp4".into(),kv_resident:256,
                    vram_reserve_mib:1536,ram_reserve_mib:1024,conv_cache_mib:0,conv_cache_disk_mib:0,
                    conv_cache_dir:self.0.join("untouched-cache"),spec_decode:false,spec_win:1,suffix_draft:0,
                    prefill_limit:2048,prefill_cpu_share:0.5,prefill_max_rows:64,adapt_swaps:0,pool_workers:1,
                    prompt_cache:0,lent_experts:0,cpu_tiny_max:0,mode_override:"auto".into(),max_concurrency:1,
                });
                w.device_uuid=Some("GPU-00000000-0000-0000-0000-000000000001".into());w
            }
            fn pidfile(w:&BasaltServeWorker)->PathBuf { PathBuf::from(format!("{}.pid",w.cfg.model.display())) }
            fn pid(w:&BasaltServeWorker)->u32 { fs::read_to_string(Self::pidfile(w)).unwrap().trim().parse().unwrap() }
            fn reaped(w:&BasaltServeWorker) {
                let pid=Self::pid(w);
                assert!(!Path::new(&format!("/proc/{pid}")).exists(),"owned child not reaped: {pid}");
                assert!(w.proc.lock().is_none() && w._job.lock().is_none() && !w.alive());
            }
        }
        impl Drop for Fixture {fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}}

        #[test]
        fn public_native_basalt_start_denies_before_owning_any_child(){
            let f=Fixture::new();let mut worker=f.worker("hold-denied");
            assert!(worker.start(Duration::from_secs(1)).unwrap_err().to_string().contains("native Basalt launch denied"));
            assert!(!Fixture::pidfile(&worker).exists());
            assert!(!worker.alive());assert!(worker.proc.lock().is_none()&&worker._job.lock().is_none());
        }

        #[test]
        fn startup_utf8_eof_native_error_timeout_checked_cleanup() {
            let f=Fixture::new();
            for (mode,expected) in [
                ("bad-ready","startup stdout read failed"),
                ("eof-ready","exited before READY"),
                ("err-ready","injected startup rejection"),
                ("hang-ready","timed out waiting for READY"),
            ] {
                let mut w=f.worker(mode);
                let err=w.start_owned_inner(Duration::from_millis(250),None).unwrap_err();
                assert!(err.to_string().contains(expected),"{mode}: {err:#}");
                assert!(!err.is::<CleanupUnverified>());
                Fixture::reaped(&w);
                assert!(w.stop_checked().is_ok());
            }
        }

        #[test]
        fn startup_failure_injected_cleanup_receipt_retains_both_causes_and_latches() {
            let f=Fixture::new();
            let mut w=f.worker("bad-ready");
            // The real Unix child is stopped/reaped first; then inject the
            // accounting failure Windows can report. No real driver failure.
            w.cleanup_fault=Some("fixture job accounting unavailable".into());
            let err=w.start_owned_inner(Duration::from_secs(2),None).unwrap_err();
            assert!(err.is::<CleanupUnverified>());
            let msg=err.to_string();
            assert!(msg.contains("startup stdout read failed") && msg.contains("fixture job accounting unavailable"),"{msg}");
            Fixture::reaped(&w);
            assert!(w.stop_checked().unwrap_err().is::<CleanupUnverified>());
            assert!(w.start_owned_inner(Duration::from_secs(2),None).unwrap_err().is::<CleanupUnverified>());
        }

        #[test]
        fn cancellation_after_spawn_and_duplicate_start_preserve_owned_child_identity() {
            let f=Fixture::new();
            let mut w=f.worker("hang-ready");
            let abort=AtomicBool::new(false);
            let receipt=Fixture::pidfile(&w);
            std::thread::scope(|scope|{
                scope.spawn(||{
                    let until=Instant::now()+Duration::from_secs(2);
                    while !receipt.is_file() && Instant::now()<until {std::thread::sleep(Duration::from_millis(5));}
                    abort.store(true,Ordering::Release);
                });
                assert!(w.start_owned_inner(Duration::from_secs(3),Some(&abort)).unwrap_err().to_string().contains("cancelled"));
            });
            Fixture::reaped(&w);
            let mut good=f.worker("good");
            good.start_owned_inner(Duration::from_secs(2),None).unwrap();
            let pid=Fixture::pid(&good);
            assert!(good.start_owned_inner(Duration::from_secs(2),None).unwrap_err().to_string().contains("already owns"));
            assert!(good.alive()); assert_eq!(Fixture::pid(&good),pid);
            good.stop_checked().unwrap();Fixture::reaped(&good);
        }

        #[test]
        fn qa_basalt_native_positional_receipt_and_stale_tail_no_false_success(){
            let f=Fixture::new();
            let mut w=f.worker("native-pos");w.start_owned_inner(Duration::from_secs(2),None).unwrap();
            let first=w.generate_ids_blocking(&[202],1,&Default::default(),None,|_|true).unwrap();
            println!("real native positional layout parsed finish={} prompt={} decode={} generated={}",first.finish,first.prompt_ms,first.decode_ms,first.gen_n);
            w.stop_checked().unwrap();Fixture::reaped(&w);
            let mut q=f.worker("stale-terminal");q.start_owned_inner(Duration::from_secs(2),None).unwrap();
            let mut a=vec![];let one=q.generate_ids_blocking(&[202],1,&Default::default(),None,|e|{if let BasaltStreamEvent::TokenId(id)=e{a.push(id)}true});
            let mut b=vec![];let two=q.generate_ids_blocking(&[999],1,&Default::default(),None,|e|{if let BasaltStreamEvent::TokenId(id)=e{b.push(id)}true});
            println!("first ok={} tokens={a:?}; second ok={} tokens={b:?}",one.is_ok(),two.is_ok());
            q.stop_checked().unwrap();Fixture::reaped(&q);
            assert!(first.finish=="length"&&first.prompt_ms==12.0&&first.decode_ms==3.0&&!(two.is_ok()&&b.contains(&303)),"native positional/late-terminal receipt false success");
        }

        #[test]
        #[ignore="explicit independently built CPU peer from the actual native wire3 header"]
        fn actual_basalt_wire3_cpp_header_peer_persistent_and_faults(){
            let p=PathBuf::from(std::env::var_os("MAXNOVA_BASALT_WIRE3_CPU_PEER").expect("actual independent C++ fixture path"));
            assert!(p.is_absolute()&&p.is_file()&&p.file_name().and_then(|p|p.to_str())==Some("basalt-wire3-cpu-peer"));
            let f=Fixture::new();
            let open=|mode:&str|{
                let mut w=f.worker(mode);
                fs::copy(&p,&w.cfg.exe).unwrap();fs::set_permissions(&w.cfg.exe,fs::Permissions::from_mode(0o700)).unwrap();
                w.start_owned_inner(Duration::from_secs(2),None).unwrap();assert!(w.wire3);w
            };
            let w=open("v3-good");let pid=Fixture::pid(&w);
            for token in [202,999]{
                let mut ids=vec![];let mut done=0;
                let d=w.generate_ids_blocking(&[token],1,&Default::default(),None,|e|{match e{
                    BasaltStreamEvent::TokenId(t)=>ids.push(t),BasaltStreamEvent::Done(_)=>done+=1,_=>{}}true}).unwrap();
                assert!(d.wire3_correlated&&w.alive());assert_eq!(Fixture::pid(&w),pid);
                assert_eq!(ids,[token]);assert_eq!(done,1);
            }
            w.stop_checked().unwrap();Fixture::reaped(&w);
            for mode in ["v3-tail-err","v3-duplicate","v3-untagged","v3-no-end","v3-wrong-nonce","v3-bad-count","v3-before-begin","v3-missing-done"]{
                let q=open(mode);let mut done=0;
                let err=q.generate_ids_blocking(&[202],1,&Default::default(),None,|e|{if let BasaltStreamEvent::Done(_)=e{done+=1}true}).unwrap_err();
                println!("{mode}: {err:#}");
                assert_eq!(done,0, "{mode}: no success terminal");Fixture::reaped(&q);
            }
            let q=open("v3-stale-second");
            assert!(q.generate_ids_blocking(&[202],1,&Default::default(),None,|_|true).unwrap().wire3_correlated);
            let mut ids=vec![];let mut done=0;
            assert!(q.generate_ids_blocking(&[999],1,&Default::default(),None,|e|{match e{
                BasaltStreamEvent::TokenId(t)=>ids.push(t),BasaltStreamEvent::Done(_)=>done+=1,_=>{}}true}).is_err());
            assert!(ids.is_empty()&&done==0);Fixture::reaped(&q);
            let q=open("v3-cancel-wait");let pid=Fixture::pid(&q);
            let err=q.generate_ids_blocking(&[202],1,&Default::default(),None,|e|!matches!(e,BasaltStreamEvent::TokenId(_))).unwrap_err();
            assert!(err.to_string().contains("native terminal and END confirmed"),"{err:#}");
            assert!(q.alive());assert_eq!(Fixture::pid(&q),pid);
            let mut next=vec![];
            assert!(q.generate_ids_blocking(&[999],1,&Default::default(),None,|e|{if let BasaltStreamEvent::TokenId(t)=e{next.push(t)}true}).unwrap().wire3_correlated);
            assert_eq!(next,[999]);assert_eq!(Fixture::pid(&q),pid);
            q.stop_checked().unwrap();Fixture::reaped(&q); // cancelled request did not poison subsequent nonce
            let q=open("v3-cancel-bad-tail");
            let err=q.generate_ids_blocking(&[202],1,&Default::default(),None,|e|!matches!(e,BasaltStreamEvent::TokenId(_))).unwrap_err();
            assert!(!err.to_string().contains("confirmed"));Fixture::reaped(&q); // only failed retirement stops process
        }

        #[test]
        fn generation_read_eof_native_error_and_broken_pipe_quarantine() {
            let f=Fixture::new();
            for (mode,expected) in [
                ("bad-gen","generation stdout read failed"),
                ("eof-gen","exited mid-generation"),
                ("err-gen","injected generation rejection"),
                ("write-fail","stdin write failed"),
            ] {
                let mut w=f.worker(mode);
                w.start_owned_inner(Duration::from_secs(2),None).unwrap();
                let err=w.generate_ids_blocking(&[202],1,&Default::default(),None,|_| true).unwrap_err();
                assert!(err.to_string().contains(expected),"{mode}: {err:#}");
                Fixture::reaped(&w);assert!(w.stop_checked().is_ok());
                assert!(w.generate_ids_blocking(&[202],1,&Default::default(),None,|_| true).is_err());
            }
        }

        #[test]
        fn generation_injected_cleanup_receipt_is_typed_and_cannot_be_erased() {
            let f=Fixture::new(); let mut w=f.worker("bad-gen");
            w.cleanup_fault=Some("fixture job count unverified".into());
            w.start_owned_inner(Duration::from_secs(2),None).unwrap();
            let err=w.generate_ids_blocking(&[202],1,&Default::default(),None,|_| true).unwrap_err();
            assert!(err.is::<CleanupUnverified>());
            assert!(err.to_string().contains("generation stdout read failed") && err.to_string().contains("fixture job count unverified"));
            Fixture::reaped(&w);assert!(w.stop_checked().unwrap_err().is::<CleanupUnverified>());
        }

        #[test]
        fn cache_arguments_do_not_create_and_native_requires_reverified_same_owned_dir() {
            let f=Fixture::new();let mut w=f.worker("good");
            w.cfg.conv_cache_disk_mib=1024;
            let args=w.build_args();
            assert!(args.contains(&"--conversation-cache-dir".into()));
            assert!(!w.cfg.conv_cache_dir.exists());
            assert!(w.start_owned_inner(Duration::from_secs(1),None).unwrap_err().to_string().contains("requires verified owned directory lease"));
            assert!(!Fixture::pidfile(&w).exists());
            let dir=w.cfg.conv_cache_dir.clone();
            let owned=OwnedDiskCache::claim(&f.0,&dir,"basalt-cleanup-test").unwrap();
            let lease=Arc::new(owned.acquire_for_native("basalt").unwrap());
            assert!(w.attach_native_cache_lease(lease.clone(),"gguf").is_err());
            w.attach_native_cache_lease(lease,"basalt").unwrap();
            w.cfg.conv_cache_dir=f.0.join("wrong");
            assert!(w.start_owned_inner(Duration::from_secs(1),None).unwrap_err().to_string().contains("path changed"));
            assert!(!w.cfg.conv_cache_dir.exists());w.cfg.conv_cache_dir=dir;
            let alien=w.cfg.conv_cache_dir.join("unowned.tmp");
            fs::write(&alien,b"untouched").unwrap();
            assert!(w.start_owned_inner(Duration::from_secs(1),None).is_err());
            assert_eq!(fs::read(&alien).unwrap(),b"untouched");assert!(!Fixture::pidfile(&w).exists());
            fs::remove_file(alien).unwrap(); // only this fixture's own sentinel
            w.start_owned_inner(Duration::from_secs(2),None).unwrap();
            assert!(w.alive());w.stop_checked().unwrap();Fixture::reaped(&w);
        }

        #[test]
        fn case_insensitive_inherited_controlled_flags_cannot_override_config() {
            let f=Fixture::new();let w=f.worker("good");
            let env: BTreeMap<_,_>=w.build_env_from([
                ("mte_hip_cpu_sim".into(),"1".into()),
                ("mte_hip_therock_bin".into(),"untrusted".into()),
                ("MTE_HIP_TWIN_MODE".into(),"2".into()),
                ("mte_hip_prefill_wmma".into(),"0".into()),
                ("Cuda_Visible_Devices".into(),"wrong".into()),
            ].into_iter().collect()).into_iter().collect();
            assert_eq!(env.get("MTE_HIP_CPU_SIM").unwrap(),"0");
            assert_eq!(env.get("MTE_HIP_PREFILL_WMMA").unwrap(),"1");
            assert_eq!(env.get("CUDA_VISIBLE_DEVICES").unwrap(),w.device_uuid.as_ref().unwrap());
            assert!(!env.keys().any(|k|k.eq_ignore_ascii_case("MTE_HIP_TWIN_MODE")||k.eq_ignore_ascii_case("MTE_HIP_THEROCK_BIN")));
            assert_eq!(env.keys().filter(|k|k.eq_ignore_ascii_case("CUDA_VISIBLE_DEVICES")).count(),1);
        }
    }

}
