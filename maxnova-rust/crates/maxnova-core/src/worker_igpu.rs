//! Native `MaxNovaFusionWorker` driving `maxnova-igpu-engine.exe` over loopback TCP.
//! Mirrors `mte_server.py::MaxNovaFusionWorker` completely:
//! - Independent child process guarded by Windows `JobGuard`
//! - Injects TheRock HIP runtime DLL dir into child `PATH` ONLY (never global PATH)
//! - Auto-attaches sibling `--vision-tower <mmproj>`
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
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::cache::parse_kv_paged_line;
use crate::config::{resolve_v5_mode, V5ModePreset};
use crate::job::{kill_process_tree, JobGuard};
use crate::models::{
    discover_hip_runtime_dirs, find_dflash2_path, find_mmproj_for_model, find_sibling_ple_path,
};
use crate::policy::choose_fusion_drafter;
use crate::telemetry::{detect_system_ram_tier, query_ram_telemetry};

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
    let mut parts: Vec<String> = Vec::with_capacity(16 + eos_ids.len() + prompt_ids.len());
    parts.push("GEN".into());
    parts.push(req_id.to_string());
    parts.push(max_tokens.to_string());
    parts.push(eos_ids.len().to_string());
    for e in eos_ids {
        parts.push(e.to_string());
    }
    parts.push(prompt_ids.len().to_string());
    for t in prompt_ids {
        parts.push(t.to_string());
    }
    if drafter >= 0 {
        parts.push(drafter.to_string());
    }
    if s.sample && s.temp > 0.0 {
        parts.push("SAMPLE".into());
        parts.push(fmt_g9(s.temp));
        parts.push(s.top_k.to_string());
        parts.push(fmt_g9(s.top_p));
        parts.push(fmt_g9(s.min_p));
        parts.push(s.seed.to_string());
        if s.seeded {
            parts.push("SEEDED".into());
        }
    }
    if s.presence.abs() > 0.0 || s.frequency.abs() > 0.0 {
        parts.push("PENALTY".into());
        parts.push(fmt_g9(s.presence));
        parts.push(fmt_g9(s.frequency));
    }
    if s.llama_penalties {
        parts.push("REPEAT".into());
        parts.push(s.repeat_last_n.to_string());
        parts.push(fmt_g9(s.repeat_penalty));
    }
    if s.logprobs {
        parts.push("LOGPROBS".into());
    }
    if !s.mrope_grids.is_empty() {
        parts.push("MROPE".into());
        parts.push(s.mrope_grids.len().to_string());
        for (gt, gh, gw) in &s.mrope_grids {
            parts.push(gt.to_string());
            parts.push(gh.to_string());
            parts.push(gw.to_string());
        }
    }
    if !s.vimg_frames.is_empty() {
        parts.push("VIMG".into());
        parts.push(s.vimg_frames.len().to_string());
    }
    let mut line = parts.join(" ");
    line.push('\n');
    line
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
    FusionDoneInfo {
        ok: true,
        req_id: u(1),
        reason: toks[2].to_string(),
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

fn pick_free_loopback_port(preferred: u16) -> u16 {
    if let Ok(l) = TcpListener::bind(("127.0.0.1", preferred)) {
        if let Ok(addr) = l.local_addr() {
            return addr.port();
        }
    }
    TcpListener::bind(("127.0.0.1", 0))
        .and_then(|l| l.local_addr())
        .map(|a| a.port())
        .unwrap_or(preferred)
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
    pub parallel_slots: u32,
    pub kv_paged: bool,
    pub kvsnap_enabled: bool,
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
    pub parallel_slots: u32,
    pub kv_paged: bool,
    pub kvsnap_enabled: bool,
    pub kvsnap_dir: String,
    pub cvec_path: String,
    pub cvec_mode: String,
    pub cvec_scale: f64,
    pub cvec_layers: String,
    pub vision_tower_path: Option<PathBuf>,
    pub active_spec_mode: Arc<Mutex<String>>,
    pub last_kv_miss_diag: Arc<Mutex<String>>,
    pub paged_kv: Arc<Mutex<BTreeMap<String, serde_json::Value>>>,
    pub stderr_tail: Arc<Mutex<VecDeque<String>>>,
    proc: Option<Child>,
    _job: Option<JobGuard>,
    _stderr_thread: Option<JoinHandle<()>>,
    req_seq: AtomicU64,
    repo_root: PathBuf,
    scan_dirs: Vec<PathBuf>,
}

impl MaxNovaFusionWorker {
    pub fn new(cfg: FusionWorkerConfig) -> Self {
        let v5_profile = resolve_v5_mode(&cfg.v5_mode);
        let dm = cfg.draft_mode.trim().to_ascii_lowercase();
        let draft_mode = if matches!(dm.as_str(), "auto" | "dflash2" | "mtp" | "off" | "1" | "2" | "3" | "4") {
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
            parallel_slots: cfg.parallel_slots.clamp(1, 4),
            kv_paged: cfg.kv_paged,
            kvsnap_enabled: cfg.kvsnap_enabled,
            kvsnap_dir: cfg.kvsnap_dir,
            cvec_path: cfg.cvec_path,
            cvec_mode: if cfg.cvec_mode.eq_ignore_ascii_case("add") { "add".into() } else { "project".into() },
            cvec_scale: if cfg.cvec_scale.is_finite() && cfg.cvec_scale > 0.0 { cfg.cvec_scale.clamp(0.05, 10.0) } else { 1.0 },
            cvec_layers: cfg.cvec_layers.trim().to_string(),
            vision_tower_path: None,
            active_spec_mode: Arc::new(Mutex::new(draft_mode)),
            last_kv_miss_diag: Arc::new(Mutex::new(String::new())),
            paged_kv: Arc::new(Mutex::new(BTreeMap::new())),
            stderr_tail: Arc::new(Mutex::new(VecDeque::with_capacity(80))),
            proc: None,
            _job: None,
            _stderr_thread: None,
            req_seq: AtomicU64::new(0),
            repo_root: cfg.repo_root,
            scan_dirs: cfg.scan_dirs,
        }
    }

    fn build_env(&self) -> Vec<(String, String)> {
        let mut map: BTreeMap<String, String> = std::env::vars().collect();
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
        map.insert("QWENOX_KVSNAP".into(), if self.kvsnap_enabled { "1" } else { "0" }.into());
        map.insert("QWENOX_KVSNAP_MAX_GB".into(), if self.kvsnap_enabled { "4" } else { "0" }.into());
        if !self.kvsnap_dir.is_empty() {
            map.insert("QWENOX_KVSNAP_DIR".into(), self.kvsnap_dir.clone());
        }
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
        if let Some(ple) = find_sibling_ple_path(&self.model) {
            map.entry("QWENOX_GGUF_PLE".into())
                .or_insert_with(|| ple.to_string_lossy().into_owned());
        }
        if matches!(self.draft_mode.as_str(), "auto" | "dflash2") {
            if let Some(df2) = find_dflash2_path(&self.repo_root, &self.scan_dirs) {
                map.insert("QWENOX_DFLASH2".into(), df2.to_string_lossy().into_owned());
                map.insert("QWENOX_DRAFTER".into(), "dflash2".into());
                map.entry("QWENOX_DF2_GRAPH".into()).or_insert_with(|| "1".into());
            }
        } else if self.draft_mode == "mtp" {
            map.remove("QWENOX_DFLASH2");
            map.insert("QWENOX_DRAFTER".into(), "chain".into());
        } else if self.draft_mode == "off" {
            map.remove("QWENOX_DFLASH2");
            map.insert("QWENOX_DRAFTER".into(), "0".into());
        }
        // 64GB / 32GB unified-memory hardening (e.g. Ryzen AI Max+ 388 64GB with ~39 GiB free):
        // keep prefill chunk compact (4096 saves ~1.7 GiB vs 8192), reduce arena slack, and cap
        // single-block devarena to real available RAM so 32K/128K/256K load without hipMalloc OOM.
        let ram_tier = detect_system_ram_tier();
        if ram_tier.tier != "128g" {
            map.entry("QWENOX_ARENA_SLACK_GB".into())
                .or_insert_with(|| "0.75".into());
            if !map.contains_key("QWENOX_ARENA_CAP_GB") {
                let ram = query_ram_telemetry();
                let default_cap = if ram_tier.tier == "32g" { 22.0 } else { 40.0 };
                let cap_gb = match ram.free_gb {
                    Some(av) if av > 8.0 => (av - 3.5).clamp(16.0, default_cap),
                    _ => default_cap,
                };
                map.insert("QWENOX_ARENA_CAP_GB".into(), format!("{:.2}", cap_gb));
            }
            if !map.contains_key("QWENOX_PREFILL_CHUNK")
                || map.get("QWENOX_PREFILL_CHUNK").map(|v| v.as_str()) == Some("8192")
            {
                map.insert("QWENOX_PREFILL_CHUNK".into(), "4096".into());
            }
        }
        // Inject TheRock / bundled HIP runtime DLL dirs into child PATH only.
        let mut extra_bins: Vec<String> = Vec::new();
        if let Some(exe_dir) = self.exe.parent() {
            if exe_dir.is_dir() {
                extra_bins.push(exe_dir.to_string_lossy().into_owned());
            }
        }
        for d in discover_hip_runtime_dirs(&self.exe.parent().unwrap_or(Path::new(".")).to_path_buf()) {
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

    pub fn alive(&mut self) -> bool {
        if let Some(p) = self.proc.as_mut() {
            matches!(p.try_wait(), Ok(None))
        } else {
            false
        }
    }

    pub fn send_verb(&self, verb: &str, timeout: Duration) -> anyhow::Result<String> {
        let addr = format!("{}:{}", self.host, self.port);
        let mut sock = TcpStream::connect_timeout(&addr.parse()?, timeout)?;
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
        if !self.exe.is_file() {
            anyhow::bail!("maxnova-igpu-engine.exe not found: {}", self.exe.display());
        }
        if !self.model.is_file() {
            anyhow::bail!("model not found: {}", self.model.display());
        }
        self.port = pick_free_loopback_port(self.port);
        let mut cmd = Command::new(&self.exe);
        cmd.arg(&self.model)
            .args(["--serve", "--host", &self.host, "--port"])
            .arg(self.port.to_string())
            .arg("--maxctx")
            .arg(self.max_ctx.to_string());

        if let Some(mm) = find_mmproj_for_model(&self.model, &self.scan_dirs) {
            cmd.arg("--vision-tower").arg(&mm);
            self.vision_tower_path = Some(mm);
        }
        let exe_dir = self.exe.parent().unwrap_or(Path::new("."));
        cmd.current_dir(exe_dir)
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .envs(self.build_env());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x08000000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        let mut child = cmd.spawn()?;
        let job = JobGuard::for_child(&child);
        if let Some(stderr) = child.stderr.take() {
            let tail = self.stderr_tail.clone();
            let diag = self.last_kv_miss_diag.clone();
            let pkv = self.paged_kv.clone();
            self._stderr_thread = Some(std::thread::spawn(move || {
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
                    let mut q = tail.lock();
                    if q.len() >= 80 {
                        q.pop_front();
                    }
                    q.push_back(s);
                }
            }));
        }
        self._job = job;
        self.proc = Some(child);

        let deadline = Instant::now() + startup_timeout;
        while Instant::now() < deadline {
            if abort.map(|a| a.load(Ordering::Acquire)).unwrap_or(false) {
                self.stop();
                anyhow::bail!("fusion worker startup aborted");
            }
            if !self.alive() {
                let tail = self.stderr_snapshot(10).join("\n");
                let code = self
                    .proc
                    .as_mut()
                    .and_then(|p| p.try_wait().ok().flatten())
                    .and_then(|s| s.code());
                self.stop();
                anyhow::bail!("maxnova-igpu-engine exited early ({code:?}): {tail}");
            }
            if self.ping(Duration::from_millis(500)) {
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(250));
        }
        self.stop();
        anyhow::bail!("maxnova-igpu-engine did not respond to PING within {startup_timeout:?}")
    }

    pub fn stop(&mut self) {
        if let Some(mut p) = self.proc.take() {
            let pid = p.id();
            kill_process_tree(pid);
            let _ = p.kill();
            let _ = p.wait();
        }
        self._job = None;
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
        let req_id = self.req_seq.fetch_add(1, Ordering::Relaxed) + 1;
        let drafter = choose_fusion_drafter(
            &self.draft_mode,
            sampling.sample,
            sampling.temp,
            sampling.enable_thinking,
        );
        let req_line = build_fusion_gen_request(req_id, max_tokens, eos_ids, prompt_ids, drafter, sampling);
        let addr = format!("{}:{}", self.host, self.port);
        let mut sock = TcpStream::connect_timeout(&addr.parse()?, Duration::from_secs(15))?;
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
        let mut deadline = Instant::now() + Duration::from_secs(1800);

        loop {
            if !cancelled && cancel.map(|c| c.load(Ordering::Acquire)).unwrap_or(false) {
                cancelled = true;
                let _ = sock.write_all(format!("X {req_id}\n").as_bytes());
                let _ = sock.flush();
            }
            let newline_pos = buf.iter().position(|&b| b == b'\n');
            if newline_pos.is_none() {
                if Instant::now() > deadline {
                    let _ = sock.write_all(format!("X {req_id}\n").as_bytes());
                    anyhow::bail!("maxnova-igpu-engine GEN timeout");
                }
                match sock.read(&mut tmp) {
                    Ok(0) => anyhow::bail!("maxnova-igpu-engine closed socket mid-GEN"),
                    Ok(n) => buf.extend_from_slice(&tmp[..n]),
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
            let idx = newline_pos.unwrap();
            let raw_line: Vec<u8> = buf.drain(..=idx).collect();
            let s = String::from_utf8_lossy(&raw_line).trim().to_string();
            if s.is_empty() {
                continue;
            }
            let parts: Vec<&str> = s.split_whitespace().collect();
            match parts[0] {
                "C" if parts.len() >= 4 => {
                    if parts[1].parse::<u64>().ok() == Some(req_id) && !cancelled {
                        let total = parts[2].parse::<u64>().unwrap_or(0);
                        let cached = parts[3].parse::<u64>().unwrap_or(0);
                        on_event(FusionStreamEvent::Prefill { total, cached });
                    }
                }
                "T" if parts.len() >= 3 => {
                    if parts[1].parse::<u64>().ok() != Some(req_id) {
                        continue;
                    }
                    let token_id = parts[2].parse::<i32>().unwrap_or(0);
                    let logprob = parts
                        .get(3)
                        .and_then(|v| v.parse::<f64>().ok())
                        .unwrap_or(0.0);
                    deadline = Instant::now() + Duration::from_secs(300);
                    if !cancelled && !on_event(FusionStreamEvent::Token { token_id, logprob }) {
                        cancelled = true;
                        let _ = sock.write_all(format!("X {req_id}\n").as_bytes());
                        let _ = sock.flush();
                    }
                }
                "D" if parts.len() >= 3 => {
                    let info = parse_fusion_done_line(&s);
                    if info.req_id == req_id {
                        let sm = match info.drafter {
                            0 => "serial",
                            1 => "mtp",
                            2 => "dflash2",
                            _ => self.draft_mode.as_str(),
                        };
                        *self.active_spec_mode.lock() = sm.to_string();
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
