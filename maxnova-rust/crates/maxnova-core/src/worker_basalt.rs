//! Native `BasaltServeWorker` driving `basalt-twin-lab/bin-twin/basalt.exe` (v17)
//! or fallback `basalt_012` over stdin/stdout `--serve` protocol.
//! Mirrors ALL flags and environment variables from `mte_server.py::BasaltServeWorker`.

use std::sync::LazyLock;
use parking_lot::Mutex;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::job::{kill_process_tree, JobGuard};
use crate::models::{
    basalt_has_embedded_vision, discover_basalt_cuda_dirs, discover_hip_runtime_dirs,
    find_basalt_vision_exe,
};

static MIB_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)([0-9]+(?:\.[0-9]+)?)\s*MiB").unwrap());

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
        if rd.is_finite() && rd > 0.0 && rd <= 1.0 {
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
        ts: chrono::Local::now().format("%H:%M:%S").to_string(),
    })
}

pub struct BasaltServeWorker {
    pub cfg: BasaltWorkerConfig,
    pub max_ctx: u32,
    pub kernel_tag: String,
    pub active_spec_mode: String,
    pub mtp_launch_enabled: bool,
    pub vision_enabled: bool,
    pub supports_native_enc: bool,
    pub supports_native_video: bool,
    pub vision_media_cache: bool,
    pub effective_args: Vec<String>,
    pub ready_line: String,
    pub stderr_tail: Arc<Mutex<VecDeque<String>>>,
    pub disk_cache_warning: Arc<Mutex<Option<DiskCacheWarning>>>,
    proc: Option<Child>,
    stdin: Option<ChildStdin>,
    stdout: Option<BufReader<ChildStdout>>,
    _job: Option<JobGuard>,
    _stderr_thread: Option<JoinHandle<()>>,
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
            kernel_tag,
            active_spec_mode: "dflash2".into(),
            mtp_launch_enabled: true,
            vision_enabled: false,
            supports_native_enc: false,
            supports_native_video: false,
            vision_media_cache: false,
            effective_args: Vec::new(),
            ready_line: String::new(),
            stderr_tail: Arc::new(Mutex::new(VecDeque::with_capacity(120))),
            disk_cache_warning: Arc::new(Mutex::new(None)),
            cfg,
            proc: None,
            stdin: None,
            stdout: None,
            _job: None,
            _stderr_thread: None,
        }
    }

    pub fn build_env(&self) -> Vec<(String, String)> {
        let mut map: BTreeMap<String, String> = std::env::vars().collect();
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
            let cur = map.get("PATH").cloned().unwrap_or_default();
            map.insert("PATH".into(), format!("{};{}", extra_paths.join(";"), cur));
        }
        map.insert("MTE_HIP_COLD_EXPERTS".into(), "1".into());
        map.insert("MTE_HIP_PREFILL_WMMA".into(), "1".into());
        map.insert("MTE_HIP_PREFILL_MAX_ROWS".into(), self.cfg.prefill_max_rows.to_string());
        map.insert("MTE_HIP_LENT_EXPERTS".into(), self.cfg.lent_experts.to_string());
        map.insert("MTE_HIP_CPU_TINY_MAX".into(), self.cfg.cpu_tiny_max.to_string());
        match self.cfg.mode_override.trim().to_ascii_lowercase().as_str() {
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

    pub fn build_args(&mut self) -> Vec<String> {
        let vram_res = self.cfg.vram_reserve_mib.max(1024);
        let ram_res = self.cfg.ram_reserve_mib.max(1024);
        let max_ctx = self.cfg.max_ctx.max(8192);
        let prefill_lim = self.cfg.prefill_limit.max(2048);
        let eff_spec_win = if self.cfg.spec_decode { self.cfg.spec_win } else { 0 };
        let eff_suffix = if self.cfg.spec_decode && eff_spec_win > 1 {
            self.cfg.suffix_draft
        } else {
            0
        };
        self.mtp_launch_enabled = eff_spec_win > 1;
        self.active_spec_mode = if eff_spec_win > 1 { "dflash2" } else { "off" }.into();
        let mut eff_kv = self.cfg.kv_format.trim().to_ascii_lowercase();
        if self.kernel_tag != "basalt_012" && matches!(eff_kv.as_str(), "k8v4" | "k8v5") {
            eff_kv = "nvfp4".into();
        }
        let mut args = vec![
            "--model".into(),
            self.cfg.model.to_string_lossy().into_owned(),
        ];
        if let Some(prof) = &self.cfg.profile_path {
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
            "--drafter".into(),
            "dflash2".into(),
            "--suffix-draft".into(),
            eff_suffix.to_string(),
            "--mtp-max-t".into(),
            eff_spec_win.max(1).to_string(),
            "--mtp-window".into(),
            prefill_lim.to_string(),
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
            let _ = std::fs::create_dir_all(&self.cfg.conv_cache_dir);
            args.push("--conversation-cache-disk-mib".into());
            args.push(self.cfg.conv_cache_disk_mib.to_string());
            args.push("--conversation-cache-dir".into());
            args.push(self.cfg.conv_cache_dir.to_string_lossy().into_owned());
        }
        if basalt_has_embedded_vision(&self.cfg.model) {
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

    pub fn alive(&mut self) -> bool {
        if let Some(p) = self.proc.as_mut() {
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

    pub fn start(&mut self, startup_timeout: Duration) -> anyhow::Result<()> {
        if !self.cfg.exe.is_file() {
            anyhow::bail!("basalt.exe not found: {}", self.cfg.exe.display());
        }
        if !self.cfg.model.is_file() {
            anyhow::bail!("model not found: {}", self.cfg.model.display());
        }
        let args = self.build_args();
        let mut cmd = Command::new(&self.cfg.exe);
        cmd.args(&args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .current_dir(self.cfg.exe.parent().unwrap_or(Path::new(".")))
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
            let warn_slot = self.disk_cache_warning.clone();
            let cur_mib = self.cfg.conv_cache_disk_mib;
            self._stderr_thread = Some(std::thread::spawn(move || {
                let reader = BufReader::new(stderr);
                for line in reader.lines().map_while(Result::ok) {
                    let s = line.trim_end().to_string();
                    if s.is_empty() {
                        continue;
                    }
                    if let Some(w) = parse_disk_cache_warning(&s, cur_mib) {
                        *warn_slot.lock() = Some(w);
                    }
                    let mut q = tail.lock();
                    if q.len() >= 120 {
                        q.pop_front();
                    }
                    q.push_back(s);
                }
            }));
        }
        let stdin = child.stdin.take();
        let stdout = child.stdout.take().map(BufReader::new);
        self._job = job;
        self.stdin = stdin;
        self.stdout = stdout;
        self.proc = Some(child);

        let deadline = Instant::now() + startup_timeout;
        while Instant::now() < deadline {
            let mut line = String::new();
            let n = match self.stdout.as_mut() {
                Some(r) => r.read_line(&mut line)?,
                None => 0,
            };
            if n == 0 {
                let tail = self.stderr_snapshot(20).join("\n");
                self.stop();
                anyhow::bail!("basalt exited before READY: {tail}");
            }
            let s = line.trim();
            if s.starts_with("INFO ") {
                if s.contains("media_cache=1") {
                    self.vision_media_cache = true;
                }
                if s.contains("video=1") {
                    self.supports_native_video = true;
                }
            } else if s == "READY" || s.starts_with("READY ") {
                self.ready_line = s.to_string();
                return Ok(());
            }
        }
        self.stop();
        anyhow::bail!("basalt timed out waiting for READY")
    }

    /// Execute a `GEN` command over `--serve` stdin/stdout and stream events via callback.
    pub fn generate_ids_blocking<F>(
        &mut self,
        prompt_ids: &[i32],
        max_tokens: u32,
        sampling: &BasaltSamplingParams,
        cancel: Option<&AtomicBool>,
        mut on_event: F,
    ) -> anyhow::Result<BasaltDoneInfo>
    where
        F: FnMut(BasaltStreamEvent) -> bool,
    {
        let ids_str: Vec<String> = prompt_ids.iter().map(|t| t.to_string()).collect();
        let skeys = format_basalt_sampling_keys(sampling);
        let cmd = format!("GEN {max_tokens}{skeys} {}\n", ids_str.join(" "));
        let stdin = self.stdin.as_mut().ok_or_else(|| anyhow::anyhow!("basalt stdin closed"))?;
        stdin.write_all(cmd.as_bytes())?;
        stdin.flush()?;

        let mut sent_stop = false;
        let mut info = BasaltDoneInfo {
            finish: "stop".into(),
            spec_mode: self.active_spec_mode.clone(),
            ..Default::default()
        };
        let mut line = String::new();
        loop {
            if !sent_stop && cancel.map(|c| c.load(Ordering::Acquire)).unwrap_or(false) {
                sent_stop = true;
                let _ = stdin.write_all(b"STOP\n");
                let _ = stdin.flush();
            }
            line.clear();
            let n = self
                .stdout
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("basalt stdout closed"))?
                .read_line(&mut line)?;
            if n == 0 {
                anyhow::bail!("basalt exited mid-generation");
            }
            let s = line.trim();
            if s.is_empty() || s.starts_with("INFO ") || s.starts_with("CONV ") {
                continue;
            }
            if let Some(rest) = s.strip_prefix("T ") {
                if let Ok(tid) = rest.trim().parse::<i32>() {
                    info.gen_n += 1;
                    if !sent_stop && !on_event(BasaltStreamEvent::TokenId(tid)) {
                        sent_stop = true;
                        let _ = stdin.write_all(b"STOP\n");
                        let _ = stdin.flush();
                    }
                }
            } else if let Some(rest) = s.strip_prefix("PP ") {
                let mut it = rest.split_whitespace();
                let read = it.next().and_then(|v| v.parse().ok()).unwrap_or(0);
                let total = it.next().and_then(|v| v.parse().ok()).unwrap_or(0);
                on_event(BasaltStreamEvent::Prefill { read, total });
            } else if let Some(rest) = s.strip_prefix("DONE") {
                for kv in rest.split_whitespace() {
                    if let Some((k, v)) = kv.split_once('=') {
                        match k {
                            "finish" | "reason" => info.finish = v.to_string(),
                            "prompt_ms" | "pp_ms" => info.prompt_ms = v.parse().unwrap_or(0.0),
                            "decode_ms" | "tg_ms" => info.decode_ms = v.parse().unwrap_or(0.0),
                            "gen_n" | "n_gen" => info.gen_n = v.parse().unwrap_or(info.gen_n),
                            "reused" | "cached" => info.reused = v.parse().unwrap_or(0),
                            "read_n" => info.read_n = v.parse().unwrap_or(0),
                            "drafts_accepted" | "accepted" => info.drafts_accepted = v.parse().unwrap_or(0),
                            "drafts_offered" | "offered" => info.drafts_offered = v.parse().unwrap_or(0),
                            "expert_hits" => info.expert_hits = v.parse().unwrap_or(0),
                            "expert_lookups" => info.expert_lookups = v.parse().unwrap_or(0),
                            "windows" => info.windows = v.parse().unwrap_or(0),
                            "spec" | "spec_mode" => info.spec_mode = v.to_string(),
                            _ => {}
                        }
                    }
                }
                if info.read_n == 0 {
                    info.read_n = (prompt_ids.len() as u64).saturating_sub(info.reused);
                }
                on_event(BasaltStreamEvent::Done(info.clone()));
                return Ok(info);
            } else if s.starts_with("ERR ") {
                anyhow::bail!("basalt error: {s}");
            }
        }
    }

    pub fn stop(&mut self) {
        if let Some(mut stdin) = self.stdin.take() {
            let _ = stdin.write_all(b"STOP\nQUIT\n");
            let _ = stdin.flush();
        }
        self.stdout = None;
        if let Some(mut p) = self.proc.take() {
            let deadline = Instant::now() + Duration::from_secs(2);
            while Instant::now() < deadline {
                if matches!(p.try_wait(), Ok(Some(_))) {
                    self._job = None;
                    return;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            let pid = p.id();
            kill_process_tree(pid);
            let _ = p.kill();
            let _ = p.wait();
        }
        self._job = None;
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
}
