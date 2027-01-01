//! Native Windows EXL3 Worker driving `crucible-qwen4.exe serve` over stdin/stdout JSON lines.
//! - Runs strictly inside a private Windows `JobGuard` (zero lingering child processes on exit/crash)
//! - Injects required HIP/WDDM runtime env vars ONLY into the child process (never global PATH/env):
//!   * `HIP_VISIBLE_DEVICES=0`
//!   * `HSA_USERPTR_FOR_PAGED_MEM=0`, `HSA_USE_SVM=0`, `GPU_PINNED_MIN_XFER_SIZE=65536`
//!   * `CRUCIBLE_WARMUP=0`, `CRUCIBLE_LOOKAHEAD=0` (prevents WDDM dual-stream spin deadlock)
//! - Supports MTP-7 neural speculation + prompt lookup, conversation prefix cache, and Q8/Q4_1 KV quant.

use anyhow::{bail, Context, Result};
use parking_lot::Mutex;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::job::{spawn_owned, stop_owned, CleanupUnverified, JobGuard};
use crate::models::discover_hip_runtime_dirs;

#[derive(Debug, Clone)]
pub struct Exl3WorkerConfig {
    pub exe: PathBuf,
    pub model_dir: PathBuf,
    pub repo_root: PathBuf,
    pub max_ctx: u32,
    pub prefill_chunk: u32,
    pub draft_mode: String,
    pub spec_decode: bool,
    pub prompt_lookup: bool,
    pub cache_mib: u32,
}

#[derive(Debug, Clone)]
pub struct Exl3SamplingParams {
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: i32,
    pub min_p: f64,
    pub repetition_penalty: f64,
    pub frequency_penalty: f64,
    pub presence_penalty: f64,
    pub seed: u64,
    pub stop_ids: Vec<i32>,
    pub cache_prefix_tokens: usize,
    pub shared_prefix_tokens: usize,
}

impl Default for Exl3SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.0,
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            seed: 42,
            stop_ids: Vec::new(),
            cache_prefix_tokens: 0,
            shared_prefix_tokens: 0,
        }
    }
}

#[derive(Debug, Clone)]
pub enum Exl3StreamEvent {
    PrefillStart {
        prompt_total: u64,
        cached_tokens: Option<u64>,
    },
    PrefillProgress {
        prompt_done: u64,
        prompt_total: u64,
        prefill_tokens_done: u64,
        prefill_seconds: Option<f64>,
        cached_tokens: Option<u64>,
    },
    PrefillDone {
        prompt_total: u64,
        prefill_tokens_done: Option<u64>,
        prefill_seconds: Option<f64>,
        cached_tokens: Option<u64>,
    },
    Prefill {
        total: u64,
        cached: Option<u64>,
    },
    Token {
        token_id: i32,
    },
}

#[derive(Debug, Clone, Default)]
pub struct Exl3DoneStats {
    pub prompt_tokens: usize,
    pub cached_tokens: Option<u64>,
    pub completion_tokens: usize,
    pub prefill_ms: Option<f64>,
    pub decode_ms: f64,
    pub ttft_ms: Option<f64>,
    pub finish_reason: String,
    pub spec_mode: String,
}

impl Exl3DoneStats {
    /// Normalize backend-specific stop reasons into standard OpenAI values.
    pub fn normalized_finish_reason(&self) -> &'static str {
        match self.finish_reason.trim().to_ascii_lowercase().as_str() {
            "length" | "max_tokens" | "truncate" | "truncated" => "length",
            "tool_calls" | "tool_use" => "tool_calls",
            "cancel" | "cancelled" | "aborted" => "cancelled",
            _ => "stop",
        }
    }

    pub fn is_truncated(&self) -> bool {
        self.normalized_finish_reason() == "length"
    }
}

/// Compute a safe thinking token budget that reserves at least 25% of `max_tokens`
/// (and at least 128 tokens when `max_tokens >= 512`) for the final visible answer,
/// preventing reasoning from filling `max_tokens` and returning an empty answer.
pub fn compute_thinking_budget(
    max_tokens: u32,
    enable_thinking: bool,
    reasoning_effort: &str,
) -> u32 {
    if !enable_thinking || max_tokens <= 1 {
        return 0;
    }
    let ratio = match reasoning_effort.trim().to_ascii_lowercase().as_str() {
        "off" | "none" | "disabled" | "false" | "0" => return 0,
        "low" => 0.35,
        "medium" => 0.55,
        "xhigh" => 0.80,
        _ => 0.70,
    };
    let min_answer = if max_tokens >= 512 { 128 } else { (max_tokens / 4).max(1) };
    let cap = max_tokens.saturating_sub(min_answer);
    ((max_tokens as f64 * ratio).floor() as u32).min(cap)
}

/// Validate that `prompt_tokens + max_tokens` fits within `max_ctx` without silent truncation.
pub fn check_context_budget(prompt_tokens: usize, max_tokens: u32, max_ctx: u32) -> Result<()> {
    anyhow::ensure!(prompt_tokens > 0, "请求输入词元数为 0，无法启动推理");
    anyhow::ensure!(max_tokens > 0, "输出上限 max_tokens 必须大于 0");
    let needed = prompt_tokens.saturating_add(max_tokens as usize);
    anyhow::ensure!(
        needed <= max_ctx as usize,
        "输入与输出预算超出当前上下文窗口上限：输入 {prompt_tokens} + 输出预留 {max_tokens} = {needed} > 窗口上限 {max_ctx}（禁止静默截断输入，请缩短对话或调高上下文档位）"
    );
    Ok(())
}

#[derive(Debug, Default)]
struct Exl3StreamState {
    emitted: usize,
    last_prompt_total: Option<u64>,
    last_cached_tokens: Option<u64>,
    last_prefill_ms: Option<f64>,
    first_token_at: Option<Instant>,
}

enum Exl3Step {
    Continue,
    Cancelled,
    Done(Exl3DoneStats),
}

fn stamp_stderr_line(line: &str) -> String {
    let ts = chrono::Local::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, false);
    format!("[{ts}] {line}")
}

fn parse_exl3_event_line<F>(
    trimmed: &str,
    prompt_len: usize,
    t0: Instant,
    spec_mode: &str,
    state: &mut Exl3StreamState,
    cancel: Option<&AtomicBool>,
    on_event: &mut F,
) -> Result<Exl3Step>
where
    F: FnMut(Exl3StreamEvent) -> bool,
{
    let v: Value = serde_json::from_str(trimmed)
        .with_context(|| format!("EXL3 输出 JSON 解析失败: {trimmed}"))?;
    let event = v.get("event").and_then(Value::as_str).unwrap_or("");
    let is_cancelled = |c: Option<&AtomicBool>| c.is_some_and(|f| f.load(Ordering::Acquire));

    match event {
        "prefill_start" => {
            let prompt_total = v
                .get("prompt_total")
                .or_else(|| v.get("prompt_tokens"))
                .or_else(|| v.get("total"))
                .and_then(Value::as_u64)
                .unwrap_or(prompt_len as u64);
            let cached_tokens = v.get("cached_tokens").and_then(Value::as_u64);
            state.last_prompt_total = Some(prompt_total);
            if cached_tokens.is_some() {
                state.last_cached_tokens = cached_tokens;
            }
            if is_cancelled(cancel)
                || !on_event(Exl3StreamEvent::PrefillStart {
                    prompt_total,
                    cached_tokens,
                })
            {
                return Ok(Exl3Step::Cancelled);
            }
            Ok(Exl3Step::Continue)
        }
        "prefill_progress" => {
            let prompt_total = v
                .get("prompt_total")
                .or_else(|| v.get("prompt_tokens"))
                .or_else(|| v.get("total"))
                .and_then(Value::as_u64)
                .unwrap_or_else(|| state.last_prompt_total.unwrap_or(prompt_len as u64));
            let cached_tokens = v
                .get("cached_tokens")
                .and_then(Value::as_u64)
                .or(state.last_cached_tokens);
            let prompt_done = v
                .get("prompt_done")
                .or_else(|| v.get("done"))
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let prefill_tokens_done = v
                .get("prefill_tokens_done")
                .and_then(Value::as_u64)
                .or_else(|| cached_tokens.map(|c| prompt_done.saturating_sub(c)))
                .unwrap_or(0);
            let prefill_seconds = v
                .get("prefill_seconds")
                .and_then(Value::as_f64)
                .filter(|s| s.is_finite() && *s > 0.0);
            state.last_prompt_total = Some(prompt_total);
            if cached_tokens.is_some() {
                state.last_cached_tokens = cached_tokens;
            }
            if let Some(s) = prefill_seconds {
                state.last_prefill_ms = Some(s * 1000.0);
            }
            if is_cancelled(cancel)
                || !on_event(Exl3StreamEvent::PrefillProgress {
                    prompt_done,
                    prompt_total,
                    prefill_tokens_done,
                    prefill_seconds,
                    cached_tokens,
                })
            {
                return Ok(Exl3Step::Cancelled);
            }
            Ok(Exl3Step::Continue)
        }
        "prefill_done" => {
            let prompt_total = v
                .get("prompt_total")
                .or_else(|| v.get("prompt_tokens"))
                .or_else(|| v.get("total"))
                .and_then(Value::as_u64)
                .unwrap_or_else(|| state.last_prompt_total.unwrap_or(prompt_len as u64));
            let cached_tokens = v
                .get("cached_tokens")
                .and_then(Value::as_u64)
                .or(state.last_cached_tokens);
            let prefill_tokens_done = v
                .get("prefill_tokens_done")
                .and_then(Value::as_u64)
                .or_else(|| cached_tokens.map(|c| prompt_total.saturating_sub(c)));
            let prefill_seconds = v
                .get("prefill_seconds")
                .and_then(Value::as_f64)
                .filter(|s| s.is_finite() && *s > 0.0);
            state.last_prompt_total = Some(prompt_total);
            if cached_tokens.is_some() {
                state.last_cached_tokens = cached_tokens;
            }
            if let Some(s) = prefill_seconds {
                state.last_prefill_ms = Some(s * 1000.0);
            }
            if is_cancelled(cancel)
                || !on_event(Exl3StreamEvent::PrefillDone {
                    prompt_total,
                    prefill_tokens_done,
                    prefill_seconds,
                    cached_tokens,
                })
            {
                return Ok(Exl3Step::Cancelled);
            }
            Ok(Exl3Step::Continue)
        }
        "prefill" => {
            let total = v
                .get("total")
                .or_else(|| v.get("prompt_total"))
                .and_then(Value::as_u64)
                .unwrap_or(prompt_len as u64);
            let cached = v
                .get("cached")
                .or_else(|| v.get("cached_tokens"))
                .and_then(Value::as_u64);
            state.last_prompt_total = Some(total);
            if cached.is_some() {
                state.last_cached_tokens = cached;
            }
            if is_cancelled(cancel) || !on_event(Exl3StreamEvent::Prefill { total, cached }) {
                return Ok(Exl3Step::Cancelled);
            }
            Ok(Exl3Step::Continue)
        }
        "token" => {
            if let Some(tid) = v.get("id").and_then(Value::as_i64) {
                state.first_token_at.get_or_insert_with(Instant::now);
                state.emitted += 1;
                if is_cancelled(cancel)
                    || !on_event(Exl3StreamEvent::Token {
                        token_id: tid as i32,
                    })
                {
                    return Ok(Exl3Step::Cancelled);
                }
            }
            Ok(Exl3Step::Continue)
        }
        "done" => {
            let prompt_tokens = v
                .get("prompt_tokens")
                .and_then(Value::as_u64)
                .map(|x| x as usize)
                .unwrap_or_else(|| {
                    state
                        .last_prompt_total
                        .map(|x| x as usize)
                        .unwrap_or(prompt_len)
                });
            let cached_tokens = v
                .get("cached_tokens")
                .and_then(Value::as_u64)
                .or(state.last_cached_tokens);
            let completion_tokens = v
                .get("completion_tokens")
                .and_then(Value::as_u64)
                .map(|x| x as usize)
                .unwrap_or(state.emitted);
            let prefill_ms = v
                .get("prefill_seconds")
                .and_then(Value::as_f64)
                .filter(|s| s.is_finite() && *s >= 0.0)
                .map(|s| s * 1000.0)
                .or(state.last_prefill_ms);
            let decode_ms = v
                .get("decode_seconds")
                .and_then(Value::as_f64)
                .filter(|s| s.is_finite() && *s >= 0.0)
                .map(|s| s * 1000.0)
                .unwrap_or_else(|| t0.elapsed().as_secs_f64() * 1000.0);
            let ttft_ms = state
                .first_token_at
                .map(|ft| ft.duration_since(t0).as_secs_f64() * 1000.0);
            let finish_reason = match v
                .get("finish_reason")
                .and_then(Value::as_str)
                .unwrap_or("stop")
                .trim()
                .to_ascii_lowercase()
                .as_str()
            {
                "length" | "max_tokens" | "truncate" | "truncated" => "length",
                "tool_calls" | "tool_use" => "tool_calls",
                "cancel" | "cancelled" | "aborted" => "cancelled",
                _ => "stop",
            }
            .to_owned();
            Ok(Exl3Step::Done(Exl3DoneStats {
                prompt_tokens,
                cached_tokens,
                completion_tokens,
                prefill_ms,
                decode_ms,
                ttft_ms,
                finish_reason,
                spec_mode: spec_mode.to_owned(),
            }))
        }
        "error" => {
            let msg = v
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("EXL3 request error");
            bail!("EXL3 推理报错: {msg}");
        }
        _ => Ok(Exl3Step::Continue),
    }
}

struct Exl3Pipe {
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

pub struct CrucibleExl3Worker {
    pub exe: PathBuf,
    pub model: PathBuf,
    pub max_ctx: u32,
    pub prefill_chunk: u32,
    pub draft_mode: String,
    pub spec_decode: bool,
    pub prompt_lookup: bool,
    pub cache_mib: u32,
    pub repo_root: PathBuf,
    pub stderr_tail: Arc<Mutex<VecDeque<String>>>,
    proc: Mutex<Option<Child>>,
    pipe: Mutex<Option<Exl3Pipe>>,
    _job: Mutex<Option<JobGuard>>,
    stopped: Mutex<Option<std::result::Result<(), String>>>,
    stderr_thread: Mutex<Option<JoinHandle<()>>>,
}

pub fn validate_exl3_model_dir(dir: &std::path::Path) -> Result<()> {
    anyhow::ensure!(
        dir.is_dir(),
        "EXL3 模型路径必须是目录: {}",
        dir.display()
    );
    let cfg_path = dir.join("config.json");
    anyhow::ensure!(
        cfg_path.is_file(),
        "EXL3 模型目录缺少 config.json，拒绝将普通目录误识别为 EXL3: {}",
        dir.display()
    );
    let raw = std::fs::read_to_string(&cfg_path)
        .with_context(|| format!("无法读取 EXL3 config.json: {}", cfg_path.display()))?;
    let val: Value = serde_json::from_str(raw.trim_start_matches('\u{feff}'))
        .with_context(|| format!("EXL3 config.json 不是有效 JSON: {}", cfg_path.display()))?;
    let quant_method = val
        .get("quantization_config")
        .and_then(|q| q.get("quant_method"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let is_exl3_quant = quant_method.eq_ignore_ascii_case("exl3");
    let has_exl3_marker = dir.join("exl3.json").is_file()
        || dir.join("exl3_config.json").is_file()
        || std::fs::read_dir(dir).ok().is_some_and(|it| {
            it.flatten().any(|e| {
                let n = e.file_name().to_string_lossy().to_ascii_lowercase();
                n.ends_with(".exl3") || n.contains("exl3") && n.ends_with(".json")
            })
        });
    anyhow::ensure!(
        is_exl3_quant || has_exl3_marker,
        "目录不包含 EXL3 量化标记（可能为普通 safetensors），拒绝用 EXL3 引擎加载: {}",
        dir.display()
    );
    Ok(())
}

impl CrucibleExl3Worker {
    pub fn new(cfg: Exl3WorkerConfig) -> Self {
        let prefill_chunk = if cfg.prefill_chunk == 0 {
            0 // Omit `--prefill` so Crucible uses `kServePrefillAuto = -1` (16384+3584, #281).
        } else {
            cfg.prefill_chunk.clamp(512, 4096) // `kServeMaxPrefillRows = 4096` (#281).
        };
        Self {
            exe: cfg.exe,
            model: cfg.model_dir,
            max_ctx: cfg.max_ctx.clamp(4096, 1_048_576),
            prefill_chunk,
            draft_mode: cfg.draft_mode,
            spec_decode: cfg.spec_decode,
            prompt_lookup: cfg.prompt_lookup,
            cache_mib: cfg.cache_mib.clamp(0, 32768),
            repo_root: cfg.repo_root,
            stderr_tail: Arc::new(Mutex::new(VecDeque::with_capacity(120))),
            proc: Mutex::new(None),
            pipe: Mutex::new(None),
            _job: Mutex::new(None),
            stopped: Mutex::new(None),
            stderr_thread: Mutex::new(None),
        }
    }

    pub fn effective_spec(&self) -> i32 {
        if !self.spec_decode {
            return 0;
        }
        match self.draft_mode.trim().to_ascii_lowercase().as_str() {
            "off" | "0" => 0,
            "1" => 1,
            "2" => 2,
            "3" => 3,
            "4" => 4,
            "5" => 5,
            "6" => 6,
            "7" => 7,
            _ => 7,
        }
    }

    pub fn effective_lookup(&self) -> i32 {
        if self.effective_spec() > 0 && self.prompt_lookup {
            self.effective_spec()
        } else {
            0
        }
    }

    pub fn effective_spec_mode(&self) -> String {
        let s = self.effective_spec();
        if s > 0 {
            let l = self.effective_lookup();
            if l > 0 {
                format!("exl3_mtp{s}_lookup{l}")
            } else {
                format!("exl3_mtp{s}")
            }
        } else {
            "exl3_serial".into()
        }
    }

    pub fn effective_kv_quant(&self) -> Option<&'static str> {
        (self.max_ctx >= 131_072).then_some("q8-q4_1")
    }

    pub fn effective_ple_host(&self) -> bool {
        self.max_ctx >= 262_144
    }

    pub fn effective_rope_mode(&self) -> Option<&'static str> {
        (self.max_ctx > 262_144).then_some("auto:4")
    }

    pub fn effective_launch_summary(&self) -> Value {
        json!({
            "prefill_chunk": self.prefill_chunk,
            "spec_depth": self.effective_spec(),
            "lookup_depth": self.effective_lookup(),
            "spec_mode": self.effective_spec_mode(),
            "cache_mib": self.cache_mib,
            "kv_quant": self.effective_kv_quant(),
            "ple_host": self.effective_ple_host(),
            "rope_mode": self.effective_rope_mode(),
            "hip_visible_devices": "0",
        })
    }

    pub fn alive(&self) -> bool {
        let mut g = self.proc.lock();
        if let Some(ch) = g.as_mut() {
            matches!(ch.try_wait(), Ok(None))
        } else {
            false
        }
    }

    pub fn stderr_snapshot(&self, n: usize) -> Vec<String> {
        let tail = self.stderr_tail.lock();
        let skip = tail.len().saturating_sub(n);
        tail.iter().skip(skip).cloned().collect()
    }

    /// Stop owned child/Job WITHOUT blocking on `self.pipe.lock()`.
    /// This prevents deadlocks if `generate_ids_blocking()` is currently blocked in `read_line()`,
    /// and unblocks the reader immediately via process termination / EOF.
    pub fn stop_checked(&self) -> Result<()> {
        if let Some(prev) = self.stopped.lock().as_ref() {
            return match prev {
                Ok(()) => Ok(()),
                Err(msg) => Err(anyhow::Error::new(CleanupUnverified(msg.clone()))),
            };
        }
        // Best-effort EOF signal without ever blocking on a thread holding pipe.lock().
        if let Some(mut pipe) = self.pipe.try_lock() {
            let _ = pipe.take();
        }
        let child = self.proc.lock().take();
        let job = self._job.lock().take();
        let res = stop_owned(child, job)
            .map_err(|e| anyhow::Error::new(CleanupUnverified(e.to_string())));
        if let Some(handle) = self.stderr_thread.lock().take() {
            let _ = handle.join();
        }
        if let Some(mut pipe) = self.pipe.try_lock() {
            let _ = pipe.take();
        }
        *self.stopped.lock() = Some(res.as_ref().map(|_| ()).map_err(|e| e.to_string()));
        res
    }

    pub fn start_cancellable(
        &mut self,
        startup_timeout: Duration,
        abort: Option<&AtomicBool>,
    ) -> Result<()> {
        anyhow::ensure!(
            self.exe.is_file(),
            "未找到 EXL3 原生引擎可执行文件: {}",
            self.exe.display()
        );
        validate_exl3_model_dir(&self.model)?;

        let mut cmd = Command::new(&self.exe);
        cmd.arg("serve")
            .arg(&self.model)
            .arg("--ctx")
            .arg(self.max_ctx.to_string())
            .arg("--spec")
            .arg(self.effective_spec().to_string())
            .arg("--conversation-cache-mib")
            .arg(self.cache_mib.to_string());
        if self.prefill_chunk > 0 {
            cmd.arg("--prefill").arg(self.prefill_chunk.to_string());
        }
        if self.cache_mib > 0 {
            cmd.arg("--session-replay").arg("1");
        }
        // Per #249 (serve.h:225 / sequence_state.h:94), serial `serve` leaves `mtp_rows_ = 0`
        // so `--mtp-prefix 32768` saves 0 bytes while dragging brand-new chat prefix reuse
        // back from 81,920 (97.8%) to 49,152. Always pass `--mtp-prefix 0` in serial serve.
        cmd.arg("--mtp-prefix").arg("0");
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        if let Some(parent) = self.exe.parent() {
            cmd.current_dir(parent);
        }

        // Child-only PATH with exe dir + parent dir (deduplicated engines\ HIP DLLs) + HIP runtime dirs
        let mut path_parts: Vec<String> = Vec::new();
        if let Some(parent) = self.exe.parent() {
            path_parts.push(parent.to_string_lossy().into_owned());
            if let Some(grandparent) = parent.parent() {
                path_parts.push(grandparent.to_string_lossy().into_owned());
            }
        }
        for d in discover_hip_runtime_dirs(&self.repo_root) {
            path_parts.push(d.to_string_lossy().into_owned());
        }
        if let Ok(cur_path) = std::env::var("PATH") {
            path_parts.push(cur_path);
        }
        cmd.env("PATH", path_parts.join(";"));

        // Verified Windows WDDM + HIP child-only environment + Baseline-A/B verified positives
        cmd.env("HIP_VISIBLE_DEVICES", "0")
            .env("HSA_USERPTR_FOR_PAGED_MEM", "0")
            .env("HSA_USE_SVM", "0")
            .env("GPU_PINNED_MIN_XFER_SIZE", "65536")
            .env("CRUCIBLE_WARMUP", "0")
            .env("CRUCIBLE_LOOKAHEAD", "0")
            .env("CRUCIBLE_LIN_IN_OPT", "1")
            .env("CRUCIBLE_PERSISTENT_DECODE", "1")
            .env("CRUCIBLE_FUSE_SWIGLU_MR", "1");

        if let Some(kvq) = self.effective_kv_quant() {
            cmd.env("CRUCIBLE_QSA_KV_QUANT", kvq);
        }
        if self.effective_ple_host() {
            cmd.env("CRUCIBLE_PLE_HOST", "1");
        }
        if let Some(rope) = self.effective_rope_mode() {
            cmd.env("CRUCIBLE_ROPE_MODE", rope);
        }

        let (mut child, job) = spawn_owned(&mut cmd)
            .with_context(|| format!("启动 EXL3 引擎失败: {}", self.exe.display()))?;

        let stdin = child.stdin.take().context("无法获取 EXL3 stdin 管道")?;
        let stdout = child.stdout.take().context("无法获取 EXL3 stdout 管道")?;
        let stderr = child.stderr.take().context("无法获取 EXL3 stderr 管道")?;

        let tail_ref = self.stderr_tail.clone();
        *self.stderr_thread.lock() = Some(std::thread::spawn(move || {
            let reader = BufReader::new(stderr);
            for line in reader.lines().map_while(|r| r.ok()) {
                let stamped = stamp_stderr_line(&line);
                let mut q = tail_ref.lock();
                if q.len() >= 120 {
                    q.pop_front();
                }
                q.push_back(stamped);
            }
        }));

        *self.proc.lock() = Some(child);
        *self._job.lock() = Some(job);

        // Wait for `{"event":"ready",...}` line on stdout
        let (tx_ready, rx_ready) = std::sync::mpsc::channel::<Result<BufReader<ChildStdout>>>();
        let ready_thread = std::thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            let mut line = String::new();
            loop {
                line.clear();
                match reader.read_line(&mut line) {
                    Ok(0) => {
                        let _ = tx_ready.send(Err(anyhow::anyhow!("EXL3 引擎启动阶段意外退出（EOF）")));
                        return;
                    }
                    Ok(_) => {
                        let trimmed = line.trim();
                        if trimmed.is_empty() {
                            continue;
                        }
                        if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
                            if v.get("event").and_then(Value::as_str) == Some("ready") {
                                let _ = tx_ready.send(Ok(reader));
                                return;
                            }
                            if v.get("event").and_then(Value::as_str) == Some("error") {
                                let msg = v
                                    .get("error")
                                    .and_then(Value::as_str)
                                    .unwrap_or("unknown EXL3 startup error");
                                let _ = tx_ready.send(Err(anyhow::anyhow!("EXL3 启动报错: {msg}")));
                                return;
                            }
                        }
                    }
                    Err(e) => {
                        let _ = tx_ready.send(Err(anyhow::anyhow!("读取 EXL3 stdout 失败: {e}")));
                        return;
                    }
                }
            }
        });

        let deadline = Instant::now() + startup_timeout;
        let ready_reader = loop {
            if abort.is_some_and(|a| a.load(Ordering::Acquire)) {
                let _ = self.stop_checked();
                let _ = ready_thread.join();
                bail!("EXL3 启动已取消");
            }
            match rx_ready.recv_timeout(Duration::from_millis(150)) {
                Ok(Ok(reader)) => {
                    let _ = ready_thread.join();
                    break reader;
                }
                Ok(Err(e)) => {
                    let tail = self.stderr_snapshot(12).join(" | ");
                    let _ = self.stop_checked();
                    let _ = ready_thread.join();
                    bail!("{e} (stderr: {tail})");
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    let tail = self.stderr_snapshot(12).join(" | ");
                    let _ = self.stop_checked();
                    let _ = ready_thread.join();
                    bail!("EXL3 引擎启动通道断开 (stderr: {tail})");
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    if Instant::now() >= deadline {
                        let tail = self.stderr_snapshot(12).join(" | ");
                        let _ = self.stop_checked();
                        let _ = ready_thread.join();
                        bail!("EXL3 引擎启动超时 (stderr: {tail})");
                    }
                }
            }
        };

        *self.pipe.lock() = Some(Exl3Pipe {
            stdin,
            stdout: ready_reader,
        });
        Ok(())
    }

    /// Serialize an EXL3 `serve` JSON request line directly into a pre-sized `String`
    /// without building a `serde_json::Value::Array` DOM of 84K–1M heap-allocated numbers.
    pub fn format_request_line(
        &self,
        prompt_ids: &[i32],
        max_tokens: u32,
        sampling: &Exl3SamplingParams,
    ) -> Result<String> {
        use std::fmt::Write as _;

        // Typical token ID is 1–6 digits plus comma (~7 bytes/id).
        let cap = prompt_ids.len().saturating_mul(7).saturating_add(384);
        let mut line = String::with_capacity(cap);
        line.push_str(r#"{"ids":["#);
        for (i, &id) in prompt_ids.iter().enumerate() {
            if i > 0 {
                line.push(',');
            }
            write!(line, "{id}")?;
        }
        let default_stops: [i32; 2] = [248046, 248044];
        let stop_slice: &[i32] = if sampling.stop_ids.is_empty() {
            &default_stops
        } else {
            &sampling.stop_ids
        };
        write!(
            line,
            r#"],"max_tokens":{},"temperature":{},"top_p":{},"top_k":{},"min_p":{},"seed":{},"spec":{},"lookup":{},"stop_ids":["#,
            max_tokens.max(1),
            sampling.temperature.clamp(0.0, 2.0),
            sampling.top_p.clamp(0.01, 1.0),
            sampling.top_k.max(0),
            sampling.min_p.clamp(0.0, 1.0),
            sampling.seed,
            self.effective_spec(),
            self.effective_lookup(),
        )?;
        for (i, &id) in stop_slice.iter().enumerate() {
            if i > 0 {
                line.push(',');
            }
            write!(line, "{id}")?;
        }
        line.push(']');

        if (sampling.repetition_penalty - 1.0).abs() > 1e-4 {
            write!(line, r#","repetition_penalty":{}"#, sampling.repetition_penalty)?;
        }
        if sampling.presence_penalty.abs() > 1e-4 {
            write!(line, r#","presence_penalty":{}"#, sampling.presence_penalty)?;
        }
        if sampling.frequency_penalty.abs() > 1e-4 {
            write!(line, r#","frequency_penalty":{}"#, sampling.frequency_penalty)?;
        }
        let effective_cache_prefix = if sampling.cache_prefix_tokens > 0 && sampling.cache_prefix_tokens < prompt_ids.len() {
            sampling.cache_prefix_tokens
        } else if sampling.shared_prefix_tokens > 0 && sampling.shared_prefix_tokens < prompt_ids.len() {
            // Serial serve.h only reads `cache_prefix_tokens` (ignores `shared_prefix_tokens`).
            sampling.shared_prefix_tokens
        } else {
            0
        };
        if effective_cache_prefix > 0 {
            write!(line, r#","cache_prefix_tokens":{}"#, effective_cache_prefix)?;
        }
        if sampling.shared_prefix_tokens > 0 && sampling.shared_prefix_tokens < prompt_ids.len() {
            write!(line, r#","shared_prefix_tokens":{}"#, sampling.shared_prefix_tokens)?;
        }
        line.push('}');
        Ok(line)
    }

    pub fn generate_ids_blocking<F>(
        &self,
        prompt_ids: &[i32],
        max_tokens: u32,
        sampling: &Exl3SamplingParams,
        cancel: Option<&AtomicBool>,
        mut on_event: F,
    ) -> Result<Exl3DoneStats>
    where
        F: FnMut(Exl3StreamEvent) -> bool,
    {
        let effective_max_tokens = max_tokens.max(1);
        check_context_budget(prompt_ids.len(), effective_max_tokens, self.max_ctx)?;

        let mut pipe_guard = self.pipe.lock();
        let pipe = pipe_guard
            .as_mut()
            .context("EXL3 引擎未就绪或管道已关闭")?;

        let line = self.format_request_line(prompt_ids, effective_max_tokens, sampling)?;
        pipe.stdin.write_all(line.as_bytes())?;
        pipe.stdin.write_all(b"\n")?;
        pipe.stdin.flush()?;

        let mut buf = String::new();
        let mut state = Exl3StreamState::default();
        let spec_mode = self.effective_spec_mode();
        let t0 = Instant::now();

        loop {
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                // `crucible serve` has no verified in-band cancel verb; terminate
                // the owned Job immediately so cancelled tokens cannot bleed into
                // the next request or waste GPU compute.
                drop(pipe_guard);
                self.stop_checked()?;
                bail!("EXL3 请求已取消（已安全回收 worker）");
            }
            buf.clear();
            let n = pipe.stdout.read_line(&mut buf)?;
            if n == 0 {
                bail!("EXL3 引擎推理期间意外退出");
            }
            let trimmed = buf.trim();
            if trimmed.is_empty() {
                continue;
            }
            match parse_exl3_event_line(
                trimmed,
                prompt_ids.len(),
                t0,
                &spec_mode,
                &mut state,
                cancel,
                &mut on_event,
            )? {
                Exl3Step::Continue => {}
                Exl3Step::Cancelled => {
                    drop(pipe_guard);
                    self.stop_checked()?;
                    bail!("EXL3 请求已取消（已安全回收 worker）");
                }
                Exl3Step::Done(done) => return Ok(done),
            }
        }
    }
}

impl Drop for CrucibleExl3Worker {
    fn drop(&mut self) {
        let _ = self.stop_checked();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_cfg(max_ctx: u32, prefill_chunk: u32, draft_mode: &str, spec: bool, lookup: bool, cache_mib: u32) -> Exl3WorkerConfig {
        Exl3WorkerConfig {
            exe: PathBuf::from("crucible-qwen4.exe"),
            model_dir: PathBuf::from("model"),
            repo_root: PathBuf::from("."),
            max_ctx,
            prefill_chunk,
            draft_mode: draft_mode.into(),
            spec_decode: spec,
            prompt_lookup: lookup,
            cache_mib,
        }
    }

    #[test]
    fn effective_params_honor_profile_and_report_env_flags() {
        let w = CrucibleExl3Worker::new(mk_cfg(393_216, 8192, "4", true, true, 0));
        assert_eq!(w.prefill_chunk, 4096); // clamped to kServeMaxPrefillRows=4096 (#281)
        assert_eq!(w.effective_spec(), 4);
        assert_eq!(w.effective_lookup(), 4);
        assert_eq!(w.effective_spec_mode(), "exl3_mtp4_lookup4");
        assert_eq!(w.effective_kv_quant(), Some("q8-q4_1"));
        assert!(w.effective_ple_host());
        assert_eq!(w.effective_rope_mode(), Some("auto:4"));
        assert_eq!(w.cache_mib, 0);

        let w_off = CrucibleExl3Worker::new(mk_cfg(32_768, 0, "auto", false, true, 2048));
        assert_eq!(w_off.prefill_chunk, 0);
        assert_eq!(w_off.effective_spec(), 0);
        assert_eq!(w_off.effective_lookup(), 0);
        assert_eq!(w_off.effective_spec_mode(), "exl3_serial");
        assert_eq!(w_off.effective_kv_quant(), None);
        assert!(!w_off.effective_ple_host());
        assert_eq!(w_off.effective_rope_mode(), None);
        assert_eq!(w_off.cache_mib, 2048);
    }

    #[test]
    fn stop_checked_does_not_deadlock_while_pipe_is_locked() {
        let w = Arc::new(CrucibleExl3Worker::new(mk_cfg(32_768, 4096, "auto", true, true, 512)));
        let _guard = w.pipe.lock();
        let w2 = w.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(w2.stop_checked().is_ok());
        });
        assert_eq!(rx.recv_timeout(Duration::from_secs(2)).unwrap(), true);
    }

    #[test]
    fn validate_exl3_dir_rejects_plain_safetensors_and_accepts_exl3() {
        let dir = std::env::temp_dir().join(format!("maxnova-exl3-val-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(validate_exl3_model_dir(&dir).is_err());

        std::fs::write(dir.join("config.json"), r#"{"architectures":["Qwen3ForCausalLM"]}"#).unwrap();
        std::fs::write(dir.join("model.safetensors"), b"fake").unwrap();
        assert!(validate_exl3_model_dir(&dir).is_err(), "plain safetensors must be rejected");

        std::fs::write(
            dir.join("config.json"),
            r#"{"architectures":["Qwen3ForCausalLM"],"quantization_config":{"quant_method":"exl3"}}"#,
        )
        .unwrap();
        assert!(validate_exl3_model_dir(&dir).is_ok());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn format_request_line_streams_ids_and_guards_prefix_cache_bounds() {
        let w = CrucibleExl3Worker::new(mk_cfg(131_072, 4096, "auto", true, true, 512));
        let ids: Vec<i32> = (10..20).collect();

        // Valid prefix cuts (< prompt_ids.len()) are forwarded.
        let s = Exl3SamplingParams {
            repetition_penalty: 1.05,
            cache_prefix_tokens: 6,
            shared_prefix_tokens: 4,
            ..Default::default()
        };
        let line = w.format_request_line(&ids, 128, &s).unwrap();
        let v: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(v["ids"].as_array().unwrap().len(), 10);
        assert_eq!(v["stop_ids"], json!([248046, 248044]));
        assert_eq!(v["cache_prefix_tokens"], 6);
        assert_eq!(v["shared_prefix_tokens"], 4);
        assert_eq!(v["repetition_penalty"], 1.05);
        assert!(v.get("presence_penalty").is_none());
        assert!(v.get("frequency_penalty").is_none());

        // Zero or out-of-range (>= prompt_ids.len()) prefix cuts are omitted.
        let s_bad = Exl3SamplingParams {
            cache_prefix_tokens: 10,
            shared_prefix_tokens: 999,
            stop_ids: vec![42],
            ..Default::default()
        };
        let line2 = w.format_request_line(&ids, 0, &s_bad).unwrap();
        let v2: Value = serde_json::from_str(&line2).unwrap();
        assert_eq!(v2["max_tokens"], 1);
        assert_eq!(v2["stop_ids"], json!([42]));
        assert!(v2.get("cache_prefix_tokens").is_none());
        assert!(v2.get("shared_prefix_tokens").is_none());
    }

    #[test]
    fn parse_exl3_events_preserves_none_for_legacy_engine() {
        let mut state = Exl3StreamState::default();
        let mut events = Vec::new();
        let t0 = Instant::now();
        let step1 = parse_exl3_event_line(
            r#"{"event":"token","id":101}"#,
            256,
            t0,
            "exl3_mtp7",
            &mut state,
            None,
            &mut |ev| {
                events.push(ev);
                true
            },
        )
        .unwrap();
        assert!(matches!(step1, Exl3Step::Continue));
        let step2 = parse_exl3_event_line(
            r#"{"event":"done","prompt_tokens":256,"completion_tokens":1,"decode_seconds":0.2,"finish_reason":"stop"}"#,
            256,
            t0,
            "exl3_mtp7",
            &mut state,
            None,
            &mut |ev| {
                events.push(ev);
                true
            },
        )
        .unwrap();
        let Exl3Step::Done(done) = step2 else {
            panic!("expected done");
        };
        assert_eq!(done.cached_tokens, None);
        assert_eq!(done.prefill_ms, None);
        assert!(done.ttft_ms.is_some());
        assert_eq!(done.prompt_tokens, 256);
        assert_eq!(done.completion_tokens, 1);
        assert_eq!(events.len(), 1);
        assert!(matches!(events[0], Exl3StreamEvent::Token { token_id: 101 }));
    }

    #[test]
    fn parse_exl3_events_streams_prefill_and_reconciles_done() {
        let mut state = Exl3StreamState::default();
        let mut events = Vec::new();
        let t0 = Instant::now();
        for line in [
            r#"{"event":"prefill_start","prompt_total":1000,"cached_tokens":800}"#,
            r#"{"event":"prefill_progress","prompt_done":900,"prompt_total":1000,"prefill_tokens_done":100,"prefill_seconds":0.5,"cached_tokens":800}"#,
            r#"{"event":"prefill_done","prompt_total":1000,"prefill_tokens_done":200,"prefill_seconds":1.0,"cached_tokens":800}"#,
            r#"{"event":"token","id":77}"#,
        ] {
            let step = parse_exl3_event_line(line, 1000, t0, "exl3_mtp7", &mut state, None, &mut |ev| {
                events.push(ev);
                true
            })
            .unwrap();
            assert!(matches!(step, Exl3Step::Continue));
        }
        // Even if done omits cached_tokens / prefill_seconds, it stays consistent with live events.
        let step = parse_exl3_event_line(
            r#"{"event":"done","prompt_tokens":1000,"completion_tokens":1,"decode_seconds":0.05,"finish_reason":"stop"}"#,
            1000,
            t0,
            "exl3_mtp7",
            &mut state,
            None,
            &mut |ev| {
                events.push(ev);
                true
            },
        )
        .unwrap();
        let Exl3Step::Done(done) = step else {
            panic!("expected done");
        };
        assert_eq!(done.cached_tokens, Some(800));
        assert_eq!(done.prefill_ms, Some(1000.0));
        assert!(done.ttft_ms.is_some());
        assert_eq!(events.len(), 4);
        assert!(matches!(
            events[0],
            Exl3StreamEvent::PrefillStart {
                prompt_total: 1000,
                cached_tokens: Some(800)
            }
        ));
        assert!(matches!(
            events[1],
            Exl3StreamEvent::PrefillProgress {
                prompt_done: 900,
                prompt_total: 1000,
                prefill_tokens_done: 100,
                prefill_seconds: Some(0.5),
                cached_tokens: Some(800)
            }
        ));
        assert!(matches!(
            events[2],
            Exl3StreamEvent::PrefillDone {
                prompt_total: 1000,
                prefill_tokens_done: Some(200),
                prefill_seconds: Some(1.0),
                cached_tokens: Some(800)
            }
        ));
    }

    #[test]
    fn parse_exl3_events_cancels_on_prefill_progress_callback_false() {
        let mut state = Exl3StreamState::default();
        let t0 = Instant::now();
        let step = parse_exl3_event_line(
            r#"{"event":"prefill_progress","prompt_done":512,"prompt_total":4096,"prefill_tokens_done":512,"prefill_seconds":0.25}"#,
            4096,
            t0,
            "exl3_mtp7",
            &mut state,
            None,
            &mut |_| false,
        )
        .unwrap();
        assert!(matches!(step, Exl3Step::Cancelled));
    }

    #[test]
    fn stderr_stamp_uses_rfc3339_millis_with_date() {
        let stamped = stamp_stderr_line("hello");
        assert!(stamped.starts_with('['));
        assert!(stamped.contains('T'));
        assert!(stamped.ends_with("] hello"));
    }

    #[test]
    fn thinking_budget_and_context_check_preserve_answer_room() {
        assert_eq!(compute_thinking_budget(4096, false, "high"), 0);
        assert_eq!(compute_thinking_budget(4096, true, "off"), 0);
        let b_low = compute_thinking_budget(4096, true, "low");
        let b_high = compute_thinking_budget(4096, true, "high");
        assert!(b_low > 0 && b_low < b_high && b_high <= 4096 - 128);
        let b_small = compute_thinking_budget(512, true, "xhigh");
        assert!(b_small <= 512 - 128);

        assert!(check_context_budget(100, 200, 1024).is_ok());
        let err = check_context_budget(900, 200, 1024).unwrap_err().to_string();
        assert!(err.contains("禁止静默截断"));
        assert!(err.contains("1024"));
        assert!(check_context_budget(0, 128, 1024).is_err());
    }

    #[test]
    fn exl3_done_normalizes_finish_reason() {
        let mut s = Exl3StreamState::default();
        let mut ev = Vec::new();
        let step = parse_exl3_event_line(
            r#"{"event":"done","prompt_tokens":10,"completion_tokens":50,"decode_seconds":0.1,"finish_reason":"max_tokens"}"#,
            10,
            Instant::now(),
            "exl3_mtp7",
            &mut s,
            None,
            &mut |e| {
                ev.push(e);
                true
            },
        )
        .unwrap();
        let Exl3Step::Done(done) = step else {
            panic!("expected done");
        };
        assert_eq!(done.normalized_finish_reason(), "length");
        assert!(done.is_truncated());
    }
}
