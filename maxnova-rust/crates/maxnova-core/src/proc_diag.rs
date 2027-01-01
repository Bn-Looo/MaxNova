//! Subprocess lifecycle diagnostics, race-free dual-stream ring buffering,
//! NTSTATUS exit-code decoding, secret/chat redaction, startup-stage tracking,
//! unified engine state model, and P0-1 five-state instance readiness contract.
//!
//! Designed for P0-4 (`exited before READY` root fix) across all MaxNova workers
//! (Basalt, GGUF R7, EXL3 Crucible, Dual GGUF) and P0-1 port/identity closure.

use parking_lot::Mutex;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader};
use std::process::Child;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Default ring-buffer line retention for worker stdout/stderr capture.
pub const DEFAULT_RING_LINES: usize = 200;
/// Maximum retained UTF-8 characters per single diagnostic log line.
pub const MAX_DIAG_LINE_CHARS: usize = 2048;

/// Unified engine lifecycle state machine (P0-4 atomic state contract).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EngineLifecycleState {
    Starting,
    Ready,
    Busy,
    Idle,
    Failed,
    Stopping,
    Stopped,
}

impl EngineLifecycleState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Starting => "starting",
            Self::Ready => "ready",
            Self::Busy => "busy",
            Self::Idle => "idle",
            Self::Failed => "failed",
            Self::Stopping => "stopping",
            Self::Stopped => "stopped",
        }
    }

    pub fn label_zh(self) -> &'static str {
        match self {
            Self::Starting => "启动中",
            Self::Ready => "就绪",
            Self::Busy => "忙碌",
            Self::Idle => "空闲",
            Self::Failed => "失败",
            Self::Stopping => "停止中",
            Self::Stopped => "已停止",
        }
    }

    /// Map legacy `Runtime.phase` strings (e.g. `"Stopped"`, `"Loading"`, `"Ready"`, `"Error"`)
    /// into the unified lifecycle state, accounting for active inflight requests.
    pub fn from_legacy_phase(phase: &str, inflight_count: usize, has_error: bool) -> Self {
        if has_error {
            return Self::Failed;
        }
        match phase.trim().to_ascii_lowercase().as_str() {
            "loading" | "starting" | "init" | "warmup" => Self::Starting,
            "stopping" | "shutting_down" => Self::Stopping,
            "ready" | "running" | "online" => {
                if inflight_count > 0 {
                    Self::Busy
                } else {
                    Self::Ready
                }
            }
            "idle" => {
                if inflight_count > 0 {
                    Self::Busy
                } else {
                    Self::Idle
                }
            }
            "error" | "failed" | "crashed" => Self::Failed,
            _ => Self::Stopped,
        }
    }
}

/// P0-1 five-state readiness separation model.
/// Prevents conflating "HTTP port is open" with "model can actually generate tokens".
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FiveStateReadiness {
    /// 1. Engine/host OS process is alive.
    pub process_alive: bool,
    /// 2. Loopback (or configured) HTTP port is actively listening.
    pub port_listening: bool,
    /// 3. Backend worker finished startup handshake (READY / INFO).
    pub backend_ready: bool,
    /// 4. Selected model is loaded and capable of generating tokens right now.
    pub model_generatable: bool,
    /// 5. An external/local client has successfully completed a handshake/request recently.
    pub client_connected_recent: bool,
    /// Epoch milliseconds of the most recent verified client handshake/request.
    pub last_client_handshake_ms: Option<u64>,
    /// Stable per-run instance identifier (UUID).
    pub instance_id: String,
    /// Per-run cryptographic nonce used by loopback control authentication.
    pub nonce: String,
    /// Build / product version string (e.g. `MaxNova v6.2.0`).
    pub build_version: String,
    /// Currently loaded/active model identifier (if any).
    pub active_model_id: Option<String>,
    /// Single effective HTTP listen port.
    pub effective_port: u16,
    /// Single effective OpenAI-compatible base URL (`http://127.0.0.1:<port>/v1`).
    pub effective_base_url: String,
}

impl FiveStateReadiness {
    pub fn new_host_only(
        instance_id: String,
        nonce: String,
        build_version: String,
        effective_port: u16,
    ) -> Self {
        Self {
            process_alive: true,
            port_listening: true,
            backend_ready: false,
            model_generatable: false,
            client_connected_recent: false,
            last_client_handshake_ms: None,
            instance_id,
            nonce,
            build_version,
            active_model_id: None,
            effective_port,
            effective_base_url: format!("http://127.0.0.1:{effective_port}/v1"),
        }
    }
}

/// Startup stage reached by a worker subprocess before exiting or failing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StartupStage {
    /// Pre-launch validation (file existence, profile/shard check, memory guard).
    Preflight,
    /// OS process creation / Job assignment / DLL loader startup.
    Spawn,
    /// Loading model/draft weights from disk into RAM/VRAM.
    WeightLoad,
    /// Allocating KV cache pools, arenas, or paged buffers.
    KvAlloc,
    /// Running micro-warmup / graph capture / kernel compile.
    Warmup,
    /// Waiting for READY / PING / INFO protocol receipt.
    ReadyWait,
    /// Worker had already become ready and was serving.
    Running,
    /// Worker is shutting down.
    Stopping,
    /// Worker exited cleanly after stop request.
    Stopped,
    /// Unknown stage.
    Unknown,
}

impl StartupStage {
    pub fn label_zh(self) -> &'static str {
        match self {
            Self::Preflight => "预检",
            Self::Spawn => "进程拉起",
            Self::WeightLoad => "权重加载",
            Self::KvAlloc => "KV分配",
            Self::Warmup => "微预热",
            Self::ReadyWait => "等待就绪",
            Self::Running => "运行中",
            Self::Stopping => "停止中",
            Self::Stopped => "已停止",
            Self::Unknown => "未知阶段",
        }
    }
}

/// Decoded exit-code metadata (with Windows NTSTATUS / Win32 hints).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExitCodeInfo {
    pub code: Option<i32>,
    pub hex: Option<String>,
    pub name: Option<String>,
    pub hint_zh: Option<String>,
}

/// Decode a Windows (or POSIX) process exit code into human-readable NTSTATUS / Win32 diagnostics.
pub fn decode_exit_code(code: Option<i32>) -> ExitCodeInfo {
    let Some(c) = code else {
        return ExitCodeInfo {
            code: None,
            hex: None,
            name: None,
            hint_zh: Some("未能读取退出码（进程可能仍在退出中或被系统强制回收）。".into()),
        };
    };
    let u = c as u32;
    let hex = format!("0x{u:08X}");
    let (name, hint_zh) = match u {
        0 => (
            Some("EXIT_SUCCESS".into()),
            Some("子进程以 0 正常退出，但未输出 READY 握手信号（可能参数不匹配或被提前关闭）。".into()),
        ),
        1 => (
            Some("EXIT_FAILURE".into()),
            Some("子进程主动报错退出（退出码 1），请结合下方 stderr 尾部日志排查。".into()),
        ),
        2 => (
            Some("EXIT_USAGE_OR_ARG_ERROR".into()),
            Some("子进程参数校验失败（退出码 2），可能是 CLI 标志与当前引擎版本不匹配或模型路径无效。".into()),
        ),
        3 => (
            Some("EXIT_ABORT".into()),
            Some("子进程异常中止（退出码 3，abort/assert），通常由内部断言或硬件/内存错误触发。".into()),
        ),
        0xC000_0135 => (
            Some("STATUS_DLL_NOT_FOUND".into()),
            Some("缺少依赖的 DLL 动态链接库（0xC0000135）。请检查引擎同目录与运行库路径中的 CUDA/ROCm/VC++ DLL 是否齐全。".into()),
        ),
        0xC000_0139 => (
            Some("STATUS_ENTRYPOINT_NOT_FOUND".into()),
            Some("DLL 导出的函数入口不匹配（0xC0000139），通常是旧版 DLL 与新版引擎混用导致版本冲突。".into()),
        ),
        0xC000_0142 => (
            Some("STATUS_DLL_INIT_FAILED".into()),
            Some("DLL 初始化失败（0xC0000142）。可能是显卡驱动异常、运行库缺失或安全软件拦截。".into()),
        ),
        0xC000_007B => (
            Some("STATUS_INVALID_IMAGE_FORMAT".into()),
            Some("可执行文件或依赖 DLL 位数/格式不匹配（0xC000007B），请确认均为 64 位 (x64) 组件。".into()),
        ),
        0xC000_0005 => (
            Some("STATUS_ACCESS_VIOLATION".into()),
            Some("子进程发生内存访问违例崩溃（0xC0000005），常见于显存/内存越界、权重损坏或显卡驱动异常。".into()),
        ),
        0xC000_0017 | 0x8007_000E => (
            Some("STATUS_NO_MEMORY".into()),
            Some("系统内存或显存不足（Out of Memory）。请降低上下文档位、并发路数或关闭其他占显存程序后重试。".into()),
        ),
        0xC000_001D => (
            Some("STATUS_ILLEGAL_INSTRUCTION".into()),
            Some("执行了当前 CPU 不支持的指令（0xC000001D），请检查引擎构建目标指令集。".into()),
        ),
        0xC000_00FD => (
            Some("STATUS_STACK_OVERFLOW".into()),
            Some("子进程栈溢出（0xC00000FD），属于引擎内部异常，请导出诊断包反馈。".into()),
        ),
        0xC000_0409 => (
            Some("STATUS_STACK_BUFFER_OVERRUN".into()),
            Some("子进程触发运行时致命中止（0xC0000409 / fast-fail），常见于 C++ 未捕获异常或 GPU 驱动重置。".into()),
        ),
        0xC000_013A => (
            Some("STATUS_CONTROL_C_EXIT".into()),
            Some("子进程被外部 Ctrl+C 或终止信号中断（0xC000013A）。".into()),
        ),
        _ => (None, None),
    };
    ExitCodeInfo {
        code: Some(c),
        hex: Some(hex),
        name,
        hint_zh,
    }
}

/// Complete structured diagnostic payload emitted when a worker fails before/after READY.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerFailureDiag {
    pub worker_kind: String,
    pub exit_code: Option<i32>,
    pub exit_code_hex: Option<String>,
    pub exit_code_name: Option<String>,
    pub startup_stage: StartupStage,
    pub startup_stage_label: String,
    pub stderr_tail: Vec<String>,
    pub stdout_tail: Vec<String>,
    pub request_trace_id: Option<String>,
    pub cause_zh: String,
    pub suggestion_zh: String,
    pub summary: String,
}

/// Thread-safe bounded ring buffer capturing worker stdout or stderr lines without blocking.
#[derive(Debug, Clone)]
pub struct StreamRingBuffer {
    inner: Arc<Mutex<VecDeque<String>>>,
    max_lines: usize,
    eof_reached: Arc<AtomicBool>,
}

impl StreamRingBuffer {
    pub fn new(max_lines: usize) -> Self {
        let cap = max_lines.max(16);
        Self {
            inner: Arc::new(Mutex::new(VecDeque::with_capacity(cap))),
            max_lines: cap,
            eof_reached: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn push_line(&self, line: &str) {
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            return;
        }
        let bounded: String = trimmed.chars().take(MAX_DIAG_LINE_CHARS).collect();
        let mut q = self.inner.lock();
        if q.len() >= self.max_lines {
            q.pop_front();
        }
        q.push_back(bounded);
    }

    pub fn mark_eof(&self) {
        self.eof_reached.store(true, Ordering::Release);
    }

    pub fn is_eof(&self) -> bool {
        self.eof_reached.load(Ordering::Acquire)
    }

    /// Return the last `n` raw lines (for internal parsers).
    pub fn snapshot_raw(&self, n: usize) -> Vec<String> {
        let q = self.inner.lock();
        let skip = q.len().saturating_sub(n);
        q.iter().skip(skip).cloned().collect()
    }

    /// Return the last `n` lines with sensitive tokens/cookies/chat bodies redacted.
    pub fn snapshot_redacted(&self, n: usize) -> Vec<String> {
        self.snapshot_raw(n)
            .into_iter()
            .map(|line| redact_sensitive_text(&line))
            .collect()
    }

    pub fn len(&self) -> usize {
        self.inner.lock().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Spawn a background reader thread that continuously drains a pipe into `ring` until EOF.
/// Dropping the pipe or terminating the child causes the reader to mark EOF and exit cleanly.
pub fn spawn_stream_drainer<R>(
    name: &str,
    pipe: R,
    ring: StreamRingBuffer,
    mut on_line: Option<Box<dyn FnMut(&str) + Send>>,
) -> std::io::Result<JoinHandle<()>>
where
    R: std::io::Read + Send + 'static,
{
    std::thread::Builder::new()
        .name(name.to_string())
        .spawn(move || {
            let reader = BufReader::new(pipe);
            for line in reader.lines().map_while(Result::ok) {
                if let Some(cb) = on_line.as_mut() {
                    cb(&line);
                }
                let ts = chrono::Local::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, false);
                ring.push_line(&format!("[{ts}] {line}"));
            }
            ring.mark_eof();
        })
}

/// Wait briefly for a drainer thread to finish flushing trailing buffered bytes after EOF/exit.
pub fn join_drainer_bounded(handle: Option<JoinHandle<()>>, timeout: Duration) {
    let Some(h) = handle else { return };
    let deadline = Instant::now() + timeout;
    while !h.is_finished() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    if h.is_finished() {
        let _ = h.join();
    }
}

/// Scrub API keys, Bearer tokens, cookies, and long inline prompt/chat payloads while preserving
/// file paths, DLL names, exit codes, and error lines.
pub fn redact_sensitive_text(input: &str) -> String {
    static RULES: OnceLock<Vec<(Regex, &'static str)>> = OnceLock::new();
    let rules = RULES.get_or_init(|| {
        vec![
            (
                Regex::new(r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s,;\x22'\}\]]+").unwrap(),
                "${1}[REDACTED]",
            ),
            (
                Regex::new(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{12,}").unwrap(),
                "${1}[REDACTED]",
            ),
            (
                Regex::new(r"(?i)(x-api-key\s*[:=]\s*)[^\s,;\x22'\}\]]+").unwrap(),
                "${1}[REDACTED]",
            ),
            (
                Regex::new(r#"(?i)("(?:api_key|apikey|access_token|secret|password|token)"\s*:\s*")[^"]+(")"#).unwrap(),
                "${1}[REDACTED]${2}",
            ),
            (
                Regex::new(r"(?i)(api[_-]?key\s*[:=]\s*)[^\s,;\x22'\}\]]+").unwrap(),
                "${1}[REDACTED]",
            ),
            (
                Regex::new(r"\b(?:sk|mn|ghp|AIza)[A-Za-z0-9_\-]{16,}\b").unwrap(),
                "[REDACTED_KEY]",
            ),
            (
                Regex::new(r#"(?i)("(?:messages|prompt|content|input|text)"\s*:\s*")[^"]{120,}(")"#).unwrap(),
                "${1}[REDACTED_LONG_TEXT]${2}",
            ),
            (
                Regex::new(r"(?i)((?:set-)?cookie\s*[:=]\s*)[^\r\n]+").unwrap(),
                "${1}[REDACTED]",
            ),
        ]
    });

    let mut out = input.to_string();
    for (re, rep) in rules {
        out = re.replace_all(&out, *rep).into_owned();
    }
    if out.chars().count() > MAX_DIAG_LINE_CHARS {
        let mut s: String = out.chars().take(MAX_DIAG_LINE_CHARS).collect();
        s.push_str("...[truncated]");
        out = s;
    }
    out
}

/// Infer the furthest startup stage reached by inspecting worker stdout/stderr log lines.
pub fn infer_startup_stage(lines: &[String], fallback: StartupStage) -> StartupStage {
    let mut stage = fallback;
    let rank = |s: StartupStage| -> u8 {
        match s {
            StartupStage::Unknown => 0,
            StartupStage::Preflight => 1,
            StartupStage::Spawn => 2,
            StartupStage::WeightLoad => 3,
            StartupStage::KvAlloc => 4,
            StartupStage::Warmup => 5,
            StartupStage::ReadyWait => 6,
            StartupStage::Running => 7,
            StartupStage::Stopping => 8,
            StartupStage::Stopped => 9,
        }
    };
    let mut promote = |next: StartupStage| {
        if rank(next) > rank(stage) {
            stage = next;
        }
    };

    for raw in lines {
        let s = raw.to_ascii_lowercase();
        if s.contains("ready") && (s.contains("mte_ready") || s.contains("\"event\":\"ready\"") || s.contains(" ready")) {
            promote(StartupStage::Running);
        } else if s.contains("warmup") || s.contains("warm-up") || s.contains("graph capture") || s.contains("compile kernel") {
            promote(StartupStage::Warmup);
        } else if s.contains("kv") && (s.contains("alloc") || s.contains("pool") || s.contains("arena") || s.contains("cache")) {
            promote(StartupStage::KvAlloc);
        } else if s.contains("loading model")
            || s.contains("loading weight")
            || s.contains("load_model")
            || s.contains("mmap")
            || s.contains("moe_planes")
            || s.contains("safetensors")
            || s.contains("dflash2")
            || s.contains("expert-profile")
            || s.contains("expert profile")
        {
            promote(StartupStage::WeightLoad);
        } else if s.contains("preflight") || s.contains("check ") || s.contains("missing ") {
            promote(StartupStage::Preflight);
        }
    }
    stage
}

/// Build a structured, redacted, actionable Chinese diagnostic report for any worker exit/failure.
pub fn diagnose_worker_failure(
    worker_kind: &str,
    exit_code: Option<i32>,
    fallback_stage: StartupStage,
    stderr_lines: &[String],
    stdout_lines: &[String],
    event_note: &str,
    request_trace_id: Option<&str>,
) -> WorkerFailureDiag {
    let code_info = decode_exit_code(exit_code);
    let mut combined = Vec::with_capacity(stderr_lines.len() + stdout_lines.len());
    combined.extend(stderr_lines.iter().cloned());
    combined.extend(stdout_lines.iter().cloned());

    let stage = infer_startup_stage(&combined, fallback_stage);
    let joined_lower = combined.join("\n").to_ascii_lowercase();
    let note_lower = event_note.to_ascii_lowercase();

    let redacted_stderr: Vec<String> = stderr_lines
        .iter()
        .map(|l| redact_sensitive_text(l))
        .collect();
    let redacted_stdout: Vec<String> = stdout_lines
        .iter()
        .map(|l| redact_sensitive_text(l))
        .collect();

    let (cause_zh, suggestion_zh) = classify_cause_and_suggestion(
        &code_info,
        stage,
        &joined_lower,
        &note_lower,
        worker_kind,
    );

    let exit_label = match (&code_info.code, &code_info.hex, &code_info.name) {
        (Some(c), Some(h), Some(n)) => format!("exit={c} ({h} / {n})"),
        (Some(c), Some(h), None) => format!("exit={c} ({h})"),
        _ => "exit=unknown".into(),
    };
    let tail_preview = redacted_stderr
        .iter()
        .rev()
        .take(3)
        .rev()
        .cloned()
        .collect::<Vec<_>>()
        .join(" | ");

    let summary = if tail_preview.is_empty() {
        format!(
            "{worker_kind} 启动失败 [{stage_zh} / {exit_label}]: {cause_zh} 建议：{suggestion_zh}",
            stage_zh = stage.label_zh()
        )
    } else {
        format!(
            "{worker_kind} 启动失败 [{stage_zh} / {exit_label}]: {cause_zh}（stderr: {tail_preview}）建议：{suggestion_zh}",
            stage_zh = stage.label_zh()
        )
    };

    WorkerFailureDiag {
        worker_kind: worker_kind.to_string(),
        exit_code: code_info.code,
        exit_code_hex: code_info.hex,
        exit_code_name: code_info.name,
        startup_stage: stage,
        startup_stage_label: stage.label_zh().to_string(),
        stderr_tail: redacted_stderr,
        stdout_tail: redacted_stdout,
        request_trace_id: request_trace_id.map(ToString::to_string),
        cause_zh,
        suggestion_zh,
        summary,
    }
}

fn classify_cause_and_suggestion(
    code_info: &ExitCodeInfo,
    stage: StartupStage,
    logs_lower: &str,
    note_lower: &str,
    worker_kind: &str,
) -> (String, String) {
    // 1. High-specificity log pattern matches take priority over generic exit codes.
    if logs_lower.contains("dflash2") && (logs_lower.contains("missing") || logs_lower.contains("not found") || logs_lower.contains("no such") || logs_lower.contains("invalid")) {
        return (
            "模型缺少 DFlash2 草稿段或草稿配置不兼容。".into(),
            "请关闭推测解码（或将草稿模式设为 off/auto）后重试，或选用自带 DFlash2 的模型包。".into(),
        );
    }
    if logs_lower.contains(".prof") && (logs_lower.contains("missing") || logs_lower.contains("cannot open") || logs_lower.contains("not found") || logs_lower.contains("failed to load")) {
        return (
            "缺少对应的专家配置文件（.prof）或文件已损坏。".into(),
            "请检查安装目录 engines/profiles/ 下是否存在对应架构的 .prof 文件，或重新执行安装修复。".into(),
        );
    }
    if logs_lower.contains("unknown option") || logs_lower.contains("unrecognized option") || logs_lower.contains("unknown flag") || logs_lower.contains("invalid argument") || logs_lower.contains("usage:") {
        return (
            format!("{worker_kind} 启动参数不被当前引擎二进制接受。"),
            "请检查引擎版本与参数预设是否匹配，或在自检中心恢复推荐参数后重试。".into(),
        );
    }
    if logs_lower.contains("out of memory") || logs_lower.contains("cudaerrormemoryallocation") || logs_lower.contains("hip_error_out_of_memory") || logs_lower.contains("hiperroroutofmemory") || logs_lower.contains("cannot allocate") || logs_lower.contains("insufficient vram") || logs_lower.contains("not enough memory") {
        return (
            "显存或系统内存不足，无法完成模型加载或 KV 缓存分配。".into(),
            "请降低上下文档位、减少并发路数、切换 q8v4/低显存模式，或关闭其他占用显存的程序后重试。".into(),
        );
    }
    if logs_lower.contains("dll") && (logs_lower.contains("not found") || logs_lower.contains("missing") || logs_lower.contains("failed to load") || logs_lower.contains("cannot find")) {
        return (
            "引擎所需的 CUDA/ROCm/VC++ 运行库 DLL 缺失或加载失败。".into(),
            "请在自检中心检查运行库完整性，确认 cudart/cublas/hip DLL 与引擎同目录或运行安装包修复。".into(),
        );
    }
    if note_lower.contains("timeout") || note_lower.contains("timed out") || note_lower.contains("超时") {
        return (
            format!("在“{}”阶段等待子进程 READY 超时。", stage.label_zh()),
            "大型模型冷加载可能较慢，或子进程已卡死；请检查磁盘速度、显存余量及下方 stderr 日志。".into(),
        );
    }
    if note_lower.contains("cancel") || note_lower.contains("abort") || note_lower.contains("取消") {
        return (
            "启动过程已被用户或控制面主动取消。".into(),
            "如需重新启动，请在确认上一个子进程已完全释放后再次点击启动。".into(),
        );
    }

    // 2. Fall back to NTSTATUS / Win32 exit code decoding.
    if let Some(hint) = &code_info.hint_zh {
        return (
            hint.clone(),
            "若重试后仍复现，请在自检中心导出脱敏诊断包以查看完整 stderr 与驱动信息。".into(),
        );
    }

    // 3. Generic fallback.
    (
        format!("{worker_kind} 在“{}”阶段返回 READY 前意外退出。", stage.label_zh()),
        "请查看下方 stderr 尾部日志，或在自检中心运行依赖、显存与参数预检。".into(),
    )
}

/// Convenience helper for `worker_*` crates: after seeing stdout EOF or error,
/// briefly poll `child.try_wait()` to reliably capture the real exit code instead
/// of racing to `None`, then drain the stderr ring buffer and build a `WorkerFailureDiag`.
pub fn diagnose_child_exit(
    worker_kind: &str,
    child: Option<&mut Child>,
    fallback_stage: StartupStage,
    stderr_ring: &StreamRingBuffer,
    stdout_ring: Option<&StreamRingBuffer>,
    event_note: &str,
    request_trace_id: Option<&str>,
    exit_grace: Duration,
) -> WorkerFailureDiag {
    let exit_code = child.and_then(|c| {
        crate::job::wait_child_exit_brief(c, exit_grace).exit_code
    });
    let stderr_tail = stderr_ring.snapshot_raw(30);
    let stdout_tail = stdout_ring.map(|r| r.snapshot_raw(15)).unwrap_or_default();
    diagnose_worker_failure(
        worker_kind,
        exit_code,
        fallback_stage,
        &stderr_tail,
        &stdout_tail,
        event_note,
        request_trace_id,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_common_windows_ntstatus_codes() {
        let dll = decode_exit_code(Some(0xC000_0135u32 as i32));
        assert_eq!(dll.hex.as_deref(), Some("0xC0000135"));
        assert_eq!(dll.name.as_deref(), Some("STATUS_DLL_NOT_FOUND"));
        assert!(dll.hint_zh.as_deref().unwrap().contains("DLL"));

        let av = decode_exit_code(Some(0xC000_0005u32 as i32));
        assert_eq!(av.name.as_deref(), Some("STATUS_ACCESS_VIOLATION"));

        let fmt = decode_exit_code(Some(0xC000_007Bu32 as i32));
        assert_eq!(fmt.name.as_deref(), Some("STATUS_INVALID_IMAGE_FORMAT"));

        let oom = decode_exit_code(Some(0xC000_0017u32 as i32));
        assert_eq!(oom.name.as_deref(), Some("STATUS_NO_MEMORY"));
    }

    #[test]
    fn redacts_secrets_and_preserves_paths() {
        let raw = r#"ERR load C:\AI-work\models\qwen.basalt Authorization: Bearer secret-tok-1234567890 api_key=sk-1234567890abcdef1234567890 {"messages":"abcdefghijklmnopqrstuvwxyz0123456789abcdefghijklmnopqrstuvwxyz0123456789abcdefghijklmnopqrstuvwxyz0123456789abcdefghijklmnopqrstuvwxyz"}"#;
        let clean = redact_sensitive_text(raw);
        assert!(clean.contains(r"C:\AI-work\models\qwen.basalt"), "{clean}");
        assert!(!clean.contains("secret-tok-1234567890"), "{clean}");
        assert!(!clean.contains("sk-1234567890abcdef1234567890"), "{clean}");
        assert!(clean.contains("[REDACTED]"), "{clean}");
        assert!(clean.contains("[REDACTED_LONG_TEXT]"), "{clean}");

        let cookie_line = redact_sensitive_text("Cookie: sid=abcdef; theme=dark");
        assert!(!cookie_line.contains("sid=abcdef"), "{cookie_line}");
        assert!(cookie_line.contains("[REDACTED]"), "{cookie_line}");
    }

    #[test]
    fn infers_startup_stage_and_classifies_dflash2_and_prof() {
        let dflash = diagnose_worker_failure(
            "basalt",
            Some(1),
            StartupStage::Spawn,
            &["[2026-12-31] loading model qwen4".into(), "[2026-12-31] ERR dflash2 section missing".into()],
            &[],
            "eof before READY",
            Some("trace-123"),
        );
        assert_eq!(dflash.startup_stage, StartupStage::WeightLoad);
        assert!(dflash.cause_zh.contains("DFlash2"));
        assert_eq!(dflash.request_trace_id.as_deref(), Some("trace-123"));

        let prof = diagnose_worker_failure(
            "basalt",
            Some(2),
            StartupStage::Preflight,
            &["failed to load qwen4exp-40x256.prof: not found".into()],
            &[],
            "exited before READY",
            None,
        );
        assert!(prof.cause_zh.contains(".prof"));
    }

    #[test]
    fn ring_buffer_bounds_and_redacts() {
        let rb = StreamRingBuffer::new(16);
        for i in 0..30 {
            rb.push_line(&format!("line {i} Bearer my-secret-token-{i:04}"));
        }
        assert_eq!(rb.len(), 16);
        let snap = rb.snapshot_redacted(5);
        assert_eq!(snap.len(), 5);
        assert!(snap[4].contains("line 29"));
        assert!(!snap[4].contains("my-secret-token-0029"));
    }

    #[test]
    fn lifecycle_and_five_state_contract() {
        assert_eq!(EngineLifecycleState::from_legacy_phase("Loading", 0, false), EngineLifecycleState::Starting);
        assert_eq!(EngineLifecycleState::from_legacy_phase("Ready", 0, false), EngineLifecycleState::Ready);
        assert_eq!(EngineLifecycleState::from_legacy_phase("Ready", 2, false), EngineLifecycleState::Busy);
        assert_eq!(EngineLifecycleState::from_legacy_phase("Stopped", 0, true), EngineLifecycleState::Failed);

        let r = FiveStateReadiness::new_host_only("inst-1".into(), "nonce-1".into(), "MaxNova v6.2".into(), 18198);
        assert!(r.process_alive);
        assert!(r.port_listening);
        assert!(!r.backend_ready);
        assert!(!r.model_generatable);
        assert!(!r.client_connected_recent);
        assert_eq!(r.effective_base_url, "http://127.0.0.1:18198/v1");
    }
}
