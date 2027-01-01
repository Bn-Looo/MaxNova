//! Safe, hardware-aware model download center (Hugging Face / HF-Mirror / ModelScope).
//! - Explicitly gated on `user_confirmed == true` before any download starts.
//! - Rejects executable/pickle artifacts (zero pickle / zero `trust_remote_code`).
//! - Pre-checks disk free space via native Win32 `GetDiskFreeSpaceExW` (zero subprocess).
//! - Supports HTTP Range resume offsets, pause/cancel handles, proxy config, SHA-256 verification,
//!   and failure recovery over a pluggable transport trait.

use anyhow::{bail, ensure, Context, Result};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Disallowed model artifact extensions that could execute arbitrary Python/pickle code.
const BLOCKED_EXTENSIONS: &[&str] = &[
    "py", "pyc", "pyo", "pkl", "pickle", "ckpt", "pt", "pth", "bat", "cmd", "ps1", "exe", "dll", "sh",
];

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DownloadSource {
    HuggingFace,
    HfMirror,
    ModelScope,
}

impl DownloadSource {
    pub fn label(&self) -> &'static str {
        match self {
            Self::HuggingFace => "Hugging Face 官方",
            Self::HfMirror => "HF-Mirror 国内镜像",
            Self::ModelScope => "ModelScope 魔搭",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DownloadPhase {
    Pending,
    Downloading,
    Paused,
    Cancelled,
    Verifying,
    Completed,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CatalogModelItem {
    pub id: String,
    pub display_name: String,
    pub tier: String,
    pub format: String,
    pub license: String,
    pub min_ram_gib: u64,
    pub requires_rtx50_dgpu: bool,
    pub adaptation_mode: String,
    pub total_size_bytes: u64,
    pub required_free_disk_bytes: u64,
    pub sources: Vec<CatalogSourceEntry>,
    pub sha256: Option<String>,
    pub notes: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CatalogSourceEntry {
    pub source: DownloadSource,
    pub url: String,
    pub filename: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DownloadRequest {
    pub task_id: String,
    pub catalog_id: Option<String>,
    pub source: DownloadSource,
    pub url: String,
    pub dest_dir: PathBuf,
    pub filename: String,
    pub expected_bytes: u64,
    pub expected_sha256: Option<String>,
    pub proxy_url: Option<String>,
    /// Hard safety gate: download refuses to start unless user explicitly confirmed.
    pub user_confirmed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DownloadProgress {
    pub task_id: String,
    #[serde(default)]
    pub url: String,
    pub filename: String,
    pub dest_path: String,
    pub part_path: String,
    pub source: DownloadSource,
    pub phase: DownloadPhase,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    #[serde(default)]
    pub speed_bps: u64,
    #[serde(default)]
    pub eta_secs: Option<u64>,
    pub sha256_verified: bool,
    pub error: Option<String>,
}

/// Control flags for an in-flight download task.
#[derive(Clone, Default)]
pub struct DownloadControl {
    pub pause: Arc<AtomicBool>,
    pub cancel: Arc<AtomicBool>,
}

impl DownloadControl {
    pub fn request_pause(&self) {
        self.pause.store(true, Ordering::Release);
    }

    pub fn request_cancel(&self) {
        self.cancel.store(true, Ordering::Release);
    }

    pub fn is_paused(&self) -> bool {
        self.pause.load(Ordering::Acquire)
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::Acquire)
    }
}

/// Validate filename and URL against code execution / path traversal / untrusted schemes.
pub fn validate_safe_download_target(url: &str, filename: &str) -> Result<()> {
    let u = url.trim();
    ensure!(
        u.starts_with("https://") || u.starts_with("http://"),
        "仅允许 http/https 模型下载链接，拒绝不安全协议"
    );
    let name = filename.trim();
    ensure!(
        !name.is_empty()
            && !name.contains("..")
            && !name.contains('/')
            && !name.contains('\\')
            && !name.contains(':'),
        "下载文件名包含非法路径字符: {name}"
    );
    if let Some(ext) = Path::new(name).extension().and_then(|e| e.to_str()) {
        let low = ext.to_ascii_lowercase();
        ensure!(
            !BLOCKED_EXTENSIONS.contains(&low.as_str()),
            "安全拦截：禁止下载可执行或 Pickle 格式文件 (.{low})，仅允许安全权重/配置格式（零 trust_remote_code）"
        );
    }
    Ok(())
}

/// Validate optional proxy URL syntax (`http://host:port`, `https://...`, `socks5://...`).
pub fn validate_proxy_url(proxy: Option<&str>) -> Result<()> {
    let Some(p) = proxy.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(());
    };
    ensure!(
        p.starts_with("http://") || p.starts_with("https://") || p.starts_with("socks5://"),
        "代理地址格式无效，请使用 http://、https:// 或 socks5:// 开头"
    );
    Ok(())
}

/// Build HTTP `Range` request header value for resuming from `existing_bytes`.
pub fn build_range_header(existing_bytes: u64) -> Option<String> {
    (existing_bytes > 0).then(|| format!("bytes={existing_bytes}-"))
}

/// Query free disk bytes available for `dir` using native Win32 `GetDiskFreeSpaceExW` (zero subprocess).
pub fn query_disk_free_bytes(dir: &Path) -> Result<u64> {
    let probe = if dir.exists() {
        dir.to_path_buf()
    } else {
        dir.parent()
            .filter(|p| p.exists())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."))
    };
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        extern "system" {
            fn GetDiskFreeSpaceExW(
                lpDirectoryName: *const u16,
                lpFreeBytesAvailableToCaller: *mut u64,
                lpTotalNumberOfBytes: *mut u64,
                lpTotalNumberOfFreeBytes: *mut u64,
            ) -> i32;
        }
        let wide: Vec<u16> = probe
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let mut free_avail = 0u64;
        let mut total = 0u64;
        let mut total_free = 0u64;
        let ok = unsafe {
            GetDiskFreeSpaceExW(
                wide.as_ptr(),
                &mut free_avail,
                &mut total,
                &mut total_free,
            )
        };
        if ok == 0 {
            bail!("无法读取目标磁盘剩余空间: {}", probe.display());
        }
        Ok(free_avail)
    }
    #[cfg(not(windows))]
    {
        let _ = probe;
        Ok(u64::MAX)
    }
}

/// Pre-check that target directory has enough free disk space (with 10% safety headroom, min 512 MiB).
pub fn precheck_disk_space(dest_dir: &Path, remaining_bytes: u64) -> Result<u64> {
    let free = query_disk_free_bytes(dest_dir)?;
    let reserve = (remaining_bytes / 10).max(512 * 1024 * 1024);
    let required = remaining_bytes.saturating_add(reserve);
    ensure!(
        free >= required,
        "磁盘剩余空间不足：需要 {:.2} GiB（含预留缓冲），当前可用 {:.2} GiB",
        required as f64 / (1024.0 * 1024.0 * 1024.0),
        free as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    Ok(free)
}

/// Compute SHA-256 hex digest of a file on disk using streaming reads.
pub fn compute_file_sha256(path: &Path) -> Result<String> {
    let mut f = File::open(path)
        .with_context(|| format!("无法打开待校验文件: {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Verify file SHA-256 against an expected lowercase/uppercase hex string.
pub fn verify_file_sha256(path: &Path, expected_hex: &str) -> Result<()> {
    let want = expected_hex.trim().to_ascii_lowercase();
    let got = compute_file_sha256(path)?;
    ensure!(
        got == want,
        "SHA-256 完整性校验失败（文件可能损坏或下载不完整）：期望 {want}，实际 {got}"
    );
    Ok(())
}

/// Hardware-aware recommended model catalog (matches Ryzen AI Max+ 388/395 RAM tiers + RTX 50 dGPU).
pub fn recommended_catalog(system_ram_gib: u64, has_rtx50_dgpu: bool) -> Vec<CatalogModelItem> {
    const GIB: u64 = 1024 * 1024 * 1024;
    let mut items = vec![
        CatalogModelItem {
            id: "qwen4-35b-a3b-gguf-q4".into(),
            display_name: "Qwen4 35B-A3B (GGUF Q4 / 纯核显主力)".into(),
            tier: "S".into(),
            format: "gguf".into(),
            license: "Apache-2.0".into(),
            min_ram_gib: 32,
            requires_rtx50_dgpu: false,
            adaptation_mode: "pure_igpu_r7".into(),
            total_size_bytes: 21 * GIB,
            required_free_disk_bytes: 26 * GIB,
            sources: vec![
                CatalogSourceEntry {
                    source: DownloadSource::ModelScope,
                    url: "https://modelscope.cn/models/Qwen/Qwen4-35B-A3B-GGUF/resolve/master/qwen4-35b-a3b-q4.gguf".into(),
                    filename: "qwen4-35b-a3b-q4.gguf".into(),
                },
                CatalogSourceEntry {
                    source: DownloadSource::HfMirror,
                    url: "https://hf-mirror.com/Qwen/Qwen4-35B-A3B-GGUF/resolve/main/qwen4-35b-a3b-q4.gguf".into(),
                    filename: "qwen4-35b-a3b-q4.gguf".into(),
                },
                CatalogSourceEntry {
                    source: DownloadSource::HuggingFace,
                    url: "https://huggingface.co/Qwen/Qwen4-35B-A3B-GGUF/resolve/main/qwen4-35b-a3b-q4.gguf".into(),
                    filename: "qwen4-35b-a3b-q4.gguf".into(),
                },
            ],
            sha256: None,
            notes: "适合主流大统一内存各档位，支持 1..16 路并发与 R7 连续批处理。".into(),
        },
        CatalogModelItem {
            id: "qwen4-35b-a3b-basalt-nvfp4".into(),
            display_name: "Qwen4 35B-A3B (Basalt NVFP4 / 独显+核显双卡协同)".into(),
            tier: "S".into(),
            format: "basalt".into(),
            license: "Apache-2.0".into(),
            min_ram_gib: 32,
            requires_rtx50_dgpu: true,
            adaptation_mode: "dual_gpu_basalt".into(),
            total_size_bytes: 22 * GIB,
            required_free_disk_bytes: 27 * GIB,
            sources: vec![
                CatalogSourceEntry {
                    source: DownloadSource::HuggingFace,
                    url: "https://huggingface.co/Qwen/Qwen4-35B-A3B-NVFP4/resolve/main/qwen4-35b-a3b-nvfp4.basalt".into(),
                    filename: "qwen4-35b-a3b-nvfp4.basalt".into(),
                },
                CatalogSourceEntry {
                    source: DownloadSource::HfMirror,
                    url: "https://hf-mirror.com/Qwen/Qwen4-35B-A3B-NVFP4/resolve/main/qwen4-35b-a3b-nvfp4.basalt".into(),
                    filename: "qwen4-35b-a3b-nvfp4.basalt".into(),
                },
            ],
            sha256: None,
            notes: "需配备支持 CUDA 13 的独显（运行前自动校验空闲显存）；启动前自动核验 .prof 专家配置与 dflash2 段。".into(),
        },
    ];
    if system_ram_gib >= 60 {
        items.push(CatalogModelItem {
            id: "qwen3.8-flash-iq4xs-gguf".into(),
            display_name: "Qwen3.8 Flash (GGUF IQ4_XS / 大内存推荐)".into(),
            tier: "A".into(),
            format: "gguf".into(),
            license: "Apache-2.0".into(),
            min_ram_gib: 64,
            requires_rtx50_dgpu: false,
            adaptation_mode: "pure_igpu_r7".into(),
            total_size_bytes: 46 * GIB,
            required_free_disk_bytes: 54 * GIB,
            sources: vec![
                CatalogSourceEntry {
                    source: DownloadSource::ModelScope,
                    url: "https://modelscope.cn/models/Qwen/Qwen3.8-Flash-GGUF/resolve/master/qwen3.8-flash-iq4xs.gguf".into(),
                    filename: "qwen3.8-flash-iq4xs.gguf".into(),
                },
                CatalogSourceEntry {
                    source: DownloadSource::HfMirror,
                    url: "https://hf-mirror.com/Qwen/Qwen3.8-Flash-GGUF/resolve/main/qwen3.8-flash-iq4xs.gguf".into(),
                    filename: "qwen3.8-flash-iq4xs.gguf".into(),
                },
            ],
            sha256: None,
            notes: "适合 64GB 以上 UMA 统一内存；加载前自动按当前内存预估 KV 窗口上限。".into(),
        });
    }
    if !has_rtx50_dgpu {
        items.retain(|it| !it.requires_rtx50_dgpu);
    } else {
        items.retain(|it| system_ram_gib >= it.min_ram_gib || it.min_ram_gib <= 32);
    }
    items
}

/// Pluggable byte-stream transport for HTTP Range downloads (allows deterministic unit testing).
pub trait RangeStreamTransport {
    /// Fetch bytes starting at `offset`, invoking `on_chunk(bytes)` repeatedly.
    /// Return `Ok(true)` when remote EOF is reached, `Ok(false)` if paused/cancelled early.
    fn fetch_from(
        &mut self,
        url: &str,
        offset: u64,
        proxy_url: Option<&str>,
        control: &DownloadControl,
        on_chunk: &mut dyn FnMut(&[u8]) -> Result<()>,
    ) -> Result<bool>;

    /// Optional extended hook reporting remote total byte length (e.g. from Content-Length).
    fn fetch_from_with_meta(
        &mut self,
        url: &str,
        offset: u64,
        proxy_url: Option<&str>,
        control: &DownloadControl,
        _on_total: &mut dyn FnMut(u64) -> Result<()>,
        on_chunk: &mut dyn FnMut(&[u8]) -> Result<()>,
    ) -> Result<bool> {
        self.fetch_from(url, offset, proxy_url, control, on_chunk)
    }
}

/// Real Windows WinHTTP Range transport (zero third-party crate dependencies).
/// Supports HTTP/HTTPS (TLS 1.2/1.3), automatic redirects, Range resume, and optional proxy.
#[cfg(windows)]
pub struct WinHttpRangeTransport;

#[cfg(windows)]
impl RangeStreamTransport for WinHttpRangeTransport {
    fn fetch_from(
        &mut self,
        url: &str,
        offset: u64,
        proxy_url: Option<&str>,
        control: &DownloadControl,
        on_chunk: &mut dyn FnMut(&[u8]) -> Result<()>,
    ) -> Result<bool> {
        self.fetch_from_with_meta(url, offset, proxy_url, control, &mut |_| Ok(()), on_chunk)
    }

    fn fetch_from_with_meta(
        &mut self,
        url: &str,
        offset: u64,
        proxy_url: Option<&str>,
        control: &DownloadControl,
        on_total: &mut dyn FnMut(u64) -> Result<()>,
        on_chunk: &mut dyn FnMut(&[u8]) -> Result<()>,
    ) -> Result<bool> {
        use std::ffi::c_void;
        use std::os::windows::ffi::OsStrExt;
        use std::ffi::OsStr;

        type HInternet = *mut c_void;

        const WINHTTP_ACCESS_TYPE_DEFAULT_PROXY: u32 = 0;
        const WINHTTP_ACCESS_TYPE_NO_PROXY: u32 = 1;
        const WINHTTP_ACCESS_TYPE_NAMED_PROXY: u32 = 3;
        const WINHTTP_FLAG_SECURE: u32 = 0x0080_0000;
        const WINHTTP_QUERY_CONTENT_LENGTH: u32 = 5;
        const WINHTTP_QUERY_STATUS_CODE: u32 = 19;
        const WINHTTP_QUERY_FLAG_NUMBER: u32 = 0x2000_0000;
        const WINHTTP_OPTION_REDIRECT_POLICY: u32 = 88;
        const WINHTTP_OPTION_REDIRECT_POLICY_ALWAYS: u32 = 2;

        #[link(name = "winhttp")]
        extern "system" {
            fn WinHttpOpen(
                psz_agent: *const u16,
                dw_access_type: u32,
                psz_proxy: *const u16,
                psz_proxy_bypass: *const u16,
                dw_flags: u32,
            ) -> HInternet;
            fn WinHttpSetTimeouts(
                h_internet: HInternet,
                n_resolve: i32,
                n_connect: i32,
                n_send: i32,
                n_receive: i32,
            ) -> i32;
            fn WinHttpConnect(
                h_session: HInternet,
                pswz_server_name: *const u16,
                n_server_port: u16,
                dw_reserved: u32,
            ) -> HInternet;
            fn WinHttpOpenRequest(
                h_connect: HInternet,
                pwsz_verb: *const u16,
                pwsz_object_name: *const u16,
                pwsz_version: *const u16,
                pwsz_referrer: *const u16,
                ppwsz_accept_types: *const *const u16,
                dw_flags: u32,
            ) -> HInternet;
            fn WinHttpSetOption(
                h_internet: HInternet,
                dw_option: u32,
                lp_buffer: *const c_void,
                dw_buffer_length: u32,
            ) -> i32;
            fn WinHttpSendRequest(
                h_request: HInternet,
                lpsz_headers: *const u16,
                dw_headers_length: u32,
                lp_optional: *const c_void,
                dw_optional_length: u32,
                dw_total_length: u32,
                dw_context: usize,
            ) -> i32;
            fn WinHttpReceiveResponse(h_request: HInternet, lp_reserved: *mut c_void) -> i32;
            fn WinHttpQueryHeaders(
                h_request: HInternet,
                dw_info_level: u32,
                pwsz_name: *const u16,
                lp_buffer: *mut c_void,
                lpdw_buffer_length: *mut u32,
                lpdw_index: *mut u32,
            ) -> i32;
            fn WinHttpQueryDataAvailable(h_request: HInternet, lpdw_number_of_bytes: *mut u32) -> i32;
            fn WinHttpReadData(
                h_request: HInternet,
                lp_buffer: *mut c_void,
                dw_number_of_bytes_to_read: u32,
                lpdw_number_of_bytes_read: *mut u32,
            ) -> i32;
            fn WinHttpCloseHandle(h_internet: HInternet) -> i32;
        }

        struct HandleGuard(HInternet);
        impl Drop for HandleGuard {
            fn drop(&mut self) {
                if !self.0.is_null() {
                    unsafe {
                        let _ = WinHttpCloseHandle(self.0);
                    }
                }
            }
        }

        fn to_wide(s: &str) -> Vec<u16> {
            OsStr::new(s).encode_wide().chain(Some(0)).collect()
        }

        let (scheme, rest) = url
            .split_once("://")
            .ok_or_else(|| anyhow::anyhow!("非法下载 URL: {url}"))?;
        let secure = match scheme.to_ascii_lowercase().as_str() {
            "https" => true,
            "http" => false,
            _ => bail!("仅支持 HTTP/HTTPS 协议下载: {url}"),
        };
        let (host_port, path) = match rest.find('/') {
            Some(i) => (&rest[..i], &rest[i..]),
            None => (rest, "/"),
        };
        let (host, port) = if let Some((h, p)) = host_port.rsplit_once(':') {
            (h, p.parse::<u16>().unwrap_or(if secure { 443 } else { 80 }))
        } else {
            (host_port, if secure { 443 } else { 80 })
        };

        let ua = to_wide("MaxNova-Downloader/6.2");
        let proxy_w = proxy_url.filter(|s| !s.trim().is_empty()).map(to_wide);
        let is_loopback = host == "127.0.0.1" || host.eq_ignore_ascii_case("localhost");
        let access_type = if proxy_w.is_some() {
            WINHTTP_ACCESS_TYPE_NAMED_PROXY
        } else if is_loopback {
            WINHTTP_ACCESS_TYPE_NO_PROXY
        } else {
            WINHTTP_ACCESS_TYPE_DEFAULT_PROXY
        };
        let session = unsafe {
            WinHttpOpen(
                ua.as_ptr(),
                access_type,
                proxy_w.as_ref().map_or(std::ptr::null(), |p| p.as_ptr()),
                std::ptr::null(),
                0,
            )
        };
        ensure!(!session.is_null(), "WinHttpOpen 初始化失败");
        let _sg = HandleGuard(session);
        unsafe {
            let _ = WinHttpSetTimeouts(session, 15_000, 15_000, 30_000, 60_000);
        }

        let host_w = to_wide(host);
        let conn = unsafe { WinHttpConnect(session, host_w.as_ptr(), port, 0) };
        ensure!(!conn.is_null(), "WinHttpConnect 连接 {host}:{port} 失败");
        let _cg = HandleGuard(conn);

        let verb_w = to_wide("GET");
        let path_w = to_wide(path);
        let flags = if secure { WINHTTP_FLAG_SECURE } else { 0 };
        let req = unsafe {
            WinHttpOpenRequest(
                conn,
                verb_w.as_ptr(),
                path_w.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                flags,
            )
        };
        ensure!(!req.is_null(), "WinHttpOpenRequest 失败");
        let _rg = HandleGuard(req);

        let policy: u32 = WINHTTP_OPTION_REDIRECT_POLICY_ALWAYS;
        unsafe {
            let _ = WinHttpSetOption(
                req,
                WINHTTP_OPTION_REDIRECT_POLICY,
                (&policy as *const u32).cast(),
                std::mem::size_of::<u32>() as u32,
            );
        }

        let range_hdr = build_range_header(offset).map(|r| to_wide(&format!("Range: {r}\r\n")));
        let hdr_ptr = range_hdr.as_ref().map_or(std::ptr::null(), |h| h.as_ptr());
        let hdr_len = range_hdr.as_ref().map_or(0u32, |h| (h.len().saturating_sub(1)) as u32);
        let sent = unsafe { WinHttpSendRequest(req, hdr_ptr, hdr_len, std::ptr::null(), 0, 0, 0) };
        ensure!(sent != 0, "WinHttpSendRequest 请求发送失败");
        let recv = unsafe { WinHttpReceiveResponse(req, std::ptr::null_mut()) };
        ensure!(recv != 0, "WinHttpReceiveResponse 接收响应失败");

        let mut status: u32 = 0;
        let mut status_len = std::mem::size_of::<u32>() as u32;
        let qok = unsafe {
            WinHttpQueryHeaders(
                req,
                WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                std::ptr::null(),
                (&mut status as *mut u32).cast(),
                &mut status_len,
                std::ptr::null_mut(),
            )
        };
        ensure!(qok != 0, "WinHttpQueryHeaders 读取状态码失败");
        ensure!(
            matches!(status, 200 | 206),
            "远端服务器返回非预期 HTTP 状态码: {status}"
        );
        if offset > 0 && status != 206 {
            bail!("远端服务器不支持 Range 断点续传（请求偏移 {offset}，返回 HTTP {status}）");
        }

        // Query Content-Length as UTF-16 text so files > 4 GiB parse cleanly as u64.
        let mut cl_buf = [0u16; 64];
        let mut cl_bytes = (cl_buf.len() * std::mem::size_of::<u16>()) as u32;
        let cl_ok = unsafe {
            WinHttpQueryHeaders(
                req,
                WINHTTP_QUERY_CONTENT_LENGTH,
                std::ptr::null(),
                cl_buf.as_mut_ptr().cast(),
                &mut cl_bytes,
                std::ptr::null_mut(),
            )
        };
        if cl_ok != 0 && cl_bytes >= 2 {
            let u16_len = (cl_bytes as usize / 2).min(cl_buf.len());
            let cl_str = String::from_utf16_lossy(&cl_buf[..u16_len]);
            let cl_trimmed = cl_str.trim_matches(char::from(0)).trim();
            if let Ok(content_len) = cl_trimmed.parse::<u64>() {
                let total = if status == 206 {
                    offset.saturating_add(content_len)
                } else {
                    content_len
                };
                if total > 0 {
                    on_total(total)?;
                }
            }
        }

        let mut buf = vec![0u8; 64 * 1024];
        loop {
            if control.is_cancelled() || control.is_paused() {
                return Ok(false);
            }
            let mut avail: u32 = 0;
            let aok = unsafe { WinHttpQueryDataAvailable(req, &mut avail) };
            ensure!(aok != 0, "WinHttpQueryDataAvailable 失败");
            if avail == 0 {
                return Ok(true);
            }
            let to_read = (avail as usize).min(buf.len()) as u32;
            let mut read: u32 = 0;
            let rok = unsafe { WinHttpReadData(req, buf.as_mut_ptr().cast(), to_read, &mut read) };
            ensure!(rok != 0, "WinHttpReadData 读取失败");
            if read == 0 {
                return Ok(true);
            }
            on_chunk(&buf[..read as usize])?;
        }
    }
}

/// Manages active and completed downloads with atomic `.part` -> final rename,
/// optional JSON persistence across restarts, and background worker threads.
#[derive(Default)]
pub struct DownloadManager {
    tasks: Mutex<BTreeMap<String, DownloadProgress>>,
    requests: Mutex<BTreeMap<String, DownloadRequest>>,
    controls: Mutex<BTreeMap<String, DownloadControl>>,
    state_path: Mutex<Option<PathBuf>>,
}

#[derive(Serialize, Deserialize, Default)]
struct PersistedDownloadState {
    tasks: BTreeMap<String, DownloadProgress>,
    requests: BTreeMap<String, DownloadRequest>,
}

impl DownloadManager {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_persistence(state_path: PathBuf) -> Self {
        let mgr = Self {
            tasks: Mutex::new(BTreeMap::new()),
            requests: Mutex::new(BTreeMap::new()),
            controls: Mutex::new(BTreeMap::new()),
            state_path: Mutex::new(Some(state_path.clone())),
        };
        if let Ok(raw) = fs::read_to_string(&state_path) {
            if let Ok(mut parsed) = serde_json::from_str::<PersistedDownloadState>(&raw) {
                for task in parsed.tasks.values_mut() {
                    if matches!(task.phase, DownloadPhase::Downloading | DownloadPhase::Verifying) {
                        task.phase = DownloadPhase::Paused;
                        task.speed_bps = 0;
                        task.eta_secs = None;
                    }
                    if !task.part_path.is_empty() {
                        if let Ok(m) = fs::metadata(&task.part_path) {
                            task.downloaded_bytes = m.len();
                        }
                    }
                }
                *mgr.tasks.lock() = parsed.tasks;
                *mgr.requests.lock() = parsed.requests;
            }
        }
        mgr
    }

    fn persist_locked(&self) {
        let Some(path) = self.state_path.lock().clone() else {
            return;
        };
        let payload = PersistedDownloadState {
            tasks: self.tasks.lock().clone(),
            requests: self.requests.lock().clone(),
        };
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let tmp = path.with_extension("json.tmp");
        if let Ok(bytes) = serde_json::to_vec_pretty(&payload) {
            if fs::write(&tmp, bytes).is_ok() {
                let _ = fs::rename(&tmp, &path);
            }
        }
    }

    pub fn list(&self) -> Vec<DownloadProgress> {
        self.tasks.lock().values().cloned().collect()
    }

    pub fn get(&self, task_id: &str) -> Option<DownloadProgress> {
        self.tasks.lock().get(task_id).cloned()
    }

    pub fn pause(&self, task_id: &str) -> bool {
        let ok = if let Some(ctl) = self.controls.lock().get(task_id) {
            ctl.request_pause();
            if let Some(t) = self.tasks.lock().get_mut(task_id) {
                t.phase = DownloadPhase::Paused;
                t.speed_bps = 0;
                t.eta_secs = None;
            }
            true
        } else {
            false
        };
        if ok {
            self.persist_locked();
        }
        ok
    }

    pub fn cancel(&self, task_id: &str) -> bool {
        let ok = if let Some(ctl) = self.controls.lock().get(task_id) {
            ctl.request_cancel();
            if let Some(t) = self.tasks.lock().get_mut(task_id) {
                t.phase = DownloadPhase::Cancelled;
                t.speed_bps = 0;
                t.eta_secs = None;
            }
            true
        } else if let Some(t) = self.tasks.lock().get_mut(task_id) {
            let _ = fs::remove_file(&t.part_path);
            t.phase = DownloadPhase::Cancelled;
            t.speed_bps = 0;
            t.eta_secs = None;
            true
        } else {
            false
        };
        if ok {
            self.persist_locked();
        }
        ok
    }

    /// Spawn a background download using real WinHTTP Range transport.
    #[cfg(windows)]
    pub fn start_background(
        self: &Arc<Self>,
        req: DownloadRequest,
    ) -> Result<DownloadProgress> {
        ensure!(
            req.user_confirmed,
            "下载未启动：需用户显式确认来源、体积、许可证与目标目录后才能开始下载"
        );
        validate_safe_download_target(&req.url, &req.filename)?;
        validate_proxy_url(req.proxy_url.as_deref())?;
        // Duplicate active download guard.
        {
            let tasks = self.tasks.lock();
            if tasks.values().any(|t| {
                t.phase == DownloadPhase::Downloading
                    && (t.url == req.url || t.filename == req.filename)
            }) {
                bail!("相同模型文件正在下载中，请勿重复启动");
            }
        }
        let dest_path = req.dest_dir.join(&req.filename);
        let part_path = req.dest_dir.join(format!("{}.part", req.filename));
        let existing = fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);
        let progress = DownloadProgress {
            task_id: req.task_id.clone(),
            url: req.url.clone(),
            filename: req.filename.clone(),
            dest_path: dest_path.to_string_lossy().into_owned(),
            part_path: part_path.to_string_lossy().into_owned(),
            source: req.source,
            phase: DownloadPhase::Downloading,
            downloaded_bytes: existing,
            total_bytes: req.expected_bytes,
            speed_bps: 0,
            eta_secs: None,
            sha256_verified: false,
            error: None,
        };
        self.tasks.lock().insert(req.task_id.clone(), progress.clone());
        self.requests.lock().insert(req.task_id.clone(), req.clone());
        self.persist_locked();

        let mgr = self.clone();
        std::thread::Builder::new()
            .name(format!("mn-dl-{}", &req.task_id.chars().take(8).collect::<String>()))
            .spawn(move || {
                let mut tx = WinHttpRangeTransport;
                let _ = mgr.run_download(&req, &mut tx);
            })?;
        Ok(progress)
    }

    #[cfg(windows)]
    pub fn resume_background(self: &Arc<Self>, task_id: &str) -> Result<DownloadProgress> {
        let req = self
            .requests
            .lock()
            .get(task_id)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("未找到可续传的任务请求: {task_id}"))?;
        self.start_background(req)
    }

    /// Execute a confirmed download synchronously with Range resume, pause/cancel,
    /// disk free-space check, `.part` append, SHA-256 verification, and atomic rename.
    pub fn run_download<T: RangeStreamTransport>(
        &self,
        req: &DownloadRequest,
        transport: &mut T,
    ) -> Result<DownloadProgress> {
        ensure!(
            req.user_confirmed,
            "下载未启动：需用户显式确认来源、体积、许可证与目标目录后才能开始下载"
        );
        validate_safe_download_target(&req.url, &req.filename)?;
        validate_proxy_url(req.proxy_url.as_deref())?;
        fs::create_dir_all(&req.dest_dir)
            .with_context(|| format!("无法创建下载目录: {}", req.dest_dir.display()))?;

        let dest_path = req.dest_dir.join(&req.filename);
        let part_path = req.dest_dir.join(format!("{}.part", req.filename));
        let existing = fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);
        let remaining = req.expected_bytes.saturating_sub(existing);
        if remaining > 0 {
            precheck_disk_space(&req.dest_dir, remaining)?;
        }

        let control = DownloadControl::default();
        self.controls.lock().insert(req.task_id.clone(), control.clone());
        let t_start = std::time::Instant::now();
        let mut progress = DownloadProgress {
            task_id: req.task_id.clone(),
            url: req.url.clone(),
            filename: req.filename.clone(),
            dest_path: dest_path.to_string_lossy().into_owned(),
            part_path: part_path.to_string_lossy().into_owned(),
            source: req.source,
            phase: DownloadPhase::Downloading,
            downloaded_bytes: existing,
            total_bytes: req.expected_bytes,
            speed_bps: 0,
            eta_secs: None,
            sha256_verified: false,
            error: None,
        };
        self.tasks.lock().insert(req.task_id.clone(), progress.clone());
        self.requests.lock().insert(req.task_id.clone(), req.clone());
        self.persist_locked();

        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&part_path)
            .with_context(|| format!("无法打开续传临时文件: {}", part_path.display()))?;

        let dynamic_total = std::sync::atomic::AtomicU64::new(progress.total_bytes);
        let fetch_res = transport.fetch_from_with_meta(
            &req.url,
            existing,
            req.proxy_url.as_deref(),
            &control,
            &mut |remote_total| {
                if dynamic_total.load(Ordering::Relaxed) == 0 && remote_total > 0 {
                    let rem = remote_total.saturating_sub(existing);
                    if rem > 0 {
                        precheck_disk_space(&req.dest_dir, rem)?;
                    }
                    dynamic_total.store(remote_total, Ordering::Relaxed);
                    if let Some(slot) = self.tasks.lock().get_mut(&req.task_id) {
                        slot.total_bytes = remote_total;
                    }
                }
                Ok(())
            },
            &mut |chunk| {
                file.write_all(chunk)?;
                progress.downloaded_bytes = progress.downloaded_bytes.saturating_add(chunk.len() as u64);
                let cur_total = dynamic_total.load(Ordering::Relaxed);
                let elapsed = t_start.elapsed().as_secs_f64().max(0.001);
                let delta = progress.downloaded_bytes.saturating_sub(existing);
                let speed = (delta as f64 / elapsed) as u64;
                progress.speed_bps = speed;
                progress.eta_secs = if speed > 0 && cur_total > progress.downloaded_bytes {
                    Some((cur_total - progress.downloaded_bytes) / speed)
                } else {
                    None
                };
                if let Some(slot) = self.tasks.lock().get_mut(&req.task_id) {
                    slot.total_bytes = cur_total;
                    slot.downloaded_bytes = progress.downloaded_bytes;
                    slot.speed_bps = progress.speed_bps;
                    slot.eta_secs = progress.eta_secs;
                }
                Ok(())
            },
        );
        progress.total_bytes = dynamic_total.load(Ordering::Relaxed);
        let _ = file.flush();
        drop(file);

        let completed = match fetch_res {
            Ok(done) => done,
            Err(e) => {
                progress.phase = DownloadPhase::Failed;
                progress.speed_bps = 0;
                progress.eta_secs = None;
                progress.error = Some(format!("下载中断（保留 .part 可续传）: {e}"));
                self.tasks.lock().insert(req.task_id.clone(), progress.clone());
                self.controls.lock().remove(&req.task_id);
                self.persist_locked();
                return Err(e);
            }
        };

        if control.is_cancelled() {
            let _ = fs::remove_file(&part_path);
            progress.phase = DownloadPhase::Cancelled;
            progress.speed_bps = 0;
            progress.eta_secs = None;
            self.tasks.lock().insert(req.task_id.clone(), progress.clone());
            self.controls.lock().remove(&req.task_id);
            self.persist_locked();
            return Ok(progress);
        }

        if control.is_paused() || !completed {
            progress.phase = DownloadPhase::Paused;
            progress.speed_bps = 0;
            progress.eta_secs = None;
            self.tasks.lock().insert(req.task_id.clone(), progress.clone());
            self.controls.lock().remove(&req.task_id);
            self.persist_locked();
            return Ok(progress);
        }

        if let Some(expected_sha) = req.expected_sha256.as_deref().filter(|s| !s.trim().is_empty()) {
            progress.phase = DownloadPhase::Verifying;
            self.tasks.lock().insert(req.task_id.clone(), progress.clone());
            self.persist_locked();
            if let Err(e) = verify_file_sha256(&part_path, expected_sha) {
                progress.phase = DownloadPhase::Failed;
                progress.speed_bps = 0;
                progress.eta_secs = None;
                progress.error = Some(e.to_string());
                self.tasks.lock().insert(req.task_id.clone(), progress.clone());
                self.controls.lock().remove(&req.task_id);
                self.persist_locked();
                return Err(e);
            }
            progress.sha256_verified = true;
        }

        if dest_path.exists() {
            let _ = fs::remove_file(&dest_path);
        }
        fs::rename(&part_path, &dest_path)
            .with_context(|| format!("重命名完成文件失败: {} -> {}", part_path.display(), dest_path.display()))?;
        progress.phase = DownloadPhase::Completed;
        progress.speed_bps = 0;
        progress.eta_secs = Some(0);
        self.tasks.lock().insert(req.task_id.clone(), progress.clone());
        self.controls.lock().remove(&req.task_id);
        self.persist_locked();
        Ok(progress)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FakeTransport {
        payload: Vec<u8>,
        pause_after: Option<usize>,
        last_offset: u64,
        fail_once: bool,
    }

    impl RangeStreamTransport for FakeTransport {
        fn fetch_from(
            &mut self,
            _url: &str,
            offset: u64,
            _proxy_url: Option<&str>,
            control: &DownloadControl,
            on_chunk: &mut dyn FnMut(&[u8]) -> Result<()>,
        ) -> Result<bool> {
            self.last_offset = offset;
            if self.fail_once {
                self.fail_once = false;
                bail!("network reset");
            }
            let start = offset as usize;
            let mut pos = start;
            while pos < self.payload.len() {
                if control.is_cancelled() || control.is_paused() {
                    return Ok(false);
                }
                let end = (pos + 4).min(self.payload.len());
                on_chunk(&self.payload[pos..end])?;
                pos = end;
                if self.pause_after.is_some_and(|limit| pos >= limit) {
                    control.request_pause();
                    return Ok(false);
                }
            }
            Ok(true)
        }
    }

    #[test]
    fn rejects_unconfirmed_and_pickle_downloads() {
        let dir = std::env::temp_dir().join(format!("maxnova-dl-sec-{}", uuid::Uuid::new_v4()));
        let mgr = DownloadManager::new();
        let mut tr = FakeTransport { payload: b"abc".to_vec(), pause_after: None, last_offset: 0, fail_once: false };
        let req = DownloadRequest {
            task_id: "t1".into(),
            catalog_id: None,
            source: DownloadSource::HuggingFace,
            url: "https://huggingface.co/test/model.gguf".into(),
            dest_dir: dir.clone(),
            filename: "model.gguf".into(),
            expected_bytes: 3,
            expected_sha256: None,
            proxy_url: None,
            user_confirmed: false,
        };
        assert!(mgr.run_download(&req, &mut tr).is_err());
        assert!(validate_safe_download_target("https://example.com/a.pkl", "a.pkl").is_err());
        assert!(validate_safe_download_target("https://example.com/modeling.py", "modeling.py").is_err());
        assert!(validate_safe_download_target("https://example.com/bad", "../escape.gguf").is_err());
        assert!(validate_safe_download_target("ftp://example.com/a.gguf", "a.gguf").is_err());
        assert!(validate_safe_download_target("https://example.com/a.gguf", "a.gguf").is_ok());
        assert!(validate_proxy_url(Some("http://127.0.0.1:7890")).is_ok());
        assert!(validate_proxy_url(Some("bad://proxy")).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn download_resumes_from_partial_recovers_and_verifies_sha256() {
        let dir = std::env::temp_dir().join(format!("maxnova-dl-res-{}", uuid::Uuid::new_v4()));
        let payload = b"hello-maxnova-range-resume-payload".to_vec();
        let expected_sha = hex::encode(Sha256::digest(&payload));
        let mgr = DownloadManager::new();
        let req = DownloadRequest {
            task_id: "t-resume".into(),
            catalog_id: Some("qwen4-35b-a3b-gguf-q4".into()),
            source: DownloadSource::ModelScope,
            url: "https://modelscope.cn/test/model.gguf".into(),
            dest_dir: dir.clone(),
            filename: "model.gguf".into(),
            expected_bytes: payload.len() as u64,
            expected_sha256: Some(expected_sha),
            proxy_url: None,
            user_confirmed: true,
        };

        // Pass 1: pause midway.
        let mut tr1 = FakeTransport { payload: payload.clone(), pause_after: Some(12), last_offset: 0, fail_once: false };
        let p1 = mgr.run_download(&req, &mut tr1).unwrap();
        assert_eq!(p1.phase, DownloadPhase::Paused);
        assert_eq!(p1.downloaded_bytes, 12);
        assert_eq!(build_range_header(p1.downloaded_bytes).as_deref(), Some("bytes=12-"));

        // Pass 2: transient network error preserves `.part`.
        let mut tr2 = FakeTransport { payload: payload.clone(), pause_after: None, last_offset: 0, fail_once: true };
        assert!(mgr.run_download(&req, &mut tr2).is_err());
        assert_eq!(tr2.last_offset, 12);
        assert_eq!(mgr.get("t-resume").unwrap().phase, DownloadPhase::Failed);

        // Pass 3: resume to completion with SHA-256 verification.
        let mut tr3 = FakeTransport { payload: payload.clone(), pause_after: None, last_offset: 0, fail_once: false };
        let p3 = mgr.run_download(&req, &mut tr3).unwrap();
        assert_eq!(tr3.last_offset, 12);
        assert_eq!(p3.phase, DownloadPhase::Completed);
        assert!(p3.sha256_verified);
        assert_eq!(fs::read(dir.join("model.gguf")).unwrap(), payload);
        assert!(!dir.join("model.gguf.part").exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn recommended_catalog_adapts_to_hardware_tier() {
        let low = recommended_catalog(32, false);
        assert!(!low.is_empty());
        assert!(low.iter().all(|i| !i.requires_rtx50_dgpu && i.min_ram_gib <= 32));

        let high = recommended_catalog(128, true);
        assert!(high.iter().any(|i| i.requires_rtx50_dgpu));
        assert!(high.iter().any(|i| i.id == "qwen3.8-flash-iq4xs-gguf"));
    }
}
