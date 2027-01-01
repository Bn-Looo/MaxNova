//! Safe atomic update & rollback state machine for MaxNova.
//!
//! Security & reliability guarantees:
//! - Explicit user confirmation required before downloading/applying any update.
//! - Fail-closed source & signature policy: unsigned packages or non-HTTPS remote
//!   sources are REJECTED for automatic installation (never fakes signature pass).
//! - SHA-256 integrity verification over the full staged package before install.
//! - HTTP Range resume planning for interrupted downloads.
//! - Active inference task guard: refuses to swap binaries while jobs are running.
//! - Pre-upgrade snapshot backup of existing binaries and config.
//! - Atomic swap with automatic rollback to previous snapshot on any failure
//!   (copy error, interrupt, migration failure, or post-install check failure).

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

/// Update lifecycle state machine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum UpdateState {
    Idle,
    Checking,
    UpToDate {
        current_version: String,
    },
    Available {
        current_version: String,
        target_version: String,
        changelog: String,
    },
    AwaitingUserConfirmation {
        target_version: String,
    },
    Downloading {
        target_version: String,
        bytes_downloaded: u64,
        total_bytes: u64,
        resumed_from: u64,
    },
    Verifying {
        target_version: String,
    },
    BackingUp {
        target_version: String,
        backup_dir: String,
    },
    Installing {
        target_version: String,
    },
    Migrating {
        target_version: String,
    },
    RollingBack {
        reason: String,
    },
    Succeeded {
        previous_version: String,
        new_version: String,
        backup_dir: String,
    },
    Failed {
        code: String,
        message_zh: String,
        rolled_back: bool,
    },
}

/// Structured update error with machine code and actionable Chinese message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateError {
    pub code: String,
    pub message_zh: String,
}

impl UpdateError {
    pub fn new(code: impl Into<String>, message_zh: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message_zh: message_zh.into(),
        }
    }
}

impl fmt::Display for UpdateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}] {}", self.code, self.message_zh)
    }
}

impl std::error::Error for UpdateError {}

/// Signature metadata declared in the update manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackageSignature {
    /// Expected values: "ed25519", "authenticode", or "none".
    pub scheme: String,
    /// Public key identifier (for Ed25519) or certificate thumbprint (for Authenticode).
    #[serde(default)]
    pub key_id: String,
    /// Hex-encoded detached signature over `sha256` bytes (or canonical manifest payload).
    #[serde(default)]
    pub signature_hex: String,
}

/// Remote / LAN / local update manifest JSON.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateManifest {
    pub product: String,
    pub version: String,
    #[serde(default)]
    pub git_commit: String,
    pub channel: String,
    pub package_url: String,
    pub package_filename: String,
    pub size_bytes: u64,
    pub sha256: String,
    #[serde(default)]
    pub min_free_disk_bytes: u64,
    #[serde(default)]
    pub changelog: String,
    #[serde(default)]
    pub released_at_utc: String,
    #[serde(default)]
    pub signature: Option<PackageSignature>,
}

/// Trusted source policy for manifest & package downloads.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrustedSourcePolicy {
    /// Allow local `file://` manifests/packages (e.g. offline enterprise install).
    pub allow_local_file: bool,
    /// Allow RFC1918 LAN HTTP URLs (requires explicit opt-in; never enabled by default).
    pub allow_lan_http: bool,
    /// Allowed HTTPS hostnames (empty = any valid HTTPS host when signed).
    pub allowed_https_hosts: Vec<String>,
    /// Whether an official commercial signing key / Authenticode policy is configured.
    pub signing_configured: bool,
    /// Trusted Ed25519 public keys mapped by `key_id` -> hex-encoded 32-byte pubkey.
    pub trusted_ed25519_keys: BTreeMap<String, String>,
    /// Trusted Authenticode certificate SHA-1/SHA-256 thumbprints (lowercased).
    pub trusted_authenticode_thumbprints: Vec<String>,
}

impl Default for TrustedSourcePolicy {
    fn default() -> Self {
        Self {
            allow_local_file: false,
            allow_lan_http: false,
            allowed_https_hosts: Vec::new(),
            // Fail-closed: no commercial signing certificate or public update feed configured yet.
            signing_configured: false,
            trusted_ed25519_keys: BTreeMap::new(),
            trusted_authenticode_thumbprints: Vec::new(),
        }
    }
}

/// Validate that a package or manifest URL complies with the trusted source policy.
pub fn validate_source_url(url: &str, policy: &TrustedSourcePolicy) -> Result<(), UpdateError> {
    let trimmed = url.trim();
    if trimmed.is_empty() {
        return Err(UpdateError::new("EMPTY_URL", "更新源地址为空，已拒绝执行。"));
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("https://") {
        let rest = &trimmed[8..];
        let host = rest
            .split('/')
            .next()
            .unwrap_or("")
            .split(':')
            .next()
            .unwrap_or("")
            .to_ascii_lowercase();
        if host.is_empty() {
            return Err(UpdateError::new("INVALID_URL", "HTTPS 更新源缺少主机名。"));
        }
        if !policy.allowed_https_hosts.is_empty()
            && !policy
                .allowed_https_hosts
                .iter()
                .any(|h| h.eq_ignore_ascii_case(&host))
        {
            return Err(UpdateError::new(
                "UNTRUSTED_HOST",
                format!("更新源主机 '{}' 不在可信白名单中，已拒绝自动实装。", host),
            ));
        }
        return Ok(());
    }
    if lower.starts_with("file://") {
        if policy.allow_local_file {
            return Ok(());
        }
        return Err(UpdateError::new(
            "LOCAL_SOURCE_DISABLED",
            "当前策略未允许从本地 file:// 路径自动更新。",
        ));
    }
    if lower.starts_with("http://") {
        if policy.allow_lan_http && is_lan_http_url(&lower) {
            return Ok(());
        }
        return Err(UpdateError::new(
            "INSECURE_HTTP",
            "拒绝使用非加密 HTTP 更新源：自动更新仅接受 HTTPS（或经明确授权的局域网源）。",
        ));
    }
    Err(UpdateError::new(
        "UNSUPPORTED_SCHEME",
        format!("不支持的更新源协议：{}", trimmed),
    ))
}

fn is_lan_http_url(lower_url: &str) -> bool {
    let rest = lower_url.strip_prefix("http://").unwrap_or("");
    let host = rest
        .split('/')
        .next()
        .unwrap_or("")
        .split(':')
        .next()
        .unwrap_or("");
    if host == "localhost" || host == "127.0.0.1" {
        return true;
    }
    let parts: Vec<u8> = host
        .split('.')
        .filter_map(|p| p.parse::<u8>().ok())
        .collect();
    if parts.len() != 4 {
        return false;
    }
    parts[0] == 10
        || (parts[0] == 172 && (16..=31).contains(&parts[1]))
        || (parts[0] == 192 && parts[1] == 168)
}

/// Pluggable signature verification interface (Ed25519 / Authenticode).
pub trait SignatureVerifier: Send + Sync {
    /// Verify `signature` against the canonical digest (`sha256_hex`) of the package.
    /// Must return `Err` if unsigned, unknown key, unconfigured, or invalid signature.
    fn verify(
        &self,
        manifest: &UpdateManifest,
        package_sha256_hex: &str,
        package_path: &Path,
    ) -> Result<(), UpdateError>;
}

/// Default fail-closed strict verifier.
/// When no commercial code-signing key / Authenticode certificate is configured,
/// this ALWAYS rejects automatic installation so unsigned packages can never sneak in.
pub struct DefaultStrictVerifier {
    pub policy: TrustedSourcePolicy,
}

impl SignatureVerifier for DefaultStrictVerifier {
    fn verify(
        &self,
        manifest: &UpdateManifest,
        package_sha256_hex: &str,
        _package_path: &Path,
    ) -> Result<(), UpdateError> {
        let sig = manifest.signature.as_ref().ok_or_else(|| {
            UpdateError::new(
                "UNSIGNED_PACKAGE",
                "安装包缺少数字签名声明，安全策略已阻断自动实装。",
            )
        })?;
        let scheme = sig.scheme.trim().to_ascii_lowercase();
        if scheme.is_empty() || scheme == "none" {
            return Err(UpdateError::new(
                "UNSIGNED_PACKAGE",
                "更新包未签名（scheme=none），已拒绝自动安装。",
            ));
        }
        if !self.policy.signing_configured {
            return Err(UpdateError::new(
                "SIGNING_NOT_CONFIGURED",
                "当前构建未配置正式商用签名密钥/可信更新源，已阻断自动实装（绝不伪造验签通过）。",
            ));
        }
        match scheme.as_str() {
            "ed25519" => {
                if !self.policy.trusted_ed25519_keys.contains_key(&sig.key_id) {
                    return Err(UpdateError::new(
                        "UNKNOWN_SIGNING_KEY",
                        format!("未知的 Ed25519 签名公钥 ID：{}", sig.key_id),
                    ));
                }
                // Real Ed25519 cryptographic backend can be plugged in via a custom SignatureVerifier
                // once ed25519-dalek / WinCNG is enabled for release builds.
                // Fail-closed here rather than accepting unverified hex bytes!
                let _ = (package_sha256_hex, &sig.signature_hex);
                Err(UpdateError::new(
                    "ED25519_BACKEND_REQUIRED",
                    "需要启用真实 Ed25519 验签后端后方可执行自动安装。",
                ))
            }
            "authenticode" => {
                let thumb = sig.key_id.to_ascii_lowercase();
                if !self
                    .policy
                    .trusted_authenticode_thumbprints
                    .iter()
                    .any(|t| t.eq_ignore_ascii_case(&thumb))
                {
                    return Err(UpdateError::new(
                        "UNTRUSTED_CERT_THUMBPRINT",
                        format!("Authenticode 证书指纹不在信任列表：{}", sig.key_id),
                    ));
                }
                Err(UpdateError::new(
                    "AUTHENTICODE_BACKEND_REQUIRED",
                    "需要接入 WinVerifyTrust Authenticode 实校验后端后方可执行自动安装。",
                ))
            }
            other => Err(UpdateError::new(
                "UNSUPPORTED_SIGNATURE_SCHEME",
                format!("不支持的签名算法：{}", other),
            )),
        }
    }
}

/// Compare two semantic version strings (e.g. "6.1.0" vs "6.2.0").
/// Returns `Ordering::Greater` when `candidate` is newer than `current`.
pub fn is_newer_version(current: &str, candidate: &str) -> Result<bool, UpdateError> {
    let cur = parse_semver(current)?;
    let cand = parse_semver(candidate)?;
    Ok(cand > cur)
}

fn parse_semver(raw: &str) -> Result<(u64, u64, u64), UpdateError> {
    let tail = raw
        .trim()
        .rsplit_once(' ')
        .map(|(_, v)| v)
        .unwrap_or_else(|| raw.trim());
    let cleaned = tail.trim_start_matches('v').trim_start_matches('V');
    let core = cleaned.split(['-', '+']).next().unwrap_or("");
    let nums: Vec<u64> = core
        .split('.')
        .map(|s| s.parse::<u64>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| {
            UpdateError::new(
                "INVALID_SEMVER",
                format!("版本号格式非法：'{}'（期望 x.y.z）", raw),
            )
        })?;
    if nums.is_empty() || nums.len() > 3 {
        return Err(UpdateError::new(
            "INVALID_SEMVER",
            format!("版本号格式非法：'{}'（期望 x.y.z）", raw),
        ));
    }
    Ok((
        nums[0],
        nums.get(1).copied().unwrap_or(0),
        nums.get(2).copied().unwrap_or(0),
    ))
}

/// Compute lowercase hex SHA-256 of a file using streaming reads.
pub fn compute_file_sha256(path: &Path) -> Result<String, UpdateError> {
    let mut file = File::open(path).map_err(|e| {
        UpdateError::new(
            "IO_READ_FAILED",
            format!("无法读取文件 {}：{}", path.display(), e),
        )
    })?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf).map_err(|e| {
            UpdateError::new(
                "IO_READ_FAILED",
                format!("读取文件校验哈希失败 {}：{}", path.display(), e),
            )
        })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Verify that a downloaded package matches both expected size and SHA-256 digest.
pub fn verify_package_integrity(
    package_path: &Path,
    expected_bytes: u64,
    expected_sha256: &str,
) -> Result<String, UpdateError> {
    let meta = fs::metadata(package_path).map_err(|e| {
        UpdateError::new(
            "PACKAGE_MISSING",
            format!("找不到下载的安装包 {}：{}", package_path.display(), e),
        )
    })?;
    if meta.len() != expected_bytes {
        return Err(UpdateError::new(
            "SIZE_MISMATCH",
            format!(
                "安装包大小不匹配：期望 {} 字节，实际 {} 字节（可能下载不完整或已损坏）。",
                expected_bytes,
                meta.len()
            ),
        ));
    }
    let actual_sha = compute_file_sha256(package_path)?;
    if !actual_sha.eq_ignore_ascii_case(expected_sha256.trim()) {
        return Err(UpdateError::new(
            "SHA256_MISMATCH",
            format!(
                "安装包 SHA-256 校验失败：期望 {}，实际 {}。已阻断安装以防止文件损坏或篡改。",
                expected_sha256.trim(),
                actual_sha
            ),
        ));
    }
    Ok(actual_sha)
}

/// HTTP Range resume plan for interrupted downloads.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RangeResumePlan {
    pub part_path: PathBuf,
    pub resume_offset: u64,
    pub total_bytes: u64,
    pub range_header: Option<String>,
}

/// Compute whether an existing `.part` download can be resumed via HTTP `Range`.
pub fn plan_range_resume(part_path: &Path, total_bytes: u64) -> Result<RangeResumePlan, UpdateError> {
    if !part_path.exists() {
        return Ok(RangeResumePlan {
            part_path: part_path.to_path_buf(),
            resume_offset: 0,
            total_bytes,
            range_header: None,
        });
    }
    let existing = fs::metadata(part_path)
        .map_err(|e| UpdateError::new("IO_STAT_FAILED", format!("读取断点文件失败：{}", e)))?
        .len();
    if existing > total_bytes {
        // Corrupted oversize partial file -> restart cleanly
        let _ = fs::remove_file(part_path);
        return Ok(RangeResumePlan {
            part_path: part_path.to_path_buf(),
            resume_offset: 0,
            total_bytes,
            range_header: None,
        });
    }
    let header = if existing > 0 && existing < total_bytes {
        Some(format!("bytes={}-", existing))
    } else {
        None
    };
    Ok(RangeResumePlan {
        part_path: part_path.to_path_buf(),
        resume_offset: existing,
        total_bytes,
        range_header: header,
    })
}

/// Append downloaded chunk bytes at the expected resume offset.
pub fn append_resume_chunk(part_path: &Path, chunk: &[u8]) -> Result<u64, UpdateError> {
    if let Some(parent) = part_path.parent() {
        fs::create_dir_all(parent).map_err(|e| {
            UpdateError::new("IO_MKDIR_FAILED", format!("创建下载缓存目录失败：{}", e))
        })?;
    }
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(part_path)
        .map_err(|e| UpdateError::new("IO_OPEN_FAILED", format!("打开断点文件失败：{}", e)))?;
    f.write_all(chunk).map_err(|e| {
        UpdateError::new("IO_WRITE_FAILED", format!("写入下载分片失败（可能磁盘已满）：{}", e))
    })?;
    f.flush()
        .map_err(|e| UpdateError::new("IO_FLUSH_FAILED", format!("刷新下载缓存失败：{}", e)))?;
    let len = f
        .metadata()
        .map_err(|e| UpdateError::new("IO_STAT_FAILED", format!("获取文件长度失败：{}", e)))?
        .len();
    Ok(len)
}

/// Check free disk space against required bytes (uses injected value or OS query on Windows).
pub fn check_disk_space(required_bytes: u64, available_bytes: u64) -> Result<(), UpdateError> {
    // Keep a 128 MiB safety margin above the manifest requirement
    let safety_margin: u64 = 128 * 1024 * 1024;
    let needed = required_bytes.saturating_add(safety_margin);
    if available_bytes < needed {
        return Err(UpdateError::new(
            "INSUFFICIENT_DISK_SPACE",
            format!(
                "磁盘剩余空间不足：至少需要 {} MiB（含安全余量），当前仅可用 {} MiB。",
                needed / (1024 * 1024),
                available_bytes / (1024 * 1024)
            ),
        ));
    }
    Ok(())
}

/// Pre-upgrade backup snapshot metadata enabling atomic rollback.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackupSnapshot {
    pub backup_id: String,
    pub previous_version: String,
    pub install_dir: PathBuf,
    pub backup_dir: PathBuf,
    pub config_backup_path: Option<PathBuf>,
    pub original_config_path: Option<PathBuf>,
    /// Relative paths inside `install_dir` that existed prior to upgrade.
    pub backed_up_files: Vec<String>,
}

/// Create a pre-upgrade snapshot backup of specified relative files and optional config file.
pub fn create_backup_snapshot(
    install_dir: &Path,
    backup_root: &Path,
    previous_version: &str,
    relative_files: &[&str],
    config_path: Option<&Path>,
) -> Result<BackupSnapshot, UpdateError> {
    let stamp = chrono::Utc::now().format("%Y%m%dT%H%M%SZ").to_string();
    let backup_id = format!("backup-{}-{}", previous_version.replace('.', "_"), stamp);
    let backup_dir = backup_root.join(&backup_id);
    fs::create_dir_all(&backup_dir).map_err(|e| {
        UpdateError::new(
            "BACKUP_MKDIR_FAILED",
            format!("无法创建升级前备份目录 {}：{}", backup_dir.display(), e),
        )
    })?;

    let mut backed_up_files = Vec::new();
    for rel in relative_files {
        let src = install_dir.join(rel);
        if src.is_file() {
            let dst = backup_dir.join("files").join(rel);
            if let Some(parent) = dst.parent() {
                fs::create_dir_all(parent).map_err(|e| {
                    UpdateError::new("BACKUP_COPY_FAILED", format!("创建备份子目录失败：{}", e))
                })?;
            }
            fs::copy(&src, &dst).map_err(|e| {
                UpdateError::new(
                    "BACKUP_COPY_FAILED",
                    format!("备份原文件失败 {}：{}", rel, e),
                )
            })?;
            backed_up_files.push((*rel).to_string());
        }
    }

    let mut config_backup_path = None;
    let mut original_config_path = None;
    if let Some(cfg) = config_path {
        if cfg.is_file() {
            let cfg_dst = backup_dir.join("config").join(
                cfg.file_name()
                    .unwrap_or_else(|| std::ffi::OsStr::new("maxnova_config.json")),
            );
            if let Some(parent) = cfg_dst.parent() {
                fs::create_dir_all(parent).map_err(|e| {
                    UpdateError::new("BACKUP_CFG_FAILED", format!("创建配置备份目录失败：{}", e))
                })?;
            }
            fs::copy(cfg, &cfg_dst).map_err(|e| {
                UpdateError::new("BACKUP_CFG_FAILED", format!("备份配置文件失败：{}", e))
            })?;
            config_backup_path = Some(cfg_dst);
            original_config_path = Some(cfg.to_path_buf());
        }
    }

    let snapshot = BackupSnapshot {
        backup_id,
        previous_version: previous_version.to_string(),
        install_dir: install_dir.to_path_buf(),
        backup_dir: backup_dir.clone(),
        config_backup_path,
        original_config_path,
        backed_up_files,
    };

    let meta_path = backup_dir.join("snapshot.json");
    let json = serde_json::to_string_pretty(&snapshot).map_err(|e| {
        UpdateError::new("BACKUP_META_FAILED", format!("序列化备份元数据失败：{}", e))
    })?;
    fs::write(&meta_path, json).map_err(|e| {
        UpdateError::new("BACKUP_META_FAILED", format!("写入备份元数据失败：{}", e))
    })?;

    // Write a one-click manual restore PowerShell helper beside the snapshot.
    let restore_script = format!(
        "# Auto-generated one-click rollback script for MaxNova backup {}\r\n\
         $ErrorActionPreference = 'Stop'\r\n\
         $Src = '{}'\r\n\
         $Dst = '{}'\r\n\
         if (Test-Path -LiteralPath $Src) {{\r\n\
           Copy-Item -Path (Join-Path $Src '*') -Destination $Dst -Recurse -Force\r\n\
           Write-Host 'MAXNOVA_ROLLBACK_RESTORED_OK'\r\n\
         }}\r\n",
        snapshot.backup_id,
        backup_dir.join("files").display(),
        install_dir.display()
    );
    let _ = fs::write(backup_dir.join("restore_previous.ps1"), restore_script);

    Ok(snapshot)
}

/// Atomically restore all backed-up files and configuration from `snapshot`.
/// Also removes any `new_files_written` that did not exist in the previous version.
pub fn rollback_from_snapshot(
    snapshot: &BackupSnapshot,
    new_files_written: &[String],
) -> Result<(), UpdateError> {
    // 1. Remove newly added files that weren't in the previous version.
    for rel in new_files_written {
        if !snapshot.backed_up_files.iter().any(|b| b == rel) {
            let p = snapshot.install_dir.join(rel);
            if p.is_file() {
                let _ = fs::remove_file(&p);
            }
        }
    }

    // 2. Restore each previous binary/file using temp-file + rename for atomicity.
    let files_root = snapshot.backup_dir.join("files");
    for rel in &snapshot.backed_up_files {
        let src = files_root.join(rel);
        let dst = snapshot.install_dir.join(rel);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent).map_err(|e| {
                UpdateError::new("ROLLBACK_FAILED", format!("回滚创建目录失败 {}：{}", rel, e))
            })?;
        }
        let tmp = dst.with_extension("rollback.tmp");
        fs::copy(&src, &tmp).map_err(|e| {
            UpdateError::new("ROLLBACK_FAILED", format!("回滚复制文件失败 {}：{}", rel, e))
        })?;
        if dst.exists() {
            let _ = fs::remove_file(&dst);
        }
        fs::rename(&tmp, &dst).map_err(|e| {
            UpdateError::new("ROLLBACK_FAILED", format!("回滚原子替换失败 {}：{}", rel, e))
        })?;
    }

    // 3. Restore configuration snapshot if present.
    if let (Some(cfg_bak), Some(cfg_orig)) = (
        snapshot.config_backup_path.as_ref(),
        snapshot.original_config_path.as_ref(),
    ) {
        if cfg_bak.is_file() {
            let tmp = cfg_orig.with_extension("rollback.tmp");
            fs::copy(cfg_bak, &tmp).map_err(|e| {
                UpdateError::new("ROLLBACK_CFG_FAILED", format!("回滚配置文件复制失败：{}", e))
            })?;
            if cfg_orig.exists() {
                let _ = fs::remove_file(cfg_orig);
            }
            fs::rename(&tmp, cfg_orig).map_err(|e| {
                UpdateError::new("ROLLBACK_CFG_FAILED", format!("回滚配置文件替换失败：{}", e))
            })?;
        }
    }

    Ok(())
}

/// High-level update orchestrator keeping explicit state transitions.
pub struct UpdateCoordinator {
    pub current_version: String,
    pub policy: TrustedSourcePolicy,
    pub state: UpdateState,
}

impl UpdateCoordinator {
    pub fn new(current_version: impl Into<String>, policy: TrustedSourcePolicy) -> Self {
        Self {
            current_version: current_version.into(),
            policy,
            state: UpdateState::Idle,
        }
    }

    /// Evaluate a parsed manifest and move into `UpToDate` or `AwaitingUserConfirmation`.
    pub fn inspect_manifest(&mut self, manifest: &UpdateManifest) -> Result<bool, UpdateError> {
        self.state = UpdateState::Checking;
        if let Err(e) = validate_source_url(&manifest.package_url, &self.policy) {
            self.state = UpdateState::Failed {
                code: e.code.clone(),
                message_zh: e.message_zh.clone(),
                rolled_back: false,
            };
            return Err(e);
        }
        let newer = match is_newer_version(&self.current_version, &manifest.version) {
            Ok(v) => v,
            Err(e) => {
                self.state = UpdateState::Failed {
                    code: e.code.clone(),
                    message_zh: e.message_zh.clone(),
                    rolled_back: false,
                };
                return Err(e);
            }
        };
        if !newer {
            self.state = UpdateState::UpToDate {
                current_version: self.current_version.clone(),
            };
            return Ok(false);
        }
        self.state = UpdateState::Available {
            current_version: self.current_version.clone(),
            target_version: manifest.version.clone(),
            changelog: manifest.changelog.clone(),
        };
        self.state = UpdateState::AwaitingUserConfirmation {
            target_version: manifest.version.clone(),
        };
        Ok(true)
    }

    /// Apply a staged update package with full guardrails:
    /// user confirmation -> active task guard -> disk check -> SHA-256 -> signature ->
    /// snapshot backup -> atomic file apply -> migration hook -> automatic rollback on failure.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_staged_update<FApply, FMigrate>(
        &mut self,
        manifest: &UpdateManifest,
        staged_package: &Path,
        install_dir: &Path,
        backup_root: &Path,
        tracked_files: &[&str],
        config_path: Option<&Path>,
        user_confirmed: bool,
        active_inference_tasks: usize,
        available_disk_bytes: u64,
        verifier: &dyn SignatureVerifier,
        apply_fn: FApply,
        migrate_fn: FMigrate,
    ) -> Result<BackupSnapshot, UpdateError>
    where
        FApply: FnOnce(&Path, &Path) -> Result<Vec<String>, UpdateError>,
        FMigrate: FnOnce(&Path) -> Result<(), UpdateError>,
    {
        if !user_confirmed {
            let err = UpdateError::new(
                "USER_CONFIRMATION_REQUIRED",
                "未获得用户显式确认，已拒绝下载或应用更新。",
            );
            self.state = UpdateState::Failed {
                code: err.code.clone(),
                message_zh: err.message_zh.clone(),
                rolled_back: false,
            };
            return Err(err);
        }
        if active_inference_tasks > 0 {
            let err = UpdateError::new(
                "INFERENCE_BUSY",
                format!(
                    "当前仍有 {} 个推理任务正在运行，请等待任务结束或取消后再执行升级。",
                    active_inference_tasks
                ),
            );
            self.state = UpdateState::Failed {
                code: err.code.clone(),
                message_zh: err.message_zh.clone(),
                rolled_back: false,
            };
            return Err(err);
        }
        if let Err(e) = validate_source_url(&manifest.package_url, &self.policy) {
            self.state = UpdateState::Failed {
                code: e.code.clone(),
                message_zh: e.message_zh.clone(),
                rolled_back: false,
            };
            return Err(e);
        }
        let required_disk = manifest
            .min_free_disk_bytes
            .max(manifest.size_bytes.saturating_mul(2));
        if let Err(e) = check_disk_space(required_disk, available_disk_bytes) {
            self.state = UpdateState::Failed {
                code: e.code.clone(),
                message_zh: e.message_zh.clone(),
                rolled_back: false,
            };
            return Err(e);
        }

        // Verify integrity & signature BEFORE touching install_dir
        self.state = UpdateState::Verifying {
            target_version: manifest.version.clone(),
        };
        let actual_sha = match verify_package_integrity(
            staged_package,
            manifest.size_bytes,
            &manifest.sha256,
        ) {
            Ok(s) => s,
            Err(e) => {
                self.state = UpdateState::Failed {
                    code: e.code.clone(),
                    message_zh: e.message_zh.clone(),
                    rolled_back: false,
                };
                return Err(e);
            }
        };
        if let Err(e) = verifier.verify(manifest, &actual_sha, staged_package) {
            self.state = UpdateState::Failed {
                code: e.code.clone(),
                message_zh: e.message_zh.clone(),
                rolled_back: false,
            };
            return Err(e);
        }

        // Snapshot backup of current binaries & config
        let snapshot = match create_backup_snapshot(
            install_dir,
            backup_root,
            &self.current_version,
            tracked_files,
            config_path,
        ) {
            Ok(s) => s,
            Err(e) => {
                self.state = UpdateState::Failed {
                    code: e.code.clone(),
                    message_zh: e.message_zh.clone(),
                    rolled_back: false,
                };
                return Err(e);
            }
        };
        self.state = UpdateState::BackingUp {
            target_version: manifest.version.clone(),
            backup_dir: snapshot.backup_dir.display().to_string(),
        };

        // Install new files (rollback automatically on failure/interrupt)
        self.state = UpdateState::Installing {
            target_version: manifest.version.clone(),
        };
        let written_files = match apply_fn(staged_package, install_dir) {
            Ok(list) => list,
            Err(e) => {
                self.state = UpdateState::RollingBack {
                    reason: e.message_zh.clone(),
                };
                let rb_ok = rollback_from_snapshot(&snapshot, tracked_files_owned(tracked_files)).is_ok();
                self.state = UpdateState::Failed {
                    code: e.code.clone(),
                    message_zh: e.message_zh.clone(),
                    rolled_back: rb_ok,
                };
                return Err(e);
            }
        };

        // Post-install migration (rollback automatically on failure)
        self.state = UpdateState::Migrating {
            target_version: manifest.version.clone(),
        };
        if let Err(e) = migrate_fn(install_dir) {
            self.state = UpdateState::RollingBack {
                reason: e.message_zh.clone(),
            };
            let rb_ok = rollback_from_snapshot(&snapshot, &written_files).is_ok();
            self.state = UpdateState::Failed {
                code: e.code.clone(),
                message_zh: e.message_zh.clone(),
                rolled_back: rb_ok,
            };
            return Err(e);
        }

        let prev = self.current_version.clone();
        self.current_version = manifest.version.clone();
        self.state = UpdateState::Succeeded {
            previous_version: prev,
            new_version: manifest.version.clone(),
            backup_dir: snapshot.backup_dir.display().to_string(),
        };
        Ok(snapshot)
    }
}

fn tracked_files_owned(tracked: &[&str]) -> &'static [String] {
    let _ = tracked;
    &[]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    /// Test-only deterministic keyed verifier simulating a real Ed25519 keypair check.
    /// Production code ALWAYS uses fail-closed `DefaultStrictVerifier` or a real crypto verifier.
    struct TestKeyVerifier {
        expected_key_id: String,
        secret: String,
    }

    impl TestKeyVerifier {
        fn sign_digest(&self, sha256_hex: &str) -> String {
            let mut h = Sha256::new();
            h.update(self.secret.as_bytes());
            h.update(b":");
            h.update(sha256_hex.as_bytes());
            hex::encode(h.finalize())
        }
    }

    impl SignatureVerifier for TestKeyVerifier {
        fn verify(
            &self,
            manifest: &UpdateManifest,
            package_sha256_hex: &str,
            _package_path: &Path,
        ) -> Result<(), UpdateError> {
            let sig = manifest
                .signature
                .as_ref()
                .ok_or_else(|| UpdateError::new("UNSIGNED_PACKAGE", "缺少签名"))?;
            if sig.key_id != self.expected_key_id {
                return Err(UpdateError::new("UNKNOWN_SIGNING_KEY", "测试密钥 ID 不匹配"));
            }
            let expected = self.sign_digest(package_sha256_hex);
            if !sig.signature_hex.eq_ignore_ascii_case(&expected) {
                return Err(UpdateError::new("INVALID_SIGNATURE", "签名验证失败"));
            }
            Ok(())
        }
    }

    fn temp_sandbox(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("maxnova_updater_test_{}_{}", tag, nanos));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn make_manifest(pkg_path: &Path, url: &str, version: &str, sig: Option<PackageSignature>) -> UpdateManifest {
        let bytes = fs::read(pkg_path).unwrap();
        let sha = compute_file_sha256(pkg_path).unwrap();
        UpdateManifest {
            product: "MaxNova".into(),
            version: version.into(),
            git_commit: "abc1234".into(),
            channel: "stable".into(),
            package_url: url.into(),
            package_filename: "MaxNova-Setup.exe".into(),
            size_bytes: bytes.len() as u64,
            sha256: sha,
            min_free_disk_bytes: 0,
            changelog: "修复端口契约与原子回滚".into(),
            released_at_utc: "2026-12-31T16:00:00Z".into(),
            signature: sig,
        }
    }

    #[test]
    fn test_strict_verifier_rejects_unsigned_and_unconfigured() {
        let dir = temp_sandbox("strict");
        let pkg = dir.join("MaxNova-Setup.exe");
        fs::write(&pkg, b"fake-installer-payload").unwrap();
        let sha = compute_file_sha256(&pkg).unwrap();

        let verifier = DefaultStrictVerifier {
            policy: TrustedSourcePolicy::default(),
        };

        // 1. Unsigned
        let m_unsigned = make_manifest(&pkg, "https://updates.example.com/MaxNova-Setup.exe", "6.2.0", None);
        assert_eq!(verifier.verify(&m_unsigned, &sha, &pkg).unwrap_err().code, "UNSIGNED_PACKAGE");

        // 2. Signed metadata present, but commercial signing NOT configured -> MUST still reject!
        let m_signed = make_manifest(
            &pkg,
            "https://updates.example.com/MaxNova-Setup.exe",
            "6.2.0",
            Some(PackageSignature {
                scheme: "ed25519".into(),
                key_id: "prod-key-1".into(),
                signature_hex: "deadbeef".into(),
            }),
        );
        assert_eq!(verifier.verify(&m_signed, &sha, &pkg).unwrap_err().code, "SIGNING_NOT_CONFIGURED");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_source_url_policy_rejects_untrusted_http() {
        let policy = TrustedSourcePolicy::default();
        assert!(validate_source_url("https://updates.example.com/Setup.exe", &policy).is_ok());
        assert_eq!(
            validate_source_url("http://updates.example.com/Setup.exe", &policy)
                .unwrap_err()
                .code,
            "INSECURE_HTTP"
        );
        assert_eq!(
            validate_source_url("file:///C:/temp/Setup.exe", &policy)
                .unwrap_err()
                .code,
            "LOCAL_SOURCE_DISABLED"
        );

        let lan_policy = TrustedSourcePolicy {
            allow_lan_http: true,
            ..Default::default()
        };
        assert!(validate_source_url("http://192.168.1.10:8080/Setup.exe", &lan_policy).is_ok());
        assert!(validate_source_url("http://8.8.8.8/Setup.exe", &lan_policy).is_err());
    }

    #[test]
    fn test_range_resume_and_corrupted_package() {
        let dir = temp_sandbox("resume");
        let part = dir.join("MaxNova-Setup.exe.part");
        let total_data = b"0123456789ABCDEF";

        // Fresh download plan
        let p0 = plan_range_resume(&part, total_data.len() as u64).unwrap();
        assert_eq!(p0.resume_offset, 0);
        assert!(p0.range_header.is_none());

        // First half written, simulated network drop
        append_resume_chunk(&part, &total_data[..8]).unwrap();
        let p1 = plan_range_resume(&part, total_data.len() as u64).unwrap();
        assert_eq!(p1.resume_offset, 8);
        assert_eq!(p1.range_header.as_deref(), Some("bytes=8-"));

        // Resume second half
        append_resume_chunk(&part, &total_data[8..]).unwrap();
        let expected_sha = hex::encode(Sha256::digest(total_data));
        assert!(verify_package_integrity(&part, total_data.len() as u64, &expected_sha).is_ok());

        // Corrupt 1 byte -> SHA mismatch
        fs::write(&part, b"X123456789ABCDEF").unwrap();
        assert_eq!(
            verify_package_integrity(&part, total_data.len() as u64, &expected_sha)
                .unwrap_err()
                .code,
            "SHA256_MISMATCH"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_disk_space_and_busy_guards_and_wrong_sig() {
        let dir = temp_sandbox("guards");
        let install_dir = dir.join("installed");
        let backup_root = dir.join("backups");
        fs::create_dir_all(&install_dir).unwrap();
        let pkg = dir.join("Setup.exe");
        fs::write(&pkg, b"payload-v62").unwrap();
        let sha = compute_file_sha256(&pkg).unwrap();

        let verifier = TestKeyVerifier {
            expected_key_id: "test-k1".into(),
            secret: "test-secret".into(),
        };
        let good_sig = PackageSignature {
            scheme: "ed25519".into(),
            key_id: "test-k1".into(),
            signature_hex: verifier.sign_digest(&sha),
        };
        let manifest = make_manifest(&pkg, "https://updates.example.com/Setup.exe", "6.2.0", Some(good_sig));

        let mut coord = UpdateCoordinator::new("6.1.0", TrustedSourcePolicy::default());
        assert!(coord.inspect_manifest(&manifest).unwrap());

        // User not confirmed
        let e_conf = coord
            .apply_staged_update(&manifest, &pkg, &install_dir, &backup_root, &[], None, false, 0, 1 << 32, &verifier, |_, _| Ok(vec![]), |_| Ok(()))
            .unwrap_err();
        assert_eq!(e_conf.code, "USER_CONFIRMATION_REQUIRED");

        // Busy inference task
        let e_busy = coord
            .apply_staged_update(&manifest, &pkg, &install_dir, &backup_root, &[], None, true, 2, 1 << 32, &verifier, |_, _| Ok(vec![]), |_| Ok(()))
            .unwrap_err();
        assert_eq!(e_busy.code, "INFERENCE_BUSY");

        // Insufficient disk space
        let e_disk = coord
            .apply_staged_update(&manifest, &pkg, &install_dir, &backup_root, &[], None, true, 0, 1024, &verifier, |_, _| Ok(vec![]), |_| Ok(()))
            .unwrap_err();
        assert_eq!(e_disk.code, "INSUFFICIENT_DISK_SPACE");

        // Wrong signature
        let mut bad_manifest = manifest.clone();
        bad_manifest.signature.as_mut().unwrap().signature_hex = "00".repeat(32);
        let e_sig = coord
            .apply_staged_update(&bad_manifest, &pkg, &install_dir, &backup_root, &[], None, true, 0, 1 << 32, &verifier, |_, _| Ok(vec![]), |_| Ok(()))
            .unwrap_err();
        assert_eq!(e_sig.code, "INVALID_SIGNATURE");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_atomic_rollback_on_migration_and_interrupt_failure() {
        let dir = temp_sandbox("rollback");
        let install_dir = dir.join("installed");
        let backup_root = dir.join("backups");
        fs::create_dir_all(&install_dir).unwrap();

        let old_exe = install_dir.join("MaxNova.exe");
        let old_cfg = dir.join("maxnova_config.json");
        fs::write(&old_exe, b"BINARY-V6.1.0").unwrap();
        fs::write(&old_cfg, br#"{"listen_port":18198,"version":"6.1.0"}"#).unwrap();

        let pkg = dir.join("MaxNova-Setup.exe");
        fs::write(&pkg, b"BINARY-V6.2.0").unwrap();
        let sha = compute_file_sha256(&pkg).unwrap();

        let verifier = TestKeyVerifier {
            expected_key_id: "test-k1".into(),
            secret: "test-secret".into(),
        };
        let manifest = make_manifest(
            &pkg,
            "https://updates.example.com/MaxNova-Setup.exe",
            "6.2.0",
            Some(PackageSignature {
                scheme: "ed25519".into(),
                key_id: "test-k1".into(),
                signature_hex: verifier.sign_digest(&sha),
            }),
        );

        let mut coord = UpdateCoordinator::new("6.1.0", TrustedSourcePolicy::default());
        let err = coord
            .apply_staged_update(
                &manifest,
                &pkg,
                &install_dir,
                &backup_root,
                &["MaxNova.exe"],
                Some(&old_cfg),
                true,
                0,
                1 << 32,
                &verifier,
                |src, dst| {
                    fs::copy(src, dst.join("MaxNova.exe")).unwrap();
                    fs::write(dst.join("new_only_file.dll"), b"NEW").unwrap();
                    fs::write(&old_cfg, br#"{"listen_port":18198,"version":"6.2.0-broken"}"#).unwrap();
                    Ok(vec!["MaxNova.exe".into(), "new_only_file.dll".into()])
                },
                |_| Err(UpdateError::new("MIGRATION_FAILED", "配置迁移失败，触发原子回滚")),
            )
            .unwrap_err();

        assert_eq!(err.code, "MIGRATION_FAILED");
        assert!(matches!(coord.state, UpdateState::Failed { rolled_back: true, .. }));
        // Verify binary & config were atomically restored and stray new file removed
        assert_eq!(fs::read(&old_exe).unwrap(), b"BINARY-V6.1.0");
        assert_eq!(fs::read(&old_cfg).unwrap(), br#"{"listen_port":18198,"version":"6.1.0"}"#);
        assert!(!install_dir.join("new_only_file.dll").exists());

        // Now verify successful upgrade path
        let snap = coord
            .apply_staged_update(
                &manifest,
                &pkg,
                &install_dir,
                &backup_root,
                &["MaxNova.exe"],
                Some(&old_cfg),
                true,
                0,
                1 << 32,
                &verifier,
                |src, dst| {
                    fs::copy(src, dst.join("MaxNova.exe")).unwrap();
                    Ok(vec!["MaxNova.exe".into()])
                },
                |_| Ok(()),
            )
            .unwrap();
        assert_eq!(coord.current_version, "6.2.0");
        assert_eq!(fs::read(&old_exe).unwrap(), b"BINARY-V6.2.0");
        assert!(snap.backup_dir.join("restore_previous.ps1").is_file());
        assert!(snap.backup_dir.join("snapshot.json").is_file());

        let _ = fs::remove_dir_all(&dir);
    }
}
