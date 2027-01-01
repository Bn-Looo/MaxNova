//! Unified 6-step AI client adapter & diagnostics engine for MaxNova v6.2.
//!
//! Covers 8 major clients + DSH Go + generic OpenAI/Anthropic templates:
//!   1. DeepSeek Harness (`dsh`) — installed-aware, YAML surgical patch (`cordis.patch.yml`)
//!   2. DSH Go (`dsh_go`) — installed-aware, Flutter/host config detector
//!   3. WorkBuddy (`workbuddy`) — installed-aware, JSON array surgical patch (`models.json`)
//!   4. Alma (`alma`) — installed-aware, REST provider API (`localhost:23001/api/providers`)
//!   5. Cherry Studio (`cherry_studio`) — standard OpenAI-compatible JSON fixture
//!   6. OpenClaw (`openclaw`) — standard `~/.openclaw/openclaw.json` provider fixture
//!   7. Cline (`cline`) — standard OpenAI-compatible JSON settings fixture
//!   8. Roo Code (`roo_code`) — standard OpenAI-compatible JSON settings fixture
//!   9. Claude Code (`claude_code`) — Anthropic Messages (`~/.claude/settings.json` env block)
//!  10. Generic (`generic`) — cURL / env / OpenAI SDK / Anthropic SDK templates
//!
//! Security & safety invariants:
//! - Read-only inspection by default; mutations REQUIRE `confirmed == true`.
//! - Never destroys unrelated providers, API keys, hooks, comments, or user settings.
//! - Creates a timestamped `.maxnova.bak` backup with SHA-256 receipt before every write.
//! - Supports one-click lossless restore with SHA-256 integrity verification.
//! - Never prints, logs, or returns raw API keys/tokens (always redacted).
//! - Rejects non-loopback targets (`127.0.0.1` / `localhost` / `::1`) unless explicitly permitted.

use anyhow::{bail, Context, Result};
use chrono::Local;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use uuid::Uuid;

pub const DEFAULT_PROVIDER_ID: &str = "maxnova35b";
pub const DEFAULT_API_KEY_ENV: &str = "MAXNOVA35B_API_KEY";
pub const DEFAULT_LOCAL_KEY_PLACEHOLDER: &str = "local";
pub const DEFAULT_MAX_CONTEXT: u64 = 1_048_576;
pub const DEFAULT_MAX_OUTPUT_TOKENS: u64 = 8_192;
pub const MAXNOVA_BACKUP_MARKER: &str = ".maxnova.bak.";

/// Supported AI client families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClientId {
    Dsh,
    DshGo,
    WorkBuddy,
    Alma,
    CherryStudio,
    OpenClaw,
    Cline,
    RooCode,
    ClaudeCode,
    Generic,
}

impl ClientId {
    pub fn all() -> &'static [ClientId] {
        &[
            ClientId::Dsh,
            ClientId::DshGo,
            ClientId::WorkBuddy,
            ClientId::Alma,
            ClientId::CherryStudio,
            ClientId::OpenClaw,
            ClientId::Cline,
            ClientId::RooCode,
            ClientId::ClaudeCode,
            ClientId::Generic,
        ]
    }

    pub fn as_str(self) -> &'static str {
        match self {
            ClientId::Dsh => "dsh",
            ClientId::DshGo => "dsh_go",
            ClientId::WorkBuddy => "workbuddy",
            ClientId::Alma => "alma",
            ClientId::CherryStudio => "cherry_studio",
            ClientId::OpenClaw => "openclaw",
            ClientId::Cline => "cline",
            ClientId::RooCode => "roo_code",
            ClientId::ClaudeCode => "claude_code",
            ClientId::Generic => "generic",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            ClientId::Dsh => "DeepSeek Harness (DSH)",
            ClientId::DshGo => "DSH Go",
            ClientId::WorkBuddy => "WorkBuddy",
            ClientId::Alma => "Alma",
            ClientId::CherryStudio => "Cherry Studio",
            ClientId::OpenClaw => "OpenClaw",
            ClientId::Cline => "Cline",
            ClientId::RooCode => "Roo Code",
            ClientId::ClaudeCode => "Claude Code",
            ClientId::Generic => "通用 OpenAI/Anthropic 客户端",
        }
    }

    pub fn default_protocol(self) -> WireProtocol {
        match self {
            ClientId::ClaudeCode => WireProtocol::AnthropicMessages,
            _ => WireProtocol::OpenAiChat,
        }
    }
}

/// Wire protocol used when talking to MaxNova.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WireProtocol {
    OpenAiChat,
    OpenAiResponses,
    AnthropicMessages,
}

impl WireProtocol {
    pub fn as_str(self) -> &'static str {
        match self {
            WireProtocol::OpenAiChat => "openai-chat",
            WireProtocol::OpenAiResponses => "openai-responses",
            WireProtocol::AnthropicMessages => "anthropic-messages",
        }
    }
}

/// Desired MaxNova connection parameters for client configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdapterTarget {
    /// Loopback base URL, e.g. `http://127.0.0.1:18198/v1` (OpenAI) or `http://127.0.0.1:18198` (Anthropic).
    pub base_url: String,
    /// Active MaxNova HTTP port (single source of truth).
    pub active_port: u16,
    /// Exposed model ID, e.g. `Qwen4-35B-A3B-exl3-4.0bpw-hq`.
    pub model_id: String,
    /// Display label in client UI.
    pub model_name: String,
    /// Provider key (used by DSH, OpenClaw, Cherry Studio, Alma, etc.).
    pub provider_id: String,
    /// API key env var name (DSH `apiKeyEnv`).
    pub api_key_env: String,
    /// Placeholder key written only when client requires a non-empty string.
    pub api_key_placeholder: String,
    /// Context window tokens.
    pub max_context: u64,
    /// Maximum output tokens.
    pub max_output_tokens: u64,
    /// Protocol to configure.
    pub protocol: WireProtocol,
}

impl AdapterTarget {
    pub fn for_port(port: u16, model_id: impl Into<String>, protocol: WireProtocol) -> Self {
        let model_id = model_id.into();
        let base_url = match protocol {
            WireProtocol::AnthropicMessages => format!("http://127.0.0.1:{port}"),
            _ => format!("http://127.0.0.1:{port}/v1"),
        };
        Self {
            base_url,
            active_port: port,
            model_name: model_id.clone(),
            model_id,
            provider_id: DEFAULT_PROVIDER_ID.to_string(),
            api_key_env: DEFAULT_API_KEY_ENV.to_string(),
            api_key_placeholder: DEFAULT_LOCAL_KEY_PLACEHOLDER.to_string(),
            max_context: DEFAULT_MAX_CONTEXT,
            max_output_tokens: DEFAULT_MAX_OUTPUT_TOKENS,
            protocol,
        }
    }

    pub fn validate_loopback(&self) -> Result<()> {
        let _ = parse_loopback_url(&self.base_url)?;
        if self.model_id.trim().is_empty() {
            bail!("model_id 不能为空");
        }
        if self.provider_id.trim().is_empty()
            || !self
                .provider_id
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        {
            bail!("provider_id 仅允许字母、数字、连字符与下划线");
        }
        Ok(())
    }
}

/// Optional explicit path overrides for isolated sandbox testing.
#[derive(Debug, Clone, Default)]
pub struct ClientPathOverrides {
    pub config_paths: HashMap<ClientId, PathBuf>,
    pub install_paths: HashMap<ClientId, PathBuf>,
    pub versions: HashMap<ClientId, String>,
}

/// Step 1: Detection & port consistency report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClientDetection {
    pub client_id: ClientId,
    pub display_name: String,
    pub installed: bool,
    pub config_exists: bool,
    pub version: Option<String>,
    pub install_path: Option<String>,
    pub config_path: Option<String>,
    pub protocol: WireProtocol,
    pub configured_base_url: Option<String>,
    pub configured_port: Option<u16>,
    pub configured_model_id: Option<String>,
    pub active_port: u16,
    /// `true` when client has a configured port that differs from `active_port`.
    pub port_mismatch: bool,
    /// Red-flag alert text when port mismatch or anomaly is found.
    pub alert_message: Option<String>,
    pub supports_direct_file_patch: bool,
    pub notes: String,
}

/// Step 2: Non-destructive diff preview.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PatchPreview {
    pub client_id: ClientId,
    pub config_path: String,
    pub target_base_url: String,
    pub target_model_id: String,
    pub preserved_providers_hint: String,
    pub changed: bool,
    pub diff_lines: Vec<String>,
    pub before_sha256: Option<String>,
    pub after_sha256: String,
    #[serde(skip_serializing)]
    pub proposed_content: String,
}

/// Step 3: Atomic backup receipt.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackupReceipt {
    pub client_id: ClientId,
    pub config_path: String,
    pub backup_path: Option<String>,
    pub timestamp: String,
    pub sha256_before: Option<String>,
    pub sha256_after: String,
    pub bytes_written: usize,
}

/// Step 4: Restore verification report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RestoreReport {
    pub client_id: ClientId,
    pub config_path: String,
    pub backup_path: String,
    pub restored_sha256: String,
    pub sha256_verified: bool,
}

/// Step 6: Structured Chinese root-cause category.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailureKind {
    None,
    PortMismatch,
    ServiceNotRunning,
    ModelNotReady,
    ApiKeyInvalid,
    ProxyHijackLoopback,
    ModelIdMismatch,
    TimeoutOrReset,
    Unknown,
}

/// Step 6: Human-readable Chinese diagnostic result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClientDiagnosis {
    pub kind: FailureKind,
    pub summary_zh: String,
    pub detail_zh: String,
    pub suggestion_zh: String,
}

/// Step 5: End-to-end protocol verification report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConnectivityReport {
    pub client_id: ClientId,
    pub protocol: WireProtocol,
    pub base_url: String,
    pub model_id: String,
    pub trace_id: String,
    pub models_http_status: Option<u16>,
    pub model_listed: bool,
    pub inference_http_status: Option<u16>,
    pub inference_ok: bool,
    pub response_preview: String,
    pub latency_ms: u64,
    pub diagnosis: ClientDiagnosis,
}

/// Generic copy-paste templates for OpenAI / Anthropic compatible clients.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenericTemplates {
    pub base_url_openai: String,
    pub base_url_anthropic: String,
    pub model_id: String,
    pub env_win_terminal: String,
    pub env_bash: String,
    pub curl_openai_chat: String,
    pub curl_openai_responses: String,
    pub curl_anthropic_messages: String,
    pub python_openai_sdk: String,
    pub python_anthropic_sdk: String,
}

// ---------------------------------------------------------------------------
// Utility helpers (SHA-256, loopback parsing, atomic write, secret redaction)
// ---------------------------------------------------------------------------

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

#[derive(Debug, Clone)]
pub struct ParsedLoopback {
    pub host: String,
    pub port: u16,
    pub base_path: String,
}

pub fn parse_loopback_url(url: &str) -> Result<ParsedLoopback> {
    let trimmed = url.trim().trim_end_matches('/');
    let rest = trimmed
        .strip_prefix("http://")
        .ok_or_else(|| anyhow::anyhow!("仅允许本机 http:// 回环地址，拒绝: {}", redact_secrets(trimmed)))?;
    let (host_port, base_path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], rest[idx..].to_string()),
        None => (rest, String::new()),
    };
    let (host, port_str) = host_port
        .rsplit_once(':')
        .ok_or_else(|| anyhow::anyhow!("地址缺少端口号: {host_port}"))?;
    let clean_host = host.trim_matches(|c| c == '[' || c == ']');
    if clean_host != "127.0.0.1" && !clean_host.eq_ignore_ascii_case("localhost") && clean_host != "::1" {
        bail!("安全红线：客户端适配器仅允许回环地址 (127.0.0.1/localhost)，拒绝 {clean_host}");
    }
    let port: u16 = port_str
        .parse()
        .with_context(|| format!("端口号非法: {port_str}"))?;
    Ok(ParsedLoopback {
        host: if clean_host.eq_ignore_ascii_case("localhost") {
            "127.0.0.1".to_string()
        } else {
            clean_host.to_string()
        },
        port,
        base_path,
    })
}

pub fn extract_port_from_url(url: &str) -> Option<u16> {
    let re = Regex::new(r"https?://[^/:\s]+:(\d+)").ok()?;
    let caps = re.captures(url)?;
    caps.get(1)?.as_str().parse::<u16>().ok()
}

/// Redact bearer tokens, API keys, and sk-* style secrets from any text snippet.
pub fn redact_secrets(input: &str) -> String {
    let mut out = input.to_string();
    if let Ok(re) = Regex::new(r"(?i)(Bearer\s+)[A-Za-z0-9._\-]{8,}") {
        out = re.replace_all(&out, "${1}<REDACTED>").to_string();
    }
    if let Ok(re) = Regex::new(r"\bsk-[A-Za-z0-9_\-]{12,}") {
        out = re.replace_all(&out, "sk-<REDACTED>").to_string();
    }
    if let Ok(re) = Regex::new(r#"(?i)("?(?:api[_-]?key|auth[_-]?token|secret)"?\s*[:=]\s*["']?)[^"',\s\}]{8,}"#) {
        out = re.replace_all(&out, "${1}<REDACTED>").to_string();
    }
    out
}

fn atomic_write(path: &Path, content: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("创建配置目录失败: {}", parent.display()))?;
    }
    let tmp = path.with_file_name(format!(
        ".{}.tmp-{}",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("cfg"),
        Uuid::new_v4().simple()
    ));
    {
        let mut f = fs::File::create(&tmp)
            .with_context(|| format!("创建临时文件失败: {}", tmp.display()))?;
        f.write_all(content)?;
        f.sync_all()?;
    }
    if let Err(e) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(e).with_context(|| format!("原子替换配置文件失败: {}", path.display()));
    }
    Ok(())
}

fn compute_simple_diff(before: &str, after: &str, max_lines: usize) -> Vec<String> {
    let b_lines: Vec<&str> = before.lines().collect();
    let a_lines: Vec<&str> = after.lines().collect();
    let mut diffs = Vec::new();
    let max_len = b_lines.len().max(a_lines.len());
    for i in 0..max_len {
        let b = b_lines.get(i).copied();
        let a = a_lines.get(i).copied();
        if b != a {
            if let Some(bl) = b {
                diffs.push(format!("- L{}: {}", i + 1, redact_secrets(bl)));
            }
            if let Some(al) = a {
                diffs.push(format!("+ L{}: {}", i + 1, redact_secrets(al)));
            }
            if diffs.len() >= max_lines {
                diffs.push("... (差异已截断)".to_string());
                break;
            }
        }
    }
    diffs
}

// ---------------------------------------------------------------------------
// Step 1: Discovery & port consistency check (STRICTLY READ-ONLY)
// ---------------------------------------------------------------------------

fn default_paths_for(client: ClientId) -> (Option<PathBuf>, Option<PathBuf>, bool, &'static str) {
    let home = std::env::var_os("USERPROFILE").map(PathBuf::from).unwrap_or_default();
    let appdata = std::env::var_os("APPDATA").map(PathBuf::from).unwrap_or_default();
    let local = std::env::var_os("LOCALAPPDATA").map(PathBuf::from).unwrap_or_default();
    let pf = std::env::var_os("ProgramFiles")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"C:\Program Files"));

    match client {
        ClientId::Dsh => {
            let exe = local.join("Programs").join("DeepSeek Harness").join("DeepSeek Harness.exe");
            let cfg = home.join(".dsh").join("profiles").join("desktop").join("cordis.patch.yml");
            (Some(exe), Some(cfg), true, "YAML 增量补丁（仅操作 llm-pi-ai.config.providers.maxnova35b）")
        }
        ClientId::DshGo => {
            let exe = local.join("Programs").join("DSH Go").join("dsh_go.exe");
            let cfg = home.join(".dsh-go").join("host").join("state.json");
            (Some(exe), Some(cfg), false, "DSH Go 使用 Flutter 安全存储与 host 运行时，建议在应用内或共享 DSH profile 指向统一端口")
        }
        ClientId::WorkBuddy => {
            let exe_pf = pf.join("WorkBuddy").join("WorkBuddy.exe");
            let exe_local = local.join("Programs").join("WorkBuddy").join("WorkBuddy.exe");
            let exe = if exe_pf.is_file() { exe_pf } else if exe_local.is_file() { exe_local } else { exe_pf };
            let cfg = home.join(".workbuddy").join("models.json");
            (Some(exe), Some(cfg), true, "JSON 数组增量补丁（保留其他自定义模型条目）")
        }
        ClientId::Alma => {
            let exe = local.join("Programs").join("Alma").join("Alma.exe");
            let cfg = appdata.join("Alma").join("native-local-storage.json");
            (Some(exe), Some(cfg), false, "Alma 通过本地 REST API http://localhost:23001/api/providers 管理供应商")
        }
        ClientId::CherryStudio => {
            let exe = local.join("Programs").join("Cherry Studio").join("Cherry Studio.exe");
            let cfg = appdata.join("CherryStudio").join("maxnova-provider.json");
            (Some(exe), Some(cfg), true, "标准 Cherry Studio OpenAI 兼容供应商 JSON 夹具")
        }
        ClientId::OpenClaw => {
            let cfg = home.join(".openclaw").join("openclaw.json");
            (None, Some(cfg), true, "标准 OpenClaw models.providers JSON 配置")
        }
        ClientId::Cline => {
            let cfg = appdata
                .join("Code")
                .join("User")
                .join("globalStorage")
                .join("saoudrizwan.claude-dev")
                .join("settings")
                .join("cline_settings.json");
            (None, Some(cfg), true, "标准 Cline OpenAI 兼容 JSON 配置")
        }
        ClientId::RooCode => {
            let cfg = appdata
                .join("Code")
                .join("User")
                .join("globalStorage")
                .join("rooveterinaryinc.roo-cline")
                .join("settings")
                .join("roo_settings.json");
            (None, Some(cfg), true, "标准 Roo Code OpenAI 兼容 JSON 配置")
        }
        ClientId::ClaudeCode => {
            let cands = [
                home.join(".local").join("bin").join("claude.exe"),
                appdata.join("npm").join("claude.cmd"),
                local.join("AnthropicClaude").join("claude.exe"),
            ];
            let exe = cands.iter().find(|p| p.is_file()).cloned().or_else(|| Some(cands[0].clone()));
            let cfg = home.join(".claude").join("settings.json");
            (exe, Some(cfg), true, "Anthropic Messages 协议（通过 ~/.claude/settings.json env 字段配置，保留 hooks）")
        }
        ClientId::Generic => (None, None, false, "提供 Windows 终端 / cURL / Bash / Python SDK 模板"),
    }
}

fn inspect_configured_endpoint(client: ClientId, raw: &str, provider_id: &str) -> (Option<String>, Option<String>) {
    match client {
        ClientId::Dsh => inspect_dsh_yaml(raw, provider_id),
        ClientId::WorkBuddy => inspect_workbuddy_json(raw),
        ClientId::ClaudeCode => inspect_claude_settings_json(raw),
        ClientId::OpenClaw => inspect_openclaw_json(raw, provider_id),
        ClientId::CherryStudio | ClientId::Cline | ClientId::RooCode => inspect_generic_provider_json(raw),
        _ => (None, None),
    }
}

fn inspect_dsh_yaml(raw: &str, provider_id: &str) -> (Option<String>, Option<String>) {
    let lines: Vec<&str> = raw.lines().collect();
    let mut in_provider = false;
    let mut provider_indent = 0usize;
    let mut base_url = None;
    let mut model_id = None;
    let needle = format!("{provider_id}:");

    for line in lines {
        let trimmed = line.trim();
        let indent = line.len() - line.trim_start().len();
        if !in_provider {
            if trimmed == needle || trimmed == "maxnova35b:" {
                in_provider = true;
                provider_indent = indent;
            }
            continue;
        }
        if !trimmed.is_empty() && !trimmed.starts_with('#') && indent <= provider_indent {
            break;
        }
        if let Some(val) = trimmed.strip_prefix("baseURL:") {
            base_url = Some(val.trim().trim_matches(|c| c == '"' || c == '\'').to_string());
        } else if model_id.is_none() {
            if let Some(val) = trimmed.strip_prefix("- id:") {
                model_id = Some(val.trim().trim_matches(|c| c == '"' || c == '\'').to_string());
            } else if let Some(val) = trimmed.strip_prefix("id:") {
                model_id = Some(val.trim().trim_matches(|c| c == '"' || c == '\'').to_string());
            }
        }
    }
    (base_url, model_id)
}

fn inspect_workbuddy_json(raw: &str) -> (Option<String>, Option<String>) {
    let Ok(Value::Array(items)) = serde_json::from_str::<Value>(raw) else {
        return (None, None);
    };
    for item in items.iter().rev() {
        let url = item.get("url").and_then(|v| v.as_str()).unwrap_or("");
        let id = item.get("id").and_then(|v| v.as_str()).unwrap_or("");
        if url.contains("127.0.0.1") || url.contains("localhost") || id.to_ascii_lowercase().contains("maxnova") {
            return (
                if url.is_empty() { None } else { Some(url.to_string()) },
                if id.is_empty() { None } else { Some(id.to_string()) },
            );
        }
    }
    (None, None)
}

fn inspect_claude_settings_json(raw: &str) -> (Option<String>, Option<String>) {
    let Ok(v) = serde_json::from_str::<Value>(raw) else {
        return (None, None);
    };
    let env = v.get("env");
    let url = env
        .and_then(|e| e.get("ANTHROPIC_BASE_URL"))
        .and_then(|s| s.as_str())
        .map(String::from);
    let model = env
        .and_then(|e| e.get("ANTHROPIC_MODEL"))
        .and_then(|s| s.as_str())
        .map(String::from);
    (url, model)
}

fn inspect_openclaw_json(raw: &str, provider_id: &str) -> (Option<String>, Option<String>) {
    let Ok(v) = serde_json::from_str::<Value>(raw) else {
        return (None, None);
    };
    let p = v
        .pointer(&format!("/models/providers/{provider_id}"))
        .or_else(|| v.pointer("/models/providers/maxnova35b"));
    let url = p.and_then(|x| x.get("baseUrl")).and_then(|s| s.as_str()).map(String::from);
    let model = p
        .and_then(|x| x.get("models"))
        .and_then(|m| m.as_array())
        .and_then(|a| a.first())
        .and_then(|first| first.get("id"))
        .and_then(|s| s.as_str())
        .map(String::from);
    (url, model)
}

fn inspect_generic_provider_json(raw: &str) -> (Option<String>, Option<String>) {
    let Ok(v) = serde_json::from_str::<Value>(raw) else {
        return (None, None);
    };
    let url = v
        .get("baseUrl")
        .or_else(|| v.get("baseURL"))
        .or_else(|| v.get("apiHost"))
        .or_else(|| v.get("openAiBaseUrl"))
        .and_then(|s| s.as_str())
        .map(String::from);
    let model = v
        .get("modelId")
        .or_else(|| v.get("openAiModelId"))
        .or_else(|| v.get("model"))
        .and_then(|s| s.as_str())
        .map(String::from);
    (url, model)
}

pub fn detect_client(
    client: ClientId,
    active_port: u16,
    overrides: &ClientPathOverrides,
) -> ClientDetection {
    let (def_exe, def_cfg, supports_patch, notes) = default_paths_for(client);
    let install_path = overrides.install_paths.get(&client).cloned().or(def_exe);
    let config_path = overrides.config_paths.get(&client).cloned().or(def_cfg);

    let exe_exists = install_path.as_ref().map(|p| p.exists()).unwrap_or(false);
    let cfg_exists = config_path.as_ref().map(|p| p.is_file()).unwrap_or(false);
    let installed = match client {
        ClientId::Generic => true,
        ClientId::ClaudeCode => exe_exists,
        _ => exe_exists || (matches!(client, ClientId::OpenClaw | ClientId::CherryStudio | ClientId::Cline | ClientId::RooCode) && cfg_exists),
    };

    let (configured_base_url, configured_model_id) = if cfg_exists {
        if let Some(ref p) = config_path {
            fs::read_to_string(p)
                .ok()
                .map(|raw| inspect_configured_endpoint(client, &raw, DEFAULT_PROVIDER_ID))
                .unwrap_or((None, None))
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };

    let configured_port = configured_base_url.as_deref().and_then(extract_port_from_url);
    let port_mismatch = matches!(configured_port, Some(p) if p != active_port);
    let alert_message = if port_mismatch {
        Some(format!(
            "【端口不一致告警】{} 当前配置端口为 {}，而 MaxNova 唯一生效端口为 {}。请执行一键同步修复，避免连接失败重试超时！",
            client.display_name(),
            configured_port.unwrap_or(0),
            active_port
        ))
    } else {
        None
    };

    ClientDetection {
        client_id: client,
        display_name: client.display_name().to_string(),
        installed,
        config_exists: cfg_exists,
        version: overrides.versions.get(&client).cloned(),
        install_path: install_path.map(|p| p.to_string_lossy().into_owned()),
        config_path: config_path.map(|p| p.to_string_lossy().into_owned()),
        protocol: client.default_protocol(),
        configured_base_url,
        configured_port,
        configured_model_id,
        active_port,
        port_mismatch,
        alert_message,
        supports_direct_file_patch: supports_patch,
        notes: notes.to_string(),
    }
}

pub fn detect_all_clients(active_port: u16, overrides: &ClientPathOverrides) -> Vec<ClientDetection> {
    ClientId::all()
        .iter()
        .map(|&c| detect_client(c, active_port, overrides))
        .collect()
}

// ---------------------------------------------------------------------------
// Step 2: Non-destructive incremental patch builders & Diff Preview
// ---------------------------------------------------------------------------

fn build_patched_content(client: ClientId, existing: &str, target: &AdapterTarget) -> Result<(String, String)> {
    match client {
        ClientId::Dsh => {
            let patched = patch_dsh_yaml(existing, target)?;
            Ok((patched, "保留所有其他 DSH provider、API Key 引用与插件配置".to_string()))
        }
        ClientId::WorkBuddy => {
            let patched = patch_workbuddy_json(existing, target)?;
            Ok((patched, "保留 WorkBuddy models.json 中的所有其他模型条目与密钥".to_string()))
        }
        ClientId::ClaudeCode => {
            let patched = patch_claude_settings_json(existing, target)?;
            Ok((patched, "保留 ~/.claude/settings.json 中原有 hooks 与其他设置".to_string()))
        }
        ClientId::OpenClaw => {
            let patched = patch_openclaw_json(existing, target)?;
            Ok((patched, "保留 OpenClaw models.providers 中的其他供应商".to_string()))
        }
        ClientId::CherryStudio => {
            let patched = patch_cherry_studio_json(existing, target)?;
            Ok((patched, "仅更新 MaxNova 供应商字段，保留其他字段".to_string()))
        }
        ClientId::Cline => {
            let patched = patch_cline_json(existing, target)?;
            Ok((patched, "仅更新 openAiBaseUrl / openAiModelId 等字段，保留其余配置".to_string()))
        }
        ClientId::RooCode => {
            let patched = patch_roo_json(existing, target)?;
            Ok((patched, "仅更新 openAiBaseUrl / openAiModelId 等字段，保留其余配置".to_string()))
        }
        ClientId::Alma | ClientId::DshGo | ClientId::Generic => {
            bail!("{} 不支持直接文件补丁，请使用 REST API 或模板接入", client.display_name());
        }
    }
}

fn patch_dsh_yaml(existing: &str, target: &AdapterTarget) -> Result<String> {
    let provider_block = format!(
        "      {pid}:\n        apiKeyEnv: {env_key}\n        api: openai-completions\n        baseURL: {url}\n        models:\n          - id: {mid}\n            name: {mname}\n            contextWindow: {ctx}\n            maxTokens: {max_out}\n            input:\n              - text\n              - image\n            reasoningEfforts:\n              off: null\n              low: low\n              medium: medium\n              high: high\n",
        pid = target.provider_id,
        env_key = target.api_key_env,
        url = target.base_url,
        mid = target.model_id,
        mname = target.model_name,
        ctx = target.max_context,
        max_out = target.max_output_tokens.min(65536),
    );

    let lines: Vec<&str> = existing.lines().collect();
    let mut out = Vec::with_capacity(lines.len() + 20);
    let mut replaced = false;
    let mut in_target = false;
    let mut target_indent = 0usize;
    let needle = format!("{}:", target.provider_id);

    for line in &lines {
        let trimmed = line.trim();
        let indent = line.len() - line.trim_start().len();
        if in_target {
            if !trimmed.is_empty() && !trimmed.starts_with('#') && indent <= target_indent {
                in_target = false;
            } else {
                continue;
            }
        }
        if !replaced && trimmed == needle {
            for pl in provider_block.lines() {
                out.push(pl.to_string());
            }
            replaced = true;
            in_target = true;
            target_indent = indent;
            continue;
        }
        out.push((*line).to_string());
    }

    if !replaced {
        // Insert under `    providers:` if present; otherwise create a minimal block.
        let mut inserted = false;
        let mut rebuilt = Vec::with_capacity(out.len() + 20);
        for line in out {
            let is_providers = line.trim() == "providers:";
            rebuilt.push(line);
            if !inserted && is_providers {
                for pl in provider_block.lines() {
                    rebuilt.push(pl.to_string());
                }
                inserted = true;
            }
        }
        if !inserted {
            rebuilt.push("- id: llm-pi-ai".to_string());
            rebuilt.push("  config:".to_string());
            rebuilt.push("    providers:".to_string());
            for pl in provider_block.lines() {
                rebuilt.push(pl.to_string());
            }
        }
        out = rebuilt;
    }

    let mut result = out.join("\n");
    if existing.ends_with('\n') || !result.ends_with('\n') {
        result.push('\n');
    }
    Ok(result)
}

fn patch_workbuddy_json(existing: &str, target: &AdapterTarget) -> Result<String> {
    let mut arr: Vec<Value> = if existing.trim().is_empty() {
        Vec::new()
    } else {
        match serde_json::from_str::<Value>(existing)? {
            Value::Array(a) => a,
            _ => bail!("WorkBuddy models.json 顶层不是数组，已拒绝覆盖以保护用户数据"),
        }
    };

    let mut found = false;
    for item in arr.iter_mut() {
        let id = item.get("id").and_then(|v| v.as_str()).unwrap_or("");
        let url = item.get("url").and_then(|v| v.as_str()).unwrap_or("");
        let is_match = id == target.model_id
            || id.to_ascii_lowercase().contains("maxnova")
            || url.contains(&format!(":{}", target.active_port));
        if is_match {
            if let Value::Object(map) = item {
                map.insert("id".into(), json!(target.model_id));
                map.insert("name".into(), json!(target.model_name));
                map.insert("vendor".into(), json!("Custom"));
                map.insert("url".into(), json!(target.base_url));
                map.insert("maxInputTokens".into(), json!(target.max_context));
                map.insert("maxOutputTokens".into(), json!(target.max_output_tokens.min(65536)));
                map.entry("apiKey".to_string())
                    .or_insert_with(|| json!(target.api_key_placeholder));
            }
            found = true;
            break;
        }
    }

    if !found {
        arr.push(json!({
            "id": target.model_id,
            "name": target.model_name,
            "vendor": "Custom",
            "url": target.base_url,
            "apiKey": target.api_key_placeholder,
            "maxInputTokens": target.max_context,
            "maxOutputTokens": target.max_output_tokens.min(65536),
        }));
    }

    Ok(format!("{}\n", serde_json::to_string_pretty(&Value::Array(arr))?))
}

fn patch_claude_settings_json(existing: &str, target: &AdapterTarget) -> Result<String> {
    let mut root: Value = if existing.trim().is_empty() {
        json!({})
    } else {
        serde_json::from_str(existing).context("解析 Claude Code settings.json 失败")?
    };
    let obj = root
        .as_object_mut()
        .ok_or_else(|| anyhow::anyhow!("Claude Code settings.json 顶层必须是 JSON 对象"))?;
    let env = obj.entry("env".to_string()).or_insert_with(|| json!({}));
    let env_obj = env
        .as_object_mut()
        .ok_or_else(|| anyhow::anyhow!("settings.json 中的 env 必须是 JSON 对象"))?;
    let base = target.base_url.trim_end_matches("/v1");
    env_obj.insert("ANTHROPIC_BASE_URL".into(), json!(base));
    env_obj.insert("ANTHROPIC_MODEL".into(), json!(target.model_id));
    env_obj
        .entry("ANTHROPIC_AUTH_TOKEN".to_string())
        .or_insert_with(|| json!(target.api_key_placeholder));
    env_obj
        .entry("NO_PROXY".to_string())
        .or_insert_with(|| json!("127.0.0.1,localhost,::1"));
    Ok(format!("{}\n", serde_json::to_string_pretty(&root)?))
}

fn patch_openclaw_json(existing: &str, target: &AdapterTarget) -> Result<String> {
    let mut root: Value = if existing.trim().is_empty() {
        json!({})
    } else {
        serde_json::from_str(existing).context("解析 OpenClaw openclaw.json 失败")?
    };
    let obj = root
        .as_object_mut()
        .ok_or_else(|| anyhow::anyhow!("openclaw.json 顶层必须是对象"))?;
    let models = obj.entry("models".to_string()).or_insert_with(|| json!({}));
    let providers = models
        .as_object_mut()
        .ok_or_else(|| anyhow::anyhow!("openclaw.models 必须是对象"))?
        .entry("providers".to_string())
        .or_insert_with(|| json!({}));
    let prov_map = providers
        .as_object_mut()
        .ok_or_else(|| anyhow::anyhow!("openclaw.models.providers 必须是对象"))?;
    prov_map.insert(
        target.provider_id.clone(),
        json!({
            "baseUrl": target.base_url,
            "api": "openai-completions",
            "apiKey": target.api_key_placeholder,
            "models": [{
                "id": target.model_id,
                "name": target.model_name,
                "contextWindow": target.max_context,
                "maxTokens": target.max_output_tokens.min(65536),
            }]
        }),
    );
    Ok(format!("{}\n", serde_json::to_string_pretty(&root)?))
}

fn patch_cherry_studio_json(existing: &str, target: &AdapterTarget) -> Result<String> {
    let mut root: Value = if existing.trim().is_empty() {
        json!({})
    } else {
        serde_json::from_str(existing).context("解析 Cherry Studio JSON 失败")?
    };
    let obj = root
        .as_object_mut()
        .ok_or_else(|| anyhow::anyhow!("Cherry Studio 配置顶层必须是对象"))?;
    obj.insert("id".into(), json!(target.provider_id));
    obj.insert("name".into(), json!("MaxNova Local"));
    obj.insert("type".into(), json!("openai"));
    obj.insert("apiHost".into(), json!(target.base_url));
    obj.entry("apiKey".to_string())
        .or_insert_with(|| json!(target.api_key_placeholder));
    obj.insert("modelId".into(), json!(target.model_id));
    obj.insert("enabled".into(), json!(true));
    Ok(format!("{}\n", serde_json::to_string_pretty(&root)?))
}

fn patch_cline_json(existing: &str, target: &AdapterTarget) -> Result<String> {
    let mut root: Value = if existing.trim().is_empty() {
        json!({})
    } else {
        serde_json::from_str(existing).context("解析 Cline JSON 失败")?
    };
    let obj = root
        .as_object_mut()
        .ok_or_else(|| anyhow::anyhow!("Cline 配置顶层必须是对象"))?;
    obj.insert("apiProvider".into(), json!("openai"));
    obj.insert("openAiBaseUrl".into(), json!(target.base_url));
    obj.insert("openAiModelId".into(), json!(target.model_id));
    obj.entry("openAiApiKey".to_string())
        .or_insert_with(|| json!(target.api_key_placeholder));
    Ok(format!("{}\n", serde_json::to_string_pretty(&root)?))
}

fn patch_roo_json(existing: &str, target: &AdapterTarget) -> Result<String> {
    let mut root: Value = if existing.trim().is_empty() {
        json!({})
    } else {
        serde_json::from_str(existing).context("解析 Roo Code JSON 失败")?
    };
    let obj = root
        .as_object_mut()
        .ok_or_else(|| anyhow::anyhow!("Roo Code 配置顶层必须是对象"))?;
    obj.insert("apiProvider".into(), json!("openai"));
    obj.insert("openAiBaseUrl".into(), json!(target.base_url));
    obj.insert("openAiModelId".into(), json!(target.model_id));
    obj.entry("openAiApiKey".to_string())
        .or_insert_with(|| json!(target.api_key_placeholder));
    obj.insert("openAiCustomModelInfo".into(), json!({
        "maxTokens": target.max_output_tokens.min(65536),
        "contextWindow": target.max_context,
        "supportsImages": true,
    }));
    Ok(format!("{}\n", serde_json::to_string_pretty(&root)?))
}

/// Build Alma REST API payload (`POST http://localhost:23001/api/providers`).
pub fn build_alma_provider_payload(target: &AdapterTarget) -> Value {
    json!({
        "name": "MaxNova Local",
        "type": if target.protocol == WireProtocol::AnthropicMessages { "anthropic" } else { "openai" },
        "baseURL": target.base_url,
        "apiKey": target.api_key_placeholder,
        "models": [target.model_id],
    })
}

pub fn preview_adapter_patch(
    client: ClientId,
    config_path: &Path,
    target: &AdapterTarget,
) -> Result<PatchPreview> {
    target.validate_loopback()?;
    let existing = if config_path.is_file() {
        fs::read_to_string(config_path)
            .with_context(|| format!("读取配置失败: {}", config_path.display()))?
    } else {
        String::new()
    };
    let before_sha = if config_path.is_file() {
        Some(sha256_hex(existing.as_bytes()))
    } else {
        None
    };
    let (proposed, hint) = build_patched_content(client, &existing, target)?;
    let after_sha = sha256_hex(proposed.as_bytes());
    let changed = before_sha.as_deref() != Some(after_sha.as_str());
    let diff_lines = compute_simple_diff(&existing, &proposed, 80);

    Ok(PatchPreview {
        client_id: client,
        config_path: config_path.to_string_lossy().into_owned(),
        target_base_url: target.base_url.clone(),
        target_model_id: target.model_id.clone(),
        preserved_providers_hint: hint,
        changed,
        diff_lines,
        before_sha256: before_sha,
        after_sha256: after_sha,
        proposed_content: proposed,
    })
}

// ---------------------------------------------------------------------------
// Step 3: Atomic backup + explicit confirmation write
// ---------------------------------------------------------------------------

pub fn apply_adapter_patch(
    client: ClientId,
    config_path: &Path,
    target: &AdapterTarget,
    confirmed: bool,
) -> Result<BackupReceipt> {
    if !confirmed {
        bail!("安全门禁：写入 {} 配置前必须传入 confirmed=true", client.display_name());
    }
    let preview = preview_adapter_patch(client, config_path, target)?;
    let ts = Local::now().format("%Y%m%d-%H%M%S").to_string();
    let backup_path = if config_path.is_file() {
        let bak_name = format!(
            "{}{}{}",
            config_path.file_name().and_then(|n| n.to_str()).unwrap_or("config"),
            MAXNOVA_BACKUP_MARKER,
            ts
        );
        let bak_path = config_path.with_file_name(bak_name);
        fs::copy(config_path, &bak_path)
            .with_context(|| format!("创建备份失败: {}", bak_path.display()))?;
        Some(bak_path)
    } else {
        None
    };

    let bytes = preview.proposed_content.as_bytes();
    atomic_write(config_path, bytes)?;

    Ok(BackupReceipt {
        client_id: client,
        config_path: config_path.to_string_lossy().into_owned(),
        backup_path: backup_path.map(|p| p.to_string_lossy().into_owned()),
        timestamp: ts,
        sha256_before: preview.before_sha256,
        sha256_after: preview.after_sha256,
        bytes_written: bytes.len(),
    })
}

// ---------------------------------------------------------------------------
// Step 4: One-click lossless restore with SHA-256 verification
// ---------------------------------------------------------------------------

pub fn restore_adapter_backup(receipt: &BackupReceipt) -> Result<RestoreReport> {
    let bak = receipt
        .backup_path
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("备份收据中无 backup_path（写入前原文件不存在）"))?;
    let bak_path = PathBuf::from(bak);
    if !bak_path.is_file() {
        bail!("备份文件不存在: {}", bak_path.display());
    }
    let data = fs::read(&bak_path).with_context(|| format!("读取备份失败: {}", bak_path.display()))?;
    let actual_sha = sha256_hex(&data);
    let verified = match receipt.sha256_before.as_deref() {
        Some(expected) => expected.eq_ignore_ascii_case(&actual_sha),
        None => true,
    };
    if !verified {
        bail!("备份文件 SHA-256 校验不匹配，已拒绝恢复以防覆盖错误内容");
    }
    let dst = PathBuf::from(&receipt.config_path);
    atomic_write(&dst, &data)?;

    Ok(RestoreReport {
        client_id: receipt.client_id,
        config_path: receipt.config_path.clone(),
        backup_path: bak.to_string(),
        restored_sha256: actual_sha,
        sha256_verified: verified,
    })
}

// ---------------------------------------------------------------------------
// Step 6: Structured Chinese root-cause diagnosis
// ---------------------------------------------------------------------------

pub fn detect_loopback_proxy_hijack() -> Option<String> {
    let proxy = ["HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"]
        .iter()
        .find_map(|k| std::env::var(k).ok().filter(|v| !v.trim().is_empty()))?;
    let no_proxy = std::env::var("NO_PROXY")
        .or_else(|_| std::env::var("no_proxy"))
        .unwrap_or_default()
        .to_ascii_lowercase();
    if no_proxy.contains("127.0.0.1") || no_proxy.contains("localhost") {
        return None;
    }
    Some(proxy)
}

pub fn diagnose_client_failure(
    configured_port: Option<u16>,
    active_port: u16,
    http_status: Option<u16>,
    error_text: &str,
    model_id: &str,
    model_listed: bool,
    proxy_hijack: Option<&str>,
) -> ClientDiagnosis {
    let lower = error_text.to_ascii_lowercase();

    if let Some(cp) = configured_port {
        if cp != active_port {
            return ClientDiagnosis {
                kind: FailureKind::PortMismatch,
                summary_zh: format!("端口不一致（客户端 {cp} ≠ MaxNova {active_port}）"),
                detail_zh: format!("客户端配置指向 127.0.0.1:{cp}，但当前 MaxNova 唯一生效端口为 {active_port}，导致连接失败并反复重试。"),
                suggestion_zh: format!("点击「一键同步端口」将客户端地址更新为 127.0.0.1:{active_port}，并确保桌面快捷方式不强行传冲突 --port 参数。"),
            };
        }
    }

    if let Some(proxy) = proxy_hijack {
        if http_status == Some(502) || http_status == Some(503) || lower.contains("proxy") || lower.contains("bad gateway") {
            return ClientDiagnosis {
                kind: FailureKind::ProxyHijackLoopback,
                summary_zh: "系统代理可能劫持了本机 127.0.0.1 流量".to_string(),
                detail_zh: format!("检测到代理环境变量 ({}) 且未在 NO_PROXY 中放行 127.0.0.1 / localhost。", redact_secrets(proxy)),
                suggestion_zh: "请在系统或客户端环境变量中设置 NO_PROXY=127.0.0.1,localhost,::1 后重试。".to_string(),
            };
        }
    }

    if matches!(http_status, Some(401 | 403)) || lower.contains("unauthorized") || lower.contains("invalid api key") {
        return ClientDiagnosis {
            kind: FailureKind::ApiKeyInvalid,
            summary_zh: "API Key 未填写或鉴权失败".to_string(),
            detail_zh: format!("服务端返回 HTTP {}：{}", http_status.unwrap_or(401), redact_secrets(error_text)),
            suggestion_zh: "本机模式请填入任意占位密钥（如 local）或确认环境变量（如 MAXNOVA35B_API_KEY）与 MaxNova 鉴权设置一致。".to_string(),
        };
    }

    if http_status == Some(503) || lower.contains("loading") || lower.contains("not ready") {
        return ClientDiagnosis {
            kind: FailureKind::ModelNotReady,
            summary_zh: "服务已启动但模型尚未就绪".to_string(),
            detail_zh: redact_secrets(error_text),
            suggestion_zh: "请等待模型加载/微预热完成（状态变为 ready），或到「自检中心」查看子进程启动诊断。".to_string(),
        };
    }

    if (!model_listed && http_status == Some(200))
        || http_status == Some(404)
        || lower.contains("model not found")
        || lower.contains("does not exist")
    {
        return ClientDiagnosis {
            kind: FailureKind::ModelIdMismatch,
            summary_zh: format!("模型 ID 不匹配：{model_id}"),
            detail_zh: format!("服务端未找到请求的模型 '{model_id}'。"),
            suggestion_zh: "请核对 /v1/models 返回的精确模型 ID 并执行一键同步。".to_string(),
        };
    }

    if lower.contains("refused") || lower.contains("actively refused") || lower.contains("10061") || lower.contains("no listener") {
        return ClientDiagnosis {
            kind: FailureKind::ServiceNotRunning,
            summary_zh: format!("MaxNova 服务未启动（端口 {active_port} 无监听）"),
            detail_zh: redact_secrets(error_text),
            suggestion_zh: "请先启动 MaxNova 桌面端并确认本地 API 端口处于监听状态。".to_string(),
        };
    }

    if lower.contains("timed out") || lower.contains("timeout") || lower.contains("reset") || lower.contains("broken pipe") {
        return ClientDiagnosis {
            kind: FailureKind::TimeoutOrReset,
            summary_zh: "请求超时或连接被重置".to_string(),
            detail_zh: redact_secrets(error_text),
            suggestion_zh: "请检查模型是否正在长预填、并发队列是否已满，或尝试适当放宽客户端超时时间。".to_string(),
        };
    }

    if http_status == Some(200) && error_text.is_empty() {
        return ClientDiagnosis {
            kind: FailureKind::None,
            summary_zh: "端到端握手通过".to_string(),
            detail_zh: "模型列表与真实推理请求均返回 HTTP 200。".to_string(),
            suggestion_zh: "无需操作。".to_string(),
        };
    }

    ClientDiagnosis {
        kind: FailureKind::Unknown,
        summary_zh: "连接验证失败".to_string(),
        detail_zh: redact_secrets(error_text),
        suggestion_zh: "请查看 MaxNova 自检中心日志与客户端错误详情。".to_string(),
    }
}

// ---------------------------------------------------------------------------
// Step 5: Real loopback HTTP protocol verification (no external crates)
// ---------------------------------------------------------------------------

fn http_loopback_request(
    host: &str,
    port: u16,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: Option<&str>,
    timeout: Duration,
) -> Result<(u16, String)> {
    let addr: SocketAddr = format!("{host}:{port}").parse()?;
    let mut stream = TcpStream::connect_timeout(&addr, timeout)
        .with_context(|| format!("connect {host}:{port} failed"))?;
    stream.set_read_timeout(Some(timeout))?;
    stream.set_write_timeout(Some(timeout))?;

    let payload = body.unwrap_or("");
    let mut req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\nContent-Length: {}\r\n",
        payload.len()
    );
    for (k, v) in headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str("\r\n");
    if !payload.is_empty() {
        req.push_str(payload);
    }
    stream.write_all(req.as_bytes())?;

    let mut raw = Vec::new();
    stream.read_to_end(&mut raw)?;
    let text = String::from_utf8_lossy(&raw).into_owned();
    let status = text
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    let body_text = text
        .split_once("\r\n\r\n")
        .map(|(_, b)| b.to_string())
        .unwrap_or_default();
    Ok((status, body_text))
}

pub fn verify_client_connectivity(
    client: ClientId,
    target: &AdapterTarget,
    timeout: Duration,
) -> ConnectivityReport {
    let t0 = Instant::now();
    let trace_id = format!("mn-probe-{}", Uuid::new_v4().simple());
    let parsed = match parse_loopback_url(&target.base_url) {
        Ok(p) => p,
        Err(e) => {
            return ConnectivityReport {
                client_id: client,
                protocol: target.protocol,
                base_url: target.base_url.clone(),
                model_id: target.model_id.clone(),
                trace_id,
                models_http_status: None,
                model_listed: false,
                inference_http_status: None,
                inference_ok: false,
                response_preview: String::new(),
                latency_ms: t0.elapsed().as_millis() as u64,
                diagnosis: diagnose_client_failure(
                    None,
                    target.active_port,
                    None,
                    &e.to_string(),
                    &target.model_id,
                    false,
                    None,
                ),
            };
        }
    };

    let proxy_hijack = detect_loopback_proxy_hijack();
    let client_hdr = client.as_str();
    let base_headers = [
        ("X-MaxNova-Client", client_hdr),
        ("X-MaxNova-Trace-Id", trace_id.as_str()),
    ];

    // 1. Probe GET /v1/models
    let (models_status, models_body, models_err) = match http_loopback_request(
        &parsed.host,
        parsed.port,
        "GET",
        "/v1/models",
        &base_headers,
        None,
        timeout,
    ) {
        Ok((s, b)) => (Some(s), b, String::new()),
        Err(e) => (None, String::new(), e.to_string()),
    };

    let model_listed = models_status == Some(200) && models_body.contains(&target.model_id);
    if models_status != Some(200) || !model_listed {
        let diag = diagnose_client_failure(
            Some(parsed.port),
            target.active_port,
            models_status,
            if models_err.is_empty() { &models_body } else { &models_err },
            &target.model_id,
            model_listed,
            proxy_hijack.as_deref(),
        );
        return ConnectivityReport {
            client_id: client,
            protocol: target.protocol,
            base_url: target.base_url.clone(),
            model_id: target.model_id.clone(),
            trace_id,
            models_http_status: models_status,
            model_listed,
            inference_http_status: None,
            inference_ok: false,
            response_preview: redact_secrets(&models_body).chars().take(240).collect(),
            latency_ms: t0.elapsed().as_millis() as u64,
            diagnosis: diag,
        };
    }

    // 2. Real protocol-specific inference handshake
    let (inf_path, inf_payload) = match target.protocol {
        WireProtocol::OpenAiChat => (
            "/v1/chat/completions",
            json!({
                "model": target.model_id,
                "messages": [{"role": "user", "content": "Reply with OK only."}],
                "max_tokens": 16,
                "stream": false
            })
            .to_string(),
        ),
        WireProtocol::OpenAiResponses => (
            "/v1/responses",
            json!({
                "model": target.model_id,
                "input": "Reply with OK only.",
                "max_output_tokens": 16
            })
            .to_string(),
        ),
        WireProtocol::AnthropicMessages => (
            "/v1/messages",
            json!({
                "model": target.model_id,
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "Reply with OK only."}]
            })
            .to_string(),
        ),
    };

    let inf_headers = [
        ("Content-Type", "application/json"),
        ("X-MaxNova-Client", client_hdr),
        ("X-MaxNova-Trace-Id", trace_id.as_str()),
        ("Authorization", "Bearer local"),
        ("x-api-key", "local"),
        ("anthropic-version", "2023-06-01"),
    ];

    let (inf_status, inf_body, inf_err) = match http_loopback_request(
        &parsed.host,
        parsed.port,
        "POST",
        inf_path,
        &inf_headers,
        Some(&inf_payload),
        timeout,
    ) {
        Ok((s, b)) => (Some(s), b, String::new()),
        Err(e) => (None, String::new(), e.to_string()),
    };

    let inf_ok = inf_status == Some(200) && !inf_body.is_empty();
    let diag = diagnose_client_failure(
        Some(parsed.port),
        target.active_port,
        inf_status,
        if inf_ok { "" } else if inf_err.is_empty() { &inf_body } else { &inf_err },
        &target.model_id,
        true,
        proxy_hijack.as_deref(),
    );

    ConnectivityReport {
        client_id: client,
        protocol: target.protocol,
        base_url: target.base_url.clone(),
        model_id: target.model_id.clone(),
        trace_id,
        models_http_status: models_status,
        model_listed,
        inference_http_status: inf_status,
        inference_ok: inf_ok,
        response_preview: redact_secrets(&inf_body).chars().take(240).collect(),
        latency_ms: t0.elapsed().as_millis() as u64,
        diagnosis: diag,
    }
}

// ---------------------------------------------------------------------------
// Generic OpenAI / Anthropic templates
// ---------------------------------------------------------------------------

pub fn build_generic_templates(port: u16, model_id: &str) -> GenericTemplates {
    let base_openai = format!("http://127.0.0.1:{port}/v1");
    let base_anthropic = format!("http://127.0.0.1:{port}");
    GenericTemplates {
        base_url_openai: base_openai.clone(),
        base_url_anthropic: base_anthropic.clone(),
        model_id: model_id.to_string(),
        env_win_terminal: format!(
            "$env:OPENAI_BASE_URL='{base_openai}'\n$env:OPENAI_API_KEY='local'\n$env:ANTHROPIC_BASE_URL='{base_anthropic}'\n$env:ANTHROPIC_AUTH_TOKEN='local'\n$env:NO_PROXY='127.0.0.1,localhost,::1'"
        ),
        env_bash: format!(
            "export OPENAI_BASE_URL='{base_openai}'\nexport OPENAI_API_KEY='local'\nexport ANTHROPIC_BASE_URL='{base_anthropic}'\nexport ANTHROPIC_AUTH_TOKEN='local'\nexport NO_PROXY='127.0.0.1,localhost,::1'"
        ),
        curl_openai_chat: format!(
            "curl -s {base_openai}/chat/completions -H \"Content-Type: application/json\" -H \"Authorization: Bearer local\" -d '{{\"model\":\"{model_id}\",\"messages\":[{{\"role\":\"user\",\"content\":\"你好\"}}],\"stream\":true}}'"
        ),
        curl_openai_responses: format!(
            "curl -s {base_openai}/responses -H \"Content-Type: application/json\" -H \"Authorization: Bearer local\" -d '{{\"model\":\"{model_id}\",\"input\":\"你好\"}}'"
        ),
        curl_anthropic_messages: format!(
            "curl -s {base_anthropic}/v1/messages -H \"Content-Type: application/json\" -H \"x-api-key: local\" -H \"anthropic-version: 2023-06-01\" -d '{{\"model\":\"{model_id}\",\"max_tokens\":256,\"messages\":[{{\"role\":\"user\",\"content\":\"你好\"}}]}}'"
        ),
        python_openai_sdk: format!(
            "from openai import OpenAI\nclient = OpenAI(base_url='{base_openai}', api_key='local')\nresp = client.chat.completions.create(model='{model_id}', messages=[{{'role': 'user', 'content': '你好'}}])\nprint(resp.choices[0].message.content)"
        ),
        python_anthropic_sdk: format!(
            "import anthropic\nclient = anthropic.Anthropic(base_url='{base_anthropic}', api_key='local')\nmsg = client.messages.create(model='{model_id}', max_tokens=256, messages=[{{'role': 'user', 'content': '你好'}}])\nprint(msg.content[0].text)"
        ),
    }
}

// ---------------------------------------------------------------------------
// Unit tests (100% isolated temp dirs, never touch user configs)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(label: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("maxnova-adapters-{}-{}", label, Uuid::new_v4().simple()));
        fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn dsh_port_mismatch_preview_apply_restore() {
        let dir = temp_dir("dsh");
        let cfg = dir.join("cordis.patch.yml");
        let orig = r#"- id: llm-pi-ai
  name: "@deepseek-ai/dsh-llm-pi-ai"
  config:
    providers:
      google-keep:
        apiKeyEnv: GOOGLE_API_KEY
        baseURL: https://generativelanguage.googleapis.com
      maxnova35b:
        apiKeyEnv: MAXNOVA35B_API_KEY
        api: openai-completions
        baseURL: http://127.0.0.1:18198/v1
        models:
          - id: Qwen4-35B-A3B-exl3-4.0bpw-hq
            name: Qwen4-35B-A3B-exl3-4.0bpw-hq
- id: keep-plugin
  disabled: false
"#;
        fs::write(&cfg, orig).unwrap();

        let mut overrides = ClientPathOverrides::default();
        overrides.config_paths.insert(ClientId::Dsh, cfg.clone());
        let det = detect_client(ClientId::Dsh, 18298, &overrides);
        assert!(det.port_mismatch);
        assert_eq!(det.configured_port, Some(18198));
        assert!(det.alert_message.unwrap().contains("18198"));

        let target = AdapterTarget::for_port(18298, "Qwen4-35B-A3B-exl3-4.0bpw-hq", WireProtocol::OpenAiChat);
        // Must refuse unconfirmed write
        assert!(apply_adapter_patch(ClientId::Dsh, &cfg, &target, false).is_err());

        let preview = preview_adapter_patch(ClientId::Dsh, &cfg, &target).unwrap();
        assert!(preview.changed);
        assert!(preview.proposed_content.contains("google-keep"));
        assert!(preview.proposed_content.contains("http://127.0.0.1:18298/v1"));
        assert!(preview.proposed_content.contains("keep-plugin"));

        let receipt = apply_adapter_patch(ClientId::Dsh, &cfg, &target, true).unwrap();
        assert!(receipt.backup_path.is_some());

        let after_det = detect_client(ClientId::Dsh, 18298, &overrides);
        assert!(!after_det.port_mismatch);
        assert_eq!(after_det.configured_port, Some(18298));

        let restored = restore_adapter_backup(&receipt).unwrap();
        assert!(restored.sha256_verified);
        assert_eq!(fs::read_to_string(&cfg).unwrap(), orig);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn workbuddy_preserves_other_models_and_rejects_bad_root() {
        let dir = temp_dir("wb");
        let cfg = dir.join("models.json");
        let orig = serde_json::to_string_pretty(&json!([
            {"id": "other-cloud", "url": "http://127.0.0.1:8731/v1", "apiKey": "keepme"},
            {"id": "Qwen4-35B-A3B-exl3-4.0bpw-hq", "url": "http://127.0.0.1:18198/v1", "apiKey": "local"}
        ]))
        .unwrap();
        fs::write(&cfg, orig).unwrap();

        let target = AdapterTarget::for_port(18198, "Qwen4-35B-A3B-exl3-4.0bpw-hq", WireProtocol::OpenAiChat);
        let receipt = apply_adapter_patch(ClientId::WorkBuddy, &cfg, &target, true).unwrap();
        let written = fs::read_to_string(&cfg).unwrap();
        assert!(written.contains("other-cloud"));
        assert!(written.contains("8731"));
        let _ = restore_adapter_backup(&receipt).unwrap();

        fs::write(&cfg, "{\"not\":\"array\"}").unwrap();
        assert!(preview_adapter_patch(ClientId::WorkBuddy, &cfg, &target).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn claude_code_preserves_hooks() {
        let dir = temp_dir("claude");
        let cfg = dir.join("settings.json");
        fs::write(&cfg, r#"{"hooks":{"PreToolUse":[{"matcher":"*"}]}}"#).unwrap();
        let target = AdapterTarget::for_port(18198, "Qwen4-35B-A3B", WireProtocol::AnthropicMessages);
        let _ = apply_adapter_patch(ClientId::ClaudeCode, &cfg, &target, true).unwrap();
        let written = fs::read_to_string(&cfg).unwrap();
        assert!(written.contains("PreToolUse"));
        assert!(written.contains("ANTHROPIC_BASE_URL"));
        assert!(written.contains("NO_PROXY"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn failure_diagnosis_covers_all_categories() {
        assert_eq!(
            diagnose_client_failure(Some(18198), 18298, None, "refused", "m", false, None).kind,
            FailureKind::PortMismatch
        );
        assert_eq!(
            diagnose_client_failure(Some(18198), 18198, Some(502), "bad gateway", "m", false, Some("http://127.0.0.1:7890")).kind,
            FailureKind::ProxyHijackLoopback
        );
        assert_eq!(
            diagnose_client_failure(Some(18198), 18198, Some(401), "unauthorized", "m", false, None).kind,
            FailureKind::ApiKeyInvalid
        );
        assert_eq!(
            diagnose_client_failure(Some(18198), 18198, Some(503), "model loading", "m", false, None).kind,
            FailureKind::ModelNotReady
        );
        assert_eq!(
            diagnose_client_failure(Some(18198), 18198, Some(404), "model not found", "bad-id", false, None).kind,
            FailureKind::ModelIdMismatch
        );
        assert_eq!(
            diagnose_client_failure(Some(18198), 18198, None, "connection refused 10061", "m", false, None).kind,
            FailureKind::ServiceNotRunning
        );
        assert_eq!(
            diagnose_client_failure(Some(18198), 18198, None, "request timed out", "m", false, None).kind,
            FailureKind::TimeoutOrReset
        );
    }
}
