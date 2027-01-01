//! Real DeepSeek Harness (DSH) and WorkBuddy (WB) one-click bridge integration.
//!
//! Discovers real local installations, creates timestamped backups before every
//! mutation, surgically patches ONLY the MaxNova custom provider/model entry
//! (preserving all other providers, accounts, API keys, comments, and chats),
//! verifies readback from disk, probes the local loopback endpoint over HTTP,
//! and supports clean disconnect and exact backup restore.
//!
//! Security & privacy invariants:
//! - Never logs, prints, returns, or exports user API keys, tokens, or secrets.
//! - Never reads or modifies DSH's `.credentials.yaml`.
//! - Only permits loopback (`127.0.0.1` / `localhost`) HTTP targets.
//! - Uses atomic sibling-temp-file replacement and timestamped backups.

use anyhow::{bail, Context, Result};
use chrono::Local;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub const DEFAULT_DSH_PROVIDER_ID: &str = "maxnova35b";
pub const DEFAULT_DSH_API_KEY_ENV: &str = "MAXNOVA35B_API_KEY";
pub const DEFAULT_WB_MODEL_ID: &str = "MaxNova";
pub const DEFAULT_WB_MODEL_NAME: &str = "MaxNova";
pub const DEFAULT_WB_API_KEY_PLACEHOLDER: &str = "local";
pub const DEFAULT_MAX_CONTEXT: u64 = 1_048_576;
pub const DEFAULT_MAX_OUTPUT_TOKENS: u64 = 8_192;
const BACKUP_MARKER: &str = ".bak-maxnova-";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentKind {
    WorkBuddy,
    DeepSeekHarness,
}

impl AgentKind {
    pub fn as_str(self) -> &'static str {
        match self {
            AgentKind::WorkBuddy => "workbuddy",
            AgentKind::DeepSeekHarness => "dsh",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            AgentKind::WorkBuddy => "WorkBuddy",
            AgentKind::DeepSeekHarness => "DeepSeek Harness",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BridgeStatus {
    NotInstalled,
    Disconnected,
    Connected,
    Stale,
}

/// Desired local MaxNova bridge target configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BridgeTarget {
    /// Loopback OpenAI-compatible base URL, e.g. `http://127.0.0.1:18098/v1`.
    pub api_base_url: String,
    /// Model ID exposed by MaxNova, e.g. `MaxNova`.
    pub model_id: String,
    /// Display name shown inside the client UI.
    pub model_name: String,
    /// Context window tokens.
    pub max_context: u64,
    /// Maximum output tokens.
    pub max_output_tokens: u64,
    /// Provider key inside DSH `llm-pi-ai.config.providers`.
    pub dsh_provider_id: String,
    /// Environment/credential key name referenced by DSH (`apiKeyEnv`).
    pub dsh_api_key_env: String,
    /// Placeholder key written to WorkBuddy only if no existing key is present.
    pub wb_api_key_placeholder: String,
}

impl BridgeTarget {
    pub fn new(port: u16, model_id: impl Into<String>) -> Self {
        let model_id = model_id.into();
        let model_name = model_id.clone();
        Self {
            api_base_url: format!("http://127.0.0.1:{port}/v1"),
            model_id,
            model_name,
            max_context: DEFAULT_MAX_CONTEXT,
            max_output_tokens: DEFAULT_MAX_OUTPUT_TOKENS,
            dsh_provider_id: DEFAULT_DSH_PROVIDER_ID.to_string(),
            dsh_api_key_env: DEFAULT_DSH_API_KEY_ENV.to_string(),
            wb_api_key_placeholder: DEFAULT_WB_API_KEY_PLACEHOLDER.to_string(),
        }
    }

    pub fn validate(&self) -> Result<String> {
        let normalized = normalize_loopback_base_url(&self.api_base_url)?;
        if self.model_id.trim().is_empty() {
            bail!("model_id must not be empty");
        }
        if self.dsh_provider_id.trim().is_empty()
            || !self
                .dsh_provider_id
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        {
            bail!("dsh_provider_id contains invalid characters");
        }
        Ok(normalized)
    }
}

/// Optional explicit path overrides used for isolated temp-copy testing.
#[derive(Debug, Clone)]
pub struct ClientPaths {
    pub wb_exe: Option<PathBuf>,
    pub wb_models_json: PathBuf,
    pub dsh_exe: Option<PathBuf>,
    pub dsh_cordis_patch: PathBuf,
    pub dsh_credentials_yaml: Option<PathBuf>,
}

impl ClientPaths {
    /// Discover default installation and config paths for the current Windows user.
    pub fn discover_default() -> Self {
        let home = std::env::var_os("USERPROFILE")
            .map(PathBuf::from)
            .unwrap_or_default();
        let local_app_data = std::env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .unwrap_or_default();
        let program_files = std::env::var_os("ProgramFiles")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"C:\Program Files"));

        let wb_exe = {
            let p = program_files.join("WorkBuddy").join("WorkBuddy.exe");
            if p.is_file() { Some(p) } else { None }
        };
        let wb_models_json = home.join(".workbuddy").join("models.json");

        let dsh_exe = {
            let p = local_app_data
                .join("Programs")
                .join("DeepSeek Harness")
                .join("DeepSeek Harness.exe");
            if p.is_file() { Some(p) } else { None }
        };
        let desktop_patch = home
            .join(".dsh")
            .join("profiles")
            .join("desktop")
            .join("cordis.patch.yml");
        let web_patch = home
            .join(".dsh")
            .join("profiles")
            .join("web")
            .join("cordis.patch.yml");
        let dsh_cordis_patch = if desktop_patch.is_file() || !web_patch.is_file() {
            desktop_patch
        } else {
            web_patch
        };
        let cred = home.join(".dsh").join(".credentials.yaml");
        let dsh_credentials_yaml = if cred.is_file() { Some(cred) } else { None };

        Self {
            wb_exe,
            wb_models_json,
            dsh_exe,
            dsh_cordis_patch,
            dsh_credentials_yaml,
        }
    }
}

/// Redacted client detection and bridge status snapshot.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectedClient {
    pub kind: AgentKind,
    pub display_name: String,
    pub installed: bool,
    pub version: Option<String>,
    pub executable_path: Option<String>,
    pub config_path: String,
    pub config_exists: bool,
    pub credentials_file_present: Option<bool>,
    pub status: BridgeStatus,
    pub configured_url: Option<String>,
    pub configured_model_id: Option<String>,
    pub backup_count: usize,
    pub latest_backup: Option<String>,
    pub detail: String,
}

/// Result returned by connect / disconnect / restore operations.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BridgeActionResult {
    pub ok: bool,
    pub kind: AgentKind,
    pub action: String,
    pub config_path: String,
    pub backup_path: Option<String>,
    pub restored_from: Option<String>,
    pub readback_verified: bool,
    pub previous_status: BridgeStatus,
    pub status: BridgeStatus,
    pub configured_url: Option<String>,
    pub configured_model_id: Option<String>,
    pub error: Option<String>,
}

/// Result of a loopback HTTP probe against local MaxNova.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbeResult {
    pub ok: bool,
    pub url: String,
    pub status_code: Option<u16>,
    pub latency_ms: u64,
    pub body_preview: Option<String>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Default)]
struct ConfiguredEntry {
    url: Option<String>,
    model_id: Option<String>,
    api_key_env: Option<String>,
}

/// Validate and normalize a loopback OpenAI-compatible base URL (no trailing slash).
pub fn normalize_loopback_base_url(raw: &str) -> Result<String> {
    let s = raw.trim().trim_end_matches('/');
    let rest = s
        .strip_prefix("http://")
        .ok_or_else(|| anyhow::anyhow!("bridge URL must use http:// on loopback"))?;
    if rest.contains('@') {
        bail!("bridge URL must not contain embedded credentials");
    }
    let (host_port, _path) = match rest.split_once('/') {
        Some((hp, p)) => (hp, p),
        None => (rest, ""),
    };
    let (host, port_str) = host_port
        .rsplit_once(':')
        .ok_or_else(|| anyhow::anyhow!("bridge URL must include an explicit port"))?;
    let host_lc = host.to_ascii_lowercase();
    if host_lc != "127.0.0.1" && host_lc != "localhost" {
        bail!("bridge URL must target loopback (127.0.0.1 or localhost), got {host}");
    }
    let port: u16 = port_str
        .parse()
        .with_context(|| format!("invalid port in bridge URL: {port_str}"))?;
    if port == 0 {
        bail!("bridge URL port must be non-zero");
    }
    Ok(s.to_string())
}

fn parse_loopback_addr_and_path(base_url: &str, suffix: &str) -> Result<(SocketAddr, String, String)> {
    let norm = normalize_loopback_base_url(base_url)?;
    let rest = norm.strip_prefix("http://").unwrap();
    let (host_port, path) = match rest.split_once('/') {
        Some((hp, p)) => (hp, format!("/{p}")),
        None => (rest, String::new()),
    };
    let (_host, port_str) = host_port.rsplit_once(':').unwrap();
    let port: u16 = port_str.parse()?;
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let full_path = format!("{}{}", path.trim_end_matches('/'), suffix);
    Ok((addr, host_port.to_string(), full_path))
}

/// Perform a short, timeout-bounded loopback HTTP GET probe against `<base_url>/models`.
pub fn probe_local_endpoint(base_url: &str, timeout: Duration) -> ProbeResult {
    let start = Instant::now();
    let target_url = format!("{}/models", base_url.trim().trim_end_matches('/'));
    let (addr, host_header, path) = match parse_loopback_addr_and_path(base_url, "/models") {
        Ok(v) => v,
        Err(e) => {
            return ProbeResult {
                ok: false,
                url: target_url,
                status_code: None,
                latency_ms: start.elapsed().as_millis() as u64,
                body_preview: None,
                error: Some(e.to_string()),
            };
        }
    };

    let mut stream = match TcpStream::connect_timeout(&addr, timeout) {
        Ok(s) => s,
        Err(e) => {
            return ProbeResult {
                ok: false,
                url: target_url,
                status_code: None,
                latency_ms: start.elapsed().as_millis() as u64,
                body_preview: None,
                error: Some(e.to_string()),
            };
        }
    };
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    let req = format!(
        "GET {path} HTTP/1.1\r\nHost: {host_header}\r\nAccept: application/json\r\nConnection: close\r\n\r\n"
    );
    if let Err(e) = stream.write_all(req.as_bytes()) {
        return ProbeResult {
            ok: false,
            url: target_url,
            status_code: None,
            latency_ms: start.elapsed().as_millis() as u64,
            body_preview: None,
            error: Some(e.to_string()),
        };
    }

    let mut buf = Vec::with_capacity(4096);
    let mut chunk = [0u8; 1024];
    loop {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                buf.extend_from_slice(&chunk[..n]);
                if buf.len() >= 16_384 {
                    break;
                }
            }
            Err(_) => break,
        }
    }

    let latency_ms = start.elapsed().as_millis() as u64;
    let raw = String::from_utf8_lossy(&buf);
    let (headers, body) = raw
        .split_once("\r\n\r\n")
        .or_else(|| raw.split_once("\n\n"))
        .unwrap_or((&raw, ""));
    let status_code = headers
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse::<u16>().ok());
    let ok = status_code.is_some_and(|c| (200..300).contains(&c));
    let preview = if body.is_empty() {
        None
    } else {
        Some(body.chars().take(256).collect())
    };
    ProbeResult {
        ok,
        url: target_url,
        status_code,
        latency_ms,
        body_preview: preview,
        error: if ok {
            None
        } else if status_code.is_none() {
            Some("no valid HTTP response".to_string())
        } else {
            None
        },
    }
}

/// Detect installed WorkBuddy and DeepSeek Harness clients and evaluate bridge status.
pub fn detect_clients(paths: &ClientPaths, target: &BridgeTarget) -> Vec<DetectedClient> {
    vec![
        detect_workbuddy(paths, target),
        detect_dsh(paths, target),
    ]
}

pub fn detect_workbuddy(paths: &ClientPaths, target: &BridgeTarget) -> DetectedClient {
    let config_exists = paths.wb_models_json.is_file();
    let config_dir_exists = paths.wb_models_json.parent().is_some_and(|p| p.is_dir());
    let installed = paths.wb_exe.as_ref().is_some_and(|p| p.is_file()) || config_dir_exists;
    let version = paths.wb_exe.as_deref().and_then(read_windows_product_version);
    let backups = list_maxnova_backups(&paths.wb_models_json);
    let entry = if config_exists {
        read_workbuddy_entry(&paths.wb_models_json, &target.model_id).ok().flatten()
    } else {
        None
    };
    let status = evaluate_status(installed, entry.as_ref(), target);
    let detail = match status {
        BridgeStatus::NotInstalled => "WorkBuddy installation/config directory not found".to_string(),
        BridgeStatus::Disconnected => "MaxNova entry not configured in models.json".to_string(),
        BridgeStatus::Connected => "MaxNova entry matches active URL and model ID".to_string(),
        BridgeStatus::Stale => "MaxNova entry differs from active URL or model ID; reconnect recommended".to_string(),
    };
    DetectedClient {
        kind: AgentKind::WorkBuddy,
        display_name: AgentKind::WorkBuddy.display_name().to_string(),
        installed,
        version,
        executable_path: paths.wb_exe.as_ref().map(|p| p.to_string_lossy().into_owned()),
        config_path: paths.wb_models_json.to_string_lossy().into_owned(),
        config_exists,
        credentials_file_present: None,
        status,
        configured_url: entry.as_ref().and_then(|e| e.url.clone()),
        configured_model_id: entry.as_ref().and_then(|e| e.model_id.clone()),
        backup_count: backups.len(),
        latest_backup: backups.first().map(|p| p.to_string_lossy().into_owned()),
        detail,
    }
}

pub fn detect_dsh(paths: &ClientPaths, target: &BridgeTarget) -> DetectedClient {
    let config_exists = paths.dsh_cordis_patch.is_file();
    let config_dir_exists = paths.dsh_cordis_patch.parent().is_some_and(|p| p.is_dir());
    let installed = paths.dsh_exe.as_ref().is_some_and(|p| p.is_file()) || config_dir_exists;
    let version = paths.dsh_exe.as_deref().and_then(read_windows_product_version);
    let backups = list_maxnova_backups(&paths.dsh_cordis_patch);
    let entry = if config_exists {
        read_dsh_entry(&paths.dsh_cordis_patch, &target.dsh_provider_id).ok().flatten()
    } else {
        None
    };
    let status = evaluate_status(installed, entry.as_ref(), target);
    let detail = match status {
        BridgeStatus::NotInstalled => "DeepSeek Harness installation/profile not found".to_string(),
        BridgeStatus::Disconnected => "MaxNova provider not configured in cordis.patch.yml".to_string(),
        BridgeStatus::Connected => "MaxNova provider matches active URL and model ID".to_string(),
        BridgeStatus::Stale => "MaxNova provider differs from active URL or model ID; reconnect recommended".to_string(),
    };
    DetectedClient {
        kind: AgentKind::DeepSeekHarness,
        display_name: AgentKind::DeepSeekHarness.display_name().to_string(),
        installed,
        version,
        executable_path: paths.dsh_exe.as_ref().map(|p| p.to_string_lossy().into_owned()),
        config_path: paths.dsh_cordis_patch.to_string_lossy().into_owned(),
        config_exists,
        credentials_file_present: Some(paths.dsh_credentials_yaml.as_ref().is_some_and(|p| p.is_file())),
        status,
        configured_url: entry.as_ref().and_then(|e| e.url.clone()),
        configured_model_id: entry.as_ref().and_then(|e| e.model_id.clone()),
        backup_count: backups.len(),
        latest_backup: backups.first().map(|p| p.to_string_lossy().into_owned()),
        detail,
    }
}

fn evaluate_status(installed: bool, entry: Option<&ConfiguredEntry>, target: &BridgeTarget) -> BridgeStatus {
    if !installed {
        return BridgeStatus::NotInstalled;
    }
    let Some(e) = entry else {
        return BridgeStatus::Disconnected;
    };
    let want_url = target.api_base_url.trim().trim_end_matches('/');
    let got_url = e.url.as_deref().unwrap_or("").trim().trim_end_matches('/');
    let got_model = e.model_id.as_deref().unwrap_or("").trim();
    if got_url.eq_ignore_ascii_case(want_url) && got_model == target.model_id.trim() {
        BridgeStatus::Connected
    } else {
        BridgeStatus::Stale
    }
}

/// Connect (or reconnect) WorkBuddy `models.json` to `target`.
/// Always creates a timestamped backup first when the file already exists.
pub fn connect_workbuddy(paths: &ClientPaths, target: &BridgeTarget) -> BridgeActionResult {
    let prev = detect_workbuddy(paths, target).status;
    let res = (|| -> Result<(Option<PathBuf>, ConfiguredEntry)> {
        let norm_url = target.validate()?;
        let backup = if paths.wb_models_json.is_file() {
            Some(create_timestamped_backup(&paths.wb_models_json)?)
        } else {
            None
        };
        let (mut items, original_non_maxnova) = if paths.wb_models_json.is_file() {
            let raw = fs::read_to_string(&paths.wb_models_json)
                .with_context(|| format!("failed to read {}", paths.wb_models_json.display()))?;
            let val: Value = serde_json::from_str(&raw)
                .with_context(|| format!("invalid JSON in {}", paths.wb_models_json.display()))?;
            let arr = val
                .as_array()
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("WorkBuddy models.json must be a top-level JSON array"))?;
            let others: Vec<Value> = arr
                .iter()
                .filter(|v| !is_wb_maxnova_entry(v, &target.model_id))
                .cloned()
                .collect();
            (arr, others)
        } else {
            if let Some(parent) = paths.wb_models_json.parent() {
                fs::create_dir_all(parent)?;
            }
            (Vec::new(), Vec::new())
        };

        let existing_idx = items.iter().position(|v| is_wb_maxnova_entry(v, &target.model_id));
        let existing_api_key = existing_idx
            .and_then(|i| items[i].get("apiKey"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string());

        let entry = json!({
            "id": target.model_id,
            "name": target.model_name,
            "vendor": "Custom",
            "url": norm_url,
            "apiKey": existing_api_key.unwrap_or_else(|| target.wb_api_key_placeholder.clone()),
            "supportsToolCall": true,
            "supportsImages": true,
            "supportsReasoning": true,
            "useCustomProtocol": false,
            "reasoning": {
                "defaultEffort": "high",
                "supportedEfforts": ["low", "medium", "high"]
            },
            "maxInputTokens": target.max_context,
            "maxOutputTokens": target.max_output_tokens,
        });

        match existing_idx {
            Some(i) => items[i] = entry,
            None => items.push(entry),
        }

        let mut serialized = serde_json::to_string_pretty(&items)?;
        serialized.push('\n');
        write_atomic(&paths.wb_models_json, serialized.as_bytes())?;

        // Readback verification: confirm MaxNova entry AND all non-MaxNova entries intact.
        let readback_raw = fs::read_to_string(&paths.wb_models_json)?;
        let readback_val: Value = serde_json::from_str(&readback_raw)?;
        let readback_arr = readback_val
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("readback models.json is not an array"))?;
        let readback_others: Vec<Value> = readback_arr
            .iter()
            .filter(|v| !is_wb_maxnova_entry(v, &target.model_id))
            .cloned()
            .collect();
        if readback_others != original_non_maxnova {
            bail!("readback verification failed: non-MaxNova WorkBuddy entries changed");
        }
        let readback_entry = read_workbuddy_entry(&paths.wb_models_json, &target.model_id)?
            .ok_or_else(|| anyhow::anyhow!("readback verification failed: MaxNova entry missing"))?;
        if evaluate_status(true, Some(&readback_entry), target) != BridgeStatus::Connected {
            bail!("readback verification failed: MaxNova entry does not match target");
        }

        Ok((backup, readback_entry))
    })();

    match res {
        Ok((backup, entry)) => BridgeActionResult {
            ok: true,
            kind: AgentKind::WorkBuddy,
            action: if prev == BridgeStatus::Stale { "reconnect".into() } else { "connect".into() },
            config_path: paths.wb_models_json.to_string_lossy().into_owned(),
            backup_path: backup.map(|p| p.to_string_lossy().into_owned()),
            restored_from: None,
            readback_verified: true,
            previous_status: prev,
            status: BridgeStatus::Connected,
            configured_url: entry.url,
            configured_model_id: entry.model_id,
            error: None,
        },
        Err(e) => BridgeActionResult {
            ok: false,
            kind: AgentKind::WorkBuddy,
            action: "connect".into(),
            config_path: paths.wb_models_json.to_string_lossy().into_owned(),
            backup_path: None,
            restored_from: None,
            readback_verified: false,
            previous_status: prev,
            status: detect_workbuddy(paths, target).status,
            configured_url: None,
            configured_model_id: None,
            error: Some(e.to_string()),
        },
    }
}

/// Remove ONLY the MaxNova entry from WorkBuddy `models.json`, creating a backup first.
pub fn disconnect_workbuddy(paths: &ClientPaths, target: &BridgeTarget) -> BridgeActionResult {
    let prev = detect_workbuddy(paths, target).status;
    let res = (|| -> Result<Option<PathBuf>> {
        if !paths.wb_models_json.is_file() {
            return Ok(None);
        }
        let backup = create_timestamped_backup(&paths.wb_models_json)?;
        let raw = fs::read_to_string(&paths.wb_models_json)?;
        let val: Value = serde_json::from_str(&raw)?;
        let arr = val
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("WorkBuddy models.json must be a top-level JSON array"))?;
        let remaining: Vec<Value> = arr
            .iter()
            .filter(|v| !is_wb_maxnova_entry(v, &target.model_id))
            .cloned()
            .collect();
        let mut serialized = serde_json::to_string_pretty(&remaining)?;
        serialized.push('\n');
        write_atomic(&paths.wb_models_json, serialized.as_bytes())?;

        // Verify readback.
        let readback: Value = serde_json::from_str(&fs::read_to_string(&paths.wb_models_json)?)?;
        let readback_arr = readback
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("readback models.json is not an array"))?;
        if readback_arr.iter().any(|v| is_wb_maxnova_entry(v, &target.model_id)) {
            bail!("readback verification failed: MaxNova entry still present");
        }
        if *readback_arr != remaining {
            bail!("readback verification failed: remaining entries changed");
        }
        Ok(Some(backup))
    })();

    match res {
        Ok(backup) => BridgeActionResult {
            ok: true,
            kind: AgentKind::WorkBuddy,
            action: "disconnect".into(),
            config_path: paths.wb_models_json.to_string_lossy().into_owned(),
            backup_path: backup.map(|p| p.to_string_lossy().into_owned()),
            restored_from: None,
            readback_verified: true,
            previous_status: prev,
            status: detect_workbuddy(paths, target).status,
            configured_url: None,
            configured_model_id: None,
            error: None,
        },
        Err(e) => BridgeActionResult {
            ok: false,
            kind: AgentKind::WorkBuddy,
            action: "disconnect".into(),
            config_path: paths.wb_models_json.to_string_lossy().into_owned(),
            backup_path: None,
            restored_from: None,
            readback_verified: false,
            previous_status: prev,
            status: detect_workbuddy(paths, target).status,
            configured_url: None,
            configured_model_id: None,
            error: Some(e.to_string()),
        },
    }
}

/// Connect (or reconnect) DeepSeek Harness `cordis.patch.yml` to `target`.
/// Line-preserving patch: ONLY touches the MaxNova provider block inside
/// `llm-pi-ai.config.providers`, leaving all other lines byte-for-byte intact.
pub fn connect_dsh(paths: &ClientPaths, target: &BridgeTarget) -> BridgeActionResult {
    let prev = detect_dsh(paths, target).status;
    let res = (|| -> Result<(PathBuf, ConfiguredEntry)> {
        let norm_url = target.validate()?;
        if !paths.dsh_cordis_patch.is_file() {
            bail!("DSH cordis.patch.yml not found at {}", paths.dsh_cordis_patch.display());
        }
        let backup = create_timestamped_backup(&paths.dsh_cordis_patch)?;
        let raw = fs::read_to_string(&paths.dsh_cordis_patch)?;
        let newline = if raw.contains("\r\n") { "\r\n" } else { "\n" };
        let had_trailing_nl = raw.ends_with('\n');
        let lines: Vec<&str> = raw.lines().collect();

        let (prov_start, prov_end, prov_indent) = find_dsh_providers_section(&lines)
            .ok_or_else(|| anyhow::anyhow!("could not locate llm-pi-ai config.providers section in cordis.patch.yml"))?;
        let entry_indent = prov_indent + 2;
        let existing_range = find_dsh_maxnova_provider_block(&lines, prov_start, prov_end, entry_indent, &target.dsh_provider_id);

        let preserved_key_env = existing_range
            .and_then(|(s, e)| parse_dsh_provider_block(&lines[s..e]).api_key_env)
            .unwrap_or_else(|| target.dsh_api_key_env.clone());

        let new_block = format_dsh_provider_block(
            entry_indent,
            &target.dsh_provider_id,
            &preserved_key_env,
            &norm_url,
            target,
        );

        let mut out_lines: Vec<String> = Vec::with_capacity(lines.len() + new_block.len());
        match existing_range {
            Some((s, e)) => {
                out_lines.extend(lines[..s].iter().map(|s| (*s).to_string()));
                out_lines.extend(new_block);
                out_lines.extend(lines[e..].iter().map(|s| (*s).to_string()));
            }
            None => {
                out_lines.extend(lines[..prov_end].iter().map(|s| (*s).to_string()));
                out_lines.extend(new_block);
                out_lines.extend(lines[prov_end..].iter().map(|s| (*s).to_string()));
            }
        }
        // Keep top-level `agent-default-model` synchronized when its provider points to MaxNova.
        let mut in_default_block = false;
        let mut default_uses_maxnova = false;
        for line in &mut out_lines {
            let lead = leading_spaces(line);
            let trimmed = line.trim();
            if lead == 0 && trimmed.starts_with("- ") {
                in_default_block = trimmed == "- id: agent-default-model";
                default_uses_maxnova = false;
            } else if in_default_block {
                if let Some(pv) = trimmed.strip_prefix("provider:") {
                    let p = pv.trim().trim_matches('"').trim_matches('\'');
                    default_uses_maxnova = p == target.dsh_provider_id
                        || p.eq_ignore_ascii_case("maxnova")
                        || p.eq_ignore_ascii_case("maxnova35b");
                } else if default_uses_maxnova && trimmed.starts_with("model:") {
                    let indent = " ".repeat(lead);
                    *line = format!("{indent}model: {}", target.model_id);
                    default_uses_maxnova = false;
                }
            }
        }

        let mut out = out_lines.join(newline);
        if had_trailing_nl {
            out.push_str(newline);
        }
        write_atomic(&paths.dsh_cordis_patch, out.as_bytes())?;

        // Readback verification.
        let readback_entry = read_dsh_entry(&paths.dsh_cordis_patch, &target.dsh_provider_id)?
            .ok_or_else(|| anyhow::anyhow!("readback verification failed: MaxNova provider missing"))?;
        if evaluate_status(true, Some(&readback_entry), target) != BridgeStatus::Connected {
            bail!("readback verification failed: MaxNova provider does not match target");
        }
        Ok((backup, readback_entry))
    })();

    match res {
        Ok((backup, entry)) => BridgeActionResult {
            ok: true,
            kind: AgentKind::DeepSeekHarness,
            action: if prev == BridgeStatus::Stale { "reconnect".into() } else { "connect".into() },
            config_path: paths.dsh_cordis_patch.to_string_lossy().into_owned(),
            backup_path: Some(backup.to_string_lossy().into_owned()),
            restored_from: None,
            readback_verified: true,
            previous_status: prev,
            status: BridgeStatus::Connected,
            configured_url: entry.url,
            configured_model_id: entry.model_id,
            error: None,
        },
        Err(e) => BridgeActionResult {
            ok: false,
            kind: AgentKind::DeepSeekHarness,
            action: "connect".into(),
            config_path: paths.dsh_cordis_patch.to_string_lossy().into_owned(),
            backup_path: None,
            restored_from: None,
            readback_verified: false,
            previous_status: prev,
            status: detect_dsh(paths, target).status,
            configured_url: None,
            configured_model_id: None,
            error: Some(e.to_string()),
        },
    }
}

/// Remove ONLY the MaxNova provider block from DSH `cordis.patch.yml`, creating a backup first.
pub fn disconnect_dsh(paths: &ClientPaths, target: &BridgeTarget) -> BridgeActionResult {
    let prev = detect_dsh(paths, target).status;
    let res = (|| -> Result<Option<PathBuf>> {
        if !paths.dsh_cordis_patch.is_file() {
            return Ok(None);
        }
        let backup = create_timestamped_backup(&paths.dsh_cordis_patch)?;
        let raw = fs::read_to_string(&paths.dsh_cordis_patch)?;
        let newline = if raw.contains("\r\n") { "\r\n" } else { "\n" };
        let had_trailing_nl = raw.ends_with('\n');
        let lines: Vec<&str> = raw.lines().collect();

        if let Some((prov_start, prov_end, prov_indent)) = find_dsh_providers_section(&lines) {
            let entry_indent = prov_indent + 2;
            if let Some((s, e)) = find_dsh_maxnova_provider_block(&lines, prov_start, prov_end, entry_indent, &target.dsh_provider_id) {
                let mut out_lines: Vec<&str> = Vec::with_capacity(lines.len());
                out_lines.extend_from_slice(&lines[..s]);
                out_lines.extend_from_slice(&lines[e..]);
                let mut out = out_lines.join(newline);
                if had_trailing_nl {
                    out.push_str(newline);
                }
                write_atomic(&paths.dsh_cordis_patch, out.as_bytes())?;
            }
        }

        if read_dsh_entry(&paths.dsh_cordis_patch, &target.dsh_provider_id)?.is_some() {
            bail!("readback verification failed: MaxNova provider block still present");
        }
        Ok(Some(backup))
    })();

    match res {
        Ok(backup) => BridgeActionResult {
            ok: true,
            kind: AgentKind::DeepSeekHarness,
            action: "disconnect".into(),
            config_path: paths.dsh_cordis_patch.to_string_lossy().into_owned(),
            backup_path: backup.map(|p| p.to_string_lossy().into_owned()),
            restored_from: None,
            readback_verified: true,
            previous_status: prev,
            status: detect_dsh(paths, target).status,
            configured_url: None,
            configured_model_id: None,
            error: None,
        },
        Err(e) => BridgeActionResult {
            ok: false,
            kind: AgentKind::DeepSeekHarness,
            action: "disconnect".into(),
            config_path: paths.dsh_cordis_patch.to_string_lossy().into_owned(),
            backup_path: None,
            restored_from: None,
            readback_verified: false,
            previous_status: prev,
            status: detect_dsh(paths, target).status,
            configured_url: None,
            configured_model_id: None,
            error: Some(e.to_string()),
        },
    }
}

/// Restore the newest `.bak-maxnova-*` backup (or an explicit backup path) for `kind`.
pub fn restore_client_backup(
    paths: &ClientPaths,
    kind: AgentKind,
    target: &BridgeTarget,
    explicit_backup: Option<&Path>,
) -> BridgeActionResult {
    let cfg = match kind {
        AgentKind::WorkBuddy => &paths.wb_models_json,
        AgentKind::DeepSeekHarness => &paths.dsh_cordis_patch,
    };
    let prev = match kind {
        AgentKind::WorkBuddy => detect_workbuddy(paths, target).status,
        AgentKind::DeepSeekHarness => detect_dsh(paths, target).status,
    };
    let res = (|| -> Result<PathBuf> {
        let backup = match explicit_backup {
            Some(p) => p.to_path_buf(),
            None => list_maxnova_backups(cfg)
                .into_iter()
                .next()
                .ok_or_else(|| anyhow::anyhow!("no MaxNova backup found for {}", cfg.display()))?,
        };
        let bname = backup
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("");
        let cname = cfg.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if !bname.starts_with(&format!("{cname}{BACKUP_MARKER}")) {
            bail!("refusing to restore unrelated file: {}", backup.display());
        }
        let bytes = fs::read(&backup)
            .with_context(|| format!("failed to read backup {}", backup.display()))?;
        write_atomic(cfg, &bytes)?;
        let readback = fs::read(cfg)?;
        if readback != bytes {
            bail!("readback byte mismatch after restore");
        }
        Ok(backup)
    })();

    let after = match kind {
        AgentKind::WorkBuddy => detect_workbuddy(paths, target),
        AgentKind::DeepSeekHarness => detect_dsh(paths, target),
    };
    match res {
        Ok(backup) => BridgeActionResult {
            ok: true,
            kind,
            action: "restore".into(),
            config_path: cfg.to_string_lossy().into_owned(),
            backup_path: None,
            restored_from: Some(backup.to_string_lossy().into_owned()),
            readback_verified: true,
            previous_status: prev,
            status: after.status,
            configured_url: after.configured_url,
            configured_model_id: after.configured_model_id,
            error: None,
        },
        Err(e) => BridgeActionResult {
            ok: false,
            kind,
            action: "restore".into(),
            config_path: cfg.to_string_lossy().into_owned(),
            backup_path: None,
            restored_from: None,
            readback_verified: false,
            previous_status: prev,
            status: after.status,
            configured_url: after.configured_url,
            configured_model_id: after.configured_model_id,
            error: Some(e.to_string()),
        },
    }
}

/// Create a unique timestamped backup next to `config_path`.
pub fn create_timestamped_backup(config_path: &Path) -> Result<PathBuf> {
    let fname = config_path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| anyhow::anyhow!("invalid config path"))?;
    let parent = config_path
        .parent()
        .ok_or_else(|| anyhow::anyhow!("config path has no parent directory"))?;
    let ts = Local::now().format("%Y%m%d-%H%M%S");
    let mut candidate = parent.join(format!("{fname}{BACKUP_MARKER}{ts}"));
    let mut seq = 1u32;
    while candidate.exists() {
        candidate = parent.join(format!("{fname}{BACKUP_MARKER}{ts}-{seq}"));
        seq += 1;
    }
    fs::copy(config_path, &candidate)
        .with_context(|| format!("failed to backup {} -> {}", config_path.display(), candidate.display()))?;
    Ok(candidate)
}

/// List `.bak-maxnova-*` backups for `config_path`, newest-first by filename.
pub fn list_maxnova_backups(config_path: &Path) -> Vec<PathBuf> {
    let Some(fname) = config_path.file_name().and_then(|s| s.to_str()) else {
        return Vec::new();
    };
    let Some(parent) = config_path.parent() else {
        return Vec::new();
    };
    let prefix = format!("{fname}{BACKUP_MARKER}");
    let Ok(rd) = fs::read_dir(parent) else {
        return Vec::new();
    };
    let mut out: Vec<PathBuf> = rd
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.starts_with(&prefix))
        })
        .collect();
    out.sort_by(|a, b| b.file_name().cmp(&a.file_name()));
    out
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path
        .parent()
        .ok_or_else(|| anyhow::anyhow!("path has no parent: {}", path.display()))?;
    fs::create_dir_all(parent)?;
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp = parent.join(format!(
        ".{}.maxnova-tmp-{}-{nanos}",
        path.file_name().and_then(|s| s.to_str()).unwrap_or("cfg"),
        std::process::id()
    ));
    {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    if path.exists() {
        let _ = fs::remove_file(path);
    }
    fs::rename(&tmp, path).or_else(|_| {
        let res = fs::copy(&tmp, path).map(|_| ());
        let _ = fs::remove_file(&tmp);
        res
    })?;
    Ok(())
}

fn is_wb_maxnova_entry(v: &Value, model_id: &str) -> bool {
    let Some(id) = v.get("id").and_then(|x| x.as_str()) else {
        return false;
    };
    id == model_id || id.eq_ignore_ascii_case("MaxNova")
}

fn read_workbuddy_entry(path: &Path, model_id: &str) -> Result<Option<ConfiguredEntry>> {
    let raw = fs::read_to_string(path)?;
    let val: Value = serde_json::from_str(&raw)?;
    let Some(arr) = val.as_array() else {
        return Ok(None);
    };
    let Some(m) = arr.iter().find(|v| is_wb_maxnova_entry(v, model_id)) else {
        return Ok(None);
    };
    Ok(Some(ConfiguredEntry {
        url: m.get("url").and_then(|v| v.as_str()).map(|s| s.to_string()),
        model_id: m.get("id").and_then(|v| v.as_str()).map(|s| s.to_string()),
        api_key_env: None,
    }))
}

fn leading_spaces(line: &str) -> usize {
    line.chars().take_while(|c| *c == ' ').count()
}

/// Locate the `providers:` section inside `- id: llm-pi-ai` in `cordis.patch.yml`.
/// Returns `(content_start, content_end, providers_indent)`.
fn find_dsh_providers_section(lines: &[&str]) -> Option<(usize, usize, usize)> {
    let mut i = 0usize;
    while i < lines.len() {
        let t = lines[i].trim_start();
        if leading_spaces(lines[i]) == 0 && t == "- id: llm-pi-ai" {
            let block_start = i + 1;
            let mut block_end = lines.len();
            for (j, line) in lines.iter().enumerate().skip(block_start) {
                if leading_spaces(line) == 0 && line.starts_with("- ") {
                    block_end = j;
                    break;
                }
            }
            for (j, line) in lines.iter().enumerate().take(block_end).skip(block_start) {
                if line.trim() == "providers:" {
                    let p_indent = leading_spaces(line);
                    let mut p_end = block_end;
                    for (k, pl) in lines.iter().enumerate().take(block_end).skip(j + 1) {
                        let pt = pl.trim();
                        if !pt.is_empty() && !pt.starts_with('#') && leading_spaces(pl) <= p_indent {
                            p_end = k;
                            break;
                        }
                    }
                    return Some((j + 1, p_end, p_indent));
                }
            }
            return None;
        }
        i += 1;
    }
    None
}

fn find_dsh_maxnova_provider_block(
    lines: &[&str],
    prov_start: usize,
    prov_end: usize,
    entry_indent: usize,
    provider_id: &str,
) -> Option<(usize, usize)> {
    let mut i = prov_start;
    while i < prov_end {
        let line = lines[i];
        let t = line.trim();
        if !t.is_empty() && !t.starts_with('#') && leading_spaces(line) == entry_indent {
            if let Some(key) = t.strip_suffix(':').map(str::trim) {
                if key == provider_id || key.eq_ignore_ascii_case("maxnova") || key.eq_ignore_ascii_case("maxnova35b") {
                    let mut end = prov_end;
                    for (j, nl) in lines.iter().enumerate().take(prov_end).skip(i + 1) {
                        let nt = nl.trim();
                        if !nt.is_empty() && !nt.starts_with('#') && leading_spaces(nl) <= entry_indent {
                            end = j;
                            break;
                        }
                    }
                    return Some((i, end));
                }
            }
        }
        i += 1;
    }
    None
}

fn parse_dsh_provider_block(block: &[&str]) -> ConfiguredEntry {
    let mut out = ConfiguredEntry::default();
    for line in block {
        let t = line.trim();
        if let Some(v) = t.strip_prefix("baseURL:") {
            out.url = Some(v.trim().trim_matches('"').trim_matches('\'').to_string());
        } else if let Some(v) = t.strip_prefix("apiKeyEnv:") {
            out.api_key_env = Some(v.trim().trim_matches('"').trim_matches('\'').to_string());
        } else if let Some(v) = t.strip_prefix("- id:") {
            if out.model_id.is_none() {
                out.model_id = Some(v.trim().trim_matches('"').trim_matches('\'').to_string());
            }
        }
    }
    out
}

fn read_dsh_entry(path: &Path, provider_id: &str) -> Result<Option<ConfiguredEntry>> {
    let raw = fs::read_to_string(path)?;
    let lines: Vec<&str> = raw.lines().collect();
    let Some((ps, pe, pi)) = find_dsh_providers_section(&lines) else {
        return Ok(None);
    };
    let Some((s, e)) = find_dsh_maxnova_provider_block(&lines, ps, pe, pi + 2, provider_id) else {
        return Ok(None);
    };
    Ok(Some(parse_dsh_provider_block(&lines[s..e])))
}

fn format_dsh_provider_block(
    indent: usize,
    provider_id: &str,
    api_key_env: &str,
    base_url: &str,
    target: &BridgeTarget,
) -> Vec<String> {
    let p = " ".repeat(indent);
    let c = " ".repeat(indent + 2);
    let m = " ".repeat(indent + 4);
    let f = " ".repeat(indent + 6);
    let a = " ".repeat(indent + 8);
    vec![
        format!("{p}{provider_id}:"),
        format!("{c}apiKeyEnv: {api_key_env}"),
        format!("{c}api: openai-completions"),
        format!("{c}baseURL: {base_url}"),
        format!("{c}models:"),
        format!("{m}- id: {}", target.model_id),
        format!("{f}name: {}", target.model_name),
        format!("{f}contextWindow: {}", target.max_context),
        format!("{f}maxTokens: {}", target.max_output_tokens),
        format!("{f}input:"),
        format!("{a}- text"),
        format!("{a}- image"),
        format!("{f}reasoningEfforts:"),
        format!("{a}off: null"),
        format!("{a}low: low"),
        format!("{a}medium: medium"),
        format!("{a}high: high"),
    ]
}

/// Redact secret-looking fields in any JSON value before displaying or logging.
pub fn redact_json_secrets(val: &Value) -> Value {
    match val {
        Value::Object(map) => {
            let mut out = serde_json::Map::new();
            for (k, v) in map {
                let kl = k.to_ascii_lowercase();
                if kl.contains("key")
                    || kl.contains("token")
                    || kl.contains("secret")
                    || kl.contains("password")
                    || kl.contains("auth")
                {
                    if let Value::String(s) = v {
                        out.insert(k.clone(), json!(format!("<REDACTED len={}>", s.len())));
                        continue;
                    }
                }
                out.insert(k.clone(), redact_json_secrets(v));
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(redact_json_secrets).collect()),
        other => other.clone(),
    }
}

#[cfg(windows)]
#[allow(non_snake_case)]
fn read_windows_product_version(exe: &Path) -> Option<String> {
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;

    #[repr(C)]
    struct VsFixedFileInfo {
        dw_signature: u32,
        dw_struc_version: u32,
        dw_file_version_ms: u32,
        dw_file_version_ls: u32,
        dw_product_version_ms: u32,
        dw_product_version_ls: u32,
        dw_file_flags_mask: u32,
        dw_file_flags: u32,
        dw_file_os: u32,
        dw_file_type: u32,
        dw_file_subtype: u32,
        dw_file_date_ms: u32,
        dw_file_date_ls: u32,
    }

    #[link(name = "version")]
    extern "system" {
        fn GetFileVersionInfoSizeW(lptstr_filename: *const u16, lpdw_handle: *mut u32) -> u32;
        fn GetFileVersionInfoW(
            lptstr_filename: *const u16,
            dw_handle: u32,
            dw_len: u32,
            lp_data: *mut c_void,
        ) -> i32;
        fn VerQueryValueW(
            p_block: *const c_void,
            lp_sub_block: *const u16,
            lplp_buffer: *mut *mut c_void,
            pu_len: *mut u32,
        ) -> i32;
    }

    let wide_path: Vec<u16> = exe
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let mut handle: u32 = 0;
    let size = unsafe { GetFileVersionInfoSizeW(wide_path.as_ptr(), &mut handle) };
    if size == 0 {
        return None;
    }
    let mut buf = vec![0u32; (size as usize).div_ceil(4)];
    let ok = unsafe {
        GetFileVersionInfoW(
            wide_path.as_ptr(),
            handle,
            size,
            buf.as_mut_ptr().cast::<c_void>(),
        )
    };
    if ok == 0 {
        return None;
    }
    let root: [u16; 2] = [b'\\' as u16, 0];
    let mut val_ptr: *mut c_void = std::ptr::null_mut();
    let mut val_len: u32 = 0;
    let queried = unsafe {
        VerQueryValueW(
            buf.as_ptr().cast::<c_void>(),
            root.as_ptr(),
            &mut val_ptr,
            &mut val_len,
        )
    };
    if queried == 0
        || val_ptr.is_null()
        || (val_len as usize) < std::mem::size_of::<VsFixedFileInfo>()
    {
        return None;
    }
    let info = unsafe { std::ptr::read_unaligned(val_ptr.cast::<VsFixedFileInfo>()) };
    if info.dw_signature != 0xFEEF_04BD {
        return None;
    }
    let major = (info.dw_file_version_ms >> 16) & 0xFFFF;
    let minor = info.dw_file_version_ms & 0xFFFF;
    let build = (info.dw_file_version_ls >> 16) & 0xFFFF;
    let rev = info.dw_file_version_ls & 0xFFFF;
    if rev == 0 {
        Some(format!("{major}.{minor}.{build}"))
    } else {
        Some(format!("{major}.{minor}.{build}.{rev}"))
    }
}

#[cfg(not(windows))]
fn read_windows_product_version(_exe: &Path) -> Option<String> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::BufRead;
    use std::net::TcpListener;

    fn make_temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "maxnova_agent_bridge_test_{label}_{}_{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn temp_paths(dir: &Path) -> ClientPaths {
        ClientPaths {
            wb_exe: None,
            wb_models_json: dir.join("wb").join("models.json"),
            dsh_exe: None,
            dsh_cordis_patch: dir.join("dsh").join("cordis.patch.yml"),
            dsh_credentials_yaml: None,
        }
    }

    #[test]
    fn workbuddy_full_lifecycle_preserves_other_providers_and_keys() {
        let dir = make_temp_dir("wb_lifecycle");
        let paths = temp_paths(&dir);
        fs::create_dir_all(paths.wb_models_json.parent().unwrap()).unwrap();

        let initial = json!([
            {
                "id": "OtherProvider",
                "name": "OtherProvider",
                "vendor": "Custom",
                "url": "http://127.0.0.1:8731/v1",
                "apiKey": "sk-test-keep-me-12345",
                "supportsToolCall": true,
                "maxInputTokens": 65536
            }
        ]);
        let initial_str = serde_json::to_string_pretty(&initial).unwrap() + "\n";
        fs::write(&paths.wb_models_json, &initial_str).unwrap();

        let t1 = BridgeTarget::new(18098, "MaxNova");
        assert_eq!(detect_workbuddy(&paths, &t1).status, BridgeStatus::Disconnected);

        // Connect -> readback verified -> backup created
        let c1 = connect_workbuddy(&paths, &t1);
        assert!(c1.ok && c1.readback_verified, "{c1:?}");
        assert!(c1.backup_path.is_some());
        assert_eq!(c1.status, BridgeStatus::Connected);
        let first_backup = PathBuf::from(c1.backup_path.unwrap());
        assert_eq!(fs::read_to_string(&first_backup).unwrap(), initial_str);

        let d1 = detect_workbuddy(&paths, &t1);
        assert_eq!(d1.status, BridgeStatus::Connected);
        assert_eq!(d1.configured_url.as_deref(), Some("http://127.0.0.1:18098/v1"));
        assert_eq!(d1.configured_model_id.as_deref(), Some("MaxNova"));

        // Port & model change -> Stale -> Reconnect
        let t2 = BridgeTarget::new(18200, "MaxNova-35B");
        assert_eq!(detect_workbuddy(&paths, &t2).status, BridgeStatus::Stale);
        let c2 = connect_workbuddy(&paths, &t2);
        assert!(c2.ok && c2.readback_verified, "{c2:?}");
        assert_eq!(c2.action, "reconnect");
        assert_eq!(c2.status, BridgeStatus::Connected);
        assert_eq!(c2.configured_url.as_deref(), Some("http://127.0.0.1:18200/v1"));
        assert_eq!(c2.configured_model_id.as_deref(), Some("MaxNova-35B"));

        // Other provider & key untouched
        let after_conn: Value = serde_json::from_str(&fs::read_to_string(&paths.wb_models_json).unwrap()).unwrap();
        assert_eq!(after_conn.as_array().unwrap().len(), 2);
        assert_eq!(after_conn[0], initial[0]);

        // Disconnect removes only MaxNova entry
        let disc = disconnect_workbuddy(&paths, &t2);
        assert!(disc.ok && disc.readback_verified, "{disc:?}");
        assert_eq!(disc.status, BridgeStatus::Disconnected);
        let after_disc: Value = serde_json::from_str(&fs::read_to_string(&paths.wb_models_json).unwrap()).unwrap();
        assert_eq!(after_disc, initial);

        // Exact backup restore back to original bytes
        let rest = restore_client_backup(&paths, AgentKind::WorkBuddy, &t1, Some(&first_backup));
        assert!(rest.ok && rest.readback_verified, "{rest:?}");
        assert_eq!(fs::read_to_string(&paths.wb_models_json).unwrap(), initial_str);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn dsh_full_lifecycle_preserves_comments_and_other_providers() {
        let dir = make_temp_dir("dsh_lifecycle");
        let paths = temp_paths(&dir);
        fs::create_dir_all(paths.dsh_cordis_patch.parent().unwrap()).unwrap();

        let initial_yaml = "\
# user comment preserved
- id: agent-default-model
  name: \"@deepseek-ai/dsh-agent-default-model\"
  config:
    provider: other-provider
    model: OtherModel
- id: llm-pi-ai
  name: \"@deepseek-ai/dsh-llm-pi-ai\"
  config:
    providers:
      basalt-qwen:
        apiKeyEnv: BASALT_API_KEY
        api: openai-completions
        baseURL: http://127.0.0.1:8081/v1
        models:
          - id: basalt-qwen
            name: Basalt
      maxnova35b:
        apiKeyEnv: CUSTOM_KEEP_ENV
        api: openai-completions
        baseURL: http://127.0.0.1:18198/v1
        models:
          - id: MaxNova
            name: MaxNova
            contextWindow: 1048576
            maxTokens: 128000
- id: cc-safety-net
  disabled: true
";
        fs::write(&paths.dsh_cordis_patch, initial_yaml).unwrap();

        // Different port -> Stale
        let t1 = BridgeTarget::new(18098, "MaxNova");
        assert_eq!(detect_dsh(&paths, &t1).status, BridgeStatus::Stale);

        // Reconnect -> preserves CUSTOM_KEEP_ENV, comments, basalt-qwen, cc-safety-net
        let c1 = connect_dsh(&paths, &t1);
        assert!(c1.ok && c1.readback_verified, "{c1:?}");
        assert_eq!(c1.action, "reconnect");
        let first_backup = PathBuf::from(c1.backup_path.unwrap());
        let patched = fs::read_to_string(&paths.dsh_cordis_patch).unwrap();
        assert!(patched.contains("# user comment preserved"));
        assert!(patched.contains("apiKeyEnv: CUSTOM_KEEP_ENV"));
        assert!(patched.contains("baseURL: http://127.0.0.1:18098/v1"));
        assert!(patched.contains("basalt-qwen:"));
        assert!(patched.contains("apiKeyEnv: BASALT_API_KEY"));
        assert!(patched.contains("- id: cc-safety-net"));
        assert_eq!(detect_dsh(&paths, &t1).status, BridgeStatus::Connected);

        // Model/port change -> Stale -> Reconnect
        let t2 = BridgeTarget::new(18333, "MaxNova-V6");
        assert_eq!(detect_dsh(&paths, &t2).status, BridgeStatus::Stale);
        let c2 = connect_dsh(&paths, &t2);
        assert!(c2.ok && c2.readback_verified, "{c2:?}");
        assert_eq!(c2.configured_model_id.as_deref(), Some("MaxNova-V6"));

        // Disconnect removes only maxnova35b
        let disc = disconnect_dsh(&paths, &t2);
        assert!(disc.ok && disc.readback_verified, "{disc:?}");
        assert_eq!(disc.status, BridgeStatus::Disconnected);
        let after_disc = fs::read_to_string(&paths.dsh_cordis_patch).unwrap();
        assert!(!after_disc.contains("maxnova35b:"));
        assert!(after_disc.contains("basalt-qwen:"));
        assert!(after_disc.contains("- id: cc-safety-net"));

        // Re-insert from disconnected state works cleanly
        let c3 = connect_dsh(&paths, &t2);
        assert!(c3.ok && c3.readback_verified, "{c3:?}");
        assert_eq!(c3.action, "connect");
        assert_eq!(detect_dsh(&paths, &t2).status, BridgeStatus::Connected);

        // Restore exact original bytes
        let rest = restore_client_backup(&paths, AgentKind::DeepSeekHarness, &t1, Some(&first_backup));
        assert!(rest.ok && rest.readback_verified, "{rest:?}");
        assert_eq!(fs::read_to_string(&paths.dsh_cordis_patch).unwrap(), initial_yaml);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_non_loopback_urls_and_redacts_secrets() {
        assert!(normalize_loopback_base_url("http://example.com:8080/v1").is_err());
        assert!(normalize_loopback_base_url("https://127.0.0.1:8080/v1").is_err());
        assert!(normalize_loopback_base_url("http://user:pass@127.0.0.1:8080/v1").is_err());
        assert_eq!(
            normalize_loopback_base_url("http://127.0.0.1:18098/v1/").unwrap(),
            "http://127.0.0.1:18098/v1"
        );

        let redacted = redact_json_secrets(&json!({"apiKey": "secret-123", "model": "MaxNova"}));
        assert_eq!(redacted["apiKey"], "<REDACTED len=10>");
        assert_eq!(redacted["model"], "MaxNova");
    }

    #[test]
    fn probe_local_endpoint_works_against_loopback_server() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = std::thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut reader = std::io::BufReader::new(stream.try_clone().unwrap());
                let mut line = String::new();
                let _ = reader.read_line(&mut line);
                let body = r#"{"data":[{"id":"MaxNova"}]}"#;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = stream.write_all(resp.as_bytes());
            }
        });

        let probe = probe_local_endpoint(&format!("http://127.0.0.1:{port}/v1"), Duration::from_secs(2));
        handle.join().unwrap();
        assert!(probe.ok, "{probe:?}");
        assert_eq!(probe.status_code, Some(200));
        assert!(probe.body_preview.unwrap_or_default().contains("MaxNova"));
    }

    #[cfg(windows)]
    #[test]
    fn native_win32_version_read_works_without_powershell() {
        let ver = read_windows_product_version(Path::new(r"C:\Windows\System32\kernel32.dll"));
        assert!(ver.is_some(), "expected kernel32.dll file version");
        assert!(ver.unwrap().contains('.'));
        assert!(read_windows_product_version(Path::new(r"C:\nonexistent-maxnova-probe.exe")).is_none());
    }
}
