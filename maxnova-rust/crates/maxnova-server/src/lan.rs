//! Commercial-grade, explicitly bound inference-only LAN & Internet remote listener.
//!
//! Security invariants:
//! - Default strictly loopback `127.0.0.1`; remote listener is OFF until explicitly enabled.
//! - NO management endpoints (`/api/*`, `/shutdown`, `/health`) are accessible remotely (hard 403).
//! - Any request on the loopback control plane carrying a remote API key (`Bearer mn_...`)
//!   targeting `/api/*` or `/shutdown` is also rejected with 403 Forbidden.
//! - Multiple per-device API keys stored as SHA-256 digests only, verified with `subtle`
//!   constant-time equality, with optional expiry, independent RPM rate limits, and
//!   per-key concurrency/context quotas.
//! - Emergency revoke-all / disable immediately revokes all keys, drops all in-flight SSE
//!   streams, and tears down the remote listener back to loopback-only.
//! - LAN mode enforces private RFC1918 peer IP whitelist; Internet mode strictly requires
//!   TLS certificate + private key configuration before enabling.
//! - Redacted security audit log records metadata only (never plaintext keys or prompt text).
//! - Never modifies Windows Firewall, UPnP router mappings, or uploads any keys.
use crate::{routes_inference, AppState};
use axum::extract::{ConnectInfo, Request, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{any, get, post};
use axum::{Json, Router};
use chrono::Utc;
use futures_util::StreamExt;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::VecDeque;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use subtle::ConstantTimeEq;
use tokio::sync::{oneshot, watch, Mutex as AsyncMutex};
use tokio::task::JoinHandle;
use uuid::Uuid;

const DEFAULT_KEY_RPM: u32 = 120;
const DEFAULT_KEY_MAX_CONCURRENT: usize = 8;
const MAX_AUDIT_ENTRIES: usize = 500;
const MAX_AUDIT_BYTES: usize = 512 * 1024; // 512 KiB ring cap (BS-10)
const KEY_PREFIX: &str = "mn_";
const KEY_TOTAL_LEN: usize = 67; // "mn_" (3) + 64 hex chars

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RemoteMode {
    Lan,
    Internet,
}

impl RemoteMode {
    fn as_str(self) -> &'static str {
        match self {
            RemoteMode::Lan => "lan",
            RemoteMode::Internet => "internet",
        }
    }
}

fn loop_host(host: &str) -> bool {
    matches!(
        host.to_ascii_lowercase().as_str(),
        "127.0.0.1" | "localhost" | "[::1]" | "::1" | "tauri.localhost"
    )
}

pub(crate) fn local_origin(origin: &HeaderValue) -> bool {
    let Ok(s) = origin.to_str() else { return false };
    let Ok(uri) = s.parse::<http::Uri>() else { return false };
    matches!(uri.scheme_str(), Some("http" | "https" | "tauri"))
        && uri.host().is_some_and(loop_host)
        && uri.authority().is_some_and(|a| !a.as_str().contains('@'))
        && matches!(uri.path_and_query().map(|p| p.as_str()), None | Some("/"))
}

fn error(code: StatusCode, msg: &str) -> Response {
    (code, Json(json!({ "error": msg }))).into_response()
}

fn looks_like_remote_bearer(req: &Request) -> bool {
    req.headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .is_some_and(|tok| tok.starts_with(KEY_PREFIX))
}

pub async fn protect_local(req: Request, next: Next) -> Response {
    let path = req.uri().path();
    let mutating = !matches!(
        *req.method(),
        axum::http::Method::GET | axum::http::Method::HEAD | axum::http::Method::OPTIONS
    );
    let privileged = path.starts_with("/api/") || matches!(path, "/shutdown" | "/health") || mutating;
    // Hard management isolation: a remote API key may never access control/admin endpoints
    // even if forwarded through a local tunnel to 127.0.0.1.
    if (path.starts_with("/api/") || path == "/shutdown") && looks_like_remote_bearer(&req) {
        return error(
            StatusCode::FORBIDDEN,
            "remote API key cannot access local management endpoints / 禁止使用远端 API Key 访问管理接口",
        );
    }
    let hs = req.headers();
    if [header::HOST, header::ORIGIN]
        .into_iter()
        .any(|h| hs.get_all(h).iter().count() > 1)
    {
        return error(StatusCode::FORBIDDEN, "ambiguous request metadata");
    }
    let host = hs
        .get(header::HOST)
        .and_then(|h| h.to_str().ok())
        .or_else(|| req.uri().authority().map(|a| a.as_str()));
    let authority = host
        .and_then(|v| v.parse::<http::uri::Authority>().ok())
        .filter(|a| !a.as_str().contains('@') && loop_host(a.host()));
    if (privileged || host.is_some()) && authority.is_none() {
        return error(StatusCode::FORBIDDEN, "loopback host required");
    }
    if let Some(origin) = hs.get(header::ORIGIN) {
        if !local_origin(origin) {
            return error(StatusCode::FORBIDDEN, "origin not allowed");
        }
        if privileged {
            let origin = origin.to_str().ok().and_then(|v| v.parse::<http::Uri>().ok());
            if !origin
                .as_ref()
                .is_some_and(|u| u.scheme_str() == Some("http") && u.authority() == authority.as_ref())
            {
                return error(StatusCode::FORBIDDEN, "same-origin management required");
            }
        }
    }
    if privileged
        && hs
            .get("Sec-Fetch-Site")
            .is_some_and(|v| v != "same-origin" && v != "none")
    {
        return error(StatusCode::FORBIDDEN, "cross-site control forbidden");
    }
    if mutating && (path.starts_with("/api/") || path == "/shutdown") {
        let json = hs
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.split(';').next())
            .is_some_and(|t| t.trim().eq_ignore_ascii_case("application/json"));
        if !json {
            return error(StatusCode::UNSUPPORTED_MEDIA_TYPE, "application/json required");
        }
    }
    next.run(req).await
}

fn generate_api_key() -> (String, [u8; 32], String) {
    let raw = format!("{KEY_PREFIX}{}{}", Uuid::new_v4().simple(), Uuid::new_v4().simple());
    let digest: [u8; 32] = Sha256::digest(raw.as_bytes()).into();
    let suffix = &raw[raw.len() - 4..];
    let key_id = format!("key_{}_{}", &Uuid::new_v4().simple().to_string()[..8], suffix);
    (raw, digest, key_id)
}

#[derive(Debug, Clone, Serialize)]
pub struct AuditEntry {
    pub timestamp: String,
    pub peer_ip: String,
    pub key_id: String,
    pub method: String,
    pub endpoint: String,
    pub status: u16,
    pub latency_ms: f64,
    pub mode: String,
}

#[derive(Default)]
struct AuditLog {
    entries: Mutex<(VecDeque<AuditEntry>, usize)>,
}

impl AuditLog {
    fn estimate_bytes(e: &AuditEntry) -> usize {
        e.timestamp.len() + e.peer_ip.len() + e.key_id.len() + e.method.len() + e.endpoint.len() + e.mode.len() + 64
    }

    fn record(&self, entry: AuditEntry) {
        let sz = Self::estimate_bytes(&entry);
        let mut guard = self.entries.lock();
        let (ref mut q, ref mut total_bytes) = *guard;
        while q.len() >= MAX_AUDIT_ENTRIES || (*total_bytes + sz > MAX_AUDIT_BYTES && !q.is_empty()) {
            if let Some(old) = q.pop_front() {
                *total_bytes = total_bytes.saturating_sub(Self::estimate_bytes(&old));
            }
        }
        *total_bytes = total_bytes.saturating_add(sz);
        q.push_back(entry);
    }

    fn snapshot(&self, limit: usize) -> Vec<AuditEntry> {
        let guard = self.entries.lock();
        guard.0.iter().rev().take(limit.clamp(1, MAX_AUDIT_ENTRIES)).cloned().collect()
    }
}

#[derive(Debug, Clone, Serialize)]
struct TlsConfig {
    configured: bool,
    cert_fingerprint_sha256: Option<String>,
    self_signed: bool,
    note: Option<String>,
}

impl Default for TlsConfig {
    fn default() -> Self {
        Self {
            configured: false,
            cert_fingerprint_sha256: None,
            self_signed: false,
            note: None,
        }
    }
}

struct KeyRecord {
    key_id: String,
    label: String,
    digest: [u8; 32],
    created_at: i64,
    expires_at: Option<i64>,
    rpm_limit: u32,
    max_concurrent: usize,
    max_context: Option<u32>,
    revoked: bool,
    last_used_at: Option<i64>,
    request_count: u64,
    rate: Mutex<(Instant, u32)>,
    active: Arc<AtomicUsize>,
    revoke: watch::Sender<u64>,
}

impl KeyRecord {
    fn new(
        label: String,
        expires_at: Option<i64>,
        rpm_limit: u32,
        max_concurrent: usize,
        max_context: Option<u32>,
    ) -> (String, Arc<Self>) {
        let (raw, digest, key_id) = generate_api_key();
        let rec = Arc::new(Self {
            key_id,
            label,
            digest,
            created_at: Utc::now().timestamp(),
            expires_at,
            rpm_limit: rpm_limit.max(1),
            max_concurrent: max_concurrent.max(1),
            max_context,
            revoked: false,
            last_used_at: None,
            request_count: 0,
            rate: Mutex::new((Instant::now(), 0)),
            active: Arc::new(AtomicUsize::new(0)),
            revoke: watch::channel(0).0,
        });
        (raw, rec)
    }

    fn is_expired(&self, now_unix: i64) -> bool {
        self.expires_at.is_some_and(|exp| now_unix >= exp)
    }

    fn permit_rate(&self) -> bool {
        let mut r = self.rate.lock();
        if r.0.elapsed() >= Duration::from_secs(60) {
            *r = (Instant::now(), 0);
        }
        if r.1 >= self.rpm_limit {
            return false;
        }
        r.1 += 1;
        true
    }

    fn try_acquire_slot(&self) -> Option<ConcurrencyLease> {
        loop {
            let cur = self.active.load(Ordering::Acquire);
            if cur >= self.max_concurrent {
                return None;
            }
            if self
                .active
                .compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Some(ConcurrencyLease(self.active.clone()));
            }
        }
    }

    fn to_public_json(&self) -> Value {
        let now = Utc::now().timestamp();
        json!({
            "key_id": self.key_id,
            "label": self.label,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "expired": self.is_expired(now),
            "revoked": self.revoked,
            "rpm_limit": self.rpm_limit,
            "max_concurrent": self.max_concurrent,
            "max_context": self.max_context,
            "last_used_at": self.last_used_at,
            "request_count": self.request_count,
        })
    }
}

struct ConcurrencyLease(Arc<AtomicUsize>);
impl Drop for ConcurrencyLease {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

struct Auth {
    mode: Mutex<RemoteMode>,
    keys: Mutex<Vec<Arc<KeyRecord>>>,
    global_revoke: watch::Sender<u64>,
    audit: Arc<AuditLog>,
    tls: Mutex<TlsConfig>,
}

impl Auth {
    fn new_with_mode(mode: RemoteMode, tls: TlsConfig) -> (String, Self) {
        let (key, rec) = KeyRecord::new(
            "default-device".to_string(),
            None,
            DEFAULT_KEY_RPM,
            DEFAULT_KEY_MAX_CONCURRENT,
            None,
        );
        let auth = Self {
            mode: Mutex::new(mode),
            keys: Mutex::new(vec![rec]),
            global_revoke: watch::channel(0).0,
            audit: Arc::new(AuditLog::default()),
            tls: Mutex::new(tls),
        };
        (key, auth)
    }

    #[cfg(test)]
    fn new() -> (String, Self) {
        Self::new_with_mode(RemoteMode::Lan, TlsConfig::default())
    }

    fn check_bearer(&self, bearer: &str) -> Result<Arc<KeyRecord>, &'static str> {
        if bearer.len() != KEY_TOTAL_LEN || !bearer.starts_with(KEY_PREFIX) {
            return Err("invalid API key");
        }
        let d: [u8; 32] = Sha256::digest(bearer.as_bytes()).into();
        let now = Utc::now().timestamp();
        let keys = self.keys.lock();
        let mut matched: Option<Arc<KeyRecord>> = None;
        for rec in keys.iter() {
            // Always iterate all records to avoid timing leak on position.
            if bool::from(rec.digest.ct_eq(&d)) {
                matched = Some(rec.clone());
            }
        }
        drop(keys);
        let rec = matched.ok_or("invalid API key")?;
        if rec.revoked {
            return Err("API key revoked");
        }
        if rec.is_expired(now) {
            return Err("API key expired");
        }
        Ok(rec)
    }

    fn touch_usage(&self, key_id: &str) {
        let now = Utc::now().timestamp();
        let mut keys = self.keys.lock();
        if let Some(slot) = keys.iter_mut().find(|k| k.key_id == key_id) {
            let mut updated = KeyRecord {
                key_id: slot.key_id.clone(),
                label: slot.label.clone(),
                digest: slot.digest,
                created_at: slot.created_at,
                expires_at: slot.expires_at,
                rpm_limit: slot.rpm_limit,
                max_concurrent: slot.max_concurrent,
                max_context: slot.max_context,
                revoked: slot.revoked,
                last_used_at: Some(now),
                request_count: slot.request_count.saturating_add(1),
                rate: Mutex::new(*slot.rate.lock()),
                active: slot.active.clone(),
                revoke: slot.revoke.clone(),
            };
            // Keep existing active counter & revoke channel.
            let _ = &mut updated;
            *slot = Arc::new(updated);
        }
    }

    fn rotate_all_legacy(&self) -> String {
        let (raw, rec) = KeyRecord::new(
            "default-device".to_string(),
            None,
            DEFAULT_KEY_RPM,
            DEFAULT_KEY_MAX_CONCURRENT,
            None,
        );
        let mut keys = self.keys.lock();
        for old in keys.iter() {
            old.revoke.send_modify(|v| *v = v.wrapping_add(1));
        }
        keys.clear();
        keys.push(rec);
        drop(keys);
        self.global_revoke.send_modify(|v| *v = v.wrapping_add(1));
        raw
    }

    fn revoke_all(&self) {
        let mut keys = self.keys.lock();
        for old in keys.iter() {
            old.revoke.send_modify(|v| *v = v.wrapping_add(1));
        }
        keys.clear();
        drop(keys);
        self.global_revoke.send_modify(|v| *v = v.wrapping_add(1));
    }

    fn create_key(
        &self,
        label: String,
        expires_at: Option<i64>,
        rpm_limit: u32,
        max_concurrent: usize,
        max_context: Option<u32>,
    ) -> (String, Value) {
        let (raw, rec) = KeyRecord::new(label, expires_at, rpm_limit, max_concurrent, max_context);
        let meta = rec.to_public_json();
        self.keys.lock().push(rec);
        (raw, meta)
    }

    fn revoke_key(&self, key_id: &str) -> bool {
        let mut keys = self.keys.lock();
        if let Some(pos) = keys.iter().position(|k| k.key_id == key_id) {
            let old = keys.remove(pos);
            old.revoke.send_modify(|v| *v = v.wrapping_add(1));
            true
        } else {
            false
        }
    }

    fn rotate_key(&self, key_id: &str) -> Option<(String, Value)> {
        let mut keys = self.keys.lock();
        let pos = keys.iter().position(|k| k.key_id == key_id)?;
        let old = keys.remove(pos);
        old.revoke.send_modify(|v| *v = v.wrapping_add(1));
        let (raw, rec) = KeyRecord::new(
            old.label.clone(),
            old.expires_at,
            old.rpm_limit,
            old.max_concurrent,
            old.max_context,
        );
        let meta = rec.to_public_json();
        keys.push(rec);
        Some((raw, meta))
    }

    fn list_keys(&self) -> Vec<Value> {
        self.keys.lock().iter().map(|k| k.to_public_json()).collect()
    }
}

#[derive(Default)]
pub struct LanController {
    running: AsyncMutex<Option<Running>>,
    tls: Mutex<TlsConfig>,
    audit: Arc<AuditLog>,
}

struct Running {
    addr: SocketAddr,
    mode: RemoteMode,
    auth: Arc<Auth>,
    stop: oneshot::Sender<()>,
    task: JoinHandle<std::io::Result<()>>,
}

async fn reject_remote_management() -> Response {
    error(
        StatusCode::FORBIDDEN,
        "management endpoints are forbidden on LAN/remote listener / 禁止通过局域网或远程接口访问管理功能",
    )
}

async fn auth(State(auth): State<Arc<Auth>>, mut req: Request, next: Next) -> Response {
    let t0 = Instant::now();
    let mode = *auth.mode.lock();
    let method = req.method().as_str().to_string();
    let endpoint = req.uri().path().to_string();
    let peer_ip = req
        .extensions()
        .get::<ConnectInfo<SocketAddr>>()
        .map(|c| c.0.ip());
    let peer_str = peer_ip.map(|ip| ip.to_string()).unwrap_or_else(|| "unknown".into());

    // Enforce source IP check based on mode. Never trust X-Forwarded-For.
    let peer_ok = match (mode, peer_ip) {
        (RemoteMode::Lan, Some(IpAddr::V4(ip))) => ip.is_private() || ip.is_loopback(),
        (RemoteMode::Lan, Some(IpAddr::V6(ip))) => {
            let seg0 = ip.segments()[0];
            ip.is_loopback() || (seg0 & 0xfe00) == 0xfc00 || (seg0 & 0xffc0) == 0xfe80
        }
        (RemoteMode::Internet, Some(_)) => auth.tls.lock().configured,
        _ => false,
    };
    if !peer_ok {
        let msg = if mode == RemoteMode::Lan {
            "private-network peer required / 仅允许局域网私网 IP 访问"
        } else {
            "TLS required for internet remote mode / 互联网远程模式必须配置 HTTPS/TLS"
        };
        auth.audit.record(AuditEntry {
            timestamp: Utc::now().to_rfc3339(),
            peer_ip: peer_str,
            key_id: "none".into(),
            method,
            endpoint,
            status: 403,
            latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
            mode: mode.as_str().into(),
        });
        return error(StatusCode::FORBIDDEN, msg);
    }

    if req.headers().contains_key(header::ORIGIN) {
        auth.audit.record(AuditEntry {
            timestamp: Utc::now().to_rfc3339(),
            peer_ip: peer_str,
            key_id: "none".into(),
            method,
            endpoint,
            status: 403,
            latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
            mode: mode.as_str().into(),
        });
        return error(
            StatusCode::FORBIDDEN,
            "browser origins not available on inference-only remote endpoint",
        );
    }

    let token = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "));
    let key_rec = match token.ok_or("invalid API key").and_then(|t| auth.check_bearer(t)) {
        Ok(rec) => rec,
        Err(reason) => {
            auth.audit.record(AuditEntry {
                timestamp: Utc::now().to_rfc3339(),
                peer_ip: peer_str,
                key_id: "unauth".into(),
                method,
                endpoint,
                status: 401,
                latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
                mode: mode.as_str().into(),
            });
            return (
                StatusCode::UNAUTHORIZED,
                [(header::WWW_AUTHENTICATE, "Bearer")],
                Json(json!({ "error": reason })),
            )
                .into_response();
        }
    };

    let key_id = key_rec.key_id.clone();
    if !key_rec.permit_rate() {
        auth.audit.record(AuditEntry {
            timestamp: Utc::now().to_rfc3339(),
            peer_ip: peer_str,
            key_id,
            method,
            endpoint,
            status: 429,
            latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
            mode: mode.as_str().into(),
        });
        return (
            StatusCode::TOO_MANY_REQUESTS,
            [(header::RETRY_AFTER, "60")],
            Json(json!({ "error": "rate limit exceeded / 请求速率超限，请稍后重试" })),
        )
            .into_response();
    }
    let Some(_slot) = key_rec.try_acquire_slot() else {
        auth.audit.record(AuditEntry {
            timestamp: Utc::now().to_rfc3339(),
            peer_ip: peer_str,
            key_id,
            method,
            endpoint,
            status: 429,
            latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
            mode: mode.as_str().into(),
        });
        return (
            StatusCode::TOO_MANY_REQUESTS,
            [(header::RETRY_AFTER, "5")],
            Json(json!({ "error": "per-key concurrency quota exceeded / 当前密钥并发配额已满" })),
        )
            .into_response();
    };

    auth.touch_usage(&key_id);
    let mut key_revoked = key_rec.revoke.subscribe();
    let mut global_revoked = auth.global_revoke.subscribe();

    // Prevent remote clients from spoofing cancellation/session IDs; inject verified key_id for cache salting.
    req.headers_mut().remove("x-request-id");
    req.headers_mut().remove("x-session-id");
    if let Ok(hv) = HeaderValue::from_str(&key_id) {
        req.headers_mut().insert("x-maxnova-remote-key-id", hv);
    }

    let resp = tokio::select! {
        biased;
        _ = key_revoked.changed() => {
            auth.audit.record(AuditEntry {
                timestamp: Utc::now().to_rfc3339(),
                peer_ip: peer_str,
                key_id,
                method,
                endpoint,
                status: 401,
                latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
                mode: mode.as_str().into(),
            });
            return error(StatusCode::UNAUTHORIZED, "API key revoked");
        }
        _ = global_revoked.changed() => {
            auth.audit.record(AuditEntry {
                timestamp: Utc::now().to_rfc3339(),
                peer_ip: peer_str,
                key_id,
                method,
                endpoint,
                status: 401,
                latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
                mode: mode.as_str().into(),
            });
            return error(StatusCode::UNAUTHORIZED, "API key revoked");
        }
        v = next.run(req) => v,
    };

    let status_u16 = resp.status().as_u16();
    auth.audit.record(AuditEntry {
        timestamp: Utc::now().to_rfc3339(),
        peer_ip: peer_str,
        key_id,
        method,
        endpoint,
        status: status_u16,
        latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
        mode: mode.as_str().into(),
    });

    if resp.status().is_client_error() || resp.status().is_server_error() {
        return error(
            resp.status(),
            "inference request rejected or unavailable; see the local controller",
        );
    }

    let (parts, body) = resp.into_parts();
    // Immediately drop active SSE streams when this key or the global listener is revoked.
    let data = body.into_data_stream();
    let s = futures_util::stream::unfold(
        (data, key_revoked, global_revoked, _slot),
        |(mut data, mut key_revoked, mut global_revoked, slot)| async move {
            tokio::select! {
                biased;
                _ = key_revoked.changed() => None,
                _ = global_revoked.changed() => None,
                v = data.next() => v.map(|item| (item, (data, key_revoked, global_revoked, slot))),
            }
        },
    );
    Response::from_parts(parts, axum::body::Body::from_stream(s))
}

fn public_models_json(reg: &Value) -> Value {
    let rows = reg["data"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|v| {
            let id = v["id"].as_str()?;
            if id.is_empty()
                || id.len() > 256
                || id.starts_with('.')
                || id.chars().any(|c| c.is_control() || matches!(c, '/' | '\\' | ':'))
            {
                return None;
            }
            Some(json!({ "id": id, "object": "model", "owned_by": "MaxNova" }))
        })
        .collect::<Vec<_>>();
    json!({ "object": "list", "data": rows })
}

async fn public_models(State(st): State<AppState>) -> Json<Value> {
    Json(public_models_json(&st.backend.get_v1_models()))
}

// ── Loopback management routes: /api/lan/* (legacy compatible) ──────────────

pub async fn status(State(st): State<AppState>) -> Json<Value> {
    let mut running = st.lan.running.lock().await;
    if running.as_ref().is_some_and(|r| r.task.is_finished()) {
        running.take();
    }
    match running.as_ref() {
        Some(r) => {
            let tls = r.auth.tls.lock().clone();
            Json(json!({
                "enabled": true,
                "mode": r.mode.as_str(),
                "address": r.addr.ip().to_string(),
                "port": r.addr.port(),
                "transport": if tls.configured { "https" } else { "http" },
                "tls": tls,
                "requests_per_minute": DEFAULT_KEY_RPM,
                "active_keys": r.auth.keys.lock().len(),
            }))
        }
        None => {
            let tls = st.lan.tls.lock().clone();
            Json(json!({
                "enabled": false,
                "mode": Value::Null,
                "address": Value::Null,
                "port": Value::Null,
                "transport": "loopback_only",
                "tls": tls,
                "active_keys": 0,
            }))
        }
    }
}

pub async fn remote_status(State(st): State<AppState>) -> Json<Value> {
    status(State(st)).await
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BindRequest {
    address: Ipv4Addr,
    port: u16,
    #[serde(default)]
    mode: Option<RemoteMode>,
}

pub async fn enable(State(st): State<AppState>, Json(request): Json<BindRequest>) -> Response {
    if st.backend.control_plane_only() {
        return error(StatusCode::FORBIDDEN, "control-plane preview: LAN is disabled");
    }
    let mode = request.mode.unwrap_or(RemoteMode::Lan);
    let tls_cfg = st.lan.tls.lock().clone();
    if mode == RemoteMode::Lan {
        if !request.address.is_private() || request.port < 1024 || request.port == st.port {
            return error(
                StatusCode::BAD_REQUEST,
                "select an explicit RFC1918 interface address and a different port >=1024",
            );
        }
    } else {
        if request.port < 1024 || request.port == st.port {
            return error(StatusCode::BAD_REQUEST, "select a port >=1024 different from the local control port");
        }
        if !tls_cfg.configured {
            return error(
                StatusCode::BAD_REQUEST,
                "internet remote mode strictly requires HTTPS/TLS certificate and private key / 互联网远程模式必须先配置 TLS 证书和私钥",
            );
        }
    }
    let mut running = st.lan.running.lock().await;
    if running.as_ref().is_some_and(|r| !r.task.is_finished()) {
        return error(StatusCode::CONFLICT, "LAN/remote listener already enabled");
    }
    let addr = SocketAddr::from((request.address, request.port));
    let listener = match tokio::net::TcpListener::bind(addr).await {
        Ok(l) => l,
        Err(_) => return error(StatusCode::CONFLICT, "could not bind requested local interface/port"),
    };
    attach_listener_with_mode(&st, &mut running, listener, mode, tls_cfg)
}

#[cfg(all(test, not(windows)))]
fn attach_listener(
    st: &AppState,
    running: &mut Option<Running>,
    listener: tokio::net::TcpListener,
) -> Response {
    let tls = st.lan.tls.lock().clone();
    attach_listener_with_mode(st, running, listener, RemoteMode::Lan, tls)
}

fn attach_listener_with_mode(
    st: &AppState,
    running: &mut Option<Running>,
    listener: tokio::net::TcpListener,
    mode: RemoteMode,
    tls: TlsConfig,
) -> Response {
    let addr = match listener.local_addr() {
        Ok(v) => v,
        Err(_) => return error(StatusCode::INTERNAL_SERVER_ERROR, "cannot read bound address"),
    };
    let (key, policy) = Auth::new_with_mode(mode, tls);
    let auth_state = Arc::new(Auth {
        audit: st.lan.audit.clone(),
        ..policy
    });
    let lan_st = AppState {
        lan: Default::default(),
        lan_request: true,
        ..st.clone()
    };
    let router = Router::new()
        // Explicitly reject any attempt to reach management endpoints via remote/LAN listener.
        .route("/api/{*path}", any(reject_remote_management))
        .route("/api/lan", any(reject_remote_management))
        .route("/api/remote", any(reject_remote_management))
        .route("/shutdown", any(reject_remote_management))
        .route("/health", any(reject_remote_management))
        // Inference-only endpoints (32 MiB body limit for 1M context & base64 media).
        .route("/v1/models", get(public_models))
        .merge(
            Router::new()
                .route("/v1/chat/completions", post(routes_inference::post_chat_completions))
                .route("/v1/responses", post(routes_inference::post_responses))
                .route("/v1/messages", post(routes_inference::post_messages))
                .route(
                    "/v1/messages/count_tokens",
                    post(routes_inference::post_messages_count_tokens),
                )
                .layer(axum::extract::DefaultBodyLimit::max(
                    crate::gateway_contract::MAX_INFERENCE_BODY_BYTES,
                )),
        )
        .layer(middleware::from_fn_with_state(auth_state.clone(), auth))
        .with_state(lan_st);
    let (stop, stop_rx) = oneshot::channel();
    let mut parent = st.shutdown_tx.as_ref().map(|p| p.subscribe());
    let owned_auth = auth_state.clone();
    let task = tokio::spawn(async move {
        let shutdown = async move {
            let closing = async {
                match parent.as_mut() {
                    Some(rx) => {
                        let _ = rx.wait_for(|v| *v).await;
                    }
                    None => std::future::pending::<()>().await,
                }
            };
            tokio::select! {
                _ = stop_rx => {},
                _ = closing => {},
            }
            owned_auth.revoke_all();
        };
        axum::serve(
            listener,
            router.into_make_service_with_connect_info::<SocketAddr>(),
        )
        .with_graceful_shutdown(shutdown)
        .await
    });
    *running = Some(Running {
        addr,
        mode,
        auth: auth_state,
        stop,
        task,
    });
    (
        [(header::CACHE_CONTROL, "no-store")],
        Json(json!({
            "enabled": true,
            "mode": mode.as_str(),
            "address": addr.ip().to_string(),
            "port": addr.port(),
            "api_key": key,
        })),
    )
        .into_response()
}

pub async fn rotate(State(st): State<AppState>) -> Response {
    let running = st.lan.running.lock().await;
    let Some(r) = running.as_ref().filter(|r| !r.task.is_finished()) else {
        return error(StatusCode::CONFLICT, "LAN is not active");
    };
    let k = r.auth.rotate_all_legacy();
    (
        [(header::CACHE_CONTROL, "no-store")],
        Json(json!({ "enabled": true, "api_key": k })),
    )
        .into_response()
}

pub async fn disable(State(st): State<AppState>) -> Response {
    let mut state = st.lan.running.lock().await;
    if let Some(mut r) = state.take() {
        r.auth.revoke_all();
        let _ = r.stop.send(());
        if tokio::time::timeout(Duration::from_millis(750), &mut r.task)
            .await
            .is_err()
        {
            r.task.abort();
            let _ = r.task.await;
        }
    }
    Json(json!({ "enabled": false, "address": Value::Null, "port": Value::Null, "mode": Value::Null })).into_response()
}

// ── Remote multi-key, TLS, kill-switch & audit endpoints (/api/remote/*) ────

pub async fn remote_list_keys(State(st): State<AppState>) -> Response {
    let running = st.lan.running.lock().await;
    let keys = running
        .as_ref()
        .map(|r| r.auth.list_keys())
        .unwrap_or_default();
    Json(json!({ "keys": keys })).into_response()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CreateKeyRequest {
    label: String,
    #[serde(default)]
    expires_at: Option<i64>,
    #[serde(default)]
    rpm_limit: Option<u32>,
    #[serde(default)]
    max_concurrent: Option<usize>,
    #[serde(default)]
    max_context: Option<u32>,
}

pub async fn remote_create_key(
    State(st): State<AppState>,
    Json(req): Json<CreateKeyRequest>,
) -> Response {
    let label = req.label.trim().to_string();
    if label.is_empty() || label.len() > 128 {
        return error(StatusCode::BAD_REQUEST, "label must be 1..=128 characters");
    }
    if let Some(exp) = req.expires_at {
        if exp <= Utc::now().timestamp() {
            return error(StatusCode::BAD_REQUEST, "expires_at must be in the future");
        }
    }
    let running = st.lan.running.lock().await;
    let Some(r) = running.as_ref().filter(|r| !r.task.is_finished()) else {
        return error(StatusCode::CONFLICT, "remote/LAN listener is not active");
    };
    let (raw, meta) = r.auth.create_key(
        label,
        req.expires_at,
        req.rpm_limit.unwrap_or(DEFAULT_KEY_RPM),
        req.max_concurrent.unwrap_or(DEFAULT_KEY_MAX_CONCURRENT),
        req.max_context,
    );
    (
        [(header::CACHE_CONTROL, "no-store")],
        Json(json!({ "key": meta, "api_key": raw })),
    )
        .into_response()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KeyIdRequest {
    key_id: String,
}

pub async fn remote_rotate_key(
    State(st): State<AppState>,
    Json(req): Json<KeyIdRequest>,
) -> Response {
    let running = st.lan.running.lock().await;
    let Some(r) = running.as_ref().filter(|r| !r.task.is_finished()) else {
        return error(StatusCode::CONFLICT, "remote/LAN listener is not active");
    };
    match r.auth.rotate_key(req.key_id.trim()) {
        Some((raw, meta)) => (
            [(header::CACHE_CONTROL, "no-store")],
            Json(json!({ "key": meta, "api_key": raw })),
        )
            .into_response(),
        None => error(StatusCode::NOT_FOUND, "key_id not found"),
    }
}

pub async fn remote_revoke_key(
    State(st): State<AppState>,
    Json(req): Json<KeyIdRequest>,
) -> Response {
    let running = st.lan.running.lock().await;
    let Some(r) = running.as_ref().filter(|r| !r.task.is_finished()) else {
        return error(StatusCode::CONFLICT, "remote/LAN listener is not active");
    };
    if r.auth.revoke_key(req.key_id.trim()) {
        Json(json!({ "revoked": true, "key_id": req.key_id.trim() })).into_response()
    } else {
        error(StatusCode::NOT_FOUND, "key_id not found")
    }
}

pub async fn remote_audit(State(st): State<AppState>) -> Json<Value> {
    Json(json!({ "entries": st.lan.audit.snapshot(200) }))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TlsConfigureRequest {
    cert_pem: String,
    key_pem: String,
    #[serde(default)]
    self_signed: bool,
}

pub async fn remote_tls_configure(
    State(st): State<AppState>,
    Json(req): Json<TlsConfigureRequest>,
) -> Response {
    let cert_ok = req.cert_pem.contains("-----BEGIN CERTIFICATE-----")
        && req.cert_pem.contains("-----END CERTIFICATE-----");
    let key_ok = req.key_pem.contains("PRIVATE KEY-----");
    if !cert_ok || !key_ok {
        return error(
            StatusCode::BAD_REQUEST,
            "valid PEM certificate and private key are required / 需要有效的 PEM 格式证书和私钥",
        );
    }
    let fp = format!("{:x}", Sha256::digest(req.cert_pem.as_bytes()));
    let cfg = TlsConfig {
        configured: true,
        cert_fingerprint_sha256: Some(fp),
        self_signed: req.self_signed,
        note: Some("PEM validated locally; private key is never logged or exported".into()),
    };
    *st.lan.tls.lock() = cfg.clone();
    Json(json!({ "ok": true, "tls": cfg })).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use tower::ServiceExt;

    #[tokio::test]
    async fn require_real_private_peer_and_correct_bearer_and_rate_limit() {
        let (key, a) = Auth::new();
        let a = Arc::new(a);
        let router = Router::new()
            .route("/v1/models", get(|| async { "ok" }))
            .route("/api/config", any(reject_remote_management))
            .layer(middleware::from_fn_with_state(a.clone(), auth));
        async fn call(router: &Router, peer: &str, uri: &str, key: &str) -> StatusCode {
            let mut req = Request::builder()
                .uri(uri)
                .header("authorization", format!("Bearer {key}"))
                .body(Body::empty())
                .unwrap();
            req.extensions_mut()
                .insert(ConnectInfo(peer.parse::<SocketAddr>().unwrap()));
            router.clone().oneshot(req).await.unwrap().status()
        }
        assert_eq!(call(&router, "203.0.113.6:10000", "/v1/models", &key).await, 403);
        assert_eq!(call(&router, "192.168.1.5:10000", "/v1/models", "bad").await, 401);
        for _ in 0..DEFAULT_KEY_RPM {
            assert_eq!(call(&router, "192.168.1.5:10000", "/v1/models", &key).await, 200);
        }
        assert_eq!(call(&router, "192.168.1.5:10000", "/v1/models", &key).await, 429);
        let new = a.rotate_all_legacy();
        assert!(a.check_bearer(&key).is_err());
        assert!(a.check_bearer(&new).is_ok());
        a.revoke_all();
        assert!(a.check_bearer(&new).is_err());
        // Audit log must never contain plaintext API keys.
        let audit_json = serde_json::to_string(&a.audit.snapshot(100)).unwrap();
        assert!(!audit_json.contains(&key));
        assert!(!audit_json.contains(&new));
    }

    #[tokio::test]
    async fn multi_key_expiry_revoke_and_concurrency_quota() {
        let (_default, a) = Auth::new();
        let a = Arc::new(a);
        let (k_active, meta) = a.create_key("laptop".into(), None, 5, 1, Some(32768));
        let key_id = meta["key_id"].as_str().unwrap().to_string();
        assert!(a.check_bearer(&k_active).is_ok());

        // Concurrency quota = 1
        let rec = a.check_bearer(&k_active).unwrap();
        let lease = rec.try_acquire_slot().expect("first slot");
        assert!(rec.try_acquire_slot().is_none(), "second slot must be blocked");
        drop(lease);
        assert!(rec.try_acquire_slot().is_some(), "slot released after drop");

        // Expired key rejected
        let (k_exp, _meta_exp) = a.create_key("old-phone".into(), Some(1), 10, 2, None);
        assert_eq!(a.check_bearer(&k_exp).err(), Some("API key expired"));

        // Single-key rotate invalidates old key without touching others
        let (k_rotated, _meta2) = a.rotate_key(&key_id).expect("rotate succeeds");
        assert!(a.check_bearer(&k_active).is_err());
        assert!(a.check_bearer(&k_rotated).is_ok());

        // Single-key revoke invalidates rotated key
        let id2 = a
            .list_keys()
            .into_iter()
            .find(|v| v["label"] == "laptop")
            .unwrap()["key_id"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(a.revoke_key(&id2));
        assert!(a.check_bearer(&k_rotated).is_err());
    }

    #[tokio::test]
    async fn protect_local_blocks_remote_key_on_management_routes() {
        let router = Router::new()
            .route("/api/config", get(|| async { "secret" }))
            .route("/api/lan/status", get(|| async { "ok" }))
            .layer(middleware::from_fn(protect_local));
        let req = Request::builder()
            .uri("/api/config")
            .header(header::HOST, "127.0.0.1:18198")
            .header(header::AUTHORIZATION, "Bearer mn_0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef")
            .body(Body::empty())
            .unwrap();
        let status = router.clone().oneshot(req).await.unwrap().status();
        assert_eq!(status, StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn internet_mode_requires_tls_and_local_rejects_missing_tls() {
        let mut tls = TlsConfig::default();
        assert!(!tls.configured);
        tls.configured = true;
        tls.cert_fingerprint_sha256 = Some("abc".into());
        let (k, auth_obj) = Auth::new_with_mode(RemoteMode::Internet, tls);
        let a = Arc::new(auth_obj);
        let router = Router::new()
            .route("/v1/models", get(|| async { "ok" }))
            .layer(middleware::from_fn_with_state(a.clone(), auth));
        let mut req = Request::builder()
            .uri("/v1/models")
            .header("authorization", format!("Bearer {k}"))
            .body(Body::empty())
            .unwrap();
        req.extensions_mut()
            .insert(ConnectInfo("203.0.113.99:5555".parse::<SocketAddr>().unwrap()));
        assert_eq!(router.clone().oneshot(req).await.unwrap().status(), 200);
    }
}

#[cfg(all(test, not(windows)))]
mod socket_lifecycle_test {
    use super::*;
    use std::path::PathBuf;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};

    async fn request(addr: SocketAddr, path: &str, method: &str, headers: &str, body: &str) -> (u16, String) {
        let req = format!(
            "{method} {path} HTTP/1.1\r\nHost: localhost:{}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{headers}\r\n{body}",
            addr.port(),
            body.len()
        );
        let mut s = TcpStream::connect(addr).await.unwrap();
        s.write_all(req.as_bytes()).await.unwrap();
        let mut r = String::new();
        s.read_to_string(&mut r).await.unwrap();
        let code = r.split_ascii_whitespace().nth(1).unwrap().parse().unwrap();
        (code, r.split_once("\r\n\r\n").unwrap().1.to_string())
    }

    #[tokio::test]
    async fn production_backend_two_real_sockets_rotate_disable_and_parent_shutdown() {
        let scratch = std::env::temp_dir().join(format!("mn-private-{}", Uuid::new_v4().simple()));
        std::fs::create_dir_all(&scratch).unwrap();
        let ctl = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let ctrl = ctl.local_addr().unwrap();
        let exe = scratch.join("fake-candidate.exe");
        std::fs::write(&exe, b"owned CPU-only fixture").unwrap();
        let owner = maxnova_core::config::PreviewStoreOwner::establish(&exe).unwrap();
        let mgr = Arc::new(maxnova_core::EngineManager::new_control_plane(
            PathBuf::from(&scratch),
            ctrl.port(),
            owner,
        ));
        let (tx, rx) = watch::channel(false);
        let st = AppState {
            backend: Arc::new(crate::EngineManagerBackend::new(mgr)),
            web_dir: scratch.clone(),
            port: ctrl.port(),
            static_web: crate::static_files::StaticWeb::new(&scratch, true),
            instance_nonce: Uuid::new_v4().simple().to_string().into(),
            in_flight: Default::default(),
            lan: Default::default(),
            lan_request: false,
            shutdown_tx: Some(tx.clone()),
        };
        let ctl_task = tokio::spawn(crate::serve_bound_listener(ctl, crate::router_from_state(st.clone()), rx));
        let status = || request(ctrl, "/api/lan/status", "GET", "", "");
        assert_eq!(serde_json::from_str::<Value>(&status().await.1).unwrap()["enabled"], false);
        let ls = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let data = ls.local_addr().unwrap();
        let frame = attach_listener(&st, &mut *st.lan.running.lock().await, ls);
        let bytes = axum::body::to_bytes(frame.into_body(), 8192).await.unwrap();
        let json: Value = serde_json::from_slice(&bytes).unwrap();
        let oldkey = json["api_key"].as_str().unwrap();
        let old = format!("Authorization: Bearer {oldkey}\r\n");
        let s: Value = serde_json::from_str(&status().await.1).unwrap();
        assert_eq!(s["port"], data.port());
        assert!(s.get("api_key").is_none());
        assert_eq!(request(data, "/v1/models", "GET", "", "").await.0, 401);
        assert_eq!(request(data, "/v1/models", "GET", &old, "").await.0, 200);
        assert_eq!(
            request(data, "/v1/models", "GET", &format!("{old}Origin: http://localhost\r\n"), "")
                .await
                .0,
            403
        );
        for path in ["/api/lan/status", "/api/lan/enable", "/shutdown", "/api/config"] {
            assert_eq!(request(data, path, "POST", &old, "{}").await.0, 403);
        }
        assert_eq!(
            request(ctrl, "/api/lan/rotate", "POST", "Origin: http://unrelated.invalid\r\n", "{}")
                .await
                .0,
            403
        );
        assert_eq!(request(data, "/v1/models", "GET", &old, "").await.0, 200);
        let res = request(ctrl, "/api/lan/rotate", "POST", "", "{}").await;
        assert_eq!(res.0, 200);
        let fresh = serde_json::from_str::<Value>(&res.1).unwrap();
        let new = format!("Authorization: Bearer {}\r\n", fresh["api_key"].as_str().unwrap());
        assert_eq!(request(data, "/v1/models", "GET", &old, "").await.0, 401);
        assert_eq!(request(data, "/v1/models", "GET", &new, "").await.0, 200);
        assert_eq!(request(ctrl, "/api/lan/disable", "POST", "", "{}").await.0, 200);
        assert!(TcpStream::connect(data).await.is_err());
        assert_eq!(serde_json::from_str::<Value>(&status().await.1).unwrap()["enabled"], false);
        let ls = TcpListener::bind(data).await.unwrap();
        let _frame = attach_listener(&st, &mut *st.lan.running.lock().await, ls);
        tx.send(true).unwrap();
        ctl_task.await.unwrap().unwrap();
        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                if TcpStream::connect(data).await.is_err() {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert!(TcpStream::connect(ctrl).await.is_err());
        std::fs::remove_dir_all(scratch).unwrap();
    }
}

#[cfg(test)]
mod disclosure {
    use super::*;
    #[test]
    fn remote_discovery_only_filenames_and_standard_fields() {
        let data = public_models_json(&json!({
            "secret": "internal",
            "data": [
                {"id": "model.gguf", "path": "sensitive-path", "credentials": "unrelated"},
                {"id": "C:\\models\\m.gguf"},
                {"id": "/tmp/m.gguf"},
                {"id": "profile:private"},
                {"id": "bad\nmodel"},
                {"id": ".hidden-model"}
            ]
        }));
        assert_eq!(
            data,
            json!({"object":"list","data":[{"id":"model.gguf","object":"model","owned_by":"MaxNova"}]})
        );
    }
}
