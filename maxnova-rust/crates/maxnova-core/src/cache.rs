//! Disk KV cache inspector/evict/clear, paged KV stderr parser, and session prefix manager.
//! Ported from `nova_session_cache.py` and disk KV helpers in `mte_server.py`.

use std::sync::LazyLock;
use regex::Regex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime};

use crate::config::legacy_kv_cache_dirs;

static KV_L0_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"KV_L0_HIT\s+reused=(\d+)\s+suffix=(\d+)").unwrap());
static KV_L1_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"KV_L1_HIT\s+reused=(\d+)\s+suffix=(\d+)").unwrap());
static KV_L2_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"KV_PREFIX_HIT\s+reused=(\d+)\s+suffix=(\d+)").unwrap());
static KV_STATS_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"KV_CACHE_STATS\s+l0_hits=(\d+)\s+l0_reused=(\d+)\s+",
        r"l1_hits=(\d+)\s+l1_reused=(\d+)\s+l1_ckpts=(\d+)\s+",
        r"l1_used_bytes=(\d+)\s+l1_logical_bytes=(\d+)\s+l1_evictions=(\d+)\s+",
        r"async_written=(\d+)\s+async_pending=(\d+)\s+async_failed=(\d+)"
    ))
    .unwrap()
});
static KV_PAGED_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"([a-zA-Z_][a-zA-Z0-9_]*)=([0-9]+(?:\.[0-9]+)?)").unwrap());

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct KvHitInfo {
    pub tier: String,
    pub reused_tokens: u64,
    pub suffix_tokens: u64,
}

pub fn parse_kv_stderr_line(line: &str) -> Option<KvHitInfo> {
    if let Some(c) = KV_L0_RE.captures(line) {
        return Some(KvHitInfo {
            tier: "l0".into(),
            reused_tokens: c[1].parse().ok()?,
            suffix_tokens: c[2].parse().ok()?,
        });
    }
    if let Some(c) = KV_L1_RE.captures(line) {
        return Some(KvHitInfo {
            tier: "l1".into(),
            reused_tokens: c[1].parse().ok()?,
            suffix_tokens: c[2].parse().ok()?,
        });
    }
    if let Some(c) = KV_L2_RE.captures(line) {
        return Some(KvHitInfo {
            tier: "l2".into(),
            reused_tokens: c[1].parse().ok()?,
            suffix_tokens: c[2].parse().ok()?,
        });
    }
    None
}

pub fn parse_kv_stats_line(line: &str) -> Option<BTreeMap<String, u64>> {
    let c = KV_STATS_RE.captures(line)?;
    let keys = [
        "l0_hits",
        "l0_reused",
        "l1_hits",
        "l1_reused",
        "l1_ckpts",
        "l1_used_bytes",
        "l1_logical_bytes",
        "l1_evictions",
        "async_written",
        "async_pending",
        "async_failed",
    ];
    let mut map = BTreeMap::new();
    for (i, k) in keys.iter().enumerate() {
        map.insert((*k).to_string(), c[i + 1].parse().ok()?);
    }
    Some(map)
}

/// Parse `KV_PAGED used_mib=... blocks=...` diagnostic lines from `maxnova-igpu-engine.exe` stderr.
pub fn parse_kv_paged_line(line: &str) -> Option<BTreeMap<String, serde_json::Value>> {
    if !line.starts_with("KV_PAGED") {
        return None;
    }
    let mut out = BTreeMap::new();
    for cap in KV_PAGED_RE.captures_iter(line) {
        let key = cap[1].to_string();
        let val_s = &cap[2];
        if val_s.contains('.') {
            if let Ok(f) = val_s.parse::<f64>() {
                out.insert(key, serde_json::json!(f));
            }
        } else if let Ok(n) = val_s.parse::<u64>() {
            out.insert(key, serde_json::json!(n));
        }
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

pub fn longest_common_prefix(a: &[i32], b: &[i32]) -> usize {
    let limit = a.len().min(b.len());
    let mut i = 0;
    while i < limit && a[i] == b[i] {
        i += 1;
    }
    i
}

pub fn compute_prefix_key(tokens: &[i32]) -> String {
    let mut hasher = Sha256::new();
    for &t in tokens {
        hasher.update(t.to_le_bytes());
    }
    let hex_s = hex::encode(hasher.finalize());
    hex_s[..16].to_string()
}

#[derive(Debug, Clone)]
struct SessionSlot {
    session_id: String,
    tokens: Vec<i32>,
    last_access: Instant,
    turn_count: u64,
    total_reused_tokens: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionPrefixSummary {
    pub sessions: usize,
    pub active_session_id: Option<String>,
    pub l0_predicted_hits: u64,
    pub l1_predicted_hits: u64,
    pub predicted_misses: u64,
}

/// Tracks active multi-turn sessions to predict L0/L1 KV cache reuse.
pub struct SessionPrefixManager {
    max_sessions: usize,
    min_persist_tokens: usize,
    slots: VecDeque<SessionSlot>,
    active_session_id: Option<String>,
    pub l0_predicted_hits: u64,
    pub l1_predicted_hits: u64,
    pub predicted_misses: u64,
}

impl SessionPrefixManager {
    pub fn new(max_sessions: usize, min_persist_tokens: usize) -> Self {
        Self {
            max_sessions: max_sessions.max(1),
            min_persist_tokens: min_persist_tokens.max(1),
            slots: VecDeque::new(),
            active_session_id: None,
            l0_predicted_hits: 0,
            l1_predicted_hits: 0,
            predicted_misses: 0,
        }
    }

    pub fn plan_request(&mut self, session_id: &str, prompt_tokens: &[i32]) -> (&'static str, usize) {
        let sid = if session_id.is_empty() { "default" } else { session_id };
        if self.active_session_id.as_deref() == Some(sid) {
            if let Some(slot) = self.slots.iter().find(|s| s.session_id == sid) {
                if !slot.tokens.is_empty()
                    && prompt_tokens.len() > slot.tokens.len()
                    && prompt_tokens[..slot.tokens.len()] == slot.tokens[..]
                {
                    self.l0_predicted_hits += 1;
                    return ("l0", slot.tokens.len());
                }
            }
        }
        let mut best_lcp = 0usize;
        for slot in &self.slots {
            let mut lcp = longest_common_prefix(&slot.tokens, prompt_tokens);
            if lcp >= prompt_tokens.len() {
                lcp = prompt_tokens.len().saturating_sub(1);
            }
            if lcp > best_lcp {
                best_lcp = lcp;
            }
        }
        if best_lcp >= 64 {
            self.l1_predicted_hits += 1;
            return ("l1", best_lcp);
        }
        self.predicted_misses += 1;
        ("none", 0)
    }

    pub fn record_turn_end(
        &mut self,
        session_id: &str,
        committed_tokens: &[i32],
        reused_tokens: u64,
    ) -> bool {
        let sid = if session_id.is_empty() { "default" } else { session_id };
        let prev_len;
        if let Some(pos) = self.slots.iter().position(|s| s.session_id == sid) {
            let mut slot = self.slots.remove(pos).unwrap();
            prev_len = slot.tokens.len();
            slot.tokens = committed_tokens.to_vec();
            slot.last_access = Instant::now();
            slot.turn_count += 1;
            slot.total_reused_tokens += reused_tokens;
            self.slots.push_back(slot);
        } else {
            prev_len = 0;
            self.slots.push_back(SessionSlot {
                session_id: sid.to_string(),
                tokens: committed_tokens.to_vec(),
                last_access: Instant::now(),
                turn_count: 1,
                total_reused_tokens: reused_tokens,
            });
        }
        self.active_session_id = Some(sid.to_string());
        while self.slots.len() > self.max_sessions {
            self.slots.pop_front();
        }
        committed_tokens.len() >= self.min_persist_tokens
            && (committed_tokens.len().saturating_sub(prev_len) >= self.min_persist_tokens
                || prev_len == 0)
    }

    pub fn reset_active(&mut self) {
        self.active_session_id = None;
    }

    pub fn clear(&mut self) {
        self.slots.clear();
        self.active_session_id = None;
    }

    pub fn summary(&self) -> SessionPrefixSummary {
        SessionPrefixSummary {
            sessions: self.slots.len(),
            active_session_id: self.active_session_id.clone(),
            l0_predicted_hits: self.l0_predicted_hits,
            l1_predicted_hits: self.l1_predicted_hits,
            predicted_misses: self.predicted_misses,
        }
    }
}

fn classify_kv_cache_file(name: &str) -> &'static str {
    let low = name.to_ascii_lowercase();
    if low.ends_with(".mnkv") {
        "gguf"
    } else if low.ends_with(".tmp") {
        "tmp"
    } else {
        "basalt"
    }
}

fn collect_files_recursive(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for ent in rd.flatten() {
        let p = ent.path();
        if p.is_dir() {
            collect_files_recursive(&p, out);
        } else if p.is_file() {
            out.push(p);
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiskKvCacheInfo {
    pub enabled: bool,
    pub dir: String,
    pub exists: bool,
    pub file_count: u64,
    pub size_mb: f64,
    pub size_bytes: u64,
    pub quota_mib: u32,
    pub quota_bytes: u64,
    pub usage_pct: f64,
    pub gguf_files: u64,
    pub gguf_bytes: u64,
    pub basalt_files: u64,
    pub basalt_bytes: u64,
    pub unified: bool,
    pub legacy_dirs: Vec<String>,
}

pub fn get_disk_kv_cache_info(dir: &Path, enabled: bool, quota_mib: u32) -> DiskKvCacheInfo {
    let quota_bytes = quota_mib as u64 * 1024 * 1024;
    let exists = dir.is_dir();
    let mut files = Vec::new();
    if exists {
        collect_files_recursive(dir, &mut files);
    }
    let mut total_bytes = 0u64;
    let mut gguf_files = 0u64;
    let mut gguf_bytes = 0u64;
    let mut basalt_files = 0u64;
    let mut basalt_bytes = 0u64;
    let mut file_count = 0u64;
    for fp in files {
        let Ok(meta) = std::fs::metadata(&fp) else {
            continue;
        };
        let sz = meta.len();
        total_bytes += sz;
        file_count += 1;
        let name = fp.file_name().and_then(|s| s.to_str()).unwrap_or("");
        match classify_kv_cache_file(name) {
            "gguf" => {
                gguf_files += 1;
                gguf_bytes += sz;
            }
            "basalt" => {
                basalt_files += 1;
                basalt_bytes += sz;
            }
            _ => {}
        }
    }
    let legacy_dirs: Vec<String> = legacy_kv_cache_dirs()
        .into_iter()
        .filter(|ld| ld.is_dir() && ld != dir)
        .map(|ld| ld.to_string_lossy().into_owned())
        .collect();
    let usage_pct = if quota_bytes > 0 {
        ((total_bytes as f64 / quota_bytes as f64) * 10000.0).round() / 100.0
    } else {
        0.0
    };
    DiskKvCacheInfo {
        enabled,
        dir: dir.to_string_lossy().into_owned(),
        exists,
        file_count,
        size_mb: ((total_bytes as f64 / (1024.0 * 1024.0)) * 100.0).round() / 100.0,
        size_bytes: total_bytes,
        quota_mib,
        quota_bytes,
        usage_pct,
        gguf_files,
        gguf_bytes,
        basalt_files,
        basalt_bytes,
        unified: true,
        legacy_dirs,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvictResult {
    pub ok: bool,
    pub dir: String,
    pub quota_mib: u32,
    pub evicted_files: u64,
    pub evicted_bytes: u64,
    pub remaining_bytes: u64,
}

pub fn evict_disk_kv_cache_lru(dir: &Path, quota_mib: u32) -> EvictResult {
    let quota_bytes = quota_mib as u64 * 1024 * 1024;
    let mut files = Vec::new();
    if dir.is_dir() {
        collect_files_recursive(dir, &mut files);
    }
    let mut evicted_files = 0u64;
    let mut evicted_bytes = 0u64;
    let mut total_bytes = 0u64;
    let mut items: Vec<(SystemTime, PathBuf, u64)> = Vec::new();
    for fp in files {
        let Ok(meta) = std::fs::metadata(&fp) else {
            continue;
        };
        let sz = meta.len();
        let name = fp.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if name.to_ascii_lowercase().ends_with(".tmp") {
            if std::fs::remove_file(&fp).is_ok() {
                evicted_files += 1;
                evicted_bytes += sz;
            }
            continue;
        }
        total_bytes += sz;
        let mtime = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
        items.push((mtime, fp, sz));
    }
    if quota_bytes > 0 && total_bytes > quota_bytes {
        items.sort_by_key(|(mt, _, _)| *mt);
        for (_, fp, sz) in items {
            if total_bytes <= quota_bytes {
                break;
            }
            if std::fs::remove_file(&fp).is_ok() {
                total_bytes = total_bytes.saturating_sub(sz);
                evicted_files += 1;
                evicted_bytes += sz;
            }
        }
    }
    EvictResult {
        ok: true,
        dir: dir.to_string_lossy().into_owned(),
        quota_mib,
        evicted_files,
        evicted_bytes,
        remaining_bytes: total_bytes,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClearResult {
    pub ok: bool,
    pub dir: String,
    pub scope: String,
    pub removed_files: u64,
    pub freed_bytes: u64,
    pub freed_mb: f64,
}

pub fn clear_disk_kv_cache(dir: &Path, scope: &str) -> ClearResult {
    let norm = match scope.trim().to_ascii_lowercase().as_str() {
        "gguf" => "gguf",
        "basalt" => "basalt",
        _ => "all",
    };
    let mut files = Vec::new();
    if dir.is_dir() {
        collect_files_recursive(dir, &mut files);
    }
    let mut removed = 0u64;
    let mut freed = 0u64;
    for fp in files {
        let name = fp.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let kind = classify_kv_cache_file(name);
        if norm != "all" && kind != norm && kind != "tmp" {
            continue;
        }
        let sz = std::fs::metadata(&fp).map(|m| m.len()).unwrap_or(0);
        if std::fs::remove_file(&fp).is_ok() {
            removed += 1;
            freed += sz;
        }
    }
    ClearResult {
        ok: true,
        dir: dir.to_string_lossy().into_owned(),
        scope: norm.to_string(),
        removed_files: removed,
        freed_bytes: freed,
        freed_mb: ((freed as f64 / (1024.0 * 1024.0)) * 100.0).round() / 100.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_kv_lines_and_prefix_manager() {
        let h = parse_kv_stderr_line("KV_L1_HIT reused=2048 suffix=128").unwrap();
        assert_eq!(h.tier, "l1");
        assert_eq!(h.reused_tokens, 2048);
        assert_eq!(h.suffix_tokens, 128);

        let pkv = parse_kv_paged_line("KV_PAGED used_mib=123.5 blocks=32").unwrap();
        assert_eq!(pkv["used_mib"], serde_json::json!(123.5));
        assert_eq!(pkv["blocks"], serde_json::json!(32));

        let mut mgr = SessionPrefixManager::new(4, 64);
        let base: Vec<i32> = (0..100).collect();
        assert_eq!(mgr.plan_request("s1", &base), ("none", 0));
        assert!(mgr.record_turn_end("s1", &base, 0));
        let mut next = base.clone();
        next.extend(100..120);
        assert_eq!(mgr.plan_request("s1", &next), ("l0", 100));
    }

    #[test]
    fn disk_kv_cache_inspect_and_clear() {
        let d = std::env::temp_dir().join(format!("maxnova-kv-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("a.mnkv"), vec![0u8; 1024]).unwrap();
        std::fs::write(d.join("b.conv"), vec![0u8; 2048]).unwrap();
        std::fs::write(d.join("c.tmp"), vec![0u8; 512]).unwrap();
        let info = get_disk_kv_cache_info(&d, true, 16);
        assert_eq!(info.file_count, 3);
        assert_eq!(info.gguf_files, 1);
        assert_eq!(info.basalt_files, 1);
        let clr = clear_disk_kv_cache(&d, "gguf");
        assert_eq!(clr.removed_files, 2); // a.mnkv + c.tmp
        let _ = std::fs::remove_dir_all(&d);
    }
}
