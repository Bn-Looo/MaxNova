//! Think-stream splitter, anti-loop ThinkGuard, rolling log ring buffer,
//! request history, session totals, active request state, and timings helper.

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ThinkEvent {
    Reasoning(String),
    Content(String),
}

/// Chunk-boundary-safe splitter emitting `Reasoning` or `Content` segments.
pub struct ThinkStreamSplitter {
    buf: String,
    in_think: bool,
}

impl Default for ThinkStreamSplitter {
    fn default() -> Self {
        Self::new()
    }
}

impl ThinkStreamSplitter {
    const OPEN: &'static str = "<think>";
    const CLOSE: &'static str = "</think>";

    pub fn new() -> Self {
        Self {
            buf: String::new(),
            in_think: false,
        }
    }

    fn partial_suffix_len(s: &str, tag: &str) -> usize {
        let max_k = s.len().min(tag.len().saturating_sub(1));
        for k in (1..=max_k).rev() {
            if s.ends_with(&tag[..k]) {
                return k;
            }
        }
        0
    }

    pub fn feed(&mut self, text: &str) -> Vec<ThinkEvent> {
        if text.is_empty() {
            return Vec::new();
        }
        self.buf.push_str(text);
        let mut events = Vec::new();
        while !self.buf.is_empty() {
            if self.in_think {
                if let Some(idx) = self.buf.find(Self::CLOSE) {
                    if idx > 0 {
                        events.push(ThinkEvent::Reasoning(self.buf[..idx].to_string()));
                    }
                    self.buf.drain(..idx + Self::CLOSE.len());
                    self.in_think = false;
                    continue;
                }
                let keep = Self::partial_suffix_len(&self.buf, Self::CLOSE);
                let emit_len = self.buf.len() - keep;
                if emit_len > 0 {
                    events.push(ThinkEvent::Reasoning(self.buf[..emit_len].to_string()));
                    self.buf.drain(..emit_len);
                }
                break;
            } else {
                if let Some(idx) = self.buf.find(Self::OPEN) {
                    if idx > 0 {
                        events.push(ThinkEvent::Content(self.buf[..idx].to_string()));
                    }
                    self.buf.drain(..idx + Self::OPEN.len());
                    self.in_think = true;
                    continue;
                }
                let keep = Self::partial_suffix_len(&self.buf, Self::OPEN);
                let emit_len = self.buf.len() - keep;
                if emit_len > 0 {
                    events.push(ThinkEvent::Content(self.buf[..emit_len].to_string()));
                    self.buf.drain(..emit_len);
                }
                break;
            }
        }
        events
    }

    pub fn flush(&mut self) -> Vec<ThinkEvent> {
        if self.buf.is_empty() {
            return Vec::new();
        }
        let rem = std::mem::take(&mut self.buf);
        if self.in_think {
            vec![ThinkEvent::Reasoning(rem)]
        } else {
            vec![ThinkEvent::Content(rem)]
        }
    }
}

/// Universal `<think>` anti-loop & answer-room guard for both `.gguf` and `.basalt`.
pub struct ThinkGuard {
    pub enabled: bool,
    pub max_tokens: u32,
    pub max_codeblocks: u32,
    pub budget_ratio: f64,
    pub in_think: bool,
    pub think_closed: bool,
    pub think_tokens: u32,
    pub triggered_reason: Option<&'static str>,
    raw: String,
    think_text: String,
}

impl ThinkGuard {
    pub fn new(
        enabled: bool,
        max_tokens: u32,
        max_codeblocks: u32,
        budget_ratio: f64,
        initial_in_think: bool,
    ) -> Self {
        Self {
            enabled,
            max_tokens: max_tokens.max(1),
            max_codeblocks,
            budget_ratio,
            in_think: initial_in_think,
            think_closed: false,
            think_tokens: 0,
            triggered_reason: None,
            raw: String::new(),
            think_text: String::new(),
        }
    }

    pub fn feed(&mut self, piece: &str, n_tokens: u32) -> Option<&'static str> {
        if !self.enabled || self.think_closed || self.triggered_reason.is_some() || piece.is_empty() {
            return None;
        }
        let add = n_tokens.max(1);
        self.raw.push_str(piece);
        if !self.in_think {
            if let Some(o) = self.raw.find("<think>") {
                self.in_think = true;
                let after = self.raw[o + "<think>".len()..].to_string();
                if after.contains("</think>") {
                    self.in_think = false;
                    self.think_closed = true;
                    return None;
                }
                self.think_text = after;
                self.think_tokens = self.think_tokens.saturating_add(add);
            } else {
                if self.raw.len() > 32 {
                    let keep_from = self.raw.len() - 16;
                    if self.raw.is_char_boundary(keep_from) {
                        self.raw.drain(..keep_from);
                    }
                }
                return None;
            }
        } else {
            self.think_text.push_str(piece);
            self.think_tokens = self.think_tokens.saturating_add(add);
            if self.think_text.contains("</think>") {
                self.in_think = false;
                self.think_closed = true;
                return None;
            }
        }

        // Rule 1: closed fenced code blocks inside <think>
        if self.max_codeblocks > 0 {
            let fences = self.think_text.matches("```").count();
            if (fences / 2) >= self.max_codeblocks as usize {
                self.triggered_reason = Some("codeblocks");
                return self.triggered_reason;
            }
        }

        // Rule 2: 75% answer-room budget when max_tokens >= 2048
        if self.max_tokens >= 2048 && (0.1..1.0).contains(&self.budget_ratio) {
            if self.think_tokens >= (self.max_tokens as f64 * self.budget_ratio) as u32 {
                self.triggered_reason = Some("budget");
                return self.triggered_reason;
            }
        }

        // Rule 3: 3x consecutive identical 80-char repetition loop
        let chars: Vec<char> = self.think_text.chars().collect();
        if chars.len() >= 240 {
            let tail = &chars[chars.len() - 240..];
            let a = &tail[0..80];
            let b = &tail[80..160];
            let c = &tail[160..240];
            if c.iter().any(|ch| !ch.is_whitespace()) && b == c && a == c {
                self.triggered_reason = Some("repeat");
                return self.triggered_reason;
            }
        }
        None
    }

    pub fn close_sequence(&self) -> &'static str {
        if self.think_text.matches("```").count() % 2 == 1 {
            "\n```\n</think>\n"
        } else {
            "\n</think>\n"
        }
    }
}

#[derive(Clone, Default)]
pub struct RequestCancelHandle {
    flag: Arc<AtomicBool>,
}

impl RequestCancelHandle {
    pub fn new() -> Self {
        Self {
            flag: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn cancel(&self) {
        self.flag.store(true, Ordering::Release);
    }

    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::Acquire)
    }

    pub fn raw(&self) -> Arc<AtomicBool> {
        self.flag.clone()
    }
}

#[derive(Clone)]
pub struct LogBuffer {
    inner: Arc<Mutex<VecDeque<String>>>,
    max_len: usize,
}

impl LogBuffer {
    pub fn new(max_len: usize) -> Self {
        Self {
            inner: Arc::new(Mutex::new(VecDeque::with_capacity(max_len.min(1024)))),
            max_len: max_len.max(16),
        }
    }

    pub fn push(&self, msg: impl AsRef<str>) {
        let ts = chrono::Local::now().format("%H:%M:%S").to_string();
        let line = format!("[{ts}] {}", msg.as_ref());
        let mut q = self.inner.lock();
        if q.len() >= self.max_len {
            q.pop_front();
        }
        q.push_back(line);
    }

    pub fn tail(&self, n: usize) -> Vec<String> {
        let q = self.inner.lock();
        let skip = q.len().saturating_sub(n);
        q.iter().skip(skip).cloned().collect()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Timings {
    pub prefill_ms: f64,
    pub net_read_ms: f64,
    pub prefill_tok_s: f64,
    pub decode_ms: f64,
    pub decode_tok_s: f64,
    pub prompt_tokens: u64,
    pub prompt_read: u64,
    pub reused_tokens: u64,
    pub kv_hit_pct: f64,
    pub kv_tier: String,
    pub completion_tokens: u64,
    pub drafts_accepted: u64,
    pub drafts_offered: u64,
    pub draft_accept_pct: Option<f64>,
    pub expert_hits: u64,
    pub expert_lookups: u64,
    pub expert_hit_pct: Option<f64>,
    pub file_reads: u64,
    pub offloaded: u64,
    pub windows: u64,
    pub tok_per_window: Option<f64>,
    pub spec_mode: String,
    pub finish_reason: String,
}

impl Timings {
    #[allow(clippy::too_many_arguments)]
    pub fn compute(
        prefill_ms: f64,
        net_read_ms: f64,
        decode_ms: f64,
        prompt_tokens: u64,
        reused_tokens: u64,
        completion_tokens: u64,
        drafts_accepted: u64,
        drafts_offered: u64,
        windows: u64,
        spec_mode: &str,
        kv_tier: &str,
        finish_reason: &str,
    ) -> Self {
        let read_n = prompt_tokens.saturating_sub(reused_tokens);
        let eff_pf_ms = if net_read_ms > 0.0 && read_n > 0 {
            net_read_ms
        } else {
            prefill_ms
        };
        let pf_tps = if eff_pf_ms > 0.0 && read_n > 0 {
            read_n as f64 * 1000.0 / eff_pf_ms
        } else {
            0.0
        };
        let dec_tps = if decode_ms > 0.0 && completion_tokens > 1 {
            (completion_tokens - 1) as f64 * 1000.0 / decode_ms
        } else if decode_ms > 0.0 {
            completion_tokens as f64 * 1000.0 / decode_ms
        } else {
            0.0
        };
        let round2 = |v: f64| (v * 100.0).round() / 100.0;
        let round1 = |v: f64| (v * 10.0).round() / 10.0;
        Self {
            prefill_ms: round2(prefill_ms),
            net_read_ms: round2(net_read_ms),
            prefill_tok_s: round2(pf_tps),
            decode_ms: round2(decode_ms),
            decode_tok_s: round2(dec_tps),
            prompt_tokens,
            prompt_read: read_n,
            reused_tokens,
            kv_hit_pct: if prompt_tokens > 0 {
                round1(reused_tokens as f64 * 100.0 / prompt_tokens as f64)
            } else {
                0.0
            },
            kv_tier: if kv_tier.is_empty() { "none".into() } else { kv_tier.into() },
            completion_tokens,
            drafts_accepted,
            drafts_offered,
            draft_accept_pct: if drafts_offered > 0 {
                Some(round1(drafts_accepted as f64 * 100.0 / drafts_offered as f64))
            } else {
                None
            },
            expert_hits: 0,
            expert_lookups: 0,
            expert_hit_pct: None,
            file_reads: 0,
            offloaded: 0,
            windows,
            tok_per_window: if windows > 0 && completion_tokens > 0 {
                Some(round2(completion_tokens as f64 / windows as f64))
            } else {
                None
            },
            spec_mode: if spec_mode.is_empty() { "unknown".into() } else { spec_mode.into() },
            finish_reason: if finish_reason.is_empty() { "stop".into() } else { finish_reason.into() },
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HistoryEntry {
    pub ts: String,
    pub mode: String,
    pub model: String,
    pub sampling: serde_json::Value,
    #[serde(flatten)]
    pub timings: Timings,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SessionTotals {
    pub requests: u64,
    pub prompt_tokens: u64,
    pub reused_tokens: u64,
    pub completion_tokens: u64,
    pub peak_pp_tok_s: f64,
    pub peak_tg_tok_s: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActiveRequestState {
    pub active: bool,
    pub request_id: String,
    pub phase: String,
    pub prompt_tokens: u64,
    pub reused_tokens: u64,
    pub kv_hit_pct: f64,
    pub prefill_read: u64,
    pub prefill_total: u64,
    pub prefill_tok_s: f64,
    pub emitted_tokens: u64,
    pub live_tg_tok_s: f64,
    pub context_used: u64,
    pub elapsed_ms: f64,
}

impl Default for ActiveRequestState {
    fn default() -> Self {
        Self {
            active: false,
            request_id: String::new(),
            phase: "idle".into(),
            prompt_tokens: 0,
            reused_tokens: 0,
            kv_hit_pct: 0.0,
            prefill_read: 0,
            prefill_total: 0,
            prefill_tok_s: 0.0,
            emitted_tokens: 0,
            live_tg_tok_s: 0.0,
            context_used: 0,
            elapsed_ms: 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn think_splitter_handles_chunk_boundaries() {
        let mut s = ThinkStreamSplitter::new();
        let e1 = s.feed("hi <thi");
        assert_eq!(e1, vec![ThinkEvent::Content("hi ".into())]);
        let e2 = s.feed("nk>abc</th");
        assert_eq!(e2, vec![ThinkEvent::Reasoning("abc".into())]);
        let e3 = s.feed("ink>done");
        assert_eq!(e3, vec![ThinkEvent::Content("done".into())]);
        assert!(s.flush().is_empty());
    }

    #[test]
    fn think_guard_catches_repeat_loop() {
        let mut g = ThinkGuard::new(true, 4096, 6, 0.75, true);
        let blk = "x".repeat(80);
        assert!(g.feed(&blk, 20).is_none());
        assert!(g.feed(&blk, 20).is_none());
        assert_eq!(g.feed(&blk, 20), Some("repeat"));
    }
}
