//! Three-Stage Thinking Guard (#5) and Unified Stop State Machine (#46).
//!
//! Design invariants:
//! - Stage 0 (Answer Room): reserves 15–25% of `max_tokens` for the visible final answer.
//! - Stage 1 (Repetition Damping): detects early repetition inside `<think>` and emits a
//!   non-destructive damping signal before aborting reasoning.
//! - Stage 2 (Loop Breaker): force-closes `</think>` (closing any dangling fenced code block
//!   first) when repetition persists, code-block count hits the cap, or Answer Room is reached.
//! - NEVER truncates valid tool-call responses or native structured JSON outputs.
//! - Completely disabled in Strict Exact mode or when thinking is disabled.
//! - Single unified `StopState` (first terminal reason wins; cannot be overwritten).

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// Unified stop state machine shared by Thinking Guard (#5) and stop handling (#46).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopState {
    Running,
    Eos,
    MaxTokens,
    UserStop,
    ClientDisconnect,
    ToolCall,
    ThinkGuardBudget,
    ThinkGuardRepeat,
    ThinkGuardCodeblocks,
    GrammarComplete,
    Error,
}

impl StopState {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Eos => "stop",
            Self::MaxTokens => "length",
            Self::UserStop => "stop",
            Self::ClientDisconnect => "client_disconnect",
            Self::ToolCall => "tool_calls",
            Self::ThinkGuardBudget => "think_guard_budget",
            Self::ThinkGuardRepeat => "think_guard_repeat",
            Self::ThinkGuardCodeblocks => "think_guard_codeblocks",
            Self::GrammarComplete => "grammar_complete",
            Self::Error => "error",
        }
    }

    pub fn is_terminal(&self) -> bool {
        !matches!(self, Self::Running)
    }

    pub fn is_think_guard(&self) -> bool {
        matches!(
            self,
            Self::ThinkGuardBudget | Self::ThinkGuardRepeat | Self::ThinkGuardCodeblocks
        )
    }

    /// Map a backend finish_reason string into the unified stop state.
    pub fn from_finish_reason(reason: &str) -> Self {
        match reason.trim() {
            "length" => Self::MaxTokens,
            "tool_calls" | "tool_use" => Self::ToolCall,
            "stop" | "end_turn" | "eos" => Self::Eos,
            "client_disconnect" => Self::ClientDisconnect,
            "grammar_complete" => Self::GrammarComplete,
            "error" => Self::Error,
            _ => Self::Eos,
        }
    }
}

/// Configuration for `ThreeStageThinkingGuard`.
#[derive(Debug, Clone)]
pub struct ThinkGuardConfig {
    pub enabled: bool,
    pub strict_exact: bool,
    pub has_tools: bool,
    pub has_structured_json: bool,
    pub max_tokens: usize,
    /// Fraction of `max_tokens` reserved for final visible answer (clamped to [0.15, 0.25]).
    pub answer_room_ratio: f64,
    /// Maximum closed fenced code blocks allowed inside `<think>` (0 = disabled).
    pub max_codeblocks: usize,
    /// Tail chunk length for Stage-1 early repetition damping.
    pub damping_repeat_len: usize,
    /// Tail chunk length for Stage-2 3x loop breaker.
    pub break_repeat_len: usize,
}

impl ThinkGuardConfig {
    pub fn for_request(
        enable_thinking: bool,
        strict_exact: bool,
        has_tools: bool,
        has_structured_json: bool,
        max_tokens: usize,
        max_codeblocks: Option<usize>,
    ) -> Self {
        Self {
            enabled: enable_thinking,
            strict_exact,
            has_tools,
            has_structured_json,
            max_tokens: max_tokens.max(1),
            answer_room_ratio: 0.20,
            max_codeblocks: max_codeblocks.unwrap_or(6),
            damping_repeat_len: 48,
            break_repeat_len: 80,
        }
    }

    pub fn effective_answer_room_ratio(&self) -> f64 {
        self.answer_room_ratio.clamp(0.15, 0.25)
    }

    pub fn is_active(&self) -> bool {
        self.enabled && !self.strict_exact && !self.has_tools && !self.has_structured_json
    }
}

/// Action returned by `ThreeStageThinkingGuard::feed`.
#[derive(Debug, Clone, PartialEq)]
pub enum GuardAction {
    Continue,
    /// Stage 1: early repetition detected — apply damping signal / penalty boost.
    Dampen {
        reason: &'static str,
        penalty_boost: f32,
    },
    /// Stage 2: force-close `</think>` seamlessly so the model can produce its final answer.
    ForceClose {
        reason: &'static str,
        close_seq: &'static str,
    },
}

/// Three-stage `<think>` anti-loop & answer-room guard with unified stop state tracking.
#[derive(Debug, Clone)]
pub struct ThreeStageThinkingGuard {
    cfg: ThinkGuardConfig,
    in_think: bool,
    think_closed: bool,
    think_tokens: usize,
    answer_room_reserved: usize,
    think_budget: usize,
    damping_events: usize,
    last_damp_tokens: usize,
    triggered_reason: Option<&'static str>,
    stop_state: StopState,
    raw: String,
    think_text: String,
    fence_count: usize,
    tail_chars: Vec<char>,
}

impl ThreeStageThinkingGuard {
    pub fn new(cfg: ThinkGuardConfig, initial_in_think: bool) -> Self {
        let ratio = cfg.effective_answer_room_ratio();
        let answer_room_reserved = if cfg.max_tokens >= 512 {
            ((cfg.max_tokens as f64 * ratio).round() as usize).max(1)
        } else if cfg.max_tokens >= 24 {
            12.min(cfg.max_tokens / 2)
        } else {
            0
        };
        let think_budget = cfg.max_tokens.saturating_sub(answer_room_reserved);
        Self {
            cfg,
            in_think: initial_in_think,
            think_closed: false,
            think_tokens: 0,
            answer_room_reserved,
            think_budget,
            damping_events: 0,
            last_damp_tokens: 0,
            triggered_reason: None,
            stop_state: StopState::Running,
            raw: String::new(),
            think_text: String::new(),
            fence_count: 0,
            tail_chars: Vec::with_capacity(256),
        }
    }

    pub fn is_active(&self) -> bool {
        self.cfg.is_active()
    }

    pub fn in_think(&self) -> bool {
        self.in_think
    }

    pub fn think_closed(&self) -> bool {
        self.think_closed
    }

    pub fn think_tokens(&self) -> usize {
        self.think_tokens
    }

    pub fn answer_room_reserved(&self) -> usize {
        self.answer_room_reserved
    }

    pub fn damping_events(&self) -> usize {
        self.damping_events
    }

    pub fn triggered_reason(&self) -> Option<&'static str> {
        self.triggered_reason
    }

    pub fn stop_state(&self) -> &StopState {
        &self.stop_state
    }

    /// Unified stop state transition: first terminal state wins and cannot be overwritten.
    pub fn transition_stop(&mut self, next: StopState) -> bool {
        if self.stop_state.is_terminal() || matches!(next, StopState::Running) {
            return false;
        }
        self.stop_state = next;
        true
    }

    /// Feed a newly decoded text piece and token count.
    pub fn feed(&mut self, piece: &str, n_tokens: usize) -> GuardAction {
        if !self.is_active()
            || self.think_closed
            || self.triggered_reason.is_some()
            || piece.is_empty()
        {
            return GuardAction::Continue;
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
                    return GuardAction::Continue;
                }
                self.fence_count = after.matches("```").count();
                self.think_text = after;
                self.think_tokens = self.think_tokens.saturating_add(add);
            } else {
                // Keep a tiny rolling suffix to detect `<think>` split across chunks.
                if self.raw.len() > 32 {
                    let keep_from = self.raw.len() - 16;
                    if self.raw.is_char_boundary(keep_from) {
                        self.raw.drain(..keep_from);
                    }
                }
                return GuardAction::Continue;
            }
        } else {
            self.think_text.push_str(piece);
            if piece.contains("```") {
                self.fence_count += piece.matches("```").count();
            } else if self.think_text.len() >= piece.len() + 2 {
                // Catch a fence split across chunk boundary (e.g. "``" + "`").
                let start = self.think_text.len() - piece.len() - 2;
                if self.think_text.is_char_boundary(start)
                    && self.think_text[start..].contains("```")
                {
                    self.fence_count = self.think_text.matches("```").count();
                }
            }
            self.think_tokens = self.think_tokens.saturating_add(add);
            let close_hit = if piece.contains("</think>") {
                true
            } else {
                let tail_from = self
                    .think_text
                    .len()
                    .saturating_sub(piece.len().saturating_add("</think>".len()));
                let mut idx = tail_from;
                while idx < self.think_text.len() && !self.think_text.is_char_boundary(idx) {
                    idx += 1;
                }
                self.think_text[idx..].contains("</think>")
            };
            if close_hit {
                self.in_think = false;
                self.think_closed = true;
                return GuardAction::Continue;
            }
        }

        // Keep memory bounded while preserving enough tail for repetition checks.
        if self.think_text.len() > 64 * 1024 {
            let drain_to = self.think_text.len() - 32 * 1024;
            if self.think_text.is_char_boundary(drain_to) {
                self.think_text.drain(..drain_to);
                self.fence_count = self.think_text.matches("```").count();
            }
        }

        // ── Stage 2a: closed fenced codeblock cap inside <think> ──────────
        if self.cfg.max_codeblocks > 0 && (self.fence_count / 2) >= self.cfg.max_codeblocks {
            self.triggered_reason = Some("codeblocks");
            self.in_think = false;
            self.think_closed = true;
            return GuardAction::ForceClose {
                reason: "codeblocks",
                close_seq: self.close_sequence(),
            };
        }

        // ── Stage 2b: Answer Room budget guard (reserve 15–25% of max_tokens) ──
        if self.answer_room_reserved > 0 && self.think_tokens >= self.think_budget {
            self.triggered_reason = Some("budget");
            self.in_think = false;
            self.think_closed = true;
            return GuardAction::ForceClose {
                reason: "budget",
                close_seq: self.close_sequence(),
            };
        }

        // ── Stage 2c & Stage 1: O(tail) reverse scan with reused buffer (zero per-token alloc) ──
        let blen = self.cfg.break_repeat_len;
        let dlen = self.cfg.damping_repeat_len;
        let need = (blen * 3).max(dlen * 2);
        if need > 0 {
            self.tail_chars.clear();
            self.tail_chars.extend(self.think_text.chars().rev().take(need));
            self.tail_chars.reverse();
            let tlen = self.tail_chars.len();

            if blen > 0 && tlen >= blen * 3 {
                let tail = &self.tail_chars[tlen - blen * 3..];
                let a = &tail[0..blen];
                let b = &tail[blen..blen * 2];
                let c = &tail[blen * 2..blen * 3];
                if c.iter().any(|ch| !ch.is_whitespace()) && b == c && a == c {
                    self.triggered_reason = Some("repeat");
                    self.in_think = false;
                    self.think_closed = true;
                    return GuardAction::ForceClose {
                        reason: "repeat",
                        close_seq: self.close_sequence(),
                    };
                }
            }

            if dlen > 0 && tlen >= dlen * 2 {
                let tail = &self.tail_chars[tlen - dlen * 2..];
                let a = &tail[0..dlen];
                let b = &tail[dlen..dlen * 2];
                let cooldown_ok = self.damping_events == 0
                    || self.think_tokens.saturating_sub(self.last_damp_tokens) >= dlen;
                if cooldown_ok && b.iter().any(|ch| !ch.is_whitespace()) && a == b {
                    self.damping_events += 1;
                    self.last_damp_tokens = self.think_tokens;
                    return GuardAction::Dampen {
                        reason: "repeat_early",
                        penalty_boost: 0.15,
                    };
                }
            }
        }

        GuardAction::Continue
    }

    pub fn close_sequence(&self) -> &'static str {
        if self.fence_count % 2 == 1 {
            "\n```\n</think>\n"
        } else {
            "\n</think>\n"
        }
    }

    /// Observability payload merged into response `timings`.
    pub fn timings_metadata(&self) -> Value {
        json!({
            "think_guard_enabled": self.is_active(),
            "think_guard_strict_exact_bypass": self.cfg.strict_exact,
            "think_guard_triggered": self.triggered_reason,
            "think_guard_damping_events": self.damping_events,
            "think_guard_think_tokens": self.think_tokens,
            "think_guard_answer_room_reserved": self.answer_room_reserved,
            "stop_state": self.stop_state.as_str(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_in_strict_exact_or_tools_or_json() {
        let blk = "a".repeat(80);
        for (strict, tools, json_mode) in [(true, false, false), (false, true, false), (false, false, true)] {
            let mut g = ThreeStageThinkingGuard::new(
                ThinkGuardConfig::for_request(true, strict, tools, json_mode, 4096, None),
                true,
            );
            assert!(!g.is_active());
            assert_eq!(g.feed(&blk, 20), GuardAction::Continue);
            assert_eq!(g.feed(&blk, 20), GuardAction::Continue);
            assert_eq!(g.feed(&blk, 20), GuardAction::Continue);
        }
    }

    #[test]
    fn answer_room_reserves_15_to_25_percent_and_clamps() {
        let mut cfg = ThinkGuardConfig::for_request(true, false, false, false, 2000, None);
        cfg.answer_room_ratio = 0.05; // clamped up to 0.15 -> 300 reserved -> budget 1700
        let g = ThreeStageThinkingGuard::new(cfg, true);
        assert_eq!(g.answer_room_reserved(), 300);

        let mut cfg2 = ThinkGuardConfig::for_request(true, false, false, false, 2000, None);
        cfg2.answer_room_ratio = 0.45; // clamped down to 0.25 -> 500 reserved -> budget 1500
        let mut g2 = ThreeStageThinkingGuard::new(cfg2, true);
        assert_eq!(g2.answer_room_reserved(), 500);
        assert_eq!(g2.feed("thinking...", 1499), GuardAction::Continue);
        match g2.feed("more", 1) {
            GuardAction::ForceClose { reason, close_seq } => {
                assert_eq!(reason, "budget");
                assert_eq!(close_seq, "\n</think>\n");
            }
            other => panic!("expected ForceClose, got {other:?}"),
        }
    }

    #[test]
    fn stage1_dampens_before_stage2_breaks_loop() {
        let mut g = ThreeStageThinkingGuard::new(
            ThinkGuardConfig::for_request(true, false, false, false, 4096, None),
            true,
        );
        let blk = "loop-segment-abc-0123456789-xyz-repeat-block-end".repeat(1); // 48 chars
        assert_eq!(blk.len(), 48);
        assert_eq!(g.feed(&blk, 12), GuardAction::Continue);
        assert_eq!(
            g.feed(&blk, 12),
            GuardAction::Dampen {
                reason: "repeat_early",
                penalty_boost: 0.15
            }
        );
        assert_eq!(g.damping_events(), 1);
    }

    #[test]
    fn stage2_breaks_3x_repeat_and_closes_open_fence() {
        let mut g = ThreeStageThinkingGuard::new(
            ThinkGuardConfig::for_request(true, false, false, false, 4096, None),
            true,
        );
        assert_eq!(g.feed("```rust\n", 4), GuardAction::Continue);
        let blk = "x".repeat(80);
        let _ = g.feed(&blk, 20);
        let _ = g.feed(&blk, 20);
        match g.feed(&blk, 20) {
            GuardAction::ForceClose { reason, close_seq } => {
                assert_eq!(reason, "repeat");
                assert_eq!(close_seq, "\n```\n</think>\n");
            }
            other => panic!("expected ForceClose, got {other:?}"),
        }
    }

    #[test]
    fn codeblock_limit_triggers_force_close() {
        let mut g = ThreeStageThinkingGuard::new(
            ThinkGuardConfig::for_request(true, false, false, false, 4096, Some(2)),
            true,
        );
        assert_eq!(g.feed("```a```\n", 5), GuardAction::Continue);
        match g.feed("```b```\n", 5) {
            GuardAction::ForceClose { reason, close_seq } => {
                assert_eq!(reason, "codeblocks");
                assert_eq!(close_seq, "\n</think>\n");
            }
            other => panic!("expected ForceClose, got {other:?}"),
        }
    }

    #[test]
    fn already_closed_think_is_noop() {
        let mut g = ThreeStageThinkingGuard::new(
            ThinkGuardConfig::for_request(true, false, false, false, 4096, Some(1)),
            false,
        );
        assert_eq!(g.feed("<think>short</think>answer", 5), GuardAction::Continue);
        assert!(g.think_closed());
        assert_eq!(g.feed(&"z".repeat(300), 100), GuardAction::Continue);
    }

    #[test]
    fn unified_stop_state_first_writer_wins() {
        let mut g = ThreeStageThinkingGuard::new(
            ThinkGuardConfig::for_request(true, false, false, false, 4096, None),
            false,
        );
        assert!(g.transition_stop(StopState::UserStop));
        assert!(!g.transition_stop(StopState::MaxTokens));
        assert_eq!(g.stop_state(), &StopState::UserStop);
    }

    #[test]
    fn split_close_tag_and_large_think_tail_scan() {
        let mut g = ThreeStageThinkingGuard::new(
            ThinkGuardConfig::for_request(true, false, false, false, 65536, Some(10)),
            true,
        );
        let chunk = "reasoning token stream alpha beta gamma delta ";
        for _ in 0..700 {
            assert_eq!(g.feed(chunk, 8), GuardAction::Continue);
        }
        assert_eq!(g.feed("</thi", 1), GuardAction::Continue);
        assert!(!g.think_closed());
        assert_eq!(g.feed("nk>final", 2), GuardAction::Continue);
        assert!(g.think_closed());
    }
}
