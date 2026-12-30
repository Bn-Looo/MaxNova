//! Scenario-adaptive auto policy selector & hardware tier classification.
//! Ported from `nova_auto_policy.py` and `detect_hardware_tier()` in `mte_server.py`.

use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::Path;

pub const DUAL_GGUF_VRAM_FLOOR_MIB: u32 = 1536;
pub const BASALT_VRAM_FLOOR_MIB: u32 = 1024;
pub const DEFAULT_SAFETY_BUFFER_MIB: u32 = 256;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutoPolicyInput {
    pub requested_mode: String,
    pub model_format: String,
    pub loaded_mode: String,
    pub egpu_available: bool,
    pub egpu_free_mib: u32,
    pub prompt_tokens: usize,
    pub repetition_ratio: f64,
    pub temperature: f64,
    pub serve_allow_mtp: bool,
    pub serve_allow_dual_mtp: bool,
    pub safety_buffer_mib: u32,
}

impl Default for AutoPolicyInput {
    fn default() -> Self {
        Self {
            requested_mode: "auto".into(),
            model_format: "gguf".into(),
            loaded_mode: String::new(),
            egpu_available: false,
            egpu_free_mib: 0,
            prompt_tokens: 0,
            repetition_ratio: 0.0,
            temperature: 0.7,
            serve_allow_mtp: false,
            serve_allow_dual_mtp: false,
            safety_buffer_mib: DEFAULT_SAFETY_BUFFER_MIB,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AutoPolicyDecision {
    pub mode: String,
    pub overridden: bool,
    pub should_switch: bool,
    pub recommended_mtp: u8,
    pub recommended_lookup: bool,
    pub vram_guard_ok: bool,
    pub reason: String,
}

/// Fast heuristic estimating repeated n-gram fraction in a prompt (0.0..=1.0).
pub fn estimate_repetition_ratio(text: &str, ngram: usize) -> f64 {
    let chars: Vec<char> = text.chars().collect();
    if ngram == 0 || chars.len() < ngram * 2 {
        return 0.0;
    }
    let step = (ngram / 2).max(1);
    let limit = (chars.len() - ngram + 1).min(4096);
    let mut seen: HashSet<String> = HashSet::new();
    let mut total = 0u64;
    let mut dup = 0u64;
    let mut i = 0;
    while i < limit {
        let g: String = chars[i..i + ngram].iter().collect();
        total += 1;
        if !seen.insert(g) {
            dup += 1;
        }
        i += step;
    }
    if total == 0 {
        0.0
    } else {
        ((dup as f64 / total as f64) * 10000.0).round() / 10000.0
    }
}

pub fn select_auto_policy(inp: &AutoPolicyInput) -> AutoPolicyDecision {
    let req = inp.requested_mode.trim().to_ascii_lowercase();
    let fmt = inp.model_format.trim().to_ascii_lowercase();
    let loaded = inp.loaded_mode.trim().to_ascii_lowercase();
    let free = inp.egpu_free_mib;
    let buf = inp.safety_buffer_mib;
    let is_greedy = inp.temperature <= 1e-6;

    let mtp_hint = |target: &str| -> u8 {
        if target == "egpu" {
            return 0;
        }
        if target == "dual_gguf" && !(inp.serve_allow_mtp && inp.serve_allow_dual_mtp) {
            return 0;
        }
        if target == "igpu" && !inp.serve_allow_mtp {
            return 0;
        }
        if !is_greedy {
            return 2;
        }
        if inp.repetition_ratio >= 0.25 {
            return 4;
        }
        if inp.prompt_tokens >= 8192 {
            return 2;
        }
        3
    };

    // Never override an explicit user mode.
    if matches!(req.as_str(), "igpu" | "dual_gguf" | "egpu") {
        let vram_ok = match req.as_str() {
            "dual_gguf" => inp.egpu_available && free >= DUAL_GGUF_VRAM_FLOOR_MIB,
            "egpu" => inp.egpu_available && free >= BASALT_VRAM_FLOOR_MIB,
            _ => true,
        };
        return AutoPolicyDecision {
            mode: req.clone(),
            overridden: false,
            should_switch: loaded != req,
            recommended_mtp: mtp_hint(&req),
            recommended_lookup: inp.repetition_ratio >= 0.15 && req != "egpu",
            vram_guard_ok: vram_ok,
            reason: "explicit_user_mode_preserved".into(),
        };
    }

    if fmt == "basalt" {
        let can_egpu = inp.egpu_available && free >= BASALT_VRAM_FLOOR_MIB.saturating_add(buf);
        if can_egpu {
            return AutoPolicyDecision {
                mode: "egpu".into(),
                overridden: true,
                should_switch: loaded != "egpu",
                recommended_mtp: 0,
                recommended_lookup: false,
                vram_guard_ok: true,
                reason: "basalt_auto_egpu_within_vram_guard".into(),
            };
        }
        return AutoPolicyDecision {
            mode: "igpu".into(),
            overridden: true,
            should_switch: loaded != "igpu",
            recommended_mtp: mtp_hint("igpu"),
            recommended_lookup: inp.repetition_ratio >= 0.15,
            vram_guard_ok: false,
            reason: "basalt_vram_below_floor_fallback_igpu".into(),
        };
    }

    let dual_safe = inp.egpu_available && free >= DUAL_GGUF_VRAM_FLOOR_MIB.saturating_add(buf);
    let dual_hard_ok = inp.egpu_available && free >= DUAL_GGUF_VRAM_FLOOR_MIB;

    if loaded == "dual_gguf" && dual_hard_ok {
        return AutoPolicyDecision {
            mode: "dual_gguf".into(),
            overridden: true,
            should_switch: false,
            recommended_mtp: mtp_hint("dual_gguf"),
            recommended_lookup: inp.repetition_ratio >= 0.15,
            vram_guard_ok: true,
            reason: "keep_loaded_dual_gguf_avoid_reload".into(),
        };
    }
    if loaded == "igpu" && (!dual_safe || inp.prompt_tokens < 2048) {
        return AutoPolicyDecision {
            mode: "igpu".into(),
            overridden: true,
            should_switch: false,
            recommended_mtp: mtp_hint("igpu"),
            recommended_lookup: inp.repetition_ratio >= 0.15,
            vram_guard_ok: true,
            reason: "keep_loaded_igpu_avoid_reload".into(),
        };
    }
    if dual_safe {
        return AutoPolicyDecision {
            mode: "dual_gguf".into(),
            overridden: true,
            should_switch: loaded != "dual_gguf",
            recommended_mtp: mtp_hint("dual_gguf"),
            recommended_lookup: inp.repetition_ratio >= 0.15,
            vram_guard_ok: true,
            reason: "gguf_auto_dual_within_vram_guard".into(),
        };
    }
    AutoPolicyDecision {
        mode: "igpu".into(),
        overridden: true,
        should_switch: loaded != "igpu",
        recommended_mtp: mtp_hint("igpu"),
        recommended_lookup: inp.repetition_ratio >= 0.15,
        vram_guard_ok: true,
        reason: "gguf_auto_igpu_vram_guard_or_no_egpu".into(),
    }
}

/// Resolve GGUF execution mode (`dual_gguf` vs `igpu`) matching `mte_server.py::resolve_gguf_mode`.
pub fn resolve_gguf_mode(
    requested_mode: &str,
    model_path: &str,
    dual_gguf_pref: &str,
    egpu_available: bool,
    egpu_free_mib: u32,
    cuda_tail_available: bool,
    max_ctx: Option<u32>,
) -> &'static str {
    if !model_path.to_ascii_lowercase().ends_with(".gguf") {
        return if requested_mode == "egpu" { "egpu" } else { "igpu" };
    }
    let pref = dual_gguf_pref.trim().to_ascii_lowercase();
    if pref == "igpu" || (requested_mode == "igpu" && pref == "igpu") {
        return "igpu";
    }
    if pref == "auto" {
        if let Some(ctx) = max_ctx {
            if ctx > 65536 {
                return "igpu";
            }
        }
    }
    if matches!(pref.as_str(), "auto" | "dual")
        && egpu_available
        && cuda_tail_available
        && egpu_free_mib >= 2048
    {
        return "dual_gguf";
    }
    "igpu"
}

/// Choose adaptive drafter id for `maxnova-igpu-engine.exe`:
/// Verified on 8060S ABBA:
/// - `<think>` long-thinking (`enable_thinking=true`) -> `2` (DFlash2 Q8 + draft hipGraph + verify_graph, 89+ tok/s)
/// - non-thinking stochastic prose (`!enable_thinking && sample && temp >= 0.3`) -> `4` (MTP+ngram chain, 57-60+ tok/s)
/// - greedy / low-temp -> `2` (DFlash2 Q8 + hipGraph, 115-168+ tok/s)
pub fn choose_fusion_drafter(draft_mode: &str, sample: bool, temp: f64, enable_thinking: bool) -> i32 {
    match draft_mode.trim().to_ascii_lowercase().as_str() {
        "off" | "0" => 0,
        "1" => 1,
        "dflash2" | "2" => 2,
        "3" => 3,
        "mtp" | "4" => 4,
        _ => {
            if enable_thinking {
                2
            } else if sample && temp >= 0.3 {
                4
            } else {
                2
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareTier {
    pub tier: String,
    pub label: String,
    pub ui_hint: String,
    pub dual_accepted: bool,
    pub igpu_name: String,
    pub egpu_present: bool,
    pub egpu_available: bool,
    pub egpu_free_mib: u32,
}

pub fn short_egpu_label(egpu_name: &str) -> String {
    if egpu_name.is_empty() {
        return "独显".into();
    }
    egpu_name
        .replace("NVIDIA GeForce ", "")
        .replace("NVIDIA ", "")
        .trim()
        .to_string()
}

pub fn short_igpu_label(igpu_name: &str) -> String {
    if igpu_name.is_empty() {
        return "8060S".into();
    }
    igpu_name
        .replace("AMD ", "")
        .replace("Radeon(TM) ", "Radeon ")
        .trim()
        .to_string()
}

pub fn backend_label(mode: &str, egpu_name: &str, igpu_name: &str) -> String {
    let eg = short_egpu_label(egpu_name);
    let ig = short_igpu_label(igpu_name);
    match mode {
        "dual_gguf" => format!("{eg} + {ig} 双卡合体 (.gguf)"),
        "egpu" => format!("{eg} + {ig}"),
        _ => {
            if ig.to_ascii_uppercase().starts_with("AMD") {
                ig
            } else {
                format!("AMD {ig}")
            }
        }
    }
}

pub fn detect_hardware_tier(
    igpu_name: &str,
    egpu_name: &str,
    egpu_present: bool,
    egpu_free_mib: u32,
    basalt_v17_exists: bool,
    v17_marker_path: Option<&Path>,
) -> HardwareTier {
    let egpu_available = egpu_present && egpu_free_mib >= BASALT_VRAM_FLOOR_MIB && basalt_v17_exists;
    let dual_accepted = std::env::var("MAXNOVA_DUAL_ACCEPTED").as_deref() == Ok("1")
        || v17_marker_path.map(|p| p.is_file()).unwrap_or(false)
        || egpu_available;
    let eg_short = short_egpu_label(egpu_name);
    let (tier, label, ui_hint) = if !egpu_present && !egpu_available {
        (
            "igpu_only",
            format!("纯核显 ({igpu_name})"),
            "纯核显模式 · 未连接显卡坞，插坞后自动识别双卡",
        )
    } else if dual_accepted && egpu_available {
        (
            "dual_accepted",
            format!("双卡 v17 已验收 ({igpu_name} + {eg_short})"),
            "双卡已验收",
        )
    } else if egpu_available {
        (
            "dock_ready",
            format!("已连接显卡坞 ({eg_short}，双卡待验收)"),
            "已连接显卡坞 · 双卡待验收",
        )
    } else {
        (
            "dock_low_vram",
            format!("显卡坞可用但显存不足 ({eg_short})"),
            "显卡坞可用但显存不足",
        )
    };
    HardwareTier {
        tier: tier.into(),
        label,
        ui_hint: ui_hint.into(),
        dual_accepted,
        igpu_name: igpu_name.into(),
        egpu_present,
        egpu_available,
        egpu_free_mib,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_drafter_routing() {
        // Non-thinking stochastic prose -> MTP+ngram chain (4)
        assert_eq!(choose_fusion_drafter("auto", true, 0.7, false), 4);
        assert_eq!(choose_fusion_drafter("auto", true, 0.3, false), 4);
        // Thinking (<think>) keeps DFlash2 Q8 + verify_graph (2) even at temp=0.7
        assert_eq!(choose_fusion_drafter("auto", true, 0.7, true), 2);
        assert_eq!(choose_fusion_drafter("auto", false, 0.0, true), 2);
        // Greedy / low-temp -> DFlash2 (2)
        assert_eq!(choose_fusion_drafter("auto", true, 0.1, false), 2);
        assert_eq!(choose_fusion_drafter("auto", false, 0.0, false), 2);
        // Explicit override respected
        assert_eq!(choose_fusion_drafter("off", true, 0.7, false), 0);
        assert_eq!(choose_fusion_drafter("mtp", true, 0.7, true), 4);
    }

    #[test]
    fn auto_policy_respects_vram_and_explicit_modes() {
        let explicit = AutoPolicyInput {
            requested_mode: "igpu".into(),
            egpu_available: true,
            egpu_free_mib: 12000,
            ..Default::default()
        };
        let d = select_auto_policy(&explicit);
        assert_eq!(d.mode, "igpu");
        assert!(!d.overridden);

        let fallback = AutoPolicyInput {
            requested_mode: "auto".into(),
            model_format: "basalt".into(),
            egpu_available: true,
            egpu_free_mib: 900,
            ..Default::default()
        };
        let d2 = select_auto_policy(&fallback);
        assert_eq!(d2.mode, "igpu");
        assert!(!d2.vram_guard_ok);
    }
}
