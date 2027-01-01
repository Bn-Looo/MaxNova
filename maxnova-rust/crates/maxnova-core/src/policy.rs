//! Scenario-adaptive auto policy selector & hardware tier classification.
//! Ported from `nova_auto_policy.py` and `detect_hardware_tier()` in `mte_server.py`.

use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::Path;

pub const DUAL_GGUF_VRAM_FLOOR_MIB: u32 = 1536;
pub const ABSOLUTE_VRAM_FLOOR_MIB: u32 = 1024;
pub const BASALT_VRAM_FLOOR_MIB: u32 = 1536;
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

/// Budget result is deliberately separate from successful allocation and
/// device acceptance. Unknown is never considered safe.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum BudgetVerdict { Unknown, Insufficient, WithinBudget }

/// Required bytes must come from a backend estimate (weights + KV + workspace
/// + draft + vision); never substitute on-disk file length for that estimate.
pub fn admit_memory_budget(available_bytes: Option<u64>, required_bytes: Option<u64>,
    reserve_bytes: u64) -> BudgetVerdict {
    match (available_bytes, required_bytes) {
        (Some(available), Some(required)) if required > 0 => {
            match required.checked_add(reserve_bytes) {
                Some(total) if total <= available => BudgetVerdict::WithinBudget,
                _ => BudgetVerdict::Insufficient,
            }
        }
        _ => BudgetVerdict::Unknown,
    }
}

/// Resolve a requested model without silently substituting another model or format.
pub fn plan_model_route(
    requested_mode: &str,
    model_path: &str,
    egpu_available: bool,
    free_mib: u32,
    cuda_tail_available: bool,
    requested_reserve_mib: u32,
) -> Result<&'static str, String> {
    let mode = requested_mode.trim().to_ascii_lowercase();
    if crate::models::is_verified_qwen4_exl3_dir(Path::new(model_path)) {
        return if matches!(mode.as_str(), "auto" | "igpu" | "amd" | "exl3") {
            Ok("exl3")
        } else {
            Err(DualUnavailableReason::UnsupportedFormatExl3.message_zh())
        };
    }
    let format = Path::new(model_path).extension()
        .and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
    let floor = requested_reserve_mib.max(BASALT_VRAM_FLOOR_MIB);
    let eg_ok = egpu_available && free_mib >= floor;
    match (format.as_str(), mode.as_str()) {
        ("basalt", "auto" | "egpu" | "nvidia" | "dual") if eg_ok => Ok("egpu"),
        ("basalt", "auto" | "egpu" | "nvidia" | "dual") =>
            Err(format!("选定 .basalt 模型需要可用独显与至少 {floor} MiB 空闲显存；不会自动更换模型")),
        ("gguf" | "hgn", "auto" | "igpu" | "amd") => Ok("igpu"),
        ("gguf", "dual_gguf") if eg_ok && cuda_tail_available => Ok("dual_gguf"),
        ("gguf", "dual_gguf") =>
            Err(format!("双卡 GGUF 缺少可用 CUDA tail 或至少 {floor} MiB 空闲显存")),
        ("exl3" | "safetensors", _) =>
            Err(if format == "exl3" {
                DualUnavailableReason::UnsupportedFormatExl3.message_zh()
            } else {
                "该模型格式尚未完成原生推理验收".into()
            }),
        _ => Err(format!("模型格式 .{format} 不支持所选模式 {mode}，请显式选择兼容模式")),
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

    if !matches!(fmt.as_str(), "gguf" | "hgn" | "basalt" | "exl3") {
        return AutoPolicyDecision {
            mode: req.clone(), overridden: false, should_switch: false,
            recommended_mtp: 0, recommended_lookup: false, vram_guard_ok: false,
            reason: "unsupported_model_format".into(),
        };
    }
    if matches!((req.as_str(), fmt.as_str()),
        ("igpu" | "dual_gguf", "basalt") | ("egpu", "gguf" | "hgn") | ("dual_gguf", "hgn")) {
        return AutoPolicyDecision {
            mode: req.clone(), overridden: false, should_switch: false,
            recommended_mtp: 0, recommended_lookup: false, vram_guard_ok: false,
            reason: "incompatible_mode_for_requested_model".into(),
        };
    }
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
            mode: "egpu".into(),
            overridden: false,
            should_switch: false,
            recommended_mtp: 0,
            recommended_lookup: false,
            vram_guard_ok: false,
            reason: "basalt_vram_below_floor_keep_model_block_start".into(),
        };
    }

    // Auto keeps the chosen GGUF/HGN on the existing verified single-AMD path.
    // Dual dispatch requires an explicit backend capability/quality receipt.

    AutoPolicyDecision {
        mode: "igpu".into(),
        overridden: true,
        should_switch: loaded != "igpu",
        recommended_mtp: mtp_hint("igpu"),
        recommended_lookup: inp.repetition_ratio >= 0.15,
        vram_guard_ok: true,
        reason: "gguf_auto_verified_igpu_path".into(),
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
    if pref == "igpu" || matches!(requested_mode.trim().to_ascii_lowercase().as_str(), "igpu" | "amd") {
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
        return "核显未知".into();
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
        "exl3" => format!("AMD {ig} · 原生 EXL3 (gfx1151)"),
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
    // Existing legacy marker/env lacks a bound GPU UUID, engine digest and
    // quality receipt. Device availability is not evidence of acceptance.
    // Until the verified receipt protocol is wired, report ready-but-unverified.
    let _ = v17_marker_path;
    let dual_accepted = false;
    let eg_short = short_egpu_label(egpu_name);
    let (tier, label, ui_hint) = if !egpu_present && !egpu_available {
        (
            "igpu_only",
            format!("纯核显 ({igpu_name})"),
            "纯核显模式 · 未连接独显/显卡坞，插坞后自动识别双卡",
        )
    } else if dual_accepted && egpu_available {
        (
            "dual_accepted",
            format!("双卡已验收 ({igpu_name} + {eg_short})"),
            "双卡已验收",
        )
    } else if egpu_available {
        (
            "dock_ready",
            format!("已检测到独显 ({eg_short}，双卡待验收)"),
            "已检测到独显 · 双卡待验收",
        )
    } else {
        (
            "dock_low_vram",
            format!("独显暂不可用或资源不足 ({eg_short})"),
            "独显暂不可用 · 请检查后端与剩余显存",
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

/// Explicit machine-readable reason why Dual-GPU mode cannot be used.
/// Never silently fall back to pure iGPU while displaying Dual in the UI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DualUnavailableReason {
    NoDiscreteGpu,
    TelemetryUnavailable,
    VramBelowLaunchFloor { free_mib: u32, required_mib: u32 },
    UnsupportedFormatExl3,
    UnsupportedFormat { format: String },
    ContextExceedsDualEnvelope { ctx_tokens: u32, max_dual_ctx: u32 },
    MissingCudaRuntimeDlls { missing: Vec<String> },
    HardwareQualificationHold,
    DualNotVerifiedFaster,
}

impl DualUnavailableReason {
    pub fn message_zh(&self) -> String {
        match self {
            Self::NoDiscreteGpu => "未检测到独显/显卡坞，当前仅可使用 AMD 纯核显模式".into(),
            Self::TelemetryUnavailable => {
                "独显遥测未就绪，无法确认显存保护线与设备身份，暂不启用双卡模式".into()
            }
            Self::VramBelowLaunchFloor { free_mib, required_mib } => format!(
                "独显空闲显存 {free_mib} MiB 低于双卡启动保护线 {required_mib} MiB，暂不启用双卡模式"
            ),
            Self::UnsupportedFormatExl3 => {
                "当前 EXL3 格式仅支持 AMD 纯核显原生加速；如需双卡协同请选用 Basalt 或已验证的 GGUF 模型".into()
            }
            Self::UnsupportedFormat { format } => {
                format!("当前模型格式 .{format} 尚未支持双卡协同，请选择纯核显兼容路径")
            }
            Self::ContextExceedsDualEnvelope { ctx_tokens, max_dual_ctx } => format!(
                "当前上下文 {ctx_tokens} 超过双卡验证上限 {max_dual_ctx}，纯核显统一内存路径更稳且容量更大"
            ),
            Self::MissingCudaRuntimeDlls { missing } => format!(
                "双卡运行库不完整，缺少：{}；请先补齐运行库再启用双卡模式",
                missing.join(", ")
            ),
            Self::HardwareQualificationHold => {
                "双卡 GGUF 真实硬件资格门仍为 HOLD，须完成真机验证后方可启用".into()
            }
            Self::DualNotVerifiedFaster => {
                "双卡收益未完成本机验收，默认推荐使用已验证的纯核显模式".into()
            }
        }
    }
}

/// Only two user-facing compute modes exist in the UI: pure iGPU and Dual-GPU.
/// The `dual_gguf` twin backend stays an internal implementation detail.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UserFacingMode {
    Igpu,
    Dual,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SmartDispatchInput {
    pub model_format: String,
    pub ctx_tokens: u32,
    pub egpu_present: bool,
    pub egpu_telemetry_ok: bool,
    pub egpu_free_mib: u32,
    pub vram_floor_mib: u32,
    pub dual_verified_faster: bool,
    pub cuda_tail_available: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SmartDispatchRecommendation {
    pub recommended_mode: UserFacingMode,
    /// Internal backend route (`"igpu"`, `"exl3"`, `"dual_gguf"`, `"egpu"`).
    /// Never expose `"dual_gguf"` as a 3rd mode selector in the UI.
    pub internal_backend: String,
    pub show_dgpu_metrics: bool,
    pub dual_eligible: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dual_unavailable_reason: Option<DualUnavailableReason>,
    pub reason_zh: String,
}

/// Smart iGPU vs Dual-GPU switching policy.
/// Recommends Dual ONLY when a compatible dGPU is present, telemetry is fresh,
/// free VRAM meets the floor, context fits the dual envelope, AND dual mode is
/// verified faster & compatible.
pub fn smart_dispatch_recommendation(inp: &SmartDispatchInput) -> SmartDispatchRecommendation {
    let fmt = inp.model_format.trim().to_ascii_lowercase();
    let floor = inp.vram_floor_mib.max(BASALT_VRAM_FLOOR_MIB);
    let show_dgpu = inp.egpu_present;

    if !inp.egpu_present {
        let internal = if fmt == "exl3" { "exl3" } else { "igpu" };
        let reason = DualUnavailableReason::NoDiscreteGpu;
        return SmartDispatchRecommendation {
            recommended_mode: UserFacingMode::Igpu,
            internal_backend: internal.into(),
            show_dgpu_metrics: false,
            dual_eligible: false,
            reason_zh: "未检测到独显/显卡坞，已自动保持纯核显模式并隐藏独显指标".into(),
            dual_unavailable_reason: Some(reason),
        };
    }

    if fmt == "exl3" {
        let reason = DualUnavailableReason::UnsupportedFormatExl3;
        return SmartDispatchRecommendation {
            recommended_mode: UserFacingMode::Igpu,
            internal_backend: "exl3".into(),
            show_dgpu_metrics: show_dgpu,
            dual_eligible: false,
            reason_zh: reason.message_zh(),
            dual_unavailable_reason: Some(reason),
        };
    }

    if !inp.egpu_telemetry_ok {
        let reason = DualUnavailableReason::TelemetryUnavailable;
        return SmartDispatchRecommendation {
            recommended_mode: UserFacingMode::Igpu,
            internal_backend: "igpu".into(),
            show_dgpu_metrics: show_dgpu,
            dual_eligible: false,
            reason_zh: reason.message_zh(),
            dual_unavailable_reason: Some(reason),
        };
    }

    if inp.egpu_free_mib < floor {
        let reason = DualUnavailableReason::VramBelowLaunchFloor {
            free_mib: inp.egpu_free_mib,
            required_mib: floor,
        };
        return SmartDispatchRecommendation {
            recommended_mode: UserFacingMode::Igpu,
            internal_backend: "igpu".into(),
            show_dgpu_metrics: show_dgpu,
            dual_eligible: false,
            reason_zh: reason.message_zh(),
            dual_unavailable_reason: Some(reason),
        };
    }

    if fmt == "basalt" {
        if inp.dual_verified_faster {
            return SmartDispatchRecommendation {
                recommended_mode: UserFacingMode::Dual,
                internal_backend: "egpu".into(),
                show_dgpu_metrics: true,
                dual_eligible: true,
                dual_unavailable_reason: None,
                reason_zh: "已检测到兼容独显且 .basalt 双卡路径已验收，推荐使用双卡模式".into(),
            };
        }
        return SmartDispatchRecommendation {
            recommended_mode: UserFacingMode::Dual,
            internal_backend: "egpu".into(),
            show_dgpu_metrics: true,
            dual_eligible: true,
            dual_unavailable_reason: None,
            reason_zh: ".basalt 模型需要独显路径，当前显存满足保护线（性能待本机复验）".into(),
        };
    }

    if fmt == "gguf" {
        if inp.ctx_tokens > 65_536 {
            let reason = DualUnavailableReason::ContextExceedsDualEnvelope {
                ctx_tokens: inp.ctx_tokens,
                max_dual_ctx: 65_536,
            };
            return SmartDispatchRecommendation {
                recommended_mode: UserFacingMode::Igpu,
                internal_backend: "igpu".into(),
                show_dgpu_metrics: show_dgpu,
                dual_eligible: false,
                reason_zh: reason.message_zh(),
                dual_unavailable_reason: Some(reason),
            };
        }
        if inp.cuda_tail_available && inp.dual_verified_faster {
            return SmartDispatchRecommendation {
                recommended_mode: UserFacingMode::Dual,
                internal_backend: "dual_gguf".into(),
                show_dgpu_metrics: true,
                dual_eligible: true,
                dual_unavailable_reason: None,
                reason_zh: "已确认双卡 GGUF 更快且兼容，推荐使用双卡模式".into(),
            };
        }
        let reason = if inp.cuda_tail_available {
            DualUnavailableReason::DualNotVerifiedFaster
        } else {
            DualUnavailableReason::HardwareQualificationHold
        };
        return SmartDispatchRecommendation {
            recommended_mode: UserFacingMode::Igpu,
            internal_backend: "igpu".into(),
            show_dgpu_metrics: show_dgpu,
            dual_eligible: inp.cuda_tail_available,
            reason_zh: reason.message_zh(),
            dual_unavailable_reason: Some(reason),
        };
    }

    let reason = DualUnavailableReason::UnsupportedFormat { format: fmt };
    SmartDispatchRecommendation {
        recommended_mode: UserFacingMode::Igpu,
        internal_backend: "igpu".into(),
        show_dgpu_metrics: show_dgpu,
        dual_eligible: false,
        reason_zh: reason.message_zh(),
        dual_unavailable_reason: Some(reason),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_dispatch_hides_dgpu_when_unplugged_and_keeps_two_modes() {
        let unplugged = smart_dispatch_recommendation(&SmartDispatchInput {
            model_format: "gguf".into(),
            ctx_tokens: 32_768,
            egpu_present: false,
            egpu_telemetry_ok: false,
            egpu_free_mib: 0,
            vram_floor_mib: 1536,
            dual_verified_faster: true,
            cuda_tail_available: true,
        });
        assert_eq!(unplugged.recommended_mode, UserFacingMode::Igpu);
        assert!(!unplugged.show_dgpu_metrics);
        assert_eq!(unplugged.internal_backend, "igpu");

        // Plugged but unverified -> still recommends iGPU, shows dGPU metrics.
        let unverified = smart_dispatch_recommendation(&SmartDispatchInput {
            model_format: "gguf".into(),
            ctx_tokens: 32_768,
            egpu_present: true,
            egpu_telemetry_ok: true,
            egpu_free_mib: 12000,
            vram_floor_mib: 1536,
            dual_verified_faster: false,
            cuda_tail_available: true,
        });
        assert_eq!(unverified.recommended_mode, UserFacingMode::Igpu);
        assert!(unverified.show_dgpu_metrics);
        assert!(unverified.dual_eligible);

        // Plugged, verified faster, GGUF <= 64K -> Dual (internal dual_gguf, NOT 3rd mode).
        let dual = smart_dispatch_recommendation(&SmartDispatchInput {
            model_format: "gguf".into(),
            ctx_tokens: 32_768,
            egpu_present: true,
            egpu_telemetry_ok: true,
            egpu_free_mib: 12000,
            vram_floor_mib: 1536,
            dual_verified_faster: true,
            cuda_tail_available: true,
        });
        assert_eq!(dual.recommended_mode, UserFacingMode::Dual);
        assert_eq!(dual.internal_backend, "dual_gguf");
        assert!(dual.show_dgpu_metrics);

        // Plugged, verified, GGUF > 64K -> iGPU unified memory.
        let long_ctx = smart_dispatch_recommendation(&SmartDispatchInput {
            model_format: "gguf".into(),
            ctx_tokens: 131_072,
            egpu_present: true,
            egpu_telemetry_ok: true,
            egpu_free_mib: 12000,
            vram_floor_mib: 1536,
            dual_verified_faster: true,
            cuda_tail_available: true,
        });
        assert_eq!(long_ctx.recommended_mode, UserFacingMode::Igpu);
        assert_eq!(long_ctx.internal_backend, "igpu");
    }

    #[test]
    fn route_preserves_requested_format_and_vram_floor() {
        for free in [0, 1024, 1535] {
            assert!(plan_model_route("auto","a.basalt",true,free,true,1024).is_err());
        }
        assert_eq!(plan_model_route("auto","a.basalt",true,1536,true,1024).unwrap(), "egpu");
        assert!(plan_model_route("auto","a.basalt",true,1536,true,2048).is_err());
        assert_eq!(plan_model_route("auto","a.gguf",true,12000,true,1536).unwrap(), "igpu");
        assert_eq!(plan_model_route("dual_gguf","a.gguf",true,4096,true,1536).unwrap(), "dual_gguf");
        assert!(plan_model_route("dual_gguf","a.gguf",true,4096,false,1536).is_err());
        assert!(plan_model_route("egpu","a.gguf",true,4096,true,1536).is_err());
        assert!(plan_model_route("igpu","a.basalt",true,4096,true,1536).is_err());
        assert!(plan_model_route("auto","a.gguf.exe",true,4096,true,1536).is_err());
        assert!(plan_model_route("auto","a.exl3",true,4096,true,1536).is_err());
    }

    #[test]
    fn actual_budget_uses_required_and_reserved_and_checks_overflow() {
        use BudgetVerdict::*;
        assert_eq!(admit_memory_budget(None,Some(10),2),Unknown);
        assert_eq!(admit_memory_budget(Some(20),None,2),Unknown);
        assert_eq!(admit_memory_budget(Some(20),Some(0),2),Unknown);
        assert_eq!(admit_memory_budget(Some(20),Some(18),2),WithinBudget);
        assert_eq!(admit_memory_budget(Some(19),Some(18),2),Insufficient);
        assert_eq!(admit_memory_budget(Some(u64::MAX),Some(u64::MAX),1),Insufficient);
    }

    #[test]
    fn hardware_available_is_not_verified() {
        let h = detect_hardware_tier("", "RTX 5070 Ti", true, 10000, true, None);
        assert!(h.egpu_available);
        assert!(!h.dual_accepted);
        assert_eq!(h.tier, "dock_ready");
        assert_eq!(short_igpu_label(""), "核显未知");
    }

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
        assert_eq!(d2.mode, "egpu");
        assert!(!d2.should_switch);
        assert!(!d2.vram_guard_ok);
    }

    #[test]
    fn exl3_and_unavailable_reasons_return_plain_chinese() {
        let exl3 = smart_dispatch_recommendation(&SmartDispatchInput {
            model_format: "exl3".into(),
            ctx_tokens: 32_768,
            egpu_present: true,
            egpu_telemetry_ok: true,
            egpu_free_mib: 12000,
            vram_floor_mib: 1536,
            dual_verified_faster: true,
            cuda_tail_available: true,
        });
        assert_eq!(exl3.recommended_mode, UserFacingMode::Igpu);
        assert!(!exl3.dual_eligible);
        assert_eq!(
            exl3.dual_unavailable_reason,
            Some(DualUnavailableReason::UnsupportedFormatExl3)
        );
        assert!(exl3.reason_zh.contains("EXL3") && exl3.reason_zh.contains("Basalt"));

        let err = plan_model_route("auto", "foo.exl3", true, 12000, true, 1536).unwrap_err();
        assert!(err.contains("EXL3") && err.contains("纯核显"));

        let low = smart_dispatch_recommendation(&SmartDispatchInput {
            model_format: "gguf".into(),
            ctx_tokens: 32_768,
            egpu_present: true,
            egpu_telemetry_ok: true,
            egpu_free_mib: 1100,
            vram_floor_mib: 1536,
            dual_verified_faster: true,
            cuda_tail_available: true,
        });
        assert_eq!(
            low.dual_unavailable_reason,
            Some(DualUnavailableReason::VramBelowLaunchFloor {
                free_mib: 1100,
                required_mib: 1536,
            })
        );
        assert!(low.reason_zh.contains("1100") && low.reason_zh.contains("1536"));

        let dll_msg = DualUnavailableReason::MissingCudaRuntimeDlls {
            missing: vec!["cudart64_13.dll".into()],
        }
        .message_zh();
        assert!(dll_msg.contains("cudart64_13.dll"));
    }
}
