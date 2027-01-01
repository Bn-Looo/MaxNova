//! Full-platform hardware profile matrix and safe memory budget auto-scaler.
//! Covers AMD Ryzen AI Max (385/388/390/395) / Radeon 8060S-class APUs across
//! 32/64/96/128 GB unified memory and NVIDIA RTX 5050–5090 (Desktop/Laptop,
//! Internal/eGPU). ZERO hardcoded single-machine defaults.

use serde::{Deserialize, Serialize};

pub const GIB: u64 = 1 << 30;
pub const MIB: u64 = 1 << 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApuSku {
    RyzenAiMax385,
    RyzenAiMaxPlus388,
    RyzenAiMax390,
    RyzenAiMaxPlus395,
    Radeon8060S,
    Radeon8050S,
    Radeon8040S,
    GenericAmdIgpu,
    Unknown,
}

impl ApuSku {
    pub fn display_name(self) -> &'static str {
        match self {
            Self::RyzenAiMax385 => "AMD Ryzen AI Max 385",
            Self::RyzenAiMaxPlus388 => "AMD Ryzen AI Max+ 388",
            Self::RyzenAiMax390 => "AMD Ryzen AI Max 390",
            Self::RyzenAiMaxPlus395 => "AMD Ryzen AI Max+ 395",
            Self::Radeon8060S => "AMD Radeon 8060S",
            Self::Radeon8050S => "AMD Radeon 8050S",
            Self::Radeon8040S => "AMD Radeon 8040S",
            Self::GenericAmdIgpu => "AMD Radeon iGPU",
            Self::Unknown => "Unknown APU/iGPU",
        }
    }

    pub fn is_strix_halo_class(self) -> bool {
        matches!(
            self,
            Self::RyzenAiMax385
                | Self::RyzenAiMaxPlus388
                | Self::RyzenAiMax390
                | Self::RyzenAiMaxPlus395
                | Self::Radeon8060S
                | Self::Radeon8050S
                | Self::Radeon8040S
        )
    }
}

/// Classify APU/iGPU SKU from real runtime CPU/adapter strings without false
/// positives (e.g. "3955" or "3950" will not match Max+ 395).
pub fn classify_apu_sku(cpu_name: &str, igpu_name: &str) -> ApuSku {
    let cpu_low = cpu_name.to_ascii_lowercase();
    let gpu_low = igpu_name.to_ascii_lowercase();
    let has_token = |hay: &str, tok: &str| {
        hay.split(|c: char| !c.is_ascii_alphanumeric())
            .any(|t| t == tok)
    };
    let is_amd_cpu = cpu_low.contains("amd") || cpu_low.contains("ryzen");
    if is_amd_cpu && cpu_low.contains("max") {
        let mut hits = Vec::new();
        if has_token(&cpu_low, "385") {
            hits.push(ApuSku::RyzenAiMax385);
        }
        if has_token(&cpu_low, "388") {
            hits.push(ApuSku::RyzenAiMaxPlus388);
        }
        if has_token(&cpu_low, "390") {
            hits.push(ApuSku::RyzenAiMax390);
        }
        if has_token(&cpu_low, "395") {
            hits.push(ApuSku::RyzenAiMaxPlus395);
        }
        if hits.len() == 1 {
            return hits[0];
        }
    }
    if gpu_low.contains("8060s") {
        return ApuSku::Radeon8060S;
    }
    if gpu_low.contains("8050s") {
        return ApuSku::Radeon8050S;
    }
    if gpu_low.contains("8040s") {
        return ApuSku::Radeon8040S;
    }
    if gpu_low.contains("amd") || gpu_low.contains("radeon") {
        return ApuSku::GenericAmdIgpu;
    }
    ApuSku::Unknown
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RamTier {
    #[serde(rename = "32g")]
    G32,
    #[serde(rename = "64g")]
    G64,
    #[serde(rename = "96g")]
    G96,
    #[serde(rename = "128g")]
    G128,
    #[serde(rename = "unknown")]
    Unknown,
}

impl RamTier {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::G32 => "32g",
            Self::G64 => "64g",
            Self::G96 => "96g",
            Self::G128 => "128g",
            Self::Unknown => "unknown",
        }
    }

    pub fn from_gib(gib: f64) -> Self {
        if !gib.is_finite() || gib <= 0.0 {
            Self::Unknown
        } else if gib >= 112.0 {
            Self::G128
        } else if gib >= 80.0 {
            Self::G96
        } else if gib >= 44.0 {
            Self::G64
        } else {
            Self::G32
        }
    }

    pub fn default_os_reserve_bytes(self) -> u64 {
        match self {
            Self::G128 => 12 * GIB,
            Self::G96 => 10 * GIB,
            Self::G64 => 8 * GIB,
            Self::G32 => 6 * GIB,
            Self::Unknown => 8 * GIB,
        }
    }

    pub fn default_kv_l1_mib(self) -> u32 {
        match self {
            Self::G128 => 8192,
            Self::G96 => 4096,
            Self::G64 => 512,
            Self::G32 | Self::Unknown => 128,
        }
    }

    pub fn default_max_concurrency(self) -> u32 {
        match self {
            Self::G128 => 16,
            Self::G96 => 8,
            Self::G64 => 2,
            Self::G32 | Self::Unknown => 1,
        }
    }

    pub fn default_max_ctx(self) -> u32 {
        match self {
            Self::G128 => 262_144,
            Self::G96 => 131_072,
            Self::G64 => 65_536,
            Self::G32 | Self::Unknown => 16_384,
        }
    }

    pub fn default_prefill_chunk(self) -> u32 {
        match self {
            Self::G128 => 2048,
            Self::G96 => 1024,
            Self::G64 => 1024,
            Self::G32 | Self::Unknown => 512,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuFormFactor {
    Desktop,
    Laptop,
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuAttachment {
    Internal,
    Egpu,
    Unplugged,
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Rtx50Sku {
    Rtx5050,
    Rtx5060,
    Rtx5060Ti,
    Rtx5070,
    Rtx5070Ti,
    Rtx5080,
    Rtx5090,
    Rtx5090D,
    OtherNvidia,
}

impl Rtx50Sku {
    pub fn canonical_label(self) -> &'static str {
        match self {
            Self::Rtx5050 => "RTX 5050",
            Self::Rtx5060 => "RTX 5060",
            Self::Rtx5060Ti => "RTX 5060 Ti",
            Self::Rtx5070 => "RTX 5070",
            Self::Rtx5070Ti => "RTX 5070 Ti",
            Self::Rtx5080 => "RTX 5080",
            Self::Rtx5090 => "RTX 5090",
            Self::Rtx5090D => "RTX 5090 D",
            Self::OtherNvidia => "NVIDIA GPU",
        }
    }
}

/// Classify NVIDIA RTX 50-series SKU & form factor from actual adapter name.
/// Does NOT hardcode VRAM size; callers must always use real driver VRAM counters.
pub fn classify_rtx50(adapter_name: &str) -> (Rtx50Sku, GpuFormFactor) {
    let low = adapter_name.to_ascii_lowercase();
    let form = if low.contains("laptop") || low.contains("mobile") || low.contains("max-q") {
        GpuFormFactor::Laptop
    } else if low.contains("nvidia") || low.contains("rtx") || low.contains("geforce") {
        GpuFormFactor::Desktop
    } else {
        GpuFormFactor::Unknown
    };
    let tokens: Vec<&str> = low
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| !t.is_empty())
        .collect();
    let has = |t: &str| tokens.contains(&t);
    let has_ti_after = |num: &str| {
        tokens
            .windows(2)
            .any(|w| w[0] == num && w[1] == "ti")
    };
    let has_d_after = |num: &str| {
        tokens
            .windows(2)
            .any(|w| w[0] == num && w[1] == "d")
    };

    let sku = if has_d_after("5090") || has("5090d") {
        Rtx50Sku::Rtx5090D
    } else if has("5090") {
        Rtx50Sku::Rtx5090
    } else if has("5080") {
        Rtx50Sku::Rtx5080
    } else if has_ti_after("5070") || has("5070ti") {
        Rtx50Sku::Rtx5070Ti
    } else if has("5070") {
        Rtx50Sku::Rtx5070
    } else if has_ti_after("5060") || has("5060ti") {
        Rtx50Sku::Rtx5060Ti
    } else if has("5060") {
        Rtx50Sku::Rtx5060
    } else if has("5050") {
        Rtx50Sku::Rtx5050
    } else {
        Rtx50Sku::OtherNvidia
    };
    (sku, form)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DgpuProfile {
    pub present: bool,
    pub sku: Rtx50Sku,
    pub form_factor: GpuFormFactor,
    pub attachment: GpuAttachment,
    pub adapter_name: String,
    pub compute_capability: String,
    pub vram_total_mib: Option<u32>,
    pub vram_free_mib: Option<u32>,
}

impl DgpuProfile {
    pub fn unplugged() -> Self {
        Self {
            present: false,
            sku: Rtx50Sku::OtherNvidia,
            form_factor: GpuFormFactor::Unknown,
            attachment: GpuAttachment::Unplugged,
            adapter_name: String::new(),
            compute_capability: String::new(),
            vram_total_mib: None,
            vram_free_mib: None,
        }
    }

    pub fn from_observed(
        adapter_name: &str,
        compute_capability: &str,
        vram_total_mib: Option<u32>,
        vram_free_mib: Option<u32>,
        attachment: GpuAttachment,
    ) -> Self {
        let (sku, form_factor) = classify_rtx50(adapter_name);
        Self {
            present: true,
            sku,
            form_factor,
            attachment,
            adapter_name: adapter_name.trim().to_string(),
            compute_capability: compute_capability.trim().to_string(),
            vram_total_mib,
            vram_free_mib,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub apu_sku: ApuSku,
    pub cpu_name: String,
    pub igpu_name: String,
    pub installed_ram_gib: f64,
    pub os_available_bytes: u64,
    pub ram_tier: RamTier,
    pub dgpu: DgpuProfile,
}

impl HardwareProfile {
    pub fn new(
        cpu_name: &str,
        igpu_name: &str,
        installed_ram_gib: f64,
        os_available_bytes: u64,
        dgpu: DgpuProfile,
    ) -> Self {
        let apu_sku = classify_apu_sku(cpu_name, igpu_name);
        let ram_tier = RamTier::from_gib(installed_ram_gib);
        Self {
            apu_sku,
            cpu_name: cpu_name.trim().to_string(),
            igpu_name: igpu_name.trim().to_string(),
            installed_ram_gib,
            os_available_bytes,
            ram_tier,
            dgpu,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpecMode {
    Off,
    Mtp,
    Dflash2,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BudgetRequest {
    pub model_size_bytes: u64,
    pub requested_ctx: u32,
    pub requested_concurrency: u32,
    pub requested_prefill_chunk: u32,
    pub requested_spec: SpecMode,
    /// Optional draft model footprint (0 for MTP / off).
    pub draft_model_bytes: u64,
    /// Approximate KV + GDN state bytes per token per slot. If 0, uses a
    /// conservative default suitable for 35B-class hybrid GDN+FullAttn models.
    pub kv_bytes_per_token_per_slot: u64,
}

impl BudgetRequest {
    pub fn for_model(model_size_bytes: u64) -> Self {
        Self {
            model_size_bytes,
            requested_ctx: 65_536,
            requested_concurrency: 1,
            requested_prefill_chunk: 1024,
            requested_spec: SpecMode::Dflash2,
            draft_model_bytes: 0,
            kv_bytes_per_token_per_slot: 0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SafeBudgetPlan {
    pub can_load: bool,
    pub ram_tier: RamTier,
    pub effective_ctx: u32,
    pub effective_concurrency: u32,
    pub effective_prefill_chunk: u32,
    pub effective_spec: SpecMode,
    pub kv_l1_mib: u32,
    pub reserve_bytes: u64,
    pub estimated_required_bytes: u64,
    pub headroom_bytes: i64,
    pub scaled_down: bool,
    pub adjustments: Vec<String>,
    pub refusal_reason: Option<String>,
}

const DEFAULT_KV_BYTES_PER_TOK_SLOT: u64 = 40 * 1024; // ~40 KiB/tok conservative for hybrid GDN+QSA
const DEFAULT_DFLASH2_BYTES: u64 = 1536 * MIB;
const MIN_SAFE_CTX: u32 = 4096;

fn estimate_workspace_bytes(prefill_chunk: u32, concurrency: u32) -> u64 {
    let base = 1024 * MIB;
    let chunk_ws = (prefill_chunk as u64).saturating_mul(1024 * 1024) / 2; // ~512 MiB @ 1024 chunk
    let slot_state = (concurrency as u64).saturating_mul(256 * MIB); // GDN recurrent + rollback state per slot
    base.saturating_add(chunk_ws).saturating_add(slot_state)
}

fn estimate_total_bytes(
    model_bytes: u64,
    draft_bytes: u64,
    kv_per_tok_slot: u64,
    ctx: u32,
    concurrency: u32,
    prefill_chunk: u32,
) -> u64 {
    let kv_bytes = kv_per_tok_slot
        .saturating_mul(ctx as u64)
        .saturating_mul(concurrency as u64);
    let ws = estimate_workspace_bytes(prefill_chunk, concurrency);
    model_bytes
        .saturating_add(draft_bytes)
        .saturating_add(kv_bytes)
        .saturating_add(ws)
}

/// Compute a safe unified-memory execution plan across 32/64/96/128 GB systems.
/// Always enforces `os_available_bytes` as the live hard ceiling so tight memory
/// on any tier gracefully scales down `ctx`/`concurrency`/`spec`/`prefill_chunk`
/// or cleanly refuses instead of crashing/OOMing.
pub fn compute_safe_budget_plan(hw: &HardwareProfile, req: &BudgetRequest) -> SafeBudgetPlan {
    let tier = hw.ram_tier;
    let reserve = tier.default_os_reserve_bytes();
    let kv_per_tok = if req.kv_bytes_per_token_per_slot > 0 {
        req.kv_bytes_per_token_per_slot
    } else {
        DEFAULT_KV_BYTES_PER_TOK_SLOT
    };

    let mut adjustments = Vec::new();
    let mut ctx = req.requested_ctx.max(MIN_SAFE_CTX);
    let mut conc = req.requested_concurrency.max(1);
    let mut prefill = req.requested_prefill_chunk.max(256);
    let mut spec = req.requested_spec;
    let mut kv_l1_mib = tier.default_kv_l1_mib();

    // Apply tier upper bounds first.
    let tier_ctx_cap = tier.default_max_ctx();
    if ctx > tier_ctx_cap {
        adjustments.push(format!(
            "ctx scaled {ctx} -> {tier_ctx_cap} ({} tier cap)",
            tier.as_str()
        ));
        ctx = tier_ctx_cap;
    }
    let tier_conc_cap = tier.default_max_concurrency();
    if conc > tier_conc_cap {
        adjustments.push(format!(
            "concurrency scaled {conc} -> {tier_conc_cap} ({} tier cap)",
            tier.as_str()
        ));
        conc = tier_conc_cap;
    }
    let tier_pf_cap = tier.default_prefill_chunk();
    if prefill > tier_pf_cap {
        adjustments.push(format!(
            "prefill_chunk scaled {prefill} -> {tier_pf_cap} ({} tier cap)",
            tier.as_str()
        ));
        prefill = tier_pf_cap;
    }

    let usable = hw.os_available_bytes.saturating_sub(reserve);
    let draft_cost = |s: SpecMode| -> u64 {
        match s {
            SpecMode::Dflash2 => {
                if req.draft_model_bytes > 0 {
                    req.draft_model_bytes
                } else {
                    DEFAULT_DFLASH2_BYTES
                }
            }
            SpecMode::Mtp | SpecMode::Off => 0,
        }
    };

    let fits = |c: u32, p: u32, pf: u32, s: SpecMode| -> (bool, u64) {
        let total = estimate_total_bytes(req.model_size_bytes, draft_cost(s), kv_per_tok, c, p, pf);
        (total <= usable, total)
    };

    // Step 1: reduce concurrency until it fits (or hits 1).
    while conc > 1 && !fits(ctx, conc, prefill, spec).0 {
        let next = (conc / 2).max(1);
        adjustments.push(format!("concurrency scaled {conc} -> {next} (memory budget)"));
        conc = next;
    }

    // Step 2: downgrade DFlash2 -> MTP (zero extra weight) if still over budget.
    if spec == SpecMode::Dflash2 && !fits(ctx, conc, prefill, spec).0 {
        adjustments.push("spec downgraded DFlash2 -> MTP (memory budget)".into());
        spec = SpecMode::Mtp;
    }

    // Step 3: step down prefill chunk to shrink workspace.
    for target_pf in [1024u32, 512, 256] {
        if prefill > target_pf && !fits(ctx, conc, prefill, spec).0 {
            adjustments.push(format!(
                "prefill_chunk scaled {prefill} -> {target_pf} (memory budget)"
            ));
            prefill = target_pf;
        }
    }

    // Step 4: step down context window safely.
    for target_ctx in [131_072u32, 65_536, 32_768, 16_384, 8_192, 4_096] {
        if ctx > target_ctx && !fits(ctx, conc, prefill, spec).0 {
            adjustments.push(format!("ctx scaled {ctx} -> {target_ctx} (memory budget)"));
            ctx = target_ctx;
        }
    }

    // Step 5: tighten kv_l1 cache on low headroom.
    let (can_load, required) = fits(ctx, conc, prefill, spec);
    let headroom = usable as i64 - required as i64;
    if can_load && headroom < 4 * (GIB as i64) && kv_l1_mib > 256 {
        adjustments.push(format!("kv_l1_mib tightened {kv_l1_mib} -> 128 (low headroom)"));
        kv_l1_mib = 128;
    }

    let refusal_reason = if can_load {
        None
    } else {
        let req_gib = required as f64 / GIB as f64;
        let usable_gib = usable as f64 / GIB as f64;
        let res_gib = reserve as f64 / GIB as f64;
        Some(format!(
            "可用内存不足：最小需求 {req_gib:.1} GiB，超出可用预算 {usable_gib:.1} GiB（已预留系统 {res_gib:.1} GiB）；请选用更小模型或量化版本"
        ))
    };

    let scaled_down = !adjustments.is_empty();
    SafeBudgetPlan {
        can_load,
        ram_tier: tier,
        effective_ctx: ctx,
        effective_concurrency: conc,
        effective_prefill_chunk: prefill,
        effective_spec: spec,
        kv_l1_mib,
        reserve_bytes: reserve,
        estimated_required_bytes: required,
        headroom_bytes: headroom,
        scaled_down,
        adjustments,
        refusal_reason,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apu_sku_matrix_classification() {
        assert_eq!(
            classify_apu_sku("AMD Ryzen AI Max 385", "AMD Radeon(TM) 8050S Graphics"),
            ApuSku::RyzenAiMax385
        );
        assert_eq!(
            classify_apu_sku("AMD Ryzen AI Max+ 388", "AMD Radeon 8060S"),
            ApuSku::RyzenAiMaxPlus388
        );
        assert_eq!(
            classify_apu_sku("AMD Ryzen AI Max 390", "AMD Radeon(TM) 8050S Graphics"),
            ApuSku::RyzenAiMax390
        );
        assert_eq!(
            classify_apu_sku("AMD Ryzen AI Max+ 395 w/ Radeon 8060S", "AMD Radeon(TM) 8060S Graphics"),
            ApuSku::RyzenAiMaxPlus395
        );
        assert_eq!(
            classify_apu_sku("AMD Ryzen AI Max+ 3950", "AMD Radeon 8060S"),
            ApuSku::Radeon8060S
        );
        assert_eq!(
            classify_apu_sku("Unknown CPU", "AMD Radeon Graphics"),
            ApuSku::GenericAmdIgpu
        );
        assert_eq!(classify_apu_sku("Intel Core Ultra", "Intel Arc"), ApuSku::Unknown);
    }

    #[test]
    fn ram_tier_matrix_32_64_96_128() {
        assert_eq!(RamTier::from_gib(32.0), RamTier::G32);
        assert_eq!(RamTier::from_gib(64.0), RamTier::G64);
        assert_eq!(RamTier::from_gib(96.0), RamTier::G96);
        assert_eq!(RamTier::from_gib(128.0), RamTier::G128);
        assert_eq!(RamTier::from_gib(0.0), RamTier::Unknown);
        assert_eq!(RamTier::from_gib(-5.0), RamTier::Unknown);
        assert_eq!(RamTier::G96.as_str(), "96g");
        assert_eq!(RamTier::G96.default_kv_l1_mib(), 4096);
    }

    #[test]
    fn rtx50_full_matrix_desktop_and_laptop_and_egpu() {
        let cases = [
            ("NVIDIA GeForce RTX 5050", Rtx50Sku::Rtx5050, GpuFormFactor::Desktop),
            ("NVIDIA GeForce RTX 5050 Laptop GPU", Rtx50Sku::Rtx5050, GpuFormFactor::Laptop),
            ("NVIDIA GeForce RTX 5060", Rtx50Sku::Rtx5060, GpuFormFactor::Desktop),
            ("NVIDIA GeForce RTX 5060 Laptop GPU", Rtx50Sku::Rtx5060, GpuFormFactor::Laptop),
            ("NVIDIA GeForce RTX 5060 Ti", Rtx50Sku::Rtx5060Ti, GpuFormFactor::Desktop),
            ("NVIDIA GeForce RTX 5060 Ti Laptop GPU", Rtx50Sku::Rtx5060Ti, GpuFormFactor::Laptop),
            ("NVIDIA GeForce RTX 5070", Rtx50Sku::Rtx5070, GpuFormFactor::Desktop),
            ("NVIDIA GeForce RTX 5070 Laptop GPU", Rtx50Sku::Rtx5070, GpuFormFactor::Laptop),
            ("NVIDIA GeForce RTX 5070 Ti", Rtx50Sku::Rtx5070Ti, GpuFormFactor::Desktop),
            ("NVIDIA GeForce RTX 5070 Ti Laptop GPU", Rtx50Sku::Rtx5070Ti, GpuFormFactor::Laptop),
            ("NVIDIA GeForce RTX 5080", Rtx50Sku::Rtx5080, GpuFormFactor::Desktop),
            ("NVIDIA GeForce RTX 5080 Laptop GPU", Rtx50Sku::Rtx5080, GpuFormFactor::Laptop),
            ("NVIDIA GeForce RTX 5090", Rtx50Sku::Rtx5090, GpuFormFactor::Desktop),
            ("NVIDIA GeForce RTX 5090 Laptop GPU", Rtx50Sku::Rtx5090, GpuFormFactor::Laptop),
            ("NVIDIA GeForce RTX 5090 D", Rtx50Sku::Rtx5090D, GpuFormFactor::Desktop),
            ("NVIDIA NextGen Experimental", Rtx50Sku::OtherNvidia, GpuFormFactor::Desktop),
        ];
        for (name, exp_sku, exp_form) in cases {
            let (sku, form) = classify_rtx50(name);
            assert_eq!(sku, exp_sku, "name={name}");
            assert_eq!(form, exp_form, "name={name}");
            // Verify VRAM comes strictly from caller telemetry, never hardcoded.
            let p = DgpuProfile::from_observed(name, "12.0", Some(16384), Some(15000), GpuAttachment::Egpu);
            assert!(p.present);
            assert_eq!(p.vram_total_mib, Some(16384));
            assert_eq!(p.attachment, GpuAttachment::Egpu);
        }
    }

    #[test]
    fn budget_autoscaling_32g_64g_96g_128g() {
        let model_35b = 20 * GIB;
        let model_14b = 9 * GIB;

        // 32GB: 35B model exceeds available RAM -> clean refusal, no crash.
        let hw32 = HardwareProfile::new(
            "AMD Ryzen AI Max 385",
            "AMD Radeon 8050S",
            32.0,
            24 * GIB,
            DgpuProfile::unplugged(),
        );
        let p32_35b = compute_safe_budget_plan(
            &hw32,
            &BudgetRequest {
                model_size_bytes: model_35b,
                requested_ctx: 65_536,
                requested_concurrency: 16,
                requested_prefill_chunk: 2048,
                requested_spec: SpecMode::Dflash2,
                draft_model_bytes: 0,
                kv_bytes_per_token_per_slot: 0,
            },
        );
        assert!(!p32_35b.can_load);
        assert!(p32_35b.refusal_reason.is_some());
        assert_eq!(p32_35b.effective_concurrency, 1);

        // 32GB: 14B model loads cleanly with auto-scaled ctx/conc/prefill.
        let p32_14b = compute_safe_budget_plan(
            &hw32,
            &BudgetRequest {
                model_size_bytes: model_14b,
                requested_ctx: 131_072,
                requested_concurrency: 8,
                requested_prefill_chunk: 2048,
                requested_spec: SpecMode::Dflash2,
                draft_model_bytes: 0,
                kv_bytes_per_token_per_slot: 0,
            },
        );
        assert!(p32_14b.can_load);
        assert!(p32_14b.scaled_down);
        assert!(p32_14b.effective_ctx <= 16_384);
        assert_eq!(p32_14b.effective_concurrency, 1);
        assert!(p32_14b.effective_prefill_chunk <= 512);

        // 64GB: 35B model with ~39 GiB free loads with safe scaled ctx/concurrency.
        let hw64 = HardwareProfile::new(
            "AMD Ryzen AI Max+ 388",
            "AMD Radeon 8060S",
            64.0,
            39 * GIB,
            DgpuProfile::unplugged(),
        );
        let p64 = compute_safe_budget_plan(
            &hw64,
            &BudgetRequest {
                model_size_bytes: model_35b,
                requested_ctx: 262_144,
                requested_concurrency: 16,
                requested_prefill_chunk: 2048,
                requested_spec: SpecMode::Dflash2,
                draft_model_bytes: 0,
                kv_bytes_per_token_per_slot: 0,
            },
        );
        assert!(p64.can_load);
        assert!(p64.scaled_down);
        assert!(p64.effective_concurrency <= 2);
        assert!(p64.effective_ctx <= 65_536);

        // 96GB: comfortable 35B load with higher ctx and concurrency.
        let hw96 = HardwareProfile::new(
            "AMD Ryzen AI Max 390",
            "AMD Radeon 8050S",
            96.0,
            82 * GIB,
            DgpuProfile::unplugged(),
        );
        let p96 = compute_safe_budget_plan(
            &hw96,
            &BudgetRequest {
                model_size_bytes: model_35b,
                requested_ctx: 131_072,
                requested_concurrency: 4,
                requested_prefill_chunk: 1024,
                requested_spec: SpecMode::Dflash2,
                draft_model_bytes: 0,
                kv_bytes_per_token_per_slot: 0,
            },
        );
        assert!(p96.can_load);
        assert_eq!(p96.ram_tier, RamTier::G96);
        assert_eq!(p96.effective_concurrency, 4);
        assert_eq!(p96.effective_spec, SpecMode::Dflash2);

        // 128GB with 110 GiB free (98 GiB usable after 12 GiB reserve):
        // 8 slots * 262K ctx * 40 KiB/tok = 80 GiB KV alone (+ 20 GiB model > 98 GiB),
        // so the auto-scaler MUST safely scale concurrency 8 -> 4.
        let hw128 = HardwareProfile::new(
            "AMD Ryzen AI Max+ 395",
            "AMD Radeon 8060S",
            128.0,
            110 * GIB,
            DgpuProfile::unplugged(),
        );
        let p128_256k = compute_safe_budget_plan(
            &hw128,
            &BudgetRequest {
                model_size_bytes: model_35b,
                requested_ctx: 262_144,
                requested_concurrency: 8,
                requested_prefill_chunk: 2048,
                requested_spec: SpecMode::Dflash2,
                draft_model_bytes: 0,
                kv_bytes_per_token_per_slot: 0,
            },
        );
        assert!(p128_256k.can_load);
        assert!(p128_256k.scaled_down);
        assert_eq!(p128_256k.effective_concurrency, 4);
        assert_eq!(p128_256k.effective_ctx, 262_144);

        // 128GB with 64K ctx * 8 slots fits completely without downscaling.
        let p128_64k = compute_safe_budget_plan(
            &hw128,
            &BudgetRequest {
                model_size_bytes: model_35b,
                requested_ctx: 65_536,
                requested_concurrency: 8,
                requested_prefill_chunk: 2048,
                requested_spec: SpecMode::Dflash2,
                draft_model_bytes: 0,
                kv_bytes_per_token_per_slot: 0,
            },
        );
        assert!(p128_64k.can_load);
        assert!(!p128_64k.scaled_down);
        assert_eq!(p128_64k.effective_concurrency, 8);
        assert_eq!(p128_64k.effective_ctx, 65_536);
        assert_eq!(p128_64k.effective_spec, SpecMode::Dflash2);

        // 128GB under heavy memory pressure (only 28 GiB free) STILL scales down!
        let hw128_tight = HardwareProfile::new(
            "AMD Ryzen AI Max+ 395",
            "AMD Radeon 8060S",
            128.0,
            28 * GIB,
            DgpuProfile::unplugged(),
        );
        let p128_tight = compute_safe_budget_plan(
            &hw128_tight,
            &BudgetRequest {
                model_size_bytes: model_35b,
                requested_ctx: 262_144,
                requested_concurrency: 16,
                requested_prefill_chunk: 2048,
                requested_spec: SpecMode::Dflash2,
                draft_model_bytes: 0,
                kv_bytes_per_token_per_slot: 0,
            },
        );
        assert!(!p128_tight.can_load || p128_tight.scaled_down);
    }
}
