//! Configuration schema, user store persistence (`%LOCALAPPDATA%\MaxNova\maxnova_config.json`),
//! runtime configuration, and v5.0 mode presets.
//! 100% schema-compatible with `mte_server.py::_load_user_store()`.
//! Never writes or modifies `mtp2-api-candidate/profiles.json`.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub const ENGINE_NAME: &str = "MaxNova";
pub const ENGINE_DISPLAY_NAME: &str = "MaxNova";
pub const ENGINE_VERSION: &str = "MaxNova v5.0";
pub const SEMVER: &str = env!("CARGO_PKG_VERSION");

pub const DEFAULT_PORT: u16 = 18098;
pub const LOOPBACK_HOST: &str = "127.0.0.1";
pub const CTX_1M: u32 = 1 << 20;
pub const CTX_LEGACY: u32 = 22144;
pub const DEFAULT_KV_DISK_CACHE_MIB: u32 = 1024;
pub const THINKING_BUDGET_RATIO_DEFAULT: f64 = 0.75;

/// Vision resolution tier ceiling in pixels.
pub fn vision_res_max_px(tier: &str) -> u32 {
    match tier.trim().to_ascii_lowercase().as_str() {
        "low" => 384,
        "high" => 1024,
        _ => 768,
    }
}

/// Verified v5.0 base environment flags passed to `maxnova-igpu-engine.exe`.
pub fn v5_base_env() -> BTreeMap<String, String> {
    let pairs = [
        ("QWENOX_KV_TYPE", "q8v4"),
        ("QWENOX_KV_DYNAMIC", "1"),
        ("QWENOX_RCKPT_WARM", "2"),
        ("QWENOX_PLOAD_FAST", "1"),
        ("QWENOX_GDN_PIPE2", "1"),
        ("QWENOX_PREFILL_TAIL_SLACK", "1024"),
        ("QWENOX_Q4_HC_V1", "1"),
        ("QWENOX_Q4_HC_FUSE_P8K", "1"),
        ("QWENOX_Q4_D9_EXT", "1"),
        ("QWENOX_Q4_OPROJ_PAD", "1"),
        ("QWENOX_DRAFTER", "dflash2"),
        ("QWENOX_DF2_WQ4", "1"),
        ("QWENOX_DRAFT_Q2", "1"),
        ("QWENOX_DF2_CONF", "0.45"),
        ("QWENOX_DF2_LOOKUP", "1"),
        ("QWENOX_DF2_SAMPLE_LOOKUP", "1"),
        ("QWENOX_DF2_WIDE_COPY", "1"),
    ];
    pairs
        .into_iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

pub const V5_DRAFT_MODES: &[&str] = &["auto", "dflash2", "mtp", "off", "1", "2", "3", "4"];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct V5ModePreset {
    pub mode: String,
    pub label: String,
    pub dense_q6: u8,
    pub prefill_chunk: u32,
    pub lossless_label: String,
    pub env_preset: BTreeMap<String, String>,
}

/// Map user-facing v5 mode (`auto`, `exact_lowmem`/`exact`, `turbo`) to verified env flags.
pub fn resolve_v5_mode(mode_name: &str) -> V5ModePreset {
    let raw = mode_name.trim().to_ascii_lowercase();
    let mode = match raw.as_str() {
        "exact_lowmem" | "exact" => "exact_lowmem",
        "turbo" => "turbo",
        _ => "auto",
    };
    let mut env = v5_base_env();
    match mode {
        "exact_lowmem" => {
            env.insert("QWENOX_KV_TYPE".into(), "q8".into());
            env.insert("QWENOX_GGUF_DENSE_Q6".into(), "0".into());
            env.insert("QWENOX_PREFILL_CHUNK".into(), "4096".into());
            V5ModePreset {
                mode: "exact_lowmem".into(),
                label: "精确低显存".into(),
                dense_q6: 0,
                prefill_chunk: 4096,
                lossless_label: "原精度".into(),
                env_preset: env,
            }
        }
        "turbo" => {
            env.insert("QWENOX_GGUF_DENSE_Q6".into(), "1".into());
            env.insert("QWENOX_PREFILL_CHUNK".into(), "16384".into());
            V5ModePreset {
                mode: "turbo".into(),
                label: "极速 Turbo".into(),
                dense_q6: 1,
                prefill_chunk: 16384,
                lossless_label: "非逐位无损".into(),
                env_preset: env,
            }
        }
        _ => {
            env.insert("QWENOX_GGUF_DENSE_Q6".into(), "0".into());
            env.insert("QWENOX_PREFILL_CHUNK".into(), "8192".into());
            V5ModePreset {
                mode: "auto".into(),
                label: "自动平衡".into(),
                dense_q6: 0,
                prefill_chunk: 8192,
                lossless_label: "默认平衡".into(),
                env_preset: env,
            }
        }
    }
}

pub fn user_data_dir() -> PathBuf {
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        if !local.is_empty() {
            return PathBuf::from(local).join("MaxNova");
        }
    }
    PathBuf::from(".").join("MaxNova")
}

pub fn user_config_path() -> PathBuf {
    user_data_dir().join("maxnova_config.json")
}

pub fn default_kv_cache_dir() -> PathBuf {
    user_data_dir().join("kv-cache")
}

pub fn legacy_kv_cache_dirs() -> Vec<PathBuf> {
    let base = user_data_dir();
    vec![base.join("kv_cache"), base.join("conv-cache")]
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Appearance {
    #[serde(default = "default_theme")]
    pub theme: String,
    #[serde(default = "default_card_style")]
    pub card_style: String,
    #[serde(default = "default_card_opacity")]
    pub card_opacity: u32,
    #[serde(default = "default_bg_mood")]
    pub bg_mood: String,
    #[serde(default = "default_zoom")]
    pub zoom: u32,
}

fn default_theme() -> String { "emerald-tactical".into() }
fn default_card_style() -> String { "capsule".into() }
fn default_card_opacity() -> u32 { 72 }
fn default_bg_mood() -> String { "tactical-glow".into() }
fn default_zoom() -> u32 { 100 }

impl Default for Appearance {
    fn default() -> Self {
        Self {
            theme: default_theme(),
            card_style: default_card_style(),
            card_opacity: default_card_opacity(),
            bg_mood: default_bg_mood(),
            zoom: default_zoom(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppPrefs {
    #[serde(default)]
    pub auto_stop_minutes: u32,
    #[serde(default)]
    pub open_webui_on_start: bool,
    #[serde(default = "default_close_behavior")]
    pub close_behavior: String,
    #[serde(default)]
    pub start_engine_on_launch: bool,
    #[serde(default = "default_mode")]
    pub default_mode: String,
    #[serde(default)]
    pub appearance: Appearance,
}

fn default_close_behavior() -> String { "ask".into() }
fn default_mode() -> String { "auto".into() }

impl Default for AppPrefs {
    fn default() -> Self {
        Self {
            auto_stop_minutes: 0,
            open_webui_on_start: false,
            close_behavior: default_close_behavior(),
            start_engine_on_launch: false,
            default_mode: default_mode(),
            appearance: Appearance::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SamplingDefaults {
    #[serde(default = "default_max_tokens")]
    pub max_tokens: u32,
    #[serde(default = "default_temp")]
    pub temperature: f64,
    #[serde(default = "default_top_p")]
    pub top_p: f64,
    #[serde(default = "default_top_k")]
    pub top_k: i32,
    #[serde(default)]
    pub min_p: f64,
    #[serde(default = "default_one")]
    pub repetition_penalty: f64,
    #[serde(default = "default_penalty_last_n")]
    pub penalty_last_n: i32,
    #[serde(default)]
    pub frequency_penalty: f64,
    #[serde(default)]
    pub presence_penalty: f64,
    #[serde(default)]
    pub seed: Option<i64>,
    #[serde(default)]
    pub stop: Vec<String>,
    #[serde(default = "default_off")]
    pub script_filter: String,
    #[serde(default)]
    pub relaxed_drafting: serde_json::Value,
}

fn default_max_tokens() -> u32 { 16384 }
fn default_temp() -> f64 { 0.7 }
fn default_top_p() -> f64 { 0.95 }
fn default_top_k() -> i32 { 20 }
fn default_one() -> f64 { 1.0 }
fn default_penalty_last_n() -> i32 { 64 }
fn default_off() -> String { "off".into() }

impl Default for SamplingDefaults {
    fn default() -> Self {
        Self {
            max_tokens: 16384,
            temperature: 0.7,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.0,
            repetition_penalty: 1.0,
            penalty_last_n: 64,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            seed: None,
            stop: Vec::new(),
            script_filter: "off".into(),
            relaxed_drafting: serde_json::Value::Bool(false),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Profile {
    pub id: String,
    pub name: String,
    pub mode: String,
    pub model_path: String,
    #[serde(default = "def_egpu_ctx")]
    pub egpu_max_ctx: u32,
    #[serde(default = "def_kv_fmt")]
    pub egpu_kv_format: String,
    #[serde(default = "def_kv_res")]
    pub egpu_kv_resident: u32,
    #[serde(default = "def_vram_res")]
    pub egpu_vram_reserve_mib: u32,
    #[serde(default = "def_ram_res")]
    pub egpu_ram_reserve_mib: u32,
    #[serde(default = "def_conv_mib")]
    pub egpu_conv_cache_mib: u32,
    #[serde(default = "def_conv_disk_mib")]
    pub egpu_conv_cache_disk_mib: u32,
    #[serde(default = "def_auto")]
    pub egpu_engine_kernel: String,
    #[serde(default = "def_one_u32")]
    pub max_concurrency: u32,
    #[serde(default = "def_think_cb")]
    pub thinking_max_codeblocks: u32,
    #[serde(default = "def_cpu_share")]
    pub egpu_prefill_cpu_share: f64,
    #[serde(default = "def_max_rows")]
    pub egpu_prefill_max_rows: u32,
    #[serde(default = "def_adapt_swaps")]
    pub egpu_adapt_swaps: u32,
    #[serde(default = "def_pool_workers")]
    pub egpu_pool_workers: u32,
    #[serde(default = "def_prompt_cache")]
    pub egpu_prompt_cache: u32,
    #[serde(default = "def_one_u32")]
    pub egpu_lent_experts: u32,
    #[serde(default = "def_auto")]
    pub egpu_mode_override: String,
    #[serde(default = "def_spec_win")]
    pub egpu_spec_win: u32,
    #[serde(default = "def_suffix_draft")]
    pub egpu_suffix_draft: u32,
    #[serde(default = "def_prefill_lim")]
    pub egpu_prefill_limit: u32,
    #[serde(default = "def_igpu_ctx")]
    pub igpu_max_ctx: u32,
    #[serde(default = "def_chunk")]
    pub igpu_prefill_chunk: u32,
    #[serde(default = "def_auto")]
    pub igpu_mtp_mode: String,
    #[serde(default = "def_true")]
    pub igpu_prompt_lookup: bool,
    #[serde(default = "def_true")]
    pub igpu_draft_graph: bool,
    #[serde(default = "def_true")]
    pub igpu_fast_cache: bool,
    #[serde(default = "def_auto")]
    pub v5_mode: String,
    #[serde(default = "def_true")]
    pub fusion_engine_enabled: bool,
    #[serde(default = "def_std")]
    pub vision_res_tier: String,
    #[serde(default = "def_auto")]
    pub dual_gguf: String,
    #[serde(default)]
    pub bigmem_turbo: bool,
    #[serde(default = "def_true")]
    pub disk_kv_cache: bool,
    #[serde(default = "def_kv_dir")]
    pub kv_cache_dir: String,
    #[serde(default = "def_kv_disk_mib")]
    pub kv_disk_cache_mib: u32,
    #[serde(default = "def_true")]
    pub spec_decode: bool,
    #[serde(default)]
    pub cvec_path: String,
    #[serde(default = "def_cvec_mode")]
    pub cvec_mode: String,
    #[serde(default = "def_cvec_scale")]
    pub cvec_scale: f64,
    #[serde(default)]
    pub cvec_layers: String,
    #[serde(default)]
    pub sampling_defaults: SamplingDefaults,
}

fn def_egpu_ctx() -> u32 { 262144 }
fn def_kv_fmt() -> String { "nvfp4".into() }
fn def_kv_res() -> u32 { 32768 }
fn def_vram_res() -> u32 { 1536 }
fn def_ram_res() -> u32 { 5632 }
fn def_conv_mib() -> u32 { 512 }
fn def_conv_disk_mib() -> u32 { 4096 }
fn def_auto() -> String { "auto".into() }
fn def_std() -> String { "std".into() }
fn def_one_u32() -> u32 { 1 }
fn def_think_cb() -> u32 { 6 }
fn def_cpu_share() -> f64 { 0.90 }
fn def_max_rows() -> u32 { 320 }
fn def_adapt_swaps() -> u32 { 4 }
fn def_pool_workers() -> u32 { 24 }
fn def_prompt_cache() -> u32 { 6 }
fn def_spec_win() -> u32 { 8 }
fn def_suffix_draft() -> u32 { 3 }
fn def_prefill_lim() -> u32 { 32768 }
fn def_igpu_ctx() -> u32 { 22048 }
fn def_chunk() -> u32 { 4096 }
fn def_true() -> bool { true }
fn def_kv_dir() -> String { default_kv_cache_dir().to_string_lossy().into_owned() }
fn def_kv_disk_mib() -> u32 { DEFAULT_KV_DISK_CACHE_MIB }
fn def_cvec_mode() -> String { "project".into() }
fn def_cvec_scale() -> f64 { 1.0 }

impl Profile {
    pub fn sanitize(&mut self) {
        if self.id.trim().is_empty() {
            self.id = format!("prof-{}", &uuid::Uuid::new_v4().simple().to_string()[..8]);
        }
        self.name = self.name.trim().chars().take(60).collect();
        if self.name.is_empty() {
            self.name = "未命名方案".into();
        }
        self.mode = if self.mode.eq_ignore_ascii_case("igpu") {
            "igpu".into()
        } else {
            "egpu".into()
        };
        self.egpu_max_ctx = self.egpu_max_ctx.clamp(8192, CTX_1M);
        self.egpu_kv_format = match self.egpu_kv_format.trim().to_ascii_lowercase().as_str() {
            "nvfp4" | "k8v4" | "k8v5" | "int8" | "fp16" => {
                self.egpu_kv_format.trim().to_ascii_lowercase()
            }
            _ => "nvfp4".into(),
        };
        self.egpu_kv_resident = if self.egpu_kv_resident == 0 {
            0
        } else {
            self.egpu_kv_resident.clamp(20480, 131072)
        };
        // Enforce hard protection boundary >= 1024 MiB default 1536 MiB.
        self.egpu_vram_reserve_mib = self.egpu_vram_reserve_mib.clamp(1024, 12288);
        self.egpu_ram_reserve_mib = self.egpu_ram_reserve_mib.clamp(1024, 32768);
        self.egpu_conv_cache_mib = self.egpu_conv_cache_mib.min(4096);
        self.egpu_conv_cache_disk_mib = self.egpu_conv_cache_disk_mib.min(65536);
        self.egpu_engine_kernel = match self.egpu_engine_kernel.trim().to_ascii_lowercase().as_str() {
            "auto" | "v16_twin" | "basalt_012" => self.egpu_engine_kernel.trim().to_ascii_lowercase(),
            _ => "auto".into(),
        };
        self.max_concurrency = self.max_concurrency.clamp(1, 4);
        self.thinking_max_codeblocks = self.thinking_max_codeblocks.min(64);
        self.egpu_prefill_cpu_share = (self.egpu_prefill_cpu_share.clamp(0.0, 1.0) * 100.0).round() / 100.0;
        self.egpu_prefill_max_rows = self.egpu_prefill_max_rows.clamp(64, 1024);
        self.egpu_adapt_swaps = self.egpu_adapt_swaps.min(16);
        self.egpu_pool_workers = self.egpu_pool_workers.clamp(4, 32);
        self.egpu_prompt_cache = self.egpu_prompt_cache.min(16);
        self.egpu_lent_experts = if self.egpu_lent_experts != 0 { 1 } else { 0 };
        self.egpu_mode_override = match self.egpu_mode_override.trim().to_ascii_lowercase().as_str() {
            "auto" | "mall2" | "single_overlap" => self.egpu_mode_override.trim().to_ascii_lowercase(),
            _ => "auto".into(),
        };
        self.egpu_spec_win = self.egpu_spec_win.min(16);
        self.egpu_suffix_draft = self.egpu_suffix_draft.min(8);
        self.egpu_prefill_limit = self.egpu_prefill_limit.clamp(2048, 65536);
        self.igpu_max_ctx = self.igpu_max_ctx.clamp(2048, CTX_1M);
        self.igpu_prefill_chunk = self.igpu_prefill_chunk.clamp(512, 16384);
        self.igpu_mtp_mode = match self.igpu_mtp_mode.trim().to_ascii_lowercase().as_str() {
            m if V5_DRAFT_MODES.contains(&m) => m.to_string(),
            _ => "auto".into(),
        };
        self.v5_mode = match self.v5_mode.trim().to_ascii_lowercase().as_str() {
            "exact_lowmem" | "exact" => "exact_lowmem".into(),
            "turbo" => "turbo".into(),
            _ => "auto".into(),
        };
        self.vision_res_tier = match self.vision_res_tier.trim().to_ascii_lowercase().as_str() {
            "low" | "std" | "high" => self.vision_res_tier.trim().to_ascii_lowercase(),
            _ => "std".into(),
        };
        self.dual_gguf = match self.dual_gguf.trim().to_ascii_lowercase().as_str() {
            "auto" | "dual" | "igpu" => self.dual_gguf.trim().to_ascii_lowercase(),
            _ => "auto".into(),
        };
        self.bigmem_turbo = false;
        if self.kv_cache_dir.trim().is_empty() {
            self.kv_cache_dir = def_kv_dir();
        }
        self.cvec_path = self.cvec_path.trim().to_string();
        self.cvec_mode = match self.cvec_mode.trim().to_ascii_lowercase().as_str() {
            "add" => "add".into(),
            _ => "project".into(),
        };
        if !self.cvec_scale.is_finite() || self.cvec_scale <= 0.0 {
            self.cvec_scale = 1.0;
        } else {
            self.cvec_scale = self.cvec_scale.clamp(0.05, 10.0);
        }
        self.cvec_layers = self.cvec_layers.trim().to_string();
    }

    pub fn runtime_config(&self) -> RuntimeConfig {
        RuntimeConfig::from_profile(self)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeConfig {
    pub egpu_vram_reserve_mib: u32,
    pub egpu_ram_reserve_mib: u32,
    pub egpu_conv_cache_mib: u32,
    pub egpu_conv_cache_disk_mib: u32,
    pub egpu_max_ctx: u32,
    pub egpu_kv_format: String,
    pub egpu_kv_resident: u32,
    pub egpu_spec_win: u32,
    pub egpu_suffix_draft: u32,
    pub egpu_prefill_limit: u32,
    pub egpu_prefill_cpu_share: f64,
    pub egpu_prefill_max_rows: u32,
    pub egpu_adapt_swaps: u32,
    pub egpu_pool_workers: u32,
    pub egpu_prompt_cache: u32,
    pub egpu_lent_experts: u32,
    pub egpu_mode_override: String,
    pub egpu_engine_kernel: String,
    pub igpu_max_ctx: u32,
    pub igpu_prefill_chunk: u32,
    pub igpu_mtp_mode: String,
    pub igpu_prompt_lookup: bool,
    pub igpu_draft_graph: bool,
    pub igpu_fast_cache: bool,
    pub dual_gguf: String,
    pub bigmem_turbo: bool,
    pub disk_kv_cache: bool,
    pub kv_cache_dir: String,
    pub kv_disk_cache_mib: u32,
    pub spec_decode: bool,
    pub max_concurrency: u32,
    pub thinking_max_codeblocks: u32,
    pub thinking_budget_ratio: f64,
    pub vision_res_tier: String,
    pub vision_max_px: u32,
    pub v5_mode: String,
    pub dense_q6: u8,
    pub kv_paged: bool,
    pub kvsnap: bool,
    pub parallel_slots: u32,
    pub draft_mode: String,
    pub cvec_path: String,
    pub cvec_mode: String,
    pub cvec_scale: f64,
    pub cvec_layers: String,
}

impl RuntimeConfig {
    pub fn from_profile(p: &Profile) -> Self {
        let preset = resolve_v5_mode(&p.v5_mode);
        Self {
            egpu_vram_reserve_mib: p.egpu_vram_reserve_mib,
            egpu_ram_reserve_mib: p.egpu_ram_reserve_mib,
            egpu_conv_cache_mib: p.egpu_conv_cache_mib,
            egpu_conv_cache_disk_mib: p.egpu_conv_cache_disk_mib,
            egpu_max_ctx: p.egpu_max_ctx,
            egpu_kv_format: p.egpu_kv_format.clone(),
            egpu_kv_resident: p.egpu_kv_resident,
            egpu_spec_win: p.egpu_spec_win,
            egpu_suffix_draft: p.egpu_suffix_draft,
            egpu_prefill_limit: p.egpu_prefill_limit,
            egpu_prefill_cpu_share: p.egpu_prefill_cpu_share,
            egpu_prefill_max_rows: p.egpu_prefill_max_rows,
            egpu_adapt_swaps: p.egpu_adapt_swaps,
            egpu_pool_workers: p.egpu_pool_workers,
            egpu_prompt_cache: p.egpu_prompt_cache,
            egpu_lent_experts: p.egpu_lent_experts,
            egpu_mode_override: p.egpu_mode_override.clone(),
            egpu_engine_kernel: p.egpu_engine_kernel.clone(),
            igpu_max_ctx: p.igpu_max_ctx,
            igpu_prefill_chunk: p.igpu_prefill_chunk,
            igpu_mtp_mode: p.igpu_mtp_mode.clone(),
            igpu_prompt_lookup: p.igpu_prompt_lookup,
            igpu_draft_graph: p.igpu_draft_graph,
            igpu_fast_cache: p.igpu_fast_cache,
            dual_gguf: p.dual_gguf.clone(),
            bigmem_turbo: false,
            disk_kv_cache: p.disk_kv_cache,
            kv_cache_dir: p.kv_cache_dir.clone(),
            kv_disk_cache_mib: p.kv_disk_cache_mib,
            spec_decode: p.spec_decode,
            max_concurrency: p.max_concurrency,
            thinking_max_codeblocks: p.thinking_max_codeblocks,
            thinking_budget_ratio: THINKING_BUDGET_RATIO_DEFAULT,
            vision_res_tier: p.vision_res_tier.clone(),
            vision_max_px: vision_res_max_px(&p.vision_res_tier),
            v5_mode: preset.mode,
            dense_q6: preset.dense_q6,
            kv_paged: true,
            kvsnap: p.disk_kv_cache,
            parallel_slots: p.max_concurrency,
            draft_mode: p.igpu_mtp_mode.clone(),
            cvec_path: p.cvec_path.clone(),
            cvec_mode: p.cvec_mode.clone(),
            cvec_scale: p.cvec_scale,
            cvec_layers: p.cvec_layers.clone(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserStore {
    pub active_profile_id: String,
    #[serde(default)]
    pub app: AppPrefs,
    pub profiles: Vec<Profile>,
}

impl UserStore {
    pub fn default_store(default_basalt: &str, default_gguf: &str, is_128g: bool) -> Self {
        let disk_mib = if is_128g { 4096 } else { 1024 };
        let kv_dir = def_kv_dir();
        let make = |id: &str, name: &str, mode: &str, model_path: &str, egpu_ctx: u32, temp: f64, max_tok: u32| Profile {
            id: id.into(),
            name: name.into(),
            mode: mode.into(),
            model_path: model_path.into(),
            egpu_max_ctx: egpu_ctx,
            egpu_kv_format: "nvfp4".into(),
            egpu_kv_resident: 32768,
            egpu_vram_reserve_mib: 1536,
            egpu_ram_reserve_mib: 5632,
            egpu_conv_cache_mib: 512,
            egpu_conv_cache_disk_mib: disk_mib,
            egpu_engine_kernel: "auto".into(),
            max_concurrency: 1,
            thinking_max_codeblocks: 6,
            egpu_prefill_cpu_share: 0.90,
            egpu_prefill_max_rows: 320,
            egpu_adapt_swaps: 4,
            egpu_pool_workers: 24,
            egpu_prompt_cache: 6,
            egpu_lent_experts: 1,
            egpu_mode_override: "auto".into(),
            egpu_spec_win: 8,
            egpu_suffix_draft: 3,
            egpu_prefill_limit: 32768,
            igpu_max_ctx: 22048,
            igpu_prefill_chunk: 4096,
            igpu_mtp_mode: "auto".into(),
            igpu_prompt_lookup: true,
            igpu_draft_graph: true,
            igpu_fast_cache: true,
            v5_mode: "auto".into(),
            fusion_engine_enabled: true,
            vision_res_tier: "std".into(),
            dual_gguf: "auto".into(),
            bigmem_turbo: false,
            disk_kv_cache: true,
            kv_cache_dir: kv_dir.clone(),
            kv_disk_cache_mib: DEFAULT_KV_DISK_CACHE_MIB,
            spec_decode: true,
            cvec_path: String::new(),
            cvec_mode: "project".into(),
            cvec_scale: 1.0,
            cvec_layers: String::new(),
            sampling_defaults: SamplingDefaults {
                max_tokens: max_tok,
                temperature: temp,
                ..SamplingDefaults::default()
            },
        };
        let p1 = make("egpu-v16-balanced", "均衡 256K", "egpu", default_basalt, 262144, 0.7, 16384);
        let p2 = make("egpu-v16-long768k", "超长文 768K", "egpu", default_basalt, 786432, 0.6, 16384);
        let mut p3 = make("igpu-8060s-ov59", "核显便携 35B", "igpu", default_gguf, 262144, 0.0, 2048);
        p3.sampling_defaults.top_p = 0.9;
        p3.sampling_defaults.top_k = 40;
        p3.sampling_defaults.min_p = 0.05;
        Self {
            active_profile_id: "egpu-v16-balanced".into(),
            app: AppPrefs::default(),
            profiles: vec![p1, p2, p3],
        }
    }

    pub fn active_profile(&self) -> &Profile {
        self.profiles
            .iter()
            .find(|p| p.id == self.active_profile_id)
            .unwrap_or(&self.profiles[0])
    }

    pub fn active_profile_mut(&mut self) -> &mut Profile {
        let id = self.active_profile_id.clone();
        if let Some(pos) = self.profiles.iter().position(|p| p.id == id) {
            &mut self.profiles[pos]
        } else {
            &mut self.profiles[0]
        }
    }
}

/// Load `maxnova_config.json` (tolerating UTF-8 BOM), falling back to defaults if absent or invalid.
pub fn load_user_store(path: &Path, default_basalt: &str, default_gguf: &str, is_128g: bool) -> UserStore {
    let mut store = UserStore::default_store(default_basalt, default_gguf, is_128g);
    if let Ok(bytes) = std::fs::read(path) {
        let text = String::from_utf8_lossy(&bytes);
        let trimmed = text.trim_start_matches('\u{feff}');
        if let Ok(mut parsed) = serde_json::from_str::<UserStore>(trimmed) {
            if !parsed.profiles.is_empty() {
                for p in &mut parsed.profiles {
                    p.sanitize();
                }
                if !parsed.profiles.iter().any(|p| p.id == parsed.active_profile_id) {
                    parsed.active_profile_id = parsed.profiles[0].id.clone();
                }
                store = parsed;
            }
        }
    }
    store
}

/// Atomically persist `maxnova_config.json` using a `.tmp` write + rename.
pub fn save_user_store(path: &Path, store: &UserStore) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("json.tmp");
    let data = serde_json::to_vec_pretty(store)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    std::fs::write(&tmp, data)?;
    std::fs::rename(&tmp, path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v5_mode_presets_match_verified_flags() {
        let exact = resolve_v5_mode("exact");
        assert_eq!(exact.mode, "exact_lowmem");
        assert_eq!(exact.dense_q6, 0);
        assert_eq!(exact.prefill_chunk, 4096);
        assert_eq!(exact.env_preset.get("QWENOX_GDN_PIPE2").map(String::as_str), Some("1"));

        let auto = resolve_v5_mode("auto");
        assert_eq!(auto.mode, "auto");
        assert_eq!(auto.dense_q6, 0);
        assert_eq!(auto.prefill_chunk, 8192);

        let turbo = resolve_v5_mode("turbo");
        assert_eq!(turbo.mode, "turbo");
        assert_eq!(turbo.dense_q6, 1);
        assert_eq!(turbo.prefill_chunk, 16384);
    }

    #[test]
    fn user_store_roundtrip_and_sanitize() {
        let tmp_dir = std::env::temp_dir().join(format!("maxnova-cfg-test-{}", uuid::Uuid::new_v4()));
        let cfg_path = tmp_dir.join("maxnova_config.json");
        let mut st = UserStore::default_store("a.basalt", "b.gguf", true);
        st.profiles[0].egpu_vram_reserve_mib = 256; // should clamp to >= 1024
        st.profiles[0].max_concurrency = 99; // should clamp to <= 4
        st.profiles[0].sanitize();
        assert_eq!(st.profiles[0].egpu_vram_reserve_mib, 1024);
        assert_eq!(st.profiles[0].max_concurrency, 4);
        save_user_store(&cfg_path, &st).unwrap();
        let loaded = load_user_store(&cfg_path, "a.basalt", "b.gguf", true);
        assert_eq!(loaded.active_profile_id, st.active_profile_id);
        assert_eq!(loaded.profiles.len(), 3);
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
