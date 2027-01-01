//! Configuration schema, user store persistence (`%LOCALAPPDATA%\MaxNova\maxnova_config.json`),
//! runtime configuration, and v5.0 mode presets.
//! 100% schema-compatible with `mte_server.py::_load_user_store()`.
//! Never writes or modifies `mtp2-api-candidate/profiles.json`.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
#[path = "preview_paths.rs"]
mod preview_paths;
pub use preview_paths::{read_checked_static_asset,PREVIEW_WEB_ASSETS,MAX_CHECKED_STATIC_BYTES,native_workers_enabled, prepare_preview_data_root,prepare_preview_web_dir,PreviewStoreOwner,NativeStoreOwner};
pub use preview_paths::{RuntimeStoreLease,acquire_preview_runtime,acquire_native_runtime};
pub use preview_paths::{NATIVE_HARDWARE_QUALIFIED,NATIVE_HARDWARE_HOLD_REASON};

pub const ENGINE_NAME: &str = "MaxNova";
pub const ENGINE_DISPLAY_NAME: &str = "MaxNova";
pub const ENGINE_VERSION: &str = concat!("MaxNova v", env!("CARGO_PKG_VERSION"));
pub const SEMVER: &str = env!("CARGO_PKG_VERSION");

pub const DEFAULT_PORT: u16 = 18198;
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
    // Explicitly isolated candidates must never share the stable user's store.
    if let Some(dir) = std::env::var_os("MAXNOVA_DATA_DIR").filter(|s| !s.is_empty()) {
        return PathBuf::from(dir);
    }
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        if !local.is_empty() {
            return PathBuf::from(local).join("MaxNova-v6");
        }
    }
    PathBuf::from(".").join("MaxNova-v6")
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
    /// Single authoritative persisted loopback HTTP listen port (P0-1).
    #[serde(default = "default_listen_port")]
    pub listen_port: u16,
    /// User-added model scan directories (persisted across restarts, P0-03).
    #[serde(default)]
    pub custom_model_dirs: Vec<String>,
    /// Default model directories explicitly hidden/removed by the user (P0-03).
    #[serde(default)]
    pub removed_default_dirs: Vec<String>,
    /// Explicitly imported standalone model paths (persisted across restarts, P0-03).
    #[serde(default)]
    pub imported_models: Vec<String>,
    /// Manual hardware device mode: "igpu_only" (default) or "dual_gpu" (never auto-switches silently).
    #[serde(default = "default_device_mode")]
    pub device_mode: String,
    #[serde(default)]
    pub appearance: Appearance,
}

fn default_close_behavior() -> String { "ask".into() }
fn default_mode() -> String { "auto".into() }
fn default_listen_port() -> u16 { DEFAULT_PORT }
fn default_device_mode() -> String { "igpu_only".into() }

impl AppPrefs {
    pub fn sanitize(&mut self) {
        if self.listen_port < 1024 {
            self.listen_port = DEFAULT_PORT;
        }
        if !matches!(self.device_mode.as_str(), "igpu_only" | "dual_gpu") {
            self.device_mode = default_device_mode();
        }
        self.custom_model_dirs.retain(|s| !s.trim().is_empty());
        self.removed_default_dirs.retain(|s| !s.trim().is_empty());
        self.imported_models.retain(|s| !s.trim().is_empty());
    }
}

impl Default for AppPrefs {
    fn default() -> Self {
        Self {
            auto_stop_minutes: 0,
            open_webui_on_start: false,
            close_behavior: default_close_behavior(),
            start_engine_on_launch: false,
            default_mode: default_mode(),
            listen_port: default_listen_port(),
            custom_model_dirs: Vec::new(),
            removed_default_dirs: Vec::new(),
            imported_models: Vec::new(),
            device_mode: default_device_mode(),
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
    #[serde(default = "def_kv_quant")]
    pub igpu_kv_quant: String,
    #[serde(default = "def_draft_len")]
    pub spec_draft_len: u32,
    #[serde(default = "def_ram_res_gb")]
    pub ram_reserve_gb: u32,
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
fn def_kv_quant() -> String { "q8_0".into() }
fn def_draft_len() -> u32 { 8 }
fn def_ram_res_gb() -> u32 { 6 }
fn def_kv_disk_mib() -> u32 { DEFAULT_KV_DISK_CACHE_MIB }
fn def_cvec_mode() -> String { "project".into() }
fn def_cvec_scale() -> f64 { 1.0 }

impl Profile {
    pub fn sanitize(&mut self) {
        if !matches!(self.igpu_kv_quant.as_str(), "q8_0" | "q8v4" | "fp16" | "bf16") {
            self.igpu_kv_quant = def_kv_quant();
        }
        self.spec_draft_len = self.spec_draft_len.clamp(1, 32);
        self.ram_reserve_gb = self.ram_reserve_gb.clamp(2, 64);
        if self.id.trim().is_empty() {
            self.id = format!("prof-{}", &uuid::Uuid::new_v4().simple().to_string()[..8]);
        }
        self.name = self.name.trim().chars().take(60).collect();
        if self.name.is_empty() {
            self.name = "未命名方案".into();
        }
        self.mode = match self.mode.trim().to_ascii_lowercase().as_str() {
            "igpu" | "amd" => "igpu".into(),
            "egpu" | "nvidia" => "egpu".into(),
            "auto" => "auto".into(),
            "dual_gguf" => "dual_gguf".into(),
            "exl3" => "exl3".into(),
            "dual" if self.model_path.to_ascii_lowercase().ends_with(".gguf") => "dual_gguf".into(),
            "dual" if self.model_path.to_ascii_lowercase().ends_with(".basalt") => "egpu".into(),
            _ => "invalid".into(), // do not silently choose another backend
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
        self.egpu_vram_reserve_mib = self.egpu_vram_reserve_mib.clamp(1536, 12288);
        self.egpu_ram_reserve_mib = self.egpu_ram_reserve_mib.clamp(1024, 32768);
        self.egpu_conv_cache_mib = self.egpu_conv_cache_mib.min(4096);
        self.egpu_conv_cache_disk_mib = self.egpu_conv_cache_disk_mib.min(65536);
        self.egpu_engine_kernel = match self.egpu_engine_kernel.trim().to_ascii_lowercase().as_str() {
            "auto" | "v16_twin" | "basalt_012" => self.egpu_engine_kernel.trim().to_ascii_lowercase(),
            _ => "auto".into(),
        };
        self.max_concurrency = self.max_concurrency.clamp(1, 8);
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
    #[serde(default = "def_kv_quant")]
    pub igpu_kv_quant: String,
    #[serde(default = "def_draft_len")]
    pub spec_draft_len: u32,
    #[serde(default = "def_ram_res_gb")]
    pub ram_reserve_gb: u32,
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
            igpu_kv_quant: p.igpu_kv_quant.clone(),
            spec_draft_len: p.spec_draft_len,
            ram_reserve_gb: p.ram_reserve_gb,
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
            igpu_kv_quant: def_kv_quant(),
            spec_draft_len: def_draft_len(),
            ram_reserve_gb: def_ram_res_gb(),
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
        let mut p3 = make("igpu-default-balanced", "核显便携 35B", "igpu", default_gguf, 22048, 0.0, 2048);
        p3.igpu_max_ctx = 22048;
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
/// When an existing file fails JSON parsing, backs it up to `.corrupt-<unix_ts>` and returns the error message.
pub fn try_load_user_store(path: &Path, default_basalt: &str, default_gguf: &str, is_128g: bool) -> (UserStore, Option<String>) {
    let mut store = UserStore::default_store(default_basalt, default_gguf, is_128g);
    let mut parse_error: Option<String> = None;
    let mut read_res = std::fs::read(path);
    for _ in 0..2 {
        match &read_res {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                std::thread::sleep(std::time::Duration::from_millis(25));
                read_res = std::fs::read(path);
            }
            _ => break,
        }
    }
    match read_res {
        Ok(bytes) => {
            let text = String::from_utf8_lossy(&bytes);
            let trimmed = text.trim_start_matches('\u{feff}');
            match serde_json::from_str::<UserStore>(trimmed) {
                Ok(mut parsed) if !parsed.profiles.is_empty() => {
                    parsed.app.sanitize();
                    for p in &mut parsed.profiles {
                        p.sanitize();
                    }
                    if !parsed.profiles.iter().any(|p| p.id == parsed.active_profile_id) {
                        parsed.active_profile_id = parsed.profiles[0].id.clone();
                    }
                    store = parsed;
                }
                Ok(_) => {
                    let bak = backup_corrupt_config(path);
                    let bak_note = bak
                        .as_ref()
                        .map(|b| format!("，已备份至 {}", b.display()))
                        .unwrap_or_else(|| "（备份失败，请检查磁盘空间与权限）".into());
                    let msg = format!("配置文件 profiles 为空{bak_note}，已回退默认方案: {}", path.display());
                    eprintln!("[MaxNova] {msg}");
                    parse_error = Some(msg);
                }
                Err(e) => {
                    let bak = backup_corrupt_config(path);
                    let bak_note = bak
                        .as_ref()
                        .map(|b| format!("，原文件已备份至 {}", b.display()))
                        .unwrap_or_else(|| "（原文件备份失败，请检查磁盘空间与权限）".into());
                    let msg = format!("配置文件解析失败（{e}）{bak_note}，已使用默认方案: {}", path.display());
                    eprintln!("[MaxNova] {msg}");
                    parse_error = Some(msg);
                }
            }
        }
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
            let msg = format!(
                "配置文件暂时无法读取（{e}），暂用内存默认方案且不覆盖原文件: {}",
                path.display()
            );
            eprintln!("[MaxNova] {msg}");
            parse_error = Some(msg);
        }
        Err(_) => {}
    }
    (store, parse_error)
}

fn backup_corrupt_config(path: &Path) -> Option<PathBuf> {
    let ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let tag = &uuid::Uuid::new_v4().simple().to_string()[..6];
    let bak = path.with_extension(format!("json.corrupt-{ms}-{tag}"));
    std::fs::copy(path, &bak).ok().map(|_| bak)
}

pub fn load_user_store(path: &Path, default_basalt: &str, default_gguf: &str, is_128g: bool) -> UserStore {
    try_load_user_store(path, default_basalt, default_gguf, is_128g).0
}

/// Explicit preview read. Owner/marker failure is returned, not treated as
/// permission to load any inherited path or fallback configuration.
pub fn load_preview_user_store(owner:&PreviewStoreOwner, default_basalt:&str,
    default_gguf:&str,is_128g:bool)->std::io::Result<UserStore> {
    owner.verify_config()?;
    Ok(load_user_store(&owner.config_path(),default_basalt,default_gguf,is_128g))
}

pub fn save_preview_user_store(owner:&PreviewStoreOwner,store:&UserStore)->std::io::Result<()> {
    write_user_store(&owner.config_path(),store,Some(&||owner.verify_config()))
}

pub fn load_native_user_store(owner:&NativeStoreOwner, default_basalt:&str,
    default_gguf:&str,is_128g:bool)->std::io::Result<UserStore>{
    owner.verify_config()?;
    Ok(load_user_store(&owner.config_path(),default_basalt,default_gguf,is_128g))
}

pub fn verify_native_store_owner(owner:&NativeStoreOwner)->std::io::Result<()> {owner.verify_config()}

pub fn save_native_user_store(owner:&NativeStoreOwner,store:&UserStore)->std::io::Result<()>{
    write_user_store(&owner.config_path(),store,Some(&||owner.verify_config()))
}

/// Atomically persist an explicitly authorized native or isolated fixture
/// store. The preview uses the separate owner-bound wrapper above.
pub fn save_user_store(path: &Path, store: &UserStore) -> std::io::Result<()> {
    write_user_store(path,store,None)
}

fn write_user_store(path:&Path,store:&UserStore,verify:Option<&dyn Fn()->std::io::Result<()>>)->std::io::Result<()> {
    if let Some(check)=verify {check()?;}
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    // Unique temporary files prevent overlapping writers from overwriting
    // each other's staging data. Publish only after the complete bytes are durable.
    use std::io::Write;
    let tmp = path.with_extension(format!("json.{}.tmp", uuid::Uuid::new_v4()));
    let data = serde_json::to_vec_pretty(store)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let result = (|| -> std::io::Result<()> {
        let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp)?;
        file.write_all(&data)?;
        file.sync_all()?;
        drop(file);
        if let Some(check)=verify {check()?;}
        std::fs::rename(&tmp, path)?;
        Ok(())
    })();
    if result.is_err() && verify.is_none_or(|check|check().is_ok()) {
        // Only remove our unique staging file when the storage root still
        // belongs to us. Preserve a failed staging file rather than follow a
        // swapped/invalid owner directory.
        let _ = std::fs::remove_file(&tmp);
    }
    result.map_err(|e| {
        if e.raw_os_error() == Some(112) {
            std::io::Error::new(
                e.kind(),
                format!("磁盘空间不足（ERROR_DISK_FULL），配置保存已中止以保护原文件: {e}"),
            )
        } else {
            e
        }
    })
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
    fn explicit_native_store_preserves_preview_and_linked_original() {
        let dir=std::env::temp_dir().join(format!("maxnova-native-owner-test-{}",uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let exe=dir.join("fake-candidate.exe");std::fs::write(&exe,b"fake").unwrap();
        let preview=PreviewStoreOwner::establish(&exe).unwrap();
        let native=NativeStoreOwner::establish(&exe,None).unwrap();
        let a=UserStore::default_store("preview.basalt","preview.gguf",false);
        let b=UserStore::default_store("native.basalt","native.gguf",false);
        save_preview_user_store(&preview,&a).unwrap();
        let preview_before=std::fs::read(preview.config_path()).unwrap();
        let original=dir.join("original.json");
        save_user_store(&original,&a).unwrap();
        let old_before=std::fs::read(&original).unwrap();
        std::fs::hard_link(&original,native.config_path()).unwrap();
        assert!(load_native_user_store(&native,"","",false).is_err());
        assert!(save_native_user_store(&native,&b).is_err());
        std::fs::remove_file(native.config_path()).unwrap();
        save_native_user_store(&native,&b).unwrap();
        assert_eq!(load_native_user_store(&native,"","",false).unwrap().active_profile().model_path,b.active_profile().model_path);
        assert_eq!(std::fs::read(&original).unwrap(),old_before);
        assert_eq!(std::fs::read(preview.config_path()).unwrap(),preview_before);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn explicit_preview_store_never_adopts_linked_original_config() {
        let dir=std::env::temp_dir().join(format!("maxnova-owner-test-{}",uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let exe=dir.join("fake-candidate.exe");
        std::fs::write(&exe,b"fixture executable").unwrap();
        let owner=PreviewStoreOwner::establish(&exe).unwrap();
        let old=dir.join("original.json");
        let mut original=UserStore::default_store("original.basalt","original.gguf",false);
        original.profiles[0].name="untouched original".into();
        save_user_store(&old,&original).unwrap();
        let original_bytes=std::fs::read(&old).unwrap();
        let cfg=owner.config_path();
        let preview=UserStore::default_store("preview.basalt","preview.gguf",false);
        std::fs::hard_link(&old,&cfg).unwrap();
        assert!(load_preview_user_store(&owner,"","",false).is_err());
        assert!(save_preview_user_store(&owner,&preview).is_err());
        assert_eq!(std::fs::read(&old).unwrap(),original_bytes);
        std::fs::remove_file(&cfg).unwrap();
        #[cfg(unix)] {
            std::os::unix::fs::symlink(&old,&cfg).unwrap();
            assert!(load_preview_user_store(&owner,"","",false).is_err());
            assert!(save_preview_user_store(&owner,&preview).is_err());
            std::fs::remove_file(&cfg).unwrap();
        }
        save_preview_user_store(&owner,&preview).unwrap();
        let read=load_preview_user_store(&owner,"","",false).unwrap();
        assert_eq!(read.active_profile().model_path,preview.active_profile().model_path);
        assert_eq!(std::fs::read(&old).unwrap(),original_bytes);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn store_write_failure_does_not_leave_staging() {
        let dir = std::env::temp_dir().join(format!("maxnova-cfg-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(dir.join("target.json")).unwrap();
        let dest = dir.join("target.json");
        let st = UserStore::default_store("a.basalt", "b.gguf", true);
        assert!(save_user_store(&dest, &st).is_err());
        assert!(dest.is_dir());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn user_store_roundtrip_and_sanitize() {
        let tmp_dir = std::env::temp_dir().join(format!("maxnova-cfg-test-{}", uuid::Uuid::new_v4()));
        let cfg_path = tmp_dir.join("maxnova_config.json");
        let mut st = UserStore::default_store("a.basalt", "b.gguf", true);
        st.profiles[0].egpu_vram_reserve_mib = 256; // normal startup guard >=1536
        st.profiles[0].max_concurrency = 99; // GGUF requested maximum <=8, actual engine capacity read back
        st.profiles[0].sanitize();
        assert_eq!(st.profiles[0].egpu_vram_reserve_mib, 1536);
        assert_eq!(st.profiles[0].max_concurrency, 8);
        save_user_store(&cfg_path, &st).unwrap();
        let loaded = load_user_store(&cfg_path, "a.basalt", "b.gguf", true);
        assert_eq!(loaded.active_profile_id, st.active_profile_id);
        assert_eq!(loaded.profiles.len(), 3);
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn corrupt_config_is_backed_up_and_reports_error() {
        let tmp_dir = std::env::temp_dir().join(format!("maxnova-cfg-corrupt-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let cfg_path = tmp_dir.join("maxnova_config.json");
        std::fs::write(&cfg_path, "{broken json").unwrap();
        let (st, err) = try_load_user_store(&cfg_path, "a.basalt", "b.gguf", false);
        assert!(err.is_some());
        assert_eq!(st.profiles.len(), 3);
        let backups: Vec<_> = std::fs::read_dir(&tmp_dir)
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().contains(".corrupt-"))
            .collect();
        assert_eq!(backups.len(), 1);
        assert_eq!(std::fs::read_to_string(backups[0].path()).unwrap(), "{broken json");
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
