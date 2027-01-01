#![recursion_limit = "256"]
//! MaxNova v5.0 Rust native engine manager, workers (iGPU v5 & Dual-GPU Basalt v17),
//! Windows Job guard, hardware telemetry, auto policy, paged KV & speculative controller.
//! ZERO Python runtime calls.

pub mod agent_bridge;
pub mod cache;
pub mod client_adapters;
pub mod config;
pub mod downloader;
pub mod engine_mgr;
pub mod env_check;
pub mod hw_profile;
pub mod job;
pub mod dual_gguf_stdio;
mod dual_gguf_launch;
pub mod models;
pub mod proc_diag;
pub mod updater;
pub mod glm53_text_reference;
pub(crate) mod model_sidecars;
pub mod model_family_registry;
pub mod qwen38_shape_adapter;
pub mod qwen38_dense_cpu_lab;
pub mod qwen38_text_model;
pub mod qwen38_cuda_gemv;
pub mod qwen38_cuda_forward;
#[cfg(any(windows,test))]
mod qwen38_cuda_context;
#[cfg(windows)]
pub mod qwen38_cuda_windows;
pub mod muse_glimmer_text_reference;
mod basalt_pack_metadata;
pub mod model_budget;
pub mod capacity_admission;
pub mod capacity_identity;
pub mod capacity_wire;
pub mod capacity_wddm;
pub mod capacity_dxgi;
pub mod capacity_os_probe;
mod capacity_probe_owner;
pub mod preemption_contract;
pub mod policy;
pub mod scheduler;
pub mod tech_registry;
pub mod telemetry;
pub mod think_guard;
pub mod worker_basalt;
pub mod worker_exl3;
pub mod worker_igpu;

pub use config::{
    ENGINE_DISPLAY_NAME, ENGINE_NAME, ENGINE_VERSION, SEMVER,
    DEFAULT_PORT, LOOPBACK_HOST, CTX_1M, CTX_LEGACY,
    AppPrefs, Appearance, Profile, RuntimeConfig, SamplingDefaults, UserStore, V5ModePreset,
    resolve_v5_mode,
};
pub use engine_mgr::{EngineManager, GenEvent, GenRequest, NativeJsonConstraint, MODEL_ID};
pub use job::{spawn_owned, JobGuard};
pub use models::{LocalModelInfo, GgufMeta, scan_local_models};
pub use policy::{AutoPolicyDecision, AutoPolicyInput, HardwareTier, select_auto_policy};
pub use proc_diag::{EngineLifecycleState, FiveStateReadiness, StartupStage, WorkerFailureDiag};
pub use scheduler::{NovaConcurrentScheduler, SchedulerStatus};
pub use telemetry::{HwTelemetrySnapshot, RamTierInfo, detect_igpu_name, detect_system_ram_tier};
pub use think_guard::{ActiveRequestState, HistoryEntry, SessionTotals, ThinkEvent, ThinkGuard, ThinkStreamSplitter, Timings};
pub use worker_basalt::{BasaltServeWorker, BasaltWorkerConfig, BasaltSamplingParams};
pub use worker_exl3::{CrucibleExl3Worker, Exl3WorkerConfig, Exl3SamplingParams};
pub use worker_igpu::{MaxNovaFusionWorker, FusionWorkerConfig, FusionSamplingParams};
