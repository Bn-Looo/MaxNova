#![recursion_limit = "256"]
//! MaxNova v5.0 Rust native engine manager, workers (iGPU v5 & Dual-GPU Basalt v17),
//! Windows Job guard, hardware telemetry, auto policy, paged KV & speculative controller.
//! ZERO Python runtime calls.

pub mod cache;
pub mod config;
pub mod engine_mgr;
pub mod job;
pub mod models;
pub mod policy;
pub mod scheduler;
pub mod telemetry;
pub mod think_guard;
pub mod worker_basalt;
pub mod worker_igpu;

pub use config::{
    ENGINE_DISPLAY_NAME, ENGINE_NAME, ENGINE_VERSION, SEMVER,
    DEFAULT_PORT, LOOPBACK_HOST, CTX_1M, CTX_LEGACY,
    AppPrefs, Appearance, Profile, RuntimeConfig, SamplingDefaults, UserStore, V5ModePreset,
    resolve_v5_mode,
};
pub use engine_mgr::{EngineManager, GenEvent, GenRequest, MODEL_ID};
pub use job::{kill_process_tree, JobGuard};
pub use models::{LocalModelInfo, GgufMeta, scan_local_models};
pub use policy::{AutoPolicyDecision, AutoPolicyInput, HardwareTier, select_auto_policy};
pub use scheduler::{NovaConcurrentScheduler, SchedulerStatus};
pub use telemetry::{HwTelemetrySnapshot, RamTierInfo, detect_igpu_name, detect_system_ram_tier};
pub use think_guard::{ActiveRequestState, HistoryEntry, SessionTotals, ThinkEvent, ThinkGuard, ThinkStreamSplitter, Timings};
pub use worker_basalt::{BasaltServeWorker, BasaltWorkerConfig, BasaltSamplingParams};
pub use worker_igpu::{MaxNovaFusionWorker, FusionWorkerConfig, FusionSamplingParams};
