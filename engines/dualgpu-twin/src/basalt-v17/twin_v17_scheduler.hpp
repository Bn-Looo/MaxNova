#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace twin_v17 {

constexpr uint32_t kExpectedHipAbi = 0x00010011u; /* major=1, minor=17 */
constexpr int64_t  kVramSoftReserveMiB = 1536;
constexpr int64_t  kVramHardFloorMiB   = 1024;

enum ReturnCode : int {
    TWIN_RC_OK                    = 0,
    TWIN_RC_NO_NVIDIA_DEVICE      = 10,
    TWIN_RC_CUDA_DRIVER_ERROR     = 11,
    TWIN_RC_VRAM_BELOW_HARD_FLOOR = 12,
    TWIN_RC_VRAM_BELOW_SOFT_WARN  = 13,
    TWIN_RC_ABI_MISMATCH          = 14,
    TWIN_RC_MODEL_SHA_MISMATCH    = 15,
    TWIN_RC_HIP_DLL_MISSING       = 16,
    TWIN_RC_INVALID_ARGS          = 17,
};

enum DispatchTarget : int {
    TARGET_CPU_ONLY         = 0,
    TARGET_HIP_MALL2        = 1,
    TARGET_HIP_OVERLAP      = 2,
    TARGET_HIP_SINGLE_MALL  = 3,
    TARGET_HIP_DECODE_VALU  = 4,
    TARGET_CUDA_PRIMARY     = 5,
    TARGET_CPU_SIM          = 6,
};

struct CostConfig {
    double link_bw_gbps       = 3.2;     /* USB4/Thunderbolt effective payload GB/s */
    double hip_launch_us      = 85.0;    /* HIP WDDM dispatch fixed cost */
    double cuda_launch_us     = 42.0;    /* CUDA sm_120 dispatch fixed cost */
    double hip_tflops_fp16    = 38.0;    /* gfx1151 40CU sustainable FP16 TFLOP/s */
    double cpu_gflops         = 420.0;   /* Zen 5 AVX-512 sustainable FP32/BF16 GFLOP/s */
    double cold_hit_ema_alpha = 0.15;    /* EMA smoothing for cold expert hit rate */
    int32_t auto_thresh_toks  = 128;     /* <= 128 -> mall2, > 128 -> single_overlap */
    int64_t soft_reserve_mib  = kVramSoftReserveMiB;
    int64_t hard_floor_mib    = kVramHardFloorMiB;
    bool enable_double_buffer = true;
    bool allow_cpu_sim        = false;
};

struct RouteInput {
    int32_t n_unique_toks     = 0;
    int32_t n_experts         = 0;
    int32_t total_rows        = 0;
    int32_t n_embd            = 2048;
    int32_t n_ff              = 512;
    bool    is_decode         = false;
    bool    nvidia_present    = false;
    bool    hip_ready         = false;
    int64_t nvidia_free_mib   = 0;
    double  cold_expert_ratio = 0.25;
};

struct RouteDecision {
    DispatchTarget target          = TARGET_CPU_ONLY;
    ReturnCode     guard_rc        = TWIN_RC_OK;
    bool           use_double_buf  = false;
    bool           throttle_offload = false;
    int32_t        hip_phase_mode  = 0; /* maps to MteHipPhaseMode */
    double         est_hip_us      = 0.0;
    double         est_cpu_us      = 0.0;
    double         est_pcie_us     = 0.0;
    const char*    reason          = "init";
};

inline ReturnCode check_vram_guard(int64_t free_mib,
                                   int64_t soft_reserve_mib = kVramSoftReserveMiB,
                                   int64_t hard_floor_mib   = kVramHardFloorMiB) {
    if (free_mib < hard_floor_mib)   return TWIN_RC_VRAM_BELOW_HARD_FLOOR;
    if (free_mib < soft_reserve_mib) return TWIN_RC_VRAM_BELOW_SOFT_WARN;
    return TWIN_RC_OK;
}

class CostAwareScheduler {
public:
    explicit CostAwareScheduler(const CostConfig& cfg = CostConfig{})
        : cfg_(cfg) {}

    void set_config(const CostConfig& cfg) { cfg_ = cfg; }
    const CostConfig& config() const { return cfg_; }

    void update_cold_hit_rate(double observed_cold_ratio) {
        const double clamped = std::clamp(observed_cold_ratio, 0.0, 1.0);
        cold_hit_ema_ = (1.0 - cfg_.cold_hit_ema_alpha) * cold_hit_ema_
                      + cfg_.cold_hit_ema_alpha * clamped;
    }

    double cold_hit_ema() const { return cold_hit_ema_; }

    RouteDecision decide(const RouteInput& in) const {
        RouteDecision d{};
        if (in.n_unique_toks <= 0 || in.n_experts <= 0 || in.total_rows <= 0) {
            d.target = TARGET_CPU_ONLY;
            d.guard_rc = TWIN_RC_INVALID_ARGS;
            d.reason = "invalid_batch_dims";
            return d;
        }

        // Estimate FLOPs: gate+up (2 * embd * ff) + down (embd * ff) = 3 * 2 * total_rows * embd * ff
        const double flops = 6.0 * (double)in.total_rows * (double)in.n_embd * (double)in.n_ff;
        // Activation bytes H2D (FP16) + D2H (BF16)
        const double act_bytes = 2.0 * (double)in.n_unique_toks * (double)in.n_embd * 2.0;
        const double pcie_us = (cfg_.link_bw_gbps > 0.0)
            ? (act_bytes / (cfg_.link_bw_gbps * 1e3)) /* bytes / (GB/s * 1e-6s) */
            : 0.0;
        const double hip_compute_us = flops / (cfg_.hip_tflops_fp16 * 1e6);
        const double cpu_compute_us = flops / (cfg_.cpu_gflops * 1e3);

        d.est_pcie_us = pcie_us;
        d.est_hip_us  = cfg_.hip_launch_us + hip_compute_us + pcie_us;
        d.est_cpu_us  = cpu_compute_us;

        // Check NVIDIA VRAM guardrail if NVIDIA is present
        if (in.nvidia_present) {
            d.guard_rc = check_vram_guard(in.nvidia_free_mib, cfg_.soft_reserve_mib, cfg_.hard_floor_mib);
            if (d.guard_rc == TWIN_RC_VRAM_BELOW_HARD_FLOOR) {
                d.target = TARGET_CPU_ONLY;
                d.throttle_offload = true;
                d.reason = "vram_hard_floor_breached_abort_gpu";
                return d;
            }
            if (d.guard_rc == TWIN_RC_VRAM_BELOW_SOFT_WARN) {
                d.throttle_offload = true;
            }
        } else {
            d.guard_rc = TWIN_RC_NO_NVIDIA_DEVICE;
        }

        if (cfg_.allow_cpu_sim && !in.nvidia_present) {
            d.target = TARGET_CPU_SIM;
            d.hip_phase_mode = 5; /* MTE_HIP_PHASE_CPU_SIM */
            d.use_double_buf = cfg_.enable_double_buffer;
            d.reason = "cpu_sim_mode_active";
            return d;
        }

        if (!in.hip_ready) {
            d.target = in.nvidia_present ? TARGET_CUDA_PRIMARY : TARGET_CPU_ONLY;
            d.reason = in.nvidia_present ? "hip_unavailable_cuda_only" : "no_gpu_cpu_fallback";
            return d;
        }

        // If under soft VRAM warning, prefer single 16 MiB MALL-hot buffer to minimize memory pressure
        if (d.throttle_offload) {
            d.target = TARGET_HIP_SINGLE_MALL;
            d.hip_phase_mode = 1; /* MTE_HIP_PHASE_SINGLE_MALL */
            d.use_double_buf = false;
            d.reason = "vram_soft_reserve_throttle_single_mall";
            return d;
        }

        if (in.is_decode) {
            if (d.est_hip_us < d.est_cpu_us || in.n_experts >= 8) {
                d.target = TARGET_HIP_DECODE_VALU;
                d.hip_phase_mode = 2; /* MALL2 best for small decode batches */
                d.use_double_buf = false;
                d.reason = "decode_valu_fast";
            } else {
                d.target = TARGET_CPU_ONLY;
                d.reason = "decode_cpu_cheaper_than_pcie";
            }
            return d;
        }

        // Prefill phase selection based on batch size and cost model
        if (in.n_unique_toks <= cfg_.auto_thresh_toks) {
            if (d.est_hip_us <= d.est_cpu_us * 1.15) {
                d.target = TARGET_HIP_MALL2;
                d.hip_phase_mode = 2; /* MTE_HIP_PHASE_MALL2_PINGPONG */
                d.use_double_buf = cfg_.enable_double_buffer;
                d.reason = "prefill_small_mall2_pingpong";
            } else {
                d.target = TARGET_CPU_ONLY;
                d.reason = "prefill_tiny_cpu_lower_latency";
            }
        } else {
            d.target = TARGET_HIP_OVERLAP;
            d.hip_phase_mode = 3; /* MTE_HIP_PHASE_SINGLE_OVERLAP */
            d.use_double_buf = cfg_.enable_double_buffer;
            d.reason = "prefill_large_single_overlap";
        }
        return d;
    }

private:
    CostConfig cfg_;
    double cold_hit_ema_ = 0.25;
};

} // namespace twin_v17
