#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
  #ifdef MTE_HIP_EXPORTS
    #define MTE_HIP_API __declspec(dllexport)
  #else
    #define MTE_HIP_API __declspec(dllimport)
  #endif
#else
  #define MTE_HIP_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define MTE_HIP_MAX_JOBS 96
#define MTE_HIP_MAX_NT   8

/* Unified ABI version: major=1, minor=17 (0x00010011). Backward-compatible with all v16 exports. */
#define MTE_HIP_ABI_VERSION_MAJOR 1u
#define MTE_HIP_ABI_VERSION_MINOR 17u
#define MTE_HIP_ABI_VERSION       ((MTE_HIP_ABI_VERSION_MAJOR << 16) | MTE_HIP_ABI_VERSION_MINOR)

/* Capability flags */
#define MTE_HIP_CAP_BRANCHLESS_UE4M3   (1u << 0)
#define MTE_HIP_CAP_DYNAMIC_PHASE      (1u << 1)
#define MTE_HIP_CAP_ASYNC_DECODE       (1u << 2)
#define MTE_HIP_CAP_ASYNC_PREFILL      (1u << 3)
#define MTE_HIP_CAP_CPU_SIM            (1u << 4)
#define MTE_HIP_CAP_MALL2_PINGPONG     (1u << 5)
#define MTE_HIP_CAP_SINGLE_OVERLAP     (1u << 6)
#define MTE_HIP_CAP_VALU_FP4_LUT       (1u << 7)

/* Dynamic execution phase modes */
enum MteHipPhaseMode {
    MTE_HIP_PHASE_AUTO           = 0, /* mall2 for n_u <= thresh, single_overlap for > thresh */
    MTE_HIP_PHASE_SINGLE_MALL    = 1, /* 1x16 MiB MALL-hot single stream */
    MTE_HIP_PHASE_MALL2_PINGPONG = 2, /* 2x8 MiB ping-pong MALL-resident dual stream */
    MTE_HIP_PHASE_SINGLE_OVERLAP = 3, /* 1x16 MiB MALL-hot + dequant/gather/SwiGLU overlap */
    MTE_HIP_PHASE_DUAL_PINGPONG  = 4, /* 2x16 MiB ping-pong dual stream */
    MTE_HIP_PHASE_CPU_SIM        = 5  /* Pure CPU simulation (no GPU/HIP calls) */
};

typedef struct MteHipCaps {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t flags;
    int32_t  mall_size_mib;
    int32_t  auto_thresh_toks;
    int32_t  active_phase;
    int32_t  cpu_sim_active;
    char     arch_name[32];
} MteHipCaps;

typedef struct MteHipStats {
    uint32_t struct_size;
    uint64_t pf_single_calls;
    uint64_t pf_dual_calls;
    uint64_t pf_mall2_calls;
    uint64_t pf_overlap_calls;
    uint64_t pf_cpu_sim_calls;
    uint64_t decode_calls;
    uint64_t decode_cpu_sim_calls;
    uint64_t async_prefill_submits;
    uint64_t async_prefill_finishes;
    int32_t  pf_u_min;
    int32_t  pf_u_max;
    int32_t  active_phase;
    int32_t  decode_inflight;
    int32_t  prefill_inflight;
    double   last_dispatch_us;
    double   avg_dispatch_us;
} MteHipStats;

typedef struct MteHipNvfp4Job {
    const uint8_t* blob;
    int32_t nt;
    const void* nact[MTE_HIP_MAX_NT]; /* block_q8_0* per token */
    float* out[MTE_HIP_MAX_NT];       /* float[n_embd] per token */
} MteHipNvfp4Job;

typedef struct MteHipNvfp4Batch {
    int32_t n_jobs;
    int32_t n_embd;
    int32_t n_ff;
    size_t up_off;
    size_t down_off;
    size_t blob_bytes;
    size_t tail_off;      /* offset of FP32 {s_gate, s_up, s_down, 0} inside blob; 0 if unused */
    int32_t has_tail;     /* 1 if blob has FP32 tail scales */
    float swiglu_limit;
    float gate_softcap;
    float up_softcap;
    int32_t gelu;
    const MteHipNvfp4Job* jobs;
} MteHipNvfp4Batch;

typedef struct MteHipPrefillExpert {
    const uint8_t* blob;
    int32_t row_off;
    int32_t n_rows;
} MteHipPrefillExpert;

typedef struct MteHipPrefillF16Batch {
    int32_t n_unique_toks;
    int32_t n_experts;
    int32_t total_rows;
    int32_t n_embd;
    int32_t n_ff;
    size_t up_off;
    size_t down_off;
    size_t blob_bytes;
    size_t tail_off;
    int32_t has_tail;
    float swiglu_limit;
    float gate_softcap;
    float up_softcap;
    int32_t gelu;
    const uint16_t* h_x_f16;          /* [n_unique_toks, n_embd] FP16 */
    const MteHipPrefillExpert* experts;
    const int32_t* h_row_tok_slot;    /* [total_rows] in [0, n_unique_toks) */
    const int32_t* h_tok_row_idx;     /* [n_unique_toks * 8], -1 terminated */
    const float* h_tok_row_w;         /* [n_unique_toks * 8] */
    uint16_t* h_out_bf16;             /* [n_unique_toks, n_embd] BF16 pre-combined sum */
} MteHipPrefillF16Batch;

/* === v16 Core Exports (100% ABI compatible) === */
/* device_id >= 0: AMD HIP device; device_id == -1 (or MTE_HIP_CPU_SIM=1): pure CPU simulation mode. */
MTE_HIP_API int mte_hip_init(int device_id, char* err_buf, int err_cap);
MTE_HIP_API int mte_hip_register_host(void* ptr, size_t bytes, uint64_t* out_dev_ptr);
MTE_HIP_API int mte_hip_unregister_host(void* ptr);
MTE_HIP_API int mte_hip_run_nvfp4_multi(const MteHipNvfp4Batch* batch);
MTE_HIP_API int mte_hip_run_nvfp4_prefill_f16(const MteHipPrefillF16Batch* batch);
MTE_HIP_API int mte_hip_submit_nvfp4_multi(const MteHipNvfp4Batch* batch);
MTE_HIP_API int mte_hip_finish_nvfp4_multi(void);
MTE_HIP_API void mte_hip_shutdown(void);

/* === v17 Unified ABI, Dynamic Phase, Async Prefill & CPU Self-Test Exports === */
MTE_HIP_API uint32_t mte_hip_get_abi_version(void);
MTE_HIP_API int mte_hip_get_capabilities(MteHipCaps* out);
MTE_HIP_API int mte_hip_set_phase(int32_t phase_mode, int32_t auto_thresh_toks);
MTE_HIP_API int mte_hip_get_stats(MteHipStats* out);
MTE_HIP_API int mte_hip_submit_nvfp4_prefill_f16(const MteHipPrefillF16Batch* batch);
MTE_HIP_API int mte_hip_finish_nvfp4_prefill_f16(void);
MTE_HIP_API int mte_hip_poll_async(int32_t* decode_inflight, int32_t* prefill_inflight);
MTE_HIP_API int mte_hip_cpu_selftest(int32_t* out_failed_codes);
MTE_HIP_API float mte_hip_ue4m3_ref_cpu(uint32_t x);

#ifdef __cplusplus
}
#endif
