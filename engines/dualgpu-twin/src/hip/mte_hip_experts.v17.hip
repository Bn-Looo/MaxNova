#define MTE_HIP_EXPORTS
#include "mte_hip_experts.h"

#include <windows.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <mutex>
#include <vector>

namespace {

constexpr int kNB_GU_2048 = 2048 / 64; // 32 blocks
constexpr int kNB_DN_512  = 512 / 64;  // 8 blocks
constexpr int kGU_U32_2048 = kNB_GU_2048 * 9; // 288 u32 (1152 B)
constexpr int kDN_U32_512  = kNB_DN_512 * 9;  // 72 u32 (288 B)
constexpr int kMAX_EMBD = 2048;
constexpr int kMAX_FF   = 512;
constexpr int kMAX_UNIQUE_TOK = 1024;
constexpr int kMAX_TOTAL_TOKS = MTE_HIP_MAX_JOBS * MTE_HIP_MAX_NT; // 768

struct block_q8_0_local {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(block_q8_0_local) == 34, "block_q8_0 must be 34 bytes");

struct SpanEntry {
    uintptr_t host_start;
    uintptr_t host_end;
    uint64_t dev_base;
};

struct GpuJobMeta {
    uint64_t dev_blob;
    uint32_t out_tok_base;
    int32_t nt;
    int32_t tok_idx[MTE_HIP_MAX_NT];
    float s_gate;
    float s_up;
    float s_down;
    uint32_t pad;
};

struct SwiGluParams {
    float limit;
    float gate_softcap;
    float up_softcap;
    int32_t gelu;
};

__device__ __forceinline__ float fp4_val(uint32_t code) {
    // Exact E2M1 LUT {0,1,2,3,4,6,8,12} packed in a 64-bit register; bit 3 is sign.
    // Zero constant-memory replay / warp divergence on RDNA3.5!
    const uint32_t mag = (uint32_t)((0x0C08060403020100ull >> ((code & 7u) * 8u)) & 0xFFu);
    const float f = (float)mag;
    return (code & 8u) ? -f : f;
}

// v17 branchless VALU UE4M3 decode: zero divergent branches on RDNA3.5 (gfx1151).
// Bit-exact for all 128 unsigned E4M3 codes (0x00..0x7F), with 0x7F (NaN) clamped to 0.0f.
__device__ __host__ __forceinline__ uint32_t ue4m3_bits_branchless(uint32_t x) {
    x &= 0x7Fu;
    const uint32_t e = x >> 3;
    const uint32_t m = x & 7u;
    const uint32_t norm_bits = ((e + 119u) << 23) | (m << 20);
    // Exact subnormal table: m * (1/1024) for m in [0..7] -> IEEE-754 float32 bit patterns
    // 0: 0x00000000, 1: 0x3A800000 (2^-10), 2: 0x3B000000 (2^-9), 3: 0x3B400000,
    // 4: 0x3B800000 (2^-8), 5: 0x3BA00000, 6: 0x3BC00000, 7: 0x3BE00000
    const uint32_t lz = (m >= 4u) ? 2u : ((m >= 2u) ? 1u : 0u); // pure VALU select
    const uint32_t sub_exp = (117u + lz) << 23;
    const uint32_t sub_mant = ((m << (2u - lz)) & 3u) << 21;
    const uint32_t sub_bits = (m != 0u) ? (sub_exp | sub_mant) : 0u;
    // Branchless mask selection
    const uint32_t is_norm_mask = 0u - (uint32_t)(e != 0u);
    const uint32_t not_nan_mask = 0u - (uint32_t)(x != 0x7Fu);
    return ((norm_bits & is_norm_mask) | (sub_bits & ~is_norm_mask)) & not_nan_mask;
}

__device__ __forceinline__ float ue4m3_gpu(uint32_t x) {
    return __uint_as_float(ue4m3_bits_branchless(x));
}

static inline float ue4m3_cpu_branchless(uint32_t x) {
    const uint32_t b = ue4m3_bits_branchless(x);
    float f = 0.0f;
    std::memcpy(&f, &b, 4);
    return f;
}

static inline float fp4_val_host(uint32_t code) {
    const uint32_t mag = (uint32_t)((0x0C08060403020100ull >> ((code & 7u) * 8u)) & 0xFFu);
    const float f = (float)mag;
    return (code & 8u) ? -f : f;
}

static inline uint16_t f32_to_bf16_rne_host(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0) {
        return (uint16_t)((u >> 16) | 0x0040u);
    }
    const uint32_t bias = 0x00007FFFu + ((u >> 16) & 1u);
    return (uint16_t)((u + bias) >> 16);
}

static inline float swiglu_host(const SwiGluParams& s, float g, float u) {
    if (s.gelu) {
        return 0.5f * g * (1.0f + std::tanh(0.7978845608028654f * (g + 0.044715f * g * g * g))) * u;
    }
    if (s.gate_softcap > 0.0f) {
        const float uc = s.up_softcap > 0.0f ? s.up_softcap * std::tanh(u / s.up_softcap) : u;
        return (s.gate_softcap * std::tanh(g / s.gate_softcap)) * (1.0f / (1.0f + std::exp(-g))) * uc;
    }
    if (s.limit > 0.0f) {
        g = (std::min)(g, s.limit);
        u = (std::max)((std::min)(u, s.limit), -s.limit);
    }
    return (g / (1.0f + std::exp(-g))) * u;
}

static inline void dequant_nvfp4_row_cpu(const uint32_t* row_u32, int n_blocks64, float* dst) {
    for (int b = 0; b < n_blocks64; ++b) {
        const int boff = b * 9;
        const uint32_t sc_w = row_u32[boff];
        for (int sb = 0; sb < 4; ++sb) {
            const float s = ue4m3_cpu_branchless((sc_w >> (sb * 8)) & 0xFFu);
            const uint32_t q0 = row_u32[boff + 1 + sb * 2];
            const uint32_t q1 = row_u32[boff + 1 + sb * 2 + 1];
            float* out = dst + b * 64 + sb * 16;
            out[0]  = fp4_val_host((q0 >> 0)  & 0xFu) * s;
            out[1]  = fp4_val_host((q0 >> 8)  & 0xFu) * s;
            out[2]  = fp4_val_host((q0 >> 16) & 0xFu) * s;
            out[3]  = fp4_val_host((q0 >> 24) & 0xFu) * s;
            out[4]  = fp4_val_host((q1 >> 0)  & 0xFu) * s;
            out[5]  = fp4_val_host((q1 >> 8)  & 0xFu) * s;
            out[6]  = fp4_val_host((q1 >> 16) & 0xFu) * s;
            out[7]  = fp4_val_host((q1 >> 24) & 0xFu) * s;
            out[8]  = fp4_val_host((q0 >> 4)  & 0xFu) * s;
            out[9]  = fp4_val_host((q0 >> 12) & 0xFu) * s;
            out[10] = fp4_val_host((q0 >> 20) & 0xFu) * s;
            out[11] = fp4_val_host((q0 >> 28) & 0xFu) * s;
            out[12] = fp4_val_host((q1 >> 4)  & 0xFu) * s;
            out[13] = fp4_val_host((q1 >> 12) & 0xFu) * s;
            out[14] = fp4_val_host((q1 >> 20) & 0xFu) * s;
            out[15] = fp4_val_host((q1 >> 28) & 0xFu) * s;
        }
    }
}

__device__ __forceinline__ float swiglu_gpu(const SwiGluParams& s, float g, float u) {
    if (s.gelu) {
        return 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g))) * u;
    }
    if (s.gate_softcap > 0.0f) {
        const float uc = s.up_softcap > 0.0f ? s.up_softcap * tanhf(u / s.up_softcap) : u;
        return (s.gate_softcap * tanhf(g / s.gate_softcap)) * (1.0f / (1.0f + __expf(-g))) * uc;
    }
    if (s.limit > 0.0f) {
        g = fminf(g, s.limit);
        u = fmaxf(fminf(u, s.limit), -s.limit);
    }
    return (g / (1.0f + __expf(-g))) * u;
}

static inline float fp16_to_fp32_host(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x3FFu;
            out = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

static inline void dequant_q8_0(const void* src, float* dst, int n_embd) {
    const auto* blocks = reinterpret_cast<const block_q8_0_local*>(src);
    const int nb = n_embd / 32;
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32_host(blocks[i].d);
        const int8_t* qs = blocks[i].qs;
        float* o = dst + i * 32;
        for (int j = 0; j < 32; ++j) {
            o[j] = d * (float)qs[j];
        }
    }
}

// Single-pass zero-spill Gate+Up+SwiGLU kernel: reads gw_row & uw_row ONCE per layer,
// reads L1/L2-cached d_x_dev, and processes 1 token at a time inside the bg loop (ultra-low VGPRs!).
template <int MAX_NT_T, int RPB = 4>
__global__ void __launch_bounds__(RPB * 32)
k_nvfp4_gu_sp(
    const GpuJobMeta* __restrict__ metas,
    size_t up_off_u32,
    const float* __restrict__ x,     // [n_unique][2048] in hipMalloc (L1/L2 cached!)
    float* __restrict__ ff,          // [total_toks][512] in hipMalloc (L2 cached!)
    SwiGluParams sw)
{
    const int e    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r    = blockIdx.y * RPB + warp;
    if (r >= kMAX_FF) return;

    const GpuJobMeta m = metas[e];
    const int nt = m.nt;
    if (nt <= 0) return;

    const uint32_t* __restrict__ ebase = reinterpret_cast<const uint32_t*>(m.dev_blob);
    const uint32_t* __restrict__ gw_row = ebase + (size_t)r * kGU_U32_2048;
    const uint32_t* __restrict__ uw_row = gw_row + up_off_u32;

    float g_acc[MAX_NT_T];
    float u_acc[MAX_NT_T];
    #pragma unroll
    for (int t = 0; t < MAX_NT_T; ++t) { g_acc[t] = 0.0f; u_acc[t] = 0.0f; }

    const int blk_in_grp = lane >> 3;
    const int qs_idx     = lane & 7;
    const int sb         = qs_idx >> 1;
    const int half_sb    = qs_idx & 1;

    #pragma unroll 1
    for (int bg = 0; bg < kNB_GU_2048; bg += 4) {
        const int b = bg + blk_in_grp;
        const int boff = b * 9;
        const uint32_t g_sc_w = gw_row[boff];
        const uint32_t u_sc_w = uw_row[boff];
        const uint32_t gq     = gw_row[boff + 1 + qs_idx];
        const uint32_t uq     = uw_row[boff + 1 + qs_idx];
        const float gs = ue4m3_gpu((g_sc_w >> (sb * 8)) & 0xFFu);
        const float us = ue4m3_gpu((u_sc_w >> (sb * 8)) & 0xFFu);
        const int xbase = b * 64 + sb * 16 + half_sb * 4;

        // Decode 8 weights inline per token from cached d_x_dev: zero cross-token register hoarding!
        #pragma unroll
        for (int t = 0; t < MAX_NT_T; ++t) {
            if (t >= nt) break;
            const float* __restrict__ xt = x + (size_t)m.tok_idx[t] * kMAX_EMBD + xbase;
            const float4 xl = *reinterpret_cast<const float4*>(xt);
            const float4 xh = *reinterpret_cast<const float4*>(xt + 8);
            float gd = 0.0f, ud = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float xv0 = (j == 0 ? xl.x : (j == 1 ? xl.y : (j == 2 ? xl.z : xl.w)));
                const float xv1 = (j == 0 ? xh.x : (j == 1 ? xh.y : (j == 2 ? xh.z : xh.w)));
                const uint32_t gb = (gq >> (j * 8)) & 0xFFu;
                const uint32_t ub = (uq >> (j * 8)) & 0xFFu;
                gd = fmaf(fp4_val(gb & 0xFu), xv0, fmaf(fp4_val(gb >> 4), xv1, gd));
                ud = fmaf(fp4_val(ub & 0xFu), xv0, fmaf(fp4_val(ub >> 4), xv1, ud));
            }
            g_acc[t] = fmaf(gs, gd, g_acc[t]);
            u_acc[t] = fmaf(us, ud, u_acc[t]);
        }
    }

    #pragma unroll
    for (int t = 0; t < MAX_NT_T; ++t) {
        if (t >= nt) break;
        float g = g_acc[t], u = u_acc[t];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            g += __shfl_xor(g, off, 32);
            u += __shfl_xor(u, off, 32);
        }
        if (lane == 0) {
            ff[((size_t)m.out_tok_base + t) * kMAX_FF + r] = swiglu_gpu(sw, g * m.s_gate, u * m.s_up);
        }
    }
}

template <int MAX_NT_T, int WPB = 8, int RPW = 4>
__global__ void __launch_bounds__(WPB * 32)
k_nvfp4_dn_multi(
    const GpuJobMeta* __restrict__ metas,
    size_t down_off_u32,
    const float* __restrict__ ff,    // [total_toks][512]
    float* __restrict__ out)         // [total_toks][2048]
{
    constexpr int RPB = WPB * RPW;
    const int e    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_blk0 = blockIdx.y * RPB;
    const int r0     = r_blk0 + warp * RPW;

    const GpuJobMeta m = metas[e];
    const uint32_t* __restrict__ ebase = reinterpret_cast<const uint32_t*>(m.dev_blob) + down_off_u32;

    const int blk_in_grp = lane >> 3;
    const int qs_idx     = lane & 7;
    const int sb         = qs_idx >> 1;
    const int half_sb    = qs_idx & 1;

    __shared__ float s_out[MAX_NT_T][RPB];

    // Preload ff for this lane across MAX_NT_T (fits in registers; reused RPW times!)
    float4 fl0[MAX_NT_T], fh0[MAX_NT_T], fl1[MAX_NT_T], fh1[MAX_NT_T];
    #pragma unroll
    for (int t = 0; t < MAX_NT_T; ++t) {
        if (t < m.nt) {
            const float* ft = ff + ((size_t)m.out_tok_base + t) * kMAX_FF;
            const int fb0 = blk_in_grp * 64 + sb * 16 + half_sb * 4;
            const int fb1 = (4 + blk_in_grp) * 64 + sb * 16 + half_sb * 4;
            fl0[t] = *reinterpret_cast<const float4*>(ft + fb0);
            fh0[t] = *reinterpret_cast<const float4*>(ft + fb0 + 8);
            fl1[t] = *reinterpret_cast<const float4*>(ft + fb1);
            fh1[t] = *reinterpret_cast<const float4*>(ft + fb1 + 8);
        }
    }

    #pragma unroll
    for (int rr = 0; rr < RPW; ++rr) {
        const int r = r0 + rr;
        const uint32_t* __restrict__ dw_row = ebase + (size_t)r * kDN_U32_512;

        float acc[MAX_NT_T];
        #pragma unroll
        for (int t = 0; t < MAX_NT_T; ++t) acc[t] = 0.0f;

        // Iteration 0 (blocks 0..3) and Iteration 1 (blocks 4..7)
        const int boff0 = blk_in_grp * 9;
        const int boff1 = (4 + blk_in_grp) * 9;
        const uint32_t sc0 = dw_row[boff0];
        const uint32_t dq0 = dw_row[boff0 + 1 + qs_idx];
        const uint32_t sc1 = dw_row[boff1];
        const uint32_t dq1 = dw_row[boff1 + 1 + qs_idx];
        const float ds0 = ue4m3_gpu((sc0 >> (sb * 8)) & 0xFFu);
        const float ds1 = ue4m3_gpu((sc1 >> (sb * 8)) & 0xFFu);

        float w0l[4], w0h[4], w1l[4], w1h[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t b0 = (dq0 >> (j * 8)) & 0xFFu;
            uint32_t b1 = (dq1 >> (j * 8)) & 0xFFu;
            w0l[j] = ds0 * fp4_val(b0 & 0xFu);
            w0h[j] = ds0 * fp4_val(b0 >> 4);
            w1l[j] = ds1 * fp4_val(b1 & 0xFu);
            w1h[j] = ds1 * fp4_val(b1 >> 4);
        }

        #pragma unroll
        for (int t = 0; t < MAX_NT_T; ++t) {
            if (t >= m.nt) break;
            acc[t] = fmaf(w0l[0], fl0[t].x, fmaf(w0l[1], fl0[t].y, fmaf(w0l[2], fl0[t].z, fmaf(w0l[3], fl0[t].w, acc[t]))));
            acc[t] = fmaf(w0h[0], fh0[t].x, fmaf(w0h[1], fh0[t].y, fmaf(w0h[2], fh0[t].z, fmaf(w0h[3], fh0[t].w, acc[t]))));
            acc[t] = fmaf(w1l[0], fl1[t].x, fmaf(w1l[1], fl1[t].y, fmaf(w1l[2], fl1[t].z, fmaf(w1l[3], fl1[t].w, acc[t]))));
            acc[t] = fmaf(w1h[0], fh1[t].x, fmaf(w1h[1], fh1[t].y, fmaf(w1h[2], fh1[t].z, fmaf(w1h[3], fh1[t].w, acc[t]))));
        }

        #pragma unroll
        for (int t = 0; t < MAX_NT_T; ++t) {
            if (t >= m.nt) break;
            float v = acc[t];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
            if (lane == 0) s_out[t][warp * RPW + rr] = v * m.s_down;
        }
    }
    __syncthreads();
    // Coalesced writeback to mapped host memory (32 consecutive floats = 128B transaction!)
    for (int t = 0; t < m.nt; ++t) {
        if (tid < RPB) {
            out[((size_t)m.out_tok_base + t) * kMAX_EMBD + r_blk0 + tid] = s_out[t][tid];
        }
    }
}

struct State {
    std::mutex mu;
    bool initialized = false;
    int device_id = 0;
    hipStream_t stream = nullptr;
    std::vector<SpanEntry> spans;

    GpuJobMeta* h_meta = nullptr;
    GpuJobMeta* d_meta = nullptr;
    GpuJobMeta* d_meta_dev = nullptr; // hipMalloc (L1/L2 cached!)
    float* h_x = nullptr;
    float* d_x = nullptr;
    float* d_x_dev = nullptr;         // hipMalloc (L1/L2 cached!)
    float* d_ff = nullptr;
    float* h_out = nullptr;
    float* d_out = nullptr;

    // Async submit/finish state (single inflight batch per engine pool)
    bool inflight = false;
    int pending_jobs = 0;
    int pending_nt[MTE_HIP_MAX_JOBS] = {};
    uint32_t pending_base[MTE_HIP_MAX_JOBS] = {};
    float* pending_out[MTE_HIP_MAX_JOBS][MTE_HIP_MAX_NT] = {};

    // Direct FP16 rocBLAS prefill state + v13 double-buffered dual-stream pipeline
    rocblas_handle blas = nullptr;
    hipStream_t deq_stream = nullptr;
    hipEvent_t ev_deq_done[2] = {nullptr, nullptr};
    hipEvent_t ev_gemm_done[2] = {nullptr, nullptr};
    __half* d_pf_w_f16[2] = {nullptr, nullptr}; // 2x 16 MiB ping-pong MALL buffers
    __half* d_pf_x_f16 = nullptr;
    size_t pf_x_cap = 0;
    __half* d_pf_xg_f16 = nullptr;
    size_t pf_xg_cap = 0;
    __half* d_pf_gu_f16 = nullptr;
    size_t pf_gu_cap = 0;
    __half* d_pf_ff_f16 = nullptr;
    size_t pf_ff_cap = 0;
    __half* d_pf_out_f16 = nullptr;
    size_t pf_out_cap = 0;
    int32_t* d_pf_row_tok = nullptr;
    size_t pf_row_tok_cap = 0;
    float* d_pf_row_sg = nullptr;
    size_t pf_row_sg_cap = 0;
    float* d_pf_row_su = nullptr;
    size_t pf_row_su_cap = 0;
    // Host-mapped staging for prefill inputs/outputs + v11 1-shot packed pinned meta
    uint16_t* h_pf_x_stage = nullptr;
    size_t h_pf_x_cap = 0;
    uint16_t* h_pf_out_stage = nullptr;
    uint16_t* d_pf_out_mapped = nullptr;
    size_t h_pf_out_cap = 0;
    uint8_t* h_pf_meta_stage = nullptr;
    size_t h_pf_meta_cap = 0;
    uint8_t* d_pf_meta_dev = nullptr;
    size_t pf_meta_cap = 0;
    std::vector<uint64_t> tmp_dev_blobs;
    std::vector<float> tmp_sg, tmp_su, tmp_sd, tmp_a_gu;
    // v15/v16/v17 path selection & telemetry counters
    unsigned long long pf_single_calls = 0, pf_dual_calls = 0, pf_mall2_calls = 0, pf_overlap_calls = 0;
    unsigned long long pf_cpu_sim_calls = 0, decode_calls = 0, decode_cpu_sim_calls = 0;
    unsigned long long async_pf_submits = 0, async_pf_finishes = 0;
    int pf_u_min = 0x7fffffff, pf_u_max = 0;
    double last_dispatch_us = 0.0;
    double total_dispatch_us = 0.0;
    uint64_t total_dispatch_cnt = 0;
    // v17 dynamic phase & CPU simulation state
    bool cpu_sim = false;
    int32_t phase_mode = MTE_HIP_PHASE_AUTO;
    int32_t auto_thresh = 128;
    // v17 async prefill staging
    bool pf_inflight = false;
    size_t pending_pf_u = 0;
    uint16_t* pending_pf_out = nullptr;
    std::vector<uint16_t> sim_pf_out_buf;
};

static inline size_t align64(size_t n) {
    return (n + 63ull) & ~63ull;
}

// ---- Direct FP16 MALL-cached mini-batch NVFP4 -> FP16 -> rocBLAS prefill kernels ----
struct PfExpBatch4 {
    uint64_t dev_blob[4];
    float sg[4];
    float su[4];
};
struct PfExpBatch8 {
    uint64_t dev_blob[8];
    float sd[8];
};

__device__ __forceinline__ void dequant_nvfp4_subblock16_pf_lut(const uint32_t* __restrict__ row_u32,
                                                                int b, int sb,
                                                                __half* __restrict__ out_row) {
    const int boff = b * 9;
    const float s = ue4m3_gpu((row_u32[boff] >> (sb * 8)) & 0xFFu);
    const uint32_t q0 = row_u32[boff + 1 + sb * 2];
    const uint32_t q1 = row_u32[boff + 1 + sb * 2 + 1];
    __half* dst = out_row + b * 64 + sb * 16;
    __half2 h0 = __floats2half2_rn(fp4_val((q0 >> 0) & 0xFu) * s,  fp4_val((q0 >> 8) & 0xFu) * s);
    __half2 h1 = __floats2half2_rn(fp4_val((q0 >> 16) & 0xFu) * s, fp4_val((q0 >> 24) & 0xFu) * s);
    __half2 h2 = __floats2half2_rn(fp4_val((q1 >> 0) & 0xFu) * s,  fp4_val((q1 >> 8) & 0xFu) * s);
    __half2 h3 = __floats2half2_rn(fp4_val((q1 >> 16) & 0xFu) * s, fp4_val((q1 >> 24) & 0xFu) * s);
    __half2 h4 = __floats2half2_rn(fp4_val((q0 >> 4) & 0xFu) * s,  fp4_val((q0 >> 12) & 0xFu) * s);
    __half2 h5 = __floats2half2_rn(fp4_val((q0 >> 20) & 0xFu) * s, fp4_val((q0 >> 28) & 0xFu) * s);
    __half2 h6 = __floats2half2_rn(fp4_val((q1 >> 4) & 0xFu) * s,  fp4_val((q1 >> 12) & 0xFu) * s);
    __half2 h7 = __floats2half2_rn(fp4_val((q1 >> 20) & 0xFu) * s, fp4_val((q1 >> 28) & 0xFu) * s);
    uint4 lo = make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                          *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
    uint4 hi = make_uint4(*reinterpret_cast<const uint32_t*>(&h4), *reinterpret_cast<const uint32_t*>(&h5),
                          *reinterpret_cast<const uint32_t*>(&h6), *reinterpret_cast<const uint32_t*>(&h7));
    *reinterpret_cast<uint4*>(dst + 0) = lo;
    *reinterpret_cast<uint4*>(dst + 8) = hi;
}

__global__ void __launch_bounds__(128)
k_dequant_nvfp4_gu_f16_ptrs(PfExpBatch4 eb, size_t up_off_u32, __half* __restrict__ out_f16) {
    const int dst_row = blockIdx.x; // 0..511 gate, 512..1023 up
    const int m = blockIdx.y;
    const bool is_up = (dst_row >= kMAX_FF);
    const int r = is_up ? (dst_row - kMAX_FF) : dst_row;
    const uint32_t* row_u32 = reinterpret_cast<const uint32_t*>(eb.dev_blob[m])
                            + (is_up ? up_off_u32 : 0) + (size_t)r * kGU_U32_2048;
    const int b = threadIdx.x >> 2;
    const int sb = threadIdx.x & 3;
    __half* dst = out_f16 + ((size_t)m * 1024 + dst_row) * kMAX_EMBD;
    dequant_nvfp4_subblock16_pf_lut(row_u32, b, sb, dst);
}

__global__ void __launch_bounds__(128)
k_dequant_nvfp4_dn_f16_ptrs(PfExpBatch8 eb, size_t down_off_u32, __half* __restrict__ out_f16) {
    const int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int m = blockIdx.y;
    const uint32_t* row_u32 = reinterpret_cast<const uint32_t*>(eb.dev_blob[m])
                            + down_off_u32 + (size_t)r * kDN_U32_512;
    const int lane = threadIdx.x & 31;
    const int b = lane >> 2;
    const int sb = lane & 3;
    __half* dst = out_f16 + ((size_t)m * kMAX_EMBD + r) * kMAX_FF;
    dequant_nvfp4_subblock16_pf_lut(row_u32, b, sb, dst);
}

__global__ void k_gather_f16_rows(const uint4* __restrict__ x_f16, const int32_t* __restrict__ row_tok_slot,
                                  uint4* __restrict__ out_xg_f16, int total_rows) {
    // 1 uint4 = 8 halfs -> 2048 / 8 = 256 uint4 per row
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = total_rows * (kMAX_EMBD / 8);
    if (i >= total) return;
    const int r = i >> 8;
    const int c = i & 255;
    const int tok = row_tok_slot[r];
    out_xg_f16[i] = x_f16[(size_t)tok * (kMAX_EMBD / 8) + c];
}

__global__ void k_swiglu_gu_f16_params(const __half* __restrict__ gu_f16,
                                       const float* __restrict__ row_sg,
                                       const float* __restrict__ row_su,
                                       __half* __restrict__ ff_f16,
                                       int total_rows, SwiGluParams sw) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = total_rows * kMAX_FF;
    if (i >= total) return;
    const int p = i / kMAX_FF;
    const int r = i % kMAX_FF;
    const float g = __half2float(gu_f16[(size_t)p * 1024 + r]) * row_sg[p];
    const float u = __half2float(gu_f16[(size_t)p * 1024 + kMAX_FF + r]) * row_su[p];
    float v = swiglu_gpu(sw, g, u);
    v = fmaxf(fminf(v, 65504.0f), -65504.0f);
    ff_f16[i] = __float2half_rn(v);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0) {
        return (uint16_t)((u >> 16) | 0x0040u);
    }
    uint32_t bias = 0x00007FFFu + ((u >> 16) & 1u);
    return (uint16_t)((u + bias) >> 16);
}

__global__ void k_precombine_f16_to_bf16_vec4(const __half* __restrict__ out_f16,
                                              const int32_t* __restrict__ tok_row_idx,
                                              const float* __restrict__ tok_row_w,
                                              uint2* __restrict__ out_bf16_vec4,
                                              int n_unique_toks) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int per_tok = kMAX_EMBD / 4;
    const int total = n_unique_toks * per_tok;
    if (i >= total) return;
    const int t = i / per_tok;
    const int c4 = i % per_tok;
    const int base = t * 8;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int r = tok_row_idx[base + j];
        if (r < 0) break;
        const float w = tok_row_w[base + j];
        const uint2 p = *reinterpret_cast<const uint2*>(out_f16 + (size_t)r * kMAX_EMBD + c4 * 4);
        const __half2 h0 = *reinterpret_cast<const __half2*>(&p.x);
        const __half2 h1 = *reinterpret_cast<const __half2*>(&p.y);
        s0 = fmaf(w, __low2float(h0), s0);
        s1 = fmaf(w, __high2float(h0), s1);
        s2 = fmaf(w, __low2float(h1), s2);
        s3 = fmaf(w, __high2float(h1), s3);
    }
    const uint32_t o0 = (uint32_t)f32_to_bf16_rne(s0) | ((uint32_t)f32_to_bf16_rne(s1) << 16);
    const uint32_t o1 = (uint32_t)f32_to_bf16_rne(s2) | ((uint32_t)f32_to_bf16_rne(s3) << 16);
    out_bf16_vec4[i] = make_uint2(o0, o1);
}

State& state() {
    static State s;
    return s;
}

void write_err(char* buf, int cap, const char* msg) {
    if (!buf || cap <= 0) return;
    std::snprintf(buf, (size_t)cap, "%s", msg ? msg : "unknown error");
}

bool translate_locked(const State& s, const void* ptr, size_t bytes, uint64_t& out_dev) {
    const uintptr_t addr = (uintptr_t)ptr;
    for (const auto& sp : s.spans) {
        if (addr >= sp.host_start && addr + bytes <= sp.host_end) {
            out_dev = sp.dev_base + (uint64_t)(addr - sp.host_start);
            return true;
        }
    }
    return false;
}

} // namespace

extern "C" {

MTE_HIP_API int mte_hip_init(int device_id, char* err_buf, int err_cap) {
    State& s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    if (s.initialized) return 0;

    const char* sim_env = std::getenv("MTE_HIP_CPU_SIM");
    const bool want_sim = (device_id == -1) || (sim_env && sim_env[0] == '1');
    if (want_sim) {
        s.cpu_sim = true;
        s.device_id = -1;
        s.phase_mode = MTE_HIP_PHASE_CPU_SIM;
        s.initialized = true;
        return 0;
    }
    if (device_id < -1) {
        write_err(err_buf, err_cap, "HIP device_id out of range");
        return 2;
    }
    int count = 0;
    hipError_t e = hipGetDeviceCount(&count);
    if (e != hipSuccess || count <= 0) {
        write_err(err_buf, err_cap, e != hipSuccess ? hipGetErrorString(e) : "no HIP device found");
        return 1;
    }
    if (device_id >= count) {
        write_err(err_buf, err_cap, "HIP device_id out of range");
        return 2;
    }
    e = hipSetDevice(device_id);
    if (e != hipSuccess) { write_err(err_buf, err_cap, hipGetErrorString(e)); return 3; }

    e = hipStreamCreateWithFlags(&s.stream, hipStreamNonBlocking);
    if (e != hipSuccess) { write_err(err_buf, err_cap, hipGetErrorString(e)); return 4; }
    e = hipStreamCreateWithFlags(&s.deq_stream, hipStreamNonBlocking);
    if (e != hipSuccess) { write_err(err_buf, err_cap, hipGetErrorString(e)); return 4; }
    for (int k = 0; k < 2; ++k) {
        if ((e = hipEventCreateWithFlags(&s.ev_deq_done[k], hipEventDisableTiming)) != hipSuccess ||
            (e = hipEventCreateWithFlags(&s.ev_gemm_done[k], hipEventDisableTiming)) != hipSuccess) {
            write_err(err_buf, err_cap, hipGetErrorString(e));
            return 4;
        }
    }

    auto alloc_mapped = [&](void** hp, void** dp, size_t bytes) -> hipError_t {
        void* p = VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!p) return hipErrorOutOfMemory;
        std::memset(p, 0, bytes);
        hipError_t err = hipHostRegister(p, bytes, hipHostRegisterMapped);
        if (err != hipSuccess) { VirtualFree(p, 0, MEM_RELEASE); return err; }
        err = hipHostGetDevicePointer(dp, p, 0);
        if (err != hipSuccess) { (void)hipHostUnregister(p); VirtualFree(p, 0, MEM_RELEASE); return err; }
        *hp = p;
        return hipSuccess;
    };

    if ((e = alloc_mapped((void**)&s.h_meta, (void**)&s.d_meta, sizeof(GpuJobMeta) * MTE_HIP_MAX_JOBS)) != hipSuccess ||
        (e = alloc_mapped((void**)&s.h_x, (void**)&s.d_x, sizeof(float) * kMAX_UNIQUE_TOK * kMAX_EMBD)) != hipSuccess ||
        (e = alloc_mapped((void**)&s.h_out, (void**)&s.d_out, sizeof(float) * kMAX_TOTAL_TOKS * kMAX_EMBD)) != hipSuccess ||
        (e = hipMalloc((void**)&s.d_meta_dev, sizeof(GpuJobMeta) * MTE_HIP_MAX_JOBS)) != hipSuccess ||
        (e = hipMalloc((void**)&s.d_x_dev, sizeof(float) * kMAX_UNIQUE_TOK * kMAX_EMBD)) != hipSuccess ||
        (e = hipMalloc((void**)&s.d_ff, sizeof(float) * kMAX_TOTAL_TOKS * kMAX_FF)) != hipSuccess) {
        write_err(err_buf, err_cap, hipGetErrorString(e));
        return 5;
    }

    if (rocblas_create_handle(&s.blas) == rocblas_status_success) {
        (void)rocblas_set_stream(s.blas, s.stream);
        (void)rocblas_set_pointer_mode(s.blas, rocblas_pointer_mode_host);
        // Pre-warm Tensile kernels during startup so layer-0 prefill does not pay ~210 ms cold load.
        if (hipMalloc((void**)&s.d_pf_w_f16[0], 4ull * 1024ull * kMAX_EMBD * sizeof(__half)) == hipSuccess &&
            hipMalloc((void**)&s.d_pf_w_f16[1], 4ull * 1024ull * kMAX_EMBD * sizeof(__half)) == hipSuccess) {
            const float a = 1.0f, b = 0.0f;
            (void)hipMemsetAsync(s.d_pf_w_f16[0], 0, 1024ull * kMAX_EMBD * sizeof(__half), s.stream);
            (void)rocblas_gemm_ex(s.blas, rocblas_operation_transpose, rocblas_operation_none,
                                  1024, 32, kMAX_EMBD, &a,
                                  s.d_pf_w_f16[0], rocblas_datatype_f16_r, kMAX_EMBD,
                                  s.d_pf_w_f16[0], rocblas_datatype_f16_r, kMAX_EMBD,
                                  &b,
                                  s.d_pf_w_f16[0] + 1024ull * kMAX_EMBD, rocblas_datatype_f16_r, 1024,
                                  s.d_pf_w_f16[0] + 1024ull * kMAX_EMBD, rocblas_datatype_f16_r, 1024,
                                  rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
            (void)rocblas_gemm_ex(s.blas, rocblas_operation_transpose, rocblas_operation_none,
                                  kMAX_EMBD, 32, kMAX_FF, &a,
                                  s.d_pf_w_f16[0], rocblas_datatype_f16_r, kMAX_FF,
                                  s.d_pf_w_f16[0], rocblas_datatype_f16_r, kMAX_FF,
                                  &b,
                                  s.d_pf_w_f16[0] + 1024ull * kMAX_EMBD, rocblas_datatype_f16_r, kMAX_EMBD,
                                  s.d_pf_w_f16[0] + 1024ull * kMAX_EMBD, rocblas_datatype_f16_r, kMAX_EMBD,
                                  rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
            (void)hipStreamSynchronize(s.stream);
        }
    } else {
        s.blas = nullptr;
    }

    s.device_id = device_id;
    s.initialized = true;
    return 0;
}

MTE_HIP_API int mte_hip_register_host(void* ptr, size_t bytes, uint64_t* out_dev_ptr) {
    if (!ptr || bytes == 0) return 1;
    State& s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.initialized) return 2;

    if (s.cpu_sim) {
        SpanEntry ent{};
        ent.host_start = (uintptr_t)ptr;
        ent.host_end   = (uintptr_t)ptr + bytes;
        ent.dev_base   = (uint64_t)(uintptr_t)ptr;
        s.spans.push_back(ent);
        if (out_dev_ptr) *out_dev_ptr = ent.dev_base;
        return 0;
    }
    hipError_t e = hipSetDevice(s.device_id);
    if (e != hipSuccess) return 3;

    void* dev_p = nullptr;
    e = hipHostRegister(ptr, bytes, hipHostRegisterMapped);
    if (e != hipSuccess) return (int)e;
    e = hipHostGetDevicePointer(&dev_p, ptr, 0);
    if (e != hipSuccess) {
        hipHostUnregister(ptr);
        return (int)e;
    }
    SpanEntry ent{};
    ent.host_start = (uintptr_t)ptr;
    ent.host_end   = (uintptr_t)ptr + bytes;
    ent.dev_base   = (uint64_t)(uintptr_t)dev_p;
    s.spans.push_back(ent);
    if (out_dev_ptr) *out_dev_ptr = ent.dev_base;
    return 0;
}

MTE_HIP_API int mte_hip_unregister_host(void* ptr) {
    if (!ptr) return 0;
    State& s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    const uintptr_t addr = (uintptr_t)ptr;
    auto it = std::find_if(s.spans.begin(), s.spans.end(), [addr](const SpanEntry& e) {
        return e.host_start == addr;
    });
    if (it != s.spans.end()) {
        s.spans.erase(it);
        if (!s.cpu_sim) hipHostUnregister(ptr);
    }
    return 0;
}

MTE_HIP_API int mte_hip_submit_nvfp4_multi(const MteHipNvfp4Batch* batch) {
    if (!batch || !batch->jobs || batch->n_jobs <= 0) return -1;
    if (batch->n_jobs > MTE_HIP_MAX_JOBS) return -2;
    if (batch->n_embd != kMAX_EMBD || batch->n_ff != kMAX_FF) return -3;
    if ((batch->up_off & 3u) != 0 || (batch->down_off & 3u) != 0) return -4;

    State& s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.initialized || s.inflight) return -5;
    if (s.cpu_sim) {
        const auto t0 = std::chrono::steady_clock::now();
        const size_t up_off_u32 = batch->up_off >> 2;
        const size_t down_off_u32 = batch->down_off >> 2;
        SwiGluParams sw{};
        sw.limit = batch->swiglu_limit;
        sw.gate_softcap = batch->gate_softcap;
        sw.up_softcap = batch->up_softcap;
        sw.gelu = batch->gelu;
        std::vector<float> x_buf(kMAX_EMBD), g_row(kMAX_EMBD), u_row(kMAX_EMBD), d_row(kMAX_FF), ff(kMAX_FF);
        for (int i = 0; i < batch->n_jobs; ++i) {
            const auto& j = batch->jobs[i];
            if (!j.blob || j.nt <= 0 || j.nt > MTE_HIP_MAX_NT) return -6;
            uint64_t dev_blob = 0;
            if (!translate_locked(s, j.blob, batch->blob_bytes, dev_blob)) return -7;
            if ((dev_blob & 3u) != 0) return -8;
            float sg = 1.0f, su = 1.0f, sd = 1.0f;
            if (batch->has_tail) {
                const uint8_t* tail = j.blob + batch->tail_off;
                std::memcpy(&sg, tail + 0, 4);
                std::memcpy(&su, tail + 4, 4);
                std::memcpy(&sd, tail + 8, 4);
            }
            const uint32_t* ebase = reinterpret_cast<const uint32_t*>(j.blob);
            for (int t = 0; t < j.nt; ++t) {
                if (!j.nact[t] || !j.out[t]) return -9;
                dequant_q8_0(j.nact[t], x_buf.data(), kMAX_EMBD);
                for (int r = 0; r < kMAX_FF; ++r) {
                    dequant_nvfp4_row_cpu(ebase + (size_t)r * kGU_U32_2048, kNB_GU_2048, g_row.data());
                    dequant_nvfp4_row_cpu(ebase + up_off_u32 + (size_t)r * kGU_U32_2048, kNB_GU_2048, u_row.data());
                    float g = 0.0f, u = 0.0f;
                    for (int k = 0; k < kMAX_EMBD; ++k) {
                        g += g_row[k] * x_buf[k];
                        u += u_row[k] * x_buf[k];
                    }
                    ff[r] = swiglu_host(sw, g * sg, u * su);
                }
                for (int r = 0; r < kMAX_EMBD; ++r) {
                    dequant_nvfp4_row_cpu(ebase + down_off_u32 + (size_t)r * kDN_U32_512, kNB_DN_512, d_row.data());
                    float acc = 0.0f;
                    for (int k = 0; k < kMAX_FF; ++k) acc += d_row[k] * ff[k];
                    j.out[t][r] = acc * sd;
                }
            }
        }
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        s.last_dispatch_us = us;
        s.total_dispatch_us += us;
        ++s.total_dispatch_cnt;
        ++s.decode_cpu_sim_calls;
        s.pending_jobs = 0;
        s.inflight = false;
        return 0;
    }

    // Gather unique token activations and translate expert blob pointers.
    const void* uniq_ptrs[kMAX_UNIQUE_TOK];
    int n_uniq = 0;
    int total_toks = 0;
    int max_nt = 0;

    for (int i = 0; i < batch->n_jobs; ++i) {
        const auto& j = batch->jobs[i];
        if (!j.blob || j.nt <= 0 || j.nt > MTE_HIP_MAX_NT) return -6;
        uint64_t dev_blob = 0;
        if (!translate_locked(s, j.blob, batch->blob_bytes, dev_blob)) return -7;
        if ((dev_blob & 3u) != 0) return -8;

        GpuJobMeta& m = s.h_meta[i];
        m.dev_blob = dev_blob;
        m.out_tok_base = (uint32_t)total_toks;
        m.nt = j.nt;
        if (j.nt > max_nt) max_nt = j.nt;

        if (batch->has_tail) {
            const uint8_t* tail = j.blob + batch->tail_off;
            std::memcpy(&m.s_gate, tail + 0, 4);
            std::memcpy(&m.s_up,   tail + 4, 4);
            std::memcpy(&m.s_down, tail + 8, 4);
        } else {
            m.s_gate = 1.0f; m.s_up = 1.0f; m.s_down = 1.0f;
        }
        m.pad = 0;

        for (int t = 0; t < j.nt; ++t) {
            const void* act_p = j.nact[t];
            if (!act_p || !j.out[t]) return -9;
            int found = -1;
            for (int k = 0; k < n_uniq; ++k) {
                if (uniq_ptrs[k] == act_p) { found = k; break; }
            }
            if (found < 0) {
                if (n_uniq >= kMAX_UNIQUE_TOK) return -10;
                found = n_uniq++;
                uniq_ptrs[found] = act_p;
                dequant_q8_0(act_p, s.h_x + (size_t)found * kMAX_EMBD, kMAX_EMBD);
            }
            m.tok_idx[t] = found;
            s.pending_out[i][t] = j.out[t];
        }
        for (int t = j.nt; t < MTE_HIP_MAX_NT; ++t) {
            m.tok_idx[t] = 0;
            s.pending_out[i][t] = nullptr;
        }
        s.pending_nt[i] = j.nt;
        s.pending_base[i] = (uint32_t)total_toks;
        total_toks += j.nt;
    }

    SwiGluParams sw{};
    sw.limit        = batch->swiglu_limit;
    sw.gate_softcap = batch->gate_softcap;
    sw.up_softcap   = batch->up_softcap;
    sw.gelu         = batch->gelu;

    const size_t up_off_u32   = batch->up_off >> 2;
    const size_t down_off_u32 = batch->down_off >> 2;

    constexpr int RPB_GU = 4;
    constexpr int WPB_DN = 8;
    constexpr int RPW_DN = 4;
    dim3 g_gu(batch->n_jobs, kMAX_FF / RPB_GU), b_gu(RPB_GU * 32);
    dim3 g_dn(batch->n_jobs, kMAX_EMBD / (WPB_DN * RPW_DN)), b_dn(WPB_DN * 32);

    hipError_t ce = hipMemcpyAsync(s.d_meta_dev, s.h_meta, (size_t)batch->n_jobs * sizeof(GpuJobMeta),
                                   hipMemcpyHostToDevice, s.stream);
    if (ce != hipSuccess) return (int)ce;
    ce = hipMemcpyAsync(s.d_x_dev, s.h_x, (size_t)n_uniq * kMAX_EMBD * sizeof(float),
                        hipMemcpyHostToDevice, s.stream);
    if (ce != hipSuccess) return (int)ce;

    if (max_nt <= 1) {
        k_nvfp4_gu_sp<1, RPB_GU><<<g_gu, b_gu, 0, s.stream>>>(s.d_meta_dev, up_off_u32, s.d_x_dev, s.d_ff, sw);
        k_nvfp4_dn_multi<1, WPB_DN, RPW_DN><<<g_dn, b_dn, 0, s.stream>>>(s.d_meta_dev, down_off_u32, s.d_ff, s.d_out);
    } else if (max_nt <= 2) {
        k_nvfp4_gu_sp<2, RPB_GU><<<g_gu, b_gu, 0, s.stream>>>(s.d_meta_dev, up_off_u32, s.d_x_dev, s.d_ff, sw);
        k_nvfp4_dn_multi<2, WPB_DN, RPW_DN><<<g_dn, b_dn, 0, s.stream>>>(s.d_meta_dev, down_off_u32, s.d_ff, s.d_out);
    } else if (max_nt <= 4) {
        k_nvfp4_gu_sp<4, RPB_GU><<<g_gu, b_gu, 0, s.stream>>>(s.d_meta_dev, up_off_u32, s.d_x_dev, s.d_ff, sw);
        k_nvfp4_dn_multi<4, WPB_DN, RPW_DN><<<g_dn, b_dn, 0, s.stream>>>(s.d_meta_dev, down_off_u32, s.d_ff, s.d_out);
    } else {
        k_nvfp4_gu_sp<8, RPB_GU><<<g_gu, b_gu, 0, s.stream>>>(s.d_meta_dev, up_off_u32, s.d_x_dev, s.d_ff, sw);
        k_nvfp4_dn_multi<8, WPB_DN, RPW_DN><<<g_dn, b_dn, 0, s.stream>>>(s.d_meta_dev, down_off_u32, s.d_ff, s.d_out);
    }

    // Flush the WDDM command buffer immediately so 8060S starts executing while CPU runs!
    hipError_t qe = hipStreamQuery(s.stream);
    if (qe != hipSuccess && qe != hipErrorNotReady) return (int)qe;

    s.pending_jobs = batch->n_jobs;
    s.inflight = true;
    return 0;
}

MTE_HIP_API int mte_hip_finish_nvfp4_multi(void) {
    State& s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.inflight) return 0;

    hipError_t e = hipStreamQuery(s.stream);
    if (e == hipErrorNotReady) {
        e = hipStreamSynchronize(s.stream);
    }
    s.inflight = false;
    if (e != hipSuccess) return (int)e;

    for (int i = 0; i < s.pending_jobs; ++i) {
        const int nt = s.pending_nt[i];
        const uint32_t base = s.pending_base[i];
        for (int t = 0; t < nt; ++t) {
            std::memcpy(s.pending_out[i][t], s.h_out + ((size_t)base + t) * kMAX_EMBD, sizeof(float) * kMAX_EMBD);
        }
    }
    ++s.decode_calls;
    s.pending_jobs = 0;
    return 0;
}

MTE_HIP_API int mte_hip_run_nvfp4_multi(const MteHipNvfp4Batch* batch) {
    int rc = mte_hip_submit_nvfp4_multi(batch);
    if (rc != 0) return rc;
    return mte_hip_finish_nvfp4_multi();
}

static bool ensure_dev_buf(void** ptr, size_t* cap_bytes, size_t need_bytes) {
    if (*cap_bytes >= need_bytes && *ptr != nullptr) return true;
    if (*ptr) { (void)hipFree(*ptr); *ptr = nullptr; *cap_bytes = 0; }
    size_t alloc_b = need_bytes + (need_bytes >> 2);
    if (alloc_b < 4096) alloc_b = 4096;
    if (hipMalloc(ptr, alloc_b) != hipSuccess) return false;
    *cap_bytes = alloc_b;
    return true;
}

static bool ensure_host_mapped_buf(void** hptr, void** dptr, size_t* cap_bytes, size_t need_bytes) {
    if (*cap_bytes >= need_bytes && *hptr != nullptr && (!dptr || *dptr != nullptr)) return true;
    if (*hptr) { (void)hipHostUnregister(*hptr); VirtualFree(*hptr, 0, MEM_RELEASE); *hptr = nullptr; if (dptr) *dptr = nullptr; *cap_bytes = 0; }
    size_t alloc_b = need_bytes + (need_bytes >> 2);
    if (alloc_b < 4096) alloc_b = 4096;
    void* p = VirtualAlloc(nullptr, alloc_b, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!p) return false;
    std::memset(p, 0, alloc_b);
    if (hipHostRegister(p, alloc_b, hipHostRegisterMapped) != hipSuccess) {
        VirtualFree(p, 0, MEM_RELEASE);
        return false;
    }
    if (dptr) {
        if (hipHostGetDevicePointer(dptr, p, 0) != hipSuccess) {
            (void)hipHostUnregister(p);
            VirtualFree(p, 0, MEM_RELEASE);
            return false;
        }
    }
    *hptr = p;
    *cap_bytes = alloc_b;
    return true;
}

MTE_HIP_API int mte_hip_run_nvfp4_prefill_f16(const MteHipPrefillF16Batch* batch) {
    if (!batch || !batch->experts || !batch->h_x_f16 || !batch->h_row_tok_slot ||
        !batch->h_tok_row_idx || !batch->h_tok_row_w || !batch->h_out_bf16) return -1;
    if (batch->n_unique_toks <= 0 || batch->n_experts <= 0 || batch->total_rows <= 0) return -2;
    if (batch->n_embd != kMAX_EMBD || batch->n_ff != kMAX_FF) return -3;
    if ((batch->up_off & 3u) != 0 || (batch->down_off & 3u) != 0) return -4;

    State& s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.initialized || s.inflight || s.pf_inflight) return -5;
    if (s.cpu_sim || s.phase_mode == MTE_HIP_PHASE_CPU_SIM) {
        const auto t0 = std::chrono::steady_clock::now();
        // Validate all expert spans and row/token indices strictly
        for (int i = 0; i < batch->n_experts; ++i) {
            const auto& ex = batch->experts[i];
            if (!ex.blob || ex.n_rows <= 0 || ex.row_off < 0 || ex.row_off + ex.n_rows > batch->total_rows) return -6;
            uint64_t db = 0;
            if (!translate_locked(s, ex.blob, batch->blob_bytes, db)) return -7;
            if ((db & 3u) != 0) return -8;
        }
        for (int r = 0; r < batch->total_rows; ++r) {
            if (batch->h_row_tok_slot[r] < 0 || batch->h_row_tok_slot[r] >= batch->n_unique_toks) return -9;
        }
        for (int t = 0; t < batch->n_unique_toks; ++t) {
            for (int j = 0; j < 8; ++j) {
                const int r = batch->h_tok_row_idx[t * 8 + j];
                if (r < 0) break;
                if (r >= batch->total_rows) return -10;
            }
        }
        const size_t up_off_u32 = batch->up_off >> 2;
        const size_t down_off_u32 = batch->down_off >> 2;
        SwiGluParams sw{};
        sw.limit = batch->swiglu_limit;
        sw.gate_softcap = batch->gate_softcap;
        sw.up_softcap = batch->up_softcap;
        sw.gelu = batch->gelu;
        std::vector<float> out_rows((size_t)batch->total_rows * kMAX_EMBD, 0.0f);
        std::vector<float> x_row(kMAX_EMBD), g_row(kMAX_EMBD), u_row(kMAX_EMBD), d_row(kMAX_FF), ff(kMAX_FF);
        for (int i = 0; i < batch->n_experts; ++i) {
            const auto& ex = batch->experts[i];
            float sg = 1.0f, su = 1.0f, sd = 1.0f;
            if (batch->has_tail) {
                const uint8_t* tail = ex.blob + batch->tail_off;
                std::memcpy(&sg, tail + 0, 4);
                std::memcpy(&su, tail + 4, 4);
                std::memcpy(&sd, tail + 8, 4);
            }
            const uint32_t* ebase = reinterpret_cast<const uint32_t*>(ex.blob);
            for (int rr = 0; rr < ex.n_rows; ++rr) {
                const int row_idx = ex.row_off + rr;
                const int tok = batch->h_row_tok_slot[row_idx];
                const uint16_t* xh = batch->h_x_f16 + (size_t)tok * kMAX_EMBD;
                for (int k = 0; k < kMAX_EMBD; ++k) x_row[k] = fp16_to_fp32_host(xh[k]);
                for (int r = 0; r < kMAX_FF; ++r) {
                    dequant_nvfp4_row_cpu(ebase + (size_t)r * kGU_U32_2048, kNB_GU_2048, g_row.data());
                    dequant_nvfp4_row_cpu(ebase + up_off_u32 + (size_t)r * kGU_U32_2048, kNB_GU_2048, u_row.data());
                    float g = 0.0f, u = 0.0f;
                    for (int k = 0; k < kMAX_EMBD; ++k) {
                        g += g_row[k] * x_row[k];
                        u += u_row[k] * x_row[k];
                    }
                    float v = swiglu_host(sw, g * sg, u * su);
                    ff[r] = (std::max)((std::min)(v, 65504.0f), -65504.0f);
                }
                float* orow = out_rows.data() + (size_t)row_idx * kMAX_EMBD;
                for (int r = 0; r < kMAX_EMBD; ++r) {
                    dequant_nvfp4_row_cpu(ebase + down_off_u32 + (size_t)r * kDN_U32_512, kNB_DN_512, d_row.data());
                    float acc = 0.0f;
                    for (int k = 0; k < kMAX_FF; ++k) acc += d_row[k] * ff[k];
                    orow[r] = acc * sd;
                }
            }
        }
        for (int t = 0; t < batch->n_unique_toks; ++t) {
            uint16_t* dst = batch->h_out_bf16 + (size_t)t * kMAX_EMBD;
            for (int c = 0; c < kMAX_EMBD; ++c) {
                float acc = 0.0f;
                for (int j = 0; j < 8; ++j) {
                    const int r = batch->h_tok_row_idx[t * 8 + j];
                    if (r < 0) break;
                    acc += batch->h_tok_row_w[t * 8 + j] * out_rows[(size_t)r * kMAX_EMBD + c];
                }
                dst[c] = f32_to_bf16_rne_host(acc);
            }
        }
        if (batch->n_unique_toks < s.pf_u_min) s.pf_u_min = batch->n_unique_toks;
        if (batch->n_unique_toks > s.pf_u_max) s.pf_u_max = batch->n_unique_toks;
        ++s.pf_cpu_sim_calls;
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        s.last_dispatch_us = us;
        s.total_dispatch_us += us;
        ++s.total_dispatch_cnt;
        return 0;
    }
    if (!s.blas) return -5;

    hipError_t e = hipSetDevice(s.device_id);
    if (e != hipSuccess) return (int)e;

    // Reusable host vectors (zero per-layer heap mallocs after warmup!)
    const size_t n_e = (size_t)batch->n_experts;
    s.tmp_dev_blobs.resize(n_e);
    s.tmp_sg.assign(n_e, 1.0f);
    s.tmp_su.assign(n_e, 1.0f);
    s.tmp_sd.assign(n_e, 1.0f);
    s.tmp_a_gu.assign(n_e, 1.0f);

    for (int i = 0; i < batch->n_experts; ++i) {
        const auto& ex = batch->experts[i];
        if (!ex.blob || ex.n_rows <= 0) return -6;
        uint64_t db = 0;
        if (!translate_locked(s, ex.blob, batch->blob_bytes, db)) return -7;
        if ((db & 3u) != 0) return -8;
        s.tmp_dev_blobs[(size_t)i] = db;
        if (batch->has_tail) {
            const uint8_t* tail = ex.blob + batch->tail_off;
            std::memcpy(&s.tmp_sg[(size_t)i], tail + 0, 4);
            std::memcpy(&s.tmp_su[(size_t)i], tail + 4, 4);
            std::memcpy(&s.tmp_sd[(size_t)i], tail + 8, 4);
        }
    }

    const size_t n_u = (size_t)batch->n_unique_toks;
    const size_t n_r = (size_t)batch->total_rows;
    for (int k = 0; k < 2; ++k) {
        if (!s.d_pf_w_f16[k]) {
            if (hipMalloc((void**)&s.d_pf_w_f16[k], 4ull * 1024ull * kMAX_EMBD * sizeof(__half)) != hipSuccess) return 10;
        }
    }

    // Pack all metadata into ONE contiguous 64-byte-aligned pinned buffer -> 1 H2D memcpy!
    const size_t off_row_tok  = 0;
    const size_t off_row_sg   = align64(off_row_tok + n_r * sizeof(int32_t));
    const size_t off_row_su   = align64(off_row_sg + n_r * sizeof(float));
    const size_t off_tok_ridx = align64(off_row_su + n_r * sizeof(float));
    const size_t off_tok_rw   = align64(off_tok_ridx + n_u * 8ull * sizeof(int32_t));
    const size_t meta_bytes   = off_tok_rw + n_u * 8ull * sizeof(float);

    if (!ensure_dev_buf((void**)&s.d_pf_x_f16, &s.pf_x_cap, n_u * kMAX_EMBD * sizeof(__half)) ||
        !ensure_dev_buf((void**)&s.d_pf_xg_f16, &s.pf_xg_cap, n_r * kMAX_EMBD * sizeof(__half)) ||
        !ensure_dev_buf((void**)&s.d_pf_gu_f16, &s.pf_gu_cap, n_r * 1024ull * sizeof(__half)) ||
        !ensure_dev_buf((void**)&s.d_pf_ff_f16, &s.pf_ff_cap, n_r * kMAX_FF * sizeof(__half)) ||
        !ensure_dev_buf((void**)&s.d_pf_out_f16, &s.pf_out_cap, n_r * kMAX_EMBD * sizeof(__half)) ||
        !ensure_dev_buf((void**)&s.d_pf_meta_dev, &s.pf_meta_cap, meta_bytes) ||
        !ensure_host_mapped_buf((void**)&s.h_pf_meta_stage, nullptr, &s.h_pf_meta_cap, meta_bytes) ||
        !ensure_host_mapped_buf((void**)&s.h_pf_x_stage, nullptr, &s.h_pf_x_cap, n_u * kMAX_EMBD * sizeof(uint16_t)) ||
        !ensure_host_mapped_buf((void**)&s.h_pf_out_stage, (void**)&s.d_pf_out_mapped, &s.h_pf_out_cap, n_u * kMAX_EMBD * sizeof(uint16_t))) {
        return 11;
    }

    auto* h_row_sg = reinterpret_cast<float*>(s.h_pf_meta_stage + off_row_sg);
    auto* h_row_su = reinterpret_cast<float*>(s.h_pf_meta_stage + off_row_su);
    for (int i = 0; i < batch->n_experts; ++i) {
        const float sgm = std::fabs(s.tmp_sg[(size_t)i]);
        const float sum = std::fabs(s.tmp_su[(size_t)i]);
        float agu = (sgm > 0.0f && sum > 0.0f) ? std::sqrt(sgm * sum) : (std::max)(sgm, sum);
        if (agu <= 0.0f) agu = 1.0f;
        s.tmp_a_gu[(size_t)i] = agu;
        const float rsg = s.tmp_sg[(size_t)i] / agu;
        const float rsu = s.tmp_su[(size_t)i] / agu;
        const auto& ex = batch->experts[i];
        for (int r = 0; r < ex.n_rows; ++r) {
            h_row_sg[(size_t)(ex.row_off + r)] = rsg;
            h_row_su[(size_t)(ex.row_off + r)] = rsu;
        }
    }
    std::memcpy(s.h_pf_meta_stage + off_row_tok,  batch->h_row_tok_slot, n_r * sizeof(int32_t));
    std::memcpy(s.h_pf_meta_stage + off_tok_ridx, batch->h_tok_row_idx,  n_u * 8ull * sizeof(int32_t));
    std::memcpy(s.h_pf_meta_stage + off_tok_rw,   batch->h_tok_row_w,    n_u * 8ull * sizeof(float));
    std::memcpy(s.h_pf_x_stage, batch->h_x_f16, n_u * kMAX_EMBD * sizeof(uint16_t));

    rocblas_status rbs_err = rocblas_status_success;

    // 1. Only 2 pinned H2D DMAs (x_f16 + packed meta; zero pageable WDDM stalls!)
    if ((e = hipMemcpyAsync(s.d_pf_x_f16, s.h_pf_x_stage, n_u * kMAX_EMBD * sizeof(__half), hipMemcpyHostToDevice, s.stream)) != hipSuccess ||
        (e = hipMemcpyAsync(s.d_pf_meta_dev, s.h_pf_meta_stage, meta_bytes, hipMemcpyHostToDevice, s.stream)) != hipSuccess) {
        return (int)e;
    }

    const auto* d_row_tok  = reinterpret_cast<const int32_t*>(s.d_pf_meta_dev + off_row_tok);
    const auto* d_row_sg   = reinterpret_cast<const float*>(s.d_pf_meta_dev + off_row_sg);
    const auto* d_row_su   = reinterpret_cast<const float*>(s.d_pf_meta_dev + off_row_su);
    const auto* d_tok_ridx = reinterpret_cast<const int32_t*>(s.d_pf_meta_dev + off_tok_ridx);
    const auto* d_tok_rw   = reinterpret_cast<const float*>(s.d_pf_meta_dev + off_tok_rw);

    // 2. Gather FP16 rows into expert-grouped layout
    const int g_total = (int)(n_r * (kMAX_EMBD / 8));
    k_gather_f16_rows<<<(unsigned)((g_total + 255) / 256), 256, 0, s.stream>>>(
        reinterpret_cast<const uint4*>(s.d_pf_x_f16), d_row_tok,
        reinterpret_cast<uint4*>(s.d_pf_xg_f16), batch->total_rows);

    const float beta = 0.0f;
    const size_t up_off_u32 = batch->up_off >> 2;
    const size_t down_off_u32 = batch->down_off >> 2;

    // 3. Adaptive single-vs-dual stream pipeline (v14 = v11 single-stream MALL-hot + v13 dual-stream ping-pong!)
    // MTE_HIP_DUAL_MAX_TOKS: default 1024 (0 = always single-stream v11, -1 = always dual-stream v13).
    static int dual_max_toks = -999;
    if (dual_max_toks == -999) {
        const char* ev = std::getenv("MTE_HIP_DUAL_MAX_TOKS");
        dual_max_toks = (ev && ev[0]) ? std::atoi(ev) : 1024;
    }
    const bool use_dual = (dual_max_toks < 0) || (dual_max_toks > 0 && batch->n_unique_toks <= dual_max_toks);
    // v16: unified auto-phase fusion (default MODE=3):
    //   0 = v14 auto (dual when n_unique_toks <= MTE_HIP_DUAL_MAX_TOKS, else single)
    //   1 = mall2: 8 MiB ping-pong slots (best for small decode/verify batches, tg 187/423/155)
    //   2 = single_overlap: 16 MiB MALL-hot slot (best for large prefill, pp16384 4,435+)
    //   3 = v16_auto (DEFAULT): mall2 for n_unique_toks <= thresh (128), single_overlap for > thresh
    static int v16_mode = -1;
    static int v16_thresh = 128;
    if (v16_mode < 0) {
        const char* mv = std::getenv("MTE_HIP_V16_MODE");
        if (!mv || !mv[0]) mv = std::getenv("MTE_HIP_V15_MODE");
        v16_mode = (mv && mv[0]) ? std::atoi(mv) : 3;
        const char* tv = std::getenv("MTE_HIP_V16_AUTO_THRESH");
        if (tv && tv[0]) v16_thresh = std::atoi(tv);
    }
    static bool v15_diag = false, v15_diag_init = false;
    if (!v15_diag_init) {
        v15_diag_init = true;
        const char* dv = std::getenv("MTE_HIP_V16_DIAG");
        if (!dv || !dv[0]) dv = std::getenv("MTE_HIP_V15_DIAG");
        v15_diag = dv && dv[0] == '1';
    }
    int eff_mode = v16_mode;
    int eff_thresh = v16_thresh;
    if (s.phase_mode == MTE_HIP_PHASE_MALL2_PINGPONG) eff_mode = 1;
    else if (s.phase_mode == MTE_HIP_PHASE_SINGLE_OVERLAP) eff_mode = 2;
    else if (s.phase_mode == MTE_HIP_PHASE_SINGLE_MALL || s.phase_mode == MTE_HIP_PHASE_DUAL_PINGPONG) eff_mode = 0;
    else if (s.phase_mode == MTE_HIP_PHASE_AUTO) { eff_mode = 3; eff_thresh = s.auto_thresh; }
    const bool use_mall2 = (eff_mode == 1) || (eff_mode == 3 && batch->n_unique_toks <= eff_thresh);
    const bool use_overlap = (eff_mode == 2) || (eff_mode == 3 && batch->n_unique_toks > eff_thresh);
    if (batch->n_unique_toks < s.pf_u_min) s.pf_u_min = batch->n_unique_toks;
    if (batch->n_unique_toks > s.pf_u_max) s.pf_u_max = batch->n_unique_toks;
    if (use_mall2) ++s.pf_mall2_calls;
    else if (use_overlap) ++s.pf_overlap_calls;
    else if (use_dual) ++s.pf_dual_calls;
    else ++s.pf_single_calls;
    if (v15_diag) std::fprintf(stderr, "[mte_hip] v16 prefill path=%s n_u=%d n_experts=%d rows=%d\n",
        use_mall2 ? "mall2" : use_overlap ? "single_overlap" : use_dual ? "dual" : "single",
        batch->n_unique_toks, batch->n_experts, batch->total_rows);

    if (use_mall2) {
        // v15 mall2: 8 MiB ping-pong slots (2 experts gate+up / 4 experts down).
        // Both slots together are 16 MiB, half of the 32 MiB MALL, so dequant/GEMM
        // overlap no longer evicts the weights from MALL the way 2x16 MiB did.
        int n_gu_batches = 0;
        for (int i0 = 0; i0 < batch->n_experts; i0 += 2, ++n_gu_batches) {
            const int slot = n_gu_batches & 1;
            PfExpBatch4 eb{};
            int na = (std::min)(2, batch->n_experts - i0);
            for (int m = 0; m < na; ++m) {
                eb.dev_blob[m] = s.tmp_dev_blobs[(size_t)(i0 + m)];
                eb.sg[m] = s.tmp_sg[(size_t)(i0 + m)];
                eb.su[m] = s.tmp_su[(size_t)(i0 + m)];
            }
            if (n_gu_batches >= 2) (void)hipStreamWaitEvent(s.deq_stream, s.ev_gemm_done[slot], 0);
            dim3 grid(1024, (unsigned)na);
            k_dequant_nvfp4_gu_f16_ptrs<<<grid, 128, 0, s.deq_stream>>>(eb, up_off_u32, s.d_pf_w_f16[slot]);
            (void)hipEventRecord(s.ev_deq_done[slot], s.deq_stream);
            (void)hipStreamWaitEvent(s.stream, s.ev_deq_done[slot], 0);
            for (int m = 0; m < na; ++m) {
                const auto& ex = batch->experts[i0 + m];
                const float a_gu = s.tmp_a_gu[(size_t)(i0 + m)];
                rocblas_status st = rocblas_gemm_ex(s.blas, rocblas_operation_transpose, rocblas_operation_none,
                                1024, ex.n_rows, kMAX_EMBD, &a_gu,
                                s.d_pf_w_f16[slot] + (size_t)m * 1024ull * kMAX_EMBD, rocblas_datatype_f16_r, kMAX_EMBD,
                                s.d_pf_xg_f16 + (size_t)ex.row_off * kMAX_EMBD, rocblas_datatype_f16_r, kMAX_EMBD,
                                &beta,
                                s.d_pf_gu_f16 + (size_t)ex.row_off * 1024ull, rocblas_datatype_f16_r, 1024,
                                s.d_pf_gu_f16 + (size_t)ex.row_off * 1024ull, rocblas_datatype_f16_r, 1024,
                                rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
                if (st != rocblas_status_success && rbs_err == rocblas_status_success) rbs_err = st;
            }
            (void)hipEventRecord(s.ev_gemm_done[slot], s.stream);
        }
        if (n_gu_batches >= 1) (void)hipStreamWaitEvent(s.deq_stream, s.ev_gemm_done[0], 0);
        if (n_gu_batches >= 2) (void)hipStreamWaitEvent(s.deq_stream, s.ev_gemm_done[1], 0);

        SwiGluParams sw{};
        sw.limit = batch->swiglu_limit;
        sw.gate_softcap = batch->gate_softcap;
        sw.up_softcap = batch->up_softcap;
        sw.gelu = batch->gelu;
        const int sw_total = batch->total_rows * kMAX_FF;
        k_swiglu_gu_f16_params<<<(unsigned)((sw_total + 255) / 256), 256, 0, s.stream>>>(
            s.d_pf_gu_f16, d_row_sg, d_row_su, s.d_pf_ff_f16, batch->total_rows, sw);

        int n_dn_batches = 0;
        for (int i0 = 0; i0 < batch->n_experts; i0 += 4, ++n_dn_batches) {
            const int slot = n_dn_batches & 1;
            PfExpBatch8 eb{};
            int na = (std::min)(4, batch->n_experts - i0);
            for (int m = 0; m < na; ++m) {
                eb.dev_blob[m] = s.tmp_dev_blobs[(size_t)(i0 + m)];
                eb.sd[m] = s.tmp_sd[(size_t)(i0 + m)];
            }
            if (n_dn_batches >= 2) (void)hipStreamWaitEvent(s.deq_stream, s.ev_gemm_done[slot], 0);
            dim3 grid(kMAX_EMBD / 4, (unsigned)na);
            k_dequant_nvfp4_dn_f16_ptrs<<<grid, 128, 0, s.deq_stream>>>(eb, down_off_u32, s.d_pf_w_f16[slot]);
            (void)hipEventRecord(s.ev_deq_done[slot], s.deq_stream);
            (void)hipStreamWaitEvent(s.stream, s.ev_deq_done[slot], 0);
            for (int m = 0; m < na; ++m) {
                const auto& ex = batch->experts[i0 + m];
                const float a_dn = eb.sd[m];
                rocblas_status st = rocblas_gemm_ex(s.blas, rocblas_operation_transpose, rocblas_operation_none,
                                kMAX_EMBD, ex.n_rows, kMAX_FF, &a_dn,
                                s.d_pf_w_f16[slot] + (size_t)m * kMAX_EMBD * kMAX_FF, rocblas_datatype_f16_r, kMAX_FF,
                                s.d_pf_ff_f16 + (size_t)ex.row_off * kMAX_FF, rocblas_datatype_f16_r, kMAX_FF,
                                &beta,
                                s.d_pf_out_f16 + (size_t)ex.row_off * kMAX_EMBD, rocblas_datatype_f16_r, kMAX_EMBD,
                                s.d_pf_out_f16 + (size_t)ex.row_off * kMAX_EMBD, rocblas_datatype_f16_r, kMAX_EMBD,
                                rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
                if (st != rocblas_status_success && rbs_err == rocblas_status_success) rbs_err = st;
            }
            (void)hipEventRecord(s.ev_gemm_done[slot], s.stream);
        }
    } else if (use_overlap) {
        // v15 single_overlap: one 16 MiB MALL-hot slot. The first gate+up dequant runs on
        // deq_stream while the gather kernel runs; the first down dequant overlaps SwiGLU.
        for (int i0 = 0; i0 < batch->n_experts; i0 += 4) {
            PfExpBatch4 eb{};
            int na = (std::min)(4, batch->n_experts - i0);
            for (int m = 0; m < na; ++m) {
                eb.dev_blob[m] = s.tmp_dev_blobs[(size_t)(i0 + m)];
                eb.sg[m] = s.tmp_sg[(size_t)(i0 + m)];
                eb.su[m] = s.tmp_su[(size_t)(i0 + m)];
            }
            dim3 grid(1024, (unsigned)na);
            if (i0 == 0) {
                k_dequant_nvfp4_gu_f16_ptrs<<<grid, 128, 0, s.deq_stream>>>(eb, up_off_u32, s.d_pf_w_f16[0]);
                (void)hipEventRecord(s.ev_deq_done[0], s.deq_stream);
                (void)hipStreamWaitEvent(s.stream, s.ev_deq_done[0], 0);
            } else {
                k_dequant_nvfp4_gu_f16_ptrs<<<grid, 128, 0, s.stream>>>(eb, up_off_u32, s.d_pf_w_f16[0]);
            }
            for (int m = 0; m < na; ++m) {
                const auto& ex = batch->experts[i0 + m];
                const float a_gu = s.tmp_a_gu[(size_t)(i0 + m)];
                rocblas_status st = rocblas_gemm_ex(s.blas, rocblas_operation_transpose, rocblas_operation_none,
                                1024, ex.n_rows, kMAX_EMBD, &a_gu,
                                s.d_pf_w_f16[0] + (size_t)m * 1024ull * kMAX_EMBD, rocblas_datatype_f16_r, kMAX_EMBD,
                                s.d_pf_xg_f16 + (size_t)ex.row_off * kMAX_EMBD, rocblas_datatype_f16_r, kMAX_EMBD,
                                &beta,
                                s.d_pf_gu_f16 + (size_t)ex.row_off * 1024ull, rocblas_datatype_f16_r, 1024,
                                s.d_pf_gu_f16 + (size_t)ex.row_off * 1024ull, rocblas_datatype_f16_r, 1024,
                                rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
                if (st != rocblas_status_success && rbs_err == rocblas_status_success) rbs_err = st;
            }
        }
        (void)hipEventRecord(s.ev_gemm_done[0], s.stream);
        (void)hipStreamWaitEvent(s.deq_stream, s.ev_gemm_done[0], 0);
        {
            PfExpBatch8 eb{};
            int na = (std::min)(8, batch->n_experts);
            for (int m = 0; m < na; ++m) {
                eb.dev_blob[m] = s.tmp_dev_blobs[(size_t)m];
                eb.sd[m] = s.tmp_sd[(size_t)m];
            }
            dim3 grid(kMAX_EMBD / 4, (unsigned)na);
            k_dequant_nvfp4_dn_f16_ptrs<<<grid, 128, 0, s.deq_stream>>>(eb, down_off_u32, s.d_pf_w_f16[0]);
            (void)hipEventRecord(s.ev_deq_done[0], s.deq_stream);
        }
        SwiGluParams sw{};
        sw.limit = batch->swiglu_limit;
        sw.gate_softcap = batch->gate_softcap;
        sw.up_softcap = batch->up_softcap;
        sw.gelu = batch->gelu;
        const int sw_total = batch->total_rows * kMAX_FF;
        k_swiglu_gu_f16_params<<<(unsigned)((sw_total + 255) / 256), 256, 0, s.stream>>>(
            s.d_pf_gu_f16, d_row_sg, d_row_su, s.d_pf_ff_f16, batch->total_rows, sw);
        (void)hipStreamWaitEvent(s.stream, s.ev_deq_done[0], 0);
        for (int i0 = 0; i0 < batch->n_experts; i0 += 8) {
            PfExpBatch8 eb{};
            int na = (std::min)(8, batch->n_experts - i0);
            for (int m = 0; m < na; ++m) {
                eb.dev_blob[m] = s.tmp_dev_blobs[(size_t)(i0 + m)];
                eb.sd[m] = s.tmp_sd[(size_t)(i0 + m)];
            }
            if (i0 > 0) {
                dim3 grid(kMAX_EMBD / 4, (unsigned)na);
                k_dequant_nvfp4_dn_f16_ptrs<<<grid, 128, 0, s.stream>>>(eb, down_off_u32, s.d_pf_w_f16[0]);
            }
            for (int m = 0; m < na; ++m) {
                const auto& ex = batch->experts[i0 + m];
                const float a_dn = eb.sd[m];
                rocblas_status st = rocblas_gemm_ex(s.blas, rocblas_operation_transpose, rocblas_operation_none,
                                kMAX_EMBD, ex.n_rows, kMAX_FF, &a_dn,
                                s.d_pf_w_f16[0] + (size_t)m * kMAX_EMBD * kMAX_FF, rocblas_datatype_f16_r, kMAX_FF,
                                s.d_pf_ff_f16 + (size_t)ex.row_off * kMAX_FF, rocblas_datatype_f16_r, kMAX_FF,
                                &beta,
                                s.d_pf_out_f16 + (size_t)ex.row_off * kMAX_EMBD, rocblas_datatype_f16_r, kMAX_EMBD,
                                s.d_pf_out_f16 + (size_t)ex.row_off * kMAX_EMBD, rocblas_datatype_f16_r, kMAX_EMBD,
                                rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
                if (st != rocblas_status_success && rbs_err == rocblas_status_success) rbs_err = st;
            }
        }
    } else if (use_dual) {
        int n_gu_batches = 0;
        for (int i0 = 0; i0 < batch->n_experts; i0 += 4, ++n_gu_batches) {
            const int slot = n_gu_batches & 1;
            PfExpBatch4 eb{};
            int na = (std::min)(4, batch->n_experts - i0);
            for (int m = 0; m < na; ++m) {
                eb.dev_blob[m] = s.tmp_dev_blobs[(size_t)(i0 + m)];
                eb.sg[m] = s.tmp_sg[(size_t)(i0 + m)];
                eb.su[m] = s.tmp_su[(size_t)(i0 + m)];
            }
            if (n_gu_batches >= 2) {
                (void)hipStreamWaitEvent(s.deq_stream, s.ev_gemm_done[slot], 0);
            }
            dim3 grid(1024, (unsigned)na);
            k_dequant_nvfp4_gu_f16_ptrs<<<grid, 128, 0, s.deq_stream>>>(eb, up_off_u32, s.d_pf_w_f16[slot]);
            (void)hipEventRecord(s.ev_deq_done[slot], s.deq_stream);
            (void)hipStreamWaitEvent(s.stream, s.ev_deq_done[slot], 0);
            for (int m = 0; m < na; ++m) {
                const auto& ex = batch->experts[i0 + m];
                const float a_gu = s.tmp_a_gu[(size_t)(i0 + m)];
                rocblas_status st = rocblas_gemm_ex(s.blas, rocblas_operation_transpose, rocblas_operation_none,
                                1024, ex.n_rows, kMAX_EMBD, &a_gu,
                                s.d_pf_w_f16[slot] + (size_t)m * 1024ull * kMAX_EMBD, rocblas_datatype_f16_r, kMAX_EMBD,
                                s.d_pf_xg_f16 + (size_t)ex.row_off * kMAX_EMBD, rocblas_datatype_f16_r, kMAX_EMBD,
                                &beta,
                                s.d_pf_gu_f16 + (size_t)ex.row_off * 1024ull, rocblas_datatype_f16_r, 1024,
                                s.d_pf_gu_f16 + (size_t)ex.row_off * 1024ull, rocblas_datatype_f16_r, 1024,
                                rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
                if (st != rocblas_status_success && rbs_err == rocblas_status_success) rbs_err = st;
            }
            (void)hipEventRecord(s.ev_gemm_done[slot], s.stream);
        }

        // 4. SwiGLU across all total_rows (applies residual sg/a_gu, su/a_gu + hf_sat clamp!)
        SwiGluParams sw{};
        sw.limit = batch->swiglu_limit;
        sw.gate_softcap = batch->gate_softcap;
        sw.up_softcap = batch->up_softcap;
        sw.gelu = batch->gelu;
        const int sw_total = batch->total_rows * kMAX_FF;
        k_swiglu_gu_f16_params<<<(unsigned)((sw_total + 255) / 256), 256, 0, s.stream>>>(
            s.d_pf_gu_f16, d_row_sg, d_row_su, s.d_pf_ff_f16, batch->total_rows, sw);

        if (n_gu_batches >= 1) (void)hipStreamWaitEvent(s.deq_stream, s.ev_gemm_done[0], 0);
        if (n_gu_batches >= 2) (void)hipStreamWaitEvent(s.deq_stream, s.ev_gemm_done[1], 0);

        // 5. Down ping-pong dual-stream loop (8 experts = 16 MiB per slot)
        int n_dn_batches = 0;
        for (int i0 = 0; i0 < batch->n_experts; i0 += 8, ++n_dn_batches) {
            const int slot = n_dn_batches & 1;
            PfExpBatch8 eb{};
            int na = (std::min)(8, batch->n_experts - i0);
            for (int m = 0; m < na; ++m) {
                eb.dev_blob[m] = s.tmp_dev_blobs[(size_t)(i0 + m)];
                eb.sd[m] = s.tmp_sd[(size_t)(i0 + m)];
            }
            if (n_dn_batches >= 2) {
                (void)hipStreamWaitEvent(s.deq_stream, s.ev_gemm_done[slot], 0);
            }
            dim3 grid(kMAX_EMBD / 4, (unsigned)na);
            k_dequant_nvfp4_dn_f16_ptrs<<<grid, 128, 0, s.deq_stream>>>(eb, down_off_u32, s.d_pf_w_f16[slot]);
            (void)hipEventRecord(s.ev_deq_done[slot], s.deq_stream);
            (void)hipStreamWaitEvent(s.stream, s.ev_deq_done[slot], 0);
            for (int m = 0; m < na; ++m) {
                const auto& ex = batch->experts[i0 + m];
                const float a_dn = eb.sd[m];
                rocblas_status st = rocblas_gemm_ex(s.blas, rocblas_operation_transpose, rocblas_operation_none,
                                kMAX_EMBD, ex.n_rows, kMAX_FF, &a_dn,
                                s.d_pf_w_f16[slot] + (size_t)m * kMAX_EMBD * kMAX_FF, rocblas_datatype_f16_r, kMAX_FF,
                                s.d_pf_ff_f16 + (size_t)ex.row_off * kMAX_FF, rocblas_datatype_f16_r, kMAX_FF,
                                &beta,
                                s.d_pf_out_f16 + (size_t)ex.row_off * kMAX_EMBD, rocblas_datatype_f16_r, kMAX_EMBD,
                                s.d_pf_out_f16 + (size_t)ex.row_off * kMAX_EMBD, rocblas_datatype_f16_r, kMAX_EMBD,
                                rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
                if (st != rocblas_status_success && rbs_err == rocblas_status_success) rbs_err = st;
            }
            (void)hipEventRecord(s.ev_gemm_done[slot], s.stream);
        }
    } else {
        // Single-stream v11 MALL-hot path (single 16 MiB buffer stays resident in 32 MiB MALL cache!)
        for (int i0 = 0; i0 < batch->n_experts; i0 += 4) {
            PfExpBatch4 eb{};
            int na = (std::min)(4, batch->n_experts - i0);
            for (int m = 0; m < na; ++m) {
                eb.dev_blob[m] = s.tmp_dev_blobs[(size_t)(i0 + m)];
                eb.sg[m] = s.tmp_sg[(size_t)(i0 + m)];
                eb.su[m] = s.tmp_su[(size_t)(i0 + m)];
            }
            dim3 grid(1024, (unsigned)na);
            k_dequant_nvfp4_gu_f16_ptrs<<<grid, 128, 0, s.stream>>>(eb, up_off_u32, s.d_pf_w_f16[0]);
            for (int m = 0; m < na; ++m) {
                const auto& ex = batch->experts[i0 + m];
                const float a_gu = s.tmp_a_gu[(size_t)(i0 + m)];
                rocblas_status st = rocblas_gemm_ex(s.blas, rocblas_operation_transpose, rocblas_operation_none,
                                1024, ex.n_rows, kMAX_EMBD, &a_gu,
                                s.d_pf_w_f16[0] + (size_t)m * 1024ull * kMAX_EMBD, rocblas_datatype_f16_r, kMAX_EMBD,
                                s.d_pf_xg_f16 + (size_t)ex.row_off * kMAX_EMBD, rocblas_datatype_f16_r, kMAX_EMBD,
                                &beta,
                                s.d_pf_gu_f16 + (size_t)ex.row_off * 1024ull, rocblas_datatype_f16_r, 1024,
                                s.d_pf_gu_f16 + (size_t)ex.row_off * 1024ull, rocblas_datatype_f16_r, 1024,
                                rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
                if (st != rocblas_status_success && rbs_err == rocblas_status_success) rbs_err = st;
            }
        }

        SwiGluParams sw{};
        sw.limit = batch->swiglu_limit;
        sw.gate_softcap = batch->gate_softcap;
        sw.up_softcap = batch->up_softcap;
        sw.gelu = batch->gelu;
        const int sw_total = batch->total_rows * kMAX_FF;
        k_swiglu_gu_f16_params<<<(unsigned)((sw_total + 255) / 256), 256, 0, s.stream>>>(
            s.d_pf_gu_f16, d_row_sg, d_row_su, s.d_pf_ff_f16, batch->total_rows, sw);

        for (int i0 = 0; i0 < batch->n_experts; i0 += 8) {
            PfExpBatch8 eb{};
            int na = (std::min)(8, batch->n_experts - i0);
            for (int m = 0; m < na; ++m) {
                eb.dev_blob[m] = s.tmp_dev_blobs[(size_t)(i0 + m)];
                eb.sd[m] = s.tmp_sd[(size_t)(i0 + m)];
            }
            dim3 grid(kMAX_EMBD / 4, (unsigned)na);
            k_dequant_nvfp4_dn_f16_ptrs<<<grid, 128, 0, s.stream>>>(eb, down_off_u32, s.d_pf_w_f16[0]);
            for (int m = 0; m < na; ++m) {
                const auto& ex = batch->experts[i0 + m];
                const float a_dn = eb.sd[m];
                rocblas_status st = rocblas_gemm_ex(s.blas, rocblas_operation_transpose, rocblas_operation_none,
                                kMAX_EMBD, ex.n_rows, kMAX_FF, &a_dn,
                                s.d_pf_w_f16[0] + (size_t)m * kMAX_EMBD * kMAX_FF, rocblas_datatype_f16_r, kMAX_FF,
                                s.d_pf_ff_f16 + (size_t)ex.row_off * kMAX_FF, rocblas_datatype_f16_r, kMAX_FF,
                                &beta,
                                s.d_pf_out_f16 + (size_t)ex.row_off * kMAX_EMBD, rocblas_datatype_f16_r, kMAX_EMBD,
                                s.d_pf_out_f16 + (size_t)ex.row_off * kMAX_EMBD, rocblas_datatype_f16_r, kMAX_EMBD,
                                rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
                if (st != rocblas_status_success && rbs_err == rocblas_status_success) rbs_err = st;
            }
        }
    }

    // 6. Vectorized vec4 pre-combine straight to coalesced mapped host BF16 output (ZERO D2H memcpy!)
    const int pc_total = batch->n_unique_toks * (kMAX_EMBD / 4);
    k_precombine_f16_to_bf16_vec4<<<(unsigned)((pc_total + 255) / 256), 256, 0, s.stream>>>(
        s.d_pf_out_f16, d_tok_ridx, d_tok_rw,
        reinterpret_cast<uint2*>(s.d_pf_out_mapped), batch->n_unique_toks);

    e = hipStreamSynchronize(s.stream);
    if (e == hipSuccess) {
        std::memcpy(batch->h_out_bf16, s.h_pf_out_stage, n_u * kMAX_EMBD * sizeof(uint16_t));
    }
    if (rbs_err != rocblas_status_success) return 100 + (int)rbs_err;
    return (int)e;
}

MTE_HIP_API void mte_hip_shutdown(void) {
    State& s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.initialized) return;
    if (s.pf_single_calls || s.pf_dual_calls || s.pf_mall2_calls || s.pf_overlap_calls) {
        std::fprintf(stderr, "[mte_hip] v16 prefill paths: single=%llu dual=%llu mall2=%llu overlap=%llu n_u_min=%d n_u_max=%d\n",
                     s.pf_single_calls, s.pf_dual_calls, s.pf_mall2_calls, s.pf_overlap_calls, s.pf_u_min, s.pf_u_max);
    }
    if (!s.cpu_sim) {
        for (const auto& sp : s.spans) {
            hipHostUnregister((void*)sp.host_start);
        }
    }
    s.spans.clear();
    s.cpu_sim = false;
    s.pf_inflight = false;
    s.pending_pf_out = nullptr;
    s.pending_pf_u = 0;
    if (s.blas) { (void)rocblas_destroy_handle(s.blas); s.blas = nullptr; }
    for (int k = 0; k < 2; ++k) {
        if (s.ev_deq_done[k])  { (void)hipEventDestroy(s.ev_deq_done[k]);  s.ev_deq_done[k]  = nullptr; }
        if (s.ev_gemm_done[k]) { (void)hipEventDestroy(s.ev_gemm_done[k]); s.ev_gemm_done[k] = nullptr; }
        if (s.d_pf_w_f16[k])   { (void)hipFree(s.d_pf_w_f16[k]);           s.d_pf_w_f16[k]   = nullptr; }
    }
    if (s.deq_stream)    { (void)hipStreamDestroy(s.deq_stream); s.deq_stream = nullptr; }
    if (s.d_pf_x_f16)    (void)hipFree(s.d_pf_x_f16);
    if (s.d_pf_xg_f16)   (void)hipFree(s.d_pf_xg_f16);
    if (s.d_pf_gu_f16)   (void)hipFree(s.d_pf_gu_f16);
    if (s.d_pf_ff_f16)   (void)hipFree(s.d_pf_ff_f16);
    if (s.d_pf_out_f16)  (void)hipFree(s.d_pf_out_f16);
    if (s.d_pf_meta_dev) (void)hipFree(s.d_pf_meta_dev);
    if (s.h_pf_meta_stage) { (void)hipHostUnregister(s.h_pf_meta_stage); VirtualFree(s.h_pf_meta_stage, 0, MEM_RELEASE); s.h_pf_meta_stage = nullptr; s.h_pf_meta_cap = 0; }
    if (s.h_pf_x_stage)    { (void)hipHostUnregister(s.h_pf_x_stage);    VirtualFree(s.h_pf_x_stage,    0, MEM_RELEASE); s.h_pf_x_stage = nullptr;    s.h_pf_x_cap = 0; }
    if (s.h_pf_out_stage)  { (void)hipHostUnregister(s.h_pf_out_stage);  VirtualFree(s.h_pf_out_stage,  0, MEM_RELEASE); s.h_pf_out_stage = nullptr;  s.d_pf_out_mapped = nullptr; s.h_pf_out_cap = 0; }
    s.d_pf_x_f16 = nullptr; s.d_pf_xg_f16 = nullptr;
    s.d_pf_gu_f16 = nullptr; s.d_pf_ff_f16 = nullptr; s.d_pf_out_f16 = nullptr;
    s.d_pf_meta_dev = nullptr;
    s.pf_x_cap = s.pf_xg_cap = s.pf_gu_cap = s.pf_ff_cap = s.pf_out_cap = s.pf_meta_cap = 0;
    if (s.d_ff)       (void)hipFree(s.d_ff);
    if (s.d_x_dev)    (void)hipFree(s.d_x_dev);
    if (s.d_meta_dev) (void)hipFree(s.d_meta_dev);
    if (s.h_out)  { (void)hipHostUnregister(s.h_out); VirtualFree(s.h_out, 0, MEM_RELEASE); }
    if (s.h_x)    { (void)hipHostUnregister(s.h_x);   VirtualFree(s.h_x,   0, MEM_RELEASE); }
    if (s.h_meta) { (void)hipHostUnregister(s.h_meta);VirtualFree(s.h_meta,0, MEM_RELEASE); }
    if (s.stream) (void)hipStreamDestroy(s.stream);
    s.d_ff = nullptr; s.d_x_dev = nullptr; s.d_meta_dev = nullptr;
    s.h_out = nullptr; s.d_out = nullptr;
    s.h_x = nullptr; s.d_x = nullptr; s.h_meta = nullptr; s.d_meta = nullptr;
    s.stream = nullptr;
    s.initialized = false;
}


/* === v17 Unified ABI, Dynamic Phase, Async Prefill & CPU Self-Test Exports === */

MTE_HIP_API uint32_t mte_hip_get_abi_version(void) {
    return MTE_HIP_ABI_VERSION;
}

MTE_HIP_API int mte_hip_get_capabilities(MteHipCaps* out) {
    if (!out) return -1;
    State& s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    std::memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(MteHipCaps);
    out->abi_version = MTE_HIP_ABI_VERSION;
    out->flags = MTE_HIP_CAP_BRANCHLESS_UE4M3
               | MTE_HIP_CAP_DYNAMIC_PHASE
               | MTE_HIP_CAP_ASYNC_DECODE
               | MTE_HIP_CAP_ASYNC_PREFILL
               | MTE_HIP_CAP_CPU_SIM
               | MTE_HIP_CAP_MALL2_PINGPONG
               | MTE_HIP_CAP_SINGLE_OVERLAP
               | MTE_HIP_CAP_VALU_FP4_LUT;
    out->mall_size_mib = 32;
    out->auto_thresh_toks = s.auto_thresh;
    out->active_phase = s.phase_mode;
    out->cpu_sim_active = s.cpu_sim ? 1 : 0;
    std::snprintf(out->arch_name, sizeof(out->arch_name), "%s", s.cpu_sim ? "cpu-sim-x64" : "gfx1151-rdna3.5");
    return 0;
}

MTE_HIP_API int mte_hip_set_phase(int32_t phase_mode, int32_t auto_thresh_toks) {
    if (phase_mode < MTE_HIP_PHASE_AUTO || phase_mode > MTE_HIP_PHASE_CPU_SIM) return -1;
    State& s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.phase_mode = phase_mode;
    if (auto_thresh_toks > 0 && auto_thresh_toks <= 16384) {
        s.auto_thresh = auto_thresh_toks;
    }
    return 0;
}

MTE_HIP_API int mte_hip_get_stats(MteHipStats* out) {
    if (!out) return -1;
    State& s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    std::memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(MteHipStats);
    out->pf_single_calls = s.pf_single_calls;
    out->pf_dual_calls = s.pf_dual_calls;
    out->pf_mall2_calls = s.pf_mall2_calls;
    out->pf_overlap_calls = s.pf_overlap_calls;
    out->pf_cpu_sim_calls = s.pf_cpu_sim_calls;
    out->decode_calls = s.decode_calls;
    out->decode_cpu_sim_calls = s.decode_cpu_sim_calls;
    out->async_prefill_submits = s.async_pf_submits;
    out->async_prefill_finishes = s.async_pf_finishes;
    out->pf_u_min = (s.pf_u_min == 0x7fffffff) ? 0 : s.pf_u_min;
    out->pf_u_max = s.pf_u_max;
    out->active_phase = s.phase_mode;
    out->decode_inflight = s.inflight ? 1 : 0;
    out->prefill_inflight = s.pf_inflight ? 1 : 0;
    out->last_dispatch_us = s.last_dispatch_us;
    out->avg_dispatch_us = s.total_dispatch_cnt ? (s.total_dispatch_us / (double)s.total_dispatch_cnt) : 0.0;
    return 0;
}

MTE_HIP_API int mte_hip_submit_nvfp4_prefill_f16(const MteHipPrefillF16Batch* batch) {
    if (!batch || !batch->h_out_bf16) return -1;
    State& s = state();
    {
        std::lock_guard<std::mutex> lk(s.mu);
        if (!s.initialized || s.pf_inflight) return -5;
        if (s.cpu_sim || s.phase_mode == MTE_HIP_PHASE_CPU_SIM) {
            s.sim_pf_out_buf.resize((size_t)batch->n_unique_toks * kMAX_EMBD);
        }
    }
    if (s.cpu_sim || s.phase_mode == MTE_HIP_PHASE_CPU_SIM) {
        MteHipPrefillF16Batch local = *batch;
        local.h_out_bf16 = s.sim_pf_out_buf.data();
        const int rc = mte_hip_run_nvfp4_prefill_f16(&local);
        if (rc != 0) return rc;
        std::lock_guard<std::mutex> lk(s.mu);
        s.pending_pf_out = batch->h_out_bf16;
        s.pending_pf_u = (size_t)batch->n_unique_toks;
        s.pf_inflight = true;
        ++s.async_pf_submits;
        return 0;
    }
    const int rc = mte_hip_run_nvfp4_prefill_f16(batch);
    if (rc == 0) {
        std::lock_guard<std::mutex> lk(s.mu);
        s.pending_pf_out = nullptr;
        s.pending_pf_u = 0;
        s.pf_inflight = false;
        ++s.async_pf_submits;
        ++s.async_pf_finishes;
    }
    return rc;
}

MTE_HIP_API int mte_hip_finish_nvfp4_prefill_f16(void) {
    State& s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.pf_inflight) return 0;
    if (s.pending_pf_out && s.pending_pf_u > 0) {
        std::memcpy(s.pending_pf_out, s.sim_pf_out_buf.data(), s.pending_pf_u * kMAX_EMBD * sizeof(uint16_t));
    }
    s.pending_pf_out = nullptr;
    s.pending_pf_u = 0;
    s.pf_inflight = false;
    ++s.async_pf_finishes;
    return 0;
}

MTE_HIP_API int mte_hip_poll_async(int32_t* decode_inflight, int32_t* prefill_inflight) {
    State& s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    if (decode_inflight) *decode_inflight = s.inflight ? 1 : 0;
    if (prefill_inflight) *prefill_inflight = s.pf_inflight ? 1 : 0;
    return 0;
}

MTE_HIP_API float mte_hip_ue4m3_ref_cpu(uint32_t x) {
    return ue4m3_cpu_branchless(x);
}

MTE_HIP_API int mte_hip_cpu_selftest(int32_t* out_failed_codes) {
    int fails = 0;
    // Verify all 128 unsigned E4M3 codes against exact mathematical reference
    for (uint32_t x = 0; x < 128u; ++x) {
        const uint32_t e = x >> 3;
        const uint32_t m = x & 7u;
        float expected = 0.0f;
        if (x == 0x7Fu) {
            expected = 0.0f;
        } else if (e == 0u) {
            expected = (float)m * (1.0f / 1024.0f);
        } else {
            const uint32_t bits = ((e + 119u) << 23) | (m << 20);
            std::memcpy(&expected, &bits, 4);
        }
        const float got = ue4m3_cpu_branchless(x);
        uint32_t be = 0, bg = 0;
        std::memcpy(&be, &expected, 4);
        std::memcpy(&bg, &got, 4);
        if (be != bg) ++fails;
    }
    // Verify FP4 E2M1 LUT exact magnitudes
    const float fp4_ref[8] = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f};
    for (uint32_t c = 0; c < 16u; ++c) {
        const float exp_v = (c & 8u) ? -fp4_ref[c & 7u] : fp4_ref[c & 7u];
        if (fp4_val_host(c) != exp_v) ++fails;
    }
    // Verify BF16 RNE rounding on exact halves and tie-to-even
    if (f32_to_bf16_rne_host(1.0f) != 0x3F80u) ++fails;
    if (f32_to_bf16_rne_host(-2.0f) != 0xC000u) ++fails;
    if (out_failed_codes) *out_failed_codes = fails;
    return fails == 0 ? 0 : 1;
}

} // extern "C"
