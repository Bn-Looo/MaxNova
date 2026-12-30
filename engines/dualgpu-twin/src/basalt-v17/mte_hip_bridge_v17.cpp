#include "basalt/kernels/cpu/mte_hip_bridge.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "twin_v17_scheduler.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace mte_hip_bridge {
namespace {

constexpr int kMaxJobs = 96;
constexpr int kMaxNt   = 8;

struct MteHipNvfp4Job {
    const uint8_t* blob;
    int32_t nt;
    const void* nact[kMaxNt];
    float* out[kMaxNt];
};

struct MteHipNvfp4Batch {
    int32_t n_jobs;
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
    const MteHipNvfp4Job* jobs;
};

struct MteHipPrefillExpert {
    const uint8_t* blob;
    int32_t row_off;
    int32_t n_rows;
};

struct MteHipPrefillF16Batch {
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
    const uint16_t* h_x_f16;
    const MteHipPrefillExpert* experts;
    const int32_t* h_row_tok_slot;
    const int32_t* h_tok_row_idx;
    const float* h_tok_row_w;
    uint16_t* h_out_bf16;
};

using FnInit         = int (*)(int, char*, int);
using FnReg          = int (*)(void*, size_t, uint64_t*);
using FnUnreg        = int (*)(void*);
using FnRun          = int (*)(const MteHipNvfp4Batch*);
using FnPrefillF16   = int (*)(const MteHipPrefillF16Batch*);
using FnSubmit       = int (*)(const MteHipNvfp4Batch*);
using FnFinish       = int (*)(void);
using FnShut         = void (*)(void);
using FnGetAbi       = uint32_t (*)(void);
using FnSetPhase     = int (*)(int32_t, int32_t);
using FnSubmitPf     = int (*)(const MteHipPrefillF16Batch*);
using FnFinishPf     = int (*)(void);

struct BridgeState {
    std::once_flag once;
    bool ready = false;
    bool cpu_sim = false;
    int min_jobs = 4;
    float share = 1.0f;
    bool prefill_only = true;
    bool prefill_wmma = true;
    bool allow_lent = true;
    int cpu_tiny = 0;
    int prefill_max_rows = 2048;
    int64_t stream_all_min_override = 32768;
    uint32_t abi_version = 0;
    twin_v17::CostAwareScheduler scheduler;
    std::atomic<uint64_t> calls{0};
    std::atomic<uint64_t> fallbacks{0};
    std::atomic<uint64_t> phase_switches{0};
#ifdef _WIN32
    HMODULE dll = nullptr;
#endif
    FnInit       fn_init        = nullptr;
    FnReg        fn_reg         = nullptr;
    FnUnreg      fn_unreg       = nullptr;
    FnRun        fn_run         = nullptr;
    FnPrefillF16 fn_prefill_f16 = nullptr;
    FnSubmit     fn_submit      = nullptr;
    FnFinish     fn_finish      = nullptr;
    FnShut       fn_shut        = nullptr;
    FnGetAbi     fn_get_abi     = nullptr;
    FnSetPhase   fn_set_phase   = nullptr;
    FnSubmitPf   fn_submit_pf   = nullptr;
    FnFinishPf   fn_finish_pf   = nullptr;

    ~BridgeState() {
#ifdef _WIN32
        if (ready) {
            std::fprintf(stderr,
                "[mte_hip_v17] session summary: abi=0x%08x cpu_sim=%d gpu_calls=%llu cpu_fallbacks=%llu phase_switches=%llu\n",
                abi_version, cpu_sim ? 1 : 0,
                (unsigned long long)calls.load(),
                (unsigned long long)fallbacks.load(),
                (unsigned long long)phase_switches.load());
        }
        if (ready && fn_shut) fn_shut();
        if (dll) { FreeLibrary(dll); dll = nullptr; }
#endif
    }
};

BridgeState& state() {
    static BridgeState s;
    return s;
}

void init_once() {
    BridgeState& s = state();
    const char* flag = std::getenv("MTE_HIP_COLD_EXPERTS");
    const char* sim_flag = std::getenv("MTE_HIP_CPU_SIM");
    const bool want_sim = (sim_flag && sim_flag[0] == '1');
    if (!want_sim && (!flag || flag[0] != '1')) return;

    if (const char* mj = std::getenv("MTE_HIP_MIN_JOBS")) {
        int v = std::atoi(mj);
        if (v >= 1 && v <= kMaxJobs) s.min_jobs = v;
    }
    if (const char* sh = std::getenv("MTE_HIP_SHARE")) {
        float f = (float)std::atof(sh);
        if (f >= 0.0f && f <= 1.0f) s.share = f;
    }
    if (const char* po = std::getenv("MTE_HIP_PREFILL_ONLY")) {
        s.prefill_only = (po[0] != '0');
    }
    if (const char* wm = std::getenv("MTE_HIP_PREFILL_WMMA")) {
        s.prefill_wmma = (wm[0] != '0');
    }
    if (const char* le = std::getenv("MTE_HIP_LENT_EXPERTS")) {
        s.allow_lent = (le[0] != '0');
    }
    if (const char* ct = std::getenv("MTE_HIP_CPU_TINY_MAX")) {
        int v = std::atoi(ct);
        if (v >= 0 && v <= 64) s.cpu_tiny = v;
    }
    s.prefill_max_rows = s.prefill_wmma ? 2048 : 64;
    if (const char* mr = std::getenv("MTE_HIP_PREFILL_MAX_ROWS")) {
        int v = std::atoi(mr);
        if (v >= 8 && v <= 4096) s.prefill_max_rows = v;
    }
    if (const char* sm = std::getenv("MTE_HIP_STREAM_ALL_MIN")) {
        long long v = std::atoll(sm);
        if (v >= 0) s.stream_all_min_override = (int64_t)v;
    }

#ifdef _WIN32
    auto try_load_dll = [](const wchar_t* dll_path) -> HMODULE {
        if (HMODULE h = LoadLibraryW(dll_path)) return h;
        wchar_t wdir[MAX_PATH] = {};
        if (const char* env_dir = std::getenv("MTE_HIP_THEROCK_BIN")) {
            if (env_dir[0] != '\0') {
                MultiByteToWideChar(CP_UTF8, 0, env_dir, -1, wdir, MAX_PATH);
            }
        }
        if (wdir[0] == L'\0') {
            wcsncpy_s(wdir, L"C:\\therock-dist-windows-gfx1151-10.1.0\\bin", _TRUNCATE);
        }
        const DWORD attr = GetFileAttributesW(wdir);
        if (attr == INVALID_FILE_ATTRIBUTES || (attr & FILE_ATTRIBUTE_DIRECTORY) == 0) return nullptr;
        HMODULE h = nullptr;
        DLL_DIRECTORY_COOKIE ck = AddDllDirectory(wdir);
        if (ck) {
            h = LoadLibraryExW(dll_path, nullptr,
                               LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_USER_DIRS |
                               LOAD_LIBRARY_SEARCH_SYSTEM32);
            RemoveDllDirectory(ck);
        }
        if (!h) {
            SetDllDirectoryW(wdir);
            h = LoadLibraryW(dll_path);
            SetDllDirectoryW(nullptr);
        }
        return h;
    };

    wchar_t path[MAX_PATH] = {};
    if (GetModuleFileNameW(nullptr, path, MAX_PATH) > 0) {
        wchar_t* slash = wcsrchr(path, L'\\');
        if (slash) {
            *(slash + 1) = L'\0';
            wcsncat_s(path, L"mte_hip_experts.dll", _TRUNCATE);
            s.dll = try_load_dll(path);
        }
    }
    if (!s.dll) s.dll = try_load_dll(L"mte_hip_experts.dll");
    if (!s.dll) {
        std::fprintf(stderr, "[mte_hip_v17] enabled=1 but LoadLibraryW(mte_hip_experts.dll) failed err=%lu; falling back to CPU\n",
                     (unsigned long)GetLastError());
        return;
    }
    s.fn_init        = reinterpret_cast<FnInit>(GetProcAddress(s.dll, "mte_hip_init"));
    s.fn_reg         = reinterpret_cast<FnReg>(GetProcAddress(s.dll, "mte_hip_register_host"));
    s.fn_unreg       = reinterpret_cast<FnUnreg>(GetProcAddress(s.dll, "mte_hip_unregister_host"));
    s.fn_run         = reinterpret_cast<FnRun>(GetProcAddress(s.dll, "mte_hip_run_nvfp4_multi"));
    s.fn_prefill_f16 = reinterpret_cast<FnPrefillF16>(GetProcAddress(s.dll, "mte_hip_run_nvfp4_prefill_f16"));
    s.fn_submit      = reinterpret_cast<FnSubmit>(GetProcAddress(s.dll, "mte_hip_submit_nvfp4_multi"));
    s.fn_finish      = reinterpret_cast<FnFinish>(GetProcAddress(s.dll, "mte_hip_finish_nvfp4_multi"));
    s.fn_shut        = reinterpret_cast<FnShut>(GetProcAddress(s.dll, "mte_hip_shutdown"));
    s.fn_get_abi     = reinterpret_cast<FnGetAbi>(GetProcAddress(s.dll, "mte_hip_get_abi_version"));
    s.fn_set_phase   = reinterpret_cast<FnSetPhase>(GetProcAddress(s.dll, "mte_hip_set_phase"));
    s.fn_submit_pf   = reinterpret_cast<FnSubmitPf>(GetProcAddress(s.dll, "mte_hip_submit_nvfp4_prefill_f16"));
    s.fn_finish_pf   = reinterpret_cast<FnFinishPf>(GetProcAddress(s.dll, "mte_hip_finish_nvfp4_prefill_f16"));

    if (!s.fn_init || !s.fn_reg || !s.fn_unreg || !s.fn_run || !s.fn_submit || !s.fn_finish || !s.fn_shut) {
        std::fprintf(stderr, "[mte_hip_v17] missing required DLL exports; falling back to CPU\n");
        FreeLibrary(s.dll);
        s.dll = nullptr;
        return;
    }
    if (s.fn_get_abi) {
        s.abi_version = s.fn_get_abi();
        if (s.abi_version != twin_v17::kExpectedHipAbi) {
            std::fprintf(stderr, "[mte_hip_v17] ABI mismatch got=0x%08x expected=0x%08x; falling back to CPU\n",
                         s.abi_version, twin_v17::kExpectedHipAbi);
            FreeLibrary(s.dll);
            s.dll = nullptr;
            return;
        }
    }
    int dev_id = want_sim ? -1 : 0;
    if (!want_sim) {
        if (const char* dv = std::getenv("MTE_HIP_DEVICE")) dev_id = std::atoi(dv);
    }
    char err[256] = {};
    const int rc = s.fn_init(dev_id, err, (int)sizeof(err));
    if (rc != 0) {
        std::fprintf(stderr, "[mte_hip_v17] mte_hip_init(dev=%d) failed rc=%d: %s; falling back to CPU\n", dev_id, rc, err);
        FreeLibrary(s.dll);
        s.dll = nullptr;
        return;
    }
    s.cpu_sim = (dev_id == -1);
    s.ready = true;
    std::fprintf(stderr,
        "[mte_hip_v17] AMD 8060S v17 bridge ACTIVE (abi=0x%08x, dev=%d, cpu_sim=%d, prefill_only=%d, prefill_wmma=%d, prefill_max_rows=%d, lent=%d, soft_vram=%lldMiB, hard_vram=%lldMiB)\n",
        s.abi_version, dev_id, s.cpu_sim ? 1 : 0,
        s.prefill_only ? 1 : 0, (s.prefill_wmma && s.fn_prefill_f16) ? 1 : 0,
        s.prefill_max_rows, s.allow_lent ? 1 : 0,
        (long long)twin_v17::kVramSoftReserveMiB, (long long)twin_v17::kVramHardFloorMiB);
#endif
}

}  // namespace

bool enabled() {
    BridgeState& s = state();
    std::call_once(s.once, init_once);
    return s.ready;
}

bool register_host_span(void* ptr, size_t bytes) {
    if (!enabled() || !ptr || bytes == 0) return false;
    uint64_t dev = 0;
    const int rc = state().fn_reg(ptr, bytes, &dev);
    if (rc != 0) {
        std::fprintf(stderr, "[mte_hip_v17] register_host_span(%p, %zu) failed rc=%d\n", ptr, bytes, rc);
        return false;
    }
    return true;
}

void unregister_host_span(void* ptr) {
    if (!state().ready || !ptr) return;
    state().fn_unreg(ptr);
}

bool prefill_only() { return enabled() && state().prefill_only; }
bool prefill_wmma_enabled() { return enabled() && state().prefill_wmma && state().fn_prefill_f16 != nullptr; }
bool allow_lent_experts() { return enabled() && state().allow_lent; }
int cpu_tiny_max() { return enabled() ? state().cpu_tiny : 0; }
int prefill_max_rows() { return enabled() ? state().prefill_max_rows : basalt::kernels::cpu::MAXT; }

bool run_nvfp4_prefill_f16(const basalt::kernels::cpu::NativeFmt& f,
                           int32_t n_unique_toks,
                           int32_t n_experts,
                           int32_t total_rows,
                           const uint16_t* h_x_f16,
                           const PrefillExpertSpan* experts,
                           const int32_t* h_row_tok_slot,
                           const int32_t* h_tok_row_idx,
                           const float* h_tok_row_w,
                           uint16_t* h_out_bf16) {
    if (!prefill_wmma_enabled()) return false;
    if (f.gu_type != GGML_TYPE_NVFP4 || f.d_type != GGML_TYPE_NVFP4 ||
        (f.up_type >= 0 && f.up_type != GGML_TYPE_NVFP4)) return false;
    if (f.n_embd != 2048 || f.n_ff != 512 || f.relu2_cap > 0.f || f.sparse_down || f.down_sectors) return false;

    BridgeState& s = state();
    twin_v17::RouteInput ri{};
    ri.n_unique_toks = n_unique_toks;
    ri.n_experts = n_experts;
    ri.total_rows = total_rows;
    ri.n_embd = (int32_t)f.n_embd;
    ri.n_ff = (int32_t)f.n_ff;
    ri.is_decode = false;
    ri.nvidia_present = true;
    ri.hip_ready = s.ready;
    ri.nvidia_free_mib = 4096; /* runtime VRAM guarded externally by driver/twin_v17 */
    const twin_v17::RouteDecision dec = s.scheduler.decide(ri);
    if (s.fn_set_phase && !s.cpu_sim) {
        s.fn_set_phase(dec.hip_phase_mode, s.scheduler.config().auto_thresh_toks);
        s.phase_switches.fetch_add(1, std::memory_order_relaxed);
    }

    MteHipPrefillF16Batch b{};
    b.n_unique_toks  = n_unique_toks;
    b.n_experts      = n_experts;
    b.total_rows     = total_rows;
    b.n_embd         = (int32_t)f.n_embd;
    b.n_ff           = (int32_t)f.n_ff;
    b.up_off         = f.up_off;
    b.down_off       = f.down_off;
    b.blob_bytes     = f.bytes;
    b.has_tail       = f.tail >= 12 ? 1 : 0;
    b.tail_off       = f.tail >= 12 ? (f.bytes - f.tail) : 0;
    b.swiglu_limit   = f.swiglu_limit;
    b.gate_softcap   = f.gate_softcap;
    b.up_softcap     = f.up_softcap;
    b.gelu           = f.gelu ? 1 : 0;
    b.h_x_f16        = h_x_f16;
    b.experts        = reinterpret_cast<const MteHipPrefillExpert*>(experts);
    b.h_row_tok_slot = h_row_tok_slot;
    b.h_tok_row_idx  = h_tok_row_idx;
    b.h_tok_row_w    = h_tok_row_w;
    b.h_out_bf16     = h_out_bf16;

    const int rc = s.fn_prefill_f16(&b);
    if (rc == 0) {
        s.calls.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    s.fallbacks.fetch_add(1, std::memory_order_relaxed);
    return false;
}

int64_t stream_all_min(int64_t stock_val) {
    if (!enabled()) return stock_val;
    const int64_t ov = state().stream_all_min_override;
    if (ov <= 0) return stock_val;
    return ov > stock_val ? ov : stock_val;
}

int split_count(int n, bool decode) {
    if (!enabled()) return 0;
    BridgeState& s = state();
    if (decode && s.prefill_only) return 0;
    if (!decode && s.prefill_wmma && s.fn_prefill_f16 != nullptr) return 0;
    if (n < s.min_jobs || s.share <= 0.0f) return 0;
    if (s.share >= 0.99f) return n;
    return std::clamp((int)std::lround((double)n * (double)s.share), 1, n);
}

static bool build_and_dispatch(const basalt::kernels::cpu::NativeFmt& f,
                               basalt::kernels::cpu::ExpertJobMulti* jobs,
                               int n,
                               FnRun fn) {
    if (n <= 0 || n > kMaxJobs || !jobs || !fn) return false;
    if (f.gu_type != GGML_TYPE_NVFP4 || f.d_type != GGML_TYPE_NVFP4 ||
        (f.up_type >= 0 && f.up_type != GGML_TYPE_NVFP4)) return false;
    if (f.gu_act != GGML_TYPE_Q8_0 || f.d_act != GGML_TYPE_Q8_0) return false;
    if (f.n_embd != 2048 || f.n_ff != 512 || f.relu2_cap > 0.f || f.sparse_down || f.down_sectors) return false;

    MteHipNvfp4Job hjobs[kMaxJobs];
    for (int i = 0; i < n; ++i) {
        const auto& j = jobs[i];
        if (j.fmt != nullptr || !j.blob || j.nt <= 0 || j.nt > kMaxNt) return false;
        hjobs[i].blob = j.blob;
        hjobs[i].nt = j.nt;
        for (int t = 0; t < j.nt; ++t) {
            hjobs[i].nact[t] = j.nact[t];
            hjobs[i].out[t]  = j.out[t];
        }
        for (int t = j.nt; t < kMaxNt; ++t) {
            hjobs[i].nact[t] = nullptr;
            hjobs[i].out[t]  = nullptr;
        }
    }

    MteHipNvfp4Batch batch{};
    batch.n_jobs       = n;
    batch.n_embd       = (int32_t)f.n_embd;
    batch.n_ff         = (int32_t)f.n_ff;
    batch.up_off       = f.up_off;
    batch.down_off     = f.down_off;
    batch.blob_bytes   = f.bytes;
    batch.has_tail     = f.tail >= 12 ? 1 : 0;
    batch.tail_off     = f.tail >= 12 ? (f.bytes - f.tail) : 0;
    batch.swiglu_limit = f.swiglu_limit;
    batch.gate_softcap = f.gate_softcap;
    batch.up_softcap   = f.up_softcap;
    batch.gelu         = f.gelu ? 1 : 0;
    batch.jobs         = hjobs;

    return fn(&batch) == 0;
}

bool submit_nvfp4_multi(const basalt::kernels::cpu::NativeFmt& f,
                        basalt::kernels::cpu::ExpertJobMulti* jobs,
                        int n) {
    if (!enabled()) return false;
    return build_and_dispatch(f, jobs, n, state().fn_submit);
}

bool finish_nvfp4_multi() {
    BridgeState& s = state();
    if (!s.ready || !s.fn_finish) return false;
    if (s.fn_finish() == 0) {
        s.calls.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    s.fallbacks.fetch_add(1, std::memory_order_relaxed);
    return false;
}

bool try_run_nvfp4_multi(const basalt::kernels::cpu::NativeFmt& f,
                         basalt::kernels::cpu::ExpertJobMulti* jobs,
                         int n) {
    if (!enabled()) return false;
    BridgeState& s = state();
    if (n < s.min_jobs) return false;
    if (build_and_dispatch(f, jobs, n, s.fn_run)) {
        s.calls.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    s.fallbacks.fetch_add(1, std::memory_order_relaxed);
    return false;
}

}  // namespace mte_hip_bridge
