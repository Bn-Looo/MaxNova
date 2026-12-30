#include "twin_v17_scheduler.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace twin_v17 {

// sm_120 double-buffered staging helper kernel: scales FP16 activation rows in-place for ping-pong handoff.
__global__ void k_twin_v17_pingpong_scale_fp16(const __half* __restrict__ src,
                                               __half* __restrict__ dst,
                                               int n,
                                               float scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __float2half_rn(__half2float(src[i]) * scale);
    }
}

// sm_120 deterministic XOR checksum kernel for tomorrow's dual-GPU eGPU link integrity test.
__global__ void k_twin_v17_xor_checksum(const uint32_t* __restrict__ data, int n_u32, uint32_t* __restrict__ out) {
    __shared__ uint32_t s_xor[256];
    const int tid = threadIdx.x;
    uint32_t acc = 0u;
    for (int i = blockIdx.x * blockDim.x + tid; i < n_u32; i += gridDim.x * blockDim.x) {
        acc ^= data[i];
    }
    s_xor[tid] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_xor[tid] ^= s_xor[tid + s];
        __syncthreads();
    }
    if (tid == 0) atomicXor(out, s_xor[0]);
}

struct NvidiaProbeResult {
    ReturnCode rc = TWIN_RC_NO_NVIDIA_DEVICE;
    int device_count = 0;
    int major = 0;
    int minor = 0;
    int64_t free_mib = 0;
    int64_t total_mib = 0;
    char name[256] = {};
    char uuid[80] = {};
    char error_msg[256] = {};
};

static void format_uuid(const unsigned char bytes[16], char out[80]) {
    std::snprintf(out, 80,
        "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
        bytes[0], bytes[1], bytes[2], bytes[3],
        bytes[4], bytes[5],
        bytes[6], bytes[7],
        bytes[8], bytes[9],
        bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15]);
}

NvidiaProbeResult probe_nvidia() {
    NvidiaProbeResult r{};
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        const char* es = cudaGetErrorString(err);
        if (err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver) {
            r.rc = TWIN_RC_NO_NVIDIA_DEVICE;
        } else {
            r.rc = TWIN_RC_CUDA_DRIVER_ERROR;
        }
        std::snprintf(r.error_msg, sizeof(r.error_msg), "%s (cudaErr=%d)", es ? es : "unknown", (int)err);
        (void)cudaGetLastError();
        return r;
    }
    if (count <= 0) {
        r.rc = TWIN_RC_NO_NVIDIA_DEVICE;
        std::snprintf(r.error_msg, sizeof(r.error_msg), "no CUDA device detected");
        return r;
    }
    r.device_count = count;
    cudaDeviceProp prop{};
    err = cudaGetDeviceProperties(&prop, 0);
    if (err == cudaSuccess) {
        std::snprintf(r.name, sizeof(r.name), "%s", prop.name);
        r.major = prop.major;
        r.minor = prop.minor;
        format_uuid(reinterpret_cast<const unsigned char*>(prop.uuid.bytes), r.uuid);
    }
    size_t free_b = 0, total_b = 0;
    err = cudaMemGetInfo(&free_b, &total_b);
    if (err == cudaSuccess) {
        r.free_mib = (int64_t)(free_b / (1024ull * 1024ull));
        r.total_mib = (int64_t)(total_b / (1024ull * 1024ull));
        r.rc = check_vram_guard(r.free_mib);
    } else {
        r.rc = TWIN_RC_CUDA_DRIVER_ERROR;
        std::snprintf(r.error_msg, sizeof(r.error_msg), "cudaMemGetInfo failed: %s", cudaGetErrorString(err));
    }
    return r;
}

static int probe_hip_dll(uint32_t* out_abi, int* out_selftest_rc, int* out_selftest_fails, char* out_arch, size_t arch_cap) {
    *out_abi = 0;
    *out_selftest_rc = -1;
    *out_selftest_fails = -1;
    std::snprintf(out_arch, arch_cap, "unknown");
#ifdef _WIN32
    wchar_t path[MAX_PATH] = {};
    HMODULE h = nullptr;
    auto try_load_hip = [](const wchar_t* dll_path) -> HMODULE {
        if (HMODULE mod = LoadLibraryW(dll_path)) return mod;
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
        HMODULE mod = nullptr;
        DLL_DIRECTORY_COOKIE ck = AddDllDirectory(wdir);
        if (ck) {
            mod = LoadLibraryExW(dll_path, nullptr,
                                 LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_USER_DIRS |
                                 LOAD_LIBRARY_SEARCH_SYSTEM32);
            RemoveDllDirectory(ck);
        }
        if (!mod) {
            SetDllDirectoryW(wdir);
            mod = LoadLibraryW(dll_path);
            SetDllDirectoryW(nullptr);
        }
        return mod;
    };
    if (GetModuleFileNameW(nullptr, path, MAX_PATH) > 0) {
        wchar_t* slash = wcsrchr(path, L'\\');
        if (slash) {
            *(slash + 1) = L'\0';
            wcsncat_s(path, L"mte_hip_experts.dll", _TRUNCATE);
            h = try_load_hip(path);
        }
    }
    if (!h) h = try_load_hip(L"mte_hip_experts.dll");
    if (!h) return TWIN_RC_HIP_DLL_MISSING;

    using FnAbi = uint32_t (*)(void);
    using FnSelftest = int (*)(int32_t*);
    auto fn_abi = reinterpret_cast<FnAbi>(GetProcAddress(h, "mte_hip_get_abi_version"));
    auto fn_st  = reinterpret_cast<FnSelftest>(GetProcAddress(h, "mte_hip_cpu_selftest"));
    int rc = TWIN_RC_OK;
    if (!fn_abi) {
        rc = TWIN_RC_ABI_MISMATCH;
    } else {
        *out_abi = fn_abi();
        if (*out_abi != kExpectedHipAbi) rc = TWIN_RC_ABI_MISMATCH;
    }
    if (fn_st) {
        int32_t fails = 0;
        *out_selftest_rc = fn_st(&fails);
        *out_selftest_fails = fails;
        if (*out_selftest_rc != 0) rc = TWIN_RC_ABI_MISMATCH;
    }
    std::snprintf(out_arch, arch_cap, "gfx1151-rdna3.5");
    FreeLibrary(h);
    return rc;
#else
    return TWIN_RC_HIP_DLL_MISSING;
#endif
}

extern "C" {

int twin_v17_probe_cli(void) {
    const NvidiaProbeResult nv = probe_nvidia();
    uint32_t hip_abi = 0;
    int hip_st_rc = -1, hip_st_fails = -1;
    char hip_arch[32] = {};
    const int hip_rc = probe_hip_dll(&hip_abi, &hip_st_rc, &hip_st_fails, hip_arch, sizeof(hip_arch));

    std::printf("{\n");
    std::printf("  \"engine\": \"basalt-twin-v17\",\n");
    std::printf("  \"base_source\": \"upstream/Basalt-v0.11.0 + twin-v16 + v17-fusion (MIT)\",\n");
    std::printf("  \"v012_parity\": [\"k8v4\", \"k8v5\", \"max-running\", \"adapter\", \"video-max-tokens\", \"kv-pool\", \"kv-disk\", \"thinking-loop-tokens\", \"pool-spread\"],\n");
    std::printf("  \"cuda_compile_arch\": \"sm_120\",\n");
    std::printf("  \"vram_soft_reserve_mib\": %lld,\n", (long long)kVramSoftReserveMiB);
    std::printf("  \"vram_hard_floor_mib\": %lld,\n", (long long)kVramHardFloorMiB);
    std::printf("  \"nvidia\": {\n");
    std::printf("    \"rc\": %d,\n", (int)nv.rc);
    std::printf("    \"present\": %s,\n", nv.device_count > 0 ? "true" : "false");
    std::printf("    \"device_count\": %d,\n", nv.device_count);
    std::printf("    \"name\": \"%s\",\n", nv.name);
    std::printf("    \"uuid\": \"%s\",\n", nv.uuid);
    std::printf("    \"compute_cap\": \"%d.%d\",\n", nv.major, nv.minor);
    std::printf("    \"free_mib\": %lld,\n", (long long)nv.free_mib);
    std::printf("    \"total_mib\": %lld,\n", (long long)nv.total_mib);
    std::printf("    \"error\": \"%s\"\n", nv.error_msg);
    std::printf("  },\n");
    std::printf("  \"hip_dll\": {\n");
    std::printf("    \"rc\": %d,\n", hip_rc);
    std::printf("    \"abi_version\": \"0x%08x\",\n", hip_abi);
    std::printf("    \"expected_abi\": \"0x%08x\",\n", kExpectedHipAbi);
    std::printf("    \"arch\": \"%s\",\n", hip_arch);
    std::printf("    \"cpu_selftest_rc\": %d,\n", hip_st_rc);
    std::printf("    \"cpu_selftest_failed_codes\": %d\n", hip_st_fails);
    std::printf("  }\n");
    std::printf("}\n");

    if (hip_rc != TWIN_RC_OK) return hip_rc;
    return (int)nv.rc;
}

int twin_v17_cost_demo_cli(void) {
    CostAwareScheduler sched;
    const int toks_list[] = {8, 32, 128, 512, 4096, 16384};
    std::printf("{\n  \"scheduler\": \"twin_v17_cost_aware\",\n  \"decisions\": [\n");
    for (size_t i = 0; i < sizeof(toks_list) / sizeof(toks_list[0]); ++i) {
        RouteInput in{};
        in.n_unique_toks = toks_list[i];
        in.n_experts = (toks_list[i] < 32) ? 8 : 128;
        in.total_rows = toks_list[i] * 8;
        in.is_decode = (toks_list[i] <= 8);
        in.nvidia_present = true;
        in.hip_ready = true;
        in.nvidia_free_mib = 8192;
        const RouteDecision d = sched.decide(in);
        std::printf("    {\"n_u\": %d, \"decode\": %s, \"target\": %d, \"phase\": %d, \"double_buf\": %s, \"est_hip_us\": %.1f, \"est_cpu_us\": %.1f, \"est_pcie_us\": %.1f, \"reason\": \"%s\"}%s\n",
                    in.n_unique_toks, in.is_decode ? "true" : "false", (int)d.target, d.hip_phase_mode,
                    d.use_double_buf ? "true" : "false", d.est_hip_us, d.est_cpu_us, d.est_pcie_us,
                    d.reason, (i + 1 < sizeof(toks_list) / sizeof(toks_list[0])) ? "," : "");
    }
    std::printf("  ],\n  \"guard_tests\": {\n");
    std::printf("    \"free_2048\": %d,\n", (int)check_vram_guard(2048));
    std::printf("    \"free_1400\": %d,\n", (int)check_vram_guard(1400));
    std::printf("    \"free_900\": %d\n", (int)check_vram_guard(900));
    std::printf("  }\n}\n");
    return 0;
}

int twin_v17_has_nvidia_device(void) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    return count > 0 ? 1 : 0;
}

} // extern "C"

} // namespace twin_v17
