#pragma once
// mode_presets.hpp — Honest 3-mode runtime preset resolver for MaxNova v5.0.
// Clean-room MIT C++ header.
//
// Modes:
//   auto         : Original precision dense (dense_q6=0), on-demand paged KV,
//                  auto-selects 64G vs 128G budget from host memory.
//   exact_lowmem : Strict original precision (dense_q6=0, bf16 KV), smallest
//                  initial segment (32K) and chunk (4096) for <=30 GiB startup.
//   turbo        : Opt-in accelerated mode (dense_q6=1 q6g64, q8 KV). Clearly
//                  labeled NON-LOSSLESS; never advertised as exact/bit-identical.

#include <cstring>
#include <string>

namespace maxnova {

enum class RunMode { kAuto, kExactLowMem, kTurbo };

struct ModePreset {
  RunMode mode = RunMode::kAuto;
  const char* name = "auto";
  const char* honesty_label = "original-precision-dynamic-paged";
  bool lossless_dense = true;
  bool lossless_kv = true;
  int dense_q6 = 0;              // 0 = exact/native/q8g32, 1 = q6g64 (lossy!)
  const char* kv_type = "bf16";
  const char* mtp_kv_type = "bf16";
  int kv_initial_tokens = 65536; // startup mounted segment
  int kv_max_tokens = 1048576;   // logical 1M max context
  int kv_pool_cap_tokens = 1048576;
  int prefill_chunk = 8192;
  int rckpt_max = 8;
  int parallel = 1;
};

inline ModePreset resolve_mode_preset(const char* mode_str, double host_ram_gb) {
  const bool low_ram = (host_ram_gb > 0.0 && host_ram_gb < 96.0);
  ModePreset p;

  if (mode_str && std::strcmp(mode_str, "exact_lowmem") == 0) {
    p.mode = RunMode::kExactLowMem;
    p.name = "exact_lowmem";
    p.honesty_label = "exact-lowmem (dense_q6=0, bf16 KV, on-demand 32K)";
    p.lossless_dense = true;
    p.lossless_kv = true;
    p.dense_q6 = 0;
    p.kv_type = "bf16";
    p.mtp_kv_type = "bf16";
    p.kv_initial_tokens = 32768;
    p.kv_max_tokens = 1048576;
    p.kv_pool_cap_tokens = low_ram ? 262144 : 1048576;
    p.prefill_chunk = 4096;
    p.rckpt_max = 4;
    p.parallel = 1;
    return p;
  }

  if (mode_str && std::strcmp(mode_str, "turbo") == 0) {
    p.mode = RunMode::kTurbo;
    p.name = "turbo";
    p.honesty_label = "turbo-non-lossless (dense_q6=1 q6g64, q8 KV, KL-gated)";
    p.lossless_dense = false;
    p.lossless_kv = false;
    p.dense_q6 = 1;
    p.kv_type = "q8";
    p.mtp_kv_type = "q8";
    p.kv_initial_tokens = 65536;
    p.kv_max_tokens = 1048576;
    p.kv_pool_cap_tokens = low_ram ? 262144 : 1048576;
    p.prefill_chunk = 8192;
    p.rckpt_max = low_ram ? 4 : 12;
    p.parallel = 1;
    return p;
  }

  // Default: auto
  p.mode = RunMode::kAuto;
  p.name = "auto";
  p.lossless_dense = true;
  p.dense_q6 = 0;
  if (low_ram) {
    p.honesty_label = "auto-64g (dense_q6=0, q8 KV, on-demand 32K, cap 256K)";
    p.lossless_kv = false;
    p.kv_type = "q8";
    p.mtp_kv_type = "q8";
    p.kv_initial_tokens = 32768;
    p.kv_pool_cap_tokens = 262144;
    p.prefill_chunk = 4096;
    p.rckpt_max = 4;
  } else {
    p.honesty_label = "auto-128g (dense_q6=0, bf16 KV, on-demand 64K, cap 1M)";
    p.lossless_kv = true;
    p.kv_type = "bf16";
    p.mtp_kv_type = "bf16";
    p.kv_initial_tokens = 65536;
    p.kv_pool_cap_tokens = 1048576;
    p.prefill_chunk = 8192;
    p.rckpt_max = 8;
  }
  return p;
}

}  // namespace maxnova
