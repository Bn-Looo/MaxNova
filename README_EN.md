<div align="center">

# MaxNova v6.2.0

**Native Hybrid High-Performance Local LLM Inference Engine & Desktop App (`Rust + Tauri 2 + HIP + CUDA`)**

Engineered for **AMD Ryzen AI Max+ (Radeon 8060S / `gfx1151` Unified Memory)** — delivering full-speed **pure iGPU inference (up to 1M context, zero dGPU/CUDA required)** as well as **heterogeneous Dual-GPU co-execution with an external RTX 50-series eGPU**.

> **What's New in v6.2.0**: Unified `18198` API port and 7-page native desktop UI with streamlined dual fastest 1M presets (`Pure iGPU Fast 1M` & `Dual-GPU Fast 1M`); native Windows Media Foundation video decode & C++ SAPI 5.4 COM audio pipeline; resumable HTTP Range 206 model downloader; transactional updater/rollback framework; isolated client bridge sync & backup/restore (WorkBuddy, DSH, Alma, Claude Code, etc.); verified 1M needle retrieval (`3/3` on `992,315` tokens at `2,154.74 tok/s` prefill; `3,251.11 tok/s` on real 52K prompt), `+43.8%–+48.3%` 4K prefill speedup on RTX 5070 Ti + 8060S Dual-GPU `.basalt` while preserving MTP/DFlash2 speculative decoding, and Dual-GGUF Wire3 `12/12` full-vocab `KL <= 4.30e-4`.

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](./LICENSE)
[![Rust](https://img.shields.io/badge/Core-Rust%20%2B%20Tauri%202%20%2B%20Axum-orange.svg)](#architecture)
[![AMD HIP](https://img.shields.io/badge/iGPU-AMD%208060S%20(gfx1151)-red.svg)](#1-pure-igpu-benchmark-maxnova-v50-vs-stock-qwenox-019)
[![Dual GPU](https://img.shields.io/badge/Dual--GPU-RTX%205070%20Ti%20%2B%208060S-brightgreen.svg)](#2-egpu--igpu-dual-gpu-benchmark-maxnova-v50-v17-vs-stock-basalt-v0120)

[简体中文](./README.md) | **English**

</div>

---

## ✨ Highlights

Released under **GNU AGPL-3.0**, MaxNova v5.0 fuses and optimizes core GPU engines from **Qwenox** (`AGPL-3.0`, AMD `gfx1151` HIP backend) and **Basalt** ([jesdga95/basalt](https://github.com/jesdga95/basalt), `MIT`, CUDA/NVFP4 backend) under a completely rewritten **Rust + Tauri 2 + Axum 0.8 + Tokio** native desktop & server stack — **zero Python and zero C#/.NET runtime dependencies**:

- **Pure iGPU Full Speed (AMD Radeon 8060S, 64GB & 128GB UMA, No dGPU Needed)**:
  - `r6-crucible` HIP optimizations: **S1** hybrid `q4cp` DFlash2 draft body (`521→165 MiB`), **S2** GPU 2-bit `lm_head` coarse screening + Top-16 exact `Q6_K` rescore (`243→83 MiB`), **S3** wide verification span `R=9..16` with cost-gated `PldCostCtl` (`7→11→15` adaptive copy), **S4** asymmetric hybrid KV cache `q8v4` (`-20.6%` KV RAM), plus 64GB progressive `devarena` step-down & automatic memory capping (zero `.mtecache` requirement, native multi-shard GGUF support without MTP), verified up to **1,000,000 tokens (1M) with `3/3` needle accuracy in `55.53 GiB` RAM**.
- **Heterogeneous Dual-GPU Co-Execution (RTX 5070 Ti eGPU + AMD 8060S)**:
  - Dual-GPU `v17` engine (`basalt.exe` + `mte_hip_experts.dll`, ABI `0x00010011`) offloads cold MoE experts to AMD 8060S with dynamic cost scheduling and strict `1536 / 1024 MiB` VRAM safety guardrails, outperforming stock `Basalt v0.12.0` across 8K (`60/60 exact`) and 16K prefill & decode.
- **Zero-Python Native Desktop & Full API Compatibility**:
  - Single `16 MB` Rust executable (`46.8 MB` idle WorkingSet, `-57.5%` private RAM vs legacy C#+Python build), native byte-level BPE tokenizer reading GGUF/`.basalt` directly, zero-PIL vision encoder (`VIMG` + SHA-256 cache isolation), OpenAI `/v1/chat/completions` & `/v1/responses`, Anthropic `/v1/messages` & `/v1/messages/count_tokens`, `<think>` loop protection (**ThinkGuard**), Control Vectors (**CVEC**), multi-slot concurrency (`PARALLEL=1..4`), and Windows Job zero-leak process teardown.

---

## 📊 Fair Benchmarks

> **Methodology & Transparency**:
> 1. Every comparison runs on the exact same machine, thermal envelope, **identical model weights**, and identical token budgets — no smaller models, no truncated prompts, no hidden quantization downgrades.
> 2. **"Original Precision (`exact_lowmem`)"**: Preserves the original GGUF weight precision without secondary lossy dense re-quantization (`dense_q6=0`, keeping `q8g32`/BF16 dense layers and original `Q4_K`/`Q5_K`/`Q6_K` MoE experts — it is NOT a full BF16 model). Under matched `bf16` KV, MaxNova v5's custom kernels verify **`KLD = 0.00000` (`same_top = 100.000%`, `NaN/Inf = 0`)**. Users can optionally enable `turbo` mode (`dense_q6=1`) in UI settings.
> 3. Any metric where MaxNova trails is reported honestly without cherry-picking.

### 1. Pure iGPU Benchmark: MaxNova v5.0 vs Stock Qwenox 0.1.9

- **Hardware**: AMD Ryzen AI Max+ 395 · AMD Radeon 8060S (`gfx1151`, 128 GiB UMA) · Windows 11 · Adrenalin 26.12.1 · **Pure iGPU (zero NVIDIA / CUDA usage)**
- **Model**: `Qwen4-35B-A3B-abliterated-UD-Q4_K_XL` (`.gguf`) + `engram-BF16` PLE + `Qwen4-35B-A3B-DFlash2-Q8_0.gguf` (Apache-2.0)

| Benchmark | Stock Qwenox 0.1.9 | MaxNova v5.0 (`r6-crucible` + Rust) | Delta | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **1M Context Cold Boot** | 28.63 s | **14.80–15.98 s** (`exact`) | **44%–48% faster** | Live measured |
| **1M Memory Footprint** | 58.75 GiB idle (76–78 GiB peak) | **39.53–44.15 GiB** idle<br>**55.53 GiB** at 1M active (`q8v4` KV `-20.6%`) | **-14.6 to -22+ GiB** | S1+S2 save another `516 MiB` draft/vocab RAM; S4 `q8v4` 128K KV `1.331→1.057 GiB` |
| **4K Cold Prefill** (`dense_q6=0`) | ~3,011 tok/s | **3,123.7–3,183.0 tok/s** | **+3.7% to +5.7%** | Matched A-B-B-A |
| **16K / 22K / 90K Cold Prefill** | 3,335 / 3,277 / 3,161 tok/s | **3,346.1 / 3,298.2 / 3,162.8 tok/s** | **+0.1% to +0.7%** | `turbo` mode parity/edge; S4 `q8v4` 43K prefill `+6.98%` |
| **512K 3-Needle Live Retrieval** | — | **2,664.99 tok/s** pp · **73.84 tok/s** tg | **3/3 exact** | `512,000 tokens`, 55.53 GiB |
| **768K 3-Needle Live Retrieval** | — | **2,451.20 tok/s** pp · **76.27 tok/s** tg | **3/3 exact** | `768,000 tokens`, 55.54 GiB |
| **1M 3-Needle Live Retrieval** | — | **2,379.86 tok/s** pp · **56.97 tok/s** tg | **3/3 exact** | `1,000,000 tokens` (7 min), 54.7 GiB RAM still free |
| **Pure New Code Decode** (`temp=0`) | ~85.8 tok/s | **131.7+ tok/s** (`r6-crucible` **`+19.18%`** over `r5`) | **Substantial lead** | `DFlash2 q4cp + Q2 screen + hipGraph`, lossless target verify |
| **12K Pelican SVG Generation** | ~91.1 tok/s | **115.7+ tok/s** | **+27.0%+** | Full budget, lossless verify |
| **Structured Rewrite Decode** | ~83.3 tok/s | **152.2+ tok/s** | **+82.7%+** | Lossless verify + `PldCostCtl` wide copy (`7→11→15`) |
| **Sequential Counting Decode** | ~110.2 tok/s | **168.3+ tok/s** | **+52.7%+** | Lossless verify |
| **Short Chinese Stochastic** (`temp=0.7`) | 52.14 tok/s | **62.10 tok/s** (auto `drafter=4`) | **+19.1%** | Matched A-B-B-A |
| **Chinese `<think>` Greedy** (`temp=0.0`) | 67.26 tok/s | **74.30 tok/s** (pinned `drafter=2`) | **+10.5%** | Matched A-B-B-A (`+10.81%` over `r5`) |
| **Chinese `<think>` Stochastic** (`temp=0.7`) | 91.39 tok/s | **92.45 tok/s** (`r6` S1+S2+S3) | **+1.2% (now ahead)** | `+9.67%` over `r5` (`84.30`), closing the final gap vs Qwenox |
| **S4 Asymmetric `q8v4` KV (128K / 43K 3-Needle)** | `q8` `1.331 GiB` / `72.50` tg | **`1.057 GiB` KV · `2,937.99` pp · `93.58` tg** | **KV `-20.6%` · tg `+29.08%`** | `3/3` needle pass, enabled in `auto`/`turbo` |
| **Numerical Quality Gate** (`bf16` KV) | Reference | **`KLD = 0.00000`, `same_top = 100%`** | **Zero drift** | `NaN = 0`, `Inf = 0` |
| **High-Res Vision OCR** (`896×640`) | Supported | **3/3 exact + 100% swap isolation** | **Zero-Python VIMG** | Native Rust preprocessing |

---

### 2. eGPU + iGPU Dual-GPU Benchmark: MaxNova v5.0 (`v17`) vs Stock Basalt v0.12.0

- **Hardware**: External **NVIDIA GeForce RTX 5070 Ti Laptop GPU (12 GiB)** + **AMD Radeon 8060S (128 GiB UMA)**
- **Model & Flags**: `Swift-Qwen4-35B-A3B-Heretic.basalt` (NVFP4) · `basalt-bench --seed 42 --vram-reserve-mib 1536`

| Benchmark | Stock Basalt v0.12.0 | MaxNova v5.0 Dual-GPU `v17` | Delta | Notes & Safety Guardrail |
| :--- | :---: | :---: | :---: | :--- |
| **8K Deterministic Quality Gate** | 60/60 ref | **60/60 exact (bit-for-bit token match)** | **Exact** | `abi=0x00010011`, `gpu_calls=40`, `cpu_fallbacks=0` |
| **8K Cold Prefill** | 2,343.7 tok/s | **2,503.9 tok/s** | **+6.8%** | Min free VRAM `1,536 MiB` |
| **16K Engine Prefill** (`pp16384`) | 3,820 tok/s | **4,342 tok/s** | **+13.7%** | Min free VRAM `1,593 MiB` |
| **16K Wall-Clock Prefill** (`pp16384`) | 3,108 tok/s | **4,187 tok/s** | **+34.7%** | End-to-end wall-clock throughput |
| **16K Conversation Decode** (`tg conv`) | 194.9 tok/s | **197.2 tok/s** | **+1.2%** | Sustained win |
| **16K Structured Code Decode** (`tg struct`) | 411.0 tok/s | **413.1 tok/s** (`91.5%` accept) | **+0.5%** | Sustained win |
| **16K Prose Decode** (`tg prose`) | 141.0 tok/s | **146.9 tok/s** | **+4.2%** | Sustained win |

---

## 🏗️ Architecture

```text
MaxNova v5.0 (Rust + Tauri 2 + C++ + HIP + CUDA)
├── maxnova-rust/                  # Zero-Python native control plane & desktop app
│   └── crates/
│       ├── maxnova-desktop/       # Tauri 2 + WebView2 shell (~47 MB idle, dark titlebar, system tray)
│       ├── maxnova-server/        # Axum 0.8 + Tokio loopback API (127.0.0.1, OpenAI + Anthropic + SSE)
│       ├── maxnova-core/          # Engine manager, Win32 JobGuard, adaptive drafter router, telemetry, VRAM guards
│       ├── maxnova-tok/           # Native GGUF/.basalt byte-level BPE tokenizer, ChatML, tools & <think> parser
│       └── maxnova-vision/        # Zero-PIL image decoder, Qwen-VL VIMG patchifier & SHA-256 vision cache
├── web/                           # Unified desktop web UI (live telemetry, prefill progress, CVEC, multi-format)
├── engines/
│   ├── igpu-hip/                  # Pure AMD 8060S (gfx1151) r5-perf engine full C++/HIP source (AGPL-3.0)
│   └── dualgpu-twin/              # RTX 50-series + AMD 8060S dual-GPU v17 co-execution source & tests (MIT)
├── LICENSE                        # GNU AGPL-3.0 full text
└── THIRD_PARTY_NOTICES.md         # Full upstream attributions, commits & non-AGPL boundary notices
```

---

## 🚀 Quick Start (Windows Portable Build)

Download `MaxNova-v5.0.0-win-x64-portable.zip` from [Releases](https://github.com/Bn-Looo/MaxNova/releases) (**model weights are NOT included**):

1. Extract to any local folder.
2. Point MaxNova to your local `.gguf`, `.basalt`, or `.hgn` model weights (optionally place `DFlash2-Q8_0.gguf` and `mmproj-BF16.gguf` alongside for speculative decoding and vision).
3. Launch **`MaxNova-Rust-启动.cmd`** (or run `mte-hip-engine\MaxNova-Rust.exe`).
4. Local loopback API runs strictly on **`http://127.0.0.1:18098`**:
   - `POST /v1/chat/completions` · `POST /v1/responses`
   - `POST /v1/messages` · `POST /v1/messages/count_tokens`

---

## 🛠️ Building from Source

### 1. Rust Native Desktop & Server (`MaxNova-Rust.exe`)
Requirements: Windows 10/11 x64 · Rust `1.85+` (MSVC) · WebView2 Runtime.
```powershell
cd maxnova-rust
cargo test --workspace
cargo build --release -p maxnova-desktop
# Output: maxnova-rust\target\release\MaxNova-Rust.exe
```

### 2. Pure AMD 8060S HIP Engine (`maxnova-igpu-engine.exe`)
Requirements: AMD ROCm / TheRock (`gfx1151`, `hipcc`) + Visual Studio 2022 MSVC.
```bash
cd engines/igpu-hip
bash build_r5.sh
```

### 3. Dual-GPU `v17` HIP Co-Execution DLL (`mte_hip_experts.dll`)
```powershell
cd engines/dualgpu-twin/src/hip
.\build_v17_dll.cmd
```

---

## 📜 License & Acknowledgments

- Licensed under the **[GNU Affero General Public License v3.0 (AGPL-3.0)](./LICENSE)** — identical to upstream Qwenox.
- Full upstream attributions, commit IDs, modification logs, and non-AGPL license boundaries are documented in [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md).
- **Important**: No model weights or speculative draft weights are included in this repository or its releases. Third-party model weights and GPU redistributable runtime libraries remain under their respective licenses.
