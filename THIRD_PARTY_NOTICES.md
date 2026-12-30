# Third-Party Notices (`MaxNova v5.0`)

`MaxNova v5.0` is released under the **GNU Affero General Public License v3.0 (AGPL-3.0)** — full license text in [`LICENSE`](./LICENSE).

All upstream open-source projects retain their original copyright notices and licenses. **Model weights, speculative draft weights, and proprietary/redistributable GPU runtime libraries are NOT re-licensed under AGPL-3.0 and remain governed by their respective licenses.**

---

## 1. Upstream Open-Source Engines & Codebases

### 1.1 `Qwenox` (`0.1.9`, Commit `8c07c72`) — Pure AMD Radeon 8060S (`gfx1151`) Fusion Core
- **License**: GNU Affero General Public License v3.0 (`AGPL-3.0`)
- **Upstream Source**: `Qwenox` `0.1.9` (commit `8c07c72`)
- **Modifications in `engines/igpu-hip/`**:
  1. Fixed Qwen4 `H=2048` prefill/decode kernel boundaries (`QWENOX_Q4_HC_V1`, `QWENOX_Q4_HC_FUSE_P8K`, `QWENOX_Q4_D9_EXT`), `QWENOX_Q4_OPROJ_PAD`, `QWENOX_GDN_PIPE2`, and `k_moe_gg` LDS 16-way bank-conflict mitigation (`r5-perf`).
  2. Native GGUF `DFlash2` (`Q8_0`) support with `r6-crucible` S1–S4 (`QWENOX_DF2_WQ4=1` `q4cp` hybrid draft body `521→165 MiB`, `QWENOX_DRAFT_Q2=1` GPU 2-bit `lm_head` coarse screening + Top-16 exact `Q6_K` rescore `243→83 MiB`, `QWENOX_DF2_WIDE_COPY=1` `R=9..16` + `PldCostCtl` `7→11→15` wide copy, and `QWENOX_KV_TYPE=q8v4` asymmetric `K=Q8 / V=NVFP4` KV cache `-20.6%` RAM), plus 5-layer single-launch `draft hipGraph` capture, pinned DMA staging, and `verify_graph_sample_try`.
  3. Dynamic paged Q8/Q8V4 KV cache with 1M (`1,048,576`) context support, 64GB unified-memory progressive `devarena` step-down & automatic memory cap, live `KVDIAG` prefix-mismatch diagnostics, `MAXNOVA_MODE=auto|exact_lowmem|turbo`, and `QWENOX_CVEC*` control vector support.
  4. Native `mmproj` vision tower (`VIMG` + `MROPE`) with per-image content hash cache isolation.

### 1.2 `Basalt` (`jesdga95/basalt`) — CUDA / Heterogeneous Dual-GPU Engine Base
- **Upstream Repository**: <https://github.com/jesdga95/basalt>
- **Copyright**: `Copyright (c) 2026 Jesús Gulfo`
- **License**: `MIT License`
- **Usage in `engines/dualgpu-twin/`**:
  - Dual-GPU `v17` heterogeneous engine (`basalt.exe` + `mte_hip_experts.dll`, ABI `0x00010011`) extends MIT `Basalt` `v0.11.0` with AMD Radeon 8060S cold-expert HIP co-execution, branchless `ue4m3_gpu()`, `twin_v17_scheduler.hpp` dynamic cost scheduler, and `1536 / 1024 MiB` VRAM safety guardrails.
  - Note: `Basalt` `v0.12.0` (`tag 09a63c2`) is also verified open-source under MIT; MaxNova supports optional read-only invocation of a user-installed `Basalt v0.12.0` binary when explicitly requested for `k8v4/k8v5` or video `ENCV`.

### 1.3 `ROCm/hrx-loom-library` — RDNA 3.5 (`gfx1151`) Microarchitecture Research Reference
- **Upstream Repository**: <https://github.com/ROCm/hrx-loom-library> (commit `8966651c`)
- **Copyright**: `Copyright (c) 2026 AMD ROCm™ Software`
- **License**: `MIT License`
- **Usage**: Clean-room reference for GPU-side online Softmax draft confidence early-stop and RDNA 3.5 quantization layout insights.

### 1.4 `jaedync/crucible-strix-halo` — Strix Halo (`gfx1151`) Algorithmic Inspiration (`Apache-2.0`)
- **Upstream Repository**: <https://github.com/jaedync/crucible-strix-halo>
- **License**: `Apache License, Version 2.0` (compatible with `AGPL-3.0`)
- **Usage**: Algorithmic reference inspiring the native C++/HIP implementation of `r6-crucible` S1–S4 in `engines/igpu-hip/` (hybrid Q4 draft body quantization, GPU 2-bit `lm_head` coarse screening + block rescore, wide verification span `R=9..16` with adaptive copy depth, and asymmetric `q8v4` KV cache).

### 1.5 Rust & Frontend Dependencies (`maxnova-rust/Cargo.lock`)
- Built with `Tauri 2` (`MIT`/`Apache-2.0`), `Axum 0.8` (`MIT`), `Tokio` (`MIT`), `Serde` (`MIT`/`Apache-2.0`), `image` (`MIT`/`Apache-2.0`), `sha2` (`MIT`/`Apache-2.0`), `parking_lot` (`MIT`/`Apache-2.0`), `sysinfo` (`MIT`), and other standard crates listed in `maxnova-rust/Cargo.lock`.

---

## 2. Independent Non-AGPL Assets (Weights & GPU Runtime Libraries)

### 2.1 Model & Speculative Draft Weights (NOT distributed in this repository)
- Base models (e.g., `Qwen4-35B-A3B-abliterated-UD-Q4_K_XL`, `Swift-Qwen4-35B-A3B-Heretic.basalt`, PLE tables, `mmproj` vision towers) are **not** included and remain under their respective model licenses.
- `DFlash2` draft head (`RadixArk/Qwen4-35B-A3B-Dflash2` / `loom-fun/Qwen4-35B-A3B-dflash2-GGUF`, paper: Jian Chen et al., *DFlash: Block Diffusion for Flash Speculative Decoding*, arXiv:2602.06036) is governed by **Apache License 2.0** (+ MIT GGUF tensor layout convention).

### 2.2 Redistributable GPU Runtime Libraries (Optional in Portable Release Builds Only)
- **AMD ROCm / TheRock (`10.1.0`, `gfx1151`)** (`amdhip64_7.dll`, `rocblas.dll`, `libhipblaslt.dll`, `origami.dll`, `rocm_kpack.dll` + Tensile tables): `MIT License` / `Apache-2.0`.
- **NVIDIA CUDA `13.0.2` Redistributable Runtime** (`cudart64_13.dll`, `cublas64_13.dll`, `cublasLt64_13.dll`): governed by the *NVIDIA CUDA Toolkit End User License Agreement* (Attachment A — Redistributable Software). *"This software contains source code and/or runtime libraries provided by NVIDIA Corporation."*
