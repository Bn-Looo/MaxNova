# Third-Party Notices (`MaxNova v6.2.0`)

`MaxNova v6.2.0` is released under the **GNU Affero General Public License v3.0 (AGPL-3.0)** — full license text in [`LICENSE`](./LICENSE).

All upstream open-source projects retain their original copyright notices and licenses. **Model weights, speculative draft weights, and proprietary/redistributable GPU runtime libraries are NOT re-licensed under AGPL-3.0 and remain governed by their respective licenses.**

---

## 1. Upstream Open-Source Engines & Codebases

### 1.1 `Qwenox` (`0.1.9`, Commit `8c07c72`) — Pure AMD Radeon 8060S (`gfx1151`) Fusion Core
- **License**: GNU Affero General Public License v3.0 (`AGPL-3.0`)
- **Upstream Source**: `Qwenox` `0.1.9` (commit `8c07c72`)
- **AGPL-3.0 Corresponding Source Offer**: In accordance with Sections 6 and 13 of AGPL-3.0, the complete Corresponding Source for `MaxNova v6.2.0` (including all modifications derived from `Qwenox` `8c07c72` under `engines/igpu-hip/` and `maxnova-rust/`, build scripts, and exact version/commit references) is maintained in the project source repository and accompanies source releases. Model weights, draft weights, and proprietary/redistributable GPU runtime libraries are excluded as separate non-AGPL assets.
- **Modifications in `engines/igpu-hip/`**:
  1. Fixed Qwen4 `H=2048` prefill/decode kernel boundaries (`QWENOX_Q4_HC_V1`, `QWENOX_Q4_HC_FUSE_P8K`, `QWENOX_Q4_D9_EXT`), `QWENOX_Q4_OPROJ_PAD`, `QWENOX_GDN_PIPE2`, and `k_moe_gg` LDS 16-way bank-conflict mitigation (`r5-perf`).
  2. Native GGUF `DFlash2` (`Q8_0`) support with `r6-crucible` S1–S4 (`QWENOX_DF2_WQ4=1` `q4cp` hybrid draft body `521→165 MiB`, `QWENOX_DRAFT_Q2=1` GPU 2-bit `lm_head` coarse screening + Top-16 exact `Q6_K` rescore `243→83 MiB`, `QWENOX_DF2_WIDE_COPY=1` `R=9..16` + `PldCostCtl` `7→11→15` wide copy, and `QWENOX_KV_TYPE=q8v4` asymmetric `K=Q8 / V=NVFP4` KV cache `-20.6%` RAM), plus 5-layer single-launch `draft hipGraph` capture, pinned DMA staging, and `verify_graph_sample_try`.
  3. Dynamic paged Q8/Q8V4 KV cache with 1M (`1,048,576`) context support, 64GB unified-memory progressive `devarena` step-down & automatic memory cap, live `KVDIAG` prefix-mismatch diagnostics, `MAXNOVA_MODE=auto|exact_lowmem|turbo`, and `QWENOX_CVEC*` control vector support.
  4. Native `mmproj` vision tower (`VIMG` + `MROPE`) with per-image content hash cache isolation.
  5. Rust gateway adaptation of `Qwenox` `8c07c72` `src/api/toolparse.cpp` schema-aware XML parameter coercion & Python literal handling (`maxnova-rust/crates/maxnova-server/src/gateway_contract.rs`).
  6. Official Qwen4 `chat_template.jinja` protocol alignment in `maxnova-rust/crates/maxnova-tok/src/template.rs`.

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
- **License Notice**: [`licenses/Crucible-Apache-2.0-NOTICE.txt`](licenses/Crucible-Apache-2.0-NOTICE.txt) *(includes full verbatim Apache License 2.0 text)*
- **Usage**: Algorithmic reference inspiring the native C++/HIP implementation of `r6-crucible` S1–S4 in `engines/igpu-hip/` (hybrid Q4 draft body quantization, GPU 2-bit `lm_head` coarse screening + block rescore, wide verification span `R=9..16` with adaptive copy depth, and asymmetric `q8v4` KV cache).

### 1.5 Rust & Frontend Dependencies (`maxnova-rust/Cargo.lock`)
- Built with `Tauri 2` (`MIT`/`Apache-2.0`), `Axum 0.8` (`MIT`), `Tokio` (`MIT`), `Serde` (`MIT`/`Apache-2.0`), `image` (`MIT`/`Apache-2.0`), `sha2` (`MIT`/`Apache-2.0`), `parking_lot` (`MIT`/`Apache-2.0`), `sysinfo` (`MIT`), and other standard crates listed in `maxnova-rust/Cargo.lock`.

---

## 2. Independent Non-AGPL Assets (Weights & GPU Runtime Libraries)

### 2.1 Model & Speculative Draft Weights (NOT distributed in this repository)
- Base models (e.g., `Qwen4-35B-A3B-abliterated-UD-Q4_K_XL`, `Swift-Qwen4-35B-A3B-Heretic.basalt`, PLE tables, `mmproj` vision towers) are **not** included and remain under their respective model licenses.
- `DFlash2` draft head (`RadixArk/Qwen4-35B-A3B-Dflash2` / `loom-fun/Qwen4-35B-A3B-dflash2-GGUF`, paper: Jian Chen et al., *DFlash: Block Diffusion for Flash Speculative Decoding*, arXiv:2602.06036) is governed by **Apache License 2.0** (+ MIT GGUF tensor layout convention).

### 2.2 Redistributable GPU Runtime Libraries (Optional in Release Builds Only)
- **AMD ROCm / TheRock (`10.1.0`, `gfx1151`)** (`amdhip64_7.dll`, `amd_comgr.dll`, `rocblas.dll`, `libhipblaslt.dll`, `origami.dll`, `rocm_kpack.dll` + Tensile tables): `MIT License` / `Apache-2.0` / `NCSA`. Notice: [`licenses/ROCm-TheRock-MIT-Apache2-NOTICE.txt`](licenses/ROCm-TheRock-MIT-Apache2-NOTICE.txt).
- **NVIDIA CUDA `13.0.2` Redistributable Runtime** (`cudart64_13.dll`, `cublas64_13.dll`, `cublasLt64_13.dll`): governed by the *NVIDIA CUDA Toolkit End User License Agreement* (Attachment A — Redistributable Software). *"This software contains source code and/or runtime libraries provided by NVIDIA Corporation."* Notice: [`licenses/NVIDIA-CUDA13-Runtime-Attachment-A-NOTICE.txt`](licenses/NVIDIA-CUDA13-Runtime-Attachment-A-NOTICE.txt).

## 3. v6.0 Alpha candidate additions and verification status

- The source-only v6 candidate remains AGPL-3.0; no public distribution is authorized by this development handoff. The local v5 stable binaries and user model/configuration data are not part of this candidate.
- Basalt v0.11.0 MIT text is reproduced in [licenses/Basalt-v0.11.0-MIT.txt](licenses/Basalt-v0.11.0-MIT.txt), verified at upstream commit 14a54d72362ff3c92d15acc19fd3054cf20bc3b6. Scope: existing Basalt-derived source and v6 safety changes; not model weights or GPU runtime.
- miniz 2.2.0 verified upstream commit cb97387d20909c0a4728972fd0f19bfacd083c42; [licenses/miniz-2.2.0-LICENSE.txt](licenses/miniz-2.2.0-LICENSE.txt) and separate vendored-source notices/SHA inventory are retained unchanged for distribution audit.
- EXL3 CPU inspector and tile/math reference: see [engines/igpu-hip/src/exl3/SOURCE-NOTICE.md](engines/igpu-hip/src/exl3/SOURCE-NOTICE.md). The upstream Apache-2.0 reference is pinned by the lane's cross-check; the candidate is not certified for full model inference.
- Rust gateway uses the already pinned `subtle` constant-time comparison dependency; consult Cargo.lock and crate notices before producing release binaries. All other runtime redistribution terms, Windows bundle contents, and upstream source-offer compliance require an independent pre-release review.

- subtle 2.6.1 (BSD-3-Clause): exact crate LICENSE [licenses/subtle-2.6.1-BSD-3-Clause.txt](licenses/subtle-2.6.1-BSD-3-Clause.txt), lockfile pinned.

- WebView2Loader.dll, SDK 1.0.3800.47: candidate x64 binary SHA256 `86545b66cdb0603bc26b626fb9ad610cb6e71f28d468f5ea66df23b03dda96d5` matches the official Microsoft NuGet SDK entry byte-for-byte. Publisher [SDK license](licenses/WebView2-SDK-1.0.3800.47-LICENSE.txt), SHA256 `0af8f1b807512aae39c2ac1aa4d0cae65cabecb6fd554b8439a5162a0d6eca55`, must accompany redistribution. [Official package](https://www.nuget.org/packages/Microsoft.Web.WebView2/1.0.3800.47/License). This is separate from the WebView2 Evergreen runtime, which is not bundled, and does not assert Authenticode verification.

- Qwen3.8 HF metadata/tokenizer lab: one necessary pinned native NFC dependency [unicode-normalization-alignments 0.1.12](https://crates.io/crates/unicode-normalization-alignments/0.1.12) (MIT OR Apache-2.0, existing smallvec); [COPYRIGHT](licenses/unicode-normalization-alignments-0.1.12-COPYRIGHT.txt), [MIT](licenses/unicode-normalization-alignments-0.1.12-MIT.txt), [Apache-2.0](licenses/unicode-normalization-alignments-0.1.12-APACHE.txt), all from the exact crate. Qwen publisher [LICENSE](licenses/Qwen3.8-27B-publisher-LICENSE.txt) covers the pinned template prompt literals and metadata evidence; no model weights or full tokenizer JSON shipped. [Boundary and oracle evidence](engines/dualgpu-twin/docs/qwen38-tokenizer-adapter.md). The external Python HF/Jinja test oracle is development-only; the native product does not call it.


---

## 4. MaxNova v6.1.0 Verified Additions & Offline Crate Inventory

### 4.1 `Strata` (`v0.2.47`) — Heterogeneous Scheduling & Verification Reference
- **Upstream Repository**: <https://github.com/Niko1221/Strata> (tag `v0.2.47`)
- **License**: `MIT License` (compatible with `AGPL-3.0`)
- **License Notice**: [`licenses/Strata-v0.2.47-MIT-NOTICE.txt`](licenses/Strata-v0.2.47-MIT-NOTICE.txt)
- **Verified Reference Files (`MaxNova-64-Research/sources.csv`)**: `README.md` (`b01b9d56...`), `engine/src/core/expert_cache.cpp` (`ce146502...`), `engine/include/strata/hy4flash_gguf/wide_verify_w32.hpp` (`b2b1805c...`), `engine/include/strata/hy4flash_gguf/session_3tier.hpp` (`4f7b61e0...`), `engine/src/kernels/cuda/qsa_select.cu` (`ddd1c863...`), `engine/include/strata/program/batch_window_planner.hpp` (`b0380c37...`), `terminal/strata_control/winproc.py` (`8968d8da...`).

### 4.2 `llama.cpp` (`ggml-org/llama.cpp`) — Quantization, GDN & GGUF Reference
- **Upstream Repository**: <https://github.com/ggml-org/llama.cpp> (commit `627e27c65c9c6aa9f737683cecba7d93dff4b99b`)
- **License**: `MIT License` (`LICENSE` SHA-256 `94f29bbed6a22c35b992c5c6ebf0e7c92f...`)
- **License Notice**: [`licenses/llama.cpp-MIT-NOTICE.txt`](licenses/llama.cpp-MIT-NOTICE.txt)
- **Verified Reference Files**: `ggml/src/ggml-cuda/gated_delta_net.cu` (`76bdb6c0...`), `ggml/src/ggml-cuda/mmq.cuh` (`e9718a7b...`), `ggml/src/ggml-cuda/mmvq.cu` (`f091f1a1...`), `common/speculative.cpp` (`25fe8dfb...`), `src/llama-memory-recurrent.cpp` (`039615b2...`).

### 4.3 `llguidance` — Structured JSON / Grammar Constraint Decoding Reference (Not Linked)
- **License**: `MIT License` (compatible with `AGPL-3.0`).
- **Status in `MaxNova v6.2.0`**: Referenced solely as an algorithmic design citation; confirmed **not** present in `maxnova-rust/Cargo.lock` and not linked into release binaries.

### 4.4 `jaacMusic/gufo-win` — Windows TheRock ROCm (`gfx1151`) Porting Reference
- **Upstream Repository**: <https://github.com/jaacMusic/gufo-win> (`HEAD`), **License**: `MIT License`
- **Verified Reference Files**: `README.md` (`25eee468...`), `docs/WINDOWS.md` (`80eb8756...`).

### 4.5 Research & Systems References (Non-Copied / Algorithmic Citations)
- **`FlashInfer`** (`arXiv:2501.01005`), **`SGLang`** (`arXiv:2312.07104`, commit `6d1222c9457ee3bd0f8b8bcb7fa3515f3337bb68`), **`vLLM`** (commit `26546a74cb5b85f8fc1a685f957d7b15ffe044d5`), **`FlashQLA`** (`arXiv:2611.32039`), **`SonicMoE`** (`arXiv:2512.14080`).

### 4.6 Offline `Cargo.lock` License Inventory (`maxnova-rust/Cargo.lock`)
- **Tool**: `qa/v6/rust_license_inventory.py`
- **Lockfile SHA-256**: `b23b3e2d28e7e0d9cfab5a045589e1ae4e3ff7d1f272882c180e22ea1da1421a`
- **Evidence**: `swarm-v61/reports/cargo-lock-license-inventory-v61.zip`
- **Counts**: **440 packages** (`verified_archive_and_manifest`: 400, `verified_manifest_no_license_document`: 35, `workspace_member`: 5).
- **AGPL-3.0 Compatibility**: **0 incompatible crates** (`r-efi 5.3.0/7.2.0` are tri-licensed `MIT OR Apache-2.0 OR LGPL-2.1-or-later`, compatible via MIT/Apache-2.0).
- All model weights, draft weights, and proprietary/redistributable GPU runtimes remain under their separate licenses.
