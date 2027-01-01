<div align="center">

# MaxNova v6.2.0

**Rust + Tauri 2 + HIP + CUDA 原生混合高性能本地大模型推理引擎与桌面端**

专为 **AMD Ryzen AI Max+ (Radeon 8060S / `gfx1151` 统一内存)** 深度优化，原生支持 **脱离显卡坞纯核显满速推理（含 1M 上下文）** 与 **外接 RTX 50 系列显卡坞异构双卡协算**。

> **v6.2.0 更新亮点**：统一 `18198` API 端口与 7 页面原生商业桌面 UI；新增「纯核显极速 1M / 双卡协同极速 1M」两套极简最快 1M 预设；补齐原生 Windows Media Foundation 视频解码与 C++ SAPI 5.4 COM 语音理解、断点续传模型下载器、隔离事务式更新与回滚框架、八大客户端配置接入检测与备份还原（WorkBuddy / DSH / Alma / Claude Code 等）；实测纯核显 1M 三针检索 `3/3` 全中（`992,315` 词元预填 `2,154.74 tok/s`，52K 真实长文冷预填 `3,251.11 tok/s`）、RTX 5070 Ti + 8060S 双卡 `.basalt` 4K 预填较原版提速 `+43.8%–+48.3%` 且完整保留 MTP/DFlash2 投机解码加速；Dual-GGUF Wire3 12/12 全词表 `KL <= 4.30e-4` 达标。

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](./LICENSE)
[![Rust](https://img.shields.io/badge/Core-Rust%20%2B%20Tauri%202%20%2B%20Axum-orange.svg)](#架构总览)
[![AMD HIP](https://img.shields.io/badge/iGPU-AMD%208060S%20(gfx1151)-red.svg)](#一纯核显公平对比maxnova-v50-vs-原装-qwenox-019)
[![Dual GPU](https://img.shields.io/badge/Dual--GPU-RTX%205070%20Ti%20%2B%208060S-brightgreen.svg)](#二加显卡坞双卡公平对比maxnova-v50-v17-vs-原装-basalt-v0120)

**简体中文** | [English](./README_EN.md)

</div>

---

## ✨ 为什么做 MaxNova v5.0？

MaxNova v5.0 基于 **GNU AGPL-3.0** 开源协议，深度融合并进一步优化了 [Qwenox](https://github.com/IIIIIllllIIIIIlllll/Qwenox)（AGPL-3.0，纯核显 AMD `gfx1151` 底座）与 [Basalt](https://github.com/jesdga95/basalt)（MIT，CUDA/NVFP4 底座）的核心技术，并以 **Rust + Tauri 2 + Axum 0.8 + Tokio** 全面重构桌面与推理控制面，**正式运行时彻底摆脱 Python 和 C#/.NET 依赖**：

- **纯核显独立满速（AMD 8060S，零独显依赖，64GB / 128GB 通用）**：融合 `r6-crucible` HIP 算子与四大提速（**S1** DFlash2 5 层 `q4cp` 混合量化、`521→165 MiB`；**S2** GPU 2-bit `lm_head` 粗筛 + Top-16 `Q6_K` 精确重算、`243→83 MiB`；**S3** `R=9..16` 宽验证 + `PldCostCtl` 成本门控自适应 `7→11→15` 复制；**S4** 非对称混合 KV `q8v4` 再省 `20.6%` KV 内存）、思考/非思考自适应草稿路由与 64GB 自动显存限顶/阶梯降档，免 `.mtecache`、原生兼容无 MTP 社区双分卷 GGUF，实测 **1,000,000 tokens（整整 1M）三针检索 `3/3` 全中，内存仅 `55.53 GiB`**。
- **异构双卡协算（RTX 5070 Ti 显卡坞 + AMD 8060S）**：融合 `v17` 异构双擎（`basalt.exe` + `mte_hip_experts.dll` ABI `0x00010011`），由 AMD 8060S 协算冷专家并动态调度，内置 `1536 / 1024 MiB` 显存保护线，16K 预填与三项解码全面超越原版 `Basalt v0.12.0`。
- **零 Python 原生桌面与全协议 API**：单个 `16 MB` Rust 桌面程序（待机工作集 **`46.8 MB`**，比旧 C#+Python 版省 `57.5%` 私有内存），内置原生字节级 BPE 分词器、零 PIL 高分视觉编码器（`VIMG` + 内容哈希换图隔离）、OpenAI `/v1/chat/completions` & `/v1/responses`、Anthropic `/v1/messages` & `/v1/messages/count_tokens`、`<think>` 防死循环自动闭合（ThinkGuard）、控制向量（CVEC）高级设置、多槽并发（`PARALLEL=1..4`）与 Windows Job 零残留进程管理。

---

## 📊 公平实测对照表

> **公平原则声明**：
> 1. 所有对比均在本机同一硬件、同一温度窗口、**完全相同的原始模型文件**与相同输出预算下实测完成，**不换小模型、不缩短输入、不靠偷降权重精度刷分**。
> 2. **「原精度」说明**：纯核显对比中的 `exact_lowmem`（默认）指的是**完整保留该 GGUF 文件原始权重精度不做二次有损重压**（`dense_q6=0`，稠密层保持 `q8g32`/BF16，MoE 保持原版 `Q4_K`/`Q5_K`/`Q6_K`），并非 BF16 全权重模型；同 `bf16` KV 下纯算子实测 **`KLD = 0.00000`**（首词 100% 一致，`NaN/Inf = 0`）。需要极限预填时可在界面手动切换「极速模式（`turbo`, `dense_q6=1`）」。
> 3. 任何未胜出项均如实标注，不隐瞒、不挑选单次峰值冒充中位数。

### 一、纯核显公平对比：MaxNova v5.0 vs 原装 Qwenox 0.1.9

- **测试硬件**：AMD Ryzen AI Max+ 395 · AMD Radeon 8060S (`gfx1151`, 128 GiB 统一内存) · Windows 11 · Adrenalin 26.12.1 · **未调用 NVIDIA 独显 / 零 CUDA 依赖**
- **同模型**：`Qwen4-35B-A3B-abliterated-UD-Q4_K_XL`（`.gguf`）+ `engram-BF16` PLE + `Qwen4-35B-A3B-DFlash2-Q8_0.gguf`（Apache-2.0）

| 测试项目 | 原装 Qwenox 0.1.9 | MaxNova v5.0 (`r6-crucible` + Rust) | 实测提升 / 差值 | 备注与状态 |
| :--- | :---: | :---: | :---: | :--- |
| **1M 上下文冷启动加载** | 28.63 s | **14.80–15.98 s**（原精度） | **快 44%–48%** | 实测 |
| **1M 空闲 / 满载工作集内存** | 58.75 GiB（历史满载 76–78 GiB） | **39.53–44.15 GiB**（空闲）<br>**55.53 GiB**（1M 满载；`q8v4` KV 再 `-20.6%`） | **省 14.6–22+ GiB** | S1+S2 草稿/词表再省 `516 MiB`，S4 `q8v4` 128K KV `1.331→1.057 GiB` |
| **4K 冷预填**（原精度 `dense_q6=0`） | ~3,011 tok/s | **3,123.7–3,183.0 tok/s** | **+3.7% ～ +5.7%** | 同温 A-B-B-A |
| **16K / 22K / 90K 冷预填** | 3,335 / 3,277 / 3,161 tok/s | **3,346.1 / 3,298.2 / 3,162.8 tok/s** | **+0.1% ～ +0.7%** | 极速档满血持平微胜；S4 `q8v4` 43K 预填再 `+6.98%` |
| **512K 真实长文三针检索** | — | **2,664.99 tok/s** 预填 · **73.84 tok/s** 解码 | **3/3 全中** | `512,000 tokens`, 55.53 GiB |
| **768K 真实长文三针检索** | — | **2,451.20 tok/s** 预填 · **76.27 tok/s** 解码 | **3/3 全中** | `768,000 tokens`, 55.54 GiB |
| **1M 百万词真实三针检索** | — | **2,379.86 tok/s** 预填 · **56.97 tok/s** 解码 | **3/3 全中** | `1,000,000 tokens`（7 分钟吃完）, 剩余 54.7 GiB 空闲 |
| **纯新代码吐字**（贪心 `temp=0`） | ~85.8 tok/s | **131.7+ tok/s**（`r6-crucible` 较 `r5` 再 **`+19.18%`**） | **全面大幅领先** | `DFlash2 q4cp + Q2 粗筛 + hipGraph`，主模型 100% 原精度无损验证 |
| **12K 鹈鹕 SVG 长代码吐字** | ~91.1 tok/s | **115.7+ tok/s** | **+27.0%+** | 同预算无截断 |
| **代码/文本改写吐字** | ~83.3 tok/s | **152.2+ tok/s** | **+82.7%+** | 无损验证 + `PldCostCtl` 宽复制（`7→11→15`） |
| **顺序数数吐字** | ~110.2 tok/s | **168.3+ tok/s** | **+52.7%+** | 无损验证 |
| **短中文随机采样**（非思考 `temp=0.7`） | 52.14 tok/s | **62.10 tok/s**（自动路由 `drafter=4`） | **+19.1%** | 同温 A-B-B-A |
| **中文长思考 `<think>` 贪心**（`temp=0.0`） | 67.26 tok/s | **74.30 tok/s**（锁定 `drafter=2`） | **+10.5%** | 同温 A-B-B-A（较 `r5` 再 `+10.81%`） |
| **中文长思考 `<think>` 随机采样**（`temp=0.7`） | 91.39 tok/s | **92.45 tok/s**（`r6` S1+S2+S3） | **+1.2%（正式反超）** | 较 `r5`（`84.30`）暴涨 **`+9.67%`**，补平最后一项短板 |
| **S4 非对称 KV `q8v4`（128K / 43K 三针）** | `q8` 基线 `1.331 GiB` / `72.50` tg | **`1.057 GiB` KV · `2,937.99` pp · `93.58` tg** | **KV `-20.6%` · 解码 `+29.08%`** | 三针检索 **`3/3 PASS`**，`auto`/`turbo` 默认启用 |
| **数学质量门禁**（同 `bf16` KV） | 基线 | **`KLD = 0.00000`, `same_top = 100%`** | **零退化** | `NaN = 0`, `Inf = 0` |
| **高分视觉 OCR**（`896×640` 真图） | 支持 | **3/3 全中 + 换图 100% 缓存隔离** | **零 Python 预处理** | 纯 Rust `VIMG` 切块 |

---

### 二、加显卡坞双卡公平对比：MaxNova v5.0 (`v17`) vs 原装 Basalt v0.12.0

- **测试硬件**：外接 **NVIDIA GeForce RTX 5070 Ti Laptop GPU (12 GiB)** + **AMD Radeon 8060S (128 GiB 统一内存)**
- **同模型与参数**：`Swift-Qwen4-35B-A3B-Heretic.basalt`（NVFP4）· `basalt-bench --seed 42 --vram-reserve-mib 1536`（严格守住 `≥1536 MiB` 独显保护底线）

| 测试项目 | 原装 Basalt v0.12.0 | MaxNova v5.0 双卡 `v17` | 实测提升 | 备注与保护核验 |
| :--- | :---: | :---: | :---: | :--- |
| **8K 质量铁门**（确定性逐词核对） | 60/60 基线 | **60/60 exact（100% 逐词一致）** | **零误差** | `abi=0x00010011`, `gpu_calls=40`, `cpu_fallbacks=0` |
| **8K 冷预填** | 2,343.7 tok/s | **2,503.9 tok/s** | **+6.8%** | 最低空闲显存 `1,536 MiB` |
| **16K 引擎预填**（`pp16384` engine） | 3,820 tok/s | **4,342 tok/s** | **+13.7%** | 最低空闲显存 `1,593 MiB` |
| **16K 墙钟预填**（`pp16384` wall） | 3,108 tok/s | **4,187 tok/s** | **+34.7%** | 含跨卡调度端到端真实墙钟 |
| **16K 对话解码**（`tg conv`） | 194.9 tok/s | **197.2 tok/s** | **+1.2%** | 全程稳超 |
| **16K 结构化代码解码**（`tg struct`） | 411.0 tok/s | **413.1 tok/s**（接受率 `91.5%`） | **+0.5%** | 全程稳超 |
| **16K 长文写作解码**（`tg prose`） | 141.0 tok/s | **146.9 tok/s** | **+4.2%** | 全程稳超 |

---

## 🏗️ 架构总览

```text
MaxNova v5.0 (Rust + Tauri 2 + C++ + HIP + CUDA)
├── maxnova-rust/                  # 零 Python 原生控制面与桌面端
│   └── crates/
│       ├── maxnova-desktop/       # Tauri 2 + WebView2 桌面壳 (待机 ~47 MB, 暗色标题栏, 系统托盘)
│       ├── maxnova-server/        # Axum 0.8 + Tokio 本机 API (127.0.0.1, OpenAI + Anthropic + SSE)
│       ├── maxnova-core/          # 引擎生命周期, Win32 Job 零残留, 自适应草稿路由, 硬件遥测, 显存护栏
│       ├── maxnova-tok/           # 原生 GGUF/.basalt 字节级 BPE 分词器, ChatML 模板, 工具调用与 Think 解析
│       └── maxnova-vision/        # 零 PIL 图像解码, Qwen-VL VIMG 切块与 SHA-256 缓存隔离
├── web/                           # 统一前端聊天界面 (流式速度曲线, 实时预填进度, 高级设置, CVEC, 多模型)
├── engines/
│   ├── igpu-hip/                  # 纯 AMD 8060S (gfx1151) r5-perf 融合引擎完整 C++/HIP 源码 (AGPL-3.0)
│   └── dualgpu-twin/              # RTX 50 系 + AMD 8060S 双卡 v17 异构协算源码与离线测试 (MIT)
├── LICENSE                        # GNU AGPL-3.0 全文
└── THIRD_PARTY_NOTICES.md         # 完整第三方署名、上游版本与非 AGPL 独立许可边界说明
```

---

## 🚀 快速体验（Windows 便携预编译版）

前往 [Releases](https://github.com/Bn-Looo/MaxNova/releases) 下载 `MaxNova-v5.0.0-win-x64-portable.zip`（**不含模型权重**）：

1. 解压至任意不含特殊字符的本地目录（推荐纯英文或常规中文目录均可）。
2. 准备你的本地模型文件（支持 `.gguf`、`.basalt`、`.hgn`），可选放置对应的 `DFlash2-Q8_0.gguf` 草稿头与 `mmproj-BF16.gguf` 视觉塔。
3. 双击 **`MaxNova-Rust-启动.cmd`**（或直接运行 `mte-hip-engine\MaxNova-Rust.exe`）。
4. 在设置页选择本地模型路径：
   - **纯 AMD 核显（8060S / 8050S）**：选 `.gguf` 模型，推荐默认「自动模式 / 原精度省内存模式」；
   - **接 RTX 50 系显卡坞**：选 `.basalt` 模型即可自动激活双卡 `v17` 异构协算（默认守住 `≥1536 MiB` 显存保护线）。
5. 完整接口监听在 **`http://127.0.0.1:18098`**（严格锁定本机回环，绝不自动公网暴露）：
   - `POST /v1/chat/completions` · `POST /v1/responses`
   - `POST /v1/messages` · `POST /v1/messages/count_tokens`

---

## 🛠️ 从源码编译

### 1. 编译 Rust 原生桌面与服务端 (`MaxNova-Rust.exe`)
环境要求：Windows 10/11 x64 · Rust `1.85+` (MSVC) · WebView2 Runtime。
```powershell
cd maxnova-rust
cargo test --workspace
cargo build --release -p maxnova-desktop
# 输出: maxnova-rust\target\release\MaxNova-Rust.exe
```

### 2. 编译纯核显 AMD 8060S 引擎 (`maxnova-igpu-engine.exe`)
环境要求：AMD ROCm / TheRock (`gfx1151`, `hipcc`) + Visual Studio 2022 MSVC。
```bash
cd engines/igpu-hip
# 请根据本机 TheRock 路径设置 HIP_PATH / THEROCK_BIN 后执行构建脚本
bash build_r5.sh
```

### 3. 编译双卡 `v17` AMD 协算库 (`mte_hip_experts.dll`)
```powershell
cd engines/dualgpu-twin/src/hip
# 设置 THEROCK_BIN 指向本机 ROCm/TheRock bin 目录
.\build_v17_dll.cmd
```

---

## 📜 开源协议与致谢

- 本项目整体采用与上游 Qwenox 相同的 **[GNU Affero General Public License v3.0 (AGPL-3.0)](./LICENSE)** 发布。
- 衷心感谢以下优秀开源项目与研究者（完整版权、上游提交号及修改清单见 [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md)）：
  - **Qwenox** (`0.1.9`, commit `8c07c72`, AGPL-3.0) — AMD `gfx1151` 纯核显高性能推理引擎基础；
  - **Basalt** ([jesdga95/basalt](https://github.com/jesdga95/basalt), MIT) — 高性能 CUDA / NVFP4 推理引擎基础；
  - **crucible-strix-halo** ([jaedync/crucible-strix-halo](https://github.com/jaedync/crucible-strix-halo), Apache-2.0) — Strix Halo (`gfx1151`) 草稿体 `Q4` 混合量化、GPU 2-bit `lm_head` 粗筛、宽复制验证与非对称 KV 算法灵感来源；
  - **DFlash / RadixArk / loom-fun**（Apache-2.0 / MIT）— 并行块扩散投机解码草稿头架构与权重布局；
  - **ROCm / TheRock**、**Tauri 2**、**Axum**、**Tokio** 开源社区。
- **独立许可边界**：本仓库**不包含也不分发任何大模型权重或草稿权重**；模型权重与 GPU 官方可重分发运行库各自受其原厂协议约束，不因本项目而改标为 AGPL-3.0。
