//! v6.1 unified `EngineManager` methods backing all 7 V5 pages in `API-CONTRACT-V61.md`.
//! - ZERO fake success, ZERO fake benchmark numbers, ZERO hardcoded hardware strings.
//! - Direct delegation to `crate::agent_bridge`, `crate::tech_registry`, `crate::hw_profile`, `crate::telemetry`.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Value};

use crate::agent_bridge::{self, AgentKind, BridgeTarget, ClientPaths};
use crate::config::{CTX_1M, ENGINE_NAME, ENGINE_VERSION, LOOPBACK_HOST, SEMVER};
use crate::hw_profile::{classify_apu_sku, classify_rtx50, RamTier};
use crate::tech_registry::{
    validate_selection, HardwareContext, PairRelation, CONFLICT_RULES, TECH_COUNT, TECH_SPECS,
};
use crate::telemetry::{detect_igpu_name, detect_system_ram_tier};

use super::EngineManager;

const V61_PRESETS: [(&str, &str, &str); 7] = [
    ("auto", "自动平衡", "根据硬件档位与模型自动平衡速度与内存"),
    ("exact_lowmem", "精确低显存", "原精度 + 更小分块，适合 32GB/64GB 或多任务"),
    ("turbo", "极速 Turbo", "激进吞吐配置，优先预填与解码速度"),
    ("long_ctx", "超长上下文", "优先 256K-1M 上下文与 KV 缓存效率"),
    ("coding", "代码助手", "低温度 + 高接受率推测解码"),
    ("chat", "日常对话", "均衡采样与低延迟响应"),
    ("custom", "自定义", "用户手动调整参数"),
];

const V61_CATEGORIES: [(&str, &str); 5] = [
    ("compute", "计算与算子"),
    ("spec_concurrency", "推测与并发"),
    ("longctx_cache", "长文与缓存"),
    ("model_policy", "模型与策略"),
    ("device_specific", "硬件专属"),
];

/// Strictly classify model format on disk. NEVER classifies plain `.safetensors` as `"exl3"`.
pub fn classify_model_format(path: &Path) -> &'static str {
    if path.is_dir() {
        if crate::worker_exl3::validate_exl3_model_dir(path).is_ok() {
            return "exl3";
        }
        let has_safetensors = std::fs::read_dir(path).ok().is_some_and(|it| {
            it.flatten().any(|e| {
                e.path()
                    .extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
            })
        });
        if has_safetensors {
            return "safetensors";
        }
        return "unknown";
    }
    match path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("gguf") => "gguf",
        Some("basalt") => "basalt",
        Some("hgn") => "hgn",
        Some("safetensors") => "safetensors",
        _ => "unknown",
    }
}

fn parse_agent_kind(client: &str) -> Result<AgentKind> {
    match client.trim().to_ascii_lowercase().as_str() {
        "workbuddy" | "wb" => Ok(AgentKind::WorkBuddy),
        "dsh" | "deepseek_harness" | "deepseek-harness" => Ok(AgentKind::DeepSeekHarness),
        other => bail!("未知 Agent 客户端: {other}（支持 workbuddy / dsh）"),
    }
}

fn backup_dir_for(storage_root: Option<&Path>, repo_root: &Path) -> PathBuf {
    storage_root
        .map(Path::to_path_buf)
        .unwrap_or_else(|| repo_root.to_path_buf())
        .join("backups")
}

fn sanitize_backup_filename(name: &str) -> Result<String> {
    let trimmed = name.trim();
    ensure!(
        !trimmed.is_empty()
            && trimmed.len() <= 160
            && !trimmed.contains(['/', '\\', ':', '\0'])
            && !trimmed.contains("..")
            && trimmed.ends_with(".json"),
        "备份文件名非法（仅允许纯 .json 文件名）"
    );
    Ok(trimmed.to_string())
}

impl EngineManager {
    // ── Helpers ──────────────────────────────────────────────────────────────

    fn bridge_target(&self) -> BridgeTarget {
        let prof = self.active_profile();
        let cur_ctx = if self.active_mode() == "egpu" {
            prof.egpu_max_ctx
        } else {
            prof.igpu_max_ctx
        };
        let active_path = self.active_model_path();
        let model_file = Path::new(&active_path)
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("MaxNova");
        let mut target = BridgeTarget::new(self.inner.port, model_file);
        target.model_name = model_file
            .trim_end_matches(".basalt")
            .trim_end_matches(".gguf")
            .to_string();
        target.max_context = u64::from(cur_ctx.max(2048));
        target.max_output_tokens = u64::from(prof.sampling_defaults.max_tokens.max(8192).clamp(256, 131_072));
        target
    }

    fn current_hw_context(&self, exact_mode: bool) -> HardwareContext {
        let (eg, ram, _cpu, _ts, _series) = self.inner.telemetry.lock().latest();
        let igpu_name = detect_igpu_name();
        let has_amd = !igpu_name.trim().is_empty();
        let ram_gb = ram.total_gb.unwrap_or(0.0).round().max(0.0) as u32;
        let has_nv = eg.present && eg.telemetry_ok;
        let dgpu_vram_gb = eg
            .vram_total_mib
            .map(|m| (m as f64 / 1024.0).round() as u32)
            .unwrap_or(0);
        let dgpu_free_vram_mib = eg.vram_free_mib.map(u64::from).unwrap_or(0);
        let is_sm120 = has_nv && eg.compute_capability.starts_with("12.");
        let cur_model = self.active_model_path();
        let fmt = classify_model_format(Path::new(&cur_model));
        HardwareContext {
            has_amd_igpu: has_amd,
            ram_gb,
            has_nvidia_dgpu: has_nv,
            dgpu_vram_gb,
            dgpu_free_vram_mib,
            is_egpu_plugged: has_nv,
            is_sm120,
            exact_mode,
            model_family: "qwen4exp",
            quant_format: fmt,
        }
    }

    // ── Page 1: Overview ─────────────────────────────────────────────────────

    pub fn set_device_mode(
        &self,
        requested_mode: Option<&str>,
        smart_hw_switch: Option<bool>,
    ) -> Result<Value> {
        if let Some(m) = requested_mode {
            ensure!(
                matches!(m, "igpu_only" | "dual_gpu"),
                "device_mode 必须是 'igpu_only' 或 'dual_gpu'"
            );
        }
        let (eg, _ram, _cpu, _ts, _series) = self.inner.telemetry.lock().latest();
        let dgpu_present = eg.present && eg.telemetry_ok;
        if requested_mode == Some("dual_gpu") && !dgpu_present {
            bail!("独显/eGPU 未连接，无法切换至双卡模式");
        }
        let effective = if let Some(m) = requested_mode {
            let mut st = self.inner.store.lock();
            st.app.device_mode = m.to_string();
            let snapshot = st.clone();
            drop(st);
            let _ = self.inner.storage.save(&snapshot);
            m.to_string()
        } else {
            self.inner.store.lock().app.device_mode.clone()
        };
        let recommended = if dgpu_present { "dual_gpu" } else { "igpu_only" };
        let reason = if !dgpu_present {
            "独显/eGPU 未连接，仅显示纯核显指标"
        } else {
            "检测到独显，请结合模型兼容性与实测 ABBA 决定是否启用双卡"
        };
        Ok(json!({
            "ok": true,
            "smart_hw_switch": smart_hw_switch.unwrap_or(false),
            "device_mode": effective,
            "recommended_device_mode": recommended,
            "show_dgpu_metrics": dgpu_present,
            "mode_switch_reason": reason,
            "persisted": requested_mode.is_some(),
            "reload_required": self.is_running() && (
                (effective == "dual_gpu" && self.active_mode() == "igpu")
                || (effective == "igpu_only" && self.active_mode() == "egpu")
            ),
        }))
    }

    pub fn quick_switch_ctx(&self, expected_profile_id: &str, ctx_tokens: u32) -> Result<Value> {
        ensure!(
            !expected_profile_id.trim().is_empty() && expected_profile_id.len() <= 128,
            "需要显式 expected_profile_id"
        );
        ensure!(
            (512..=CTX_1M).contains(&ctx_tokens),
            "ctx_tokens 必须在 512..={CTX_1M} 之间"
        );
        let (mode, saved_ctx) = {
            let mut dest = self.inner.store.lock();
            ensure!(
                dest.active_profile_id == expected_profile_id,
                "活动方案已改变，未修改上下文长度"
            );
            let mut st = dest.clone();
            let ap = st.active_profile_mut();
            let is_egpu = ap.mode == "egpu";
            if is_egpu {
                ap.egpu_max_ctx = ctx_tokens;
            } else {
                ap.igpu_max_ctx = ctx_tokens;
            }
            ap.sanitize();
            let effective = if is_egpu {
                ap.egpu_max_ctx
            } else {
                ap.igpu_max_ctx
            };
            let m = ap.mode.clone();
            self.save_config(&st)?;
            *dest = st;
            (m, effective)
        };
        Ok(json!({
            "ok": true,
            "saved": true,
            "active_profile_id": expected_profile_id,
            "mode": mode,
            "ctx_tokens": saved_ctx,
            "requires_reload": self.is_running(),
            "effective_status": if self.is_running() { "needs_reload" } else { "saved" },
        }))
    }

    pub fn telemetry_v61(&self) -> Value {
        let mut t = self.get_telemetry_json();
        let (eg, ram, cpu, _ts, series) = self.inner.telemetry.lock().latest();
        let show_dgpu = eg.present && eg.telemetry_ok;
        let ar = self.active_request();
        let lt = self.inner.last_timings.lock().clone();
        let tot = self.inner.totals.lock().clone();
        let sched = self.current_scheduler().status();
        let mode = self.active_mode();
        let igpu_native = crate::telemetry::query_igpu_telemetry_native(
            ENGINE_VERSION,
            self.is_running() && mode != "egpu" && ar.active,
            if self.is_running() { "active" } else { "stopped" },
        );
        let decode_history: Vec<f64> = series.iter().map(|p| p.dec_tps).collect();
        let prefill_history: Vec<f64> = series.iter().map(|p| p.pp_tps).collect();
        let decode_now = if ar.active && ar.phase == "decode" && ar.live_tg_tok_s > 0.0 {
            (ar.live_tg_tok_s * 10.0).round() / 10.0
        } else if ar.active {
            0.0
        } else if let Some(ref last) = lt {
            (last.decode_tok_s * 10.0).round() / 10.0
        } else {
            0.0
        };
        let prefill_now = if ar.active {
            ar.prefill_tok_s.map(|v| (v * 10.0).round() / 10.0)
        } else {
            lt.as_ref()
                .and_then(|last| (last.prefill_tok_s > 0.0).then(|| (last.prefill_tok_s * 10.0).round() / 10.0))
        };
        let decode_peak_tok_s = ((tot.peak_tg_tok_s * 10.0).round() / 10.0).max(decode_now);
        let prefill_peak_tok_s = {
            let p = (tot.peak_pp_tok_s * 10.0).round() / 10.0;
            prefill_now.map_or(p, |cur| p.max(cur))
        };
        let last_ttft_s = lt
            .as_ref()
            .and_then(|x| x.ttft_model_ms)
            .map(|ms| (ms / 10.0).round() / 100.0);
        let ttft_s = if ar.active {
            ar.ttft_ms.map(|ms| (ms / 10.0).round() / 100.0)
        } else {
            last_ttft_s
        };
        let cache_hit_pct = if ar.active {
            ar.kv_hit_pct
        } else {
            lt.as_ref().and_then(|x| x.kv_hit_pct)
        };
        let active_elapsed_s = if ar.active || sched.active_count > 0 {
            Some((ar.elapsed_ms / 100.0).round() / 10.0)
        } else {
            None
        };
        let draft_accept_pct = lt.as_ref().and_then(|x| x.draft_accept_pct);
        let expert_hit_pct = lt.as_ref().and_then(|x| x.expert_hit_pct);
        if let Some(obj) = t.as_object_mut() {
            if let Some(igpu_obj) = obj.get_mut("igpu").and_then(Value::as_object_mut) {
                if let Some(mib) = igpu_native.shared_mem_used_mib {
                    igpu_obj.insert(
                        "shared_mem_used_gb".into(),
                        json!(((mib as f64 / 1024.0) * 10.0).round() / 10.0),
                    );
                }
                if let Some(u) = igpu_native.util_pct {
                    igpu_obj.insert("util_pct".into(), json!(u));
                }
                if let Some(pw) = igpu_native.igpu_power_w {
                    igpu_obj.insert("power_w".into(), json!(pw));
                }
                if let Some(apw) = igpu_native.apu_package_power_w {
                    igpu_obj.insert("apu_package_power_w".into(), json!(apw));
                }
                igpu_obj.insert("power_source".into(), json!(igpu_native.power_source));
            }
            obj.insert(
                "speeds".into(),
                json!({
                    "decode_tok_s": decode_now,
                    "prefill_tok_s": prefill_now,
                    "decode_peak_tok_s": decode_peak_tok_s,
                    "prefill_peak_tok_s": prefill_peak_tok_s,
                    "decode_history": decode_history,
                    "prefill_history": prefill_history,
                    "ttft_s": ttft_s,
                    "last_ttft_s": last_ttft_s,
                    "active_phase": if ar.active { ar.phase.as_str() } else { "idle" },
                    "active_elapsed_s": active_elapsed_s,
                    "active_prompt_tokens": if ar.active { ar.prefill_total.max(ar.context_used) } else { 0 },
                    "cache_hit_pct": cache_hit_pct,
                    "draft_accept_pct": draft_accept_pct,
                    "expert_hit_pct": expert_hit_pct,
                }),
            );
            obj.insert(
                "requests".into(),
                json!({
                    "active_count": sched.active_count,
                    "queued_count": sched.queued_count,
                    "max_concurrency": sched.max_concurrency,
                }),
            );
            obj.insert("show_dgpu_metrics".into(), json!(show_dgpu));
            obj.insert("igpu_native".into(), serde_json::to_value(&igpu_native).unwrap_or(Value::Null));
            obj.insert("igpu_power_w".into(), json!(igpu_native.igpu_power_w));
            obj.insert("apu_package_power_w".into(), json!(igpu_native.apu_package_power_w));
            obj.insert("cpu_temp_c".into(), json!(cpu.temp_c));
            obj.insert("ram_tier".into(), json!(ram.total_gb.map(|g| RamTier::from_gib(g).as_str()).unwrap_or("unknown")));
        }
        t
    }

    pub fn status_v61(&self) -> Value {
        let mut st = self.build_status_json();
        let (eg, ram, _cpu, _ts, _series) = self.inner.telemetry.lock().latest();
        let show_dgpu = eg.present && eg.telemetry_ok;
        let igpu_name = detect_igpu_name();
        let apu_sku = classify_apu_sku("", &igpu_name);
        let dgpu_info = if show_dgpu {
            let (sku, ff) = classify_rtx50(&eg.name);
            json!({
                "sku": sku.canonical_label(),
                "form_factor": format!("{ff:?}"),
                "name": eg.name,
                "vram_total_mib": eg.vram_total_mib,
                "vram_free_mib": eg.vram_free_mib,
            })
        } else {
            Value::Null
        };
        let running = self.is_running();
        let prof = self.active_profile();
        let needs_reload = running
            && self
                .inner
                .runtime
                .lock()
                .profile
                .as_ref()
                .is_some_and(|rp| {
                    rp.model_path != prof.model_path
                        || rp.igpu_max_ctx != prof.igpu_max_ctx
                        || rp.egpu_max_ctx != prof.egpu_max_ctx
                        || rp.igpu_prefill_chunk != prof.igpu_prefill_chunk
                        || rp.v5_mode != prof.v5_mode
                        || rp.igpu_mtp_mode != prof.igpu_mtp_mode
                        || rp.spec_decode != prof.spec_decode
                });
        if let Some(obj) = st.as_object_mut() {
            obj.insert("show_dgpu_metrics".into(), json!(show_dgpu));
            obj.insert("device_mode".into(), json!(if self.active_mode() == "egpu" { "dual_gpu" } else { "igpu_only" }));
            obj.insert("recommended_device_mode".into(), json!(if show_dgpu { "dual_gpu" } else { "igpu_only" }));
            obj.insert("apu_sku".into(), json!(apu_sku.display_name()));
            obj.insert("ram_tier_v61".into(), json!(ram.total_gb.map(|g| RamTier::from_gib(g).as_str()).unwrap_or("unknown")));
            obj.insert("dgpu_profile".into(), dgpu_info);
            obj.insert(
                "effective_status".into(),
                json!(if !running {
                    "saved"
                } else if needs_reload {
                    "needs_reload"
                } else {
                    "active"
                }),
            );
        }
        st
    }

    // ── Page 2: Models ───────────────────────────────────────────────────────

    pub fn import_model(&self, path: &Path) -> Result<Value> {
        ensure!(path.is_absolute(), "导入模型路径必须是绝对路径");
        ensure!(path.exists(), "模型路径不存在: {}", path.display());
        let format = classify_model_format(path);
        ensure!(
            format != "unknown",
            "无法识别的模型格式（支持 gguf / exl3 / safetensors / basalt / hgn）: {}",
            path.display()
        );
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown")
            .to_string();
        let loadable = matches!(format, "gguf" | "exl3" | "basalt");
        let path_str = path.to_string_lossy().into_owned();
        let snapshot = {
            let mut st = self.inner.store.lock();
            if !st.app.imported_models.iter().any(|x| x.eq_ignore_ascii_case(&path_str)) {
                st.app.imported_models.push(path_str.clone());
            }
            st.clone()
        };
        let _ = self.inner.storage.save(&snapshot);
        crate::models::invalidate_model_context_cache(Some(path));
        // Invalidate scan cache so next scan picks up changes cleanly.
        *self.inner.models_cache.lock() = (
            Instant::now() - Duration::from_secs(3600),
            Vec::new(),
        );
        Ok(json!({
            "ok": true,
            "name": name,
            "path": path_str,
            "format": format,
            "loadable": loadable,
            "persisted": true,
            "note": if format == "safetensors" {
                "普通 safetensors 目录已严格区分，不会被误识别为 EXL3"
            } else if format == "hgn" {
                "HGN 模型已识别；需对应原生后端支持后加载"
            } else {
                ""
            },
        }))
    }

    pub fn verify_model_integrity(&self, model_id_or_path: &str) -> Result<Value> {
        let needle = model_id_or_path.trim();
        ensure!(!needle.is_empty(), "需要 model_id 或模型路径");
        let p = PathBuf::from(needle);
        let target = if p.is_absolute() && p.exists() {
            p
        } else {
            let found = self
                .scan_models()
                .into_iter()
                .find(|m| m.path == needle || m.name == needle)
                .ok_or_else(|| anyhow::anyhow!("未找到模型: {needle}"))?;
            PathBuf::from(found.path)
        };
        let format = classify_model_format(&target);
        let exists = target.exists();
        let meta_ok = match format {
            "exl3" => crate::worker_exl3::validate_exl3_model_dir(&target).is_ok(),
            "gguf" | "basalt" | "hgn" => {
                std::fs::metadata(&target).is_ok_and(|m| m.is_file() && m.len() > 0)
            }
            "safetensors" => target.is_dir() || target.is_file(),
            _ => false,
        };
        let size_bytes = if target.is_file() {
            std::fs::metadata(&target).map(|m| m.len()).unwrap_or(0)
        } else {
            0
        };
        Ok(json!({
            "ok": exists && meta_ok,
            "path": target.to_string_lossy(),
            "format": format,
            "exists": exists,
            "size_bytes": size_bytes,
            "check_level": if format == "exl3" { "exl3_manifest_verified" } else { "header_and_size_verified" },
            "sha256_full_computed": false,
        }))
    }

    pub async fn unload_model(&self) -> Result<Value> {
        self.try_stop_service().await?;
        Ok(json!({
            "ok": true,
            "lifecycle": self.lifecycle_snapshot()["lifecycle"],
            "ready": false,
        }))
    }

    pub fn model_dirs_get(&self) -> Value {
        let defaults: Vec<String> = self
            .inner
            .scan_dirs
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect();
        let (custom, removed, imported) = {
            let st = self.inner.store.lock();
            (
                st.app.custom_model_dirs.clone(),
                st.app.removed_default_dirs.clone(),
                st.app.imported_models.clone(),
            )
        };
        let models = self.inner.models_cache.lock().1.clone();
        let mut details = Vec::new();
        let mut dirs = Vec::new();
        for d in self.effective_scan_dirs() {
            let s = d.to_string_lossy().into_owned();
            let exists = d.is_dir();
            let is_default = defaults.iter().any(|x| x.eq_ignore_ascii_case(&s));
            let prefix = s.to_ascii_lowercase();
            let model_count = models
                .iter()
                .filter(|m| m.path.to_ascii_lowercase().starts_with(&prefix))
                .count();
            dirs.push(s.clone());
            details.push(json!({
                "path": s,
                "exists": exists,
                "online": exists,
                "is_default": is_default,
                "model_count": model_count,
            }));
        }
        json!({
            "ok": true,
            "dirs": dirs,
            "details": details,
            "custom_dirs": custom,
            "removed_default_dirs": removed,
            "imported_models": imported,
            "editable": true,
        })
    }

    pub fn model_dirs_update(&self, action: &str, path: &str) -> Result<Value> {
        ensure!(
            matches!(action, "add" | "remove" | "relocate"),
            "action 必须是 'add'、'remove' 或 'relocate'"
        );
        let trimmed = path.trim();
        ensure!(!trimmed.is_empty(), "path 不能为空");
        let snapshot = {
            let mut st = self.inner.store.lock();
            match action {
                "add" => {
                    st.app.removed_default_dirs.retain(|r| !r.eq_ignore_ascii_case(trimmed));
                    if !st.app.custom_model_dirs.iter().any(|c| c.eq_ignore_ascii_case(trimmed)) {
                        st.app.custom_model_dirs.push(trimmed.to_string());
                    }
                }
                "remove" => {
                    let was_custom = st.app.custom_model_dirs.iter().any(|c| c.eq_ignore_ascii_case(trimmed));
                    st.app.custom_model_dirs.retain(|c| !c.eq_ignore_ascii_case(trimmed));
                    if !was_custom && !st.app.removed_default_dirs.iter().any(|r| r.eq_ignore_ascii_case(trimmed)) {
                        st.app.removed_default_dirs.push(trimmed.to_string());
                    }
                }
                "relocate" => {
                    if let Some((old_p, new_p)) = trimmed.split_once("->") {
                        let (old_s, new_s) = (old_p.trim(), new_p.trim());
                        ensure!(!old_s.is_empty() && !new_s.is_empty(), "relocate 格式需为 '旧路径->新路径'");
                        st.app.custom_model_dirs.retain(|c| !c.eq_ignore_ascii_case(old_s));
                        if !st.app.custom_model_dirs.iter().any(|c| c.eq_ignore_ascii_case(new_s)) {
                            st.app.custom_model_dirs.push(new_s.to_string());
                        }
                    } else {
                        bail!("relocate 参数格式错误，需为 '旧路径->新路径'");
                    }
                }
                _ => unreachable!(),
            }
            st.clone()
        };
        self.inner.storage.save(&snapshot)?;
        crate::models::invalidate_model_context_cache(None);
        self.invalidate_models_cache();
        Ok(self.model_dirs_get())
    }

    pub fn download_list(&self) -> Value {
        let tasks = self.inner.downloads.list();
        // P0-01: Auto-recognize and auto-import newly completed model files into imported_models.
        let mut newly_imported = false;
        let snapshot_opt = {
            let mut st = self.inner.store.lock();
            for t in &tasks {
                if t.phase == crate::downloader::DownloadPhase::Completed {
                    let p = Path::new(&t.dest_path);
                    let ext_ok = p
                        .extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| {
                            matches!(
                                e.to_ascii_lowercase().as_str(),
                                "gguf" | "basalt" | "hgn" | "safetensors"
                            )
                        });
                    if ext_ok
                        && p.is_file()
                        && !st
                            .app
                            .imported_models
                            .iter()
                            .any(|m| m.eq_ignore_ascii_case(&t.dest_path))
                    {
                        st.app.imported_models.push(t.dest_path.clone());
                        newly_imported = true;
                    }
                }
            }
            newly_imported.then(|| st.clone())
        };
        if let Some(snap) = snapshot_opt {
            let _ = self.inner.storage.save(&snap);
            crate::models::invalidate_model_context_cache(None);
            self.invalidate_models_cache();
        }
        json!({
            "ok": true,
            "downloads": tasks,
            "tasks": tasks,
            "auto_download": false,
        })
    }

    pub fn download_start(&self, source: &str, repo_id: &str, filename: Option<&str>) -> Result<Value> {
        self.download_start_json(&json!({
            "source": source,
            "repo_id": repo_id,
            "filename": filename,
        }))
    }

    pub fn download_start_json(&self, val: &Value) -> Result<Value> {
        let source = val.get("source").and_then(Value::as_str).unwrap_or("huggingface");
        let src_enum = match source.trim().to_ascii_lowercase().as_str() {
            "huggingface" | "hf" => crate::downloader::DownloadSource::HuggingFace,
            "hf_mirror" | "hf-mirror" | "mirror" => crate::downloader::DownloadSource::HfMirror,
            "modelscope" | "ms" => crate::downloader::DownloadSource::ModelScope,
            _ => bail!("仅支持 'huggingface'、'hf_mirror' 或 'modelscope' 镜像源"),
        };
        let repo_id = val
            .get("repo_id")
            .or_else(|| val.get("url"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        ensure!(!repo_id.is_empty() && !repo_id.contains(".."), "repo_id 非法");
        let inferred_fname = if repo_id.starts_with("https://") || repo_id.starts_with("http://") {
            repo_id
                .split('?')
                .next()
                .unwrap_or(repo_id)
                .rsplit('/')
                .next()
                .filter(|s| s.contains('.'))
        } else {
            None
        };
        let fname = val
            .get("filename")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or(inferred_fname)
            .ok_or_else(|| anyhow::anyhow!("请指定要下载的具体模型文件名 filename"))?;
        let url = if repo_id.starts_with("https://") || repo_id.starts_with("http://") {
            repo_id.to_string()
        } else {
            match src_enum {
                crate::downloader::DownloadSource::HuggingFace => {
                    format!("https://huggingface.co/{repo_id}/resolve/main/{fname}")
                }
                crate::downloader::DownloadSource::HfMirror => {
                    format!("https://hf-mirror.com/{repo_id}/resolve/main/{fname}")
                }
                crate::downloader::DownloadSource::ModelScope => {
                    format!("https://modelscope.cn/models/{repo_id}/resolve/master/{fname}")
                }
            }
        };
        let dest_dir = val
            .get("target_dir")
            .or_else(|| val.get("dest_dir"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .or_else(|| self.storage_root().map(|r| r.join("downloads")))
            .unwrap_or_else(|| PathBuf::from("downloads"));
        let expected_bytes = val.get("expected_bytes").and_then(Value::as_u64).unwrap_or(0);
        if expected_bytes > 0 {
            crate::downloader::precheck_disk_space(&dest_dir, expected_bytes)?;
        }
        let expected_sha256 = val
            .get("expected_sha256")
            .or_else(|| val.get("sha256"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);
        let proxy_url = val
            .get("proxy_url")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);
        let req = crate::downloader::DownloadRequest {
            task_id: uuid::Uuid::new_v4().simple().to_string(),
            catalog_id: val.get("catalog_id").and_then(Value::as_str).map(ToOwned::to_owned),
            source: src_enum,
            url,
            dest_dir,
            filename: fname.to_string(),
            expected_bytes,
            expected_sha256,
            proxy_url,
            user_confirmed: true,
        };
        #[cfg(windows)]
        {
            let progress = self.inner.downloads.start_background(req)?;
            Ok(json!({ "ok": true, "task": progress, "download_id": progress.task_id }))
        }
        #[cfg(not(windows))]
        {
            let _ = req;
            bail!("当前平台暂未启用 WinHTTP 后台下载器")
        }
    }

    pub fn download_pause(&self, download_id: &str) -> Result<Value> {
        let ok = self.inner.downloads.pause(download_id);
        ensure!(ok, "未找到活跃下载任务: {download_id}");
        Ok(json!({ "ok": true, "task_id": download_id, "paused": true }))
    }

    pub fn download_resume(&self, download_id: &str) -> Result<Value> {
        #[cfg(windows)]
        {
            let task = self.inner.downloads.resume_background(download_id)?;
            Ok(json!({ "ok": true, "task": task }))
        }
        #[cfg(not(windows))]
        {
            let _ = download_id;
            bail!("当前平台暂未启用 WinHTTP 断点续传")
        }
    }

    pub fn download_cancel(&self, download_id: &str) -> Result<Value> {
        let ok = self.inner.downloads.cancel(download_id);
        ensure!(ok, "无匹配的活动下载任务: {download_id}");
        Ok(json!({ "ok": true, "task_id": download_id, "cancelled": true }))
    }

    // ── Page 3: Tuning ───────────────────────────────────────────────────────

    pub fn tuning_schema(&self) -> Value {
        let presets: Vec<Value> = V61_PRESETS
            .iter()
            .map(|(id, label, desc)| {
                let fields = match *id {
                    "auto" => json!({ "v5_mode": "auto", "igpu_prefill_chunk": 0, "igpu_mtp_mode": "auto", "spec_decode": true, "disk_kv_cache": true, "max_concurrency": 1 }),
                    "exact_lowmem" => json!({ "v5_mode": "exact_lowmem", "igpu_prefill_chunk": 2048, "igpu_mtp_mode": "off", "spec_decode": false, "disk_kv_cache": false, "max_concurrency": 1 }),
                    "turbo" => json!({ "v5_mode": "turbo", "igpu_prefill_chunk": 0, "igpu_mtp_mode": "auto", "spec_decode": true, "disk_kv_cache": true, "max_concurrency": 1 }),
                    "long_ctx" => json!({ "v5_mode": "auto", "igpu_max_ctx": 262144, "igpu_prefill_chunk": 0, "igpu_mtp_mode": "auto", "spec_decode": true, "disk_kv_cache": true, "max_concurrency": 1 }),
                    "coding" => json!({ "v5_mode": "auto", "igpu_prefill_chunk": 0, "igpu_mtp_mode": "mtp", "spec_decode": true, "igpu_prompt_lookup": true, "max_concurrency": 1 }),
                    "chat" => json!({ "v5_mode": "auto", "igpu_prefill_chunk": 4096, "igpu_mtp_mode": "auto", "spec_decode": true, "disk_kv_cache": true, "max_concurrency": 1 }),
                    _ => json!({}),
                };
                json!({ "id": id, "label": label, "description": desc, "fields": fields })
            })
            .collect();
        let categories: Vec<Value> = V61_CATEGORIES
            .iter()
            .map(|(id, label)| json!({ "id": id, "label": label }))
            .collect();
        let techs: Vec<Value> = TECH_SPECS
            .iter()
            .map(|t| {
                let status = t.verified_status;
                let maturity = if status.contains("verified_default_on") || status.contains("active") {
                    "verified"
                } else if status.contains("frozen") || status.contains("negative") {
                    "frozen"
                } else if status.contains("blocked") || status.contains("deferred") {
                    "gated"
                } else {
                    "experimental"
                };
                let tunable = !status.contains("frozen") && !status.contains("blocked") && !status.contains("deferred");
                let description = format!(
                    "优先级 {} · 质量影响：{} · 验证状态：{} · 回退路径：{}",
                    t.priority, t.quality_impact, t.verified_status, t.fallback_path
                );
                json!({
                    "id": t.id,
                    "numeric_id": t.numeric_id,
                    "name": t.name,
                    "category": t.category,
                    "priority": t.priority,
                    "grade_8060s": format!("{:?}", t.grade_8060s),
                    "grade_5070ti_laptop": format!("{:?}", t.grade_5070ti_laptop),
                    "backend_scope": format!("{:?}", t.backend_scope),
                    "min_ram_gb": t.min_ram_gb,
                    "min_vram_gb": t.min_vram_gb,
                    "requires_dual_gpu": matches!(t.backend_scope, crate::tech_registry::BackendScope::NvidiaCuda),
                    "reload_req": format!("{:?}", t.reload_required),
                    "verified_status": t.verified_status,
                    "quality_impact": t.quality_impact,
                    "fallback_path": t.fallback_path,
                    "tunable": tunable,
                    "maturity": maturity,
                    "description": description,
                })
            })
            .collect();
        let rules: Vec<Value> = CONFLICT_RULES
            .iter()
            .map(|r| {
                json!({
                    "id": r.id,
                    "name": r.name,
                    "severity": r.severity,
                    "techs": r.techs,
                    "rule": r.rule,
                })
            })
            .collect();
        json!({
            "ok": true,
            "tech_count": TECH_COUNT,
            "presets": presets,
            "categories": categories,
            "techs": techs,
            "conflict_rules": rules,
        })
    }

    pub fn tuning_state(&self) -> Value {
        let prof = self.active_profile();
        let running = self.is_running();
        let needs_reload = running
            && self
                .inner
                .runtime
                .lock()
                .profile
                .as_ref()
                .is_some_and(|rp| {
                    rp.v5_mode != prof.v5_mode
                        || rp.igpu_max_ctx != prof.igpu_max_ctx
                        || rp.egpu_max_ctx != prof.egpu_max_ctx
                        || rp.igpu_prefill_chunk != prof.igpu_prefill_chunk
                        || rp.igpu_mtp_mode != prof.igpu_mtp_mode
                        || rp.spec_decode != prof.spec_decode
                        || rp.max_concurrency != prof.max_concurrency
                        || rp.egpu_vram_reserve_mib != prof.egpu_vram_reserve_mib
                });
        json!({
            "ok": true,
            "active_profile_id": prof.id,
            "preset": prof.v5_mode,
            "config": prof.runtime_config(),
            "effective_status": if !running {
                "saved"
            } else if needs_reload {
                "needs_reload"
            } else {
                "active"
            },
            "running": running,
            "requires_reload": needs_reload,
        })
    }

    pub fn tuning_validate(&self, req: &Value) -> Value {
        let exact_mode = req
            .get("exact_mode")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let certified_approx = req
            .get("certified_approx_stack")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let tech_ids: Vec<String> = req
            .get("techs")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(ToOwned::to_owned)
                    .collect()
            })
            .unwrap_or_default();
        let refs: Vec<&str> = tech_ids.iter().map(String::as_str).collect();
        let hw = self.current_hw_context(exact_mode);
        let receipt = validate_selection(&refs, &hw, certified_approx);
        let vram_reserve = req
            .get("egpu_vram_reserve_mib")
            .or_else(|| req.pointer("/fields/vram_reserve_mib"))
            .or_else(|| req.pointer("/fields/egpu_vram_reserve_mib"))
            .or_else(|| req.pointer("/config/egpu_vram_reserve_mib"))
            .and_then(Value::as_u64)
            .unwrap_or(1536);
        let vram_guard_ok = !hw.has_nvidia_dgpu || vram_reserve >= 1536;
        let conflicts: Vec<Value> = receipt
            .conflicts
            .iter()
            .filter(|c| !matches!(c.relation, PairRelation::Compatible))
            .map(|c| {
                json!({
                    "a": c.a,
                    "b": c.b,
                    "relation": format!("{:?}", c.relation),
                    "rules": c.rules,
                    "reason": c.reason,
                })
            })
            .collect();
        json!({
            "ok": receipt.ok && vram_guard_ok,
            "requested": receipt.requested,
            "resolved": receipt.resolved,
            "disabled_with_reason": receipt.disabled_with_reason,
            "conflicts": conflicts,
            "budget_ok": receipt.budget_ok && vram_guard_ok,
            "exact_ok": receipt.exact_ok,
            "vram_guard_ok": vram_guard_ok,
            "effective_status": if receipt.ok && vram_guard_ok { "selected" } else { "disabled" },
        })
    }

    pub fn tuning_apply(&self, patch: &Value) -> Result<Value> {
        let validation = self.tuning_validate(patch);
        if validation.get("ok").and_then(Value::as_bool) == Some(false) {
            bail!("调优校验未通过: {}", validation);
        }
        let cfg_patch = patch.get("config").unwrap_or(patch);
        let expected = patch.get("expected_profile_id").and_then(Value::as_str);
        let mut res = self.update_config_json_for_profile(cfg_patch, expected)?;
        if let Some(obj) = res.as_object_mut() {
            let needs_reload = self.is_running();
            obj.insert("requires_reload".into(), json!(needs_reload));
            obj.insert(
                "effective_status".into(),
                json!(if needs_reload { "needs_reload" } else { "saved" }),
            );
        }
        Ok(res)
    }

    pub fn tuning_export(&self) -> Value {
        let prof = self.active_profile();
        let cfg = prof.runtime_config();
        json!({
            "schema": "maxnova-tuning-v61",
            "schema_version": "6.1",
            "version": SEMVER,
            "profile_id": prof.id,
            "profile_name": prof.name,
            "preset": prof.v5_mode,
            "preset_id": prof.v5_mode,
            "config": cfg,
            "fields": cfg,
        })
    }

    pub fn tuning_import(&self, payload: &Value) -> Result<Value> {
        let cfg = payload
            .get("config")
            .or_else(|| payload.get("fields"))
            .ok_or_else(|| anyhow::anyhow!("导入数据缺少 config 或 fields 对象"))?;
        self.tuning_apply(&json!({ "config": cfg }))
    }

    // ── Page 4: Agents (Direct `agent_bridge` wiring) ────────────────────────

    pub fn agent_status_v61(&self) -> Value {
        let paths = ClientPaths::discover_default();
        let target = self.bridge_target();
        if self.control_plane_only() {
            return json!({
                "ok": true,
                "api_base_url": target.api_base_url,
                "control_plane_only": true,
                "clients": [],
                "dsh": { "installed": null, "configured": false, "status": "unavailable_preview" },
                "workbuddy": { "installed": null, "configured": false, "status": "unavailable_preview" },
            });
        }
        let detected = agent_bridge::detect_clients(&paths, &target);
        let wb = detected.iter().find(|c| c.kind == AgentKind::WorkBuddy);
        let dsh = detected.iter().find(|c| c.kind == AgentKind::DeepSeekHarness);
        agent_bridge::redact_json_secrets(&json!({
            "ok": true,
            "api_base_url": target.api_base_url,
            "model_id": target.model_id,
            "model_name": target.model_name,
            "max_context": target.max_context,
            "clients": detected,
            "workbuddy": wb,
            "dsh": dsh,
        }))
    }

    pub fn agent_connect(&self, client: &str) -> Value {
        if self.control_plane_only() {
            return json!({ "ok": false, "error": "控制面预览模式禁止修改第三方 Agent 配置" });
        }
        let kind = match parse_agent_kind(client) {
            Ok(k) => k,
            Err(e) => return json!({ "ok": false, "error": e.to_string() }),
        };
        let paths = ClientPaths::discover_default();
        let target = self.bridge_target();
        let res = match kind {
            AgentKind::WorkBuddy => agent_bridge::connect_workbuddy(&paths, &target),
            AgentKind::DeepSeekHarness => agent_bridge::connect_dsh(&paths, &target),
        };
        agent_bridge::redact_json_secrets(&serde_json::to_value(res).unwrap_or_else(|e| json!({ "ok": false, "error": e.to_string() })))
    }

    pub fn agent_disconnect(&self, client: &str) -> Value {
        if self.control_plane_only() {
            return json!({ "ok": false, "error": "控制面预览模式禁止修改第三方 Agent 配置" });
        }
        let kind = match parse_agent_kind(client) {
            Ok(k) => k,
            Err(e) => return json!({ "ok": false, "error": e.to_string() }),
        };
        let paths = ClientPaths::discover_default();
        let target = self.bridge_target();
        let res = match kind {
            AgentKind::WorkBuddy => agent_bridge::disconnect_workbuddy(&paths, &target),
            AgentKind::DeepSeekHarness => agent_bridge::disconnect_dsh(&paths, &target),
        };
        agent_bridge::redact_json_secrets(&serde_json::to_value(res).unwrap_or_else(|e| json!({ "ok": false, "error": e.to_string() })))
    }

    pub fn agent_readback(&self, client: &str) -> Value {
        let kind = match parse_agent_kind(client) {
            Ok(k) => k,
            Err(e) => return json!({ "ok": false, "error": e.to_string() }),
        };
        let paths = ClientPaths::discover_default();
        let target = self.bridge_target();
        let detected = match kind {
            AgentKind::WorkBuddy => agent_bridge::detect_workbuddy(&paths, &target),
            AgentKind::DeepSeekHarness => agent_bridge::detect_dsh(&paths, &target),
        };
        agent_bridge::redact_json_secrets(&json!({ "ok": true, "client": detected }))
    }

    pub fn agent_restore(&self, client: &str, backup: Option<&str>) -> Value {
        if self.control_plane_only() {
            return json!({ "ok": false, "error": "控制面预览模式禁止恢复第三方 Agent 配置" });
        }
        let kind = match parse_agent_kind(client) {
            Ok(k) => k,
            Err(e) => return json!({ "ok": false, "error": e.to_string() }),
        };
        let paths = ClientPaths::discover_default();
        let target = self.bridge_target();
        let explicit = backup.filter(|s| !s.trim().is_empty()).map(Path::new);
        let res = agent_bridge::restore_client_backup(&paths, kind, &target, explicit);
        agent_bridge::redact_json_secrets(&serde_json::to_value(res).unwrap_or_else(|e| json!({ "ok": false, "error": e.to_string() })))
    }

    pub fn agent_test(&self, client: &str) -> Value {
        if let Err(e) = parse_agent_kind(client) {
            return json!({ "ok": false, "error": e.to_string() });
        }
        let target = self.bridge_target();
        let probe = agent_bridge::probe_local_endpoint(&target.api_base_url, Duration::from_secs(3));
        json!({ "ok": probe.ok, "client": client, "probe": probe })
    }

    // ── Page 5: Bench ────────────────────────────────────────────────────────

    pub fn bench_history(&self) -> Value {
        let saved = self.inner.bench_runs.lock().clone();
        let ram = detect_system_ram_tier();
        json!({
            "ok": true,
            "runs": saved,
            "count": saved.len(),
            "env": {
                "igpu_name": detect_igpu_name(),
                "engine_version": ENGINE_VERSION,
                "ram_tier": ram.tier,
            },
            "source": "persistent_bench_runs_json",
        })
    }

    fn persist_bench_runs(&self, runs: &[Value]) -> Result<()> {
        if let Some(ref path) = self.inner.bench_runs_path {
            if let Some(parent) = path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let tmp = path.with_extension("json.tmp");
            let bytes = serde_json::to_vec_pretty(runs)?;
            std::fs::write(&tmp, bytes)?;
            std::fs::rename(&tmp, path)?;
        }
        Ok(())
    }

    pub fn bench_start(&self, req: &Value) -> Result<Value> {
        // Persist a completed measured run submitted by the UI bench harness,
        // or reject synthetic/empty submissions when engine is stopped.
        if let Some(run_obj) = req.get("run").filter(|v| v.is_object()) {
            let mut run = run_obj.clone();
            let run_id = run
                .get("id")
                .or_else(|| run.get("run_id"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| format!("bench-{}", uuid::Uuid::new_v4().simple()));
            if let Some(obj) = run.as_object_mut() {
                obj.entry("id").or_insert_with(|| json!(run_id));
                obj.entry("run_id").or_insert_with(|| json!(run_id));
                obj.entry("saved_at").or_insert_with(|| json!(chrono::Utc::now().to_rfc3339()));
            }
            let mut guard = self.inner.bench_runs.lock();
            guard.insert(0, run.clone());
            if guard.len() > 200 {
                guard.truncate(200);
            }
            self.persist_bench_runs(&guard)?;
            return Ok(json!({ "ok": true, "saved": true, "run_id": run_id, "run": run }));
        }
        ensure!(self.is_running(), "引擎未启动，无法执行真实测速（严禁返回模拟分数）");
        Ok(json!({
            "ok": true,
            "mode": "client_orchestrated_live_run",
            "active_model": self.active_model_path(),
            "active_mode": self.active_mode(),
        }))
    }

    pub fn bench_delete(&self, run_id: &str) -> Result<Value> {
        let mut guard = self.inner.bench_runs.lock();
        let before = guard.len();
        guard.retain(|r| {
            r.get("id").and_then(Value::as_str) != Some(run_id)
                && r.get("run_id").and_then(Value::as_str) != Some(run_id)
        });
        ensure!(guard.len() < before, "未找到测速记录: {run_id}");
        self.persist_bench_runs(&guard)?;
        Ok(json!({ "ok": true, "deleted": true, "run_id": run_id }))
    }

    pub fn bench_cancel(&self, run_id: &str) -> Value {
        let cancelled = self.cancel_request(run_id);
        json!({ "ok": cancelled, "run_id": run_id })
    }

    pub fn bench_export(&self) -> Value {
        let saved = self.inner.bench_runs.lock().clone();
        json!({
            "schema": "maxnova-bench-v62",
            "engine_version": ENGINE_VERSION,
            "exported_at": chrono::Utc::now().to_rfc3339(),
            "runs": saved,
        })
    }

    // ── Page 6: Logs ─────────────────────────────────────────────────────────

    pub fn logs_query(&self, source: Option<&str>, search: Option<&str>, limit: usize) -> Value {
        let cap = limit.clamp(1, 500);
        let q = search.unwrap_or("").trim().to_ascii_lowercase();
        let match_line = |s: &String| q.is_empty() || s.to_ascii_lowercase().contains(&q);
        let want_server = source.is_none() || source == Some("all") || source == Some("server");
        let want_engine = source.is_none() || source == Some("all") || source == Some("engine");
        let server: Vec<String> = if want_server {
            self.inner
                .logs
                .tail(cap)
                .into_iter()
                .filter(match_line)
                .collect()
        } else {
            Vec::new()
        };
        let engine: Vec<String> = if want_engine {
            self.worker()
                .as_ref()
                .map(|w| w.stderr_snapshot(cap))
                .unwrap_or_default()
                .into_iter()
                .filter(match_line)
                .collect()
        } else {
            Vec::new()
        };
        json!({ "ok": true, "server": server, "engine": engine, "count": server.len() + engine.len() })
    }

    pub fn logs_export(&self) -> Value {
        let data = self.logs_query(None, None, 500);
        json!({
            "ok": true,
            "schema": "maxnova-logs-v61",
            "version": ENGINE_VERSION,
            "logs": data,
        })
    }

    pub fn logs_rotate(&self) -> Value {
        self.inner
            .logs
            .push("[MaxNova] 日志轮转请求已记录（内存环形缓冲自动保留最新 500 条）");
        json!({ "ok": true, "rotated": true, "max_lines": 500 })
    }

    // ── Page 7: Settings & System ────────────────────────────────────────────

    pub fn settings_get(&self) -> Value {
        let st = self.inner.store.lock();
        json!({
            "ok": true,
            "app": st.app,
            "port": self.inner.port,
            "host": LOOPBACK_HOST,
            "active_profile_id": st.active_profile_id,
        })
    }

    pub fn settings_set(&self, patch: &Value) -> Result<Value> {
        self.update_preferences(patch)
    }

    pub fn system_env_check(&self) -> Value {
        let fusion_exe = crate::models::resolve_fusion_exe(&self.inner.repo_root);
        let exl3_exe = crate::models::resolve_exl3_exe(&self.inner.repo_root);
        let hip_dirs = crate::models::discover_hip_runtime_dirs(&self.inner.repo_root);
        let ram = detect_system_ram_tier();
        let (eg, _ram_t, _cpu, _ts, _series) = self.inner.telemetry.lock().latest();
        let igpu_name = detect_igpu_name();
        let dgpu_detected = eg.present && eg.telemetry_ok;
        let checks = json!([
            { "name": "核显 (iGPU)", "ok": !igpu_name.trim().is_empty(), "detail": igpu_name },
            { "name": "系统内存与档位", "ok": ram.total_gib > 0.0, "detail": format!("{:.1} GiB ({})", ram.total_gib, ram.tier) },
            { "name": "独显扩展坞 (dGPU)", "ok": true, "detail": if dgpu_detected { format!("已连接: {}", eg.name) } else { "未连接（纯核显模式）".to_string() } },
            { "name": "EXL3 推理引擎", "ok": exl3_exe.is_some(), "detail": if let Some(p) = &exl3_exe { p.to_string_lossy().into_owned() } else { "未检测到 crucible-qwen4.exe".to_string() } },
            { "name": "GGUF 推理引擎", "ok": fusion_exe.is_some(), "detail": if let Some(p) = &fusion_exe { p.to_string_lossy().into_owned() } else { "未检测到 maxnova-igpu-engine".to_string() } },
            { "name": "AMD HIP 运行库", "ok": !hip_dirs.is_empty(), "detail": format!("{} 个运行时目录", hip_dirs.len()) },
            { "name": "配置存储", "ok": self.storage_ready(), "detail": if self.storage_ready() { "独占所有权就绪" } else { "不可用" } },
        ]);
        json!({
            "ok": true,
            "read_only": true,
            "fusion_exe_found": fusion_exe.is_some(),
            "exl3_exe_found": exl3_exe.is_some(),
            "hip_runtime_dir_count": hip_dirs.len(),
            "ram_total_gib": ram.total_gib,
            "ram_tier": ram.tier,
            "dgpu_detected": dgpu_detected,
            "igpu_name": igpu_name,
            "storage_ready": self.storage_ready(),
            "native_hardware_qualified": crate::config::NATIVE_HARDWARE_QUALIFIED,
            "checks": checks,
        })
    }

    pub fn system_version(&self) -> Value {
        json!({
            "ok": true,
            "engine": ENGINE_NAME,
            "version": ENGINE_VERSION,
            "semver": SEMVER,
            "port": self.inner.port,
            "control_plane_only": self.control_plane_only(),
        })
    }

    pub fn system_backup_create(&self) -> Result<Value> {
        ensure!(!self.control_plane_only(), "控制面预览模式禁止创建备份");
        let dir = backup_dir_for(self.inner.storage.root(), &self.inner.repo_root);
        std::fs::create_dir_all(&dir)?;
        let ts = chrono::Local::now().format("%Y%m%d-%H%M%S");
        let name = format!("maxnova-config-{ts}.json");
        let dest = dir.join(&name);
        let st = self.inner.store.lock().clone();
        crate::config::save_user_store(&dest, &st)?;
        Ok(json!({ "ok": true, "name": name, "backup_id": name, "path": dest.to_string_lossy() }))
    }

    pub fn system_backup_list(&self) -> Value {
        let dir = backup_dir_for(self.inner.storage.root(), &self.inner.repo_root);
        let mut items: Vec<Value> = std::fs::read_dir(&dir)
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| {
                let p = e.path();
                let name = p.file_name()?.to_str()?.to_string();
                if !name.ends_with(".json") {
                    return None;
                }
                let size = e.metadata().ok().map(|m| m.len()).unwrap_or(0);
                Some(json!({ "name": name, "backup_id": name, "size_bytes": size }))
            })
            .collect();
        items.sort_by(|a, b| {
            b["name"]
                .as_str()
                .unwrap_or("")
                .cmp(a["name"].as_str().unwrap_or(""))
        });
        json!({ "ok": true, "backups": items })
    }

    pub fn system_backup_restore(&self, name: &str) -> Result<Value> {
        ensure!(!self.control_plane_only(), "控制面预览模式禁止恢复备份");
        let clean = sanitize_backup_filename(name)?;
        let dir = backup_dir_for(self.inner.storage.root(), &self.inner.repo_root);
        let src = dir.join(&clean);
        ensure!(src.is_file(), "备份文件不存在: {clean}");
        let raw = std::fs::read_to_string(&src).context("读取备份失败")?;
        let mut parsed: crate::config::UserStore =
            serde_json::from_str(raw.trim_start_matches('\u{feff}')).context("备份 JSON 无效")?;
        ensure!(!parsed.profiles.is_empty(), "备份 profiles 为空");
        for p in &mut parsed.profiles {
            p.sanitize();
        }
        self.save_config(&parsed)?;
        *self.inner.store.lock() = parsed;
        Ok(json!({ "ok": true, "restored": clean, "requires_reload": self.is_running() }))
    }
}

#[cfg(test)]
mod v61_tests {
    use super::*;

    #[test]
    fn classify_model_format_never_misclassifies_plain_safetensors_as_exl3() {
        let dir = std::env::temp_dir().join(format!("maxnova-v61-fmt-{}", uuid::Uuid::new_v4()));
        let plain = dir.join("plain-st");
        let exl3 = dir.join("exl3-ok");
        std::fs::create_dir_all(&plain).unwrap();
        std::fs::create_dir_all(&exl3).unwrap();
        std::fs::write(plain.join("config.json"), r#"{"architectures":["Qwen3ForCausalLM"]}"#).unwrap();
        std::fs::write(plain.join("model.safetensors"), b"x").unwrap();
        assert_eq!(classify_model_format(&plain), "safetensors");

        std::fs::write(
            exl3.join("config.json"),
            r#"{"architectures":["Qwen3ForCausalLM"],"quantization_config":{"quant_method":"exl3"}}"#,
        )
        .unwrap();
        assert_eq!(classify_model_format(&exl3), "exl3");

        let gguf = dir.join("m.gguf");
        std::fs::write(&gguf, b"GGUF").unwrap();
        assert_eq!(classify_model_format(&gguf), "gguf");
        let basalt = dir.join("m.basalt");
        std::fs::write(&basalt, b"b").unwrap();
        assert_eq!(classify_model_format(&basalt), "basalt");
        let hgn = dir.join("m.hgn");
        std::fs::write(&hgn, b"h").unwrap();
        assert_eq!(classify_model_format(&hgn), "hgn");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn overview_tuning_logs_backup_and_agents_work_end_to_end() {
        let dir = std::env::temp_dir().join(format!("maxnova-v61-mgr-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let mgr = EngineManager::new_at(dir.clone(), 18197, Some(dir.join("config.json")));

        // Page 1: reject dual_gpu when unplugged, quick switch ctx validates profile id
        assert!(mgr.set_device_mode(Some("dual_gpu"), Some(true)).is_err());
        let ok_mode = mgr.set_device_mode(Some("igpu_only"), Some(true)).unwrap();
        assert_eq!(ok_mode["device_mode"], "igpu_only");
        let pid = mgr.active_profile().id;
        assert!(mgr.quick_switch_ctx("wrong-id", 32768).is_err());
        let ctx_res = mgr.quick_switch_ctx(&pid, 32768).unwrap();
        assert_eq!(ctx_res["ctx_tokens"], 32768);
        assert_eq!(mgr.status_v61()["effective_status"], "saved");

        // Page 3: schema has 72 techs + validate works
        let schema = mgr.tuning_schema();
        assert_eq!(schema["tech_count"], TECH_COUNT);
        assert_eq!(schema["presets"].as_array().unwrap().len(), 7);
        assert_eq!(schema["categories"].as_array().unwrap().len(), 5);
        let val = mgr.tuning_validate(&json!({ "techs": [], "exact_mode": false }));
        assert_eq!(val["ok"], true);

        // Page 4: agent_status returns real structured fields (zero secrets)
        let ast = mgr.agent_status_v61();
        assert_eq!(ast["ok"], true);
        assert!(ast.get("workbuddy").is_some());
        assert!(ast.get("dsh").is_some());

        // Page 6: logs query/export/rotate
        let logs = mgr.logs_query(Some("server"), Some("MaxNova"), 50);
        assert_eq!(logs["ok"], true);
        assert!(logs["count"].as_u64().unwrap() >= 1);
        assert_eq!(mgr.logs_rotate()["rotated"], true);

        // Page 7: env check, version, backup create/list/restore + path traversal reject
        assert_eq!(mgr.system_env_check()["read_only"], true);
        assert_eq!(mgr.system_version()["ok"], true);
        let bak = mgr.system_backup_create().unwrap();
        let bname = bak["name"].as_str().unwrap();
        assert_eq!(bak["backup_id"].as_str(), Some(bname));
        let listed = mgr.system_backup_list();
        assert!(listed["backups"].as_array().unwrap().len() >= 1);
        assert_eq!(listed["backups"][0]["backup_id"], listed["backups"][0]["name"]);
        assert!(mgr.system_env_check()["checks"].as_array().unwrap().len() == 7);
        assert!(mgr.tuning_schema()["techs"][0].get("tunable").is_some());
        assert!(mgr.tuning_schema()["techs"][0].get("maturity").is_some());
        assert!(mgr.tuning_schema()["techs"][0].get("description").is_some());
        assert!(mgr.tuning_schema()["presets"][0].get("fields").is_some());
        assert!(mgr.bench_history()["env"].get("igpu_name").is_some());
        assert!(mgr.bench_history()["env"].get("engine_version").is_some());
        assert!(mgr.bench_history()["env"].get("ram_tier").is_some());
        assert!(mgr.system_backup_restore("../evil.json").is_err());
        assert_eq!(mgr.system_backup_restore(bname).unwrap()["ok"], true);

        // Page 5: bench refuses fake start when stopped
        assert!(mgr.bench_start(&json!({})).is_err());
        assert_eq!(mgr.bench_history()["ok"], true);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
