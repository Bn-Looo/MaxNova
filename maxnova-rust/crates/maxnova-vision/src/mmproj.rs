//! Pure-Rust `mmproj-*.gguf` auto-discovery, GGUF quick header probe,
//! vision binary discovery (`basalt-vision.exe`, `hip_vision_daemon.exe`, `vision_mmproj_helper.exe`),
//! and `/api/vision/status` JSON builder.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

const SKIP_DIRS: &[&str] = &[
    ".git",
    "node_modules",
    "__pycache__",
    "appdata",
    "windows",
    "program files",
    "program files (x86)",
    "$recycle.bin",
    "system volume information",
];

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct MmprojInfo {
    pub path: String,
    pub name: String,
    pub size_mb: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub proj_dim: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_blocks: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub patch_size: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spatial_merge_size: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub projector_type: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct VisionBinaries {
    pub basalt_vision_exe: Option<String>,
    pub hip_vision_daemon_exe: Option<String>,
    pub vision_mmproj_helper_exe: Option<String>,
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn scalar_sz(t: u32) -> Option<u64> {
    match t {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4 | 5 | 6 => Some(4),
        10 | 11 | 12 => Some(8),
        _ => None,
    }
}

fn read_gguf_str<R: Read>(r: &mut R) -> Result<String> {
    let len = read_u64(r)? as usize;
    if len > 16 * 1024 * 1024 {
        bail!("string too large");
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn skip_gguf_val<R: Read + Seek>(r: &mut R, t: u32) -> Result<()> {
    if t == 8 {
        let len = read_u64(r)?;
        r.seek(SeekFrom::Current(len as i64))?;
        return Ok(());
    }
    if t == 9 {
        let et = read_u32(r)?;
        let n = read_u64(r)?;
        if let Some(sz) = scalar_sz(et) {
            r.seek(SeekFrom::Current((n * sz) as i64))?;
        } else {
            for _ in 0..n {
                skip_gguf_val(r, et)?;
            }
        }
        return Ok(());
    }
    if let Some(sz) = scalar_sz(t) {
        r.seek(SeekFrom::Current(sz as i64))?;
        return Ok(());
    }
    bail!("unsupported gguf type {}", t);
}

fn read_gguf_int<R: Read + Seek>(r: &mut R, t: u32) -> Result<Option<u32>> {
    match t {
        4 => Ok(Some(read_u32(r)?)),
        5 => {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            let v = i32::from_le_bytes(b);
            Ok(if v >= 0 { Some(v as u32) } else { None })
        }
        10 => Ok(Some(read_u64(r)? as u32)),
        11 => {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            let v = i64::from_le_bytes(b);
            Ok(if v >= 0 { Some(v as u32) } else { None })
        }
        _ => {
            skip_gguf_val(r, t)?;
            Ok(None)
        }
    }
}

/// Inspect `mmproj-*.gguf` header metadata directly in Rust (zero subprocess).
pub fn inspect_mmproj(path: impl AsRef<Path>) -> MmprojInfo {
    let p = path.as_ref();
    let size_mb = fs::metadata(p)
        .map(|m| (m.len() as f64 / (1024.0 * 1024.0) * 10.0).round() / 10.0)
        .unwrap_or(0.0);
    let mut info = MmprojInfo {
        path: p.to_string_lossy().into_owned(),
        name: p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string(),
        size_mb,
        ..MmprojInfo::default()
    };

    let Ok(file) = File::open(p) else {
        return info;
    };
    let mut r = BufReader::with_capacity(64 * 1024, file);
    let mut magic = [0u8; 4];
    if r.read_exact(&mut magic).is_err() || &magic != b"GGUF" {
        return info;
    }
    let Ok(ver) = read_u32(&mut r) else {
        return info;
    };
    if ver != 2 && ver != 3 {
        return info;
    }
    if read_u64(&mut r).is_err() {
        return info;
    }
    let Ok(n_kv) = read_u64(&mut r) else {
        return info;
    };

    for _ in 0..n_kv {
        let Ok(key) = read_gguf_str(&mut r) else {
            break;
        };
        let Ok(vt) = read_u32(&mut r) else {
            break;
        };
        match key.as_str() {
            "clip.vision.projection_dim" => {
                if let Ok(v) = read_gguf_int(&mut r, vt) {
                    info.proj_dim = v;
                }
            }
            "clip.vision.block_count" => {
                if let Ok(v) = read_gguf_int(&mut r, vt) {
                    info.n_blocks = v;
                }
            }
            "clip.vision.patch_size" => {
                if let Ok(v) = read_gguf_int(&mut r, vt) {
                    info.patch_size = v;
                }
            }
            "clip.vision.spatial_merge_size" => {
                if let Ok(v) = read_gguf_int(&mut r, vt) {
                    info.spatial_merge_size = v;
                }
            }
            "clip.projector_type" if vt == 8 => {
                if let Ok(s) = read_gguf_str(&mut r) {
                    info.projector_type = Some(s);
                }
            }
            _ => {
                if skip_gguf_val(&mut r, vt).is_err() {
                    break;
                }
            }
        }
    }
    info
}

fn push_unique_dir(dirs: &mut Vec<PathBuf>, seen: &mut HashSet<String>, dir: PathBuf) {
    if !dir.is_dir() {
        return;
    }
    let base = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if dir.parent().is_none() || matches!(base.as_str(), "" | "users" | "windows" | "program files" | "program files (x86)") {
        return;
    }
    let key = dir.to_string_lossy().to_ascii_lowercase();
    if seen.insert(key) {
        dirs.push(dir);
    }
}

/// Derive search directories matching `nova_vision.py::_derive_model_search_dirs`.
pub fn derive_search_dirs(model_path: &str, extra_dirs: &[PathBuf]) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut seen = HashSet::new();

    if !model_path.is_empty() {
        let mp = PathBuf::from(model_path);
        let mut cur = if mp.is_dir() {
            Some(mp)
        } else {
            mp.parent().map(|p| p.to_path_buf())
        };
        for _ in 0..3 {
            let Some(d) = cur else { break };
            let next = d.parent().map(|p| p.to_path_buf());
            push_unique_dir(&mut dirs, &mut seen, d);
            cur = next;
        }
    }

    for d in extra_dirs {
        push_unique_dir(&mut dirs, &mut seen, d.clone());
    }

    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            push_unique_dir(&mut dirs, &mut seen, exe_dir.join("weights"));
            push_unique_dir(&mut dirs, &mut seen, exe_dir.join("models"));
        }
    }

    if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
        let la = PathBuf::from(local_app);
        for vendor in ["MaxNova", "Basalt", "Qwenox", "Strata"] {
            push_unique_dir(&mut dirs, &mut seen, la.join(vendor).join("models"));
        }
    }

    if let Ok(profile) = std::env::var("USERPROFILE") {
        let home = PathBuf::from(profile);
        push_unique_dir(&mut dirs, &mut seen, home.join(".lmstudio").join("models"));
        push_unique_dir(&mut dirs, &mut seen, home.join(".cache").join("lm-studio").join("models"));
        push_unique_dir(&mut dirs, &mut seen, home.join("Models"));
    }

    if let Ok(env_dirs) = std::env::var("MAXNOVA_MODEL_DIRS") {
        for part in env_dirs.split(';') {
            let trimmed = part.trim();
            if !trimmed.is_empty() {
                push_unique_dir(&mut dirs, &mut seen, PathBuf::from(trimmed));
            }
        }
    }

    // Common AI-work model directories
    for cand in [
        r"C:\AI-work\qwenox-models",
        r"C:\AI-work\models",
        r"C:\AI-work\strata-models",
        r"C:\Models",
    ] {
        push_unique_dir(&mut dirs, &mut seen, PathBuf::from(cand));
    }

    dirs
}

fn scan_dir_for_mmproj(dir: &Path, depth: usize, max_depth: usize, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for ent in entries.flatten() {
        let path = ent.path();
        let name = ent.file_name().to_string_lossy().to_ascii_lowercase();
        if path.is_file() {
            if name.ends_with(".gguf") && name.contains("mmproj") {
                out.push(path);
            }
        } else if path.is_dir() && depth < max_depth {
            if !name.starts_with('.') && !SKIP_DIRS.contains(&name.as_str()) {
                scan_dir_for_mmproj(&path, depth + 1, max_depth, out);
            }
        }
    }
}

/// Auto-discover all `mmproj*.gguf` files in sibling and standard model directories.
pub fn discover_mmproj_files(model_path: &str, extra_dirs: &[PathBuf]) -> Vec<MmprojInfo> {
    let mut candidates = Vec::new();
    if let Ok(env_p) = std::env::var("MAXNOVA_MMPROJ_GGUF") {
        let trimmed = env_p.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_file() {
                candidates.push(p);
            }
        }
    }
    for d in derive_search_dirs(model_path, extra_dirs) {
        let base_low = d
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let max_d = if matches!(base_low.as_str(), "downloads" | "desktop" | "documents") {
            1
        } else {
            3
        };
        scan_dir_for_mmproj(&d, 0, max_d, &mut candidates);
    }

    let mut seen = HashSet::new();
    let mut found = Vec::new();
    for p in candidates {
        if !p.is_file() {
            continue;
        }
        let norm = fs::canonicalize(&p)
            .unwrap_or_else(|_| p.clone())
            .to_string_lossy()
            .to_ascii_lowercase();
        if seen.insert(norm) {
            found.push(inspect_mmproj(&p));
        }
    }
    found.sort_by(|a, b| a.name.cmp(&b.name));
    found
}

/// Select the best matching `mmproj*.gguf` for a given LM model path (2048 vs 2560 proj_dim).
pub fn match_mmproj_for_model(model_path: &str, extra_dirs: &[PathBuf]) -> Option<MmprojInfo> {
    let files = discover_mmproj_files(model_path, extra_dirs);
    if files.is_empty() {
        return None;
    }
    let low = model_path.to_ascii_lowercase();
    let want_qwen38 = low.contains("qwen3.8") || low.contains("flash-next") || low.contains("iq4_xs");

    if !model_path.is_empty() {
        if let Some(m_dir) = Path::new(model_path).parent() {
            let m_dir_low = m_dir.to_string_lossy().to_ascii_lowercase();
            for item in &files {
                let p_dir = Path::new(&item.path)
                    .parent()
                    .map(|p| p.to_string_lossy().to_ascii_lowercase())
                    .unwrap_or_default();
                if p_dir == m_dir_low {
                    if !want_qwen38
                        || item.name.to_ascii_lowercase().contains("qwen3.8")
                        || item.proj_dim == Some(2560)
                    {
                        return Some(item.clone());
                    }
                }
            }
        }
    }

    if want_qwen38 {
        if let Some(hit) = files
            .iter()
            .find(|i| i.name.to_ascii_lowercase().contains("qwen3.8") || i.proj_dim == Some(2560))
        {
            return Some(hit.clone());
        }
    } else if let Some(hit) = files
        .iter()
        .find(|i| i.proj_dim == Some(2048) || i.name.eq_ignore_ascii_case("mmproj-bf16.gguf"))
    {
        return Some(hit.clone());
    }

    files.into_iter().next()
}

fn find_first_existing(cands: Vec<PathBuf>) -> Option<String> {
    cands
        .into_iter()
        .find(|p| p.is_file())
        .map(|p| p.to_string_lossy().into_owned())
}

/// Auto-discover native vision helper binaries (`basalt-vision.exe`, `hip_vision_daemon.exe`, `vision_mmproj_helper.exe`).
pub fn discover_vision_binaries(base_dir: Option<&Path>) -> VisionBinaries {
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Some(d) = base_dir {
        roots.push(d.to_path_buf());
        if let Some(p) = d.parent() {
            roots.push(p.to_path_buf());
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd.join("mte-hip-engine"));
        roots.push(cwd);
    }

    let mut bv_cands = Vec::new();
    let mut daemon_cands = Vec::new();
    let mut helper_cands = Vec::new();

    if let Ok(p) = std::env::var("MAXNOVA_HIP_VISION_EXE") {
        if !p.trim().is_empty() {
            daemon_cands.push(PathBuf::from(p.trim()));
        }
    }
    if let Ok(p) = std::env::var("MAXNOVA_BASALT_VISION_EXE") {
        if !p.trim().is_empty() {
            bv_cands.push(PathBuf::from(p.trim()));
        }
    }

    for r in &roots {
        bv_cands.push(r.join("engines").join("basalt-vision.exe"));
        bv_cands.push(r.join("engines").join("bin").join("basalt-vision.exe"));
        bv_cands.push(r.join("bin").join("basalt-vision.exe"));
        bv_cands.push(r.join("basalt-vision.exe"));
        bv_cands.push(r.join("basalt-twin-lab").join("bin-twin").join("basalt-vision.exe"));

        daemon_cands.push(r.join("engines").join("hip_vision_daemon.exe"));
        daemon_cands.push(r.join("engines").join("bin").join("hip_vision_daemon.exe"));
        daemon_cands.push(r.join("bin").join("hip_vision_daemon.exe"));
        daemon_cands.push(r.join("hip_vision_daemon.exe"));
        daemon_cands.push(
            r.join("swarm-qwenox-killer-20261229")
                .join("candidates")
                .join("w4-hip-vision")
                .join("bin")
                .join("hip_vision_daemon.exe"),
        );

        helper_cands.push(r.join("engines").join("vision_mmproj_helper.exe"));
        helper_cands.push(r.join("vision_mmproj_helper.exe"));
        helper_cands.push(r.join("bin").join("vision_mmproj_helper.exe"));
    }

    VisionBinaries {
        basalt_vision_exe: find_first_existing(bv_cands),
        hip_vision_daemon_exe: find_first_existing(daemon_cands),
        vision_mmproj_helper_exe: find_first_existing(helper_cands),
    }
}

/// Per-model multimodal capability truth table (never fakes unsupported modalities).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelModalityCapabilities {
    pub model_path: String,
    pub model_format: String,
    pub text_supported: bool,
    pub image_supported: bool,
    pub image_component: Option<String>,
    pub image_missing_reason: Option<String>,
    pub video_supported: bool,
    pub video_missing_reason: Option<String>,
    pub audio_supported: bool,
    pub audio_missing_reason: Option<String>,
}

/// Inspect exact multimodal components available for a specific model and format.
pub fn inspect_model_modalities(
    model_path: &str,
    model_format: &str,
    base_dir: Option<&Path>,
    extra_dirs: &[PathBuf],
) -> ModelModalityCapabilities {
    let fmt = model_format.trim().to_ascii_lowercase();
    let bins = discover_vision_binaries(base_dir);
    let (image_supported, image_component, image_missing_reason) = match fmt.as_str() {
        "gguf" => {
            if let Some(mm) = match_mmproj_for_model(model_path, extra_dirs) {
                if bins.hip_vision_daemon_exe.is_some() || bins.vision_mmproj_helper_exe.is_some() {
                    (true, Some(mm.path), None)
                } else {
                    (
                        false,
                        Some(mm.path),
                        Some("已找到视觉投影文件 mmproj，但缺少视觉编码组件 (hip_vision_daemon.exe / vision_mmproj_helper.exe)".to_string()),
                    )
                }
            } else {
                (
                    false,
                    None,
                    Some("当前 GGUF 模型缺少匹配的 mmproj 视觉投影文件，无法处理图片附件".to_string()),
                )
            }
        }
        "basalt" => {
            if let Some(bv) = bins.basalt_vision_exe {
                (true, Some(bv), None)
            } else {
                (
                    false,
                    None,
                    Some("当前 Basalt 后端缺少 basalt-vision.exe 视觉编码组件，无法处理图片附件".to_string()),
                )
            }
        }
        "exl3" => (
            false,
            None,
            Some("当前 EXL3 Crucible 后端仅支持纯文本推理，不支持图片附件".to_string()),
        ),
        _ => (
            false,
            None,
            Some(format!("当前模型格式 ({fmt}) 未检测到可用的视觉编码组件，不支持图片附件")),
        ),
    };

    ModelModalityCapabilities {
        model_path: model_path.to_string(),
        model_format: fmt,
        text_supported: true,
        image_supported,
        image_component,
        image_missing_reason,
        video_supported: image_supported,
        video_missing_reason: if image_supported {
            None
        } else {
            Some("当前模型与后端缺少视觉编码组件，无法对视频关键帧进行视觉理解（请先加载带 mmproj 的视觉模型）".to_string())
        },
        audio_supported: crate::media_decode::probe_local_asr_recognizer().is_some(),
        audio_missing_reason: if crate::media_decode::probe_local_asr_recognizer().is_some() {
            None
        } else {
            Some("当前主机未检测到本地离线语音识别引擎 (Windows System.Speech)，不支持 input_audio/audio_url 附件".to_string())
        },
    }
}

/// Explicitly reject unsupported multimodal requests with actionable Chinese errors
/// suitable for HTTP 400 responses. Never silently ignore media attachments.
pub fn validate_request_modalities(
    caps: &ModelModalityCapabilities,
    has_image: bool,
    has_video: bool,
    has_audio: bool,
) -> Result<()> {
    if has_image && !caps.image_supported {
        let reason = caps
            .image_missing_reason
            .as_deref()
            .unwrap_or("当前模型缺少视觉编码组件，无法处理图片附件");
        bail!("{reason}");
    }
    if has_video && !caps.video_supported {
        let reason = caps
            .video_missing_reason
            .as_deref()
            .unwrap_or("当前模型缺少视频编码组件，无法处理视频附件");
        bail!("{reason}");
    }
    if has_audio && !caps.audio_supported {
        let reason = caps
            .audio_missing_reason
            .as_deref()
            .unwrap_or("当前模型缺少音频编码组件，无法处理音频附件");
        bail!("{reason}");
    }
    Ok(())
}

/// Build the full `/api/vision/status` JSON payload matching `nova_vision.py::get_status()`.
pub fn build_vision_status_json(
    active_model: &str,
    resolution_tier: &str,
    base_dir: Option<&Path>,
    extra_dirs: &[PathBuf],
    last_encode_ms: f64,
    last_grid: [u32; 2],
    encode_count: u64,
    cache_entries: usize,
) -> Value {
    let files = discover_mmproj_files(active_model, extra_dirs);
    let matched = if !active_model.is_empty() {
        match_mmproj_for_model(active_model, extra_dirs)
    } else {
        files.first().cloned()
    };
    let bins = discover_vision_binaries(base_dir);
    let daemon_exists = bins.hip_vision_daemon_exe.is_some();
    let helper_exists = bins.vision_mmproj_helper_exe.is_some();
    let basalt_vision_exists = bins.basalt_vision_exe.is_some();
    let backend = if daemon_exists {
        "hip_daemon"
    } else if basalt_vision_exists {
        "basalt_vision"
    } else if helper_exists {
        "cpu_helper"
    } else {
        "native_rust_vimg"
    };
    let max_edge_px = crate::preprocess::resolve_tier_px(resolution_tier);
    json!({
        "available": !files.is_empty() || daemon_exists || helper_exists || basalt_vision_exists,
        "backend": backend,
        "daemon_exists": daemon_exists,
        "daemon_path": bins.hip_vision_daemon_exe.unwrap_or_default(),
        "daemon_running": false,
        "daemon_pid": 0,
        "daemon_vram_mib": 0.0,
        "daemon_device": "",
        "daemon_loaded_mmproj": "",
        "basalt_vision_exists": basalt_vision_exists,
        "basalt_vision_path": bins.basalt_vision_exe.unwrap_or_default(),
        "helper_exists": helper_exists,
        "helper_path": bins.vision_mmproj_helper_exe.unwrap_or_default(),
        "mmproj_count": files.len(),
        "matched_mmproj": matched.as_ref().map(|m| m.path.clone()).unwrap_or_default(),
        "matched_name": matched.as_ref().map(|m| m.name.clone()).unwrap_or_default(),
        "resolution_tier": resolution_tier,
        "max_edge_px": max_edge_px,
        "available_tiers": {
            "low": 384,
            "std": 768,
            "high": 1024,
            "512": 512,
            "768": 768,
            "1024": 1024,
            "1280": 1280,
            "1536": 1536,
        },
        "last_encode_ms": (last_encode_ms * 100.0).round() / 100.0,
        "last_grid": last_grid,
        "encode_count": encode_count,
        "cache_entries": cache_entries,
        "files": files,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modality_validation_honestly_rejects_missing_components() {
        let caps = inspect_model_modalities("C:\\nonexistent\\model.exl3", "exl3", None, &[]);
        assert!(caps.text_supported);
        assert!(!caps.image_supported);
        assert!(!caps.video_supported);
        assert_eq!(caps.audio_supported, crate::media_decode::probe_local_asr_recognizer().is_some());

        assert!(validate_request_modalities(&caps, false, false, false).is_ok());

        let img_err = validate_request_modalities(&caps, true, false, false).unwrap_err().to_string();
        assert!(img_err.contains("图片"));
        assert!(img_err.contains("EXL3"));

        let vid_err = validate_request_modalities(&caps, false, true, false).unwrap_err().to_string();
        assert!(vid_err.contains("视频"));

        let mut no_audio_caps = caps.clone();
        no_audio_caps.audio_supported = false;
        no_audio_caps.audio_missing_reason = Some("当前主机未检测到本地离线语音识别引擎，不支持音频附件".into());
        let aud_err = validate_request_modalities(&no_audio_caps, false, false, true).unwrap_err().to_string();
        assert!(aud_err.contains("音频"));

        let gguf_caps = inspect_model_modalities("C:\\nonexistent\\qwen.gguf", "gguf", None, &[]);
        assert!(!gguf_caps.image_supported);
        assert!(!gguf_caps.video_supported);
        assert!(gguf_caps.image_missing_reason.unwrap_or_default().contains("mmproj"));
    }
}
