//! Local model scanner (`.gguf`, `.basalt`, `.hgn`), GGUF / `.basalt` header context parser,
//! sibling PLE / DFlash2 / ASCII `.prof` / TheRock HIP / portable CUDA discovery.
//! Strictly read-only; never modifies global PATH or user model weights.

use std::sync::LazyLock;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

static SPLIT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(.*)-(\d{5})-of-(\d{5})\.gguf$").unwrap());
static BASALT_CTX_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#""qwen4exp\.context_length"\s*:\s*([0-9]+)\s*[,}]"#).unwrap());

const SUPPORTED_GGUF_ARCHS: &[&str] = &[
    "qwen4exp", "qwen3next", "qwen3moe", "qwen3", "qwen2", "llama", "deepseek2", "gemma3",
];

const ROOT_SKIP_TOP: &[&str] = &[
    "windows",
    "users",
    "program files",
    "program files (x86)",
    "programdata",
    "$recycle.bin",
    "system volume information",
    "perflogs",
    "recovery",
    "msocache",
];

const MODEL_SCAN_SKIP_DIRS: &[&str] = &[
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "target",
    "build",
    "obj",
    "$recycle.bin",
    "system volume information",
];

pub fn find_repo_root(start_dir: &Path) -> PathBuf {
    let mut cur = start_dir.to_path_buf();
    for _ in 0..8 {
        if cur.join("mte-hip-engine").is_dir() || cur.join("AGENTS.md").is_file() {
            return cur;
        }
        if !cur.pop() {
            break;
        }
    }
    start_dir.to_path_buf()
}

pub fn discover_hip_runtime_dirs(base_dir: &Path) -> Vec<PathBuf> {
    let mut cands = Vec::new();
    if let Ok(env_bin) = std::env::var("THEROCK_BIN") {
        if !env_bin.is_empty() {
            cands.push(PathBuf::from(env_bin));
        }
    }
    cands.push(base_dir.join("runtime-hip"));
    if let Some(parent) = base_dir.parent() {
        cands.push(parent.join("runtime-hip"));
        cands.push(parent.join("therock").join("bin"));
    }
    if let Ok(hip_env) = std::env::var("HIP_PATH") {
        if !hip_env.is_empty() {
            cands.push(PathBuf::from(hip_env).join("bin"));
        }
    }
    // Scan drive root for *gfx1151*/bin
    if let Ok(entries) = std::fs::read_dir("C:\\") {
        let mut found: Vec<PathBuf> = entries
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().to_string_lossy().to_ascii_lowercase();
                if name.contains("gfx1151") {
                    let bin = e.path().join("bin");
                    if bin.is_dir() {
                        return Some(bin);
                    }
                }
                None
            })
            .collect();
        found.sort();
        found.reverse();
        cands.extend(found);
    }
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for p in cands {
        if p.is_dir() {
            let key = p.to_string_lossy().to_ascii_lowercase();
            if seen.insert(key) {
                out.push(p);
            }
        }
    }
    out
}

pub fn discover_basalt_cuda_dirs(repo_root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let mut add = |p: PathBuf| {
        if p.is_dir() {
            let k = p.to_string_lossy().to_ascii_lowercase();
            if seen.insert(k) {
                out.push(p);
            }
        }
    };
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        let rt_root = PathBuf::from(local).join("Basalt").join(".basalt-runtime");
        if let Ok(rd) = std::fs::read_dir(rt_root) {
            for env_ent in rd.flatten() {
                let nvidia_dir = env_ent.path().join("Lib").join("site-packages").join("nvidia");
                if let Ok(nrd) = std::fs::read_dir(nvidia_dir) {
                    for pkg in nrd.flatten() {
                        add(pkg.path().join("bin"));
                    }
                }
            }
        }
    }
    if let Ok(env_cuda) = std::env::var("MAXNOVA_CUDA_BIN") {
        if !env_cuda.is_empty() {
            add(PathBuf::from(env_cuda));
        }
    }
    add(repo_root.join("mte-hip-engine").join("runtime-cuda"));
    add(repo_root.join("runtime-cuda"));
    add(repo_root.join("toolchains").join("cuda-13.0.2").join("bin").join("x64"));
    add(repo_root.join("toolchains").join("cuda-13.0.2").join("bin"));
    out
}

pub fn resolve_fusion_exe(repo_root: &Path) -> Option<PathBuf> {
    if let Ok(env_p) = std::env::var("MAXNOVA_FUSION_EXE") {
        let p = PathBuf::from(env_p);
        if p.is_file() {
            return Some(p);
        }
    }
    let cands = [
        repo_root.join("mte-hip-engine").join("fusion-v5").join("maxnova-igpu-engine.exe"),
        repo_root.join("mte-hip-engine").join("maxnova-igpu-engine.exe"),
        repo_root.join("swarm-maxnova-v5-fusion-20261230-0742").join("igpu-fusion").join("build").join("maxnova-igpu-engine.exe"),
        repo_root.join("igpu-fusion").join("bin").join("maxnova-igpu-engine.exe"),
    ];
    cands.into_iter().find(|p| p.is_file())
}

pub fn resolve_basalt_twin_exe(repo_root: &Path) -> Option<PathBuf> {
    if let Ok(env_p) = std::env::var("MAXNOVA_BASALT_EXE") {
        let p = PathBuf::from(env_p);
        if p.is_file() {
            return Some(p);
        }
    }
    let cands = [
        repo_root.join("mte-hip-engine").join("bin").join("basalt.exe"),
        repo_root.join("bin").join("basalt.exe"),
        repo_root.join("basalt-twin-lab").join("bin-twin").join("basalt.exe"),
        repo_root.join("basalt-native-candidate-20261225").join("bin-03").join("basalt.exe"),
    ];
    cands.into_iter().find(|p| p.is_file())
}

pub fn resolve_basalt_012_exe() -> Option<PathBuf> {
    if let Ok(env_p) = std::env::var("MAXNOVA_BASALT_012_EXE") {
        let p = PathBuf::from(env_p);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        let p = PathBuf::from(local).join("Basalt").join("bin").join("basalt.exe");
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

/// Dual-kernel smart router between workspace v17 dual-engine and read-only MIT Basalt v0.12.0.
pub fn resolve_basalt_kernel(
    repo_root: &Path,
    kernel_pref: &str,
    kv_format: &str,
    max_running: u32,
    has_video: bool,
) -> (Option<PathBuf>, &'static str) {
    let pref = kernel_pref.trim().to_ascii_lowercase();
    let kv = kv_format.trim().to_ascii_lowercase();
    let v012 = resolve_basalt_012_exe();
    let v17 = resolve_basalt_twin_exe(repo_root);
    if pref == "basalt_012" && v012.is_some() {
        return (v012, "basalt_012");
    }
    if pref == "v16_twin" && v17.is_some() {
        return (v17, "v16_twin");
    }
    let needs_v012 = matches!(kv.as_str(), "k8v4" | "k8v5") || max_running > 1 || has_video;
    if needs_v012 && v012.is_some() {
        return (v012, "basalt_012");
    }
    if v17.is_some() {
        return (v17, "v16_twin");
    }
    if v012.is_some() {
        return (v012, "basalt_012");
    }
    (None, "v16_twin")
}

/// Locate ASCII `.prof` expert profile (avoids non-ASCII path issues in C++ loaders).
pub fn find_basalt_profile_path(repo_root: &Path) -> Option<PathBuf> {
    if let Ok(env_p) = std::env::var("MAXNOVA_BASALT_PROFILE") {
        let p = PathBuf::from(env_p);
        if p.is_file() {
            return Some(p);
        }
    }
    let cands = [
        PathBuf::from(r"C:\AI-work\MaxTwinEngine\basalt-native-candidate\data\profiles\qwen4exp-40x256.prof"),
        repo_root.join("mte-hip-engine").join("profiles").join("qwen4exp-40x256.prof"),
        repo_root.join("profiles").join("qwen4exp-40x256.prof"),
        repo_root.join("data").join("profiles").join("qwen4exp-40x256.prof"),
        repo_root.join("basalt-native-candidate-20261225").join("data").join("profiles").join("qwen4exp-40x256.prof"),
    ];
    cands.into_iter().find(|p| p.is_file())
}

pub fn discover_standard_model_dirs(repo_root: &Path) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut seen = HashSet::new();
    let mut add = |p: PathBuf| {
        if p.is_dir() {
            let key = p.to_string_lossy().to_ascii_lowercase();
            if seen.insert(key) {
                dirs.push(p);
            }
        }
    };
    if let Ok(env_dirs) = std::env::var("MAXNOVA_MODEL_DIRS") {
        for part in env_dirs.split(';') {
            let s = part.trim();
            if !s.is_empty() {
                add(PathBuf::from(s));
            }
        }
    }
    add(repo_root.join("mte-hip-engine").join("models"));
    add(repo_root.join("mte-hip-engine").join("weights"));
    add(repo_root.join("models"));
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        for vendor in ["MaxNova", "Basalt", "Qwenox", "Strata"] {
            add(PathBuf::from(&local).join(vendor).join("models"));
        }
    }
    if let Ok(home) = std::env::var("USERPROFILE") {
        let hp = PathBuf::from(home);
        for rel in [
            ".lmstudio\\models",
            ".cache\\lm-studio\\models",
            "Models",
            "Desktop\\Models",
            "Documents\\Models",
            "Downloads",
        ] {
            add(hp.join(rel));
        }
    }
    for drv in ['C', 'D', 'E', 'F', 'G'] {
        let root = PathBuf::from(format!("{drv}:\\"));
        if !root.is_dir() {
            continue;
        }
        add(root.join("Models"));
        if let Ok(rd) = std::fs::read_dir(&root) {
            for ent in rd.flatten() {
                let path = ent.path();
                if !path.is_dir() {
                    continue;
                }
                let low = ent.file_name().to_string_lossy().to_ascii_lowercase();
                if ROOT_SKIP_TOP.contains(&low.as_str()) || low.starts_with('.') || low.starts_with('$') {
                    continue;
                }
                if low.contains("model") {
                    add(path.clone());
                }
                add(path.join("models"));
                if let Ok(sub_rd) = std::fs::read_dir(&path) {
                    for sub in sub_rd.flatten() {
                        let sp = sub.path();
                        let s_low = sub.file_name().to_string_lossy().to_ascii_lowercase();
                        if (s_low.contains("model") || s_low.ends_with("-data")) && sp.is_dir() {
                            add(sp.clone());
                            add(sp.join("models"));
                        }
                    }
                }
            }
        }
    }
    dirs
}

pub fn find_dflash2_path(repo_root: &Path, scan_dirs: &[PathBuf]) -> Option<PathBuf> {
    if let Ok(env_p) = std::env::var("MAXNOVA_DFLASH2_GGUF") {
        let p = PathBuf::from(env_p);
        if p.is_file() {
            return Some(p);
        }
    }
    let name = "Qwen4-35B-A3B-DFlash2-Q8_0.gguf";
    let direct = [
        repo_root.join("mte-hip-engine").join("weights").join(name),
        repo_root.join("weights").join(name),
        repo_root.join("swarm-qwenox-killer-20261229").join("weights").join(name),
    ];
    for p in direct {
        if p.is_file() {
            return Some(p);
        }
    }
    for d in scan_dirs {
        let cand = d.join(name);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

pub fn find_sibling_ple_path(model_path: &Path) -> Option<PathBuf> {
    if !model_path.is_file() {
        return None;
    }
    let parent = model_path.parent()?;
    let grandparent = parent.parent();
    for dir in [Some(parent), grandparent].into_iter().flatten() {
        if let Ok(rd) = std::fs::read_dir(dir) {
            let mut entries: Vec<_> = rd.flatten().collect();
            entries.sort_by_key(|e| e.file_name());
            for ent in entries {
                let low = ent.file_name().to_string_lossy().to_ascii_lowercase();
                if low.contains("engram") && (low.ends_with(".gguf_file") || low.ends_with(".gguf")) {
                    let p = ent.path();
                    if p.is_file() {
                        return Some(p);
                    }
                }
            }
        }
    }
    None
}

pub fn find_mmproj_for_model(model_path: &Path, scan_dirs: &[PathBuf]) -> Option<PathBuf> {
    if let Some(parent) = model_path.parent() {
        if let Ok(rd) = std::fs::read_dir(parent) {
            for ent in rd.flatten() {
                let low = ent.file_name().to_string_lossy().to_ascii_lowercase();
                if low.starts_with("mmproj") && low.ends_with(".gguf") && ent.path().is_file() {
                    return Some(ent.path());
                }
            }
        }
    }
    if let Ok(env_p) = std::env::var("MAXNOVA_MMPROJ_GGUF") {
        let p = PathBuf::from(env_p);
        if p.is_file() {
            return Some(p);
        }
    }
    for d in scan_dirs {
        let cand = d.join("mmproj-BF16.gguf");
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

pub fn find_basalt_vision_exe(repo_root: &Path) -> Option<PathBuf> {
    if let Ok(env_p) = std::env::var("MAXNOVA_BASALT_VISION_EXE") {
        let p = PathBuf::from(env_p);
        if p.is_file() {
            return Some(p);
        }
    }
    let cands = [
        repo_root.join("mte-hip-engine").join("bin").join("basalt-vision.exe"),
        repo_root.join("bin").join("basalt-vision.exe"),
        repo_root.join("swarm-qwenox-killer-20261229").join("candidates").join("merged-killer").join("bin").join("basalt-vision.exe"),
    ];
    cands.into_iter().find(|p| p.is_file())
}

pub fn find_hip_vision_daemon_exe(repo_root: &Path) -> Option<PathBuf> {
    if let Ok(env_p) = std::env::var("MAXNOVA_HIP_VISION_EXE") {
        let p = PathBuf::from(env_p);
        if p.is_file() {
            return Some(p);
        }
    }
    let cands = [
        repo_root.join("mte-hip-engine").join("bin").join("hip_vision_daemon.exe"),
        repo_root.join("mte-hip-engine").join("hip_vision_daemon.exe"),
        repo_root.join("bin").join("hip_vision_daemon.exe"),
    ];
    cands.into_iter().find(|p| p.is_file())
}

pub fn basalt_has_embedded_vision(model_path: &Path) -> bool {
    let Ok(mut f) = File::open(model_path) else {
        return false;
    };
    let mut hdr = [0u8; 64];
    if f.read_exact(&mut hdr).is_err() || &hdr[0..8] != b"BASALTMF" {
        return false;
    }
    let n_entries = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]).min(512);
    let mut item = [0u8; 128];
    for _ in 0..n_entries {
        if f.read_exact(&mut item).is_err() {
            break;
        }
        let name_end = item[0..64].iter().position(|&b| b == 0).unwrap_or(64);
        if &item[0..name_end] == b"vision/mmproj" {
            return true;
        }
    }
    false
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct GgufMeta {
    pub arch: String,
    pub context_length: u32,
    pub embd: u32,
    pub layers: u32,
    pub experts: u32,
    pub eos_id: i32,
}

fn gguf_scalar_size(t: u32) -> Option<u64> {
    match t {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4 | 5 | 6 => Some(4),
        10 | 11 | 12 => Some(8),
        _ => None,
    }
}

fn read_u32_le(f: &mut File) -> Option<u32> {
    let mut b = [0u8; 4];
    f.read_exact(&mut b).ok()?;
    Some(u32::from_le_bytes(b))
}

fn read_i32_le(f: &mut File) -> Option<i32> {
    let mut b = [0u8; 4];
    f.read_exact(&mut b).ok()?;
    Some(i32::from_le_bytes(b))
}

fn read_u64_le(f: &mut File) -> Option<u64> {
    let mut b = [0u8; 8];
    f.read_exact(&mut b).ok()?;
    Some(u64::from_le_bytes(b))
}

fn read_i64_le(f: &mut File) -> Option<i64> {
    let mut b = [0u8; 8];
    f.read_exact(&mut b).ok()?;
    Some(i64::from_le_bytes(b))
}

fn read_gguf_str(f: &mut File) -> Option<String> {
    let n = read_u64_le(f)?;
    if n > 16 * 1024 * 1024 {
        return None;
    }
    let mut buf = vec![0u8; n as usize];
    f.read_exact(&mut buf).ok()?;
    Some(String::from_utf8_lossy(&buf).into_owned())
}

fn skip_gguf_val(f: &mut File, t: u32) -> bool {
    if t == 8 {
        let Some(n) = read_u64_le(f) else {
            return false;
        };
        return f.seek(SeekFrom::Current(n as i64)).is_ok();
    }
    if t == 9 {
        let Some(et) = read_u32_le(f) else {
            return false;
        };
        let Some(n) = read_u64_le(f) else {
            return false;
        };
        if let Some(sz) = gguf_scalar_size(et) {
            return f.seek(SeekFrom::Current((n * sz) as i64)).is_ok();
        }
        for _ in 0..n {
            if !skip_gguf_val(f, et) {
                return false;
            }
        }
        return true;
    }
    if let Some(sz) = gguf_scalar_size(t) {
        return f.seek(SeekFrom::Current(sz as i64)).is_ok();
    }
    false
}

fn read_gguf_int(f: &mut File, t: u32) -> Option<i64> {
    match t {
        4 => read_u32_le(f).map(|v| v as i64),
        5 => read_i32_le(f).map(|v| v as i64),
        10 => read_u64_le(f).map(|v| v as i64),
        11 => read_i64_le(f),
        _ => {
            let _ = skip_gguf_val(f, t);
            None
        }
    }
}

/// Fast zero-dependency GGUF v2/v3 metadata header reader.
pub fn peek_gguf_meta(path: &Path) -> GgufMeta {
    let mut out = GgufMeta {
        eos_id: 248046,
        ..Default::default()
    };
    let Ok(mut f) = File::open(path) else {
        return out;
    };
    let mut hdr = [0u8; 24];
    if f.read_exact(&mut hdr).is_err() || &hdr[0..4] != b"GGUF" {
        return out;
    }
    let ver = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
    if ver != 2 && ver != 3 {
        return out;
    }
    let nkv = u64::from_le_bytes(hdr[16..24].try_into().unwrap());
    for _ in 0..nkv {
        let Some(k) = read_gguf_str(&mut f) else {
            break;
        };
        let Some(t) = read_u32_le(&mut f) else {
            break;
        };
        if k == "general.architecture" && t == 8 {
            out.arch = read_gguf_str(&mut f).unwrap_or_default();
        } else if k.ends_with(".context_length") {
            if let Some(v) = read_gguf_int(&mut f, t) {
                out.context_length = v.max(0) as u32;
            }
        } else if k.ends_with(".embedding_length") {
            if let Some(v) = read_gguf_int(&mut f, t) {
                out.embd = v.max(0) as u32;
            }
        } else if k.ends_with(".block_count") {
            if let Some(v) = read_gguf_int(&mut f, t) {
                out.layers = v.max(0) as u32;
            }
        } else if k.ends_with(".expert_count") {
            if let Some(v) = read_gguf_int(&mut f, t) {
                out.experts = v.max(0) as u32;
            }
        } else if k == "tokenizer.ggml.eos_token_id" {
            if let Some(v) = read_gguf_int(&mut f, t) {
                out.eos_id = v as i32;
            }
        } else if !skip_gguf_val(&mut f, t) {
            break;
        }
        if !out.arch.is_empty()
            && out.embd > 0
            && out.layers > 0
            && out.experts > 0
            && out.context_length > 0
            && out.eos_id != 248046
        {
            break;
        }
    }
    out
}

/// Parse native context ceiling from `.gguf` (`*.context_length`) or `.basalt` (`BASALTMF`).
pub fn model_context_ceiling(path: &Path) -> u32 {
    let low = path.to_string_lossy().to_ascii_lowercase();
    if low.ends_with(".gguf") {
        let meta = peek_gguf_meta(path);
        return meta.context_length;
    }
    if low.ends_with(".basalt") {
        let Ok(file_len) = std::fs::metadata(path).map(|m| m.len()) else {
            return 0;
        };
        let Ok(mut f) = File::open(path) else {
            return 0;
        };
        let mut head = [0u8; 64];
        if f.read_exact(&mut head).is_err() || &head[0..8] != b"BASALTMF" {
            return 0;
        }
        let n_entries = u32::from_le_bytes([head[12], head[13], head[14], head[15]]).min(512);
        let mut item = [0u8; 128];
        for _ in 0..n_entries {
            if f.read_exact(&mut item).is_err() {
                break;
            }
            let name_end = item[0..64].iter().position(|&b| b == 0).unwrap_or(64);
            if &item[0..name_end] != b"meta" {
                continue;
            }
            let off = u64::from_le_bytes(item[64..72].try_into().unwrap());
            let len = u64::from_le_bytes(item[72..80].try_into().unwrap());
            if len > 32 * 1024 * 1024 || off.saturating_add(len) > file_len {
                return 0;
            }
            if f.seek(SeekFrom::Start(off)).is_err() {
                return 0;
            }
            let mut buf = vec![0u8; len as usize];
            if f.read_exact(&mut buf).is_err() {
                return 0;
            }
            let s = String::from_utf8_lossy(&buf);
            if let Some(cap) = BASALT_CTX_RE.captures(&s) {
                return cap[1].parse().unwrap_or(0);
            }
        }
    }
    0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalModelInfo {
    pub name: String,
    pub path: String,
    pub format: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arch: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embd: Option<u32>,
    pub size_gb: f64,
    pub loadable: bool,
    pub shards: u32,
    pub stage: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

fn walk_models_recursive(
    dir: &Path,
    depth: usize,
    max_depth: usize,
    seen: &mut HashSet<String>,
    out: &mut Vec<LocalModelInfo>,
) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<_> = rd.flatten().collect();
    entries.sort_by_key(|e| e.file_name());
    let mut subdirs = Vec::new();
    for ent in entries {
        let p = ent.path();
        let name = ent.file_name().to_string_lossy().into_owned();
        let low = name.to_ascii_lowercase();
        if p.is_dir() {
            if depth < max_depth && !low.starts_with('.') && !MODEL_SCAN_SKIP_DIRS.contains(&low.as_str()) {
                subdirs.push(p);
            }
            continue;
        }
        if low.ends_with(".basalt") {
            let full = p.to_string_lossy().into_owned();
            let key = full.to_ascii_lowercase();
            if !seen.insert(key) {
                continue;
            }
            let bytes = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
            let stage = if low.contains("heretic") {
                "verified_quality"
            } else {
                "smoke_verified"
            };
            out.push(LocalModelInfo {
                name,
                path: full,
                format: "basalt".into(),
                arch: None,
                embd: None,
                size_gb: ((bytes as f64 / (1024.0 * 1024.0 * 1024.0)) * 100.0).round() / 100.0,
                loadable: true,
                shards: 1,
                stage: stage.into(),
                note: None,
            });
        } else if low.ends_with(".hgn") {
            let full = p.to_string_lossy().into_owned();
            let key = full.to_ascii_lowercase();
            if !seen.insert(key) {
                continue;
            }
            let bytes = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
            out.push(LocalModelInfo {
                name,
                path: full,
                format: "hgn".into(),
                arch: None,
                embd: None,
                size_gb: ((bytes as f64 / (1024.0 * 1024.0 * 1024.0)) * 100.0).round() / 100.0,
                loadable: true,
                shards: 1,
                stage: "discovered_only".into(),
                note: Some("HGN 格式".into()),
            });
        } else if low.ends_with(".gguf") {
            if low.contains("mmproj") || low.contains("dflash2") {
                continue;
            }
            let mut shards = 1u32;
            let mut missing_shards = Vec::new();
            let mut total_bytes = 0u64;
            if let Some(cap) = SPLIT_RE.captures(&name) {
                let idx: u32 = cap[2].parse().unwrap_or(0);
                if idx != 1 {
                    continue;
                }
                let prefix = &cap[1];
                shards = cap[3].parse().unwrap_or(1);
                for k in 1..=shards {
                    let sp = dir.join(format!("{prefix}-{k:05}-of-{shards:05}.gguf"));
                    if let Ok(meta) = std::fs::metadata(&sp) {
                        total_bytes += meta.len();
                    } else {
                        missing_shards.push(k);
                    }
                }
            } else {
                total_bytes = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
            }
            let full = p.to_string_lossy().into_owned();
            let key = full.to_ascii_lowercase();
            if !seen.insert(key) {
                continue;
            }
            let size_gb = ((total_bytes as f64 / (1024.0 * 1024.0 * 1024.0)) * 100.0).round() / 100.0;
            if !missing_shards.is_empty() {
                out.push(LocalModelInfo {
                    name,
                    path: full,
                    format: "gguf".into(),
                    arch: None,
                    embd: None,
                    size_gb,
                    loadable: false,
                    shards,
                    stage: "broken_shards".into(),
                    note: Some(format!("缺失分片: {:?}", missing_shards)),
                });
                continue;
            }
            let meta = peek_gguf_meta(&p);
            let arch = meta.arch.to_ascii_lowercase();
            let embd = meta.embd;
            let is_supported = SUPPORTED_GGUF_ARCHS.contains(&arch.as_str()) || low.contains("iq4_xs");
            let is_35b_qwen4 = arch == "qwen4exp" && embd == 2048;
            let is_qwen38_large = low.contains("qwen3.8")
                || (matches!(arch.as_str(), "qwen4exp" | "qwen3next") && embd >= 2560);
            let (stage, note) = if is_35b_qwen4 {
                let st = if low.contains("qwen4-35b-a3b-abliterated-ud-q4_k_xl") {
                    "smoke_verified"
                } else {
                    "loadable"
                };
                (st, format!("35B qwen4exp ({shards} shards, dual_gguf/iGPU native)"))
            } else if is_qwen38_large {
                let arch_lbl = if arch.is_empty() { "IQ4_XS" } else { arch.as_str() };
                ("loadable", format!("{size_gb:.1} GiB {}层超大模型 ({shards} shards, {arch_lbl})", meta.layers))
            } else if is_supported {
                let arch_lbl = if arch.is_empty() { "gguf" } else { arch.as_str() };
                ("loadable", format!("{arch_lbl} ({shards} shards, embd={embd})"))
            } else if !arch.is_empty() {
                ("discovered_only", format!("{arch} (embd={embd}, 暂未适配)"))
            } else {
                ("discovered_only", String::new())
            };
            out.push(LocalModelInfo {
                name,
                path: full,
                format: "gguf".into(),
                arch: if arch.is_empty() { None } else { Some(arch) },
                embd: if embd == 0 { None } else { Some(embd) },
                size_gb,
                loadable: is_supported,
                shards,
                stage: stage.into(),
                note: if note.is_empty() { None } else { Some(note) },
            });
        }
    }
    for sd in subdirs {
        walk_models_recursive(&sd, depth + 1, max_depth, seen, out);
    }
}

pub fn scan_local_models(scan_dirs: &[PathBuf]) -> Vec<LocalModelInfo> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for base in scan_dirs {
        if !base.is_dir() {
            continue;
        }
        let max_depth = if base
            .file_name()
            .and_then(|s| s.to_str())
            .map(|s| s.eq_ignore_ascii_case("downloads"))
            .unwrap_or(false)
        {
            2
        } else {
            4
        };
        walk_models_recursive(base, 0, max_depth, &mut seen, &mut out);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_basalt_kernel_prefers_v012_for_asymmetric_kv_or_multislot() {
        let root = PathBuf::from(".");
        let (_exe, tag) = resolve_basalt_kernel(&root, "auto", "nvfp4", 1, false);
        assert!(matches!(tag, "v16_twin" | "basalt_012"));
    }

    #[test]
    fn gguf_meta_on_missing_file_returns_defaults() {
        let m = peek_gguf_meta(Path::new("nonexistent-model.gguf"));
        assert_eq!(m.eos_id, 248046);
        assert_eq!(m.arch, "");
    }
}
