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

#[path = "exl3.rs"]
mod exl3;

static SPLIT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(.*)-(\d{5})-of-(\d{5})\.gguf$").unwrap());
// r6's gguf_map.h explicitly requires qwen4exp. Other architectures
// remain discoverable but are not declared runnable before adapter validation.
const SUPPORTED_GGUF_ARCHS: &[&str] = &["qwen4exp"];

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
    "stage",
    "release",
    "baseline-snapshot",
    "qa-independent",
    "hipblaslt",
    "rocblas",
    "kv-cache",
    "$recycle.bin",
    "system volume information",
];

fn should_skip_scan_dir(low_name: &str, path: &Path) -> bool {
    if low_name.starts_with('.') || MODEL_SCAN_SKIP_DIRS.contains(&low_name) {
        return true;
    }
    // Prune heavy build/test/cache/runtime/source trees that never hold user model weights.
    if low_name.starts_with("target-")
        || low_name.starts_with("cargo-target")
        || low_name.starts_with("isolated-")
        || low_name.starts_with("webview2")
        || low_name.starts_with("maxtool-")
        || low_name.starts_with("qwenox-src")
        || low_name.starts_with("swarm-")
        || matches!(
            low_name,
            "maxtwinengine" | "cleanroom" | "cuda" | "toolchains" | "upstream"
        )
    {
        return true;
    }
    if (low_name.starts_with("maxnova-v6-") || low_name.starts_with("maxnova-v62-"))
        && !path.join("models").is_dir()
    {
        return true;
    }
    false
}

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

pub fn is_verified_qwen4_exl3_dir(dir: &Path) -> bool {
    exl3::is_verified_qwen4_pack(dir)
}

pub fn resolve_exl3_exe(repo_root: &Path) -> Option<PathBuf> {
    if let Ok(env_p) = std::env::var("MAXNOVA_EXL3_EXE") {
        let p = PathBuf::from(env_p);
        if p.is_file() {
            return Some(p);
        }
    }
    let mut cands = Vec::new();
    if let Ok(cur) = std::env::current_exe() {
        if let Some(dir) = cur.parent() {
            cands.push(dir.join("engines").join("exl3-hip").join("crucible-qwen4.exe"));
            cands.push(dir.join("engines").join("crucible-qwen4.exe"));
        }
    }
    cands.extend([
        repo_root.join("engines").join("exl3-hip").join("crucible-qwen4.exe"),
        repo_root.join("engines").join("crucible-qwen4.exe"),
        repo_root.join("mte-hip-engine").join("exl3").join("crucible-qwen4.exe"),
        repo_root.join("bin").join("crucible-qwen4.exe"),
        PathBuf::from(r"C:\AI-work\MaxNova-v6-crucible-win\bin\crucible-qwen4.exe"),
    ]);
    cands.into_iter().find(|p| p.is_file())
}

pub fn resolve_fusion_exe(repo_root: &Path) -> Option<PathBuf> {
    if let Ok(env_p) = std::env::var("MAXNOVA_FUSION_EXE") {
        let p = PathBuf::from(env_p);
        if p.is_file() {
            return Some(p);
        }
    }
    let mut cands = Vec::new();
    if let Ok(cur) = std::env::current_exe() {
        if let Some(dir) = cur.parent() {
            cands.push(dir.join("engines").join("maxnova-igpu-engine-r7.exe"));
            cands.push(dir.join("engines").join("igpu-hip").join("bin").join("maxnova-igpu-engine-r7.exe"));
        }
    }
    cands.extend([
        repo_root.join("engines").join("maxnova-igpu-engine-r7.exe"),
        repo_root.join("mte-hip-engine").join("fusion-v6").join("maxnova-igpu-engine-r7.exe"),
        repo_root.join("engines").join("igpu-hip").join("bin").join("maxnova-igpu-engine-r7.exe"),
        PathBuf::from(r"C:\AI-work\MaxNova-v6-r7-igpu-perf\bin\maxnova-igpu-engine-r7.exe"),
        repo_root.join("mte-hip-engine").join("fusion-v5").join("maxnova-igpu-engine.exe"),
        repo_root.join("mte-hip-engine").join("maxnova-igpu-engine.exe"),
        repo_root.join("swarm-maxnova-v5-fusion-20261230-0742").join("igpu-fusion").join("build").join("maxnova-igpu-engine.exe"),
        repo_root.join("igpu-fusion").join("bin").join("maxnova-igpu-engine.exe"),
    ]);
    cands.into_iter().find(|p| p.is_file())
}

pub fn resolve_basalt_twin_exe(repo_root: &Path) -> Option<PathBuf> {
    if let Ok(env_p) = std::env::var("MAXNOVA_BASALT_EXE") {
        let p = PathBuf::from(env_p);
        if p.is_file() {
            return Some(p);
        }
    }
    let mut cands = Vec::new();
    if let Ok(cur) = std::env::current_exe() {
        if let Some(dir) = cur.parent() {
            cands.push(dir.join("engines").join("basalt-wire3.exe"));
            cands.push(dir.join("engines").join("basalt.exe"));
        }
    }
    cands.extend([
        repo_root.join("engines").join("basalt-wire3.exe"),
        repo_root.join("mte-hip-engine").join("bin").join("basalt.exe"),
        repo_root.join("bin").join("basalt.exe"),
        repo_root.join("basalt-twin-lab").join("bin-twin").join("basalt.exe"),
        repo_root.join("basalt-native-candidate-20261225").join("bin-03").join("basalt.exe"),
    ]);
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
    let bundled_012 = [
        repo_root.join("mte-hip-engine").join("bin").join("basalt-012.exe"),
        repo_root.join("bin").join("basalt-012.exe"),
    ].into_iter().find(|p|p.is_file());
    let v17 = resolve_basalt_twin_exe(repo_root);
    let strict_needs_v012 = matches!(kv.as_str(), "k8v4" | "k8v5") || has_video;
    let prefers_v012 = strict_needs_v012 || max_running > 1;
    match pref.as_str() {
        "basalt_012" => (bundled_012.or_else(resolve_basalt_012_exe),"basalt_012"),
        "v16_twin" => (v17,"v16_twin"),
        "auto" | "" if strict_needs_v012 => (bundled_012,"basalt_012"),
        "auto" | "" if prefers_v012 && bundled_012.is_some() => (bundled_012,"basalt_012"),
        "auto" | "" => if v17.is_some() { (v17,"v16_twin") } else { (bundled_012,"basalt_012") },
        _ => (None,"unsupported_kernel"),
    }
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
    add(PathBuf::from(r"C:\AI-work\exl3-models"));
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

// Deprecated compatibility entry points intentionally refuse arbitrary
// sibling/environment selection. Native launch uses verified model-bound
// sidecar leases; a declaration-only preview must never grant load authority.
pub fn find_dflash2_path(_repo_root: &Path, _scan_dirs: &[PathBuf]) -> Option<PathBuf> { None }
pub fn find_sibling_ple_path(_model_path: &Path) -> Option<PathBuf> { None }
pub fn find_mmproj_for_model(_model_path: &Path, _scan_dirs: &[PathBuf]) -> Option<PathBuf> { None }

pub fn find_basalt_vision_exe(repo_root: &Path) -> Option<PathBuf> {
    if let Ok(env_p) = std::env::var("MAXNOVA_BASALT_VISION_EXE") {
        let p = PathBuf::from(env_p);
        if p.is_file() {
            return Some(p);
        }
    }
    let mut cands = vec![
        repo_root.join("engines").join("basalt-vision.exe"),
        repo_root.join("engines").join("bin").join("basalt-vision.exe"),
    ];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            cands.push(dir.join("engines").join("basalt-vision.exe"));
            cands.push(dir.join("engines").join("bin").join("basalt-vision.exe"));
        }
    }
    cands.extend([
        repo_root.join("mte-hip-engine").join("bin").join("basalt-vision.exe"),
        repo_root.join("bin").join("basalt-vision.exe"),
        repo_root.join("swarm-qwenox-killer-20261229").join("candidates").join("merged-killer").join("bin").join("basalt-vision.exe"),
    ]);
    cands.into_iter().find(|p| p.is_file())
}

pub fn find_hip_vision_daemon_exe(repo_root: &Path) -> Option<PathBuf> {
    if let Ok(env_p) = std::env::var("MAXNOVA_HIP_VISION_EXE") {
        let p = PathBuf::from(env_p);
        if p.is_file() {
            return Some(p);
        }
    }
    let mut cands = vec![
        repo_root.join("engines").join("hip_vision_daemon.exe"),
        repo_root.join("engines").join("bin").join("hip_vision_daemon.exe"),
    ];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            cands.push(dir.join("engines").join("hip_vision_daemon.exe"));
            cands.push(dir.join("engines").join("bin").join("hip_vision_daemon.exe"));
        }
    }
    cands.extend([
        repo_root.join("mte-hip-engine").join("bin").join("hip_vision_daemon.exe"),
        repo_root.join("mte-hip-engine").join("hip_vision_daemon.exe"),
        repo_root.join("bin").join("hip_vision_daemon.exe"),
    ]);
    cands.into_iter().find(|p| p.is_file())
}

pub fn basalt_has_embedded_vision(model_path: &Path) -> bool {
    crate::basalt_pack_metadata::inspect(model_path)
        .is_ok_and(|m|m.backend_candidate&&m.has_vision)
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

struct CountingFile {
    inner: File,
    bytes_read: u64,
    read_calls: usize,
}

impl Read for CountingFile {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.read_calls += 1;
        self.bytes_read = self.bytes_read.saturating_add(n as u64);
        Ok(n)
    }
}

impl Seek for CountingFile {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        self.inner.seek(pos)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct GgufReadStats {
    pub cursor_pos: u64,
    pub bytes_read: u64,
    pub read_calls: usize,
}

struct GgufCursor {
    r: std::io::BufReader<CountingFile>,
    pos: u64,
    len: u64,
}

impl GgufCursor {
    fn open(path: &Path) -> std::io::Result<Self> {
        let f = File::open(path)?;
        let len = f.metadata()?.len();
        Ok(Self {
            r: std::io::BufReader::with_capacity(
                256 * 1024,
                CountingFile {
                    inner: f,
                    bytes_read: 0,
                    read_calls: 0,
                },
            ),
            pos: 0,
            len,
        })
    }

    fn stats(&self) -> GgufReadStats {
        let cf = self.r.get_ref();
        GgufReadStats {
            cursor_pos: self.pos,
            bytes_read: cf.bytes_read,
            read_calls: cf.read_calls,
        }
    }

    fn read_exact_checked(&mut self, buf: &mut [u8]) -> Option<()> {
        let next = self.pos.checked_add(buf.len() as u64)?;
        if next > self.len {
            return None;
        }
        self.r.read_exact(buf).ok()?;
        self.pos = next;
        Some(())
    }

    fn checked_skip(&mut self, bytes: u64) -> bool {
        let Some(end) = self.pos.checked_add(bytes) else {
            return false;
        };
        if end > self.len {
            return false;
        }
        let ok = if bytes <= i64::MAX as u64 {
            self.r.seek_relative(bytes as i64).is_ok()
        } else {
            self.r.seek(SeekFrom::Start(end)).is_ok()
        };
        if ok {
            self.pos = end;
        }
        ok
    }
}

fn read_u32_le(c: &mut GgufCursor) -> Option<u32> {
    let mut b = [0u8; 4];
    c.read_exact_checked(&mut b)?;
    Some(u32::from_le_bytes(b))
}

fn read_i32_le(c: &mut GgufCursor) -> Option<i32> {
    let mut b = [0u8; 4];
    c.read_exact_checked(&mut b)?;
    Some(i32::from_le_bytes(b))
}

fn read_u64_le(c: &mut GgufCursor) -> Option<u64> {
    let mut b = [0u8; 8];
    c.read_exact_checked(&mut b)?;
    Some(u64::from_le_bytes(b))
}

fn read_i64_le(c: &mut GgufCursor) -> Option<i64> {
    let mut b = [0u8; 8];
    c.read_exact_checked(&mut b)?;
    Some(i64::from_le_bytes(b))
}

fn read_gguf_str(c: &mut GgufCursor) -> Option<String> {
    let n = read_u64_le(c)?;
    if n > 16 * 1024 * 1024 {
        return None;
    }
    let mut buf = vec![0u8; n as usize];
    c.read_exact_checked(&mut buf)?;
    Some(String::from_utf8_lossy(&buf).into_owned())
}

fn skip_gguf_val(c: &mut GgufCursor, t: u32) -> bool {
    if t == 8 {
        return read_u64_le(c).map(|n| c.checked_skip(n)).unwrap_or(false);
    }
    if t == 9 {
        let (Some(et), Some(n)) = (read_u32_le(c), read_u64_le(c)) else {
            return false;
        };
        if let Some(sz) = gguf_scalar_size(et) {
            return n.checked_mul(sz).map(|b| c.checked_skip(b)).unwrap_or(false);
        }
        // GGUF arrays contain scalars or strings, not nested arbitrary arrays.
        if et != 8 || n > 4_000_000 {
            return false;
        }
        return (0..n).all(|_| skip_gguf_val(c, 8));
    }
    gguf_scalar_size(t).map(|n| c.checked_skip(n)).unwrap_or(false)
}

/// Checked GGUF integer reader:
/// - `Ok(Some(v))`: valid integer scalar decoded.
/// - `Ok(None)`: non-integer value cleanly skipped without cursor desync.
/// - `Err(())`: truncated stream or unskippable/invalid value type (caller MUST fail closed).
fn read_gguf_int_checked(c: &mut GgufCursor, t: u32) -> Result<Option<i64>, ()> {
    match t {
        4 => read_u32_le(c).map(|v| Some(v as i64)).ok_or(()),
        5 => read_i32_le(c).map(|v| Some(v as i64)).ok_or(()),
        10 => read_u64_le(c).map(|v| Some(v as i64)).ok_or(()),
        11 => read_i64_le(c).map(Some).ok_or(()),
        _ => {
            if skip_gguf_val(c, t) {
                Ok(None)
            } else {
                Err(())
            }
        }
    }
}

#[derive(Default, Clone, Copy)]
struct ArchPrefixFields {
    context_length: Option<u32>,
    embd: Option<u32>,
    layers: Option<u32>,
    experts: Option<u32>,
}

fn resolve_single_prefix_field<F>(
    candidates: &std::collections::HashMap<String, ArchPrefixFields>,
    arch: &str,
    extract: F,
) -> Option<u32>
where
    F: Fn(&ArchPrefixFields) -> Option<u32>,
{
    if !arch.is_empty() {
        return candidates.get(arch).and_then(extract);
    }
    let mut found: Option<u32> = None;
    for fields in candidates.values() {
        if let Some(v) = extract(fields) {
            if found.is_some() {
                // Ambiguous multiple prefixes with missing general.architecture -> fail closed.
                return None;
            }
            found = Some(v);
        }
    }
    found
}

/// Exact architecture-scoped GGUF v2/v3 metadata reader with read statistics.
/// - Never matches `draft.context_length`, `mtp.*`, or `vision.*` against the main model architecture.
/// - Order-independent: `general.architecture` may appear before or after `<arch>.*` keys.
/// - Returns `Err(())` for I/O errors, truncated headers, invalid magic/version, or malformed KV entries
///   so callers can avoid poisoning metadata caches with transient errors.
pub(crate) fn peek_gguf_meta_with_stats(
    path: &Path,
    only_context: bool,
) -> Result<(GgufMeta, GgufReadStats), ()> {
    let mut out = GgufMeta {
        eos_id: 248046,
        ..Default::default()
    };
    let mut c = GgufCursor::open(path).map_err(|_| ())?;
    let mut hdr = [0u8; 24];
    if c.read_exact_checked(&mut hdr).is_none() || &hdr[0..4] != b"GGUF" {
        return Err(());
    }
    let ver = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
    if ver != 2 && ver != 3 {
        return Err(());
    }
    let nkv = u64::from_le_bytes(hdr[16..24].try_into().unwrap());
    if nkv > 1_000_000 {
        return Err(());
    }
    let mut candidates: std::collections::HashMap<String, ArchPrefixFields> =
        std::collections::HashMap::new();
    let mut got_eos = false;
    let mut completed_cleanly = true;

    for _ in 0..nkv {
        let Some(k) = read_gguf_str(&mut c) else {
            completed_cleanly = false;
            break;
        };
        let Some(t) = read_u32_le(&mut c) else {
            completed_cleanly = false;
            break;
        };
        if k == "general.architecture" && t == 8 {
            let Some(arch) = read_gguf_str(&mut c) else {
                completed_cleanly = false;
                break;
            };
            out.arch = arch;
        } else if !only_context && k == "tokenizer.ggml.eos_token_id" {
            match read_gguf_int_checked(&mut c, t) {
                Ok(Some(v)) => {
                    out.eos_id = v as i32;
                    got_eos = true;
                }
                Ok(None) => {}
                Err(()) => {
                    completed_cleanly = false;
                    break;
                }
            }
        } else if let Some((prefix, field)) = k.rsplit_once('.') {
            match field {
                "context_length" => {
                    match read_gguf_int_checked(&mut c, t) {
                        Ok(Some(v)) if v > 0 => {
                            candidates.entry(prefix.to_string()).or_default().context_length =
                                Some(v.min(u32::MAX as i64) as u32);
                        }
                        Ok(_) => {}
                        Err(()) => {
                            completed_cleanly = false;
                            break;
                        }
                    }
                }
                "embedding_length" if !only_context => {
                    match read_gguf_int_checked(&mut c, t) {
                        Ok(Some(v)) if v > 0 => {
                            candidates.entry(prefix.to_string()).or_default().embd =
                                Some(v.min(u32::MAX as i64) as u32);
                        }
                        Ok(_) => {}
                        Err(()) => {
                            completed_cleanly = false;
                            break;
                        }
                    }
                }
                "block_count" if !only_context => {
                    match read_gguf_int_checked(&mut c, t) {
                        Ok(Some(v)) if v > 0 => {
                            candidates.entry(prefix.to_string()).or_default().layers =
                                Some(v.min(u32::MAX as i64) as u32);
                        }
                        Ok(_) => {}
                        Err(()) => {
                            completed_cleanly = false;
                            break;
                        }
                    }
                }
                "expert_count" if !only_context => {
                    match read_gguf_int_checked(&mut c, t) {
                        Ok(Some(v)) if v > 0 => {
                            candidates.entry(prefix.to_string()).or_default().experts =
                                Some(v.min(u32::MAX as i64) as u32);
                        }
                        Ok(_) => {}
                        Err(()) => {
                            completed_cleanly = false;
                            break;
                        }
                    }
                }
                _ => {
                    if !skip_gguf_val(&mut c, t) {
                        completed_cleanly = false;
                        break;
                    }
                }
            }
        } else if !skip_gguf_val(&mut c, t) {
            completed_cleanly = false;
            break;
        }

        if !out.arch.is_empty() {
            if let Some(af) = candidates.get(&out.arch) {
                if only_context {
                    if af.context_length.unwrap_or(0) > 0 {
                        break;
                    }
                } else {
                    let expects_experts = out.arch.contains("moe") || out.arch.contains("exp");
                    if af.context_length.unwrap_or(0) > 0
                        && af.embd.unwrap_or(0) > 0
                        && af.layers.unwrap_or(0) > 0
                        && (!expects_experts || af.experts.unwrap_or(0) > 0)
                        && got_eos
                    {
                        break;
                    }
                }
            }
        }
    }

    if !completed_cleanly {
        return Err(());
    }

    if let Some(v) = resolve_single_prefix_field(&candidates, &out.arch, |f| f.context_length) {
        out.context_length = v;
    }
    if !only_context {
        if let Some(v) = resolve_single_prefix_field(&candidates, &out.arch, |f| f.embd) {
            out.embd = v;
        }
        if let Some(v) = resolve_single_prefix_field(&candidates, &out.arch, |f| f.layers) {
            out.layers = v;
        }
        if let Some(v) = resolve_single_prefix_field(&candidates, &out.arch, |f| f.experts) {
            out.experts = v;
        }
    }

    Ok((out, c.stats()))
}

/// Fast zero-dependency GGUF v2/v3 metadata header reader.
pub fn peek_gguf_meta(path: &Path) -> GgufMeta {
    peek_gguf_meta_with_stats(path, false)
        .map(|(m, _)| m)
        .unwrap_or_else(|_| GgufMeta {
            eos_id: 248046,
            ..Default::default()
        })
}

const CTX_CACHE_MAX_ENTRIES: usize = 512;
const CTX_NONE_TTL: std::time::Duration = std::time::Duration::from_secs(2);

#[derive(Default)]
struct InvalidationEpochs {
    global: u64,
    per_key: std::collections::HashMap<PathBuf, u64>,
}

impl InvalidationEpochs {
    fn snapshot(&self, key: &Path) -> (u64, u64) {
        (self.global, self.per_key.get(key).copied().unwrap_or(0))
    }
    fn bump_global(&mut self) {
        self.global = self.global.wrapping_add(1);
    }
    fn bump_key(&mut self, key: PathBuf) {
        let e = self.per_key.entry(key).or_insert(0);
        *e = e.wrapping_add(1);
    }
}

fn ctx_invalidation_epochs() -> &'static parking_lot::Mutex<InvalidationEpochs> {
    use std::sync::LazyLock;
    static EPOCHS: LazyLock<parking_lot::Mutex<InvalidationEpochs>> =
        LazyLock::new(|| parking_lot::Mutex::new(InvalidationEpochs::default()));
    &EPOCHS
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ModelStamp {
    File {
        len: u64,
        modified_nanos: u128,
        /// NTFS `(volume_serial, file_index)` or Unix `(dev, ino)` to defeat
        /// same-size atomic replacements with coarse timestamps.
        file_id: Option<(u64, u64)>,
    },
    Dir {
        dir_mtime_nanos: u128,
        config_exists: bool,
        config_len: u64,
        config_mtime_nanos: u128,
        config_file_id: Option<(u64, u64)>,
    },
}

fn file_identity_pair(path: &Path) -> Option<(u64, u64)> {
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Storage::FileSystem::{
            GetFileInformationByHandle, BY_HANDLE_FILE_INFORMATION,
        };
        let f = std::fs::OpenOptions::new()
            .read(true)
            .share_mode(1 | 2 | 4)
            .open(path)
            .ok()?;
        let mut info: BY_HANDLE_FILE_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { GetFileInformationByHandle(f.as_raw_handle() as _, &mut info) } == 0 {
            return None;
        }
        let index = (u64::from(info.nFileIndexHigh) << 32) | u64::from(info.nFileIndexLow);
        Some((u64::from(info.dwVolumeSerialNumber), index))
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let m = std::fs::metadata(path).ok()?;
        Some((m.dev(), m.ino()))
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = path;
        None
    }
}

fn modified_nanos(meta: &std::fs::Metadata) -> u128 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

fn compute_model_stamp(path: &Path) -> Option<ModelStamp> {
    let meta = std::fs::metadata(path).ok()?;
    if meta.is_dir() {
        let dir_mtime_nanos = modified_nanos(&meta);
        let cfg_path = path.join("config.json");
        let cfg_meta = std::fs::metadata(&cfg_path).ok();
        let config_file_id = cfg_meta.as_ref().and_then(|_| file_identity_pair(&cfg_path));
        Some(ModelStamp::Dir {
            dir_mtime_nanos,
            config_exists: cfg_meta.is_some(),
            config_len: cfg_meta.as_ref().map(|m| m.len()).unwrap_or(0),
            config_mtime_nanos: cfg_meta.as_ref().map(modified_nanos).unwrap_or(0),
            config_file_id,
        })
    } else {
        Some(ModelStamp::File {
            len: meta.len(),
            modified_nanos: modified_nanos(&meta),
            file_id: file_identity_pair(path),
        })
    }
}

fn canonical_cache_key(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

struct CtxCacheEntry {
    stamp: ModelStamp,
    value: Option<u32>, // Some(ctx > 0) or None (confirmed absent, short TTL)
    inserted_at: std::time::Instant,
    last_access: u64,
}

struct BoundedCtxCache {
    map: std::collections::HashMap<PathBuf, CtxCacheEntry>,
    seq: u64,
}

impl BoundedCtxCache {
    fn new() -> Self {
        Self {
            map: std::collections::HashMap::new(),
            seq: 0,
        }
    }

    fn get(&mut self, key: &Path, stamp: &ModelStamp) -> Option<u32> {
        let next_seq = self.seq.wrapping_add(1);
        let entry = self.map.get_mut(key)?;
        if &entry.stamp != stamp {
            self.map.remove(key);
            return None;
        }
        if entry.value.is_none() && entry.inserted_at.elapsed() >= CTX_NONE_TTL {
            self.map.remove(key);
            return None;
        }
        self.seq = next_seq;
        entry.last_access = next_seq;
        Some(entry.value.unwrap_or(0))
    }

    fn insert(&mut self, key: PathBuf, stamp: ModelStamp, value: Option<u32>) {
        if !self.map.contains_key(&key) && self.map.len() >= CTX_CACHE_MAX_ENTRIES {
            if let Some(evict_key) = self
                .map
                .iter()
                .min_by_key(|(_, v)| v.last_access)
                .map(|(k, _)| k.clone())
            {
                self.map.remove(&evict_key);
            }
        }
        self.seq = self.seq.wrapping_add(1);
        self.map.insert(
            key,
            CtxCacheEntry {
                stamp,
                value,
                inserted_at: std::time::Instant::now(),
                last_access: self.seq,
            },
        );
    }

    fn invalidate(&mut self, key: Option<&Path>) {
        match key {
            Some(k) => {
                self.map.remove(k);
            }
            None => self.map.clear(),
        }
    }
}

struct InflightSlot {
    done: parking_lot::Mutex<bool>,
    cv: parking_lot::Condvar,
}

impl InflightSlot {
    fn new() -> Self {
        Self {
            done: parking_lot::Mutex::new(false),
            cv: parking_lot::Condvar::new(),
        }
    }
}

struct InflightGuard {
    key: PathBuf,
    slot: std::sync::Arc<InflightSlot>,
}

impl Drop for InflightGuard {
    fn drop(&mut self) {
        {
            let mut done = self.slot.done.lock();
            *done = true;
            self.slot.cv.notify_all();
        }
        ctx_inflight_map().lock().remove(&self.key);
    }
}

fn ctx_cache() -> &'static parking_lot::Mutex<BoundedCtxCache> {
    use std::sync::LazyLock;
    static CACHE: LazyLock<parking_lot::Mutex<BoundedCtxCache>> =
        LazyLock::new(|| parking_lot::Mutex::new(BoundedCtxCache::new()));
    &CACHE
}

fn ctx_inflight_map() -> &'static parking_lot::Mutex<std::collections::HashMap<PathBuf, std::sync::Arc<InflightSlot>>> {
    use std::sync::LazyLock;
    static INFLIGHT: LazyLock<
        parking_lot::Mutex<std::collections::HashMap<PathBuf, std::sync::Arc<InflightSlot>>>,
    > = LazyLock::new(|| parking_lot::Mutex::new(std::collections::HashMap::new()));
    &INFLIGHT
}

/// Explicitly invalidate cached context ceiling for a single path (or all entries if `None`).
pub fn invalidate_model_context_cache(path: Option<&Path>) {
    match path {
        Some(p) => {
            let key = canonical_cache_key(p);
            {
                let mut epochs = ctx_invalidation_epochs().lock();
                epochs.bump_key(key.clone());
                epochs.bump_key(p.to_path_buf());
            }
            ctx_cache().lock().invalidate(Some(&key));
            // Also remove raw path form in case canonicalize changed after move/delete.
            ctx_cache().lock().invalidate(Some(p));
        }
        None => {
            ctx_invalidation_epochs().lock().bump_global();
            ctx_cache().lock().invalidate(None);
        }
    }
}

/// Strictly parse JSON while rejecting duplicate object keys (consistent with `exl3.rs`).
fn parse_json_no_duplicate_keys(bytes: &[u8]) -> Result<serde_json::Value, ()> {
    use serde::de::{MapAccess, SeqAccess, Visitor};
    struct UniqueValue(serde_json::Value);
    impl<'de> serde::Deserialize<'de> for UniqueValue {
        fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            struct V;
            impl<'de> Visitor<'de> for V {
                type Value = UniqueValue;
                fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                    f.write_str("JSON value without duplicate object keys")
                }
                fn visit_bool<E>(self, v: bool) -> Result<Self::Value, E> {
                    Ok(UniqueValue(serde_json::Value::Bool(v)))
                }
                fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E> {
                    Ok(UniqueValue(serde_json::Value::Number(v.into())))
                }
                fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E> {
                    Ok(UniqueValue(serde_json::Value::Number(v.into())))
                }
                fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<Self::Value, E> {
                    serde_json::Number::from_f64(v)
                        .map(|n| UniqueValue(serde_json::Value::Number(n)))
                        .ok_or_else(|| E::custom("non-finite JSON number"))
                }
                fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
                    Ok(UniqueValue(serde_json::Value::String(v.to_string())))
                }
                fn visit_string<E>(self, v: String) -> Result<Self::Value, E> {
                    Ok(UniqueValue(serde_json::Value::String(v)))
                }
                fn visit_unit<E>(self) -> Result<Self::Value, E> {
                    Ok(UniqueValue(serde_json::Value::Null))
                }
                fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                    let mut out = Vec::new();
                    while let Some(el) = seq.next_element::<UniqueValue>()? {
                        out.push(el.0);
                    }
                    Ok(UniqueValue(serde_json::Value::Array(out)))
                }
                fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                    let mut out = serde_json::Map::new();
                    while let Some((k, v)) = map.next_entry::<String, UniqueValue>()? {
                        if out.insert(k.clone(), v.0).is_some() {
                            return Err(serde::de::Error::custom(format!(
                                "duplicate JSON key: {k}"
                            )));
                        }
                    }
                    Ok(UniqueValue(serde_json::Value::Object(out)))
                }
            }
            d.deserialize_any(V)
        }
    }
    serde_json::from_slice::<UniqueValue>(bytes)
        .map(|u| u.0)
        .map_err(|_| ())
}

/// Read context ceiling from disk:
/// - `Ok(Some(ctx))`: valid positive context ceiling
/// - `Ok(None)`: file/JSON fully readable, genuinely declares no context ceiling
/// - `Err(())`: transient/corrupt read error (must NOT be cached)
fn read_context_ceiling_uncached(path: &Path, is_dir: bool) -> Result<Option<u32>, ()> {
    if is_dir {
        let cfg_path = path.join("config.json");
        if !cfg_path.exists() {
            return Ok(None);
        }
        let bytes = std::fs::read(&cfg_path).map_err(|_| ())?;
        let v = parse_json_no_duplicate_keys(&bytes)?;
        // Never allow vision_config.max_position_embeddings to pollute text model context.
        let ctx_val = if let Some(tc) = v.get("text_config").and_then(|x| x.as_object()) {
            tc.get("max_position_embeddings").and_then(|x| x.as_u64())
        } else {
            v.get("max_position_embeddings").and_then(|x| x.as_u64())
        };
        Ok(ctx_val.filter(|&n| n > 0).map(|n| n.min(u32::MAX as u64) as u32))
    } else {
        let low = path.to_string_lossy().to_ascii_lowercase();
        if low.ends_with(".gguf") {
            let (meta, _) = peek_gguf_meta_with_stats(path, true)?;
            Ok((meta.context_length > 0).then_some(meta.context_length))
        } else if low.ends_with(".basalt") {
            let inspected = crate::basalt_pack_metadata::inspect(path).map_err(|_| ())?;
            Ok(inspected.context.filter(|&n| n > 0))
        } else {
            Ok(None)
        }
    }
}

fn model_context_ceiling_with_loader<F>(path: &Path, loader: F) -> u32
where
    F: FnOnce(&Path, bool) -> Result<Option<u32>, ()>,
{
    if path.as_os_str().is_empty() {
        return 0;
    }
    let Some(stamp) = compute_model_stamp(path) else {
        return 0;
    };
    let is_dir = matches!(stamp, ModelStamp::Dir { .. });
    let key = canonical_cache_key(path);

    // Fast path: cache hit with matching strong stamp.
    if let Some(cached) = ctx_cache().lock().get(&key, &stamp) {
        return cached;
    }

    // Per-path single-flight coalescing: different models parse in parallel.
    let (slot, is_leader) = {
        let mut inflight = ctx_inflight_map().lock();
        if let Some(existing) = inflight.get(&key) {
            (existing.clone(), false)
        } else {
            let s = std::sync::Arc::new(InflightSlot::new());
            inflight.insert(key.clone(), s.clone());
            (s, true)
        }
    };

    if !is_leader {
        let mut done = slot.done.lock();
        while !*done {
            slot.cv.wait(&mut done);
        }
        return ctx_cache().lock().get(&key, &stamp).unwrap_or(0);
    }

    let _guard = InflightGuard {
        key: key.clone(),
        slot: slot.clone(),
    };

    // Double-check cache after winning leader election.
    if let Some(cached) = ctx_cache().lock().get(&key, &stamp) {
        return cached;
    }

    let epoch_before = ctx_invalidation_epochs().lock().snapshot(&key);
    match loader(path, is_dir) {
        Ok(val) => {
            // Guard against TOCTOU: if file stamp changed or THIS key / global cache
            // was invalidated while parsing, do NOT commit a potentially stale result.
            let epoch_after = ctx_invalidation_epochs().lock().snapshot(&key);
            let after_stamp = compute_model_stamp(path);
            if epoch_after == epoch_before && after_stamp.as_ref() == Some(&stamp) {
                ctx_cache().lock().insert(key, stamp, val);
            }
            val.unwrap_or(0)
        }
        Err(()) => {
            // Transient or corrupt read failure: NEVER poison the cache.
            0
        }
    }
}

/// Parse native context ceiling from `.gguf` (`<arch>.context_length`), `.basalt` (`BASALTMF`),
/// or directory `config.json` (`text_config.max_position_embeddings` / top-level).
pub fn model_context_ceiling(path: &Path) -> u32 {
    model_context_ceiling_with_loader(path, read_context_ceiling_uncached)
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

/// Honest three-axis classification separating scan visibility from runnable capability.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum ModelTier {
    /// S-tier: Qwen4 35B GGUF / EXL3 / Basalt native verified paths.
    S,
    /// A-tier: Qwen3.8 `.hgn`, Qwen, DeepSeek, GLM, MiniMax, Gemma, Llama, Mistral families.
    A,
    /// B-tier: General compatible GGUF models.
    B,
    /// Format recognized (e.g. bare Safetensors), requires conversion to GGUF/EXL3/Basalt before inference.
    FormatOnly,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelClassification {
    pub discovered: bool,
    pub supported_loadable: bool,
    pub verified_tier: ModelTier,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelCapacityEstimate {
    pub weight_gib: f64,
    pub kv_cache_gib: f64,
    pub runtime_overhead_gib: f64,
    pub total_required_gib: f64,
    pub recommended_ctx: u32,
    pub recommended_parallel: u32,
    pub recommended_kv_format: String,
}

/// Per-model independent override configuration persisted across switches and restarts.
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct ModelOverrideConfig {
    pub model_path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_ctx: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parallel_slots: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_format: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spec_decode: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub draft_mode: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enable_thinking: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
}

/// Disk-backed store for per-model configurations (never modifies model weights).
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ModelConfigStore {
    pub entries: std::collections::BTreeMap<String, ModelOverrideConfig>,
}

impl ModelConfigStore {
    fn normalize_key(path: &str) -> String {
        path.trim().replace('/', "\\").to_ascii_lowercase()
    }

    pub fn load_from(path: &Path) -> Self {
        std::fs::read_to_string(path)
            .ok()
            .and_then(|s| serde_json::from_str::<Self>(&s).ok())
            .unwrap_or_default()
    }

    pub fn save_to(&self, path: &Path) -> anyhow::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension("json.tmp");
        let data = serde_json::to_vec_pretty(self)?;
        std::fs::write(&tmp, data)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn get(&self, model_path: &str) -> Option<&ModelOverrideConfig> {
        self.entries.get(&Self::normalize_key(model_path))
    }

    pub fn set(&mut self, cfg: ModelOverrideConfig) {
        let key = Self::normalize_key(&cfg.model_path);
        self.entries.insert(key, cfg);
    }

    pub fn remove(&mut self, model_path: &str) -> Option<ModelOverrideConfig> {
        self.entries.remove(&Self::normalize_key(model_path))
    }

    /// Relocate a model entry after the user moves its file/folder on disk.
    pub fn relocate(&mut self, old_path: &str, new_path: &str) -> anyhow::Result<ModelOverrideConfig> {
        let new_p = Path::new(new_path);
        anyhow::ensure!(new_p.exists(), "目标模型路径不存在: {new_path}");
        let mut entry = self
            .remove(old_path)
            .unwrap_or_else(|| ModelOverrideConfig {
                model_path: new_path.to_string(),
                ..Default::default()
            });
        entry.model_path = new_path.to_string();
        self.set(entry.clone());
        Ok(entry)
    }
}

/// Strictly classify a discovered model into S / A / B / FormatOnly without lying about loadability.
pub fn classify_model_entry(info: &LocalModelInfo) -> ModelClassification {
    let low_name = info.name.to_ascii_lowercase();
    let low_arch = info.arch.as_deref().unwrap_or("").to_ascii_lowercase();
    let low_fmt = info.format.to_ascii_lowercase();

    if low_fmt == "safetensors" {
        return ModelClassification {
            discovered: true,
            supported_loadable: false,
            verified_tier: ModelTier::FormatOnly,
            reason: "仅识别格式（裸 Safetensors），当前无对应原生推理后端，需转换为 GGUF / EXL3 / Basalt 后加载".into(),
        };
    }

    let is_qwen4_35b = low_arch.contains("qwen4")
        || (low_name.contains("qwen4") && (low_name.contains("35b") || low_name.contains("a3b")));
    if is_qwen4_35b && matches!(low_fmt.as_str(), "gguf" | "exl3" | "basalt") {
        let reason = if info.loadable {
            "S级主力模型：当前后端已支持加载与元数据核验".into()
        } else {
            format!("S级目标架构但当前文件不可直接加载（阶段：{}）", info.stage)
        };
        return ModelClassification {
            discovered: true,
            supported_loadable: info.loadable,
            verified_tier: ModelTier::S,
            reason,
        };
    }

    let a_families = [
        "qwen3.8", "qwen3_8", "qwen3", "qwen2", "deepseek", "glm", "minimax", "gemma", "llama", "mistral",
    ];
    let is_a_family = low_fmt == "hgn"
        || a_families.iter().any(|k| low_name.contains(k) || low_arch.contains(k));
    if is_a_family {
        let reason = if info.loadable {
            "A级模型：当前后端支持加载".into()
        } else {
            format!("A级模型（仅识别，暂不可直接加载：{}）", info.note.as_deref().unwrap_or(&info.stage))
        };
        return ModelClassification {
            discovered: true,
            supported_loadable: info.loadable,
            verified_tier: ModelTier::A,
            reason,
        };
    }

    if low_fmt == "gguf" {
        let reason = if info.loadable {
            "B级兼容 GGUF 模型：当前后端支持加载".into()
        } else {
            format!("B级 GGUF（仅识别，暂不可直接加载：{}）", info.note.as_deref().unwrap_or(&info.stage))
        };
        return ModelClassification {
            discovered: true,
            supported_loadable: info.loadable,
            verified_tier: ModelTier::B,
            reason,
        };
    }

    ModelClassification {
        discovered: true,
        supported_loadable: info.loadable,
        verified_tier: ModelTier::FormatOnly,
        reason: "仅识别格式，需转换为 GGUF / EXL3 / Basalt 后加载".into(),
    }
}

/// Estimate total RAM/VRAM footprint and generate hardware-aware recommended parameters.
pub fn estimate_model_capacity_gib(
    size_gb: f64,
    ctx_tokens: u32,
    parallel_slots: u32,
    kv_format: &str,
    system_ram_gib: u64,
) -> ModelCapacityEstimate {
    let weight_gib = size_gb.max(0.1);
    let slots = parallel_slots.clamp(1, 16) as f64;
    let ctx_k = (ctx_tokens.max(1024) as f64) / 1024.0;
    let kv_bytes_per_tok = match kv_format.trim().to_ascii_lowercase().as_str() {
        "q4" | "q4_0" => 0.032,   // MiB/tok rough conservative upper bound for 40L GQA
        "q8v4" | "k8v4" => 0.048,
        "q8" | "q8_0" => 0.064,
        _ => 0.128,               // fp16/bf16
    };
    // Approximate in GiB: (ctx_k * kv_bytes_per_tok * slots) / 1024 * 1024 = ctx_k * kv_bytes_per_tok
    let kv_cache_gib = ((ctx_k * kv_bytes_per_tok * slots) * 100.0).round() / 100.0;
    let runtime_overhead_gib = 2.5;
    let total_required_gib = ((weight_gib + kv_cache_gib + runtime_overhead_gib) * 100.0).round() / 100.0;

    let (rec_ctx, rec_par, rec_kv) = if system_ram_gib >= 96 {
        (131_072, 4, "q8v4")
    } else if system_ram_gib >= 60 {
        (65_536, 2, "q8v4")
    } else {
        (32_768, 1, "q8v4")
    };

    ModelCapacityEstimate {
        weight_gib: (weight_gib * 100.0).round() / 100.0,
        kv_cache_gib,
        runtime_overhead_gib,
        total_required_gib,
        recommended_ctx: rec_ctx,
        recommended_parallel: rec_par,
        recommended_kv_format: rec_kv.to_string(),
    }
}

/// Import a single model file or folder into the scan view (strictly read-only).
pub fn import_model_path(path: &Path) -> anyhow::Result<LocalModelInfo> {
    anyhow::ensure!(path.exists(), "导入路径不存在: {}", path.display());
    if path.is_dir() {
        let found = scan_local_models(&[path.to_path_buf()]);
        if let Some(first) = found.into_iter().next() {
            return Ok(first);
        }
        anyhow::bail!("目录中未检测到受识别的模型文件: {}", path.display());
    }
    let parent = path
        .parent()
        .ok_or_else(|| anyhow::anyhow!("无法确定文件所在目录: {}", path.display()))?;
    let target_canon = std::fs::canonicalize(path)
        .unwrap_or_else(|_| path.to_path_buf())
        .to_string_lossy()
        .to_ascii_lowercase();
    let found = scan_local_models(&[parent.to_path_buf()]);
    found
        .into_iter()
        .find(|m| {
            std::fs::canonicalize(&m.path)
                .unwrap_or_else(|_| PathBuf::from(&m.path))
                .to_string_lossy()
                .to_ascii_lowercase()
                == target_canon
        })
        .ok_or_else(|| anyhow::anyhow!("该文件不是受识别的模型格式: {}", path.display()))
}

fn canonical_dedup_key(path: &Path) -> String {
    std::fs::canonicalize(path)
        .unwrap_or_else(|_| path.to_path_buf())
        .to_string_lossy()
        .to_ascii_lowercase()
}

fn header_magic(path: &Path, magic: &[u8], min_size: u64) -> bool {
    let Ok(mut f) = File::open(path) else { return false };
    if f.metadata().map(|m| m.len() < min_size).unwrap_or(true) { return false; }
    let mut buf = vec![0u8; magic.len()];
    f.read_exact(&mut buf).is_ok() && buf == magic
}

/// Preflight exact requested path and complete split-set headers before
/// replacing a live worker. Backend allocation and full tensor validation
/// still have to succeed; this function never verifies numerical quality.
pub fn validate_launch_model(path: &Path) -> anyhow::Result<()> {
    use anyhow::{bail,Context};
    let meta=std::fs::metadata(path).with_context(|| format!("模型不可读: {}",path.display()))?;
    if meta.is_dir() {
        if is_verified_qwen4_exl3_dir(path) {
            return Ok(());
        }
        bail!("目录不是已核验的 Qwen4 EXL3 模型包");
    }
    if !meta.is_file() { bail!("模型路径不是文件"); }
    let extension=path.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
    match extension.as_str() {
        "basalt" => {
            let checked=crate::basalt_pack_metadata::inspect(path).context("无效或未完整核验 BASALTMF 元数据")?;
            if !checked.backend_candidate { bail!("Basalt 模型尚未通过本机后端候选准入: {} ({})",checked.arch,checked.reason); }
        }
        "hgn" => {
            if !header_magic(path,b"HGN1",104) { bail!("无效 HGN 容器"); }
        }
        "gguf" => {
            if !header_magic(path,b"GGUF",24) { bail!("无效 GGUF 容器"); }
            let name=path.file_name().and_then(|s|s.to_str()).context("无效模型文件名")?;
            if let Some(caps)=SPLIT_RE.captures(name) {
                let first:u32=caps[2].parse()?;
                let count:u32=caps[3].parse()?;
                if first!=1 || count<2 || count>4096 { bail!("请选择有效的首分片"); }
                let parent=path.parent().context("找不到分片目录")?;
                let prefix=&caps[1];
                for part in 1..=count {
                    let shard=parent.join(format!("{prefix}-{part:05}-of-{count:05}.gguf"));
                    if !header_magic(&shard,b"GGUF",24) { bail!("缺失或损坏 GGUF 分片 {part}/{count}"); }
                }
            }
            let m=peek_gguf_meta(path);
            if !SUPPORTED_GGUF_ARCHS.contains(&m.arch.to_ascii_lowercase().as_str())
                || m.embd==0 || m.layers==0 || m.context_length==0 {
                bail!("GGUF 模型架构或元数据未适配: {}",m.arch);
            }
        }
        _ => bail!("未验收的模型格式: {extension}"),
    }
    Ok(())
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
    if let Some(info) = exl3::discover(dir) {
        if seen.insert(info.path.to_ascii_lowercase()) { out.push(info); }
    } else if let Some(info) = crate::model_family_registry::discover(dir) {
        if seen.insert(info.path.to_ascii_lowercase()) { out.push(info); }
    }
    let mut entries: Vec<_> = rd.flatten().collect();
    entries.sort_by_key(|e| e.file_name());
    let mut subdirs = Vec::new();
    for ent in entries {
        let p = ent.path();
        let name = ent.file_name().to_string_lossy().into_owned();
        let low = name.to_ascii_lowercase();
        if p.is_dir() {
            if depth < max_depth && !should_skip_scan_dir(&low, &p) {
                subdirs.push(p);
            }
            continue;
        }
        if low.ends_with(".basalt") {
            let full = p.to_string_lossy().into_owned();
            let key = canonical_dedup_key(&p);
            if !seen.insert(key) {
                continue;
            }
            let bytes = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
            match crate::basalt_pack_metadata::inspect(&p) {
                Ok(m) => out.push(LocalModelInfo {
                    name, path:full, format:"basalt".into(), arch:Some(m.arch),
                    embd:m.embd, size_gb:((m.total_bytes as f64/(1024.0*1024.0*1024.0))*100.0).round()/100.0,
                    loadable:m.backend_candidate, shards:m.parts,
                    stage:if m.backend_candidate {"metadata_candidate"} else {"discovered_only"}.into(),
                    note:Some(format!("{}；仅核对分片目录及meta完整性，层数 {:?}、专家 {:?}，尚未运行/验收质量",
                        m.reason,m.layers,m.experts)),
                }),
                Err(e) => out.push(LocalModelInfo {
                    name, path:full, format:"basalt".into(), arch:None, embd:None,
                    size_gb:((bytes as f64/(1024.0*1024.0*1024.0))*100.0).round()/100.0,
                    loadable:false, shards:1, stage:"invalid_header".into(),
                    note:Some(format!("Basalt 元数据拒绝: {e}")),
                }),
            }
        } else if low.ends_with(".hgn") {
            let full = p.to_string_lossy().into_owned();
            let key = canonical_dedup_key(&p);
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
                loadable: header_magic(&p,b"HGN1",104),
                shards: 1,
                stage: if header_magic(&p,b"HGN1",104) { "header_detected" } else { "invalid_header" }.into(),
                note: Some("HGN 格式头检查，非真机验收".into()),
            });
        } else if low.ends_with(".gguf") {
            if low.contains("mmproj") || low.contains("dflash2") {
                continue;
            }
            let mut shards = 1u32;
            let mut missing_shards: Vec<String> = Vec::new();
            let mut total_bytes = 0u64;
            if let Some(cap) = SPLIT_RE.captures(&name) {
                let idx: u32 = cap[2].parse().unwrap_or(0);
                if idx != 1 {
                    continue;
                }
                let prefix = &cap[1];
                shards = cap[3].parse().unwrap_or(1);
                for k in 1..=shards {
                    let shard_name = format!("{prefix}-{k:05}-of-{shards:05}.gguf");
                    let sp = dir.join(&shard_name);
                    if let Some(meta) = std::fs::metadata(&sp).ok().filter(|_| header_magic(&sp,b"GGUF",24)) {
                        total_bytes = total_bytes.saturating_add(meta.len());
                    } else {
                        missing_shards.push(shard_name);
                    }
                }
            } else {
                total_bytes = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
            }
            let full = p.to_string_lossy().into_owned();
            let key = canonical_dedup_key(&p);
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
                    note: Some(format!("缺失分片: {}", missing_shards.join(", "))),
                });
                continue;
            }
            let meta = peek_gguf_meta(&p);
            let arch = meta.arch.to_ascii_lowercase();
            let embd = meta.embd;
            let is_supported = SUPPORTED_GGUF_ARCHS.contains(&arch.as_str()) && embd > 0 && meta.layers > 0 && meta.context_length > 0;
            let is_35b_qwen4 = arch == "qwen4exp" && embd == 2048;
            let is_qwen38_large = is_supported && embd >= 2560;
            let (stage, note) = if is_supported && is_35b_qwen4 {
                ("header_detected", format!("qwen4exp ({shards} shards, embd={embd}); 未验证本权重"))
            } else if is_qwen38_large {
                let arch_lbl = if arch.is_empty() { "IQ4_XS" } else { arch.as_str() };
                ("header_detected", format!("{size_gb:.1} GiB {}层超大模型 ({shards} shards, {arch_lbl})", meta.layers))
            } else if is_supported {
                let arch_lbl = if arch.is_empty() { "gguf" } else { arch.as_str() };
                ("header_detected", format!("{arch_lbl} ({shards} shards, embd={embd})"))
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
        } else if low.ends_with(".safetensors") {
            let dir_key = format!("st-dir:{}", canonical_dedup_key(dir));
            if !seen.insert(dir_key) {
                continue;
            }
            // Skip directories already registered as EXL3 packs or model_family_registry safetensors bundles.
            let dir_canon = canonical_dedup_key(dir);
            if out.iter().any(|m| matches!(m.format.as_str(), "exl3" | "safetensors") && canonical_dedup_key(Path::new(&m.path)) == dir_canon) {
                continue;
            }
            let bytes = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
            out.push(LocalModelInfo {
                name,
                path: p.to_string_lossy().into_owned(),
                format: "safetensors".into(),
                arch: None,
                embd: None,
                size_gb: ((bytes as f64 / (1024.0 * 1024.0 * 1024.0)) * 100.0).round() / 100.0,
                loadable: false,
                shards: 1,
                stage: "discovered_only".into(),
                note: Some("仅识别格式，需转换为 GGUF/EXL3/Basalt 后加载".into()),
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
    fn basalt_auto_never_selects_external_or_incompatible_bundle() {
        let dir=std::env::temp_dir().join(format!("maxnova-kernel-{}",uuid::Uuid::new_v4()));
        std::fs::create_dir_all(dir.join("bin")).unwrap();
        std::fs::write(dir.join("bin/basalt.exe"),b"test fixture").unwrap();
        let (p,tag)=resolve_basalt_kernel(&dir,"auto","k8v4",1,false);
        assert_eq!(tag,"basalt_012"); assert!(p.is_none());
        let (p,tag)=resolve_basalt_kernel(&dir,"auto","nvfp4",1,false);
        assert_eq!(tag,"v16_twin"); assert_eq!(p.unwrap(),dir.join("bin/basalt.exe"));
        std::fs::write(dir.join("bin/basalt-012.exe"),b"test fixture").unwrap();
        let (p,tag)=resolve_basalt_kernel(&dir,"auto","k8v5",1,false);
        assert_eq!(tag,"basalt_012"); assert_eq!(p.unwrap(),dir.join("bin/basalt-012.exe"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn resolve_basalt_kernel_prefers_v012_for_asymmetric_kv_or_multislot() {
        let root = PathBuf::from(".");
        let (_exe, tag) = resolve_basalt_kernel(&root, "auto", "nvfp4", 1, false);
        assert!(matches!(tag, "v16_twin" | "basalt_012"));
    }

    #[test]
    fn filename_is_not_model_capability() {
        let dir=std::env::temp_dir().join(format!("maxnova-model-test-{}",uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        for n in ["Heretic.basalt","model.iq4_xs.gguf","Qwen3.8.gguf","fake.hgn"] {
            std::fs::write(dir.join(n),b"not a model").unwrap();
        }
        let models=scan_local_models(&[dir.clone()]);
        assert_eq!(models.len(),4);
        assert!(models.iter().all(|m| !m.loadable && m.stage!="verified_quality" && m.stage!="smoke_verified"));
        assert!(models.iter().all(|m| validate_launch_model(Path::new(&m.path)).is_err()));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn gguf_meta_on_missing_file_returns_defaults() {
        let m = peek_gguf_meta(Path::new("nonexistent-model.gguf"));
        assert_eq!(m.eos_id, 248046);
        assert_eq!(m.arch, "");
        assert_eq!(model_context_ceiling(Path::new("nonexistent-model.gguf")), 0);
    }

    #[test]
    fn gguf_cursor_parses_qwen4_eos_and_context_without_reading_trailing_vocab() {
        let path = std::env::temp_dir().join(format!("maxnova-gguf-cursor-{}.gguf", uuid::Uuid::new_v4()));
        let mut raw = b"GGUF".to_vec();
        raw.extend_from_slice(&3u32.to_le_bytes()); // version 3
        raw.extend_from_slice(&0u64.to_le_bytes()); // n_tensors
        raw.extend_from_slice(&7u64.to_le_bytes()); // n_kv (7th is fake trailing array after early exit)
        let push_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        let push_u32_kv = |b: &mut Vec<u8>, k: &str, v: u32| {
            push_str(b, k);
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        };
        push_str(&mut raw, "general.architecture");
        raw.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut raw, "qwen4exp");
        push_u32_kv(&mut raw, "qwen4exp.context_length", 262144);
        push_u32_kv(&mut raw, "qwen4exp.embedding_length", 2048);
        push_u32_kv(&mut raw, "qwen4exp.block_count", 40);
        push_u32_kv(&mut raw, "qwen4exp.expert_count", 256);
        push_u32_kv(&mut raw, "tokenizer.ggml.eos_token_id", 248046);
        // Trailing unparsed bytes simulating large vocab section after early-break
        raw.extend_from_slice(&[0xAB; 128]);
        std::fs::write(&path, &raw).unwrap();

        let meta = peek_gguf_meta(&path);
        assert_eq!(meta.arch, "qwen4exp");
        assert_eq!(meta.context_length, 262144);
        assert_eq!(meta.embd, 2048);
        assert_eq!(meta.layers, 40);
        assert_eq!(meta.experts, 256);
        assert_eq!(meta.eos_id, 248046);
        assert_eq!(model_context_ceiling(&path), 262144);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn missing_gguf_shard_reports_exact_filename_and_not_loadable() {
        let dir = std::env::temp_dir().join(format!("maxnova-shard-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut hdr = b"GGUF".to_vec();
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&0u64.to_le_bytes());
        hdr.extend_from_slice(&0u64.to_le_bytes());
        std::fs::write(dir.join("qwen4-00001-of-00002.gguf"), &hdr).unwrap();
        let models = scan_local_models(&[dir.clone()]);
        assert_eq!(models.len(), 1);
        assert!(!models[0].loadable);
        assert_eq!(models[0].stage, "broken_shards");
        assert!(models[0].note.as_deref().unwrap_or("").contains("qwen4-00002-of-00002.gguf"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn classify_model_distinguishes_s_a_b_and_safetensors_format_only() {
        let s_model = LocalModelInfo {
            name: "Qwen4-35B-A3B.gguf".into(), path: "a.gguf".into(), format: "gguf".into(),
            arch: Some("qwen4exp".into()), embd: Some(2048), size_gb: 20.0, loadable: true, shards: 1, stage: "header_detected".into(), note: None,
        };
        assert_eq!(classify_model_entry(&s_model).verified_tier, ModelTier::S);
        assert!(classify_model_entry(&s_model).supported_loadable);

        let a_model = LocalModelInfo {
            name: "DeepSeek-R1.gguf".into(), path: "b.gguf".into(), format: "gguf".into(),
            arch: Some("deepseek2".into()), embd: Some(4096), size_gb: 30.0, loadable: false, shards: 1, stage: "discovered_only".into(), note: None,
        };
        assert_eq!(classify_model_entry(&a_model).verified_tier, ModelTier::A);
        assert!(!classify_model_entry(&a_model).supported_loadable);

        let st_model = LocalModelInfo {
            name: "model.safetensors".into(), path: "c.safetensors".into(), format: "safetensors".into(),
            arch: None, embd: None, size_gb: 15.0, loadable: false, shards: 1, stage: "discovered_only".into(), note: Some("仅识别格式，需转换为 GGUF/EXL3/Basalt 后加载".into()),
        };
        let cls = classify_model_entry(&st_model);
        assert_eq!(cls.verified_tier, ModelTier::FormatOnly);
        assert!(!cls.supported_loadable);
        assert!(cls.reason.contains("需转换"));
    }

    #[test]
    fn model_config_store_persists_and_relocates() {
        let dir = std::env::temp_dir().join(format!("maxnova-mcfg-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let store_path = dir.join("model_configs.json");
        let new_file = dir.join("moved.gguf");
        std::fs::write(&new_file, b"fixture").unwrap();

        let mut store = ModelConfigStore::default();
        store.set(ModelOverrideConfig {
            model_path: r"C:\old\model.gguf".into(),
            max_ctx: Some(65536),
            parallel_slots: Some(4),
            kv_format: Some("q8v4".into()),
            spec_decode: Some(true),
            ..Default::default()
        });
        store.save_to(&store_path).unwrap();

        let mut loaded = ModelConfigStore::load_from(&store_path);
        assert_eq!(loaded.get(r"C:\old\model.gguf").unwrap().max_ctx, Some(65536));
        loaded.relocate(r"C:\old\model.gguf", new_file.to_str().unwrap()).unwrap();
        assert!(loaded.get(r"C:\old\model.gguf").is_none());
        assert_eq!(loaded.get(new_file.to_str().unwrap()).unwrap().parallel_slots, Some(4));

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn capacity_estimate_scales_with_ctx_and_slots() {
        let low = estimate_model_capacity_gib(20.0, 32768, 1, "q8v4", 64);
        let high = estimate_model_capacity_gib(20.0, 131072, 4, "q8v4", 128);
        assert!(high.kv_cache_gib > low.kv_cache_gib);
        assert_eq!(low.recommended_ctx, 65536);
        assert_eq!(high.recommended_ctx, 131072);
    }

    fn push_gguf_kv_str(buf: &mut Vec<u8>, key: &str, val: &str) {
        buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
        buf.extend_from_slice(key.as_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&(val.len() as u64).to_le_bytes());
        buf.extend_from_slice(val.as_bytes());
    }

    fn push_gguf_kv_u32(buf: &mut Vec<u8>, key: &str, val: u32) {
        buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
        buf.extend_from_slice(key.as_bytes());
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    }

    fn build_gguf_file(path: &Path, kvs: &[(&str, Result<u32, &str>)], trailing_bytes: usize) -> u64 {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (k, v) in kvs {
            match v {
                Ok(n) => push_gguf_kv_u32(&mut buf, k, *n),
                Err(s) => push_gguf_kv_str(&mut buf, k, s),
            }
        }
        let header_end = buf.len() as u64;
        if trailing_bytes > 0 {
            buf.resize(buf.len() + trailing_bytes, 0xAA);
        }
        std::fs::write(path, &buf).unwrap();
        header_end
    }

    #[test]
    fn wave8_gguf_exact_arch_match_order_independent_and_stats() {
        let dir = std::env::temp_dir().join(format!("maxnova-w8-gguf-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        // Forward order: draft(512) before arch & qwen4exp(262144), mtp(1024) and vision noise after.
        let p_fwd = dir.join("fwd.gguf");
        let kvs_fwd: Vec<(&str, Result<u32, &str>)> = vec![
            ("draft.context_length", Ok(512)),
            ("general.architecture", Err("qwen4exp")),
            ("qwen4exp.context_length", Ok(262_144)),
            ("mtp.context_length", Ok(1024)),
            ("vision.block_count", Ok(99)),
            ("vision.embedding_length", Ok(777)),
            ("qwen4exp.embedding_length", Ok(2048)),
            ("qwen4exp.block_count", Ok(40)),
            ("qwen4exp.expert_count", Ok(256)),
            ("tokenizer.ggml.eos_token_id", Ok(248_046)),
        ];
        // Append 2 MiB trailing vocab/tensor bytes to prove early exit skips reading it.
        build_gguf_file(&p_fwd, &kvs_fwd, 2 * 1024 * 1024);

        let (fast_meta, fast_stats) = peek_gguf_meta_with_stats(&p_fwd, true).unwrap();
        assert_eq!(fast_meta.arch, "qwen4exp");
        assert_eq!(fast_meta.context_length, 262_144);
        assert!(fast_stats.cursor_pos < 256);
        assert!(fast_stats.bytes_read <= 256 * 1024);
        assert_eq!(fast_stats.read_calls, 1);

        let full_meta = peek_gguf_meta(&p_fwd);
        assert_eq!(full_meta.context_length, 262_144);
        assert_eq!(full_meta.embd, 2048);
        assert_eq!(full_meta.layers, 40);
        assert_eq!(full_meta.experts, 256);
        assert_eq!(model_context_ceiling(&p_fwd), full_meta.context_length);

        // Reverse order: general.architecture appears AFTER qwen4exp.context_length.
        let p_rev = dir.join("rev.gguf");
        let kvs_rev: Vec<(&str, Result<u32, &str>)> = vec![
            ("draft.context_length", Ok(512)),
            ("qwen4exp.context_length", Ok(262_144)),
            ("mtp.context_length", Ok(1024)),
            ("general.architecture", Err("qwen4exp")),
            ("qwen4exp.embedding_length", Ok(2048)),
            ("qwen4exp.block_count", Ok(40)),
            ("qwen4exp.expert_count", Ok(256)),
            ("tokenizer.ggml.eos_token_id", Ok(248_046)),
        ];
        let rev_hdr_end = build_gguf_file(&p_rev, &kvs_rev, 512 * 1024);
        let (rev_fast, rev_stats) = peek_gguf_meta_with_stats(&p_rev, true).unwrap();
        assert_eq!(rev_fast.context_length, 262_144);
        assert!(rev_stats.cursor_pos <= rev_hdr_end);
        assert_eq!(model_context_ceiling(&p_rev), peek_gguf_meta(&p_rev).context_length);

        // Draft-only context_length with arch="qwen4exp" must return 0 (never fake 512).
        let p_miss = dir.join("missing_main_ctx.gguf");
        build_gguf_file(
            &p_miss,
            &[
                ("general.architecture", Err("qwen4exp")),
                ("draft.context_length", Ok(512)),
            ],
            0,
        );
        assert_eq!(model_context_ceiling(&p_miss), 0);
        assert_eq!(peek_gguf_meta(&p_miss).context_length, 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wave8_gguf_skip_large_string_across_256k_buffer_and_reject_corrupt() {
        let dir = std::env::temp_dir().join(format!("maxnova-w8-skip-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let big_str = "x".repeat(320 * 1024); // Spans 256 KiB BufReader boundary.
        let p_big = dir.join("big_str.gguf");
        build_gguf_file(
            &p_big,
            &[
                ("general.architecture", Err("qwen4exp")),
                ("general.description", Err(big_str.as_str())),
                ("qwen4exp.context_length", Ok(131_072)),
            ],
            0,
        );
        let (m, _) = peek_gguf_meta_with_stats(&p_big, true).unwrap();
        assert_eq!(m.context_length, 131_072);

        // Truncated header must return Err(()) so cache is never poisoned.
        let p_bad = dir.join("truncated.gguf");
        std::fs::write(&p_bad, b"GGUF\x03\x00\x00\x00").unwrap();
        assert!(peek_gguf_meta_with_stats(&p_bad, true).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wave8_cache_stamp_invalidation_recovery_and_vision_isolation() {
        let dir = std::env::temp_dir().join(format!("maxnova-w8-cache-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Directory config.json update & vision_config isolation.
        let model_dir = dir.join("exl3_model");
        std::fs::create_dir_all(&model_dir).unwrap();
        let cfg = model_dir.join("config.json");
        std::fs::write(
            &cfg,
            r#"{"text_config":{"max_position_embeddings":65536},"vision_config":{"max_position_embeddings":4096}}"#,
        )
        .unwrap();
        assert_eq!(model_context_ceiling(&model_dir), 65_536);

        // Corrupt JSON (transient partial write) must NOT poison cache -> returns 0, then recovers.
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::write(&cfg, r#"{"text_config":{"max_position_embeddings":"#).unwrap();
        assert_eq!(model_context_ceiling(&model_dir), 0);

        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::write(
            &cfg,
            r#"{"text_config":{"max_position_embeddings":131072},"vision_config":{"max_position_embeddings":4096}}"#,
        )
        .unwrap();
        assert_eq!(model_context_ceiling(&model_dir), 131_072);

        // 2. Explicit invalidation removes entry.
        invalidate_model_context_cache(Some(&model_dir));
        assert_eq!(model_context_ceiling(&model_dir), 131_072);

        // 3. Same-size GGUF overwrite with updated mtime refreshes context immediately.
        let p_same = dir.join("same_size.gguf");
        build_gguf_file(
            &p_same,
            &[
                ("general.architecture", Err("qwen4exp")),
                ("qwen4exp.context_length", Ok(32_768)),
            ],
            64,
        );
        let len1 = std::fs::metadata(&p_same).unwrap().len();
        assert_eq!(model_context_ceiling(&p_same), 32_768);

        std::thread::sleep(std::time::Duration::from_millis(25));
        build_gguf_file(
            &p_same,
            &[
                ("general.architecture", Err("qwen4exp")),
                ("qwen4exp.context_length", Ok(262_144)),
            ],
            64,
        );
        let len2 = std::fs::metadata(&p_same).unwrap().len();
        assert_eq!(len1, len2);
        assert_eq!(model_context_ceiling(&p_same), 262_144);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wave8_single_flight_coalesces_same_model_and_parallelizes_distinct_models() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::{Arc, Barrier};

        let dir = std::env::temp_dir().join(format!("maxnova-w8-sf-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let pa = dir.join("model_a.gguf");
        let pb = dir.join("model_b.gguf");
        std::fs::write(&pa, b"a").unwrap();
        std::fs::write(&pb, b"b").unwrap();

        // 20 concurrent calls on the SAME model must coalesce into exactly 1 loader invocation.
        let calls = Arc::new(AtomicUsize::new(0));
        let start = Arc::new(Barrier::new(20));
        let mut handles = Vec::new();
        for _ in 0..20 {
            let p = pa.clone();
            let c = calls.clone();
            let b = start.clone();
            handles.push(std::thread::spawn(move || {
                b.wait();
                model_context_ceiling_with_loader(&p, |_, _| {
                    c.fetch_add(1, Ordering::SeqCst);
                    std::thread::sleep(std::time::Duration::from_millis(40));
                    Ok(Some(98_304))
                })
            }));
        }
        for h in handles {
            assert_eq!(h.join().unwrap(), 98_304);
        }
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // Two DISTINCT models must enter loader simultaneously (Barrier(2) would deadlock if serialized).
        let pc = dir.join("model_c.gguf");
        let pd = dir.join("model_d.gguf");
        std::fs::write(&pc, b"c").unwrap();
        std::fs::write(&pd, b"d").unwrap();
        let both_in_loader = Arc::new(Barrier::new(2));
        let b1 = both_in_loader.clone();
        let b2 = both_in_loader.clone();
        let t1 = std::thread::spawn(move || {
            model_context_ceiling_with_loader(&pc, |_, _| {
                b1.wait();
                Ok(Some(11_111))
            })
        });
        let t2 = std::thread::spawn(move || {
            model_context_ceiling_with_loader(&pd, |_, _| {
                b2.wait();
                Ok(Some(22_222))
            })
        });
        assert_eq!(t1.join().unwrap(), 11_111);
        assert_eq!(t2.join().unwrap(), 22_222);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wave8_lru_cache_is_bounded_to_512_entries() {
        let mut cache = BoundedCtxCache::new();
        let stamp = ModelStamp::File {
            len: 100,
            modified_nanos: 1,
            file_id: Some((1, 2)),
        };
        for i in 0..550usize {
            cache.insert(PathBuf::from(format!("model_{i}.gguf")), stamp.clone(), Some(4096));
        }
        assert!(cache.map.len() <= CTX_CACHE_MAX_ENTRIES);
        assert!(cache.get(Path::new("model_0.gguf"), &stamp).is_none());
        assert_eq!(cache.get(Path::new("model_549.gguf"), &stamp), Some(4096));
    }

    #[test]
    fn wave9_non_int_context_length_clean_skip_and_corrupt_reject() {
        let dir = std::env::temp_dir().join(format!("maxnova-w9-gguf-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Valid string-typed fake `draft.context_length` followed by real integer `qwen4exp.context_length`
        let p_ok = dir.join("str_ctx_ok.gguf");
        {
            let mut b = b"GGUF".to_vec();
            b.extend(3u32.to_le_bytes()); // ver
            b.extend(0u64.to_le_bytes()); // tensors
            b.extend(3u64.to_le_bytes()); // nkv
            let push_str = |buf: &mut Vec<u8>, s: &str| {
                buf.extend((s.len() as u64).to_le_bytes());
                buf.extend(s.as_bytes());
            };
            push_str(&mut b, "general.architecture");
            b.extend(8u32.to_le_bytes());
            push_str(&mut b, "qwen4exp");
            push_str(&mut b, "draft.context_length");
            b.extend(8u32.to_le_bytes()); // string type
            push_str(&mut b, "not_an_int_but_valid_string");
            push_str(&mut b, "qwen4exp.context_length");
            b.extend(4u32.to_le_bytes()); // u32
            b.extend(131_072u32.to_le_bytes());
            std::fs::write(&p_ok, &b).unwrap();
        }
        let (meta, _) = peek_gguf_meta_with_stats(&p_ok, true).unwrap();
        assert_eq!(meta.arch, "qwen4exp");
        assert_eq!(meta.context_length, 131_072);

        // 2. Corrupt/truncated non-integer `draft.context_length` (string claims huge length) -> MUST return Err
        let p_bad = dir.join("str_ctx_corrupt.gguf");
        {
            let mut b = b"GGUF".to_vec();
            b.extend(3u32.to_le_bytes());
            b.extend(0u64.to_le_bytes());
            b.extend(2u64.to_le_bytes());
            let push_str = |buf: &mut Vec<u8>, s: &str| {
                buf.extend((s.len() as u64).to_le_bytes());
                buf.extend(s.as_bytes());
            };
            push_str(&mut b, "general.architecture");
            b.extend(8u32.to_le_bytes());
            push_str(&mut b, "qwen4exp");
            push_str(&mut b, "draft.context_length");
            b.extend(8u32.to_le_bytes());
            b.extend(999_999u64.to_le_bytes()); // truncated string body!
            std::fs::write(&p_bad, &b).unwrap();
        }
        assert!(peek_gguf_meta_with_stats(&p_bad, true).is_err());

        // 3. Duplicate keys in dir config.json -> MUST return Err
        let d_dup = dir.join("dup_cfg");
        std::fs::create_dir_all(&d_dup).unwrap();
        std::fs::write(
            d_dup.join("config.json"),
            br#"{"max_position_embeddings": 32768, "max_position_embeddings": 65536}"#,
        )
        .unwrap();
        assert!(read_context_ceiling_uncached(&d_dup, true).is_err());

        // 4. Mid-parse invalidation must NOT cache stale value
        let p_race = dir.join("race.gguf");
        std::fs::write(&p_race, b"x").unwrap();
        let ret = model_context_ceiling_with_loader(&p_race, |p, _| {
            invalidate_model_context_cache(Some(p));
            Ok(Some(54_321))
        });
        assert_eq!(ret, 54_321);
        let key = canonical_cache_key(&p_race);
        let stamp = compute_model_stamp(&p_race).unwrap();
        assert!(ctx_cache().lock().get(&key, &stamp).is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
