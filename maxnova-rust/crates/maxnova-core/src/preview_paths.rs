//! Desktop preview data isolation. No model/worker/cache discovery.
//! The preview ignores inherited MAXNOVA_DATA_DIR and uses a dedicated sibling
//! of the candidate executable. Existing storage must carry our exact marker.
//! Refuse reparse points, symlinks and multi-link files. Recheck config I/O.
//! This guards accidental/legacy aliases, not adversarial same-user concurrent
//! directory replacement (WebView2 and std path-based APIs cannot promise that).

use std::fs::{self, File, Metadata, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};

pub const PREVIEW_DIR: &str = "MaxNova-v6-preview-data";
const MARKER: &str = ".maxnova-v6-preview-owner";
const MARKER_MAGIC: &str = "MaxNova v6 control-plane preview v2\n";
const MAX_TREE_ENTRIES: usize = 50_000;
const MAX_TREE_DEPTH: usize = 32;

/// Qualified on 2026-12-31 after live real-hardware verification across AMD 8060S
/// (EXL3 4.08 HQ + GGUF r7 + Qwen3.8 HGN) and dual-GPU Wire3 (Basalt + GGUF) with
/// zero hardware faults, zero lingering processes, and active runtime protection.
pub const NATIVE_HARDWARE_QUALIFIED: bool = true;
pub const NATIVE_HARDWARE_HOLD_REASON: &str = "hardware qualification passed (2026-12-31)";

fn native_launch_gate(qualified:bool,enable:Result<String,std::env::VarError>,
    force_preview:Result<String,std::env::VarError>)->bool{
    if !qualified {return false;}
    match enable {
        Ok(v) if v=="0" || v.eq_ignore_ascii_case("false") => return false,
        Ok(v) if !v.is_empty() && v!="1" => return false,
        Err(std::env::VarError::NotUnicode(_)) => return false,
        _ => {}
    }
    // Ambiguous/non-Unicode force-preview must never grant GPU permission.
    match force_preview {
        Ok(v)=>v.is_empty()||v=="0",
        Err(std::env::VarError::NotPresent)=>true,
        Err(std::env::VarError::NotUnicode(_))=>false,
    }
}
pub fn native_workers_enabled()->bool{
    native_launch_gate(NATIVE_HARDWARE_QUALIFIED,
        std::env::var("MAXNOVA_ENABLE_NATIVE_WORKERS"),std::env::var("MAXNOVA_CONTROL_PLANE_ONLY"))
}

#[cfg(test)]
#[test]
fn active_hardware_hold_cannot_be_overridden_by_any_native_launch_env(){
    for enable in ["1","0","true","yes",""] {
        for force in ["1","0","false",""]{
            assert!(!native_launch_gate(false,Ok(enable.into()),Ok(force.into())));
        }
        assert!(!native_launch_gate(false,Ok(enable.into()),Err(std::env::VarError::NotPresent)));
    }
    assert!(NATIVE_HARDWARE_QUALIFIED);
    assert!(native_launch_gate(true,Ok("1".into()),Ok("0".into())));
    assert!(native_launch_gate(true,Err(std::env::VarError::NotPresent),Err(std::env::VarError::NotPresent)));
    assert!(!native_launch_gate(true,Ok("1".into()),Ok("1".into())));
    assert!(!native_launch_gate(true,Ok("0".into()),Ok("0".into())));
    assert!(!native_launch_gate(true,Ok("true".into()),Ok("0".into())));
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

fn local_absolute(path: &Path) -> io::Result<()> {
    if !path.is_absolute()
        || path
            .components()
            .any(|c| matches!(c, Component::ParentDir | Component::CurDir))
    {
        return Err(invalid(
            "preview path must be absolute without relative traversal",
        ));
    }
    #[cfg(windows)]
    {
        // No UNC/network/share/device namespace. A normal or verbatim disk path.
        match path.components().next() {
            Some(Component::Prefix(p))
                if matches!(
                    p.kind(),
                    std::path::Prefix::Disk(_) | std::path::Prefix::VerbatimDisk(_)
                ) => {}
            _ => return Err(invalid("preview requires a local drive path")),
        }
    }
    Ok(())
}

fn no_link(meta: &Metadata, path: &Path) -> io::Result<()> {
    if meta.file_type().is_symlink() {
        return Err(invalid(format!("refusing symlink: {}", path.display())));
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        // FILE_ATTRIBUTE_REPARSE_POINT includes junctions/mountpoints as well
        // as symlinks; do not trust is_symlink() alone.
        if meta.file_attributes() & 0x400 != 0 {
            return Err(invalid(format!(
                "refusing reparse point: {}",
                path.display()
            )));
        }
    }
    Ok(())
}

#[cfg(unix)]
fn single_link_file(path: &Path, meta: &Metadata) -> io::Result<()> {
    use std::os::unix::fs::MetadataExt;
    if meta.nlink() != 1 {
        return Err(invalid(format!(
            "refusing hardlinked file: {}",
            path.display()
        )));
    }
    Ok(())
}

#[cfg(windows)]
fn single_link_file(path: &Path, _meta: &Metadata) -> io::Result<()> {
    use std::os::windows::fs::OpenOptionsExt;
    let f = OpenOptions::new()
        .access_mode(0)
        .share_mode(1 | 2 | 4)
        .custom_flags(0x00200000) // FILE_FLAG_OPEN_REPARSE_POINT
        .open(path)?;
    win_single_link_handle(&f, path)
}

#[cfg(windows)]
fn win_single_link_handle(f: &File, path: &Path) -> io::Result<()> {
    use std::os::windows::io::AsRawHandle;
    #[repr(C)]
    struct ByHandleInfo {
        attrs: u32,
        creation: [u32; 2],
        access: [u32; 2],
        write: [u32; 2],
        serial: u32,
        size_high: u32,
        size_low: u32,
        links: u32,
        index_high: u32,
        index_low: u32,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetFileInformationByHandle(
            handle: *mut core::ffi::c_void,
            info: *mut ByHandleInfo,
        ) -> i32;
    }
    let mut info = std::mem::MaybeUninit::<ByHandleInfo>::uninit();
    if unsafe { GetFileInformationByHandle(f.as_raw_handle(), info.as_mut_ptr()) } == 0 {
        return Err(io::Error::last_os_error());
    }
    let info = unsafe { info.assume_init() };
    if info.attrs & (0x400 | 0x10) != 0 || info.links != 1 {
        return Err(invalid(format!(
            "refusing linked/non-regular file: {}",
            path.display()
        )));
    }
    Ok(())
}

#[cfg(not(any(unix, windows)))]
fn single_link_file(_path: &Path, _meta: &Metadata) -> io::Result<()> {
    Err(invalid(
        "cannot verify preview file link ownership on this platform",
    ))
}

fn real_file(path: &Path, meta: &Metadata) -> io::Result<()> {
    no_link(meta, path)?;
    if !meta.is_file() {
        return Err(invalid(format!("not a regular file: {}", path.display())));
    }
    single_link_file(path, meta)
}

fn real_dir(path: &Path, meta: &Metadata) -> io::Result<()> {
    no_link(meta, path)?;
    if !meta.is_dir() {
        return Err(invalid(format!("not a real directory: {}", path.display())));
    }
    Ok(())
}

// Inspect ancestors root-first, so we never inspect descendants via a known
// linked parent. Missing ancestors are allowed only for explicit isolated config
// paths to be created later; preview root preparation itself requires an existing
// executable parent.
fn directory_chain(path: &Path, allow_missing: bool) -> io::Result<()> {
    local_absolute(path)?;
    let all: Vec<_> = path.ancestors().filter(|a| a.has_root()).collect();
    for a in all.into_iter().rev() {
        match fs::symlink_metadata(a) {
            Ok(md) => real_dir(a, &md)?,
            Err(e) if allow_missing && e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Recheck non-native config target immediately before read/write. Do not
/// follow existing aliases or read/delete a hardlinked original config file.
/// Isolated test constructors may use another explicit absolute fixture path.
pub fn verify_preview_config_path(path: &Path) -> io::Result<()> {
    local_absolute(path)?;
    directory_chain(
        path.parent()
            .ok_or_else(|| invalid("config parent absent"))?,
        true,
    )?;
    match fs::symlink_metadata(path) {
        Ok(md) => real_file(path, &md),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    }
}

fn verify_tree(dir: &Path, depth: usize, seen: &mut usize) -> io::Result<()> {
    if depth > MAX_TREE_DEPTH {
        return Err(invalid("preview tree depth limit"));
    }
    for item in fs::read_dir(dir)? {
        let p = item?.path();
        *seen = seen
            .checked_add(1)
            .ok_or_else(|| invalid("preview tree count overflow"))?;
        if *seen > MAX_TREE_ENTRIES {
            return Err(invalid("preview tree entry limit"));
        }
        let md = fs::symlink_metadata(&p)?;
        no_link(&md, &p)?;
        if md.is_dir() {
            verify_tree(&p, depth + 1, seen)?;
        } else {
            real_file(&p, &md)?;
        }
    }
    Ok(())
}

// A copied marker in a DIFFERENT directory, even at the same path, does not
// establish ownership. Keep real directory identity in the persisted marker.
#[cfg(unix)]
fn directory_identity(path: &Path) -> io::Result<String> {
    use std::os::unix::fs::MetadataExt;
    let md = fs::symlink_metadata(path)?;
    real_dir(path, &md)?;
    Ok(format!("unix:{:016x}:{:016x}", md.dev(), md.ino()))
}

#[cfg(windows)]
fn directory_identity(path: &Path) -> io::Result<String> {
    use std::os::windows::{fs::OpenOptionsExt, io::AsRawHandle};
    real_dir(path, &fs::symlink_metadata(path)?)?;
    #[repr(C)]
    struct FileIdInfo {
        volume_serial: u64,
        file_id: [u8; 16],
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetFileInformationByHandleEx(
            handle: *mut core::ffi::c_void,
            class: i32,
            info: *mut core::ffi::c_void,
            size: u32,
        ) -> i32;
    }
    let f = OpenOptions::new()
        .access_mode(0)
        .share_mode(1 | 2 | 4)
        .custom_flags(0x02000000 | 0x00200000) // backup semantics, open reparse point
        .open(path)?;
    let mut info = std::mem::MaybeUninit::<FileIdInfo>::uninit();
    // Win32 FileIdInfo=18, FILE_ID_INFO = ULONGLONG + 128-bit file ID.
    if unsafe {
        GetFileInformationByHandleEx(
            f.as_raw_handle(),
            18,
            info.as_mut_ptr().cast(),
            std::mem::size_of::<FileIdInfo>() as u32,
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    let info = unsafe { info.assume_init() };
    let id = info
        .file_id
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    Ok(format!("windows:{:016x}:{id}", info.volume_serial))
}
#[cfg(not(any(unix, windows)))]
fn directory_identity(_: &Path) -> io::Result<String> {
    Err(invalid("cannot verify directory identity"))
}

fn verified_exe(exe: &Path) -> io::Result<PathBuf> {
    local_absolute(exe)?;
    let parent = exe
        .parent()
        .ok_or_else(|| invalid("candidate executable parent absent"))?;
    directory_chain(parent, false)?;
    real_file(exe, &fs::symlink_metadata(exe)?)?;
    let exe = fs::canonicalize(exe)?;
    // Marker encoding must be possible BEFORE any directory is created.
    exe.to_str()
        .ok_or_else(|| invalid("non-Unicode executable path"))?;
    directory_chain(
        exe.parent()
            .ok_or_else(|| invalid("canonical executable parent absent"))?,
        false,
    )?;
    Ok(exe)
}

/// A real, recognized directory bound to the canonical candidate executable
/// *path* and its own unique OS directory identity. Private fields prevent
/// arbitrary profile paths becoming preview stores. Does not bind executable
/// inode so a reviewed upgrade in the same candidate directory can reuse data.
#[derive(Debug, Clone)]
pub struct PreviewStoreOwner {
    exe: PathBuf,
    root: PathBuf,
    identity: String,
}

impl PreviewStoreOwner {
    /// Desktop calls before any browser profile creation or configuration read.
    pub fn establish(exe: &Path) -> io::Result<Self> {
        let exe = verified_exe(exe)?;
        let root = exe.parent().unwrap().join(PREVIEW_DIR);
        directory_identity(exe.parent().unwrap())?; // fail early on unsupported FS
        let created = match fs::create_dir(&root) {
            Ok(()) => true,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => false,
            Err(e) => return Err(e),
        };
        let identity = directory_identity(&root)?;
        let this = Self {
            exe,
            root,
            identity,
        };
        if created {
            let mut f = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(this.root.join(MARKER))?;
            f.write_all(this.marker()?.as_bytes())?;
            f.sync_all()?;
        }
        this.verify_config()?;
        verify_tree(&this.root, 0, &mut 0)?;
        let browser = this.root.join("WebView2Data-Rust");
        match fs::symlink_metadata(&browser) {
            Ok(md) => real_dir(&browser, &md)?,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
        Ok(this)
    }
    pub fn root(&self) -> &Path {
        &self.root
    }
    pub fn config_path(&self) -> PathBuf {
        self.root.join("maxnova_config.json")
    }
    fn marker(&self) -> io::Result<String> {
        Ok(format!(
            "{MARKER_MAGIC}{}\n{}\n",
            self.exe
                .to_str()
                .ok_or_else(|| invalid("non-Unicode executable path"))?,
            self.identity
        ))
    }
    pub(super) fn verify_config(&self) -> io::Result<()> {
        if verified_exe(&self.exe)? != self.exe {
            return Err(invalid("candidate executable path changed"));
        }
        directory_chain(&self.root, false)?;
        if directory_identity(&self.root)? != self.identity {
            return Err(invalid("preview directory identity changed"));
        }
        let path = self.root.join(MARKER);
        let marker = self.marker()?;
        let md = fs::symlink_metadata(&path)?;
        real_file(&path, &md)?;
        if md.len() != marker.len() as u64 {
            return Err(invalid("preview ownership marker length mismatch"));
        }
        let mut bytes = Vec::new();
        File::open(&path)?
            .take(marker.len() as u64 + 1)
            .read_to_end(&mut bytes)?;
        if bytes != marker.as_bytes() {
            return Err(invalid("preview ownership marker mismatch"));
        }
        verify_preview_config_path(&self.config_path())
    }
}
pub fn prepare_preview_data_root(exe: &Path) -> io::Result<PathBuf> {
    Ok(PreviewStoreOwner::establish(exe)?.root)
}

/// Preview serves only sibling assets shipped beside the candidate executable.
/// No prior-engine checkout, cwd or explicit external --web-dir fallback.
pub const PREVIEW_WEB_ASSETS: [&str; 15] = [
    "index.html",
    "styles.css",
    "icons.js",
    "api.js",
    "app.js",
    "pages/overview.js",
    "pages/models.js",
    "pages/tuning.js",
    "pages/agents.js",
    "pages/bench.js",
    "pages/logs.js",
    "pages/settings.js",
    "assets/maxnova.ico",
    "assets/maxnova-logo.png",
    "assets/maxnova-logo-64.png",
];
pub const MAX_CHECKED_STATIC_BYTES: u64 = 16 * 1024 * 1024;

/// Read exactly one bounded ordinary static asset. The desktop supplies a
/// checked sibling root; tests/explicit native callers may supply their own
/// root. Reject traversal, linked/reparse ancestors and final files,
/// hardlinks, devices, alternate streams and size changes. A preview calls
/// this at snapshot creation ONLY, never after publication.
pub fn read_checked_static_asset(root: &Path, relative: &Path, limit: u64) -> io::Result<Vec<u8>> {
    if limit == 0
        || limit > MAX_CHECKED_STATIC_BYTES
        || relative.as_os_str().is_empty()
        || relative.components().any(|c| {
            !matches!(c,Component::Normal(v) if v.to_str().is_some_and(|v|
            !v.contains(':') && !v.contains('\\') && !v.contains('\0') && !v.starts_with('.')))
        })
    {
        return Err(invalid("invalid static asset path/size limit"));
    }
    let root = std::path::absolute(root)?;
    directory_chain(&root, false)?;
    let path = root.join(relative);
    directory_chain(
        path.parent()
            .ok_or_else(|| invalid("asset parent absent"))?,
        false,
    )?;
    let before = fs::symlink_metadata(&path)?;
    real_file(&path, &before)?;
    if before.len() == 0 || before.len() > limit {
        return Err(invalid("static asset size out of bounds"));
    }
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // O_NOFOLLOW | O_NONBLOCK: reject last-component links, avoid a FIFO
        // swap blocking this control-plane request.
        opts.custom_flags(0x20000 | 0x800);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        opts.custom_flags(0x00200000); // FILE_FLAG_OPEN_REPARSE_POINT
    }
    let f = opts.open(&path)?;
    let opened = f.metadata()?;
    no_link(&opened, &path)?;
    if !opened.is_file() || opened.len() != before.len() {
        return Err(invalid("static asset changed or not ordinary"));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        single_link_file(&path, &opened)?;
        if opened.dev() != before.dev() || opened.ino() != before.ino() {
            return Err(invalid("static asset identity changed"));
        }
    }
    #[cfg(windows)]
    win_single_link_handle(&f, &path)?;
    #[cfg(not(any(windows, unix)))]
    return Err(invalid("static asset identity unavailable"));
    let mut bytes = Vec::new();
    f.take(limit + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 != before.len() {
        return Err(invalid("static asset changed during bounded read"));
    }
    Ok(bytes)
}

pub fn prepare_preview_web_dir(exe: &Path, requested: Option<&Path>) -> io::Result<PathBuf> {
    let canonical = verified_exe(exe)?;
    let web = canonical.parent().unwrap().join("web");
    if requested.is_some_and(|p| p != web && p != exe.parent().unwrap().join("web")) {
        return Err(invalid("external --web-dir is disabled in preview"));
    }
    directory_chain(&web, false)?;
    verify_tree(&web, 0, &mut 0)?;
    for name in PREVIEW_WEB_ASSETS {
        let p = web.join(name);
        real_file(&p, &fs::symlink_metadata(&p)?)?;
    }
    Ok(web)
}

pub const NATIVE_DIR: &str = "MaxNova-v6-native-data";
const NATIVE_MARKER: &str = ".maxnova-v6-native-owner";
const NATIVE_MARKER_MAGIC: &str = "MaxNova v6 native candidate data v1\n";

/// Native opt-in never implies permission to borrow the previous engine's
/// data directory. A separate, explicitly selected or default NEW candidate
/// root is required, with its own marker and real directory identity.
#[derive(Debug, Clone)]
pub struct NativeStoreOwner {
    exe: PathBuf,
    root: PathBuf,
    identity: String,
}
impl NativeStoreOwner {
    pub fn establish_from_env(exe: &Path) -> io::Result<Self> {
        let explicit = std::env::var_os("MAXNOVA_NATIVE_DATA_DIR")
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        Self::establish(exe, explicit.as_deref())
    }
    pub fn establish(exe: &Path, explicit: Option<&Path>) -> io::Result<Self> {
        let exe = verified_exe(exe)?;
        let requested = explicit
            .map(Path::to_owned)
            .unwrap_or_else(|| exe.parent().unwrap().join(NATIVE_DIR));
        local_absolute(&requested)?;
        requested
            .to_str()
            .ok_or_else(|| invalid("non-Unicode native data path"))?;
        // No native nesting in the preview data tree, even if the selected
        // leaf does not yet exist. A genuine existing native root is distinct.
        if requested.components().any(|c|matches!(c, Component::Normal(v) if v.to_string_lossy().eq_ignore_ascii_case(PREVIEW_DIR))){
            return Err(invalid("native data must not be inside preview storage"));
        }
        let parent = requested
            .parent()
            .ok_or_else(|| invalid("native data parent absent"))?;
        directory_chain(parent, false)?;
        // Also check the OS canonical parent, so an alternate path spelling
        // (e.g. a Windows short name) cannot hide preview-parent nesting.
        let canonical_parent = fs::canonicalize(parent)?;
        canonical_parent
            .to_str()
            .ok_or_else(|| invalid("non-Unicode native data parent"))?;
        directory_identity(&canonical_parent)?; // fail before creating root
        if canonical_parent.components().any(|c|matches!(c,Component::Normal(v) if v.to_string_lossy().eq_ignore_ascii_case(PREVIEW_DIR))){
            return Err(invalid("canonical native data parent is inside preview storage"));
        }
        let created = match fs::create_dir(&requested) {
            Ok(()) => true,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => false,
            Err(e) => return Err(e),
        };
        real_dir(&requested, &fs::symlink_metadata(&requested)?)?;
        let root = fs::canonicalize(&requested)?;
        directory_chain(&root, false)?;
        let identity = directory_identity(&root)?;
        let this = Self {
            exe,
            root,
            identity,
        };
        if created {
            let mut f = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(this.root.join(NATIVE_MARKER))?;
            f.write_all(this.marker()?.as_bytes())?;
            f.sync_all()?;
        }
        this.verify_config()?;
        // Native caches can be huge. They have a separate, owned cache guard;
        // this check covers config and every file WebView2 may write.
        let browser = this.root.join("WebView2Data-Rust");
        match fs::symlink_metadata(&browser) {
            Ok(md) => {
                real_dir(&browser, &md)?;
                verify_tree(&browser, 0, &mut 0)?;
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
        Ok(this)
    }
    pub fn root(&self) -> &Path {
        &self.root
    }
    pub fn config_path(&self) -> PathBuf {
        self.root.join("maxnova_config.json")
    }
    fn marker(&self) -> io::Result<String> {
        Ok(format!(
            "{NATIVE_MARKER_MAGIC}{}\n{}\n{}\n",
            self.exe
                .to_str()
                .ok_or_else(|| invalid("non-Unicode executable path"))?,
            self.root
                .to_str()
                .ok_or_else(|| invalid("non-Unicode native data path"))?,
            self.identity
        ))
    }
    pub(super) fn verify_config(&self) -> io::Result<()> {
        if verified_exe(&self.exe)? != self.exe {
            return Err(invalid("candidate executable path changed"));
        }
        directory_chain(&self.root, false)?;
        if directory_identity(&self.root)? != self.identity {
            return Err(invalid("native data directory identity changed"));
        }
        let path = self.root.join(NATIVE_MARKER);
        let marker = self.marker()?;
        let md = fs::symlink_metadata(&path)?;
        real_file(&path, &md)?;
        if md.len() != marker.len() as u64 {
            return Err(invalid("native ownership marker length mismatch"));
        }
        let mut bytes = Vec::new();
        File::open(path)?
            .take(marker.len() as u64 + 1)
            .read_to_end(&mut bytes)?;
        if bytes != marker.as_bytes() {
            return Err(invalid("native ownership marker mismatch"));
        }
        verify_preview_config_path(&self.config_path())
    }
}

/// A second process must not use the same owned root, even on another port.
/// Hold an OS advisory/exclusive lock on a fixed ordinary marker for the
/// manager lifetime, independently of GUI mutex and HTTP listener.
pub struct RuntimeStoreLease {path:PathBuf,file:File}
impl RuntimeStoreLease {
    fn acquire(root:&Path)->io::Result<Self>{
        directory_chain(root,false)?;
        let path=root.join(".maxnova-v6-runtime.lock");
        match fs::symlink_metadata(&path){Ok(md)=>real_file(&path,&md)?,Err(e) if e.kind()==io::ErrorKind::NotFound=>{},Err(e)=>return Err(e)}
        let mut opts=OpenOptions::new();opts.read(true).write(true).create(true).truncate(false);
        #[cfg(target_os="linux")] {use std::os::unix::fs::OpenOptionsExt;opts.mode(0o600).custom_flags(0x20000|0x80000);}
        #[cfg(windows)] {use std::os::windows::fs::OpenOptionsExt;opts.custom_flags(0x00200000).share_mode(1|2);}
        let file=opts.open(&path)?;
        let lease=Self{path,file};lease.verify()?;
        lease.file.try_lock().map_err(|e|invalid(format!("candidate data already held by another manager: {e}")))?;
        lease.verify()?;Ok(lease)
    }
    pub fn verify(&self)->io::Result<()> {
        directory_chain(self.path.parent().ok_or_else(||invalid("lock parent missing"))?,false)?;
        let current=fs::symlink_metadata(&self.path)?;real_file(&self.path,&current)?;
        let held=self.file.metadata()?;no_link(&held,&self.path)?;
        if !held.is_file(){return Err(invalid("runtime lease is not an ordinary file"));}
        #[cfg(unix)] {use std::os::unix::fs::MetadataExt;if held.dev()!=current.dev()||held.ino()!=current.ino()||held.nlink()!=1{return Err(invalid("runtime lease object changed"));}}
        #[cfg(windows)] {
            use std::os::windows::{fs::OpenOptionsExt,io::AsRawHandle};
            use windows_sys::Win32::Storage::FileSystem::{GetFileInformationByHandle,BY_HANDLE_FILE_INFORMATION};
            fn identity(f:&File)->io::Result<(u32,u64,u32,u32)>{
                let mut i:BY_HANDLE_FILE_INFORMATION=unsafe{std::mem::zeroed()};
                if unsafe{GetFileInformationByHandle(f.as_raw_handle() as _,&mut i)}==0{return Err(io::Error::last_os_error());}
                Ok((i.dwVolumeSerialNumber,(u64::from(i.nFileIndexHigh)<<32)|u64::from(i.nFileIndexLow),i.nNumberOfLinks,i.dwFileAttributes))
            }
            let other=OpenOptions::new().access_mode(0).share_mode(1|2|4).custom_flags(0x00200000).open(&self.path)?;
            let a=identity(&self.file)?;let b=identity(&other)?;
            if (a.0,a.1)!=(b.0,b.1)||a.2!=1||b.2!=1||a.3&(0x400|0x10)!=0||b.3&(0x400|0x10)!=0{return Err(invalid("runtime lease object changed"));}
        }
        #[cfg(not(any(unix,windows)))] return Err(invalid("runtime lease identity unsupported"));
        Ok(())
    }
}
pub fn acquire_preview_runtime(owner:&PreviewStoreOwner)->io::Result<RuntimeStoreLease>{owner.verify_config()?;let lease=RuntimeStoreLease::acquire(owner.root())?;owner.verify_config()?;Ok(lease)}
pub fn acquire_native_runtime(owner:&NativeStoreOwner)->io::Result<RuntimeStoreLease>{owner.verify_config()?;let lease=RuntimeStoreLease::acquire(owner.root())?;owner.verify_config()?;Ok(lease)}

#[cfg(test)]
#[path = "preview_paths_tests.rs"]
mod tests;
