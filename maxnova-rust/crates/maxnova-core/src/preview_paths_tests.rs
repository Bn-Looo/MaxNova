use super::*;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT: AtomicU64 = AtomicU64::new(0);
struct TestDir(PathBuf);
impl TestDir {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "mn-preview-path-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn executable(&self, basename: &str) -> PathBuf {
        let p = self.0.join(basename);
        fs::write(&p, b"fake candidate bytes").unwrap();
        p
    }
}
impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn dedicated_root_and_marker_bound_to_exact_executable() {
    let d = TestDir::new();
    let exe = d.executable("candidate.exe");
    let root = prepare_preview_data_root(&exe).unwrap();
    assert_eq!(root, fs::canonicalize(&d.0).unwrap().join(PREVIEW_DIR));
    assert_eq!(prepare_preview_data_root(&exe).unwrap(), root);
    let other = d.executable("other.exe");
    assert!(prepare_preview_data_root(&other).is_err());
    let config = root.join("maxnova_config.json");
    verify_preview_config_path(&config).unwrap();
    fs::write(&config, b"candidate configuration only").unwrap();
    let browser = root.join("WebView2Data-Rust");
    fs::create_dir(&browser).unwrap();
    fs::write(browser.join("state"), b"candidate fixture").unwrap();
    assert_eq!(prepare_preview_data_root(&exe).unwrap(), root);
}

#[test]
fn unmarked_directory_never_adopted_or_overwritten() {
    let d = TestDir::new();
    let exe = d.executable("candidate.exe");
    let root = d.0.join(PREVIEW_DIR);
    fs::create_dir(&root).unwrap();
    let sentinel = root.join("maxnova_config.json");
    fs::write(&sentinel, b"other configuration").unwrap();
    assert!(prepare_preview_data_root(&exe).is_err());
    assert!(!root.join(MARKER).exists());
    assert_eq!(fs::read(sentinel).unwrap(), b"other configuration");
}

#[test]
fn marker_modified_or_replaced_by_directory_rejected() {
    let d = TestDir::new();
    let exe = d.executable("candidate.exe");
    let root = prepare_preview_data_root(&exe).unwrap();
    let owner = root.join(MARKER);
    fs::write(&owner, b"foreign marker").unwrap();
    assert!(prepare_preview_data_root(&exe).is_err());
    fs::remove_file(&owner).unwrap();
    fs::create_dir(&owner).unwrap();
    assert!(prepare_preview_data_root(&exe).is_err());
}

#[test]
fn config_io_rejects_directory_leaf_and_relative_parent() {
    let d = TestDir::new();
    let directory = d.0.join("config.json");
    fs::create_dir(&directory).unwrap();
    assert!(verify_preview_config_path(&directory).is_err());
    assert!(verify_preview_config_path(Path::new("../original/config.json")).is_err());
    assert!(verify_preview_config_path(&d.0.join("../other/config.json")).is_err());
    let safe = d.0.join("fresh/config.json");
    assert!(verify_preview_config_path(&safe).is_ok());
}

#[test]
fn hardlinked_original_config_never_read_or_adopted() {
    let d = TestDir::new();
    let exe = d.executable("candidate.exe");
    let root = prepare_preview_data_root(&exe).unwrap();
    let old = d.0.join("original-config.json");
    fs::write(&old, b"sentinel").unwrap();
    let cfg = root.join("maxnova_config.json");
    fs::hard_link(&old, &cfg).unwrap();
    assert!(prepare_preview_data_root(&exe).is_err());
    assert!(verify_preview_config_path(&cfg).is_err());
    assert_eq!(fs::read(&old).unwrap(), b"sentinel");
}

#[cfg(unix)]
#[test]
fn redirected_root_executable_and_every_ancestor_rejected() {
    use std::os::unix::fs::symlink;
    let d = TestDir::new();
    let exe = d.executable("candidate.exe");
    let old = d.0.join("original");
    fs::create_dir(&old).unwrap();
    let old_cfg = old.join("maxnova_config.json");
    fs::write(&old_cfg, b"old bytes").unwrap();
    symlink(&old, d.0.join(PREVIEW_DIR)).unwrap();
    assert!(prepare_preview_data_root(&exe).is_err());
    assert_eq!(fs::read(&old_cfg).unwrap(), b"old bytes");
    assert!(!old.join(MARKER).exists());
    symlink(&exe, d.0.join("exe-link")).unwrap();
    assert!(prepare_preview_data_root(&d.0.join("exe-link")).is_err());
    let real = d.0.join("real");
    fs::create_dir(&real).unwrap();
    fs::write(real.join("candidate.exe"), b"x").unwrap();
    symlink(&real, d.0.join("parent-alias")).unwrap();
    assert!(prepare_preview_data_root(&d.0.join("parent-alias/candidate.exe")).is_err());
    assert!(!real.join(PREVIEW_DIR).exists());
}

#[cfg(unix)]
#[test]
fn config_leaf_nested_browser_and_missing_aliases_rejected() {
    use std::os::unix::fs::symlink;
    let d = TestDir::new();
    let exe = d.executable("candidate.exe");
    let root = prepare_preview_data_root(&exe).unwrap();
    let old = d.0.join("old");
    fs::create_dir(&old).unwrap();
    let secret = old.join("config.json");
    fs::write(&secret, b"unchanged").unwrap();
    let config = root.join("maxnova_config.json");
    symlink(&secret, &config).unwrap();
    assert!(verify_preview_config_path(&config).is_err());
    assert!(prepare_preview_data_root(&exe).is_err());
    fs::remove_file(&config).unwrap();
    let browser = root.join("WebView2Data-Rust");
    fs::create_dir(&browser).unwrap();
    symlink(&old, browser.join("nested-alias")).unwrap();
    assert!(prepare_preview_data_root(&exe).is_err());
    assert!(verify_preview_config_path(&browser.join("nested-alias/new/config.json")).is_err());
    fs::remove_file(browser.join("nested-alias")).unwrap();
    symlink(d.0.join("does-not-exist"), &config).unwrap();
    assert!(verify_preview_config_path(&config).is_err());
    assert_eq!(fs::read(secret).unwrap(), b"unchanged");
}

#[cfg(unix)]
#[test]
fn marker_link_cannot_claim_ownership() {
    use std::os::unix::fs::symlink;
    let d = TestDir::new();
    let exe = d.executable("candidate.exe");
    let root = prepare_preview_data_root(&exe).unwrap();
    let marker = root.join(MARKER);
    let old = d.0.join("original-marker");
    fs::rename(&marker, &old).unwrap();
    symlink(&old, &marker).unwrap();
    assert!(prepare_preview_data_root(&exe).is_err());
    assert!(old.is_file());
}

#[test]
fn copied_marker_cannot_recognize_different_directory_at_same_path() {
    let d = TestDir::new();
    let exe = d.executable("candidate.exe");
    let owner = PreviewStoreOwner::establish(&exe).unwrap();
    let root = owner.root().to_owned();
    let archive = d.0.join("old-preview");
    fs::rename(&root, &archive).unwrap();
    fs::create_dir(&root).unwrap();
    fs::copy(archive.join(MARKER), root.join(MARKER)).unwrap();
    fs::write(root.join("maxnova_config.json"), b"foreign config").unwrap();
    assert!(owner.verify_config().is_err());
    assert!(PreviewStoreOwner::establish(&exe).is_err());
    assert_eq!(
        fs::read(root.join("maxnova_config.json")).unwrap(),
        b"foreign config"
    );
}
fn fake_assets(d: &TestDir) -> PathBuf {
    let web = d.0.join("web");
    fs::create_dir(&web).unwrap();
    fs::create_dir(web.join("pages")).unwrap();
    fs::create_dir(web.join("assets")).unwrap();
    for n in PREVIEW_WEB_ASSETS {
        fs::write(web.join(n), b"fixture").unwrap();
    }
    web
}
#[test]
fn only_complete_sibling_assets_and_no_external_fallback() {
    let d = TestDir::new();
    let exe = d.executable("candidate.exe");
    let unrelated = d.0.join("previous-engine-web");
    fs::create_dir(&unrelated).unwrap();
    fs::write(unrelated.join("index.html"), b"legacy").unwrap();
    assert!(prepare_preview_web_dir(&exe, Some(&unrelated)).is_err());
    assert!(prepare_preview_web_dir(&exe, None).is_err());
    let web = fake_assets(&d);
    assert_eq!(
        prepare_preview_web_dir(&exe, Some(&web)).unwrap(),
        fs::canonicalize(&web).unwrap()
    );
    assert!(prepare_preview_web_dir(&exe, Some(&unrelated)).is_err());
    fs::remove_file(web.join("app.js")).unwrap();
    assert!(prepare_preview_web_dir(&exe, None).is_err());
    assert_eq!(fs::read(unrelated.join("index.html")).unwrap(), b"legacy");
}
#[cfg(unix)]
#[test]
fn sibling_asset_link_refused() {
    use std::os::unix::fs::symlink;
    let d = TestDir::new();
    let exe = d.executable("candidate.exe");
    let web = fake_assets(&d);
    let outside = d.0.join("legacy-js");
    fs::write(&outside, b"legacy").unwrap();
    fs::remove_file(web.join("app.js")).unwrap();
    symlink(&outside, web.join("app.js")).unwrap();
    assert!(prepare_preview_web_dir(&exe, None).is_err());
    assert_eq!(fs::read(outside).unwrap(), b"legacy");
}

#[test]
fn native_distinct_default_and_explicit_owner_never_adopt_old_data() {
    let d = TestDir::new();
    let exe = d.executable("candidate.exe");
    let preview = PreviewStoreOwner::establish(&exe).unwrap();
    let native = NativeStoreOwner::establish(&exe, None).unwrap();
    assert_ne!(preview.root(), native.root());
    assert!(native.root().ends_with(NATIVE_DIR));
    assert_eq!(
        NativeStoreOwner::establish(&exe, None).unwrap().root(),
        native.root()
    );
    assert!(NativeStoreOwner::establish(&exe, Some(preview.root())).is_err());
    assert!(NativeStoreOwner::establish(&exe, Some(&preview.root().join("new-native"))).is_err());
    let old = d.0.join("legacy");
    fs::create_dir(&old).unwrap();
    fs::write(old.join("maxnova_config.json"), b"legacy config").unwrap();
    assert!(NativeStoreOwner::establish(&exe, Some(&old)).is_err());
    assert!(!old.join(NATIVE_MARKER).exists());
    assert_eq!(
        fs::read(old.join("maxnova_config.json")).unwrap(),
        b"legacy config"
    );
    let explicit = d.0.join("new-controlled-hardware-data");
    let custom = NativeStoreOwner::establish(&exe, Some(&explicit)).unwrap();
    assert!(custom.verify_config().is_ok());
    assert_eq!(
        NativeStoreOwner::establish(&exe, Some(&explicit))
            .unwrap()
            .root(),
        custom.root()
    );
}

#[test]
fn native_marker_copy_and_hardlinked_config_refused() {
    let d = TestDir::new();
    let exe = d.executable("candidate.exe");
    let owner = NativeStoreOwner::establish(&exe, None).unwrap();
    let old = d.0.join("original.json");
    fs::write(&old, b"original bytes").unwrap();
    fs::hard_link(&old, owner.config_path()).unwrap();
    assert!(owner.verify_config().is_err());
    assert!(NativeStoreOwner::establish(&exe, None).is_err());
    fs::remove_file(owner.config_path()).unwrap();
    let archive = d.0.join("native-archive");
    fs::rename(owner.root(), &archive).unwrap();
    fs::create_dir(owner.root()).unwrap();
    fs::copy(
        archive.join(NATIVE_MARKER),
        owner.root().join(NATIVE_MARKER),
    )
    .unwrap();
    assert!(owner.verify_config().is_err());
    assert!(NativeStoreOwner::establish(&exe, None).is_err());
    assert_eq!(fs::read(&old).unwrap(), b"original bytes");
}

#[cfg(unix)]
#[test]
fn non_unicode_marker_inputs_fail_before_any_root_creation() {
    use std::os::unix::ffi::OsStringExt;
    let d = TestDir::new();
    let bad =
        d.0.join(std::ffi::OsString::from_vec(b"bad\xff.exe".to_vec()));
    fs::write(&bad, b"x").unwrap();
    assert!(PreviewStoreOwner::establish(&bad).is_err());
    assert!(NativeStoreOwner::establish(&bad, None).is_err());
    assert!(!d.0.join(PREVIEW_DIR).exists());
    assert!(!d.0.join(NATIVE_DIR).exists());
    let exe = d.executable("candidate.exe");
    let invalid =
        d.0.join(std::ffi::OsString::from_vec(b"native-\xff".to_vec()));
    assert!(NativeStoreOwner::establish(&exe, Some(&invalid)).is_err());
    assert!(!invalid.exists());
    assert!(PreviewStoreOwner::establish(&exe).is_ok());
}

#[test]
fn static_reader_bounds_and_regular_ownership() {
    let d = TestDir::new();
    let web = fake_assets(&d);
    let good = web.join("maxnova.js");
    fs::write(&good, b"four").unwrap();
    assert_eq!(
        read_checked_static_asset(&web, Path::new("maxnova.js"), 4).unwrap(),
        b"four"
    );
    assert!(read_checked_static_asset(&web, Path::new("maxnova.js"), 3).is_err());
    assert!(read_checked_static_asset(&web, Path::new("../maxnova.js"), 4).is_err());
    assert!(read_checked_static_asset(&web, Path::new("assets/name:stream"), 4).is_err());
    assert!(read_checked_static_asset(&web, Path::new("assets/.hidden"), 4).is_err());
    fs::write(&good, b"").unwrap();
    assert!(read_checked_static_asset(&web, Path::new("maxnova.js"), 4).is_err());
    let old = d.0.join("old");
    fs::write(&old, b"secret").unwrap();
    fs::remove_file(&good).unwrap();
    fs::hard_link(&old, &good).unwrap();
    assert!(read_checked_static_asset(&web, Path::new("maxnova.js"), 8).is_err());
    fs::remove_file(&good).unwrap();
    assert_eq!(fs::read(&old).unwrap(), b"secret");
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&old, &good).unwrap();
        assert!(read_checked_static_asset(&web, Path::new("maxnova.js"), 8).is_err());
        fs::remove_file(&good).unwrap();
        let outside = d.0.join("outside");
        fs::create_dir(&outside).unwrap();
        fs::write(outside.join("logo.png"), b"secret").unwrap();
        fs::rename(web.join("assets"), web.join("original-assets")).unwrap();
        std::os::unix::fs::symlink(&outside, web.join("assets")).unwrap();
        assert!(read_checked_static_asset(&web, Path::new("assets/logo.png"), 8).is_err());
        assert_eq!(fs::read(outside.join("logo.png")).unwrap(), b"secret");
    }
}
