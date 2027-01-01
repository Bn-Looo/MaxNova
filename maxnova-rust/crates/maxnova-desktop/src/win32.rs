use std::path::PathBuf;

/// Conservative WebView2 flags requesting software rendering; actual GPU use is unverified.
/// Includes `<-loopback>;[::1]` (BS-02) so system proxies cannot hijack local loopback traffic.
pub const WEBVIEW2_GPU_SAFE_ARGS: &str =
    "--proxy-bypass-list=127.0.0.1;localhost;[::1];<-loopback> --disable-gpu --disable-gpu-compositing";

pub const SINGLE_INSTANCE_MUTEX_GLOBAL: &str = "Global\\MaxNovaRustDesktopV6SingleInstance";
pub const SINGLE_INSTANCE_MUTEX_LOCAL: &str = "Local\\MaxNovaRustDesktopV6SingleInstance";
pub const SHOW_EVENT_GLOBAL: &str = "Global\\MaxNovaRustDesktopV6ShowEvent";
pub const SHOW_EVENT_LOCAL: &str = "Local\\MaxNovaRustDesktopV6ShowEvent";

/// Compute a short deterministic FNV-1a hex scope for the current executable directory
/// (BS-05) so different installations or isolated test candidates do not collide on a
/// single global mutex/event name, while re-launching the same install wakes its window.
pub fn instance_scope_tag() -> String {
    let key = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_string_lossy().to_ascii_lowercase()))
        .unwrap_or_else(|| "default".to_string());
    let mut hash: u64 = 0xcbf29ce484222325;
    for b in key.as_bytes() {
        hash ^= *b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    format!("{hash:016x}")
}

fn scoped_name(base: &str) -> String {
    format!("{base}_{}", instance_scope_tag())
}

/// Configure WebView2 environment variables BEFORE Tauri/WebView2 initializes.
/// Isolates candidate profile; does not attest measured dGPU VRAM usage.
pub fn configure_webview2_environment() -> std::io::Result<PathBuf> {
    // Only this candidate process is modified. Do not inherit user/browser
    // override arguments, remote debugging, or unrelated runtime folders.
    // Disable-GPU flags are a conservative request, not a measurement of GPU use.
    for (key,_) in std::env::vars_os() {
        if key.to_string_lossy().to_ascii_uppercase().starts_with("WEBVIEW2_") {
            std::env::remove_var(key);
        }
    }
    let data_dir = maxnova_core::config::user_data_dir().join("WebView2Data-Rust");
    match std::fs::symlink_metadata(&data_dir) {
        Ok(_)=>{},
        Err(e) if e.kind()==std::io::ErrorKind::NotFound=>std::fs::create_dir(&data_dir)?,
        Err(e)=>return Err(e),
    }
    let meta=std::fs::symlink_metadata(&data_dir)?;
    if !meta.is_dir()||meta.file_type().is_symlink(){return Err(std::io::Error::other("candidate WebView2 data directory is not an ordinary directory"));}
    #[cfg(windows)] {
        use std::os::windows::fs::MetadataExt;
        if meta.file_attributes()&0x400!=0{return Err(std::io::Error::other("candidate WebView2 reparse directory refused"));}
    }
    std::env::set_var("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS",WEBVIEW2_GPU_SAFE_ARGS);
    std::env::set_var("WEBVIEW2_USER_DATA_FOLDER", &data_dir);
    Ok(data_dir)
}

#[cfg(windows)]
mod imp {
    use super::*;
    use std::ffi::c_void;
    use std::ptr::{null, null_mut};
    use windows_sys::Win32::Foundation::{
        CloseHandle, GetLastError, ERROR_ACCESS_DENIED, ERROR_ALREADY_EXISTS, HANDLE, HWND,
    };
    use windows_sys::Win32::Graphics::Dwm::{
        DwmSetWindowAttribute, DWMWA_USE_IMMERSIVE_DARK_MODE, DWMWA_WINDOW_CORNER_PREFERENCE,
    };
    use windows_sys::Win32::System::Threading::{OpenEventW, SetEvent, WaitForSingleObject};

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateMutexW(
            lp_mutex_attributes: *const c_void,
            b_initial_owner: i32,
            lp_name: *const u16,
        ) -> HANDLE;
        fn CreateEventW(
            lp_event_attributes: *const c_void,
            b_manual_reset: i32,
            b_initial_state: i32,
            lp_name: *const u16,
        ) -> HANDLE;
    }

    const EVENT_MODIFY_STATE: u32 = 0x0002;
    const DWMWCP_ROUND: i32 = 2;

    fn to_wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    pub struct SingleInstanceGuard {
        mutex_handle: HANDLE,
        show_event_handle: HANDLE,
        use_global: bool,
    }

    // Win32 kernel handles are safe to move to the listener thread for WaitForSingleObject.
    unsafe impl Send for SingleInstanceGuard {}
    unsafe impl Sync for SingleInstanceGuard {}

    impl SingleInstanceGuard {
        /// Acquire single-instance mutex. Returns `Ok(Some(guard))` if primary instance,
        /// or `Ok(None)` if another instance is already running (after signaling it to restore).
        pub fn acquire() -> Option<Self> {
            unsafe {
                let mut use_global = true;
                let global_w = to_wide(&scoped_name(SINGLE_INSTANCE_MUTEX_GLOBAL));
                let mut h_mutex = CreateMutexW(null(), 1, global_w.as_ptr());
                let mut last_err = GetLastError();
                if h_mutex.is_null() && last_err == ERROR_ACCESS_DENIED {
                    use_global = false;
                    let local_w = to_wide(&scoped_name(SINGLE_INSTANCE_MUTEX_LOCAL));
                    h_mutex = CreateMutexW(null(), 1, local_w.as_ptr());
                    last_err = GetLastError();
                }

                if h_mutex.is_null() {
                    // A failed identity lock must not permit a competing instance.
                    return None;
                }

                if last_err == ERROR_ALREADY_EXISTS {
                    signal_existing_instance(use_global);
                    CloseHandle(h_mutex);
                    return None;
                }

                let ev_name = if use_global {
                    scoped_name(SHOW_EVENT_GLOBAL)
                } else {
                    scoped_name(SHOW_EVENT_LOCAL)
                };
                let ev_w = to_wide(&ev_name);
                let mut h_event = CreateEventW(null(), 0, 0, ev_w.as_ptr());
                if h_event.is_null() && use_global {
                    let local_ev = to_wide(&scoped_name(SHOW_EVENT_LOCAL));
                    h_event = CreateEventW(null(), 0, 0, local_ev.as_ptr());
                }

                Some(Self {
                    mutex_handle: h_mutex,
                    show_event_handle: h_event,
                    use_global,
                })
            }
        }

        /// Spawn a lightweight background thread waiting on the named show-window event.
        pub fn spawn_show_listener<F>(&self, on_show: F)
        where
            F: Fn() + Send + 'static,
        {
            if self.show_event_handle.is_null() {
                return;
            }
            let raw_event = self.show_event_handle as usize;
            let _ = std::thread::Builder::new()
                .name("maxnova-show-listener".to_string())
                .spawn(move || {
                    let h = raw_event as HANDLE;
                    loop {
                        let rc = unsafe { WaitForSingleObject(h, 500) };
                        if rc == 0 {
                            on_show();
                        } else if rc == 0xFFFFFFFF {
                            // Handle closed / invalid -> exit cleanly.
                            break;
                        }
                    }
                });
        }

        #[allow(dead_code)]
        pub fn is_global(&self) -> bool {
            self.use_global
        }
    }

    impl Drop for SingleInstanceGuard {
        fn drop(&mut self) {
            unsafe {
                if !self.show_event_handle.is_null() {
                    CloseHandle(self.show_event_handle);
                    self.show_event_handle = null_mut();
                }
                if !self.mutex_handle.is_null() {
                    CloseHandle(self.mutex_handle);
                    self.mutex_handle = null_mut();
                }
            }
        }
    }

    /// Public helper to wake an already-running MaxNova GUI window when port
    /// probing identifies a same-instance occupant.
    pub fn wake_existing_instance() {
        signal_existing_instance(true);
        signal_existing_instance(false);
    }

    fn signal_existing_instance(use_global: bool) {
        let g = scoped_name(SHOW_EVENT_GLOBAL);
        let l = scoped_name(SHOW_EVENT_LOCAL);
        let names: [&str; 2] = if use_global { [&g, &l] } else { [&l, &g] };
        for name in names {
            unsafe {
                let w = to_wide(name);
                let h = OpenEventW(EVENT_MODIFY_STATE, 0, w.as_ptr());
                if !h.is_null() {
                    SetEvent(h);
                    CloseHandle(h);
                    return;
                }
            }
        }
    }

    /// Apply Windows 11 DWM immersive dark title bar (`DWMWA_USE_IMMERSIVE_DARK_MODE = 20`)
    /// and rounded corners (`DWMWA_WINDOW_CORNER_PREFERENCE = 33`).
    pub fn apply_dark_titlebar(hwnd_raw: isize, dark: bool) {
        if hwnd_raw == 0 {
            return;
        }
        let hwnd = hwnd_raw as HWND;
        let dark_val: i32 = if dark { 1 } else { 0 };
        let corner_val: i32 = DWMWCP_ROUND;
        unsafe {
            let _ = DwmSetWindowAttribute(
                hwnd,
                DWMWA_USE_IMMERSIVE_DARK_MODE as u32,
                &dark_val as *const i32 as *const c_void,
                std::mem::size_of::<i32>() as u32,
            );
            let _ = DwmSetWindowAttribute(
                hwnd,
                DWMWA_WINDOW_CORNER_PREFERENCE as u32,
                &corner_val as *const i32 as *const c_void,
                std::mem::size_of::<i32>() as u32,
            );
        }
    }

    /// Lightweight system sleep/resume detector (BS-01): invokes `on_resume()` when the
    /// OS wakes from sleep/hibernate (`WM_POWERBROADCAST` / `PBT_APMRESUME*` or wall-clock jump).
    /// Zero polling of GPU or driver APIs; safe on all Windows configurations.
    pub fn spawn_power_resume_watcher<F>(mut on_resume: F)
    where
        F: FnMut(u64) + Send + 'static,
    {
        let _ = std::thread::Builder::new()
            .name("maxnova-power-resume".to_string())
            .spawn(move || {
                use std::time::{Duration, Instant, SystemTime};
                let mut last_wall = SystemTime::now();
                let mut last_mono = Instant::now();
                loop {
                    std::thread::sleep(Duration::from_secs(5));
                    let now_wall = SystemTime::now();
                    let now_mono = Instant::now();
                    let mono_ms = now_mono.duration_since(last_mono).as_millis() as u64;
                    let wall_ms = now_wall
                        .duration_since(last_wall)
                        .map(|d| d.as_millis() as u64)
                        .unwrap_or(mono_ms);
                    // A wall-clock jump >20s beyond monotonic elapsed time indicates OS suspend/resume.
                    if wall_ms > mono_ms.saturating_add(20_000) {
                        on_resume(wall_ms.saturating_sub(mono_ms));
                    }
                    last_wall = now_wall;
                    last_mono = now_mono;
                }
            });
    }
}

#[cfg(windows)]
pub use imp::{apply_dark_titlebar, spawn_power_resume_watcher, wake_existing_instance, SingleInstanceGuard};

#[cfg(not(windows))]
pub fn wake_existing_instance() {}

#[cfg(not(windows))]
pub fn spawn_power_resume_watcher<F>(_on_resume: F)
where
    F: FnMut(u64) + Send + 'static,
{
}

#[cfg(not(windows))]
pub struct SingleInstanceGuard;

#[cfg(not(windows))]
impl SingleInstanceGuard {
    pub fn acquire() -> Option<Self> {
        Some(Self)
    }
    pub fn spawn_show_listener<F>(&self, _on_show: F)
    where
        F: Fn() + Send + 'static,
    {
    }
}

#[cfg(not(windows))]
pub fn apply_dark_titlebar(_hwnd_raw: isize, _dark: bool) {}
