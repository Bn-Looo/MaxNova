use std::path::PathBuf;

/// Required WebView2 browser flags so Chromium NEVER allocates VRAM on RTX 5070 Ti.
pub const WEBVIEW2_GPU_SAFE_ARGS: &str =
    "--proxy-bypass-list=127.0.0.1;localhost --disable-gpu --disable-gpu-compositing";

pub const SINGLE_INSTANCE_MUTEX_GLOBAL: &str = "Global\\MaxNovaRustDesktopSingleInstance";
pub const SINGLE_INSTANCE_MUTEX_LOCAL: &str = "Local\\MaxNovaRustDesktopSingleInstance";
pub const SHOW_EVENT_GLOBAL: &str = "Global\\MaxNovaRustDesktopShowEvent";
pub const SHOW_EVENT_LOCAL: &str = "Local\\MaxNovaRustDesktopShowEvent";

/// Configure WebView2 environment variables BEFORE Tauri/WebView2 initializes.
/// Guarantees 0 MiB dGPU VRAM usage and isolates profile from legacy C# MaxNova.exe.
pub fn configure_webview2_environment() -> PathBuf {
    let existing = std::env::var("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS").unwrap_or_default();
    let merged = if existing.trim().is_empty() {
        WEBVIEW2_GPU_SAFE_ARGS.to_string()
    } else {
        let mut s = existing.trim().to_string();
        for flag in WEBVIEW2_GPU_SAFE_ARGS.split_whitespace() {
            if !s.contains(flag) {
                s.push(' ');
                s.push_str(flag);
            }
        }
        s
    };
    std::env::set_var("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS", merged);

    let data_dir = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join("MaxNova")
        .join("WebView2Data-Rust");
    let _ = std::fs::create_dir_all(&data_dir);
    std::env::set_var("WEBVIEW2_USER_DATA_FOLDER", &data_dir);
    data_dir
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
                let global_w = to_wide(SINGLE_INSTANCE_MUTEX_GLOBAL);
                let mut h_mutex = CreateMutexW(null(), 1, global_w.as_ptr());
                let mut last_err = GetLastError();
                if h_mutex.is_null() && last_err == ERROR_ACCESS_DENIED {
                    use_global = false;
                    let local_w = to_wide(SINGLE_INSTANCE_MUTEX_LOCAL);
                    h_mutex = CreateMutexW(null(), 1, local_w.as_ptr());
                    last_err = GetLastError();
                }

                if h_mutex.is_null() {
                    // Fail open rather than preventing user from launching app.
                    return Some(Self {
                        mutex_handle: null_mut(),
                        show_event_handle: null_mut(),
                        use_global,
                    });
                }

                if last_err == ERROR_ALREADY_EXISTS {
                    signal_existing_instance(use_global);
                    CloseHandle(h_mutex);
                    return None;
                }

                let ev_name = if use_global {
                    SHOW_EVENT_GLOBAL
                } else {
                    SHOW_EVENT_LOCAL
                };
                let ev_w = to_wide(ev_name);
                let mut h_event = CreateEventW(null(), 0, 0, ev_w.as_ptr());
                if h_event.is_null() && use_global {
                    let local_ev = to_wide(SHOW_EVENT_LOCAL);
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

    fn signal_existing_instance(use_global: bool) {
        let names: &[&str] = if use_global {
            &[SHOW_EVENT_GLOBAL, SHOW_EVENT_LOCAL]
        } else {
            &[SHOW_EVENT_LOCAL, SHOW_EVENT_GLOBAL]
        };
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
}

#[cfg(windows)]
pub use imp::{apply_dark_titlebar, SingleInstanceGuard};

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
