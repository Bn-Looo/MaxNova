#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod cli;
mod embedded;
mod tray;
mod win32;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use tauri::{AppHandle, Manager, State, WebviewUrl, WebviewWindowBuilder, WindowEvent};
use tokio::sync::watch;

use crate::cli::{resolve_web_dir, usage_text, CliArgs};
use crate::embedded::EmbeddedServerHandle;

/// JS bridge injected before page scripts so existing `web/maxnova.js` calls to
/// `window.chrome.webview.postMessage({ type: "theme" | "close_decision", ... })`
/// route seamlessly to native Tauri 2 commands without modifying legacy web assets.
const WEBVIEW_BRIDGE_JS: &str = r#"
(() => {
  if (window.__MAXNOVA_RUST_BRIDGE__) return;
  window.__MAXNOVA_RUST_BRIDGE__ = true;

  function invokeTauri(cmd, args) {
    try {
      const fn =
        (window.__TAURI__ && window.__TAURI__.core && window.__TAURI__.core.invoke) ||
        (window.__TAURI_INTERNALS__ && window.__TAURI_INTERNALS__.invoke);
      if (typeof fn === "function") {
        return fn(cmd, args || {});
      }
    } catch (_) {}
    return Promise.resolve();
  }

  window.chrome = window.chrome || {};
  window.chrome.webview = window.chrome.webview || {};
  const origPost = typeof window.chrome.webview.postMessage === "function"
    ? window.chrome.webview.postMessage.bind(window.chrome.webview)
    : null;

  window.chrome.webview.postMessage = (msg) => {
    try {
      const payload = typeof msg === "string" ? JSON.parse(msg) : msg;
      if (payload && payload.type === "theme") {
        invokeTauri("set_dark_titlebar", { dark: payload.dark !== false });
        return;
      }
      if (payload && payload.type === "close_decision") {
        invokeTauri("handle_close_decision", { action: String(payload.action || "exit") });
        return;
      }
    } catch (_) {}
    if (origPost) origPost(msg);
  };
})();
"#;

struct DesktopState {
    server: Mutex<Option<EmbeddedServerHandle>>,
    runtime: tokio::runtime::Handle,
    exiting: Arc<AtomicBool>,
    allow_close: Arc<AtomicBool>,
}

impl DesktopState {
    fn shutdown_server_blocking(&self) {
        if let Ok(mut guard) = self.server.lock() {
            if let Some(handle) = guard.take() {
                handle.signal_shutdown();
                let _ = self.runtime.block_on(async move {
                    handle.shutdown().await;
                });
            }
        }
    }

    fn signal_service_start(&self) {
        if let Ok(guard) = self.server.lock() {
            if let Some(handle) = guard.as_ref() {
                handle.request_service_start();
            }
        }
    }

    fn signal_service_stop(&self) {
        if let Ok(guard) = self.server.lock() {
            if let Some(handle) = guard.as_ref() {
                handle.request_service_stop();
            }
        }
    }
}

#[tauri::command]
fn set_dark_titlebar(window: tauri::WebviewWindow, dark: bool) {
    apply_dark_to_window(&window, dark);
}

#[tauri::command]
fn handle_close_decision(app: AppHandle, state: State<'_, DesktopState>, action: String) {
    if action.eq_ignore_ascii_case("tray") {
        if let Some(win) = app.get_webview_window("main") {
            let _ = win.hide();
        }
    } else {
        perform_graceful_exit(&app, &state);
    }
}

#[tauri::command]
fn service_start(state: State<'_, DesktopState>) {
    state.signal_service_start();
}

#[tauri::command]
fn service_stop(state: State<'_, DesktopState>) {
    state.signal_service_stop();
}

#[tauri::command]
fn request_exit(app: AppHandle, state: State<'_, DesktopState>) {
    perform_graceful_exit(&app, &state);
}

fn apply_dark_to_window(window: &tauri::WebviewWindow, dark: bool) {
    #[cfg(windows)]
    {
        if let Ok(hwnd) = window.hwnd() {
            win32::apply_dark_titlebar(hwnd.0 as isize, dark);
        }
    }
    #[cfg(not(windows))]
    {
        let _ = (window, dark);
    }
}

fn perform_graceful_exit(app: &AppHandle, state: &DesktopState) {
    if state.exiting.swap(true, Ordering::SeqCst) {
        return;
    }
    state.allow_close.store(true, Ordering::SeqCst);
    if let Some(win) = app.get_webview_window("main") {
        let _ = win.hide();
    }
    state.shutdown_server_blocking();
    app.exit(0);
}

fn main() {
    let args = CliArgs::parse_from_env();
    if args.show_help {
        print!("{}", usage_text());
        return;
    }

    // CRITICAL: Must run BEFORE initializing Tauri/WebView2 so Chromium uses 0 MiB on RTX 5070 Ti.
    let _wv_data_dir = win32::configure_webview2_environment();

    let web_dir = resolve_web_dir(args.web_dir.as_ref());

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("failed to build tokio runtime");
    let rt_handle = rt.handle().clone();
    let (shutdown_tx, shutdown_rx) = watch::channel(false);

    if args.headless {
        let handle = match rt.block_on(embedded::start_embedded_server(
            args.port,
            args.mode.clone(),
            web_dir,
            shutdown_rx.clone(),
        )) {
            Ok(h) => h,
            Err(err) => {
                eprintln!("MaxNova-Rust headless server bind error: {err:#}");
                std::process::exit(1);
            }
        };
        let mut wait_rx = shutdown_rx;
        let mut server_rx = handle.subscribe_shutdown();
        let sig_tx = shutdown_tx.clone();
        rt.block_on(async move {
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {
                    let _ = sig_tx.send(true);
                }
                _ = wait_rx.changed() => {}
                _ = server_rx.changed() => {}
            }
            handle.shutdown().await;
        });
        std::process::exit(0);
    }

    // Single-instance protection in GUI mode (bypassed via --no-single-instance for isolated tests).
    let single_instance = if args.no_single_instance {
        None
    } else {
        match win32::SingleInstanceGuard::acquire() {
            Some(guard) => Some(guard),
            None => return,
        }
    };

    let server_handle = match rt.block_on(embedded::start_embedded_server(
        args.port,
        args.mode.clone(),
        web_dir,
        shutdown_rx,
    )) {
        Ok(h) => h,
        Err(err) => {
            eprintln!("MaxNova-Rust failed to start loopback server on 127.0.0.1:{}: {err:#}", args.port);
            std::process::exit(1);
        }
    };

    let target_url = format!("http://127.0.0.1:{}/", server_handle.port);
    let port = server_handle.port;
    let exiting = Arc::new(AtomicBool::new(false));
    let allow_close = Arc::new(AtomicBool::new(false));

    let state = DesktopState {
        server: Mutex::new(Some(server_handle)),
        runtime: rt_handle,
        exiting: exiting.clone(),
        allow_close: allow_close.clone(),
    };

    let app = tauri::Builder::default()
        .manage(state)
        .invoke_handler(tauri::generate_handler![
            set_dark_titlebar,
            handle_close_decision,
            service_start,
            service_stop,
            request_exit,
        ])
        .setup(move |app| {
            let url = tauri::Url::parse(&target_url)
                .expect("loopback URL must be valid");
            let win = WebviewWindowBuilder::new(app, "main", WebviewUrl::External(url))
                .title("MaxNova v5.0")
                .inner_size(1380.0, 880.0)
                .min_inner_size(960.0, 640.0)
                .resizable(true)
                .center()
                .initialization_script(WEBVIEW_BRIDGE_JS)
                .build()?;

            apply_dark_to_window(&win, true);

            let app_handle = app.handle().clone();
            let app_start = app_handle.clone();
            let app_stop = app_handle.clone();
            tray::setup_tray(
                &app_handle,
                port,
                move || {
                    if let Some(st) = app_start.try_state::<DesktopState>() {
                        st.signal_service_start();
                    }
                },
                move || {
                    if let Some(st) = app_stop.try_state::<DesktopState>() {
                        st.signal_service_stop();
                    }
                },
                move |ah| {
                    if let Some(st) = ah.try_state::<DesktopState>() {
                        perform_graceful_exit(ah, &st);
                    } else {
                        ah.exit(0);
                    }
                },
            )?;

            if let Some(guard) = single_instance.as_ref() {
                let ah = app.handle().clone();
                guard.spawn_show_listener(move || {
                    tray::restore_main_window(&ah);
                });
            }

            // Keep single-instance mutex alive for the full app lifetime.
            if let Some(guard) = single_instance {
                app.manage(guard);
            }

            Ok(())
        })
        .on_window_event(move |window, event| {
            if let WindowEvent::CloseRequested { api, .. } = event {
                let app = window.app_handle();
                if let Some(st) = app.try_state::<DesktopState>() {
                    if st.allow_close.load(Ordering::SeqCst) {
                        return;
                    }
                }
                api.prevent_close();
                if let Some(wv) = app.get_webview_window("main") {
                    let js = r#"
                        (function() {
                            try {
                                if (typeof window.onHostCloseRequest === "function") {
                                    window.onHostCloseRequest();
                                    return;
                                }
                            } catch (_) {}
                            try {
                                if (window.chrome && window.chrome.webview && typeof window.chrome.webview.postMessage === "function") {
                                    window.chrome.webview.postMessage({ type: "close_decision", action: "exit" });
                                    return;
                                }
                            } catch (_) {}
                            try {
                                const fn = (window.__TAURI__ && window.__TAURI__.core && window.__TAURI__.core.invoke)
                                    || (window.__TAURI_INTERNALS__ && window.__TAURI_INTERNALS__.invoke);
                                if (typeof fn === "function") fn("handle_close_decision", { action: "exit" });
                            } catch (_) {}
                        })();
                    "#;
                    if wv.eval(js).is_err() {
                        if let Some(st) = app.try_state::<DesktopState>() {
                            perform_graceful_exit(app, &st);
                        }
                    }
                } else if let Some(st) = app.try_state::<DesktopState>() {
                    perform_graceful_exit(app, &st);
                }
            }
        })
        .build(tauri::generate_context!())
        .expect("error while building MaxNova-Rust Tauri application");

    app.run(|app_handle, event| {
        if let tauri::RunEvent::Exit = event {
            if let Some(st) = app_handle.try_state::<DesktopState>() {
                st.shutdown_server_blocking();
            }
        }
    });
}
