#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod cli;
mod embedded;
mod port_contract;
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
      if (typeof fn !== "function") return Promise.reject(new Error("native IPC unavailable"));
      return Promise.resolve(fn(cmd, args || {}));
    } catch (error) { return Promise.reject(error); }
  }

  window.__MAXNOVA_HOST_CLOSE__ = (action) => {
    if (action !== "tray" && action !== "exit") return Promise.reject(new Error("invalid host close action"));
    return invokeTauri("handle_close_decision", { action }).then(receipt => {
      if (!receipt || receipt.ok !== true || receipt.action !== action ||
          (action === "tray" && receipt.visible !== false)) {
        throw new Error("host close receipt unavailable");
      }
      return receipt;
    });
  };
  function reportFailure(action, error) {
    window.dispatchEvent(new CustomEvent("maxnova:host-action-error", {
      detail: { action, message: error instanceof Error ? error.message : String(error) }
    }));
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
        const pending=invokeTauri("set_dark_titlebar", { dark: payload.dark !== false });
        pending.catch(error=>reportFailure("theme",error));
        return pending;
      }
      if (payload && payload.type === "close_decision") {
        const pending=window.__MAXNOVA_HOST_CLOSE__(payload.action);
        pending.catch(error=>reportFailure(String(payload.action),error));
        return pending;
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
    ui_port: u16,
}

impl DesktopState {
    fn shutdown_server_blocking(&self) -> anyhow::Result<()> {
        let mut guard=self.server.lock().map_err(|_| anyhow::anyhow!("desktop shutdown state poisoned"))?;
        if let Some(handle)=guard.as_mut() {
            self.runtime.block_on(handle.shutdown())?;
            *guard=None;
        }
        Ok(())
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

// Scope both the application ACL and the command itself. A different local
// HTTP service, arbitrary localhost alias, path, credential-bearing URL or
// another webview may not control the native shell.
fn owned_ui_document(url: &tauri::Url, port: u16) -> bool {
    port != 0 && url.scheme() == "http" && url.host_str() == Some("127.0.0.1")
        && url.port_or_known_default() == Some(port)
        && url.username().is_empty() && url.password().is_none()
        && matches!(url.path(), "/" | "/index.html")
}
fn require_owned_ui(window: &tauri::WebviewWindow, port: u16) -> Result<(), String> {
    let url=window.url().map_err(|e|e.to_string())?;
    if window.label() != "main" || !owned_ui_document(&url,port) {
        return Err("native desktop action denied: unexpected window or origin".into());
    }
    Ok(())
}

#[tauri::command]
fn set_dark_titlebar(window: tauri::WebviewWindow, state: State<'_, DesktopState>, dark: bool) -> Result<(),String> {
    require_owned_ui(&window,state.ui_port)?;
    apply_dark_to_window(&window, dark);
    Ok(())
}

#[tauri::command]
async fn handle_close_decision(app: AppHandle, window: tauri::WebviewWindow, action: String) -> Result<serde_json::Value,String> {
    let port=app.try_state::<DesktopState>().ok_or("desktop state unavailable")?.ui_port;
    require_owned_ui(&window,port)?;
    match action.as_str() {
        "tray" => {
            let win=app.get_webview_window("main").ok_or("owned main window unavailable")?;
            win.hide().map_err(|e|e.to_string())?;
            if win.is_visible().map_err(|e|e.to_string())? {return Err("owned main window remained visible".into());}
            Ok(serde_json::json!({"ok":true,"action":"tray","visible":false}))
        }
        "exit" => {
            // Shutdown may wait for owned-server/job confirmation. Do not
            // synchronously block the GUI/event loop handling close.
            tauri::async_runtime::spawn_blocking(move||{
                let state=app.try_state::<DesktopState>().ok_or("desktop state unavailable")?;
                perform_graceful_exit(&app,&state)?;
                // The actual process exit is the proof; a surviving browser
                // may only see that shutdown and its exit request were issued.
                Ok(serde_json::json!({"ok":true,"action":"exit","exit_queued":true}))
            }).await.map_err(|e|e.to_string())?
        }
        _=>Err("invalid host close action".into()),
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
async fn request_exit(app: AppHandle, window: tauri::WebviewWindow) -> Result<serde_json::Value,String> {
    handle_close_decision(app,window,"exit".into()).await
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

fn perform_graceful_exit(app:&AppHandle,state:&DesktopState)->Result<(),String>{
    if state.exiting.swap(true,Ordering::SeqCst){return Err("desktop shutdown already in progress".into());}
    match state.shutdown_server_blocking(){
        Ok(())=>{
            state.allow_close.store(true,Ordering::SeqCst);
            // Destroy only our own webview; never enumerate/kill other browser jobs.
            if let Some(win)=app.get_webview_window("main"){
                if let Err(e)=win.destroy(){
                    tracing::error!("owned webview destruction not confirmed: {e}");
                    app.exit(2);return Err(e.to_string());
                }
            }
            let exit_app=app.clone();
            if let Err(e)=app.run_on_main_thread(move||exit_app.exit(0)){
                tracing::error!("could not queue owned desktop exit: {e}");
                app.exit(2);return Err(e.to_string());
            }
            Ok(())
        }
        Err(err)=>{
            tracing::error!("desktop shutdown not verified: {err:#}");
            state.exiting.store(false,Ordering::SeqCst);
            if let Some(win)=app.get_webview_window("main"){let _=win.show();}
            Err(format!("owned desktop shutdown not verified: {err:#}"))
        }
    }
}

fn queue_graceful_exit(app:&AppHandle){
    let owned=app.clone();
    tauri::async_runtime::spawn_blocking(move||{
        if let Some(state)=owned.try_state::<DesktopState>(){
            if let Err(err)=perform_graceful_exit(&owned,&state){
                tracing::warn!("desktop exit request unresolved: {err}");
            }
        }else{
            // No manager receipt means no blind exit/fake success.
            tracing::error!("desktop state unavailable; exit request refused");
        }
    });
}

fn show_fatal_error(headless: bool, title: &str, message: &str) {
    eprintln!("{message}");
    #[cfg(windows)]
    if !headless {
        use windows_sys::Win32::UI::WindowsAndMessaging::{MessageBoxW, MB_ICONERROR, MB_OK};
        let text: Vec<u16> = message.encode_utf16().chain(Some(0)).collect();
        let cap: Vec<u16> = title.encode_utf16().chain(Some(0)).collect();
        unsafe {
            MessageBoxW(std::ptr::null_mut(), text.as_ptr(), cap.as_ptr(), MB_OK | MB_ICONERROR);
        }
    }
}

fn main() {
    // Bounded private capacity probe child. Handle the exact single purpose
    // before root/profile setup, single instance, browser or native workers.
    let probe_args:Vec<_>=std::env::args_os().skip(1).collect();
    if probe_args.first().is_some_and(|a|a=="--capacity-os-probe") {
        let pid=probe_args.get(1).and_then(|a|a.to_str()).and_then(|a|a.parse::<u32>().ok());
        if probe_args.len()!=2 || pid==Some(0)||pid.is_none(){std::process::exit(2);}
        match maxnova_core::capacity_os_probe::collect_readonly_json(pid.unwrap()){
            Ok(line)=>{
                use std::io::Write;
                if std::io::stdout().write_all(line.as_bytes()).is_err(){std::process::exit(2);}
                return;
            }
            Err(_)=>std::process::exit(3),
        }
    }

    let args = CliArgs::parse_from_env();
    if args.show_help {
        print!("{}", usage_text());
        return;
    }
    if !args.parse_errors.is_empty() {
        let msg = format!(
            "启动参数无效，拒绝静默忽略：\n{}\n\n请运行 --help 查看有效参数。",
            args.parse_errors.join("\n")
        );
        show_fatal_error(args.headless, "MaxNova 启动参数错误", &msg);
        std::process::exit(2);
    }

    // Resolve the existing same-candidate GUI before opening any data store.
    let single_instance = if args.headless || args.no_single_instance {None} else {
        match win32::SingleInstanceGuard::acquire(){Some(g)=>Some(g),None=>return,}
    };

    // Root ownership must be established BEFORE even the WebView2 data
    // folder or EngineManager loads/saves config. Ignore inherited DATA_DIR
    // for the preview; an invalid root aborts without fallback.
    let native_enabled = maxnova_core::config::native_workers_enabled();
    let checked = (|| -> std::io::Result<(std::path::PathBuf,Option<std::path::PathBuf>)> {
        let exe=std::env::current_exe()?;
        if native_enabled {
            // Ignore legacy inherited data roots even for an explicitly enabled
            // worker. Only a separately owned candidate native root is allowed.
            let owner=maxnova_core::config::NativeStoreOwner::establish_from_env(&exe)?;
            Ok((owner.root().to_owned(),None))
        } else {
            let web=maxnova_core::config::prepare_preview_web_dir(&exe,args.web_dir.as_deref())?;
            let root=maxnova_core::config::prepare_preview_data_root(&exe)?;
            Ok((root,Some(web)))
        }
    })();
    let preview_web_dir = match checked {
        Ok((root,web)) => {
            std::env::set_var("MAXNOVA_DATA_DIR", root);
            if !native_enabled {std::env::set_var("MAXNOVA_CONTROL_PLANE_ONLY", "1");}
            web
        }
        Err(e) => {
            let message = format!("MaxNova candidate data/assets isolation failed: {e}");
            eprintln!("{message}");
            #[cfg(windows)]
            if !args.headless {
                use windows_sys::Win32::UI::WindowsAndMessaging::{MessageBoxW, MB_ICONERROR, MB_OK};
                let text: Vec<u16> = message.encode_utf16().chain(Some(0)).collect();
                let title: Vec<u16> = "MaxNova v6 candidate".encode_utf16().chain(Some(0)).collect();
                unsafe { MessageBoxW(std::ptr::null_mut(), text.as_ptr(), title.as_ptr(), MB_OK | MB_ICONERROR); }
            }
            std::process::exit(2);
        }
    };

    let web_dir = preview_web_dir.or_else(||resolve_web_dir(args.web_dir.as_ref()));
    let root=if native_enabled{maxnova_server::resolve_repo_root(web_dir.as_deref())}else{
        web_dir.as_ref().and_then(|p|p.parent()).map(|p|p.to_path_buf()).expect("validated preview web parent")
    };

    // P0-1 Single-effective-port contract: CLI `--port` > persisted `app.listen_port` > 18198.
    let cfg_path = maxnova_core::config::user_config_path();
    let effective = port_contract::resolve_effective_port(
        args.port,
        args.port_explicit,
        Some(&cfg_path),
    );
    let resolved_port = effective.port;
    eprintln!(
        "[MaxNova] 唯一生效监听端口: 127.0.0.1:{resolved_port} (来源: {})",
        effective.source.label_zh()
    );

    // Probe port BEFORE opening EngineManager store leases or creating WebView2 state.
    match port_contract::probe_port(resolved_port) {
        port_contract::PortProbeOutcome::Available => {}
        port_contract::PortProbeOutcome::SameInstance { pid, version, .. } => {
            eprintln!(
                "[MaxNova] 检测到同实例 {} 已在 127.0.0.1:{resolved_port} 运行 (PID {:?})，正在唤醒已有窗口。",
                if version.is_empty() { "MaxNova" } else { &version },
                pid
            );
            if !args.headless {
                win32::wake_existing_instance();
            }
            return;
        }
        port_contract::PortProbeOutcome::ExternalProcess { port, pid, process_name, detail_zh } => {
            eprintln!(
                "[MaxNova] 端口冲突拒绝启动: port={port} pid={pid:?} process={process_name:?}"
            );
            show_fatal_error(args.headless, "MaxNova 端口占用冲突", &detail_zh);
            std::process::exit(port_contract::PORT_CONFLICT_EXIT_CODE);
        }
    }

    let mgr=Arc::new(maxnova_core::EngineManager::new(root,resolved_port));
    if !mgr.storage_ready() {
        let message="MaxNova candidate data is unavailable or already exclusively owned; no browser or native worker started.";
        eprintln!("{message}");
        #[cfg(windows)] if !args.headless {
            use windows_sys::Win32::UI::WindowsAndMessaging::{MessageBoxW,MB_ICONERROR,MB_OK};
            let text:Vec<u16>=message.encode_utf16().chain(Some(0)).collect();let title:Vec<u16>="MaxNova v6".encode_utf16().chain(Some(0)).collect();
            unsafe{MessageBoxW(std::ptr::null_mut(),text.as_ptr(),title.as_ptr(),MB_OK|MB_ICONERROR);}
        }
        std::process::exit(2);
    }
    // Exclusive owner lock was acquired before creating WebView2 state.
    let webview_data_dir=if !args.headless {
        match win32::configure_webview2_environment(){
            Ok(dir)=>Some(dir),
            Err(e)=>{
                let message=format!("Candidate WebView2 data setup refused: {e}");eprintln!("{message}");
                #[cfg(windows)] {use windows_sys::Win32::UI::WindowsAndMessaging::{MessageBoxW,MB_ICONERROR,MB_OK};
                    let text:Vec<u16>=message.encode_utf16().chain(Some(0)).collect();let title:Vec<u16>="MaxNova v6".encode_utf16().chain(Some(0)).collect();unsafe{MessageBoxW(std::ptr::null_mut(),text.as_ptr(),title.as_ptr(),MB_OK|MB_ICONERROR);}}
                std::process::exit(2);
            }
        }
    }else{None};

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("failed to build tokio runtime");
    let rt_handle = rt.handle().clone();
    let (shutdown_tx, shutdown_rx) = watch::channel(false);

    if args.headless {
        let mut handle = match rt.block_on(embedded::start_embedded_server(
            mgr.clone(),
            resolved_port,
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
            handle.shutdown().await
        }).unwrap_or_else(|e| {
            eprintln!("shutdown verification failed: {e:#}");
            std::process::exit(1);
        });
        std::process::exit(0);
    }

    let server_handle = match rt.block_on(embedded::start_embedded_server(
        mgr.clone(),
        resolved_port,
        args.mode.clone(),
        web_dir,
        shutdown_rx,
    )) {
        Ok(h) => h,
        Err(err) => {
            let msg = format!(
                "无法在 127.0.0.1:{resolved_port} 启动 MaxNova 本地服务。\n\n\
                 原因：{err:#}\n\n\
                 处理建议：\n\
                 1. 确认端口 {resolved_port} 未被其他程序占用；\n\
                 2. 或在 maxnova_config.json 修改 app.listen_port 为空闲端口后重试。"
            );
            show_fatal_error(args.headless, "MaxNova 服务启动失败", &msg);
            std::process::exit(1);
        }
    };

    let mut server_exit_rx = server_handle.subscribe_shutdown();
    let target_url = format!("http://127.0.0.1:{}/", server_handle.port);
    let port = server_handle.port;
    let exiting = Arc::new(AtomicBool::new(false));
    let allow_close = Arc::new(AtomicBool::new(false));

    let state = DesktopState {
        server: Mutex::new(Some(server_handle)),
        runtime: rt_handle,
        exiting: exiting.clone(),
        allow_close: allow_close.clone(),
        ui_port: port,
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
            // Only this exact server port and this window may invoke the two
            // desktop bridge calls; other registered app commands remain ACL-denied.
            app.add_capability(tauri::ipc::CapabilityBuilder::new("owned-loopback-ui")
                .local(false).window("main").webview("main")
                .remote(format!("http://127.0.0.1:{port}/*"))
                .permission("allow-handle-close-decision")
                .permission("allow-set-dark-titlebar"))?;
            let builder=WebviewWindowBuilder::new(app,"main",WebviewUrl::External(url))
                .on_navigation(move |url| owned_ui_document(url,port));
            // In actual Windows testing Wry's explicit environment options
            // did not exhibit flags that we had set only via environment vars.
            #[cfg(windows)]
            let builder=builder.additional_browser_args(win32::WEBVIEW2_GPU_SAFE_ARGS)
                .data_directory(webview_data_dir.clone().expect("validated GUI data directory"));
            let win=builder.title(maxnova_core::ENGINE_VERSION)
                .inner_size(1380.0, 880.0)
                .min_inner_size(960.0, 640.0)
                .resizable(true)
                .center()
                .initialization_script(WEBVIEW_BRIDGE_JS)
                .build()?;

            apply_dark_to_window(&win, true);

            // An authenticated instance shutdown must close the GUI as well,
            // on the Tauri main thread rather than blocking Tokio's worker.
            let exit_app = app.handle().clone();
            tauri::async_runtime::spawn(async move {
                let already_stopping = *server_exit_rx.borrow();
                if already_stopping || (server_exit_rx.changed().await.is_ok() && *server_exit_rx.borrow()) {
                    let ah = exit_app.clone();
                    let _ = exit_app.run_on_main_thread(move || {
                        if ah.try_state::<DesktopState>().is_some() {
                            queue_graceful_exit(&ah);
                        }
                    });
                }
            });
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
                    if ah.try_state::<DesktopState>().is_some() {
                        queue_graceful_exit(ah);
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

            // BS-01: Detect OS suspend/resume and advise re-verifying GPU/worker state.
            let resume_app = app.handle().clone();
            win32::spawn_power_resume_watcher(move |jump_ms| {
                tracing::warn!(
                    "system resume detected (suspend gap ~{}s); please re-verify GPU/VRAM & active worker state",
                    jump_ms / 1000
                );
                if let Some(wv) = resume_app.get_webview_window("main") {
                    let _ = wv.eval(
                        "window.dispatchEvent(new CustomEvent('maxnova:system-resume',{detail:{gap_ms:"
                            .to_owned()
                            + &jump_ms.to_string()
                            + "}}));",
                    );
                }
            });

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
                        if app.try_state::<DesktopState>().is_some() {
                            queue_graceful_exit(app);
                        }
                    }
                } else if app.try_state::<DesktopState>().is_some() {
                    queue_graceful_exit(app);
                }
            }
        })
        .build(tauri::generate_context!())
        .expect("error while building MaxNova-Rust Tauri application");

    app.run(|app_handle, event| {
        if let tauri::RunEvent::Exit = event {
            if let Some(st) = app_handle.try_state::<DesktopState>() {
                if let Err(e)=st.shutdown_server_blocking() { tracing::error!("exit cleanup not verified: {e:#}"); }
            }
        }
    });
}


#[cfg(test)]
mod owned_bridge_origin_tests {
    use super::owned_ui_document;
    #[test]
    fn only_exact_loopback_document_can_be_native_bridge() {
        let port=18248;
        for target in ["http://127.0.0.1:18248/","http://127.0.0.1:18248/index.html#dashboard"] {
            assert!(owned_ui_document(&tauri::Url::parse(target).unwrap(),port),"{target}");
        }
        for target in ["http://127.0.0.1:18248/chat.html","http://127.0.0.1:18248/chat","http://127.0.0.1:18249/","http://localhost:18248/","https://127.0.0.1:18248/","http://127.0.0.2:18248/","http://127.0.0.1:18248/api/status","http://user@127.0.0.1:18248/","https://example.invalid/","file:///index.html"] {
            assert!(!owned_ui_document(&tauri::Url::parse(target).unwrap(),port),"{target}");
        }
        assert!(!owned_ui_document(&tauri::Url::parse("http://127.0.0.1/").unwrap(),0));
    }
}
