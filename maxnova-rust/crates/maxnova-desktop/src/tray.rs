use tauri::menu::{Menu, MenuItem, PredefinedMenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Manager, Runtime};

pub const MENU_SHOW: &str = "maxnova_show";
pub const MENU_START: &str = "maxnova_start";
pub const MENU_STOP: &str = "maxnova_stop";
pub const MENU_EXIT: &str = "maxnova_exit";

pub fn setup_tray<R: Runtime, FStart, FStop, FExit>(
    app: &AppHandle<R>,
    port: u16,
    on_start: FStart,
    on_stop: FStop,
    on_exit: FExit,
) -> tauri::Result<()>
where
    FStart: Fn() + Send + Sync + 'static,
    FStop: Fn() + Send + Sync + 'static,
    FExit: Fn(&AppHandle<R>) + Send + Sync + 'static,
{
    let show = MenuItem::with_id(app, MENU_SHOW, "显示 MaxNova", true, None::<&str>)?;
    let sep1 = PredefinedMenuItem::separator(app)?;
    let start = MenuItem::with_id(app, MENU_START, "启动服务", true, None::<&str>)?;
    let stop = MenuItem::with_id(app, MENU_STOP, "停止服务（释放显存）", true, None::<&str>)?;
    let sep2 = PredefinedMenuItem::separator(app)?;
    let exit = MenuItem::with_id(app, MENU_EXIT, "彻底退出并释放全部显存", true, None::<&str>)?;

    let menu = Menu::with_items(app, &[&show, &sep1, &start, &stop, &sep2, &exit])?;

    let mut builder = TrayIconBuilder::with_id("maxnova-tray")
        .menu(&menu)
        .tooltip(format!("{} (127.0.0.1:{port})", maxnova_core::ENGINE_VERSION))
        .show_menu_on_left_click(false)
        .on_menu_event(move |app_handle, event| match event.id().as_ref() {
            MENU_SHOW => restore_main_window(app_handle),
            MENU_START => on_start(),
            MENU_STOP => on_stop(),
            MENU_EXIT => on_exit(app_handle),
            _ => {}
        })
        .on_tray_icon_event(|tray, event| {
            if let TrayIconEvent::DoubleClick {
                button: MouseButton::Left,
                ..
            } = event
            {
                restore_main_window(tray.app_handle());
            } else if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = event
            {
                // Single click leaves menu closed; double-click restores window (matches legacy C# tray).
                let _ = tray;
            }
        });

    if let Some(icon) = app.default_window_icon() {
        builder = builder.icon(icon.clone());
    }

    builder.build(app)?;
    Ok(())
}

pub fn restore_main_window<R: Runtime>(app: &AppHandle<R>) {
    if let Some(win) = app.get_webview_window("main") {
        let _ = win.show();
        let _ = win.unminimize();
        let _ = win.set_focus();
    }
}
