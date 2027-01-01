fn main() {
    println!("cargo:rerun-if-changed=icons/maxnova.ico");
    println!("cargo:rerun-if-changed=icons/maxnova-logo.png");
    println!("cargo:rerun-if-changed=tauri.conf.json");
    println!("cargo:rerun-if-changed=capabilities/default.json");

    let windows = tauri_build::WindowsAttributes::new().window_icon_path("icons/maxnova.ico");
    // External WebView HTTP pages cannot invoke an unlisted app command.
    // Generate command permissions but grant only the two required bridge
    // commands dynamically to the exact owned loopback origin at runtime.
    let manifest = tauri_build::AppManifest::new().commands(&[
        "set_dark_titlebar", "handle_close_decision", "service_start", "service_stop", "request_exit",
    ]);
    let attrs = tauri_build::Attributes::new().windows_attributes(windows).app_manifest(manifest);
    tauri_build::try_build(attrs).expect("failed to run tauri-build");
}
