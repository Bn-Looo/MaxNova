fn main() {
    println!("cargo:rerun-if-changed=icons/maxnova.ico");
    println!("cargo:rerun-if-changed=icons/maxnova-logo.png");
    println!("cargo:rerun-if-changed=tauri.conf.json");
    println!("cargo:rerun-if-changed=capabilities/default.json");

    let windows = tauri_build::WindowsAttributes::new().window_icon_path("icons/maxnova.ico");
    let attrs = tauri_build::Attributes::new().windows_attributes(windows);
    tauri_build::try_build(attrs).expect("failed to run tauri-build");
}
