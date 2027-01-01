//! P0-1 single-effective-port contract and loopback occupant probe for `maxnova-desktop`.
//!
//! Ensures there is exactly ONE authoritative effective listen port:
//!   1. Explicit CLI `--port <N>` (for isolated test runs / overrides)
//!   2. Persisted `app.listen_port` (or top-level `listen_port`) in `maxnova_config.json`
//!   3. Standard default port `maxnova_core::DEFAULT_PORT` (`18198`)
//!
//! When the resolved port is already bound on `127.0.0.1`:
//!   - If the occupant answers `/api/ping` as a genuine MaxNova instance, we signal/wake
//!     the existing instance and exit cleanly (no duplicate instance, no split-brain port).
//!   - If the occupant is an external process, we report the exact occupying PID/image name
//!     and actionable Chinese remediation guidance — NEVER silently stealing or switching ports.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::io::{Read, Write};
use std::net::{Ipv4Addr, SocketAddrV4, TcpListener, TcpStream};
use std::path::Path;
use std::time::Duration;

pub const STANDARD_DEFAULT_PORT: u16 = maxnova_core::DEFAULT_PORT;
pub const PORT_CONFLICT_EXIT_CODE: i32 = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PortSource {
    CliFlag,
    ConfigFile,
    DefaultStandard,
}

impl PortSource {
    pub fn label_zh(self) -> &'static str {
        match self {
            Self::CliFlag => "命令行 --port 参数",
            Self::ConfigFile => "配置文件 maxnova_config.json",
            Self::DefaultStandard => "默认标准端口",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EffectivePortResolution {
    pub port: u16,
    pub source: PortSource,
}

/// Read persisted `listen_port` from `maxnova_config.json` if present and valid (`1024..=65535`).
/// Checks `app.listen_port` first, then top-level `listen_port`.
pub fn read_persisted_listen_port(config_path: &Path) -> Option<u16> {
    let bytes = std::fs::read(config_path).ok()?;
    let text = String::from_utf8_lossy(&bytes);
    let trimmed = text.trim_start_matches('\u{feff}');
    let val: Value = serde_json::from_str(trimmed).ok()?;
    let candidate = val
        .get("app")
        .and_then(|a| a.get("listen_port"))
        .or_else(|| val.get("listen_port"))
        .and_then(Value::as_u64)?;
    let port = u16::try_from(candidate).ok()?;
    (port >= 1024).then_some(port)
}

/// Resolve the single effective loopback port following strict precedence.
pub fn resolve_effective_port(
    cli_port: u16,
    cli_explicit: bool,
    config_path: Option<&Path>,
) -> EffectivePortResolution {
    if cli_explicit && cli_port > 0 {
        return EffectivePortResolution {
            port: cli_port,
            source: PortSource::CliFlag,
        };
    }
    if let Some(cfg) = config_path {
        if let Some(p) = read_persisted_listen_port(cfg) {
            return EffectivePortResolution {
                port: p,
                source: PortSource::ConfigFile,
            };
        }
    }
    EffectivePortResolution {
        port: STANDARD_DEFAULT_PORT,
        source: PortSource::DefaultStandard,
    }
}

#[derive(Debug, Clone)]
pub enum PortProbeOutcome {
    Available,
    SameInstance {
        pid: Option<u32>,
        version: String,
        #[allow(dead_code)]
        nonce: Option<String>,
    },
    ExternalProcess {
        port: u16,
        pid: Option<u32>,
        process_name: Option<String>,
        detail_zh: String,
    },
}

/// Probe `127.0.0.1:<port>` to determine whether it is free, owned by an existing MaxNova
/// instance, or occupied by an unrelated external process.
pub fn probe_port(port: u16) -> PortProbeOutcome {
    let addr = SocketAddrV4::new(Ipv4Addr::LOCALHOST, port);
    if let Ok(listener) = TcpListener::bind(addr) {
        drop(listener);
        return PortProbeOutcome::Available;
    }

    if let Some((pid, version, nonce)) = probe_maxnova_ping(addr) {
        return PortProbeOutcome::SameInstance {
            pid,
            version,
            nonce,
        };
    }

    let pid = lookup_listener_pid_ipv4(port);
    let process_name = pid.and_then(lookup_process_image_name);
    let occupant = match (&process_name, pid) {
        (Some(name), Some(p)) => format!("外部进程 “{name}” (PID {p})"),
        (None, Some(p)) => format!("外部进程 (PID {p})"),
        _ => "未知外部进程".to_string(),
    };
    let detail_zh = format!(
        "端口 127.0.0.1:{port} 已被 {occupant} 占用。\n\n\
         为防止误连其他服务或造成客户端端口不一致，MaxNova 不会静默更换端口或抢占该端口。\n\n\
         处理建议：\n\
         1. 若需要保留当前端口 {port}，请在任务管理器中结束 {occupant} 后重新启动 MaxNova；\n\
         2. 或在配置文件 maxnova_config.json 中修改 app.listen_port 为空闲端口（如 18208），或使用 --port 18208 启动，\
         并在自检中心同步更新已接入客户端的 baseURL。"
    );

    PortProbeOutcome::ExternalProcess {
        port,
        pid,
        process_name,
        detail_zh,
    }
}

/// Lightweight loopback HTTP/1.1 GET `/api/ping` probe without extra HTTP client deps.
fn probe_maxnova_ping(addr: SocketAddrV4) -> Option<(Option<u32>, String, Option<String>)> {
    let mut stream = TcpStream::connect_timeout(&addr.into(), Duration::from_millis(600)).ok()?;
    let _ = stream.set_read_timeout(Some(Duration::from_millis(800)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));

    let req = format!(
        "GET /api/ping HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
        addr.port()
    );
    stream.write_all(req.as_bytes()).ok()?;
    stream.flush().ok()?;

    let mut buf = Vec::with_capacity(2048);
    let mut chunk = [0u8; 1024];
    let limit = 16 * 1024;
    loop {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                buf.extend_from_slice(&chunk[..n]);
                if buf.len() >= limit {
                    break;
                }
            }
            Err(_) => break,
        }
    }

    let text = String::from_utf8_lossy(&buf);
    let (head, body) = text.split_once("\r\n\r\n")?;
    let status_line = head.lines().next()?;
    if !status_line.contains(" 200 ") && !status_line.ends_with(" 200") {
        return None;
    }

    let json: Value = serde_json::from_str(body.trim()).ok()?;
    let version = json
        .get("version")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let nonce = json
        .get("instance_nonce")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);
    let pid = json
        .get("pid")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok());

    let is_maxnova = version.to_ascii_lowercase().contains("maxnova")
        || json
            .get("engine")
            .and_then(Value::as_str)
            .is_some_and(|e| e.to_ascii_lowercase().contains("maxnova"))
        || nonce.is_some();

    is_maxnova.then_some((pid, version, nonce))
}

#[cfg(windows)]
fn lookup_listener_pid_ipv4(port: u16) -> Option<u32> {
    #[link(name = "iphlpapi")]
    extern "system" {
        fn GetExtendedTcpTable(
            table: *mut std::ffi::c_void,
            bytes: *mut u32,
            order: i32,
            af: u32,
            class: i32,
            reserved: u32,
        ) -> u32;
    }
    const AF_INET: u32 = 2;
    const TCP_TABLE_OWNER_PID_LISTENER: i32 = 3;
    const ERROR_INSUFFICIENT_BUFFER: u32 = 122;

    let mut bytes: u32 = 0;
    let rc = unsafe {
        GetExtendedTcpTable(
            std::ptr::null_mut(),
            &mut bytes,
            0,
            AF_INET,
            TCP_TABLE_OWNER_PID_LISTENER,
            0,
        )
    };
    if rc != ERROR_INSUFFICIENT_BUFFER || bytes < 4 || bytes > 16 * 1024 * 1024 {
        return None;
    }
    let mut table = vec![0u32; (bytes as usize).div_ceil(4)];
    let rc2 = unsafe {
        GetExtendedTcpTable(
            table.as_mut_ptr().cast(),
            &mut bytes,
            0,
            AF_INET,
            TCP_TABLE_OWNER_PID_LISTENER,
            0,
        )
    };
    if rc2 != 0 {
        return None;
    }
    let count = table[0] as usize;
    let rows = &table[1..];
    if count > rows.len() / 6 {
        return None;
    }
    // MIB_TCPROW_OWNER_PID layout: [state, localAddr, localPort, remoteAddr, remotePort, owningPid]
    for r in rows.chunks_exact(6).take(count) {
        let local_port = u16::from_be(r[2] as u16);
        let local_ip = r[1].to_ne_bytes();
        if local_port == port && (local_ip == [127, 0, 0, 1] || local_ip == [0, 0, 0, 0]) {
            return Some(r[5]);
        }
    }
    None
}

#[cfg(not(windows))]
fn lookup_listener_pid_ipv4(_port: u16) -> Option<u32> {
    None
}

#[cfg(windows)]
fn lookup_process_image_name(pid: u32) -> Option<String> {
    use windows_sys::Win32::Foundation::CloseHandle;
    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;

    #[link(name = "kernel32")]
    extern "system" {
        fn OpenProcess(
            dw_desired_access: u32,
            b_inherit_handle: i32,
            dw_process_id: u32,
        ) -> windows_sys::Win32::Foundation::HANDLE;
        fn QueryFullProcessImageNameW(
            h_process: windows_sys::Win32::Foundation::HANDLE,
            dw_flags: u32,
            lp_exe_name: *mut u16,
            lpdw_size: *mut u32,
        ) -> i32;
    }

    if pid == 0 {
        return None;
    }
    unsafe {
        let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if h.is_null() {
            return None;
        }
        let mut buf = vec![0u16; 1024];
        let mut len: u32 = buf.len() as u32;
        let ok = QueryFullProcessImageNameW(h, 0, buf.as_mut_ptr(), &mut len);
        CloseHandle(h);
        if ok == 0 || len == 0 {
            return None;
        }
        let full = String::from_utf16_lossy(&buf[..len as usize]);
        Path::new(&full)
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .or(Some(full))
    }
}

#[cfg(not(windows))]
fn lookup_process_image_name(_pid: u32) -> Option<String> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn precedence_cli_over_config_over_default() {
        let dir = std::env::temp_dir().join(format!("mn-port-contract-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let cfg = dir.join("maxnova_config.json");
        std::fs::write(&cfg, r#"{"app":{"listen_port":18300}}"#).unwrap();

        let r1 = resolve_effective_port(18400, true, Some(&cfg));
        assert_eq!(r1.port, 18400);
        assert_eq!(r1.source, PortSource::CliFlag);

        let r2 = resolve_effective_port(STANDARD_DEFAULT_PORT, false, Some(&cfg));
        assert_eq!(r2.port, 18300);
        assert_eq!(r2.source, PortSource::ConfigFile);

        let r3 = resolve_effective_port(STANDARD_DEFAULT_PORT, false, Some(&dir.join("missing.json")));
        assert_eq!(r3.port, STANDARD_DEFAULT_PORT);
        assert_eq!(r3.source, PortSource::DefaultStandard);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn probe_reports_free_ephemeral_port_available() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        assert!(matches!(probe_port(port), PortProbeOutcome::Available));
    }

    #[test]
    fn probe_detects_external_listener_without_stealing() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = std::thread::spawn(move || {
            if let Ok((mut s, _)) = listener.accept() {
                let _ = s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{\"service\":\"other-app\"}");
            }
        });
        match probe_port(port) {
            PortProbeOutcome::ExternalProcess { port: p, detail_zh, .. } => {
                assert_eq!(p, port);
                assert!(detail_zh.contains("占用"));
            }
            other => panic!("expected ExternalProcess, got {other:?}"),
        }
        let _ = handle.join();
    }

    #[test]
    fn probe_detects_same_instance_maxnova_ping() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = std::thread::spawn(move || {
            if let Ok((mut s, _)) = listener.accept() {
                let _ = s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{\"ok\":true,\"version\":\"MaxNova v6.2.0\",\"instance_nonce\":\"abc123\",\"pid\":4242}");
            }
        });
        match probe_port(port) {
            PortProbeOutcome::SameInstance { pid, version, nonce } => {
                assert_eq!(pid, Some(4242));
                assert!(version.contains("MaxNova"));
                assert_eq!(nonce.as_deref(), Some("abc123"));
            }
            other => panic!("expected SameInstance, got {other:?}"),
        }
        let _ = handle.join();
    }
}
