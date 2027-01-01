//! Pure read-only Windows environment health check module (#35).
//! Inspects ONLY with read-only Win32 APIs (ZERO registry writes, ZERO system modifications):
//! - `TdrDelay` registry value under `HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers`
//! - Current process token `SeLockMemoryPrivilege` (large-page / locked memory)
//! - UMA physical memory & virtual memory commit pagefile configuration (`GlobalMemoryStatusEx`)
//! - Free disk space on each configured model directory (`GetDiskFreeSpaceExW`)

use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CheckStatus {
    Ok,
    Warn,
    Info,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnvCheckItem {
    pub key: String,
    pub label: String,
    pub value: String,
    pub status: CheckStatus,
    pub tip: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnvCheckReport {
    pub read_only: bool,
    pub tdr_delay_seconds: Option<u32>,
    pub lock_memory_privilege_present: Option<bool>,
    pub lock_memory_privilege_enabled: Option<bool>,
    pub total_physical_gib: f64,
    pub avail_physical_gib: f64,
    pub total_pagefile_gib: f64,
    pub avail_pagefile_gib: f64,
    pub items: Vec<EnvCheckItem>,
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

#[cfg(windows)]
fn read_tdr_delay_registry() -> Option<u32> {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use std::ptr;

    type HKEY = *mut core::ffi::c_void;
    const HKEY_LOCAL_MACHINE: HKEY = 0x8000_0002usize as HKEY;
    const KEY_READ: u32 = 0x0002_0019;
    const REG_DWORD: u32 = 4;

    extern "system" {
        fn RegOpenKeyExW(
            hKey: HKEY,
            lpSubKey: *const u16,
            ulOptions: u32,
            samDesired: u32,
            phkResult: *mut HKEY,
        ) -> i32;
        fn RegQueryValueExW(
            hKey: HKEY,
            lpValueName: *const u16,
            lpReserved: *mut u32,
            lpType: *mut u32,
            lpData: *mut u8,
            lpcbData: *mut u32,
        ) -> i32;
        fn RegCloseKey(hKey: HKEY) -> i32;
    }

    let subkey: Vec<u16> = OsStr::new(r"SYSTEM\CurrentControlSet\Control\GraphicsDrivers")
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let valname: Vec<u16> = OsStr::new("TdrDelay")
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();

    let mut hkey: HKEY = ptr::null_mut();
    let rc = unsafe { RegOpenKeyExW(HKEY_LOCAL_MACHINE, subkey.as_ptr(), 0, KEY_READ, &mut hkey) };
    if rc != 0 || hkey.is_null() {
        return None;
    }

    let mut val_type = 0u32;
    let mut data = 0u32;
    let mut data_len = std::mem::size_of::<u32>() as u32;
    let qrc = unsafe {
        RegQueryValueExW(
            hkey,
            valname.as_ptr(),
            ptr::null_mut(),
            &mut val_type,
            (&mut data as *mut u32).cast::<u8>(),
            &mut data_len,
        )
    };
    unsafe {
        let _ = RegCloseKey(hkey);
    }
    if qrc == 0 && val_type == REG_DWORD && data_len == 4 {
        Some(data)
    } else {
        None
    }
}

#[cfg(not(windows))]
fn read_tdr_delay_registry() -> Option<u32> {
    None
}

#[cfg(windows)]
fn check_lock_memory_privilege() -> (Option<bool>, Option<bool>) {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use std::ptr;

    type HANDLE = *mut core::ffi::c_void;
    const TOKEN_QUERY: u32 = 0x0008;
    const TOKEN_PRIVILEGES_CLASS: u32 = 3;
    const SE_PRIVILEGE_ENABLED: u32 = 0x0000_0002;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct LUID {
        low_part: u32,
        high_part: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct LUIDAndAttributes {
        luid: LUID,
        attributes: u32,
    }

    extern "system" {
        fn GetCurrentProcess() -> HANDLE;
        fn OpenProcessToken(ProcessHandle: HANDLE, DesiredAccess: u32, TokenHandle: *mut HANDLE) -> i32;
        fn CloseHandle(hObject: HANDLE) -> i32;
        fn LookupPrivilegeValueW(lpSystemName: *const u16, lpName: *const u16, lpLuid: *mut LUID) -> i32;
        fn GetTokenInformation(
            TokenHandle: HANDLE,
            TokenInformationClass: u32,
            TokenInformation: *mut u8,
            TokenInformationLength: u32,
            ReturnLength: *mut u32,
        ) -> i32;
    }

    let priv_name: Vec<u16> = OsStr::new("SeLockMemoryPrivilege")
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let mut target_luid = LUID::default();
    if unsafe { LookupPrivilegeValueW(ptr::null(), priv_name.as_ptr(), &mut target_luid) } == 0 {
        return (None, None);
    }

    let mut token: HANDLE = ptr::null_mut();
    if unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) } == 0 || token.is_null() {
        return (None, None);
    }

    let mut needed = 0u32;
    unsafe {
        let _ = GetTokenInformation(token, TOKEN_PRIVILEGES_CLASS, ptr::null_mut(), 0, &mut needed);
    }
    if needed < 4 || needed > 1024 * 1024 {
        unsafe {
            let _ = CloseHandle(token);
        }
        return (None, None);
    }
    let mut buf = vec![0u8; needed as usize];
    let ok = unsafe {
        GetTokenInformation(
            token,
            TOKEN_PRIVILEGES_CLASS,
            buf.as_mut_ptr(),
            needed,
            &mut needed,
        )
    };
    unsafe {
        let _ = CloseHandle(token);
    }
    if ok == 0 {
        return (None, None);
    }

    let count = u32::from_ne_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
    let entry_size = std::mem::size_of::<LUIDAndAttributes>();
    let mut present = false;
    let mut enabled = false;
    let base = 4usize; // TOKEN_PRIVILEGES.PrivilegeCount (DWORD) followed immediately by LUID_AND_ATTRIBUTES[]
    for i in 0..count {
        let off = base + i * entry_size;
        if off + entry_size > buf.len() {
            break;
        }
        let item: LUIDAndAttributes = unsafe { ptr::read_unaligned(buf.as_ptr().add(off).cast()) };
        if item.luid.low_part == target_luid.low_part && item.luid.high_part == target_luid.high_part {
            present = true;
            enabled = (item.attributes & SE_PRIVILEGE_ENABLED) != 0;
            break;
        }
    }
    (Some(present), Some(enabled))
}

#[cfg(not(windows))]
fn check_lock_memory_privilege() -> (Option<bool>, Option<bool>) {
    (None, None)
}

#[cfg(windows)]
fn read_memory_status() -> (f64, f64, f64, f64) {
    #[repr(C)]
    #[derive(Default)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    extern "system" {
        fn GlobalMemoryStatusEx(lpBuffer: *mut MemoryStatusEx) -> i32;
    }
    let mut ms = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        ..Default::default()
    };
    if unsafe { GlobalMemoryStatusEx(&mut ms) } == 0 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    (
        round2(ms.ull_total_phys as f64 / GIB),
        round2(ms.ull_avail_phys as f64 / GIB),
        round2(ms.ull_total_page_file as f64 / GIB),
        round2(ms.ull_avail_page_file as f64 / GIB),
    )
}

#[cfg(not(windows))]
fn read_memory_status() -> (f64, f64, f64, f64) {
    (0.0, 0.0, 0.0, 0.0)
}

/// Run a complete read-only Windows environment health check and produce plain-Chinese tips.
pub fn run_readonly_env_check(model_dirs: &[std::path::PathBuf]) -> EnvCheckReport {
    let tdr_delay = read_tdr_delay_registry();
    let (priv_present, priv_enabled) = check_lock_memory_privilege();
    let (total_phys, avail_phys, total_pf, avail_pf) = read_memory_status();

    let mut items = Vec::new();

    // 1. TdrDelay
    match tdr_delay {
        Some(sec) if sec >= 10 => items.push(EnvCheckItem {
            key: "tdr_delay".into(),
            label: "显卡超时恢复时间 (TdrDelay)".into(),
            value: format!("{sec} 秒"),
            status: CheckStatus::Ok,
            tip: "已放宽显卡超时窗口，长上下文预填更不易误触发驱动重置。".into(),
        }),
        Some(sec) => items.push(EnvCheckItem {
            key: "tdr_delay".into(),
            label: "显卡超时恢复时间 (TdrDelay)".into(),
            value: format!("{sec} 秒"),
            status: CheckStatus::Warn,
            tip: "当前 TdrDelay 较短；若超长上下文预填偶尔触发驱动重置，可在管理员下手动调高（本软件绝不自动改注册表）。".into(),
        }),
        None => items.push(EnvCheckItem {
            key: "tdr_delay".into(),
            label: "显卡超时恢复时间 (TdrDelay)".into(),
            value: "系统默认（通常约 2 秒）".into(),
            status: CheckStatus::Info,
            tip: "使用 Windows 默认显卡超时；日常推理正常无需改动，若跑长预填遇重置再考虑手动调整（本软件只读检测）。".into(),
        }),
    }

    // 2. SeLockMemoryPrivilege
    match (priv_present, priv_enabled) {
        (Some(true), Some(true)) => items.push(EnvCheckItem {
            key: "lock_memory".into(),
            label: "锁页/大页内存权限 (SeLockMemoryPrivilege)".into(),
            value: "已授予且已启用".into(),
            status: CheckStatus::Ok,
            tip: "当前账户支持锁定内存页，大模型加载与 KV 传输更稳定。".into(),
        }),
        (Some(true), Some(false)) => items.push(EnvCheckItem {
            key: "lock_memory".into(),
            label: "锁页/大页内存权限 (SeLockMemoryPrivilege)".into(),
            value: "已授予（当前未启用）".into(),
            status: CheckStatus::Info,
            tip: "账户已拥有该权限；当前推理仍可正常运行，无需系统改动。".into(),
        }),
        (Some(false), _) => items.push(EnvCheckItem {
            key: "lock_memory".into(),
            label: "锁页/大页内存权限 (SeLockMemoryPrivilege)".into(),
            value: "未授予".into(),
            status: CheckStatus::Info,
            tip: "普通用户默认未授予锁页权限，不影响常规使用；若追求极致大页加载可由管理员在本地安全策略手动配置。".into(),
        }),
        _ => items.push(EnvCheckItem {
            key: "lock_memory".into(),
            label: "锁页/大页内存权限 (SeLockMemoryPrivilege)".into(),
            value: "无法探测".into(),
            status: CheckStatus::Info,
            tip: "当前环境无法读取令牌权限，不影响基础推理。".into(),
        }),
    }

    // 3. UMA physical memory & commit pagefile
    let mem_status = if total_phys >= 60.0 {
        CheckStatus::Ok
    } else if total_phys >= 30.0 {
        CheckStatus::Info
    } else {
        CheckStatus::Warn
    };
    items.push(EnvCheckItem {
        key: "uma_memory".into(),
        label: "物理内存 (UMA 统一内存)".into(),
        value: format!("可用 {avail_phys:.2} / 总计 {total_phys:.2} GiB"),
        status: mem_status,
        tip: if total_phys >= 60.0 {
            "内存充裕，适合运行 35B 主力模型及较高上下文档位。".into()
        } else {
            "建议关闭多余后台大内存程序，并优先使用 q8v4 KV 量化与中等上下文档位。".into()
        },
    });

    let pf_status = if total_pf >= total_phys {
        CheckStatus::Ok
    } else {
        CheckStatus::Warn
    };
    items.push(EnvCheckItem {
        key: "commit_pagefile".into(),
        label: "虚拟内存提交上限 (Commit Limit)".into(),
        value: format!("可用 {avail_pf:.2} / 上限 {total_pf:.2} GiB"),
        status: pf_status,
        tip: if total_pf >= total_phys {
            "虚拟内存提交上限充足，可降低加载大权重时的内存分配失败风险。".into()
        } else {
            "虚拟内存上限低于物理内存，建议确认系统页面文件未设为过小或禁用。".into()
        },
    });

    // 4. Model directory disk space
    for (idx, dir) in model_dirs.iter().enumerate() {
        let label = format!("模型目录空间 #{}", idx + 1);
        match crate::downloader::query_disk_free_bytes(Path::new(dir)) {
            Ok(free_bytes) => {
                let free_gib = round2(free_bytes as f64 / (1024.0 * 1024.0 * 1024.0));
                let status = if free_gib >= 40.0 {
                    CheckStatus::Ok
                } else if free_gib >= 20.0 {
                    CheckStatus::Info
                } else {
                    CheckStatus::Warn
                };
                items.push(EnvCheckItem {
                    key: format!("disk_{idx}"),
                    label,
                    value: format!("{free_gib:.2} GiB 可用 ({})", dir.display()),
                    status,
                    tip: if free_gib >= 40.0 {
                        "剩余空间充足，可存放主流 35B 模型与缓存。".into()
                    } else {
                        "磁盘空间偏紧，下载新模型前请预留至少 25–55 GiB 空间。".into()
                    },
                });
            }
            Err(e) => items.push(EnvCheckItem {
                key: format!("disk_{idx}"),
                label,
                value: format!("不可读 ({})", dir.display()),
                status: CheckStatus::Warn,
                tip: format!("无法读取该目录空间：{e}"),
            }),
        }
    }

    EnvCheckReport {
        read_only: true,
        tdr_delay_seconds: tdr_delay,
        lock_memory_privilege_present: priv_present,
        lock_memory_privilege_enabled: priv_enabled,
        total_physical_gib: total_phys,
        avail_physical_gib: avail_phys,
        total_pagefile_gib: total_pf,
        avail_pagefile_gib: avail_pf,
        items,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn readonly_env_check_returns_structured_report_without_panic() {
        let report = run_readonly_env_check(&[std::env::temp_dir()]);
        assert!(report.read_only);
        assert!(report.items.len() >= 4);
        assert!(report.items.iter().any(|i| i.key == "tdr_delay"));
        assert!(report.items.iter().any(|i| i.key == "lock_memory"));
        assert!(report.items.iter().any(|i| i.key == "uma_memory"));
        assert!(report.items.iter().any(|i| i.key == "commit_pagefile"));
        assert!(report.items.iter().any(|i| i.key == "disk_0"));
        if cfg!(windows) {
            assert!(report.total_physical_gib > 0.0);
        }
    }
}
