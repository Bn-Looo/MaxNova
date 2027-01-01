//! Native Win32 RAM telemetry (`GlobalMemoryStatusEx`), RAM tier advisory,
//! CPU load delta sampler, DXGI-gated `nvidia-smi` RTX eGPU probe (ZERO NVIDIA
//! spawn or spurious errors when unplugged!), zero-spawn AMD Radeon iGPU probe
//! (via in-process DXGI + native Win32 PDH), and rolling series.
//! ZERO Python runtime calls. ZERO PowerShell spawning.

use std::sync::LazyLock;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::process::Command;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct EgpuTelemetry {
    #[serde(default)] pub probe_status: String,
    #[serde(default)] pub pci_bus_id: String,
    #[serde(default)] pub compute_capability: String,
    // Number of physical NVML rows; not proof of a dock or CUDA peer-to-peer.
    #[serde(default)] pub adapter_count: usize,
    /// Actual driver observation time, not controller graph receipt time.
    #[serde(default)] pub sampled_unix: Option<f64>,
    #[serde(default)] pub sample_age_ms: Option<u64>,
    #[serde(default)] pub topology: String,
    #[serde(default)] pub identity_status: String,
    pub present: bool,
    pub telemetry_ok: bool,
    pub name: String,
    pub uuid: String,
    pub temp_c: Option<f64>,
    pub power_w: Option<f64>,
    pub vram_used_mib: Option<u32>,
    pub vram_free_mib: Option<u32>,
    pub vram_total_mib: Option<u32>,
    pub util_pct: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RamTelemetry {
    pub ram_ok: bool,
    pub used_gb: Option<f64>,
    pub free_gb: Option<f64>,
    pub total_gb: Option<f64>,
    pub load_pct: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct CpuTelemetry {
    pub cores: usize,
    pub util_pct: Option<f64>,
    #[serde(default)]
    pub temp_c: Option<f64>,
    #[serde(default)]
    pub temp_source: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RamTierInfo {
    pub source: String,
    pub total_gib: f64,
    pub tier: String,
    pub kv_l1_mib: u32,
    pub advisory: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct IgpuTelemetry {
    pub name: String,
    pub engine: String,
    pub unified_ram_gb: Option<f64>,
    pub active: bool,
    pub role: String,
    #[serde(default)]
    pub dedicated_vram_mib: Option<u32>,
    #[serde(default)]
    pub shared_mem_mib: Option<u32>,
    #[serde(default)]
    pub shared_mem_used_mib: Option<u32>,
    #[serde(default)]
    pub util_pct: Option<u32>,
    /// Distinct iGPU rail power (never mixed with APU package power).
    #[serde(default)]
    pub igpu_power_w: Option<f64>,
    /// Distinct APU socket / package power (never mixed with iGPU rail power).
    #[serde(default)]
    pub apu_package_power_w: Option<f64>,
    #[serde(default)]
    pub power_source: String,
    #[serde(default)]
    pub adapter_luid: Option<String>,
    #[serde(default)]
    pub telemetry_source: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelemetryPoint {
    pub ts: f64,
    pub cpu: Option<f64>,
    pub gpu: Option<u32>,
    #[serde(default)] pub gpu_uuid: Option<String>,
    pub temp: Option<f64>,
    pub power: Option<f64>,
    pub vram_used: Option<u32>,
    pub vram_free: Option<u32>,
    pub ram_used: Option<f64>,
    pub dec_tps: f64,
    pub pp_tps: f64,
    pub ctx_used: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HwTelemetrySnapshot {
    pub egpu: EgpuTelemetry,
    pub igpu: IgpuTelemetry,
    pub ram: RamTelemetry,
    pub cpu: CpuTelemetry,
    pub mode: String,
    pub service_state: String,
    pub context_used: u64,
    pub context_max: u32,
    pub series: Vec<TelemetryPoint>,
    pub idle_seconds: u64,
    pub ts: f64,
    #[serde(default)]
    pub show_dgpu_metrics: bool,
}

#[derive(Debug, Clone, Default)]
struct CachedDxgiInventory {
    at: Option<Instant>,
    amd_name: String,
    amd_luid: Option<[u8; 8]>,
    amd_dedicated_mib: Option<u32>,
    amd_shared_mib: Option<u32>,
    nvidia_present: Option<bool>,
    source: &'static str,
}

static CPU_PREV: LazyLock<Mutex<Option<(u64, u64, u64)>>> = LazyLock::new(|| Mutex::new(None));
static IGPU_NAME_CACHE: LazyLock<Mutex<Option<(Instant, String)>>> = LazyLock::new(|| Mutex::new(None));
static DXGI_CACHE: LazyLock<Mutex<CachedDxgiInventory>> = LazyLock::new(|| Mutex::new(CachedDxgiInventory::default()));
static IGPU_SHARED_CACHE: LazyLock<Mutex<Option<(Instant, [u8; 8], Option<u32>)>>> = LazyLock::new(|| Mutex::new(None));
const DXGI_CACHE_TTL: std::time::Duration = std::time::Duration::from_secs(5);
const IGPU_SHARED_CACHE_TTL: std::time::Duration = std::time::Duration::from_millis(1500);

#[cfg(windows)]
pub fn query_ram_telemetry() -> RamTelemetry {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    unsafe {
        let mut ms: MEMORYSTATUSEX = std::mem::zeroed();
        ms.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        if GlobalMemoryStatusEx(&mut ms) != 0 {
            let total = ms.ullTotalPhys as f64 / (1024.0 * 1024.0 * 1024.0);
            let avail = ms.ullAvailPhys as f64 / (1024.0 * 1024.0 * 1024.0);
            RamTelemetry {
                ram_ok: true,
                used_gb: Some(((total - avail) * 10.0).round() / 10.0),
                free_gb: Some((avail * 10.0).round() / 10.0),
                total_gb: Some((total * 10.0).round() / 10.0),
                load_pct: Some(ms.dwMemoryLoad),
            }
        } else {
            RamTelemetry::default()
        }
    }
}

#[cfg(target_os = "linux")]
pub fn query_ram_telemetry() -> RamTelemetry {
    let Ok(info) = std::fs::read_to_string("/proc/meminfo") else { return RamTelemetry::default() };
    let value = |name: &str| info.lines().find_map(|line| {
        let (key, rest) = line.split_once(':')?;
        (key == name).then(|| rest.split_whitespace().next()?.parse::<u64>().ok()).flatten()
    });
    let (Some(total), Some(avail)) = (value("MemTotal"), value("MemAvailable")) else {
        return RamTelemetry::default()
    };
    if total == 0 || avail > total { return RamTelemetry::default(); }
    let gib = |kb: u64| kb as f64 / 1048576.0;
    RamTelemetry { ram_ok: true, used_gb: Some(gib(total-avail)),
        free_gb: Some(gib(avail)), total_gb: Some(gib(total)),
        load_pct: Some((((total-avail) as f64 * 100.0) / total as f64).round() as u32) }
}

#[cfg(not(any(windows, target_os = "linux")))]
pub fn query_ram_telemetry() -> RamTelemetry {
    RamTelemetry::default()
}

pub fn detect_system_ram_tier() -> RamTierInfo {
    let mut gib = 0.0f64;
    let mut source = "unavailable";
    if let Ok(sim) = std::env::var("MTE_SIMULATE_TOTAL_RAM_GIB") {
        if let Ok(sv) = sim.trim().parse::<f64>() {
            if (8.0..=1024.0).contains(&sv) {
                gib = sv;
                source = "simulation";
            }
        }
    }
    #[cfg(windows)]
    if gib <= 0.0 {
        use windows_sys::Win32::System::SystemInformation::GetPhysicallyInstalledSystemMemory;
        unsafe {
            let mut kb: u64 = 0;
            if GetPhysicallyInstalledSystemMemory(&mut kb) != 0 && kb >= (4 << 20) {
                gib = ((kb as f64 / 1048576.0) * 10.0).round() / 10.0;
                source = "installed_physical";
            }
        }
    }
    if gib <= 0.0 {
        if let Some(total) = query_ram_telemetry().total_gb {
            gib = total;
            source = "os_visible";
        }
    }
    if gib <= 0.0 {
        return RamTierInfo {
            source: source.into(),
            total_gib: 0.0,
            tier: "unknown".into(),
            kv_l1_mib: 128,
            advisory: "内存探测失败：不能按 32/64/96/128GB 预设启动".into(),
        };
    }
    let rt = crate::hw_profile::RamTier::from_gib(gib);
    let advisory = match rt {
        crate::hw_profile::RamTier::G128 => String::new(),
        crate::hw_profile::RamTier::G96 => {
            "96GB 级内存：建议按实际可用容量自动调节并发与长上下文预算".into()
        }
        crate::hw_profile::RamTier::G64 => {
            "64GB 级内存：建议按实际可用容量评估专家重排、并发与上下文".into()
        }
        crate::hw_profile::RamTier::G32 => {
            "低内存档：按实际可用容量选择模型及上下文（建议4K–16K或中小型模型）".into()
        }
        crate::hw_profile::RamTier::Unknown => {
            "内存探测失败：不能按 32/64/96/128GB 预设启动".into()
        }
    };
    RamTierInfo {
        source: source.into(),
        total_gib: gib,
        tier: rt.as_str().into(),
        kv_l1_mib: rt.default_kv_l1_mib(),
        advisory,
    }
}

/// Windows kernel time includes idle; Linux accounts idle + iowait separately.
fn cpu_delta_pct(idle: u64, kernel: u64, user: u64) -> Option<f64> {
    let mut prev=CPU_PREV.lock();
    let former=prev.replace((idle,kernel,user))?;
    let di=idle.checked_sub(former.0)?;
    let dt=kernel.checked_sub(former.1)?.checked_add(user.checked_sub(former.2)?)?;
    if dt==0 || di>dt {return None;}
    Some((((dt-di) as f64 *100.0 / dt as f64)*10.0).round()/10.0)
}

#[cfg(windows)]
pub fn sample_cpu_pct() -> Option<f64> {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::GetSystemTimes;
    fn ft_to_u64(ft: FILETIME) -> u64 {
        ((ft.dwHighDateTime as u64) << 32) | (ft.dwLowDateTime as u64)
    }
    unsafe {
        let mut idle:FILETIME=std::mem::zeroed();let mut kernel:FILETIME=std::mem::zeroed();let mut user:FILETIME=std::mem::zeroed();
        if GetSystemTimes(&mut idle,&mut kernel,&mut user)==0{return None;}
        cpu_delta_pct(ft_to_u64(idle),ft_to_u64(kernel),ft_to_u64(user))
    }
}

#[cfg(target_os="linux")]
pub fn sample_cpu_pct() -> Option<f64> {
    let txt=std::fs::read_to_string("/proc/stat").ok()?;
    let row=txt.lines().find(|l|l.starts_with("cpu "))?;
    let count:Vec<u64>=row.split_whitespace().skip(1).take(8).map(str::parse::<u64>).collect::<Result<_,_>>().ok()?;
    if count.len()<4{return None;}
    let user=count[0].checked_add(count[1])?;
    let idle=count[3].checked_add(*count.get(4).unwrap_or(&0))?;
    let kernel=count.iter().skip(2).try_fold(0u64,|sum,n|sum.checked_add(*n))?;
    cpu_delta_pct(idle,kernel,user)
}

#[cfg(not(any(windows,target_os="linux")))]
pub fn sample_cpu_pct() -> Option<f64> {None}

/// Status readers never start a process. The sampler refreshes the identity.
pub fn detect_igpu_name() -> String {
    IGPU_NAME_CACHE.lock().as_ref().map(|(_, name)| name.clone()).unwrap_or_default()
}

fn format_luid(luid: [u8; 8]) -> String {
    let lo = u32::from_le_bytes([luid[0], luid[1], luid[2], luid[3]]);
    let hi = u32::from_le_bytes([luid[4], luid[5], luid[6], luid[7]]);
    format!("0x{hi:08x}_0x{lo:08x}")
}

fn summarize_dxgi_rows(rows: &[crate::capacity_dxgi::DxgiPhysicalRow]) -> CachedDxgiInventory {
    let amd = rows
        .iter()
        .find(|r| !r.software && r.vendor == 0x1002 && !r.name.to_ascii_lowercase().contains("basic"));
    let nvidia_present = rows.iter().any(|r| !r.software && r.vendor == 0x10de);
    CachedDxgiInventory {
        at: Some(Instant::now()),
        amd_name: amd.map(|r| r.name.clone()).unwrap_or_default(),
        amd_luid: amd.map(|r| r.luid),
        amd_dedicated_mib: amd.map(|r| (r.reported_dedicated / (1024 * 1024)) as u32),
        amd_shared_mib: amd.map(|r| (r.reported_shared / (1024 * 1024)) as u32),
        nvidia_present: Some(nvidia_present),
        source: "dxgi",
    }
}

/// Pure in-process DXGI adapter inventory (NO child process, NO CUDA/HIP/D3D init).
fn refresh_dxgi_inventory() -> CachedDxgiInventory {
    {
        let c = DXGI_CACHE.lock();
        if let Some(at) = c.at {
            if at.elapsed() < DXGI_CACHE_TTL {
                return c.clone();
            }
        }
    }
    #[cfg(windows)]
    let next = match crate::capacity_dxgi::adapter_rows() {
        Ok(rows) => summarize_dxgi_rows(&rows),
        Err(_) => CachedDxgiInventory {
            at: Some(Instant::now()),
            nvidia_present: None,
            source: "dxgi_unavailable",
            ..Default::default()
        },
    };
    #[cfg(not(windows))]
    let next = CachedDxgiInventory {
        at: Some(Instant::now()),
        nvidia_present: None,
        source: "non_windows",
        ..Default::default()
    };
    if !next.amd_name.is_empty() {
        *IGPU_NAME_CACHE.lock() = Some((Instant::now(), next.amd_name.clone()));
    }
    *DXGI_CACHE.lock() = next.clone();
    next
}

fn refresh_igpu_name() {
    let _ = refresh_dxgi_inventory();
}

/// Convert PDH thermal zone raw reading (tenths of Kelvin) to °C with sanity bounds.
fn thermal_zone_tenths_kelvin_to_c(raw: f64) -> Option<f64> {
    if !raw.is_finite() {
        return None;
    }
    let c = (raw / 10.0) - 273.15;
    if (0.0..=115.0).contains(&c) {
        Some((c * 10.0).round() / 10.0)
    } else {
        None
    }
}

/// Best-effort native Win32 PDH CPU temperature (NO PowerShell spawning).
#[cfg(windows)]
pub fn sample_cpu_temp_c() -> (Option<f64>, &'static str) {
    use windows_sys::Win32::System::Performance::{
        PdhAddEnglishCounterW, PdhCloseQuery, PdhCollectQueryData, PdhGetFormattedCounterArrayW,
        PdhOpenQueryW, PDH_FMT_COUNTERVALUE_ITEM_W, PDH_FMT_DOUBLE, PDH_MORE_DATA,
    };
    struct Query(isize);
    impl Drop for Query {
        fn drop(&mut self) {
            unsafe {
                PdhCloseQuery(self.0);
            }
        }
    }
    let path: Vec<u16> = r"\Thermal Zone Information(*)\Temperature"
        .encode_utf16()
        .chain(Some(0))
        .collect();
    let (mut h, mut c) = (0isize, 0isize);
    unsafe {
        if PdhOpenQueryW(std::ptr::null(), 0, &mut h) != 0 || h == 0 {
            return (None, "unavailable_no_hw_sensor");
        }
        let _q = Query(h);
        if PdhAddEnglishCounterW(h, path.as_ptr(), 0, &mut c) != 0
            || c == 0
            || PdhCollectQueryData(h) != 0
        {
            return (None, "unavailable_no_hw_sensor");
        }
        let (mut bytes, mut n) = (0u32, 0u32);
        if PdhGetFormattedCounterArrayW(c, PDH_FMT_DOUBLE, &mut bytes, &mut n, std::ptr::null_mut())
            != PDH_MORE_DATA
            || bytes == 0
            || bytes > 1024 * 1024
        {
            return (None, "unavailable_no_hw_sensor");
        }
        let mut backing = vec![0usize; (bytes as usize).div_ceil(std::mem::size_of::<usize>())];
        let ptr = backing.as_mut_ptr().cast::<PDH_FMT_COUNTERVALUE_ITEM_W>();
        if PdhGetFormattedCounterArrayW(c, PDH_FMT_DOUBLE, &mut bytes, &mut n, ptr) != 0 || n == 0 {
            return (None, "unavailable_no_hw_sensor");
        }
        let items = std::slice::from_raw_parts(ptr, (n as usize).min(64));
        let mut max_c: Option<f64> = None;
        for it in items {
            if it.FmtValue.CStatus <= 1 {
                if let Some(tc) = thermal_zone_tenths_kelvin_to_c(it.FmtValue.Anonymous.doubleValue) {
                    max_c = Some(max_c.map_or(tc, |m| m.max(tc)));
                }
            }
        }
        match max_c {
            Some(v) => (Some(v), "pdh_thermal_zone"),
            None => (None, "unavailable_no_hw_sensor"),
        }
    }
}

#[cfg(not(windows))]
pub fn sample_cpu_temp_c() -> (Option<f64>, &'static str) {
    (None, "unavailable_no_hw_sensor")
}

/// Best-effort native Win32 PDH shared adapter memory usage (bytes) for an exact LUID.
/// Cached for 1.5s outside the lock so `/api/telemetry` never stalls on repeated PDH opens.
pub fn sample_igpu_shared_used_mib(luid: [u8; 8]) -> Option<u32> {
    {
        let cache = IGPU_SHARED_CACHE.lock();
        if let Some((at, cached_luid, val)) = *cache {
            if cached_luid == luid && at.elapsed() < IGPU_SHARED_CACHE_TTL {
                return val;
            }
        }
    }
    let val = sample_igpu_shared_used_mib_uncached(luid);
    *IGPU_SHARED_CACHE.lock() = Some((Instant::now(), luid, val));
    val
}

#[cfg(windows)]
fn sample_igpu_shared_used_mib_uncached(luid: [u8; 8]) -> Option<u32> {
    use windows_sys::Win32::System::Performance::{
        PdhAddEnglishCounterW, PdhCloseQuery, PdhCollectQueryData, PdhGetFormattedCounterArrayW,
        PdhOpenQueryW, PDH_FMT_COUNTERVALUE_ITEM_W, PDH_FMT_LARGE, PDH_MORE_DATA,
    };
    struct Query(isize);
    impl Drop for Query {
        fn drop(&mut self) {
            unsafe {
                PdhCloseQuery(self.0);
            }
        }
    }
    let needle = format!("luid_{}", format_luid(luid));
    let path: Vec<u16> = r"\GPU Adapter Memory(*)\Shared Usage"
        .encode_utf16()
        .chain(Some(0))
        .collect();
    let (mut h, mut c) = (0isize, 0isize);
    unsafe {
        if PdhOpenQueryW(std::ptr::null(), 0, &mut h) != 0 || h == 0 {
            return None;
        }
        let _q = Query(h);
        if PdhAddEnglishCounterW(h, path.as_ptr(), 0, &mut c) != 0
            || c == 0
            || PdhCollectQueryData(h) != 0
        {
            return None;
        }
        let (mut bytes, mut n) = (0u32, 0u32);
        if PdhGetFormattedCounterArrayW(c, PDH_FMT_LARGE, &mut bytes, &mut n, std::ptr::null_mut())
            != PDH_MORE_DATA
            || bytes == 0
            || bytes > 4 * 1024 * 1024
        {
            return None;
        }
        let len = bytes as usize;
        let mut backing = vec![0usize; len.div_ceil(std::mem::size_of::<usize>())];
        let ptr = backing.as_mut_ptr().cast::<PDH_FMT_COUNTERVALUE_ITEM_W>();
        if PdhGetFormattedCounterArrayW(c, PDH_FMT_LARGE, &mut bytes, &mut n, ptr) != 0 {
            return None;
        }
        let start = backing.as_ptr() as usize;
        let end = start.checked_add(bytes as usize)?;
        let items = std::slice::from_raw_parts(ptr, (n as usize).min(256));
        for it in items {
            let name_ptr = it.szName as usize;
            if name_ptr < start || name_ptr >= end || name_ptr % 2 != 0 {
                continue;
            }
            let remaining = ((end - name_ptr) / 2).min(256);
            let units = std::slice::from_raw_parts(it.szName, remaining);
            let Some(z) = units.iter().position(|x| *x == 0) else {
                continue;
            };
            let Ok(name) = String::from_utf16(&units[..z]) else {
                continue;
            };
            if name.to_ascii_lowercase().contains(&needle) && it.FmtValue.CStatus <= 1 {
                if let Ok(b) = u64::try_from(it.FmtValue.Anonymous.largeValue) {
                    return Some((b / (1024 * 1024)) as u32);
                }
            }
        }
        None
    }
}

#[cfg(not(windows))]
fn sample_igpu_shared_used_mib_uncached(_luid: [u8; 8]) -> Option<u32> {
    None
}

/// Build an honest native iGPU telemetry record without fake power or utilization values.
pub fn query_igpu_telemetry_native(engine_version: &str, active: bool, role: &str) -> IgpuTelemetry {
    let inv = refresh_dxgi_inventory();
    let ram = query_ram_telemetry();
    let shared_used = inv.amd_luid.and_then(sample_igpu_shared_used_mib);
    let source = match (inv.source, shared_used.is_some()) {
        ("dxgi", true) => "dxgi+pdh",
        (s, _) => s,
    };
    IgpuTelemetry {
        name: inv.amd_name,
        engine: engine_version.into(),
        unified_ram_gb: ram.total_gb,
        active,
        role: role.into(),
        dedicated_vram_mib: inv.amd_dedicated_mib,
        shared_mem_mib: inv.amd_shared_mib,
        shared_mem_used_mib: shared_used,
        util_pct: None,
        igpu_power_w: None,
        apu_package_power_w: None,
        power_source: "unavailable_no_hw_sensor".into(),
        adapter_luid: inv.amd_luid.map(format_luid),
        telemetry_source: source.into(),
    }
}

#[path = "nvidia_probe.rs"]
mod nvidia_probe;
/// Reuse the same checked private Job, bounded output and cleanup quarantine
/// for the internal read-only capacity child. No public command runner.
pub(crate) fn bounded_capacity_probe_stdout(cmd:Command,timeout:std::time::Duration)->Result<String,&'static str>{
    nvidia_probe::bounded_stdout(cmd,timeout)
}


pub(crate) fn driver_probe_cleanup_unverified()->bool{nvidia_probe::cleanup_unverified_latched()}
pub(crate) fn driver_probe_cleanup_detail()->Option<String>{nvidia_probe::cleanup_unverified_detail()}
// A successful driver read may be reused only within one second, by exact
// UUID. A failed refresh never relabels the previous sample as fresh.
struct NvidiaRawSample { text:Result<String,&'static str>, at:Instant, unix:f64 }
static NVIDIA_RAW:LazyLock<Mutex<Option<NvidiaRawSample>>>=LazyLock::new(||Mutex::new(None));
const NVIDIA_RAW_TTL:std::time::Duration=std::time::Duration::from_millis(1000);
const NVIDIA_ERR_TTL:std::time::Duration=std::time::Duration::from_secs(8);
#[cfg(windows)]
pub(crate) fn checked_nvidia_smi_path()->Option<std::path::PathBuf>{
    // GetSystemDirectoryW + NVSMI absolute fallback, never trusting mutable PATH (BB-BLK-03).
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::Win32::System::SystemInformation::GetSystemDirectoryW;
    let mut b=vec![0u16;32768];let n=unsafe{GetSystemDirectoryW(b.as_mut_ptr(),b.len() as u32)}as usize;
    if n>0&&n<b.len(){
        if let Ok(d)=std::path::PathBuf::from(std::ffi::OsString::from_wide(&b[..n])).canonicalize(){
            if let Ok(p)=d.join("nvidia-smi.exe").canonicalize(){
                if p.parent().is_some_and(|par|par.to_string_lossy().eq_ignore_ascii_case(&d.to_string_lossy()))&&p.is_file(){
                    return Some(p);
                }
            }
        }
    }
    let fallbacks = [
        std::path::Path::new(r"C:\Windows\System32\nvidia-smi.exe"),
        std::path::Path::new(r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"),
    ];
    for cand in fallbacks {
        if let Ok(p) = cand.canonicalize() {
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}
fn query_nvidia_raw()->Result<(String,Instant,f64),&'static str>{
    let mut cache=NVIDIA_RAW.try_lock().ok_or("driver_probe_busy")?;
    // Never admit a prior successful sample after checked cleanup failed.
    if nvidia_probe::cleanup_unverified_latched(){*cache=None;return Err("driver_probe_cleanup_unverified");}
    if let Some(s)=cache.as_ref(){
        match &s.text {
            Ok(txt) if s.at.elapsed()<=NVIDIA_RAW_TTL => return Ok((txt.clone(),s.at,s.unix)),
            Err(e) if s.at.elapsed()<=NVIDIA_ERR_TTL => return Err(e),
            _ => {}
        }
    }
    *cache=None;
    #[cfg(windows)]let exe=checked_nvidia_smi_path().ok_or("driver_tool_unavailable")?;
    #[cfg(not(windows))]let exe="nvidia-smi";
    let mut cmd=Command::new(exe);cmd.args([nvidia_probe::FIELDS,"--format=csv,noheader,nounits"]);
    #[cfg(windows)]{
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
        for (k, def) in [
            ("SystemDrive", r"C:"),
            ("SystemRoot", r"C:\Windows"),
            ("WINDIR", r"C:\Windows"),
            ("ProgramData", r"C:\ProgramData"),
            ("ProgramFiles", r"C:\Program Files"),
        ] {
            if std::env::var_os(k).is_none() {
                cmd.env(k, def);
            }
        }
    }
    match nvidia_probe::bounded_stdout(cmd,std::time::Duration::from_secs(3)) {
        Ok(text) => {
            let at=Instant::now();let unix=unix_ts_sec();
            *cache=Some(NvidiaRawSample{text:Ok(text.clone()),at,unix});
            Ok((text,at,unix))
        }
        Err(e) => {
            let at=Instant::now();let unix=unix_ts_sec();
            if e != "driver_probe_cleanup_unverified" {
                *cache=Some(NvidiaRawSample{text:Err(e),at,unix});
            }
            Err(e)
        }
    }
}
fn nvidia_observed(text:&str,selector:Option<&str>,explicit:bool,at:Instant,unix:f64)->EgpuTelemetry{
    let n=text.lines().filter(|l|!l.trim().is_empty()).count();
    if explicit&&selector.and_then(|x|crate::capacity_identity::GpuUuid::parse(x).ok()).is_none(){return EgpuTelemetry{probe_status:"invalid_selected_uuid".into(),..Default::default()};}
    let age=at.elapsed().as_millis().min(u64::MAX as u128)as u64;
    if at.elapsed()>NVIDIA_RAW_TTL{return EgpuTelemetry{probe_status:"stale".into(),..Default::default()};}
    match nvidia_probe::parse(text,selector){
        Ok(r)=>EgpuTelemetry{present:true,telemetry_ok:true,probe_status:"selected".into(),adapter_count:n,
            name:r.name,uuid:r.uuid,pci_bus_id:r.bdf,compute_capability:r.cc,temp_c:r.temp,power_w:r.watts,
            vram_used_mib:Some(r.used),vram_free_mib:Some(r.free),vram_total_mib:Some(r.total),util_pct:r.util,
            sampled_unix:Some(unix),sample_age_ms:Some(age),topology:"unknown".into(),identity_status:"driver_uuid_bdf_only".into()},
        Err((status,count))=>EgpuTelemetry{present:count>0,adapter_count:count,
            probe_status:if explicit&&status=="unresolved_cuda_selection"{"selected_uuid_missing"}else{status}.into(),
            sampled_unix:Some(unix),sample_age_ms:Some(age),topology:"unknown".into(),..Default::default()}
    }
}
fn egpu_unplugged() -> EgpuTelemetry {
    EgpuTelemetry {
        present: false,
        telemetry_ok: false,
        probe_status: "not_present".into(),
        topology: "unplugged".into(),
        ..Default::default()
    }
}

/// UI/global selection still honors an explicit environment mask and refuses
/// ambiguous multi-device fallback. Short-circuits BEFORE spawning `nvidia-smi`
/// when CUDA is masked OR DXGI reports no hardware NVIDIA adapter attached.
pub fn query_egpu_nvidia_smi() -> EgpuTelemetry {
    let mask = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    if nvidia_probe::is_cuda_mask_hidden(mask.as_deref()) {
        return EgpuTelemetry {
            present: false,
            telemetry_ok: false,
            probe_status: "cuda_hidden".into(),
            topology: "unplugged".into(),
            ..Default::default()
        };
    }
    if refresh_dxgi_inventory().nvidia_present == Some(false) {
        return egpu_unplugged();
    }
    match query_nvidia_raw() {
        Ok((s, at, u)) => nvidia_observed(&s, mask.as_deref(), false, at, u),
        Err(e) => EgpuTelemetry {
            probe_status: e.into(),
            ..Default::default()
        },
    }
}
/// Watchdog readback for an already-owned worker. Never resolves a different
/// device, even if another GPU currently has more free VRAM or is newly added.
pub fn query_egpu_nvidia_smi_for_uuid(uuid: &str) -> EgpuTelemetry {
    if crate::capacity_identity::GpuUuid::parse(uuid).is_err() {
        return EgpuTelemetry {
            probe_status: "invalid_selected_uuid".into(),
            ..Default::default()
        };
    }
    if refresh_dxgi_inventory().nvidia_present == Some(false) {
        return egpu_unplugged();
    }
    match query_nvidia_raw() {
        Ok((s, at, u)) => nvidia_observed(&s, Some(uuid), true, at, u),
        Err(e) => EgpuTelemetry {
            probe_status: e.into(),
            ..Default::default()
        },
    }
}

pub fn unix_ts_sec() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| (d.as_secs_f64() * 10.0).round() / 10.0)
        .unwrap_or(0.0)
}

pub fn collect_hw_telemetry_raw() -> (EgpuTelemetry, RamTelemetry, CpuTelemetry) {
    refresh_igpu_name();
    let egpu = query_egpu_nvidia_smi();
    let ram = query_ram_telemetry();
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(0);
    let (temp_c, temp_source) = sample_cpu_temp_c();
    let cpu = CpuTelemetry {
        cores,
        util_pct: sample_cpu_pct(),
        temp_c,
        temp_source: temp_source.into(),
    };
    (egpu, ram, cpu)
}

pub struct TelemetryStore {
    cached: Option<(EgpuTelemetry, RamTelemetry, CpuTelemetry, f64)>,
    series: VecDeque<TelemetryPoint>,
    last_activity: Instant,
}

impl Default for TelemetryStore {
    fn default() -> Self {
        Self::new()
    }
}

impl TelemetryStore {
    pub fn new() -> Self {
        Self {
            cached: None,
            series: VecDeque::with_capacity(64),
            last_activity: Instant::now(),
        }
    }

    pub fn touch_activity(&mut self) {
        self.last_activity = Instant::now();
    }

    pub fn idle_seconds(&self) -> u64 {
        self.last_activity.elapsed().as_secs()
    }

    pub fn record_completed_speed(
        &mut self,
        dec_tps: f64,
        pp_tps: f64,
        ctx_used: u64,
        prefill_ms: f64,
        decode_ms: f64,
    ) {
        self.last_activity = Instant::now();
        let d = (dec_tps.max(0.0) * 10.0).round() / 10.0;
        let p = (pp_tps.max(0.0) * 10.0).round() / 10.0;
        let len = self.series.len();
        if len > 0 {
            if let Some(last) = self.series.back_mut() {
                if d > 0.0 && last.dec_tps <= 0.0 {
                    last.dec_tps = d;
                }
                if ctx_used > 0 {
                    last.ctx_used = ctx_used;
                }
                // Live PrefillProgress/PrefillDone updates pass decode_ms <= 0.0:
                // write directly into the latest sample without dropping len-1 or
                // overwriting earlier points that may belong to a prior request.
                if decode_ms <= 0.0 && p > 0.0 {
                    last.pp_tps = last.pp_tps.max(p);
                }
            }
            if decode_ms > 0.0 && p > 0.0 {
                let dec_ticks = ((decode_ms / 1000.0).round() as usize).clamp(1, len);
                let pp_ticks = ((prefill_ms.max(0.0) / 1000.0).round() as usize).clamp(1, len);
                let pp_end = len.saturating_sub(dec_ticks).max(1);
                let pp_start = pp_end.saturating_sub(pp_ticks);
                for i in pp_start..pp_end {
                    if p > self.series[i].pp_tps {
                        self.series[i].pp_tps = p;
                    }
                }
            }
        } else if let Some((egpu, ram, cpu, _)) = self.cached.clone() {
            self.record_sample(egpu, ram, cpu, d, p, ctx_used);
        }
    }

    pub fn record_sample(
        &mut self,
        egpu: EgpuTelemetry,
        ram: RamTelemetry,
        cpu: CpuTelemetry,
        dec_tps: f64,
        pp_tps: f64,
        ctx_used: u64,
    ) {
        let ts = unix_ts_sec();
        let pt = TelemetryPoint {
            ts,
            cpu: cpu.util_pct,
            gpu: egpu.telemetry_ok.then_some(egpu.util_pct).flatten(),
            gpu_uuid: (egpu.telemetry_ok&&!egpu.uuid.is_empty()).then(||egpu.uuid.clone()),
            temp: egpu.telemetry_ok.then_some(egpu.temp_c).flatten(),
            power: egpu.telemetry_ok.then_some(egpu.power_w).flatten(),
            vram_used: egpu.telemetry_ok.then_some(egpu.vram_used_mib).flatten(),
            vram_free: egpu.telemetry_ok.then_some(egpu.vram_free_mib).flatten(),
            ram_used: ram.used_gb,
            dec_tps: (dec_tps * 10.0).round() / 10.0,
            pp_tps: (pp_tps * 10.0).round() / 10.0,
            ctx_used,
        };
        self.cached = Some((egpu, ram, cpu, ts));
        if self.series.len() >= 60 {
            self.series.pop_front();
        }
        self.series.push_back(pt);
    }

    pub fn latest(&self) -> (EgpuTelemetry, RamTelemetry, CpuTelemetry, f64, Vec<TelemetryPoint>) {
        if let Some((e, r, c, ts)) = &self.cached {
            let age=unix_ts_sec()-*ts;
            if (0.0..=8.0).contains(&age) {
                return (e.clone(),r.clone(),c.clone(),*ts,self.series.iter().cloned().collect());
            }
            // Historical graph remains available; stale values cannot admit new work.
            let stale=EgpuTelemetry { present:e.present, name:e.name.clone(), uuid:e.uuid.clone(),
                probe_status:"stale".into(), ..Default::default() };
            return (stale,RamTelemetry::default(),CpuTelemetry::default(),*ts,self.series.iter().cloned().collect());
        }
        (EgpuTelemetry{probe_status:"pending".into(), ..Default::default()},
         RamTelemetry::default(),CpuTelemetry::default(),0.0,self.series.iter().cloned().collect())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct CommitTelemetry {
    pub commit_ok: bool,
    pub commit_limit_bytes: Option<u64>,
    pub commit_charged_bytes: Option<u64>,
    pub commit_available_bytes: Option<u64>,
}

/// Native Win32 commit limit / charge query (`GetPerformanceInfo`).
/// ZERO PowerShell / ZERO cmd.exe spawning.
#[cfg(windows)]
pub fn query_commit_telemetry() -> CommitTelemetry {
    use windows_sys::Win32::System::ProcessStatus::{GetPerformanceInfo, PERFORMANCE_INFORMATION};
    unsafe {
        let mut p: PERFORMANCE_INFORMATION = std::mem::zeroed();
        p.cb = std::mem::size_of::<PERFORMANCE_INFORMATION>() as u32;
        if GetPerformanceInfo(&mut p, p.cb) == 0 || p.PageSize == 0 {
            return CommitTelemetry::default();
        }
        let page = p.PageSize as u64;
        let limit = (p.CommitLimit as u64).saturating_mul(page);
        let charged = (p.CommitTotal as u64).saturating_mul(page);
        CommitTelemetry {
            commit_ok: limit > 0,
            commit_limit_bytes: Some(limit),
            commit_charged_bytes: Some(charged),
            commit_available_bytes: Some(limit.saturating_sub(charged)),
        }
    }
}

#[cfg(not(windows))]
pub fn query_commit_telemetry() -> CommitTelemetry {
    CommitTelemetry::default()
}

/// Input to the non-double-counting UMA + RTX 50-series resource budget estimator.
/// Covers AMD Ryzen AI Max 388/395 × 32/64/96/128 GB UMA + RTX 50 (8/12/16/24/32 GB).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UmaBudgetInput {
    pub installed_physical_bytes: u64,
    /// Fixed BIOS dedicated VRAM carve-out (DXGI `DedicatedVideoMemory`).
    /// NOTE: On APUs this is already carved out of `installed_physical_bytes`.
    pub bios_carveout_bytes: u64,
    /// OS-visible total physical RAM (`GlobalMemoryStatusEx.ullTotalPhys`).
    /// If 0, derived conservatively as `installed_physical_bytes - bios_carveout_bytes`.
    pub os_visible_physical_bytes: u64,
    /// Windows shared GPU memory ceiling (`~os_visible_physical / 2`).
    /// This is a SUBSET of physical RAM — NEVER added to available RAM or carve-out!
    pub windows_shared_gpu_limit_bytes: u64,
    /// Live free physical RAM (`GlobalMemoryStatusEx.ullAvailPhys`).
    pub os_available_physical_bytes: u64,
    /// Optional Windows commit available (`CommitLimit - CommitTotal`).
    pub commit_available_bytes: Option<u64>,
    /// System reserve kept free for Windows / desktop stability.
    pub os_reserve_bytes: u64,
    // Workload footprint components
    pub model_weights_bytes: u64,
    pub draft_model_bytes: u64,
    pub vision_tower_bytes: u64,
    pub kv_bytes_per_token_per_slot: u64,
    pub ctx_tokens: u32,
    pub concurrency: u32,
    pub runtime_peak_bytes: u64,
    // Optional discrete GPU (RTX 50 Desktop / Laptop / USB4 eGPU)
    pub dgpu_present: bool,
    pub dgpu_total_mib: Option<u32>,
    pub dgpu_free_mib: Option<u32>,
    pub dgpu_required_mib: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UmaBudgetEstimate {
    /// True physical RAM minus live free RAM (background OS + app usage).
    pub background_used_bytes: u64,
    /// True non-overlapping ceiling (`min(os_available, commit_available)`).
    pub effective_host_ceiling_bytes: u64,
    /// Usable UMA budget after OS reserve (NEVER double-counts carve-out or shared).
    pub usable_uma_bytes: u64,
    /// Amount that a naive `carveout + shared` or `avail + shared` bug would overcount.
    pub prevented_double_count_bytes: u64,
    /// Total estimated demand: weights + draft + vision + KV*ctx*conc + runtime_peak.
    pub total_required_bytes: u64,
    pub kv_total_bytes: u64,
    pub uma_fits: bool,
    pub dgpu_launch_floor_ok: bool,
    pub dgpu_hard_floor_ok: bool,
    pub dgpu_fits: bool,
    pub can_load: bool,
    pub downshift_suggestions_zh: Vec<String>,
}

const LAUNCH_VRAM_FLOOR_MIB: u32 = 1536;
const HARD_VRAM_FLOOR_MIB: u32 = 1024;

/// Non-double-counting resource estimator for AMD 388/395 UMA + RTX 50 dGPU.
/// Strictly distinguishes:
/// - BIOS carve-out (already subtracted from OS-visible physical RAM)
/// - Windows shared GPU memory (~Physical/2, a subset of physical RAM)
/// - OS-available physical RAM vs commit limit
/// - Background already-used memory
pub fn estimate_uma_dgpu_budget(inp: &UmaBudgetInput) -> UmaBudgetEstimate {
    let os_visible = if inp.os_visible_physical_bytes > 0 {
        inp.os_visible_physical_bytes
    } else {
        inp.installed_physical_bytes
            .saturating_sub(inp.bios_carveout_bytes)
    };
    let background_used = os_visible.saturating_sub(inp.os_available_physical_bytes);
    let effective_ceiling = match inp.commit_available_bytes {
        Some(commit_avail) => inp.os_available_physical_bytes.min(commit_avail),
        None => inp.os_available_physical_bytes,
    };
    let usable_uma = effective_ceiling.saturating_sub(inp.os_reserve_bytes);

    // Explicitly quantify the overcount avoided by NOT adding BIOS carve-out or
    // Windows shared GPU memory on top of OS-available physical RAM.
    let shared_reported = if inp.windows_shared_gpu_limit_bytes > 0 {
        inp.windows_shared_gpu_limit_bytes
    } else {
        os_visible / 2
    };
    let prevented_double_count = inp.bios_carveout_bytes.saturating_add(shared_reported);

    let kv_total = inp
        .kv_bytes_per_token_per_slot
        .saturating_mul(u64::from(inp.ctx_tokens))
        .saturating_mul(u64::from(inp.concurrency.max(1)));
    let total_required = inp
        .model_weights_bytes
        .saturating_add(inp.draft_model_bytes)
        .saturating_add(inp.vision_tower_bytes)
        .saturating_add(kv_total)
        .saturating_add(inp.runtime_peak_bytes);

    let uma_fits = total_required <= usable_uma;

    let (dgpu_launch_floor_ok, dgpu_hard_floor_ok, dgpu_fits) = if !inp.dgpu_present {
        (true, true, true)
    } else {
        let free = inp.dgpu_free_mib.unwrap_or(0);
        let hard_ok = free >= HARD_VRAM_FLOOR_MIB;
        let launch_ok = free >= LAUNCH_VRAM_FLOOR_MIB;
        let fits = launch_ok && free >= inp.dgpu_required_mib.saturating_add(LAUNCH_VRAM_FLOOR_MIB);
        (launch_ok, hard_ok, fits)
    };

    let mut suggestions = Vec::new();
    if !uma_fits {
        if inp.concurrency > 1 {
            suggestions.push(format!(
                "建议将并发路数从 {} 降至 {}",
                inp.concurrency,
                (inp.concurrency / 2).max(1)
            ));
        }
        if inp.ctx_tokens > 32_768 {
            suggestions.push(format!(
                "建议降低上下文档位（当前 {} -> 建议 32768 或 16384）",
                inp.ctx_tokens
            ));
        } else if inp.ctx_tokens > 8_192 {
            suggestions.push(format!(
                "建议降低上下文档位（当前 {} -> 建议 8192 或 4096）",
                inp.ctx_tokens
            ));
        }
        if inp.kv_bytes_per_token_per_slot > 864 {
            suggestions.push("建议切换为 q8v4 KV 量化以压缩上下文显存/内存占用".into());
        }
        if inp.draft_model_bytes > 0 {
            suggestions.push("建议关闭独立草稿模型或切换为内置 MTP 以释放权重占用".into());
        }
        if suggestions.is_empty() {
            suggestions.push("当前模型最小运行需求超出真实可用统一内存，请选用更小参数或更高量化版本".into());
        }
    }
    if inp.dgpu_present && !dgpu_fits {
        let free = inp.dgpu_free_mib.unwrap_or(0);
        if !dgpu_hard_floor_ok {
            suggestions.push(format!(
                "独显空闲显存仅 {free} MiB（低于 1024 MiB 硬保护线），请关闭其他占显存程序或改用纯核显模式"
            ));
        } else if !dgpu_launch_floor_ok {
            suggestions.push(format!(
                "独显空闲显存 {free} MiB 低于 1536 MiB 启动保护线，建议先释放显存或切换纯核显模式"
            ));
        } else {
            suggestions.push(format!(
                "独显当前空闲 {free} MiB 不足双卡所需 {} MiB + 1536 MiB 保护线，建议降低上下文或切纯核显",
                inp.dgpu_required_mib
            ));
        }
    }

    UmaBudgetEstimate {
        background_used_bytes: background_used,
        effective_host_ceiling_bytes: effective_ceiling,
        usable_uma_bytes: usable_uma,
        prevented_double_count_bytes: prevented_double_count,
        total_required_bytes: total_required,
        kv_total_bytes: kv_total,
        uma_fits,
        dgpu_launch_floor_ok,
        dgpu_hard_floor_ok,
        dgpu_fits,
        can_load: uma_fits && dgpu_fits,
        downshift_suggestions_zh: suggestions,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ram_telemetry_and_tier_report_actual_supported_host() {
        let ram = query_ram_telemetry();
        assert!(ram.ram_ok);
        assert!(ram.total_gb.unwrap_or(0.0) > 4.0);
        let tier = detect_system_ram_tier();
        assert!(matches!(tier.tier.as_str(), "32g" | "64g" | "96g" | "128g"));
    }

    #[test]
    fn dxgi_summary_unplugged_nvidia_reports_not_present() {
        let rows = vec![crate::capacity_dxgi::DxgiPhysicalRow {
            name: "AMD Radeon(TM) 8060S Graphics".into(),
            vendor: 0x1002,
            device: 0x1586,
            subsystem: 0x01241002,
            luid: [8, 6, 1, 0, 0, 0, 0, 0],
            software: false,
            reported_dedicated: 1024 * 1024 * 1024,
            reported_shared: 64 * 1024 * 1024 * 1024,
        }];
        let inv = summarize_dxgi_rows(&rows);
        assert_eq!(inv.nvidia_present, Some(false));
        assert_eq!(inv.amd_name, "AMD Radeon(TM) 8060S Graphics");
        assert_eq!(inv.amd_dedicated_mib, Some(1024));
        assert_eq!(inv.amd_shared_mib, Some(65536));
        assert_eq!(format_luid(inv.amd_luid.unwrap()), "0x00000000_0x00010608");
        let e = egpu_unplugged();
        assert!(!e.present && !e.telemetry_ok);
        assert_eq!(e.probe_status, "not_present");
        assert_eq!(e.topology, "unplugged");
    }

    #[test]
    fn cuda_hidden_mask_short_circuits() {
        assert!(nvidia_probe::is_cuda_mask_hidden(Some("")));
        assert!(nvidia_probe::is_cuda_mask_hidden(Some("  -1  ")));
        assert!(!nvidia_probe::is_cuda_mask_hidden(None));
        assert!(!nvidia_probe::is_cuda_mask_hidden(Some("0")));
    }

    #[test]
    fn thermal_zone_conversion_bounds() {
        assert_eq!(thermal_zone_tenths_kelvin_to_c(3231.5), Some(50.0));
        assert_eq!(thermal_zone_tenths_kelvin_to_c(0.0), None);
        assert_eq!(thermal_zone_tenths_kelvin_to_c(5000.0), None);
        assert_eq!(thermal_zone_tenths_kelvin_to_c(f64::NAN), None);
    }

    #[test]
    fn first_status_returns_pending_and_stale_never_admits_gpu() {
        let mut st=TelemetryStore::default();
        let (e,r,_,ts,_) = st.latest();
        assert_eq!(e.probe_status,"pending");
        assert!(!r.ram_ok && ts==0.0);
        st.cached=Some((EgpuTelemetry{present:true,telemetry_ok:true,vram_free_mib:Some(8192),..Default::default()},
            RamTelemetry{ram_ok:true,..Default::default()},CpuTelemetry::default(),unix_ts_sec()-9.0));
        let (e,r,_,_,_)=st.latest();
        assert_eq!(e.probe_status,"stale");
        assert!(e.present && !e.telemetry_ok && e.vram_free_mib.is_none() && !r.ram_ok);
    }

    #[test]
    fn missing_samples_remain_null_in_history() {
        let mut st=TelemetryStore::default();
        st.record_sample(EgpuTelemetry::default(),RamTelemetry::default(),CpuTelemetry::default(),0.0,0.0,0);
        let point=st.latest().4.pop().unwrap();
        let v=serde_json::to_value(point).unwrap();
        for key in ["cpu","gpu","temp","power","vram_used","vram_free","ram_used"] { assert!(v[key].is_null()); }
    }

    #[test]
    fn live_prefill_updates_latest_point_without_overwriting_prior_request() {
        let mut st = TelemetryStore::new();
        st.record_sample(EgpuTelemetry::default(), RamTelemetry::default(), CpuTelemetry::default(), 0.0, 12.0, 100);
        st.record_sample(EgpuTelemetry::default(), RamTelemetry::default(), CpuTelemetry::default(), 0.0, 0.0, 200);
        st.record_completed_speed(0.0, 480.5, 512, 1200.0, 0.0);
        let points = st.latest().4;
        assert_eq!(points[0].pp_tps, 12.0);
        assert_eq!(points[1].pp_tps, 480.5);
        assert_eq!(points[1].ctx_used, 512);
    }

    #[test]
    fn egpu_probe_never_panics() {
        let _e = query_egpu_nvidia_smi();
    }

    #[test]
    fn uma_dgpu_budget_prevents_double_counting_across_tiers_and_docks() {
        const G: u64 = 1 << 30;
        const M: u64 = 1 << 20;

        // 32G UMA, no dock, 20G model -> MUST refuse and suggest downshift (no double count!)
        let b32 = estimate_uma_dgpu_budget(&UmaBudgetInput {
            installed_physical_bytes: 32 * G,
            bios_carveout_bytes: 4 * G,
            os_visible_physical_bytes: 28 * G,
            windows_shared_gpu_limit_bytes: 14 * G,
            os_available_physical_bytes: 20 * G,
            commit_available_bytes: Some(26 * G),
            os_reserve_bytes: 6 * G,
            model_weights_bytes: 20 * G,
            draft_model_bytes: 1536 * M,
            vision_tower_bytes: 0,
            kv_bytes_per_token_per_slot: 2048,
            ctx_tokens: 65_536,
            concurrency: 2,
            runtime_peak_bytes: 1536 * M,
            dgpu_present: false,
            dgpu_total_mib: None,
            dgpu_free_mib: None,
            dgpu_required_mib: 0,
        });
        assert!(!b32.can_load && !b32.uma_fits);
        assert_eq!(b32.prevented_double_count_bytes, 18 * G);
        assert_eq!(b32.usable_uma_bytes, 14 * G);
        assert!(!b32.downshift_suggestions_zh.is_empty());
        assert!(b32.downshift_suggestions_zh.iter().any(|s| s.contains("q8v4")));

        // 64G UMA, commit lower than physical -> commit caps ceiling honestly
        let b64 = estimate_uma_dgpu_budget(&UmaBudgetInput {
            installed_physical_bytes: 64 * G,
            bios_carveout_bytes: 2 * G,
            os_visible_physical_bytes: 62 * G,
            windows_shared_gpu_limit_bytes: 31 * G,
            os_available_physical_bytes: 42 * G,
            commit_available_bytes: Some(30 * G),
            os_reserve_bytes: 8 * G,
            model_weights_bytes: 20 * G,
            draft_model_bytes: 0,
            vision_tower_bytes: 0,
            kv_bytes_per_token_per_slot: 864,
            ctx_tokens: 32_768,
            concurrency: 1,
            runtime_peak_bytes: 2 * G,
            dgpu_present: false,
            dgpu_total_mib: None,
            dgpu_free_mib: None,
            dgpu_required_mib: 0,
        });
        assert_eq!(b64.effective_host_ceiling_bytes, 30 * G);
        assert_eq!(b64.usable_uma_bytes, 22 * G);
        assert!(!b64.uma_fits);

        // 96G UMA + 8G RTX 5060 dock with low free VRAM (1200 MiB) -> dGPU blocked at 1536 line
        let b96_8g = estimate_uma_dgpu_budget(&UmaBudgetInput {
            installed_physical_bytes: 96 * G,
            bios_carveout_bytes: 1 * G,
            os_visible_physical_bytes: 95 * G,
            windows_shared_gpu_limit_bytes: 47 * G,
            os_available_physical_bytes: 76 * G,
            commit_available_bytes: Some(90 * G),
            os_reserve_bytes: 10 * G,
            model_weights_bytes: 20 * G,
            draft_model_bytes: 0,
            vision_tower_bytes: 0,
            kv_bytes_per_token_per_slot: 864,
            ctx_tokens: 65_536,
            concurrency: 2,
            runtime_peak_bytes: 2 * G,
            dgpu_present: true,
            dgpu_total_mib: Some(8192),
            dgpu_free_mib: Some(1200),
            dgpu_required_mib: 4096,
        });
        assert!(b96_8g.uma_fits);
        assert!(b96_8g.dgpu_hard_floor_ok);
        assert!(!b96_8g.dgpu_launch_floor_ok);
        assert!(!b96_8g.can_load);

        // 128G UMA + 12G RTX 5070 dock with 11000 MiB free -> passes cleanly
        let b128_12g = estimate_uma_dgpu_budget(&UmaBudgetInput {
            installed_physical_bytes: 128 * G,
            bios_carveout_bytes: 1 * G,
            os_visible_physical_bytes: 127 * G,
            windows_shared_gpu_limit_bytes: 63 * G,
            os_available_physical_bytes: 105 * G,
            commit_available_bytes: Some(120 * G),
            os_reserve_bytes: 12 * G,
            model_weights_bytes: 20 * G,
            draft_model_bytes: 1536 * M,
            vision_tower_bytes: 1024 * M,
            kv_bytes_per_token_per_slot: 864,
            ctx_tokens: 65_536,
            concurrency: 4,
            runtime_peak_bytes: 2 * G,
            dgpu_present: true,
            dgpu_total_mib: Some(12288),
            dgpu_free_mib: Some(11000),
            dgpu_required_mib: 6144,
        });
        assert!(b128_12g.can_load && b128_12g.uma_fits && b128_12g.dgpu_fits);
    }
}

#[cfg(test)]mod exact_nvidia_watchdog_tests{
    use super::*;
    const X:&str="GPU-a1234567-abcd-cdef-1234-0123456789ab";
    const Y:&str="GPU-b1234567-abcd-cdef-1234-0123456789ab";
    fn row(id:&str,bus:u8,free:u32)->String{format!("RTX identical, {id}, 37, 10, {}, {free}, 12000, 3, 00000000:{bus:02x}:00.0, 12.0",12000-free)}
    #[test]fn exact_active_uuid_ignores_other_cards_and_fresh_absence(){
        let at=Instant::now();let both=format!("{}\n{}",row(X,1,2000),row(Y,2,10000));
        let e=nvidia_observed(&both,Some(X),true,at,1.);assert_eq!(e.uuid,X);assert_eq!(e.vram_free_mib,Some(2000));assert_eq!(e.topology,"unknown");
        let e=nvidia_observed(&row(Y,2,10000),Some(X),true,at,1.);assert_eq!(e.probe_status,"selected_uuid_missing");assert!(!e.telemetry_ok&&e.vram_free_mib.is_none());
        let e=nvidia_observed(&both,None,false,at,1.);assert!(!e.telemetry_ok);assert_eq!(e.probe_status,"select_device_by_uuid");
        let e=nvidia_observed(&both,Some("0"),true,at,1.);assert_eq!(e.probe_status,"invalid_selected_uuid");
        let e=nvidia_observed(&both,Some(X),true,at-std::time::Duration::from_secs(2),1.);assert_eq!(e.probe_status,"stale");assert!(e.vram_free_mib.is_none());
    }
    #[test]fn timeline_does_not_label_unverified_or_other_gpu_values_as_current(){
        let mut s=TelemetryStore::new();let at=Instant::now();
        for (id,bus,f) in [(X,1,2000),(Y,2,4000)]{s.record_sample(nvidia_observed(&row(id,bus,f),Some(id),true,at,1.),RamTelemetry::default(),CpuTelemetry::default(),0.,0.,0);}
        let mut failed=EgpuTelemetry{uuid:Y.into(),telemetry_ok:false,..Default::default()};failed.vram_free_mib=Some(9000);s.record_sample(failed,RamTelemetry::default(),CpuTelemetry::default(),0.,0.,0);
        let(_,_,_,_,points)=s.latest();assert_eq!(points[0].gpu_uuid.as_deref(),Some(X));assert_eq!(points[1].gpu_uuid.as_deref(),Some(Y));assert!(points[2].gpu_uuid.is_none()&&points[2].vram_free.is_none());
    }
}
