//! Native Win32 RAM telemetry (`GlobalMemoryStatusEx`), RAM tier advisory,
//! CPU load delta sampler, `nvidia-smi` RTX eGPU probe (safe when absent!),
//! cached AMD Radeon iGPU name probe (via native Win32 `reg.exe`), and rolling series.
//! ZERO Python runtime calls.

use std::sync::LazyLock;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::process::Command;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct EgpuTelemetry {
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
    pub util_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RamTierInfo {
    pub total_gib: f64,
    pub tier: String,
    pub kv_l1_mib: u32,
    pub advisory: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IgpuTelemetry {
    pub name: String,
    pub engine: String,
    pub unified_ram_gb: Option<f64>,
    pub active: bool,
    pub role: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelemetryPoint {
    pub ts: f64,
    pub cpu: f64,
    pub gpu: u32,
    pub temp: f64,
    pub power: f64,
    pub vram_used: u32,
    pub vram_free: u32,
    pub ram_used: f64,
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
}

static CPU_PREV: LazyLock<Mutex<Option<(u64, u64, u64)>>> = LazyLock::new(|| Mutex::new(None));
static IGPU_NAME_CACHE: LazyLock<Mutex<Option<String>>> = LazyLock::new(|| Mutex::new(None));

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

#[cfg(not(windows))]
pub fn query_ram_telemetry() -> RamTelemetry {
    RamTelemetry::default()
}

pub fn detect_system_ram_tier() -> RamTierInfo {
    let mut gib = 0.0f64;
    if let Ok(sim) = std::env::var("MTE_SIMULATE_TOTAL_RAM_GIB") {
        if let Ok(sv) = sim.trim().parse::<f64>() {
            if (8.0..=1024.0).contains(&sv) {
                gib = sv;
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
            }
        }
    }
    if gib <= 0.0 {
        gib = query_ram_telemetry().total_gb.unwrap_or(64.0);
    }
    if gib >= 92.0 {
        RamTierInfo {
            total_gib: gib,
            tier: "128g".into(),
            kv_l1_mib: 8192,
            advisory: String::new(),
        }
    } else if gib >= 44.0 {
        RamTierInfo {
            total_gib: gib,
            tier: "64g".into(),
            kv_l1_mib: 512,
            advisory: "64GB 统一内存满速档：已启用 OV57A + 免缓存专家在线重排".into(),
        }
    } else {
        RamTierInfo {
            total_gib: gib,
            tier: "32g".into(),
            kv_l1_mib: 128,
            advisory: "检测到 32GB 级统一内存：已自动启用低内存保护（建议 4K–8K 上下文或中小型模型）".into(),
        }
    }
}

#[cfg(windows)]
pub fn sample_cpu_pct() -> f64 {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::GetSystemTimes;
    fn ft_to_u64(ft: FILETIME) -> u64 {
        ((ft.dwHighDateTime as u64) << 32) | (ft.dwLowDateTime as u64)
    }
    unsafe {
        let mut idle: FILETIME = std::mem::zeroed();
        let mut kernel: FILETIME = std::mem::zeroed();
        let mut user: FILETIME = std::mem::zeroed();
        if GetSystemTimes(&mut idle, &mut kernel, &mut user) == 0 {
            return 0.0;
        }
        let i = ft_to_u64(idle);
        let k = ft_to_u64(kernel);
        let u = ft_to_u64(user);
        let mut prev = CPU_PREV.lock();
        let pct = if let Some((pi, pk, pu)) = *prev {
            let di = i.saturating_sub(pi);
            let dt = k.saturating_sub(pk).saturating_add(u.saturating_sub(pu));
            if dt > 0 {
                let busy = dt.saturating_sub(di) as f64;
                ((busy * 100.0 / dt as f64).clamp(0.0, 100.0) * 10.0).round() / 10.0
            } else {
                0.0
            }
        } else {
            0.0
        };
        *prev = Some((i, k, u));
        pct
    }
}

#[cfg(not(windows))]
pub fn sample_cpu_pct() -> f64 {
    0.0
}

/// Detect AMD Radeon iGPU name using native `reg.exe` query (cached, zero Python).
pub fn detect_igpu_name() -> String {
    if let Some(cached) = IGPU_NAME_CACHE.lock().clone() {
        return cached;
    }
    let mut detected = "AMD Radeon Graphics (gfx1151)".to_string();
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        let out = Command::new("reg")
            .args([
                "query",
                r"HKLM\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}",
                "/s",
                "/v",
                "DriverDesc",
            ])
            .creation_flags(CREATE_NO_WINDOW)
            .output();
        if let Ok(res) = out {
            if res.status.success() {
                let text = String::from_utf8_lossy(&res.stdout);
                for line in text.lines() {
                    if !line.contains("DriverDesc") {
                        continue;
                    }
                    if let Some((_, val)) = line.split_once("REG_SZ") {
                        let s = val.trim();
                        let low = s.to_ascii_lowercase();
                        if (low.contains("amd") || low.contains("radeon")) && !low.contains("basic") {
                            detected = s.to_string();
                            break;
                        }
                    }
                }
            }
        }
    }
    *IGPU_NAME_CACHE.lock() = Some(detected.clone());
    detected
}

fn parse_opt_f64(s: &str) -> Option<f64> {
    let t = s.trim();
    if t.is_empty() || t.eq_ignore_ascii_case("N/A") || t.eq_ignore_ascii_case("[N/A]") {
        return None;
    }
    t.parse::<f64>().ok().filter(|v| v.is_finite())
}

fn parse_opt_u32(s: &str) -> Option<u32> {
    parse_opt_f64(s).map(|v| v.max(0.0) as u32)
}

/// Probe NVIDIA eGPU via `nvidia-smi`. Completely safe when NVIDIA driver/hardware is absent.
pub fn query_egpu_nvidia_smi() -> EgpuTelemetry {
    #[cfg(windows)]
    let out = {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        Command::new("nvidia-smi")
            .args([
                "--query-gpu=name,uuid,temperature.gpu,power.draw,memory.used,memory.free,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ])
            .creation_flags(CREATE_NO_WINDOW)
            .output()
    };
    #[cfg(not(windows))]
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,uuid,temperature.gpu,power.draw,memory.used,memory.free,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ])
        .output();

    let Ok(res) = out else {
        return EgpuTelemetry::default();
    };
    if !res.status.success() {
        return EgpuTelemetry::default();
    }
    let stdout = String::from_utf8_lossy(&res.stdout);
    let Some(first) = stdout.lines().map(str::trim).find(|l| !l.is_empty()) else {
        return EgpuTelemetry::default();
    };
    let parts: Vec<&str> = first.split(',').map(str::trim).collect();
    if parts.len() < 8 {
        return EgpuTelemetry::default();
    }
    EgpuTelemetry {
        present: true,
        telemetry_ok: true,
        name: parts[0].to_string(),
        uuid: parts[1].to_string(),
        temp_c: parse_opt_f64(parts[2]),
        power_w: parse_opt_f64(parts[3]),
        vram_used_mib: parse_opt_u32(parts[4]),
        vram_free_mib: parse_opt_u32(parts[5]),
        vram_total_mib: parse_opt_u32(parts[6]),
        util_pct: parse_opt_u32(parts[7]),
    }
}

pub fn unix_ts_sec() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| (d.as_secs_f64() * 10.0).round() / 10.0)
        .unwrap_or(0.0)
}

pub fn collect_hw_telemetry_raw() -> (EgpuTelemetry, RamTelemetry, CpuTelemetry) {
    let egpu = query_egpu_nvidia_smi();
    let ram = query_ram_telemetry();
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(0);
    let cpu = CpuTelemetry {
        cores,
        util_pct: sample_cpu_pct(),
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
            gpu: egpu.util_pct.unwrap_or(0),
            temp: egpu.temp_c.unwrap_or(0.0),
            power: egpu.power_w.unwrap_or(0.0),
            vram_used: egpu.vram_used_mib.unwrap_or(0),
            vram_free: egpu.vram_free_mib.unwrap_or(0),
            ram_used: ram.used_gb.unwrap_or(0.0),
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
            (e.clone(), r.clone(), c.clone(), *ts, self.series.iter().cloned().collect())
        } else {
            let (e, r, c) = collect_hw_telemetry_raw();
            (e, r, c, unix_ts_sec(), self.series.iter().cloned().collect())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ram_telemetry_and_tier_work_on_windows() {
        let ram = query_ram_telemetry();
        assert!(ram.ram_ok);
        assert!(ram.total_gb.unwrap_or(0.0) > 4.0);
        let tier = detect_system_ram_tier();
        assert!(matches!(tier.tier.as_str(), "32g" | "64g" | "128g"));
    }

    #[test]
    fn egpu_probe_never_panics() {
        let _e = query_egpu_nvidia_smi();
    }
}
