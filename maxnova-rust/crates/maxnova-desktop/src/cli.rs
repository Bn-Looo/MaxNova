use std::path::PathBuf;

pub const DEFAULT_PORT: u16 = maxnova_core::DEFAULT_PORT;
pub const DEFAULT_MODE: &str = "auto";

#[derive(Debug, Clone)]
pub struct CliArgs {
    pub port: u16,
    /// True when `--port` was explicitly passed on the command line.
    /// When false, `port_contract::resolve_effective_port` prefers persisted
    /// `maxnova_config.json` (`app.listen_port`) before falling back to `DEFAULT_PORT`.
    pub port_explicit: bool,
    pub mode: String,
    pub web_dir: Option<PathBuf>,
    pub headless: bool,
    pub no_single_instance: bool,
    pub show_help: bool,
    /// Explicit CLI validation errors (BS-08: never silently ignore invalid `--port`/`--mode`).
    pub parse_errors: Vec<String>,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            port: DEFAULT_PORT,
            port_explicit: false,
            mode: DEFAULT_MODE.to_string(),
            web_dir: None,
            headless: false,
            no_single_instance: false,
            show_help: false,
            parse_errors: Vec::new(),
        }
    }
}

impl CliArgs {
    pub fn parse_from_env() -> Self {
        Self::parse(std::env::args().skip(1))
    }

    pub fn parse<I>(iter: I) -> Self
    where
        I: IntoIterator<Item = String>,
    {
        let mut args = Self::default();
        let mut it = iter.into_iter();
        while let Some(arg) = it.next() {
            match arg.as_str() {
                "--headless" => args.headless = true,
                "--no-single-instance" => args.no_single_instance = true,
                "--help" | "-h" => args.show_help = true,
                "--port" => match it.next() {
                    Some(val) => match parse_valid_port(&val) {
                        Ok(p) => {
                            args.port = p;
                            args.port_explicit = true;
                        }
                        Err(e) => args.parse_errors.push(e),
                    },
                    None => args.parse_errors.push("--port 缺少端口号参数（有效范围 1024..=65535）".into()),
                },
                s if s.starts_with("--port=") => {
                    let val = &s["--port=".len()..];
                    match parse_valid_port(val) {
                        Ok(p) => {
                            args.port = p;
                            args.port_explicit = true;
                        }
                        Err(e) => args.parse_errors.push(e),
                    }
                }
                "--mode" => match it.next() {
                    Some(val) => match parse_valid_mode(&val) {
                        Ok(m) => args.mode = m,
                        Err(e) => args.parse_errors.push(e),
                    },
                    None => args.parse_errors.push("--mode 缺少模式参数（可选 auto|igpu|egpu|dual）".into()),
                },
                s if s.starts_with("--mode=") => {
                    let val = &s["--mode=".len()..];
                    match parse_valid_mode(val) {
                        Ok(m) => args.mode = m,
                        Err(e) => args.parse_errors.push(e),
                    }
                }
                "--web-dir" => {
                    if let Some(val) = it.next() {
                        if !val.trim().is_empty() {
                            args.web_dir = Some(PathBuf::from(val));
                        }
                    }
                }
                s if s.starts_with("--web-dir=") => {
                    let val = &s["--web-dir=".len()..];
                    if !val.trim().is_empty() {
                        args.web_dir = Some(PathBuf::from(val));
                    }
                }
                _ => {}
            }
        }
        args
    }
}

fn parse_valid_port(raw: &str) -> Result<u16, String> {
    let trimmed = raw.trim();
    match trimmed.parse::<u16>() {
        Ok(p) if p >= 1024 => Ok(p),
        _ => Err(format!("无效端口号 \"{trimmed}\"（必须为 1024..=65535 之间的整数）")),
    }
}

fn parse_valid_mode(raw: &str) -> Result<String, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok("auto".to_string()),
        "igpu" | "amd" | "8060s" => Ok("igpu".to_string()),
        "egpu" | "dual" | "nvidia" | "rtx" => Ok("egpu".to_string()),
        other => Err(format!("无效运行模式 \"{other}\"（可选：auto、igpu、egpu、dual）")),
    }
}

#[allow(dead_code)]
pub fn normalize_mode(raw: &str) -> String {
    parse_valid_mode(raw).unwrap_or_else(|_| "auto".to_string())
}

pub fn resolve_web_dir(explicit: Option<&PathBuf>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        if p.is_dir() {
            return Some(p.clone());
        }
    }
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("web"));
            if let Some(p1) = dir.parent() {
                candidates.push(p1.join("web"));
                candidates.push(p1.join("mte-hip-engine").join("web"));
                if let Some(p2) = p1.parent() {
                    candidates.push(p2.join("mte-hip-engine").join("web"));
                    if let Some(p3) = p2.parent() {
                        candidates.push(p3.join("mte-hip-engine").join("web"));
                    }
                }
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("web"));
        candidates.push(cwd.join("mte-hip-engine").join("web"));
    }
    candidates.into_iter().find(|p| p.join("index.html").is_file() || p.is_dir())
}

pub fn usage_text() -> &'static str {
    "MaxNova v6.2 (Native Rust Desktop)\n\
     Usage: MaxNova-Rust.exe [OPTIONS]\n\
       --port <PORT>          Override loopback HTTP port (default: config app.listen_port or 18198)\n\
       --mode <auto|igpu|egpu> Inference mode (default: auto)\n\
       --web-dir <PATH>       Static frontend web directory\n\
       --headless             Run embedded HTTP server without GUI window\n\
       --no-single-instance   Allow isolated multiple instances (e.g. test ports)\n\
       --help, -h             Show this help text\n"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_cli_flags() {
        let a = CliArgs::parse(
            [
                "--headless",
                "--port",
                "19098",
                "--mode",
                "igpu",
                "--web-dir",
                "C:\\web",
                "--no-single-instance",
            ]
            .into_iter()
            .map(String::from),
        );
        assert!(a.headless);
        assert_eq!(a.port, 19098);
        assert!(a.port_explicit);
        assert_eq!(a.mode, "igpu");
        assert_eq!(a.web_dir, Some(PathBuf::from("C:\\web")));
        assert!(a.no_single_instance);
    }

    #[test]
    fn parses_equals_syntax() {
        let a = CliArgs::parse(["--port=28098", "--mode=dual"].into_iter().map(String::from));
        assert_eq!(a.port, 28098);
        assert!(a.port_explicit);
        assert_eq!(a.mode, "egpu");
    }

    #[test]
    fn default_port_is_18198_and_not_explicit() {
        let a = CliArgs::parse(Vec::<String>::new());
        assert_eq!(a.port, 18198);
        assert!(!a.port_explicit);
        assert!(a.parse_errors.is_empty());
    }

    #[test]
    fn invalid_port_and_mode_report_errors() {
        let a = CliArgs::parse(
            ["--port", "abc", "--mode", "quantum"]
                .into_iter()
                .map(String::from),
        );
        assert_eq!(a.parse_errors.len(), 2);
        assert!(a.parse_errors[0].contains("无效端口号"));
        assert!(a.parse_errors[1].contains("无效运行模式"));

        let b = CliArgs::parse(["--port=80"].into_iter().map(String::from));
        assert_eq!(b.parse_errors.len(), 1);
    }
}
