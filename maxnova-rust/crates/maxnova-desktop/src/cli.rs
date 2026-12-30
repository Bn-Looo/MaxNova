use std::path::PathBuf;

pub const DEFAULT_PORT: u16 = 18098;
pub const DEFAULT_MODE: &str = "auto";

#[derive(Debug, Clone)]
pub struct CliArgs {
    pub port: u16,
    pub mode: String,
    pub web_dir: Option<PathBuf>,
    pub headless: bool,
    pub no_single_instance: bool,
    pub show_help: bool,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            port: DEFAULT_PORT,
            mode: DEFAULT_MODE.to_string(),
            web_dir: None,
            headless: false,
            no_single_instance: false,
            show_help: false,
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
                "--port" => {
                    if let Some(val) = it.next() {
                        if let Ok(p) = val.parse::<u16>() {
                            if p > 0 {
                                args.port = p;
                            }
                        }
                    }
                }
                s if s.starts_with("--port=") => {
                    if let Ok(p) = s["--port=".len()..].parse::<u16>() {
                        if p > 0 {
                            args.port = p;
                        }
                    }
                }
                "--mode" => {
                    if let Some(val) = it.next() {
                        args.mode = normalize_mode(&val);
                    }
                }
                s if s.starts_with("--mode=") => {
                    args.mode = normalize_mode(&s["--mode=".len()..]);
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

pub fn normalize_mode(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "igpu" | "amd" | "8060s" => "igpu".to_string(),
        "egpu" | "dual" | "nvidia" | "rtx" => "egpu".to_string(),
        _ => "auto".to_string(),
    }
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
    "MaxNova v5.0 (Native Rust Desktop)\n\
     Usage: MaxNova-Rust.exe [OPTIONS]\n\
       --port <PORT>          Loopback HTTP port (default: 18098)\n\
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
        assert_eq!(a.mode, "igpu");
        assert_eq!(a.web_dir, Some(PathBuf::from("C:\\web")));
        assert!(a.no_single_instance);
    }

    #[test]
    fn parses_equals_syntax() {
        let a = CliArgs::parse(["--port=28098", "--mode=dual"].into_iter().map(String::from));
        assert_eq!(a.port, 28098);
        assert_eq!(a.mode, "egpu");
    }
}
