//! Lightweight read-only `.basalt` (BASALTMF v2/v3) header/section probe and
//! `.prof` binary expert-profile validator + self-contained lookup chain.
//!
//! Reads ONLY the 64 KiB container directory header (plus the bounded `meta`
//! JSON section if present and <= 32 MiB) — never loads tensor weights or
//! triggers GPU initialization.

use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// Fixed size of the BASALTMF directory header at offset 0.
pub const BASALT_HEADER_BYTES: usize = 64 * 1024;
const BASALT_FILE_HEAD: usize = 64;
const BASALT_ENTRY_SIZE: usize = 128;
const MAX_META_JSON_BYTES: u64 = 32 * 1024 * 1024;
/// Binary `.prof` header size: 5 x u32 little-endian.
pub const PROF_HEADER_BYTES: usize = 20;

/// Parsed section metadata from a BASALTMF directory header.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BasaltSectionInfo {
    pub name: String,
    pub part: u8,
    pub offset: u64,
    pub bytes: u64,
}

/// Capabilities and geometry discovered purely from the `.basalt` header.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BasaltHeaderProbe {
    pub version: u32,
    pub part: u8,
    pub extra_parts: u8,
    pub arch: Option<String>,
    pub layers: Option<u32>,
    pub experts: Option<u32>,
    pub embd: Option<u32>,
    pub context: Option<u32>,
    pub has_dflash2: bool,
    pub has_dmtp: bool,
    pub has_mtp: bool,
    pub has_vision: bool,
    pub has_experts: bool,
    pub sections: Vec<String>,
}

impl BasaltHeaderProbe {
    /// Canonical expert profile stem such as `"qwen4exp-40x256"`.
    pub fn profile_stem(&self) -> Option<String> {
        let arch = self.arch.as_deref()?;
        let layers = self.layers.filter(|&n| n > 0)?;
        let experts = self.experts.filter(|&n| n > 0)?;
        Some(format!("{arch}-{layers}x{experts}"))
    }

    /// True when the model is an MoE pack that expects a VRAM expert ranking profile.
    pub fn requires_expert_profile(&self) -> bool {
        self.has_experts && self.experts.is_some_and(|n| n > 0) && self.profile_stem().is_some()
    }
}

/// Validated metadata header of a Basalt binary `.prof` file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertProfileHeader {
    pub version: u32,
    pub layers: u32,
    pub experts: u32,
    pub n_ranked: u32,
    pub n_counts: u32,
    pub file_bytes: u64,
}

/// Outcome of resolving an expert profile using the self-contained search chain.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResolvedExpertProfile {
    pub path: PathBuf,
    pub header: ExpertProfileHeader,
    pub source_tier: String,
}

fn le32(s: &[u8]) -> u32 {
    u32::from_le_bytes(s.try_into().expect("checked 4-byte slice"))
}

fn le64(s: &[u8]) -> u64 {
    u64::from_le_bytes(s.try_into().expect("checked 8-byte slice"))
}

fn json_u32(v: Option<&serde_json::Value>) -> Option<u32> {
    v.and_then(|x| x.as_u64()).and_then(|n| u32::try_from(n).ok())
}

/// Parse a 64 KiB BASALTMF header buffer (pure function, ideal for unit tests).
pub fn parse_basalt_header_bytes(hdr: &[u8]) -> Result<(BasaltHeaderProbe, Vec<BasaltSectionInfo>)> {
    ensure!(
        hdr.len() >= BASALT_HEADER_BYTES,
        "BASALTMF 头部不足 64 KiB（实际 {} 字节）",
        hdr.len()
    );
    ensure!(&hdr[..8] == b"BASALTMF", "不是有效的 BASALTMF 容器文件");

    let version = le32(&hdr[8..12]);
    let count = le32(&hdr[12..16]) as usize;
    let part = hdr[24];
    let extra = hdr[25];
    ensure!(
        matches!(version, 2 | 3),
        "不支持的 BASALTMF 版本：{version}"
    );
    let max_sections = (BASALT_HEADER_BYTES - BASALT_FILE_HEAD) / BASALT_ENTRY_SIZE;
    ensure!(
        count > 0 && count <= max_sections,
        "BASALTMF 段表数量异常：{count}"
    );

    let mut sections = Vec::with_capacity(count);
    let mut section_names = Vec::with_capacity(count);
    let mut map: BTreeMap<String, u64> = BTreeMap::new();

    for i in 0..count {
        let base = BASALT_FILE_HEAD + i * BASALT_ENTRY_SIZE;
        let e = &hdr[base..base + BASALT_ENTRY_SIZE];
        let end = e[..64]
            .iter()
            .position(|&b| b == 0)
            .context("BASALTMF 段名缺少结束符")?;
        let name = std::str::from_utf8(&e[..end])
            .context("BASALTMF 段名不是有效 UTF-8")?
            .to_string();
        let offset = le64(&e[64..72]);
        let bytes = le64(&e[72..80]);
        let owner = e[112];
        map.insert(name.clone(), bytes);
        section_names.push(name.clone());
        sections.push(BasaltSectionInfo {
            name,
            part: owner,
            offset,
            bytes,
        });
    }

    let has_non_empty = |k: &str| map.get(k).copied().unwrap_or(0) > 0;
    let has_dflash2 = has_non_empty("dflash2");
    let has_dmtp = has_non_empty("dmtp");
    let has_mtp = has_non_empty("mtp/dense") || has_non_empty("mtp/experts") || has_non_empty("mtp");
    let has_vision = has_non_empty("vision/mmproj");
    let has_experts = has_non_empty("experts");

    let probe = BasaltHeaderProbe {
        version,
        part,
        extra_parts: extra,
        arch: None,
        layers: None,
        experts: None,
        embd: None,
        context: None,
        has_dflash2,
        has_dmtp,
        has_mtp,
        has_vision,
        has_experts,
        sections: section_names,
    };

    Ok((probe, sections))
}

/// Apply bounded `meta` JSON fields onto a `BasaltHeaderProbe`.
pub fn apply_meta_json(probe: &mut BasaltHeaderProbe, meta_raw: &[u8]) {
    let Ok(val) = serde_json::from_slice::<serde_json::Value>(meta_raw) else {
        return;
    };
    let kv = val.get("gguf_kv");
    let arch = val
        .get("arch")
        .and_then(|v| v.as_str())
        .or_else(|| kv.and_then(|k| k.get("general.architecture")).and_then(|v| v.as_str()))
        .map(|s| s.to_string());
    if let Some(a) = arch {
        let geom = val.get("geometry");
        let get_dim = |key: &str| {
            json_u32(kv.and_then(|k| k.get(format!("{a}.{key}"))))
                .or_else(|| json_u32(geom.and_then(|g| g.get(key))))
        };
        probe.layers = get_dim("block_count");
        probe.experts = get_dim("expert_count");
        probe.embd = get_dim("embedding_length");
        probe.context = get_dim("context_length");
        probe.arch = Some(a);
    }
    if val.get("dflash2").is_some_and(|v| v.is_object()) {
        // Keep section presence AND meta.dflash2 requirement aligned.
        // Do NOT mark has_dflash2=true if the binary section itself is missing.
    } else if probe.has_dflash2 {
        // Section exists; keep true only if meta doesn't explicitly negate it.
        // If meta has an explicit null/false dflash2 key, treat as absent.
        if val.get("dflash2").is_some_and(|v| v.is_null() || v == &serde_json::Value::Bool(false)) {
            probe.has_dflash2 = false;
        }
    }
}

/// Read ONLY the 64 KiB header (and bounded `meta` JSON section when present)
/// of a `.basalt` file on disk. Never reads weight sections.
pub fn probe_basalt_file(path: &Path) -> Result<BasaltHeaderProbe> {
    let mut f = File::open(path)
        .with_context(|| format!("无法打开 Basalt 模型文件：{}", path.display()))?;
    let meta = f.metadata()?;
    ensure!(
        meta.len() >= BASALT_HEADER_BYTES as u64,
        "Basalt 模型文件过小（{} 字节），缺少完整 64 KiB 目录头：{}",
        meta.len(),
        path.display()
    );
    let mut hdr = vec![0u8; BASALT_HEADER_BYTES];
    f.read_exact(&mut hdr)?;
    let (mut probe, sections) = parse_basalt_header_bytes(&hdr)?;

    // Read only the bounded `meta` JSON section (in part 0) to extract arch/layers/experts/context.
    if let Some(m) = sections.iter().find(|s| s.name == "meta" && s.part == 0) {
        if (2..=MAX_META_JSON_BYTES).contains(&m.bytes)
            && m.offset.checked_add(m.bytes).is_some_and(|end| end <= meta.len())
        {
            let mut raw = vec![0u8; m.bytes as usize];
            if f.seek(SeekFrom::Start(m.offset)).is_ok() && f.read_exact(&mut raw).is_ok() {
                apply_meta_json(&mut probe, &raw);
            }
        }
    }
    Ok(probe)
}

/// Validate a Basalt binary `.prof` file header and exact payload size.
/// Format: 20-byte LE header `[version=1, layers, experts, n_ranked, n_counts]`
/// followed by `n_ranked * 4` bytes of `(u16 layer, u16 expert)` pairs and
/// `n_counts * 4` bytes of `u32` routing counts.
pub fn validate_expert_profile(
    path: &Path,
    expected_layers: Option<u32>,
    expected_experts: Option<u32>,
) -> Result<ExpertProfileHeader> {
    let meta = fs::metadata(path)
        .with_context(|| format!("无法读取专家配置元数据：{}", path.display()))?;
    ensure!(meta.is_file(), "专家配置不是普通文件：{}", path.display());
    let file_bytes = meta.len();
    ensure!(
        file_bytes >= PROF_HEADER_BYTES as u64,
        "专家配置 {} 过小（{} 字节），无法包含 20 字节头部",
        path.display(),
        file_bytes
    );

    let mut f = File::open(path)
        .with_context(|| format!("无法打开专家配置：{}", path.display()))?;
    let mut hdr = [0u8; PROF_HEADER_BYTES];
    f.read_exact(&mut hdr)?;

    let version = le32(&hdr[0..4]);
    let layers = le32(&hdr[4..8]);
    let experts = le32(&hdr[8..12]);
    let n_ranked = le32(&hdr[12..16]);
    let n_counts = le32(&hdr[16..20]);

    ensure!(
        version == 1,
        "专家配置 {} 版本不受支持（version={version}，期望 1）",
        path.display()
    );
    ensure!(
        layers > 0 && experts > 0,
        "专家配置 {} 架构尺寸无效（{layers}x{experts}）",
        path.display()
    );
    let total = u64::from(layers)
        .checked_mul(u64::from(experts))
        .context("专家配置尺寸溢出")?;
    ensure!(
        u64::from(n_ranked) <= total,
        "专家配置 {} 排名数量越界（n_ranked={n_ranked} > {total}）",
        path.display()
    );
    let expected_bytes = (PROF_HEADER_BYTES as u64)
        .checked_add(u64::from(n_ranked).saturating_mul(4))
        .and_then(|v| v.checked_add(u64::from(n_counts).saturating_mul(4)))
        .context("专家配置预期字节数溢出")?;
    ensure!(
        file_bytes == expected_bytes,
        "专家配置 {} 文件长度不匹配（实际 {file_bytes} 字节，头部声明 {expected_bytes} 字节），文件可能已损坏或截断",
        path.display()
    );
    if let Some(el) = expected_layers {
        ensure!(
            layers == el,
            "专家配置 {} 层数不匹配（配置={layers}，模型={el}）",
            path.display()
        );
    }
    if let Some(ee) = expected_experts {
        ensure!(
            experts == ee,
            "专家配置 {} 专家数不匹配（配置={experts}，模型={ee}）",
            path.display()
        );
    }

    Ok(ExpertProfileHeader {
        version,
        layers,
        experts,
        n_ranked,
        n_counts,
        file_bytes,
    })
}

/// Self-contained expert profile resolution chain.
/// NEVER implicitly depends on `%LOCALAPPDATA%\Basalt`!
///
/// Order:
/// 1. Explicit `configured` path (if provided, validated strictly — fails closed if missing/corrupt)
/// 2. `{exe_dir}/engines/profiles/{stem}.prof`
/// 3. `{exe_dir}/profiles/{stem}.prof`
/// 4. `{exe_dir}/data/profiles/{stem}.prof`
/// 5. `{exe_dir}/../data/profiles/{stem}.prof`
/// 6. `{model_dir}/{stem}.prof`
pub fn resolve_expert_profile(
    configured: Option<&Path>,
    exe_path: &Path,
    model_path: &Path,
    probe: &BasaltHeaderProbe,
) -> Result<Option<ResolvedExpertProfile>> {
    let expected_layers = probe.layers;
    let expected_experts = probe.experts;

    if let Some(explicit) = configured {
        let header = validate_expert_profile(explicit, expected_layers, expected_experts)
            .with_context(|| {
                format!(
                    "显式指定的专家配置不可用：{}；请检查文件完整性或替换为匹配当前模型架构（{}）的 .prof 文件",
                    explicit.display(),
                    probe.profile_stem().unwrap_or_else(|| "未知架构".into())
                )
            })?;
        return Ok(Some(ResolvedExpertProfile {
            path: explicit.to_path_buf(),
            header,
            source_tier: "explicit_config".into(),
        }));
    }

    let Some(stem) = probe.profile_stem() else {
        return Ok(None);
    };
    let filename = format!("{stem}.prof");
    let exe_dir = exe_path.parent().unwrap_or_else(|| Path::new("."));
    let model_dir = model_path.parent().unwrap_or_else(|| Path::new("."));

    let candidates: Vec<(PathBuf, &'static str)> = vec![
        (exe_dir.join("engines").join("profiles").join(&filename), "exe_engines_profiles"),
        (exe_dir.join("profiles").join(&filename), "exe_profiles"),
        (exe_dir.join("data").join("profiles").join(&filename), "exe_data_profiles"),
        (exe_dir.join("..").join("data").join("profiles").join(&filename), "parent_data_profiles"),
        (model_dir.join(&filename), "model_sibling"),
    ];

    let mut checked_paths = Vec::with_capacity(candidates.len());
    let mut corrupt_errors = Vec::new();
    for (cand, tier) in candidates {
        checked_paths.push(cand.display().to_string());
        if cand.is_file() {
            match validate_expert_profile(&cand, expected_layers, expected_experts) {
                Ok(header) => {
                    return Ok(Some(ResolvedExpertProfile {
                        path: cand,
                        header,
                        source_tier: tier.into(),
                    }));
                }
                Err(e) => corrupt_errors.push(format!("{e:#}")),
            }
        }
    }

    if !corrupt_errors.is_empty() {
        bail!(
            "发现专家配置 {filename} 但校验失败：{}。修复方法：重新从发行包复制未损坏的 {filename} 至 {}\\engines\\profiles\\ 或 {}\\profiles\\。",
            corrupt_errors.join("；"),
            exe_dir.display(),
            exe_dir.display()
        );
    }

    if probe.requires_expert_profile() {
        bail!(
            "缺少必需的专家配置 {filename}（模型架构 {stem} 依赖它初始化显存专家热层）。\
已按自包含顺序检查：{}。\
修复方法：将 {filename} 放入 {}\\engines\\profiles\\（或 {}\\profiles\\ / 模型同目录），或在配置中显式传入 profile_path。",
            checked_paths.join("；"),
            exe_dir.display(),
            exe_dir.display()
        );
    }

    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(tag: &str) -> Self {
            let p = std::env::temp_dir().join(format!("maxnova-basalt-meta-{tag}-{}", uuid::Uuid::new_v4()));
            fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn make_header(sections: &[(&str, u64)]) -> Vec<u8> {
        let mut h = vec![0u8; BASALT_HEADER_BYTES];
        h[..8].copy_from_slice(b"BASALTMF");
        h[8..12].copy_from_slice(&2u32.to_le_bytes());
        h[12..16].copy_from_slice(&(sections.len() as u32).to_le_bytes());
        for (i, (name, bytes)) in sections.iter().enumerate() {
            let base = BASALT_FILE_HEAD + i * BASALT_ENTRY_SIZE;
            h[base..base + name.len()].copy_from_slice(name.as_bytes());
            h[base + 64..base + 72].copy_from_slice(&(2u64 * 1024 * 1024 * (i as u64 + 1)).to_le_bytes());
            h[base + 72..base + 80].copy_from_slice(&bytes.to_le_bytes());
            h[base + 112] = 0;
        }
        h
    }

    fn write_prof(path: &Path, version: u32, layers: u32, experts: u32, ranked: u32, counts: u32, truncate: usize) {
        let mut buf = Vec::new();
        buf.extend_from_slice(&version.to_le_bytes());
        buf.extend_from_slice(&layers.to_le_bytes());
        buf.extend_from_slice(&experts.to_le_bytes());
        buf.extend_from_slice(&ranked.to_le_bytes());
        buf.extend_from_slice(&counts.to_le_bytes());
        buf.resize(PROF_HEADER_BYTES + (ranked as usize) * 4 + (counts as usize) * 4, 0u8);
        if truncate > 0 && truncate < buf.len() {
            buf.truncate(buf.len() - truncate);
        }
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut f = File::create(path).unwrap();
        f.write_all(&buf).unwrap();
    }

    #[test]
    fn parses_sections_with_and_without_dflash2() {
        let hdr_no_df = make_header(&[
            ("gguf", 1024),
            ("experts", 2048),
            ("mtp/dense", 512),
            ("vision/mmproj", 4096),
            ("meta", 256),
        ]);
        let (mut probe, _) = parse_basalt_header_bytes(&hdr_no_df).unwrap();
        assert!(!probe.has_dflash2);
        assert!(probe.has_mtp);
        assert!(probe.has_vision);
        assert!(probe.has_experts);

        apply_meta_json(
            &mut probe,
            br#"{"arch":"qwen4exp","gguf_kv":{"general.architecture":"qwen4exp","qwen4exp.block_count":40,"qwen4exp.expert_count":256,"qwen4exp.embedding_length":2048,"qwen4exp.context_length":1048576}}"#,
        );
        assert_eq!(probe.profile_stem().as_deref(), Some("qwen4exp-40x256"));
        assert_eq!(probe.context, Some(1_048_576));
        assert!(probe.requires_expert_profile());

        let hdr_with_df = make_header(&[
            ("gguf", 1024),
            ("experts", 2048),
            ("dflash2", 549_472_768),
            ("mtp/dense", 512),
        ]);
        let (probe2, _) = parse_basalt_header_bytes(&hdr_with_df).unwrap();
        assert!(probe2.has_dflash2);
        assert!(probe2.has_mtp);
        assert!(!probe2.has_vision);
    }

    #[test]
    fn prof_validator_checks_magic_shape_and_truncation() {
        let d = TempDir::new("prof");
        let ok = d.0.join("qwen4exp-40x256.prof");
        write_prof(&ok, 1, 40, 256, 10240, 10240, 0);
        let h = validate_expert_profile(&ok, Some(40), Some(256)).unwrap();
        assert_eq!(h.file_bytes, 81940);
        assert!(validate_expert_profile(&ok, Some(48), Some(256)).is_err());

        let trunc = d.0.join("trunc.prof");
        write_prof(&trunc, 1, 40, 256, 10240, 10240, 4);
        assert!(validate_expert_profile(&trunc, Some(40), Some(256)).is_err());

        let bad_ver = d.0.join("badver.prof");
        write_prof(&bad_ver, 2, 40, 256, 10, 10, 0);
        assert!(validate_expert_profile(&bad_ver, None, None).is_err());
    }

    #[test]
    fn self_contained_profile_chain_priority_and_errors() {
        let d = TempDir::new("chain");
        let exe = d.0.join("app").join("basalt-wire3.exe");
        let model = d.0.join("models").join("m.basalt");
        fs::create_dir_all(exe.parent().unwrap()).unwrap();
        fs::create_dir_all(model.parent().unwrap()).unwrap();

        let probe = BasaltHeaderProbe {
            arch: Some("qwen4exp".into()),
            layers: Some(40),
            experts: Some(256),
            has_experts: true,
            ..Default::default()
        };

        // Missing completely -> structured Chinese error
        let err = resolve_expert_profile(None, &exe, &model, &probe).unwrap_err();
        assert!(err.to_string().contains("qwen4exp-40x256.prof"));
        assert!(err.to_string().contains("缺少必需的专家配置"));

        // Sibling model dir found
        let sib = model.parent().unwrap().join("qwen4exp-40x256.prof");
        write_prof(&sib, 1, 40, 256, 16, 16, 0);
        let r1 = resolve_expert_profile(None, &exe, &model, &probe).unwrap().unwrap();
        assert_eq!(r1.source_tier, "model_sibling");

        // exe_dir/profiles takes priority over model sibling
        let ep = exe.parent().unwrap().join("profiles").join("qwen4exp-40x256.prof");
        write_prof(&ep, 1, 40, 256, 16, 16, 0);
        let r2 = resolve_expert_profile(None, &exe, &model, &probe).unwrap().unwrap();
        assert_eq!(r2.source_tier, "exe_profiles");

        // exe_dir/engines/profiles takes highest implicit priority
        let eep = exe.parent().unwrap().join("engines").join("profiles").join("qwen4exp-40x256.prof");
        write_prof(&eep, 1, 40, 256, 16, 16, 0);
        let r3 = resolve_expert_profile(None, &exe, &model, &probe).unwrap().unwrap();
        assert_eq!(r3.source_tier, "exe_engines_profiles");

        // Explicit corrupt path fails closed
        let bad = d.0.join("bad.prof");
        write_prof(&bad, 1, 40, 256, 16, 16, 8);
        assert!(resolve_expert_profile(Some(&bad), &exe, &model, &probe).is_err());
    }
}
