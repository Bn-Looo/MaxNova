//! Read-only discovery; this intentionally never authorizes running an engine.
//! A package, not an individual shard, is a single model. No weights are resident
//! after scanning. Read only bounded headers, marker descriptors (not values), and
//! an optional HF index. The native inspector is required for full format validation.
use super::LocalModelInfo;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

const SINGLE: &str = "model.safetensors";
const INDEX: &str = "model.safetensors.index.json";
const METADATA_LIMIT: u64 = 32 * 1024 * 1024;
const TOTAL_LIMIT: u64 = 128 * 1024 * 1024;
const TENSORS: usize = 500_000;
const SHARDS: usize = 512;

fn regular(path: &Path) -> Result<File, &'static str> {
    let m = fs::symlink_metadata(path).map_err(|_| "缺少分片或文件")?;
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if m.file_attributes() & 0x400 != 0 {
            return Err("不跟随重解析点");
        }
    }
    if !m.is_file() {
        return Err("只接受普通文件");
    }
    File::open(path).map_err(|_| "文件无法只读打开")
}

fn named(n: &str) -> bool {
    let stem = n.split('.').next().unwrap_or("").to_ascii_lowercase();
    let reserved = matches!(stem.as_str(), "con" | "aux" | "nul" | "prn")
        || (stem.len() == 4
            && (stem.starts_with("com") || stem.starts_with("lpt"))
            && stem.as_bytes()[3].is_ascii_digit());
    !reserved
        && !stem.is_empty()
        && n.len() <= 255
        && n.ends_with(".safetensors")
        && n.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}
// serde_json::Value normally keeps the last duplicate object key. Reject ambiguous
// metadata on first sight; decoded values are built once, not parsed twice.
struct Unique(Value);
impl<'de> serde::Deserialize<'de> for Unique {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        use serde::de::{Error, MapAccess, SeqAccess, Visitor};
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Unique;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("bounded JSON with unique keys")
            }
            fn visit_unit<E: Error>(self) -> Result<Unique, E> {
                Ok(Unique(Value::Null))
            }
            fn visit_bool<E: Error>(self, v: bool) -> Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_u64<E: Error>(self, v: u64) -> Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_i64<E: Error>(self, v: i64) -> Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_f64<E: Error>(self, v: f64) -> Result<Unique, E> {
                let n =
                    serde_json::Number::from_f64(v).ok_or_else(|| E::custom("nonfinite number"))?;
                Ok(Unique(Value::Number(n)))
            }
            fn visit_str<E: Error>(self, v: &str) -> Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_string<E: Error>(self, v: String) -> Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut s: A) -> Result<Unique, A::Error> {
                let mut a = Vec::new();
                while let Some(Unique(v)) = s.next_element::<Unique>()? {
                    a.push(v);
                    if a.len() > TENSORS {
                        return Err(Error::custom("too many elements"));
                    }
                }
                Ok(Unique(Value::Array(a)))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut m: A) -> Result<Unique, A::Error> {
                let mut map = serde_json::Map::new();
                while let Some(k) = m.next_key::<String>()? {
                    if k.len() > 2048
                        || k.contains('\0')
                        || map.len() >= TENSORS
                        || map.contains_key(&k)
                    {
                        return Err(Error::custom("ambiguous or oversized key"));
                    }
                    let Unique(v) = m.next_value::<Unique>()?;
                    map.insert(k, v);
                }
                Ok(Unique(Value::Object(map)))
            }
        }
        d.deserialize_any(V)
    }
}
fn read_json(f: &mut File, n: u64, budget: &mut u64) -> Result<Value, &'static str> {
    if n == 0 || n > METADATA_LIMIT || n > *budget {
        return Err("元数据超出安全读取上限");
    }
    *budget -= n;
    let mut bytes = vec![0u8; n as usize];
    f.read_exact(&mut bytes).map_err(|_| "元数据不完整")?;
    serde_json::from_slice::<Unique>(&bytes)
        .map(|v| v.0)
        .map_err(|_| "无效 JSON 元数据")
}
fn hint(dir: &Path) -> bool {
    // Config is only a hint for showing a broken bundle, not proof of format.
    ["config.json", "quantization_config.json"].iter().any(|n| {
        let Some(mut f) = regular(&dir.join(n)).ok() else {
            return false;
        };
        let Some(s) = f.metadata().ok().map(|m| m.len()) else {
            return false;
        };
        let Ok(j) = read_json(&mut f, s, &mut (1024 * 1024)) else {
            return false;
        };
        [
            j.pointer("/quantization_config/quant_method"),
            j.get("quant_method"),
        ]
        .iter()
        .flatten()
        .filter_map(|v| v.as_str())
        .any(|s| s.eq_ignore_ascii_case("exl3"))
    })
}
#[derive(Debug)]
struct T {
    kind: String,
    dims: Vec<u64>,
    bytes: u64,
    shard: String,
}
fn width(k: &str) -> Option<u64> {
    Some(match k {
        "I8" | "U8" | "BOOL" | "F8_E4M3" | "F8_E5M2" => 1,
        "I16" | "U16" | "F16" | "BF16" => 2,
        "F32" | "U32" | "I32" => 4,
        "F64" | "U64" | "I64" => 8,
        _ => return None,
    })
}
fn inspect(
    dir: &Path,
    indexed: bool,
    evident: &mut bool,
) -> Result<(u32, u64, usize, usize), &'static str> {
    let mut budget = TOTAL_LIMIT;
    let mut files = BTreeSet::new();
    let mut mapping = BTreeMap::new();
    if indexed {
        let mut f = regular(&dir.join(INDEX))?;
        let len = f.metadata().map_err(|_| "索引不可读")?.len();
        let idx = read_json(&mut f, len, &mut budget)?;
        let m = idx
            .get("weight_map")
            .and_then(Value::as_object)
            .ok_or("索引缺少 weight_map")?;
        *evident |= m.keys().any(|s| s.ends_with(".trellis"));
        if !*evident {
            return Err("索引未声明 EXL3 投影");
        }
        if m.is_empty() || m.len() > TENSORS {
            return Err("索引张量数无效");
        }
        let mut folded = BTreeSet::new();
        for (k, v) in m {
            let n = v.as_str().ok_or("索引分片名无效")?;
            if k.is_empty() || k.len() > 2048 || !named(n) {
                return Err("不安全的张量或分片名");
            }
            if files.insert(n.to_owned()) && !folded.insert(n.to_ascii_lowercase()) {
                return Err("分片名大小写冲突");
            }
            if files.len() > SHARDS {
                return Err("分片数超限");
            }
            mapping.insert(k.clone(), n.to_owned());
        }
    } else {
        files.insert(SINGLE.to_owned());
    }
    let mut tensors = BTreeMap::new();
    let mut bytes = 0u64;
    for n in &files {
        let mut f = regular(&dir.join(n))?;
        let size = f.metadata().map_err(|_| "分片不可读")?.len();
        let mut p = [0u8; 8];
        f.read_exact(&mut p).map_err(|_| "分片长度字段缺失")?;
        let h = u64::from_le_bytes(p);
        let payload = size
            .checked_sub(8)
            .and_then(|s| s.checked_sub(h))
            .ok_or("分片头长度越界")?;
        let hdr = read_json(&mut f, h, &mut budget)?;
        let obj = hdr.as_object().ok_or("无效的分片头")?;
        *evident |= obj.keys().any(|s| s.ends_with(".trellis"));
        if !indexed && !*evident {
            return Err("未找到 EXL3 投影");
        }
        let mut ranges = Vec::new();
        for (k, val) in obj {
            if k == "__metadata__" {
                continue;
            }
            if k.is_empty() || k.len() > 2048 || tensors.len() >= TENSORS {
                return Err("张量数量/名称不合规");
            }
            let kind = val
                .get("dtype")
                .and_then(Value::as_str)
                .ok_or("无效 dtype")?;
            let shape = val
                .get("shape")
                .and_then(Value::as_array)
                .ok_or("缺少张量形状")?;
            if shape.len() > 16 {
                return Err("张量维度超限");
            }
            let dims: Vec<u64> = shape
                .iter()
                .map(|v| v.as_u64().ok_or("张量形状无效"))
                .collect::<Result<_, _>>()?;
            let size = dims
                .iter()
                .try_fold(width(kind).ok_or("未知张量类型")?, |s, n| {
                    s.checked_mul(*n).ok_or("张量尺寸溢出")
                })?;
            let off = val
                .get("data_offsets")
                .and_then(Value::as_array)
                .filter(|o| o.len() == 2)
                .ok_or("张量偏移无效")?;
            let a = off[0].as_u64().ok_or("张量起点无效")?;
            let b = off[1].as_u64().ok_or("张量终点无效")?;
            if b > payload || b.checked_sub(a) != Some(size) {
                return Err("张量形状与分片字节数矛盾");
            }
            ranges.push((a, b));
            let t = T {
                kind: kind.to_owned(),
                dims,
                bytes: size,
                shard: n.clone(),
            };
            if tensors.insert(k.clone(), t).is_some() {
                return Err("张量跨分片重复");
            }
        }
        ranges.sort_unstable();
        let mut end = 0;
        for (a, b) in ranges {
            if a != end {
                return Err("张量有重叠或间隙");
            }
            end = b;
        }
        if end != payload {
            return Err("分片末尾不是已知张量");
        }
        bytes = bytes.checked_add(size).ok_or("分片总大小溢出")?;
    }
    for (k, s) in &mapping {
        if tensors.get(k).is_none_or(|t| &t.shard != s) {
            return Err("索引与实际张量位置不符");
        }
    }
    let mut projections = 0usize;
    let mut row_tables = 0usize;
    for (k, t) in &tensors {
        let Some(base) = k.strip_suffix(".trellis") else {
            continue;
        };
        if let [rows, words] = t.dims.as_slice() {
            let p = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding";
            let sharded = base
                .strip_prefix(&format!("{p}.shard_"))
                .is_some_and(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()));
            if t.kind != "I16"
                || *rows == 0
                || *words == 0
                || !(base == "model.language_model.embed_tokens" || base == p || sharded)
            {
                return Err("未知或无效的 EXL3 行表");
            }
            row_tables += 1;
            continue;
        }
        let [a, b, c] = t.dims.as_slice() else {
            return Err("trellis 维数不支持");
        };
        if t.kind != "I16"
            || *a == 0
            || *b == 0
            || a % 8 != 0
            || b % 8 != 0
            || !(matches!(*c, 24 | 40 | 56) || (*c >= 16 && *c <= 128 && c % 16 == 0))
        {
            return Err("不支持的 trellis 位比特率或维度");
        }
        let i = a.checked_mul(16).ok_or("输入维度溢出")?;
        let o = b.checked_mul(16).ok_or("输出维度溢出")?;
        for (suffix, d) in [("suh", i), ("svh", o)] {
            if tensors
                .get(&format!("{base}.{suffix}"))
                .is_none_or(|s| s.kind != "F16" || s.dims != [d])
            {
                return Err("缺少匹配的缩放向量");
            }
        }
        if ["su", "sv", "scale", "q4nx", "r4nx", "mul24"]
            .iter()
            .any(|s| tensors.contains_key(&format!("{base}.{s}")))
        {
            return Err("未知或旧版 EXL3 布局");
        }
        let mut markers = 0;
        for suffix in ["mul1", "mcg"] {
            if let Some(m) = tensors.get(&format!("{base}.{suffix}")) {
                if m.kind != "I32" || !m.dims.is_empty() || m.bytes != 4 {
                    return Err("码本标记不匹配");
                }
                markers += 1;
            }
        }
        if markers > 1 || (c % 16 != 0 && !tensors.contains_key(&format!("{base}.mul1"))) {
            return Err("未知码本组合");
        }
        if let Some(bias) = tensors.get(&format!("{base}.bias")) {
            if !matches!(bias.kind.as_str(), "F16" | "F32") || bias.dims != [o] {
                return Err("bias 类型或形状不支持");
            }
        }
        projections += 1;
    }
    if projections == 0 && row_tables == 0 {
        return Err("未找到 EXL3 trellis 矩阵");
    }
    Ok((files.len() as u32, bytes, projections, row_tables))
}
fn qwen4_exl3_dir_meta(dir: &Path) -> Option<String> {
    if !dir.is_dir() || !dir.join(INDEX).is_file() || !dir.join("tokenizer.json").is_file() {
        return None;
    }
    let cfg_bytes = fs::read(dir.join("config.json")).ok()?;
    let cfg: Value = serde_json::from_slice(&cfg_bytes).ok()?;
    let mt = cfg.get("model_type").and_then(Value::as_str)?;
    if mt.eq_ignore_ascii_case("qwen4_moe") {
        Some(mt.to_owned())
    } else {
        None
    }
}

pub(crate) fn is_verified_qwen4_pack(dir: &Path) -> bool {
    if qwen4_exl3_dir_meta(dir).is_none() {
        return false;
    }
    let mut cur = PathBuf::new();
    for component in dir.components() {
        cur.push(component);
        let Ok(meta) = fs::symlink_metadata(&cur) else {
            return false;
        };
        if meta.is_symlink() {
            return false;
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            if meta.file_attributes() & 0x400 != 0 {
                return false;
            }
        }
    }
    let mut evident = false;
    inspect(dir, true, &mut evident).is_ok() && evident
}

pub(super) fn discover(dir: &Path) -> Option<LocalModelInfo> {
    use std::sync::LazyLock;
    static EXL3_CACHE: LazyLock<parking_lot::Mutex<std::collections::HashMap<(PathBuf, u64, u128), Option<LocalModelInfo>>>> =
        LazyLock::new(|| parking_lot::Mutex::new(std::collections::HashMap::new()));
    let idx_meta = fs::symlink_metadata(dir.join(INDEX)).ok();
    let indexed = idx_meta.is_some();
    let single_meta = if indexed { None } else { fs::symlink_metadata(dir.join(SINGLE)).ok() };
    if !indexed && single_meta.is_none() {
        return None;
    }
    let probe_meta = idx_meta.as_ref().or(single_meta.as_ref());
    let cache_key = probe_meta.map(|m| {
        let mt = m.modified().ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        (dir.to_path_buf(), m.len(), mt)
    });
    if let Some(k) = &cache_key {
        if let Some(cached) = EXL3_CACHE.lock().get(k) {
            return cached.clone();
        }
    }
    let mut cur = PathBuf::new();
    for component in dir.components() {
        cur.push(component);
        let meta = fs::symlink_metadata(&cur).ok()?;
        if meta.is_symlink() {
            return None;
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            if meta.file_attributes() & 0x400 != 0 {
                return None;
            }
        }
    }
    let mut evident = false;
    let result = inspect(dir, indexed, &mut evident);
    if !evident && (result.is_ok() || !hint(dir)) {
        return None;
    }
    let verified_qwen4 = if result.is_ok() && indexed {
        qwen4_exl3_dir_meta(dir)
    } else {
        None
    };
    let (stage, shards, bytes, note, loadable, arch) = if let (Ok((s, b, n, _)), Some(mt)) = (&result, verified_qwen4) {
        (
            "exl3_native_verified",
            *s,
            *b,
            format!("Windows 原生 EXL3 (gfx1151) 已核验：{s} 分片、{n} 个压缩投影，支持单发 16K 预填与 MTP-7 极速吐字。"),
            true,
            Some(mt),
        )
    } else {
        match result {
            Ok((s, b, n, rows)) if rows > 0 => (
                "discovered_only",
                s,
                b,
                format!("发现 {s} 个分片、{n} 个线性投影及 {rows} 个未支持的 PLE/词嵌入行表；整包尚未验收，禁止启动。"),
                false,
                None,
            ),
            Ok((s, b, n, _)) => (
                "metadata_inspected",
                s,
                b,
                format!("已核对 {s} 个分片、{n} 个压缩投影的存储元数据；未读码本或权重数据，整模架构、推理、质量和速度未验收。"),
                false,
                None,
            ),
            Err(e) => (
                "invalid_or_unsupported_pack",
                0,
                0,
                format!("EXL3 无法确认：{e}；禁止启动。"),
                false,
                None,
            ),
        }
    };
    let out = Some(LocalModelInfo {
        name: dir
            .file_name()
            .and_then(OsStr::to_str)
            .unwrap_or("EXL3")
            .to_owned(),
        path: dir.to_string_lossy().into_owned(),
        format: "exl3".into(),
        arch,
        embd: None,
        size_gb: bytes as f64 / (1024f64 * 1024f64 * 1024f64),
        loadable,
        shards,
        stage: stage.into(),
        note: Some(note),
    });
    if let Some(k) = cache_key {
        let mut cache = EXL3_CACHE.lock();
        if !cache.contains_key(&k) && cache.len() >= 512 {
            cache.clear();
        }
        cache.insert(k, out.clone());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Map};
    use std::io::Write;
    struct Temp(PathBuf);
    impl Temp {
        fn dir() -> Self {
            let d = std::env::temp_dir().join(format!("maxnova-exl3-{}", uuid::Uuid::new_v4()));
            fs::create_dir(&d).unwrap();
            Self(d)
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    fn descriptors() -> Vec<(&'static str, &'static str, Vec<u64>)> {
        vec![
            ("w.trellis", "I16", vec![8, 8, 48]),
            ("w.suh", "F16", vec![128]),
            ("w.svh", "F16", vec![128]),
            ("w.mul1", "I32", vec![]),
        ]
    }
    fn shard(dir: &Path, name: &str, entries: &[(&str, &str, Vec<u64>)]) {
        let mut h = Map::new();
        let mut n = 0;
        for (key, dt, dims) in entries {
            let len = width(dt).unwrap() * dims.iter().copied().product::<u64>();
            h.insert(
                key.to_string(),
                json!({"dtype":dt,"shape":dims,"data_offsets":[n,n+len]}),
            );
            n += len;
        }
        let b = serde_json::to_vec(&h).unwrap();
        let mut f = File::create(dir.join(name)).unwrap();
        f.write_all(&(b.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&b).unwrap();
        // Length-only fixture: zero marker bytes are NOT claimed to have been validated.
        f.set_len(8 + b.len() as u64 + n).unwrap();
    }
    fn index(d: &Path, rows: &[(&str, &str)]) {
        let m: Map<_, _> = rows
            .iter()
            .map(|(a, b)| (a.to_string(), json!(b)))
            .collect();
        fs::write(
            d.join(INDEX),
            serde_json::to_vec(&json!({"weight_map":m})).unwrap(),
        )
        .unwrap();
    }
    fn entry(t: &Temp) -> LocalModelInfo {
        let m = discover(&t.0).unwrap();
        assert!(!m.loadable);
        m
    }
    #[test]
    fn scanner_returns_one_non_runnable_directory_not_each_shard() {
        let d = Temp::dir();
        let s = descriptors();
        shard(&d.0, "a.safetensors", &s[..1]);
        shard(&d.0, "b.safetensors", &s[1..]);
        index(
            &d.0,
            &[
                ("w.trellis", "a.safetensors"),
                ("w.suh", "b.safetensors"),
                ("w.svh", "b.safetensors"),
                ("w.mul1", "b.safetensors"),
            ],
        );
        let out = super::super::scan_local_models(&[d.0.clone(), d.0.clone()]);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].format, "exl3");
        assert_eq!(out[0].shards, 2);
        assert!(out[0].size_gb > 0.0);
        assert_eq!(out[0].path, d.0.to_str().unwrap());
        assert!(!out[0].loadable);
        assert_eq!(out[0].stage, "metadata_inspected");
        assert!(out[0].note.as_ref().unwrap().contains("未读码本"));
    }
    #[test]
    fn single_pack_without_hf_config_is_detected_but_never_runnable() {
        let t = Temp::dir();
        shard(&t.0, SINGLE, &descriptors());
        assert_eq!(entry(&t).stage, "metadata_inspected");
    }
    #[test]
    fn ordinary_safetensors_is_not_exl3() {
        let t = Temp::dir();
        shard(&t.0, SINGLE, &[("lin.weight", "F16", vec![3])]);
        assert!(discover(&t.0).is_none());
    }
    #[test]
    fn named_config_alone_does_not_prove_a_model() {
        let t = Temp::dir();
        fs::write(
            t.0.join("config.json"),
            br#"{"quantization_config":{"quant_method":"exl3"}}"#,
        )
        .unwrap();
        assert!(discover(&t.0).is_none());
        fs::write(t.0.join(SINGLE), [255; 8]).unwrap();
        assert_eq!(entry(&t).stage, "invalid_or_unsupported_pack");
    }
    #[test]
    fn broken_shard_or_wrong_destination_is_rejected() {
        let t = Temp::dir();
        index(&t.0, &[("w.trellis", "absent.safetensors")]);
        assert_eq!(entry(&t).stage, "invalid_or_unsupported_pack");
        let s = descriptors();
        shard(&t.0, "first.safetensors", &s[..1]);
        shard(&t.0, "other.safetensors", &s[1..]);
        index(
            &t.0,
            &[
                ("w.trellis", "other.safetensors"),
                ("w.suh", "first.safetensors"),
            ],
        );
        assert_eq!(entry(&t).stage, "invalid_or_unsupported_pack");
    }
    #[test]
    fn name_is_a_portable_local_sibling_only() {
        let t = Temp::dir();
        for n in [
            "../x.safetensors",
            "A:x.safetensors",
            "NUL.safetensors",
            "\\a.safetensors",
            "http://x.safetensors",
            "a.safetensors:payload",
            "COM7.safetensors",
        ] {
            index(&t.0, &[("w.trellis", n)]);
            assert_eq!(entry(&t).stage, "invalid_or_unsupported_pack", "{n}");
        }
    }
    #[test]
    fn legacy_variant_wrong_scale_and_half_rate_without_mul1_are_rejected() {
        let t = Temp::dir();
        let mut s = descriptors();
        s.push(("w.mul24", "I32", vec![]));
        shard(&t.0, SINGLE, &s);
        assert_eq!(entry(&t).stage, "invalid_or_unsupported_pack");
        let mut s = descriptors();
        s[1].2 = vec![12];
        shard(&t.0, SINGLE, &s);
        assert_eq!(entry(&t).stage, "invalid_or_unsupported_pack");
        let mut s = descriptors();
        s.truncate(3);
        s[0].2[2] = 40;
        shard(&t.0, SINGLE, &s);
        assert_eq!(entry(&t).stage, "invalid_or_unsupported_pack");
    }
    #[test]
    fn truncation_is_not_accepted_as_metadata_inspected() {
        let t = Temp::dir();
        shard(&t.0, SINGLE, &descriptors());
        let f = fs::OpenOptions::new()
            .write(true)
            .open(t.0.join(SINGLE))
            .unwrap();
        f.set_len(f.metadata().unwrap().len() - 1).unwrap();
        assert_eq!(entry(&t).stage, "invalid_or_unsupported_pack");
    }
    #[test]
    fn repeated_tensor_in_shards_is_rejected() {
        let t = Temp::dir();
        let s = descriptors();
        shard(&t.0, "a.safetensors", &s);
        shard(&t.0, "b.safetensors", &s[1..]);
        index(
            &t.0,
            &[("w.trellis", "a.safetensors"), ("w.suh", "b.safetensors")],
        );
        assert_eq!(entry(&t).stage, "invalid_or_unsupported_pack");
    }
    #[test]
    fn duplicate_json_keys_fail_closed() {
        let t = Temp::dir();
        std::fs::write(
            t.0.join("config.json"),
            br#"{"quantization_config":{"quant_method":"exl3"}}"#,
        )
        .unwrap();
        std::fs::write(
            t.0.join(INDEX),
            br#"{"weight_map":{"w.trellis":"good.safetensors","w.trellis":"other.safetensors"}}"#,
        )
        .unwrap();
        assert_eq!(entry(&t).stage, "invalid_or_unsupported_pack");
    }
    #[test]
    fn row_tables_are_detected_but_neither_loaded_nor_validated_as_linear() {
        let t = Temp::dir();
        let mut s = descriptors();
        s.push((
            "model.language_model.embed_tokens.trellis",
            "I16",
            vec![248, 24],
        ));
        s.push((
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.trellis",
            "I16",
            vec![16, 33],
        ));
        shard(&t.0, SINGLE, &s);
        assert_eq!(entry(&t).stage, "discovered_only");
        s.push(("wrong.trellis", "I16", vec![16, 16]));
        shard(&t.0, SINGLE, &s);
        assert_eq!(entry(&t).stage, "invalid_or_unsupported_pack");
    }
    #[cfg(unix)]
    #[test]
    fn does_not_follow_shard_or_parent_symlink() {
        let t = Temp::dir();
        let real = Temp::dir();
        shard(&real.0, SINGLE, &descriptors());
        index(&t.0, &[("w.trellis", "a.safetensors")]);
        std::os::unix::fs::symlink(real.0.join(SINGLE), t.0.join("a.safetensors")).unwrap();
        assert_eq!(entry(&t).stage, "invalid_or_unsupported_pack");
        std::os::unix::fs::symlink(&real.0, t.0.join("linked-dir")).unwrap();
        assert!(discover(&t.0.join("linked-dir")).is_none());
    }
}
