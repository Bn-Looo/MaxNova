//! Seven official family metadata adapters. Discovery is NOT a runtime adapter,
//! model provenance, loaded weights, quality acceptance or hardware qualification.
//! Never evaluates chat templates, loads remote code, opens model-supplied paths,
//! reads tensor payloads or turns discovery into a launch authorization.
use crate::models::LocalModelInfo;
use anyhow::{ensure, Context, Result};
use serde::{
    de::{self, DeserializeSeed, MapAccess, SeqAccess, Visitor},
    Serialize,
};
use serde_json::Value;
use std::{
    cell::Cell,
    collections::{BTreeMap, BTreeSet},
    fmt,
    fs::{self, File, OpenOptions},
    io::Read,
    path::Path,
};

const MAX_JSON: u64 = 16 * 1024 * 1024;
const MAX_CONFIG: u64 = 1024 * 1024;
const MAX_TOTAL: u64 = 64 * 1024 * 1024;
const MAX_NODES: usize = 2_000_000;
const MAX_TENSORS: usize = 300_000;
const MAX_SHARDS: usize = 512;
const MAX_TOKENIZER: u64 = 128 * 1024 * 1024;

#[derive(Debug, Clone, Copy, Serialize)]
pub struct AdapterDescriptor {
    pub family_id: &'static str,
    pub official_repo: &'static str,
    pub revision: &'static str,
    pub model_type: Option<&'static str>,
    pub architectures: &'static [&'static str],
    pub config_layout: &'static str,
    pub tokenizer_layout: &'static str,
    pub published_quantization: &'static str,
    pub pending: &'static [&'static str],
    pub stage: &'static str,
    pub loadable: bool,
}

macro_rules! descriptor {
    ($id:expr,$repo:expr,$sha:expr,$type:expr,$arch:expr,$layout:expr,$token:expr,$quant:expr,$pending:expr) => {
        AdapterDescriptor {
            family_id: $id,
            official_repo: $repo,
            revision: $sha,
            model_type: $type,
            architectures: $arch,
            config_layout: $layout,
            tokenizer_layout: $token,
            published_quantization: $quant,
            pending: $pending,
            stage: "discovered_only",
            loadable: false,
        }
    };
}
pub const DESCRIPTORS: &[AdapterDescriptor] = &[
    descriptor!(
        "deepseek_v41",
        "deepseek-ai/DeepSeek-V4.1-Flash",
        "314113f8a7dadb388215396ba5fbee2c610a04d6",
        Some("deepseek_v41"),
        &["DeepseekV41ForCausalLM"],
        "transformers",
        "hf",
        "fp8",
        &[
            "hybrid attention",
            "Engram",
            "DSpark",
            "vision",
            "FP8 operators"
        ]
    ),
    descriptor!(
        "glm53",
        "zai-org/GLM-5.3",
        "ba32f8c19c8738e2c57c71798c601d477a7bf844",
        Some("glm_moe_dsa"),
        &["GlmMoeDsaForCausalLM"],
        "transformers",
        "hf",
        "fp8",
        &[
            "DSA MoE",
            "FP8",
            "GLM tokenizer/tool protocol",
            "speculative parity"
        ]
    ),
    descriptor!(
        "mistral_nano_preview",
        "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        "001e8a39c5a0559a4da5683056bcc5547f0a2a18",
        None,
        &[],
        "native_params",
        "tekken",
        "MXFP4 routed experts + FP8",
        &[
            "Megatron native params/packing",
            "GDP/DSA/latent MoE",
            "wide residual",
            "vision",
            "Tekken",
            "3-token MTP"
        ]
    ),
    descriptor!(
        "qwen38",
        "Qwen/Qwen3.8-27B",
        "37561816e66b5b9153b1b64c10968c18c1e6f4a0",
        Some("qwen3_5"),
        &["Qwen3_5ForConditionalGeneration"],
        "transformers",
        "hf",
        "publisher safetensors (not Qwen4 GGUF)",
        &[
            "Qwen3.5 text/vision",
            "tokenizer",
            "independent attention/cache parity"
        ]
    ),
    descriptor!(
        "inkling2",
        "thinkingmachines/Inkling-2-Small",
        "885d78bfca61a7e9a498e33cfa7ad35850533b8c",
        Some("inkling2"),
        &["Inkling2ForConditionalGeneration"],
        "transformers",
        "hf",
        "ModelOpt NVFP4",
        &[
            "Inkling2 MoE",
            "NVFP4 scales",
            "vision",
            "tokenizer/cache paths"
        ]
    ),
    descriptor!(
        "muse_glimmer",
        "meta-models/Muse-Glimmer-30B",
        "1b461a261934254dc8f8a1cdce71687c72498b50",
        Some("muse_glimmer"),
        &["MuseGlimmerForConditionalGeneration"],
        "transformers",
        "hf",
        "BF16",
        &[
            "Muse text/vision",
            "five-layer DFlash target mapping",
            "tokenizer",
            "KV parity"
        ]
    ),
    descriptor!(
        "hy41_flash",
        "tencent/Hy4.1-flash",
        "e08355106a4203e212bc512c809912a28d2509ff",
        Some("hy_v4_flash"),
        &["HYV4FlashForConditionalGeneration"],
        "transformers",
        "hf",
        "publisher safetensors",
        &[
            "sparse attention",
            "vision",
            "DFLY",
            "HY tokenizer/tool protocol"
        ]
    ),
];

#[derive(Debug, Clone, Default, Serialize)]
pub struct DeclaredModel {
    pub config_layout: String,
    pub model_type: Option<String>,
    pub architectures: Vec<String>,
    pub hidden_size: Option<u32>,
    pub context: Option<u32>,
    pub vocab_size: Option<u32>,
    pub layers: Option<u32>,
    pub quantization: Option<String>,
    pub vision_declared: bool,
    pub native_mistral_shape: bool,
    pub tokenizer_class: Option<String>,
    pub tokenizer_asset: Option<String>,
    pub tokenizer_metadata: Option<String>,
    pub chat_template: Option<String>,
}
/// Extensible CPU-only registration boundary. Implementations match declared
/// metadata; they cannot execute a repo-supplied entrypoint or grant loadability.
/// Future native adapters must independently qualify actual hashes, device,
/// tokenizer, tensor layouts, kernels, quality and deployment licenses.
pub trait ModelFamilyAdapter {
    fn descriptor(&self) -> &AdapterDescriptor;
    fn matches_metadata(&self, model: &DeclaredModel) -> bool;
}
impl ModelFamilyAdapter for AdapterDescriptor {
    fn descriptor(&self) -> &AdapterDescriptor {
        self
    }
    fn matches_metadata(&self, m: &DeclaredModel) -> bool {
        if self.config_layout != m.config_layout {
            return false;
        }
        match self.model_type {
            Some(t) => {
                m.model_type.as_deref() == Some(t)
                    && !m.architectures.is_empty()
                    && m.architectures
                        .iter()
                        .all(|a| self.architectures.contains(&a.as_str()))
            }
            None => m.native_mistral_shape,
        }
    }
}
pub fn descriptors() -> &'static [AdapterDescriptor] {
    DESCRIPTORS
}

#[derive(Debug, Clone, Serialize)]
pub struct InspectedBundle {
    pub declaration: DeclaredModel,
    /// Architecture-compatible metadata candidate; NOT publisher or revision proof.
    pub family_candidate: Option<String>,
    pub shards: u32,
    pub file_bytes: u64,
    pub tensor_count: usize,
    pub tensor_dtypes: BTreeSet<String>,
    pub metadata_bytes: u64,
    pub tokenizer_ready_for_review: bool,
    pub warnings: Vec<String>,
    pub stage: &'static str,
    pub loadable: bool,
}
fn plain(path: &Path) -> Result<File> {
    let pre = fs::symlink_metadata(path)?;
    ensure!(pre.is_file(), "不是普通文件");
    #[cfg(windows)]
    {
        use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
        ensure!(pre.file_attributes() & 0x400 == 0, "拒绝重解析点");
        // Do not follow a symlink substituted between metadata lookup and open.
        let f = OpenOptions::new()
            .read(true)
            .custom_flags(0x00200000)
            .open(path)?;
        let m = f.metadata()?;
        ensure!(
            m.is_file() && m.file_attributes() & 0x400 == 0,
            "打开对象不是普通文件"
        );
        return Ok(f);
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
        // O_NOFOLLOW | O_NONBLOCK, so swapped FIFO or link cannot block/follow open.
        let f = OpenOptions::new()
            .read(true)
            .custom_flags(0x20000 | 0x800)
            .open(path)?;
        let m = f.metadata()?;
        ensure!(
            m.is_file() && (pre.dev(), pre.ino()) == (m.dev(), m.ino()),
            "打开对象变化"
        );
        return Ok(f);
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let f = OpenOptions::new().read(true).open(path)?;
        ensure!(f.metadata()?.is_file(), "打开对象不是普通文件");
        Ok(f)
    }
}
fn exists(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok()
}
// Each read has a byte + shared per-bundle AST-node limit, and the serde_json
// parser keeps its default recursion bound. Reject duplicate JSON keys even
// when escaped forms decode to the same string.
struct Seed<'a>(&'a Cell<usize>);
impl<'de, 'a> DeserializeSeed<'de> for Seed<'a> {
    type Value = Value;
    fn deserialize<D: de::Deserializer<'de>>(self, d: D) -> std::result::Result<Value, D::Error> {
        let n = self.0.get();
        if n == 0 {
            return Err(de::Error::custom("metadata node limit"));
        }
        self.0.set(n - 1);
        d.deserialize_any(JsonVisitor(self.0))
    }
}
struct JsonVisitor<'a>(&'a Cell<usize>);
impl<'de, 'a> Visitor<'de> for JsonVisitor<'a> {
    type Value = Value;
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("bounded unique-key JSON")
    }
    fn visit_unit<E: de::Error>(self) -> std::result::Result<Value, E> {
        Ok(Value::Null)
    }
    fn visit_bool<E: de::Error>(self, n: bool) -> std::result::Result<Value, E> {
        Ok(n.into())
    }
    fn visit_i64<E: de::Error>(self, n: i64) -> std::result::Result<Value, E> {
        Ok(n.into())
    }
    fn visit_u64<E: de::Error>(self, n: u64) -> std::result::Result<Value, E> {
        Ok(n.into())
    }
    fn visit_f64<E: de::Error>(self, n: f64) -> std::result::Result<Value, E> {
        Ok(serde_json::Number::from_f64(n)
            .ok_or_else(|| E::custom("nonfinite"))?
            .into())
    }
    fn visit_str<E: de::Error>(self, s: &str) -> std::result::Result<Value, E> {
        Ok(s.into())
    }
    fn visit_string<E: de::Error>(self, s: String) -> std::result::Result<Value, E> {
        Ok(s.into())
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut a: A) -> std::result::Result<Value, A::Error> {
        let mut out = vec![];
        while let Some(v) = a.next_element_seed(Seed(self.0))? {
            out.push(v);
        }
        Ok(out.into())
    }
    fn visit_map<A: MapAccess<'de>>(self, mut a: A) -> std::result::Result<Value, A::Error> {
        let mut out = serde_json::Map::new();
        while let Some(k) = a.next_key::<String>()? {
            if k.len() > 4096 || k.contains('\0') || out.contains_key(&k) {
                return Err(de::Error::custom("ambiguous key"));
            }
            out.insert(k, a.next_value_seed(Seed(self.0))?);
        }
        Ok(out.into())
    }
}
struct Budget {
    left: u64,
    nodes: Cell<usize>,
}
impl Budget {
    fn new() -> Self {
        Self {
            left: MAX_TOTAL,
            nodes: Cell::new(MAX_NODES),
        }
    }
    fn bytes(&mut self, f: &mut File, n: u64, limit: u64) -> Result<Vec<u8>> {
        ensure!(n > 0 && n <= limit && n <= self.left, "元数据读取超出上限");
        self.left -= n;
        let mut b = vec![0; n as usize];
        f.read_exact(&mut b)?;
        Ok(b)
    }
    fn json(&mut self, f: &mut File, n: u64, limit: u64) -> Result<Value> {
        let b = self.bytes(f, n, limit)?;
        let mut d = serde_json::Deserializer::from_slice(&b);
        let j = Seed(&self.nodes).deserialize(&mut d)?;
        d.end()?;
        ensure!(j.is_object(), "非 JSON 对象");
        Ok(j)
    }
    fn file(&mut self, path: &Path, limit: u64) -> Result<Value> {
        let mut f = plain(path)?;
        let n = f.metadata()?.len();
        self.json(&mut f, n, limit)
    }
}
fn component(n: &str) -> bool {
    let stem = n.split('.').next().unwrap_or("").to_ascii_lowercase();
    !stem.is_empty()
        && n.len() <= 255
        && n.ends_with(".safetensors")
        && !matches!(stem.as_str(), "con" | "prn" | "aux" | "nul")
        && !(stem.len() == 4
            && (stem.starts_with("lpt") || stem.starts_with("com"))
            && stem.as_bytes()[3].is_ascii_digit())
        && n.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}
fn text(v: Option<&Value>) -> Option<String> {
    v.and_then(Value::as_str)
        .filter(|s| !s.is_empty() && s.len() < 256 && !s.chars().any(char::is_control))
        .map(str::to_owned)
}
fn positive(v: Option<&Value>) -> Option<u32> {
    v.and_then(Value::as_u64)
        .and_then(|x| u32::try_from(x).ok())
        .filter(|x| *x > 0)
}
fn pick(j: &Value, sub: &Value, k: &str) -> Option<u32> {
    positive(j.get(k)).or_else(|| positive(sub.get(k)))
}
fn declared(j: &Value, native: bool) -> Result<DeclaredModel> {
    let t = j.get("text_config").unwrap_or(j);
    let typ = text(j.get("model_type"));
    let mut architectures = vec![];
    if let Some(v) = j.get("architectures") {
        let a = v.as_array().context("architectures 不是数组")?;
        ensure!(!a.is_empty() && a.len() <= 16, "architectures 数量不合规");
        for x in a {
            architectures.push(text(Some(x)).context("architecture 无效")?);
        }
    }
    let mut quantization = text(j.pointer("/quantization_config/quant_method"));
    if let Some(algo) = text(j.pointer("/quantization_config/quant_algo")) {
        quantization = Some(format!(
            "{}:{algo}",
            quantization.as_deref().unwrap_or("unspecified")
        ));
    }
    let native_shape = native
        && j.get("layer_naming_convention").and_then(Value::as_str) == Some("megatron")
        && positive(j.get("dim")) == Some(3072)
        && positive(j.get("n_layers")) == Some(72)
        && positive(j.get("vocab_size")) == Some(262144)
        && positive(j.pointer("/moe/num_experts")) == Some(512)
        && j.pointer("/moe/experts_fake_quant").and_then(Value::as_str) == Some("mxfp4")
        && positive(j.pointer("/mtp/depth")) == Some(3)
        && j.pointer("/converted/PackMxfp4RoutedExperts")
            .and_then(Value::as_bool)
            == Some(true)
        && j.get("gdp").is_some_and(Value::is_object)
        && j.get("dsa").is_some_and(Value::is_object);
    if native {
        quantization = text(j.pointer("/quantization/qformat_weight"));
        if let Some(ex) = text(j.pointer("/moe/experts_fake_quant")) {
            quantization = Some(format!(
                "{};experts={ex}",
                quantization.as_deref().unwrap_or("unspecified")
            ));
        }
    } else {
        ensure!(
            typ.is_some() || !architectures.is_empty(),
            "缺少真实架构元数据"
        );
    }
    let m = DeclaredModel {
        config_layout: if native {
            "native_params"
        } else {
            "transformers"
        }
        .into(),
        model_type: typ,
        architectures,
        hidden_size: if native {
            positive(j.get("dim"))
        } else {
            pick(j, t, "hidden_size")
        },
        layers: if native {
            positive(j.get("n_layers"))
        } else {
            pick(j, t, "num_hidden_layers")
        },
        context: pick(j, t, "max_position_embeddings"),
        vocab_size: pick(j, t, "vocab_size"),
        quantization,
        vision_declared: j.get("vision_config").is_some_and(Value::is_object)
            || j.get("vision_encoder").is_some_and(Value::is_object),
        native_mistral_shape: native_shape,
        ..Default::default()
    };
    Ok(m)
}
fn nonempty_template(j: &Value) -> bool {
    j.as_str().is_some_and(|s| !s.trim().is_empty())
        || j.as_array().is_some_and(|a| {
            !a.is_empty()
                && a.iter().all(|x| {
                    text(x.get("name")).is_some()
                        && x.get("template")
                            .and_then(Value::as_str)
                            .is_some_and(|s| !s.trim().is_empty())
                })
        })
}
fn tokenizer(dir: &Path, m: &mut DeclaredModel, b: &mut Budget, w: &mut Vec<String>) -> bool {
    let cfg = dir.join("tokenizer_config.json");
    if exists(&cfg) {
        match b.file(&cfg, MAX_CONFIG) {
            Ok(j) => {
                m.tokenizer_class = text(j.get("tokenizer_class"));
                if j.get("chat_template").is_some_and(nonempty_template) {
                    m.chat_template = Some("tokenizer_config.json (not executed)".into());
                }
            }
            Err(_) => w.push("tokenizer_config 元数据无效".into()),
        }
    }
    let native = m.config_layout == "native_params";
    let names: &[&str] = if native {
        &["tekken.json"]
    } else {
        &[
            "tokenizer.json",
            "tokenizer.model",
            "spiece.model",
            "vocab.json",
        ]
    };
    for n in names {
        let p = dir.join(n);
        if !exists(&p) {
            continue;
        }
        let regular = plain(&p)
            .ok()
            .and_then(|f| f.metadata().ok())
            .is_some_and(|x| x.len() > 0 && x.len() <= MAX_TOKENIZER);
        if !regular {
            w.push(format!("{n} 不是可读取的普通 tokenizer 文件"));
            break;
        }
        m.tokenizer_asset = Some((*n).into());
        let has_vocab = |j: &Value| {
            j.as_array().is_some_and(|a| !a.is_empty())
                || j.as_object().is_some_and(|a| !a.is_empty())
        };
        let meta = match *n {
            "tokenizer.json" => b
                .file(&p, MAX_JSON)
                .ok()
                .filter(|j| j.pointer("/model/vocab").is_some_and(has_vocab))
                .and_then(|j| text(j.pointer("/model/type")))
                .map(|t| format!("declared {t} vocabulary")),
            "tekken.json" => b
                .file(&p, MAX_JSON)
                .ok()
                .filter(|j| j.get("vocab").is_some_and(has_vocab))
                .and_then(|j| text(j.pointer("/config/version")))
                .map(|v| format!("declared Tekken {v}")),
            "vocab.json" => b
                .file(&p, MAX_JSON)
                .ok()
                .filter(has_vocab)
                .filter(|_| {
                    plain(&dir.join("merges.txt")).is_ok_and(|f| {
                        f.metadata()
                            .is_ok_and(|m| m.len() > 0 && m.len() <= MAX_TOKENIZER)
                    })
                })
                .map(|_| "declared separate vocabulary + merges file".into()),
            // Protobuf parsing is not provided by this registry; keep honest.
            _ => None,
        };
        if meta.is_none() {
            w.push(format!("{n} tokenizer 格式/元数据未验证"));
        }
        m.tokenizer_metadata = meta;
        break;
    }
    let p = dir.join("chat_template.jinja");
    if exists(&p) {
        let template = (|| -> Result<Vec<u8>> {
            let mut f = plain(&p)?;
            let n = f.metadata()?.len();
            b.bytes(&mut f, n, MAX_CONFIG)
        })();
        match template {
            Ok(bytes) if std::str::from_utf8(&bytes).is_ok_and(|s| !s.trim().is_empty()) => {
                m.chat_template = Some("chat_template.jinja (not executed)".into())
            }
            _ => w.push("chat_template.jinja 无效".into()),
        }
    }
    if native {
        if m.tokenizer_asset.is_some() {
            m.tokenizer_class = Some("native Tekken candidate".into());
            m.chat_template = Some("native chat protocol required (not verified)".into());
        }
    }
    if m.tokenizer_asset.is_none() {
        w.push("缺少或未验证 tokenizer 资源".into());
    }
    if m.tokenizer_class.is_none() {
        w.push("缺少 tokenizer class".into());
    }
    if m.chat_template.is_none() {
        w.push("缺少可识别聊天模板".into());
    }
    m.tokenizer_asset.is_some()
        && m.tokenizer_class.is_some()
        && m.chat_template.is_some()
        && m.tokenizer_metadata.is_some()
        && w.is_empty()
}
fn width_bits(s: &str) -> Option<u64> {
    Some(match s {
        "BOOL" | "I8" | "U8" | "F8_E4M3" | "F8_E5M2" | "F8_E8M0" => 8,
        "I16" | "U16" | "F16" | "BF16" => 16,
        "I32" | "U32" | "F32" => 32,
        "I64" | "U64" | "F64" => 64,
        // Unknown / packed dtypes need an explicit independent adapter, not a guess.
        _ => return None,
    })
}
// Metadata visitors run on the same already bounded read, not on a second
// untrusted file traversal. A visitor can reject, never authorize launch.
pub(crate) trait MetadataVisitor {
    fn config(&mut self, _config: &Value, _native: bool) -> Result<()> {
        Ok(())
    }
    fn tensor(&mut self, _name: &str, _dtype: &str, _dims: &[u64]) -> Result<()> {
        Ok(())
    }
    /// The bounded scanner already checked this tensor's payload range.
    /// A consumer may retain the descriptor but must not access payload
    /// until inspect_with_visitor has returned success for the ENTIRE bundle.
    fn tensor_at(&mut self, _shard: &str, name: &str, dtype: &str, dims: &[u64],
                 _absolute_offset: u64, _bytes: u64) -> Result<()> {
        self.tensor(name, dtype, dims)
    }
    /// Called only after all ranges of this exact opened file are verified.
    /// Reference loaders may clone the file handle rather than reopening a
    /// path after security checks. Ordinary discovery does not retain it.
    fn verified_shard(&mut self, _shard: &str, _file: &File, _bytes: u64) -> Result<()> {
        Ok(())
    }
}
struct NoopVisitor;
impl MetadataVisitor for NoopVisitor {}

/// Exact decimal grammar for the published total_size. Preserve the original
/// token, since conversion to f64 can round a noninteger lexeme to an integer.
fn total_size_lexeme(raw: &str) -> Option<u64> {
    if raw.is_empty() || raw.len()>128 || raw.starts_with('-') {return None;}
    if !raw.contains(['.','e','E']) { return raw.parse().ok(); }
    let (mantissa,exponent)=match raw.find(['e','E']) {
        Some(i)=>(&raw[..i],raw[i+1..].parse::<i32>().ok()?),
        None=>(raw,0),
    };
    let mut frac=0i32;
    let mut point=false;
    let mut digits=Vec::new();
    for b in mantissa.bytes() {
        if b==b'.' && !point {point=true;continue;}
        if !b.is_ascii_digit() {return None;}
        digits.push(b-b'0');
        if point {frac=frac.checked_add(1)?;}
    }
    if digits.is_empty() {return None;}
    let scale=exponent.checked_sub(frac)?;
    if scale<0 {
        let remove=scale.unsigned_abs() as usize;
        if remove>digits.len() {
            return digits.iter().all(|&d|d==0).then_some(0);
        }
        if digits[digits.len()-remove..].iter().any(|&d|d!=0) {return None;}
        digits.truncate(digits.len()-remove);
    }
    let mut n=digits.into_iter().try_fold(0u64,|v,d|v.checked_mul(10)?.checked_add(d as u64))?;
    if scale>0 && n!=0 { n=n.checked_mul(10u64.checked_pow(scale as u32)?)?; }
    // Decimal/exponent quantities retain the former conservative exact-integer bound.
    (n<=9_007_199_254_740_991).then_some(n)
}

#[derive(serde::Deserialize)]
struct RawIndexMeta<'a> { #[serde(borrow)] total_size: Option<&'a serde_json::value::RawValue> }
#[derive(serde::Deserialize)]
struct RawIndex<'a> { #[serde(borrow)] metadata: Option<RawIndexMeta<'a>> }

fn index_with_exact_total(budget:&mut Budget,path:&Path)->Result<(Value,Option<u64>)> {
    let mut f=plain(path)?;
    let len=f.metadata()?.len();
    let bytes=budget.bytes(&mut f,len,MAX_JSON)?;
    // First reject duplicate keys/recursive invalid structures with same budget as before.
    let mut d=serde_json::Deserializer::from_slice(&bytes);
    let value=Seed(&budget.nodes).deserialize(&mut d)?;
    d.end()?;
    ensure!(value.is_object(),"非 JSON 索引对象");
    let raw:RawIndex<'_>=serde_json::from_slice(&bytes)?;
    let total=if value.pointer("/metadata/total_size").is_some() {
        let lex=raw.metadata.and_then(|m|m.total_size).context("索引 total_size 无效")?;
        Some(total_size_lexeme(lex.get()).context("索引 total_size 非精确整数")?)
    } else {None};
    Ok((value,total))
}
pub fn inspect_safetensors(dir: &Path) -> Result<InspectedBundle> {
    inspect_with_visitor(dir, &mut NoopVisitor)
}
pub(crate) fn inspect_with_visitor(
    dir: &Path,
    visitor: &mut impl MetadataVisitor,
) -> Result<InspectedBundle> {
    let dm = fs::symlink_metadata(dir)?;
    ensure!(dm.is_dir(), "非普通模型目录");
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        ensure!(dm.file_attributes() & 0x400 == 0, "不跟随模型目录重解析点");
    }
    let hf = exists(&dir.join("config.json"));
    let native = exists(&dir.join("params.json"));
    ensure!(hf != native, "缺少或存在互相冲突的 config/params");
    let mut budget = Budget::new();
    let config = budget.file(
        &dir.join(if native { "params.json" } else { "config.json" }),
        MAX_CONFIG,
    )?;
    visitor.config(&config, native)?;
    let mut model = declared(&config, native)?;
    let mut warnings = vec![];
    if model.hidden_size.is_none() || model.layers.is_none() || model.vocab_size.is_none() {
        warnings.push("结构字段不完整".into());
    }
    let family = DESCRIPTORS
        .iter()
        .find(|a| a.matches_metadata(&model))
        .map(|a| a.family_id.to_owned());
    if family.is_none() {
        warnings.push("未命中精确家族架构或声明冲突".into());
    }
    if model.context.is_none() {
        warnings.push("上下文字段未提供".into());
    }
    let tok = tokenizer(dir, &mut model, &mut budget, &mut warnings);
    let sn = if native {
        "consolidated.safetensors"
    } else {
        "model.safetensors"
    };
    let idx = dir.join(format!("{sn}.index.json"));
    let indexed = exists(&idx);
    ensure!(!(indexed && exists(&dir.join(sn))), "索引与单文件容器冲突");
    let mut files = BTreeSet::new();
    let mut mapping = BTreeMap::new();
    let mut total_hint = None;
    if indexed {
        let (j,exact_total)=index_with_exact_total(&mut budget,&idx)?;
        total_hint=exact_total;
        let m = j
            .get("weight_map")
            .and_then(Value::as_object)
            .context("缺失 weight_map")?;
        ensure!(!m.is_empty() && m.len() <= MAX_TENSORS, "索引张量数无效");
        let mut folded = BTreeSet::new();
        for (key, v) in m {
            let n = v.as_str().context("非字符串分片名")?;
            ensure!(!key.is_empty() && component(n), "索引路径/张量名不安全");
            if files.insert(n.to_owned()) {
                ensure!(folded.insert(n.to_ascii_lowercase()), "分片名大小写冲突");
            }
            ensure!(files.len() <= MAX_SHARDS, "分片数超限");
            mapping.insert(key.to_owned(), n.to_owned());
        }
    } else {
        files.insert(sn.to_owned());
    }
    let mut seen = BTreeSet::new();
    let mut dtypes = BTreeSet::new();
    let (mut file_bytes, mut payload_bytes) = (0u64, 0u64);
    for n in &files {
        let mut f = plain(&dir.join(n)).with_context(|| format!("不能读取候选分片 {n}"))?;
        let size = f.metadata()?.len();
        let mut le = [0u8; 8];
        f.read_exact(&mut le)?;
        let header = u64::from_le_bytes(le);
        let payload = size
            .checked_sub(8)
            .and_then(|v| v.checked_sub(header))
            .context("头长度越界")?;
        let bytes = budget.bytes(&mut f, header, MAX_JSON)?; // NEVER read past tensor header.
        ensure!(bytes.first() == Some(&b'{'), "Safetensors 头不是 JSON 对象");
        let mut decoder = serde_json::Deserializer::from_slice(&bytes);
        let j = Seed(&budget.nodes).deserialize(&mut decoder)?;
        decoder.end()?;
        let object = j.as_object().context("非 Safetensors 对象")?;
        let mut ranges = vec![];
        for (name, t) in object {
            if name == "__metadata__" {
                ensure!(
                    t.as_object()
                        .is_some_and(|m| m.values().all(Value::is_string)),
                    "无效 Safetensors __metadata__"
                );
                continue;
            }
            ensure!(
                !name.is_empty() && seen.len() < MAX_TENSORS && seen.insert(name.to_owned()),
                "重复或过多张量"
            );
            if indexed {
                ensure!(mapping.get(name) == Some(n), "张量索引与真实分片头不一致");
            }
            let dtype = t
                .get("dtype")
                .and_then(Value::as_str)
                .context("缺少 dtype")?;
            let bits = width_bits(dtype).context("未验收 dtype header schema")?;
            let shape = t
                .get("shape")
                .and_then(Value::as_array)
                .context("缺少 shape")?;
            ensure!(shape.len() <= 16, "张量轴过多");
            let mut expected = bits;
            let mut dims = Vec::with_capacity(shape.len());
            for dim in shape {
                let d = dim.as_u64().context("无效 shape")?;
                dims.push(d);
                expected = expected.checked_mul(d).context("张量尺寸溢出")?;
            }
            let off = t
                .get("data_offsets")
                .and_then(Value::as_array)
                .filter(|a| a.len() == 2)
                .context("缺少 data_offsets")?;
            let a = off[0].as_u64().context("无效偏移")?;
            let z = off[1].as_u64().context("无效偏移")?;
            ensure!(
                a <= z && z <= payload && z - a == expected / 8,
                "张量大小/偏移不合规"
            );
            if z > a {
                ranges.push((a, z));
            }
            let absolute = 8u64.checked_add(header).and_then(|x| x.checked_add(a))
                .context("张量绝对偏移溢出")?;
            visitor.tensor_at(n, name, dtype, &dims, absolute, z-a)?;
            dtypes.insert(dtype.to_owned());
        }
        ranges.sort_unstable();
        let mut last = 0;
        for (a, z) in ranges {
            ensure!(a == last, "分片数据范围有洞或重叠");
            last = z;
        }
        ensure!(last == payload, "分片数据范围未覆盖声明长度");
        visitor.verified_shard(n, &f, size)?;
        file_bytes = file_bytes.checked_add(size).context("文件总量溢出")?;
        payload_bytes = payload_bytes
            .checked_add(payload)
            .context("payload 总量溢出")?;
    }
    ensure!(
        !seen.is_empty() && payload_bytes > 0 && (!indexed || seen.len() == mapping.len()),
        "索引分片不完整"
    );
    if let Some(n) = total_hint {
        ensure!(n == payload_bytes, "索引总大小与分片头不一致");
    }
    Ok(InspectedBundle {
        declaration: model,
        family_candidate: family,
        shards: files.len() as u32,
        file_bytes,
        tensor_count: seen.len(),
        tensor_dtypes: dtypes,
        metadata_bytes: MAX_TOTAL - budget.left,
        tokenizer_ready_for_review: tok,
        warnings,
        stage: "discovered_only",
        loadable: false,
    })
}
/// Invoked only after the existing EXL3 recognizer declines this directory.
pub(crate) fn discover(dir: &Path) -> Option<LocalModelInfo> {
    if ![
        "model.safetensors",
        "model.safetensors.index.json",
        "consolidated.safetensors",
        "consolidated.safetensors.index.json",
    ]
    .iter()
    .any(|n| exists(&dir.join(n)))
    {
        return None;
    }
    let name = dir.file_name()?.to_string_lossy().into_owned();
    let mut info = LocalModelInfo {
        name,
        path: dir.to_string_lossy().into_owned(),
        format: "safetensors".into(),
        arch: None,
        embd: None,
        size_gb: 0.,
        loadable: false,
        shards: 0,
        stage: "metadata_unverified".into(),
        note: None,
    };
    match inspect_safetensors(dir) {
        Ok(m) => {
            info.arch = m.declaration.model_type.or(m.family_candidate.clone());
            info.embd = m.declaration.hidden_size;
            info.shards = m.shards;
            info.size_gb = m.file_bytes as f64 / 1073741824.;
            info.stage = m.stage.into();
            let warn = if m.warnings.is_empty() {
                String::new()
            } else {
                format!("；{}", m.warnings.join("；"))
            };
            info.note = Some(format!(
                "{}；仅读取元数据/分片头，未加载权重、未适配推理{}",
                m.family_candidate.as_deref().unwrap_or("未知架构"),
                warn
            ));
        }
        Err(e) => info.note = Some(format!("安全元数据检查未通过：{e:#}；禁止加载")),
    }
    Some(info)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::{io::Write, path::PathBuf};
    struct Fixture(PathBuf);
    impl Fixture {
        fn new() -> Self {
            let dir = std::env::temp_dir().join(format!("maxnova-family-{}", uuid::Uuid::new_v4()));
            fs::create_dir(&dir).unwrap();
            Self(dir)
        }
        fn put(&self, name: &str, v: Value) {
            fs::write(self.0.join(name), serde_json::to_vec(&v).unwrap()).unwrap();
        }
        fn hf(&self, t: &str, a: &str) {
            self.put("config.json",json!({"model_type":t,"architectures":[a],"text_config":{"hidden_size":128,"num_hidden_layers":4,"max_position_embeddings":8192,"vocab_size":128}}));
            self.tokenizer(false);
        }
        fn tokenizer(&self, native: bool) {
            if native {
                self.put(
                    "tekken.json",
                    json!({"config":{"version":"v6"},"vocab":[{"rank":0,"token_bytes":"QQ=="}]}),
                );
            } else {
                self.put(
                    "tokenizer_config.json",
                    json!({"tokenizer_class":"FixtureTokenizer","chat_template":"{{ messages }}"}),
                );
                self.put(
                    "tokenizer.json",
                    json!({"model":{"type":"BPE","vocab":{"A":0}}}),
                );
            }
        }
        fn tensor(&self, name: &str, key: &str) {
            self.header(
                name,
                json!({key:{"dtype":"F16","shape":[1,2],"data_offsets":[0,4]}}),
                4,
            );
        }
        fn header(&self, name: &str, h: Value, payload: u64) {
            let b = serde_json::to_vec(&h).unwrap();
            self.raw_header(name, &b, payload);
        }
        fn raw_header(&self, name: &str, b: &[u8], payload: u64) {
            let mut f = File::create(self.0.join(name)).unwrap();
            f.write_all(&(b.len() as u64).to_le_bytes()).unwrap();
            f.write_all(b).unwrap();
            f.set_len(8 + b.len() as u64 + payload).unwrap();
        }
        fn inspect(&self) -> Result<InspectedBundle> {
            inspect_safetensors(&self.0)
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    #[test]
    fn all_six_hf_declarations_exact_and_never_loadable() {
        for d in descriptors().iter().filter(|x| x.model_type.is_some()) {
            let f = Fixture::new();
            f.hf(d.model_type.unwrap(), d.architectures[0]);
            f.tensor("model.safetensors", "x");
            let got = f.inspect().unwrap();
            assert_eq!(got.family_candidate.as_deref(), Some(d.family_id));
            assert!(got.tokenizer_ready_for_review);
            assert_eq!(got.shards, 1);
            assert!(!got.loadable && !d.loadable);
            assert_eq!(got.stage, "discovered_only");
            assert!(crate::models::validate_launch_model(&f.0).is_err());
        }
    }
    #[test]
    fn native_mistral_uses_real_params_not_invented_model_type() {
        let f = Fixture::new();
        f.put("params.json",json!({"layer_naming_convention":"megatron","dim":3072,"n_layers":72,"vocab_size":262144,
   "max_position_embeddings":1048576,"moe":{"num_experts":512,"experts_fake_quant":"mxfp4"},"mtp":{"depth":3},
   "quantization":{"qformat_weight":"fp8_e4m3"},"converted":{"PackMxfp4RoutedExperts":true},"gdp":{},"dsa":{}}));
        f.tokenizer(true);
        f.tensor("consolidated-00001-of-00002.safetensors", "a");
        f.tensor("consolidated-00002-of-00002.safetensors", "b");
        f.put("consolidated.safetensors.index.json",json!({"metadata":{"total_size":8},"weight_map":{"a":"consolidated-00001-of-00002.safetensors","b":"consolidated-00002-of-00002.safetensors"}}));
        let got = f.inspect().unwrap();
        assert_eq!(
            got.family_candidate.as_deref(),
            Some("mistral_nano_preview")
        );
        assert_eq!(got.declaration.model_type, None);
        assert_eq!(got.shards, 2);
        assert_eq!(got.tensor_count, 2);
        assert!(got.tokenizer_ready_for_review && !got.loadable);
    }
    #[test]
    fn folder_name_never_promotes_wrong_model() {
        let f = Fixture::new();
        f.hf("qwen3_5", "DeepseekV41ForCausalLM");
        f.tensor("model.safetensors", "x");
        let got = f.inspect().unwrap();
        assert!(got.family_candidate.is_none());
        assert!(!got.tokenizer_ready_for_review && !got.loadable);
        assert!(!got.warnings.is_empty());
    }
    #[test]
    fn scanner_not_duplicate_or_launchable() {
        let f = Fixture::new();
        f.hf("glm_moe_dsa", "GlmMoeDsaForCausalLM");
        f.tensor("model.safetensors", "tensor");
        let result = crate::models::scan_local_models(&[f.0.clone(), f.0.clone()]);
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].format, "safetensors");
        assert!(!result[0].loadable);
        assert_eq!(result[0].stage, "discovered_only");
    }
    #[test]
    fn indexed_missing_and_wrong_mapping_rejected() {
        let f = Fixture::new();
        f.hf("glm_moe_dsa", "GlmMoeDsaForCausalLM");
        f.put(
            "model.safetensors.index.json",
            json!({"weight_map":{"a":"s1.safetensors","b":"s2.safetensors"}}),
        );
        f.tensor("s1.safetensors", "b");
        assert!(f.inspect().is_err());
        f.tensor("s1.safetensors", "a");
        assert!(f.inspect().is_err());
        f.tensor("s2.safetensors", "b");
        assert_eq!(f.inspect().unwrap().tensor_count, 2);
        f.put("model.safetensors.index.json",json!({"metadata":{"total_size":9},"weight_map":{"a":"s1.safetensors","b":"s2.safetensors"}}));
        assert!(f.inspect().is_err());
    }
    #[test]
    fn path_traversal_case_collision_and_devices_rejected() {
        let f = Fixture::new();
        f.hf("glm_moe_dsa", "GlmMoeDsaForCausalLM");
        for n in [
            "../outside.safetensors",
            "x/y.safetensors",
            "C:foo.safetensors",
            "NUL.safetensors",
            "COM1.safetensors",
            "\\\\server\\file.safetensors",
            "foo.safetensors:stream",
        ] {
            f.put(
                "model.safetensors.index.json",
                json!({"weight_map":{"a":n}}),
            );
            assert!(f.inspect().is_err(), "{n}");
        }
        f.put(
            "model.safetensors.index.json",
            json!({"weight_map":{"a":"X.safetensors","b":"x.safetensors"}}),
        );
        assert!(f.inspect().is_err());
    }
    #[test]
    fn malicious_duplicate_json_at_all_three_layers() {
        let f = Fixture::new();
        f.hf("glm_moe_dsa", "GlmMoeDsaForCausalLM");
        f.tensor("model.safetensors", "a");
        fs::write(
            f.0.join("config.json"),
            r#"{"model_type":"glm_moe_dsa","model_type":"qwen3_5"}"#,
        )
        .unwrap();
        assert!(f.inspect().is_err());
        f.hf("glm_moe_dsa", "GlmMoeDsaForCausalLM");
        f.raw_header("model.safetensors",br#"{"a":{"dtype":"F16","shape":[2],"data_offsets":[0,4]},"a":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}}"#,4);
        assert!(f.inspect().is_err());
        fs::remove_file(f.0.join("model.safetensors")).unwrap();
        fs::write(
            f.0.join("model.safetensors.index.json"),
            r#"{"weight_map":{"a":"x.safetensors","\u0061":"y.safetensors"}}"#,
        )
        .unwrap();
        assert!(f.inspect().is_err());
    }
    #[test]
    fn malformed_ranges_overflow_dtype_and_payload() {
        let f = Fixture::new();
        f.hf("glm_moe_dsa", "GlmMoeDsaForCausalLM");
        for (h, n) in [
            (
                json!({"a":{"dtype":"F16","shape":[4],"data_offsets":[0,8]}}),
                4,
            ),
            (
                json!({"a":{"dtype":"F16","shape":[u64::MAX,2],"data_offsets":[0,4]}}),
                4,
            ),
            (
                json!({"a":{"dtype":"F99","shape":[4],"data_offsets":[0,4]}}),
                4,
            ),
            (
                json!({"a":{"dtype":"I8","shape":[2],"data_offsets":[1,3]}}),
                3,
            ),
            (
                json!({"a":{"dtype":"I8","shape":[3],"data_offsets":[0,3]},"b":{"dtype":"I8","shape":[2],"data_offsets":[2,4]}}),
                4,
            ),
            (
                json!({"a":{"dtype":"I8","shape":[0],"data_offsets":[0,0]}}),
                0,
            ),
        ] {
            f.header("model.safetensors", h, n);
            assert!(f.inspect().is_err());
        }
    }
    #[test]
    fn read_only_headers_for_large_sparse_payload() {
        let f = Fixture::new();
        f.hf("glm_moe_dsa", "GlmMoeDsaForCausalLM");
        let n = 1_u64 << 30;
        f.header(
            "model.safetensors",
            json!({"a":{"dtype":"U8","shape":[n],"data_offsets":[0,n]}}),
            n,
        );
        let got = f.inspect().unwrap();
        assert!(
            got.metadata_bytes < 8192
                && got.file_bytes > n
                && got.tensor_count == 1
                && !got.loadable
        );
    }
    #[test]
    fn limits_header_and_config_before_allocation() {
        let f = Fixture::new();
        f.hf("glm_moe_dsa", "GlmMoeDsaForCausalLM");
        let mut o = File::create(f.0.join("model.safetensors")).unwrap();
        o.write_all(&(MAX_JSON + 1).to_le_bytes()).unwrap();
        o.set_len(MAX_JSON + 33).unwrap();
        drop(o);
        assert!(f.inspect().is_err());
        f.tensor("model.safetensors", "x");
        let o = OpenOptions::new()
            .write(true)
            .open(f.0.join("config.json"))
            .unwrap();
        o.set_len(MAX_CONFIG + 1).unwrap();
        assert!(f.inspect().is_err());
    }
    #[test]
    fn missing_or_malformed_tokenizer_template_is_not_ready() {
        let f = Fixture::new();
        f.hf("inkling2", "Inkling2ForConditionalGeneration");
        f.tensor("model.safetensors", "a");
        fs::remove_file(f.0.join("tokenizer.json")).unwrap();
        let got = f.inspect().unwrap();
        assert!(!got.tokenizer_ready_for_review && !got.loadable);
        f.tokenizer(false);
        f.put("tokenizer.json", json!({"model":{"type":"BPE","vocab":{}}}));
        assert!(!f.inspect().unwrap().tokenizer_ready_for_review);
        f.tokenizer(false);
        fs::write(f.0.join("chat_template.jinja"), b"\xff\xfe").unwrap();
        let got = f.inspect().unwrap();
        assert!(!got.tokenizer_ready_for_review && !got.loadable);
    }
    #[cfg(unix)]
    #[test]
    fn symlink_shard_and_tokenizer_refused() {
        use std::os::unix::fs::symlink;
        let f = Fixture::new();
        let external = Fixture::new();
        f.hf("glm_moe_dsa", "GlmMoeDsaForCausalLM");
        external.tensor("file.safetensors", "a");
        symlink(
            external.0.join("file.safetensors"),
            f.0.join("model.safetensors"),
        )
        .unwrap();
        assert!(f.inspect().is_err());
        fs::remove_file(f.0.join("model.safetensors")).unwrap();
        f.tensor("model.safetensors", "a");
        fs::remove_file(f.0.join("tokenizer.json")).unwrap();
        symlink(
            external.0.join("file.safetensors"),
            f.0.join("tokenizer.json"),
        )
        .unwrap();
        assert!(!f.inspect().unwrap().tokenizer_ready_for_review);
    }
}
#[cfg(test)]
#[test]
fn exact_integral_hub_total_size() {
    for (raw,expected) in [("55562855904.0",55_562_855_904),("2.0",2),("2e0",2),("200.0e-2",2),("0.0e-100",0),("42",42)] {
        assert_eq!(total_size_lexeme(raw),Some(expected),"{raw}");
    }
    for raw in ["8.5","-1.0","9007199254740992.0","\"8\"","2.0000000000000001","1e-1","2e100","1e-9999999999999","null"] {
        assert!(total_size_lexeme(raw).is_none(),"{raw}");
    }
}
