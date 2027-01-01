//! Qwen3.8-27B: exact dense Qwen3.5 conditional-generation *metadata* adapter,
//! plus tiny, independently written scalar post-projection references.
//! Never reads weight values or enables a real model. Not Qwen4exp!
//! Publisher config/index and reference anchors are documented under
//! engines/dualgpu-twin/docs/qwen38-metadata-adapter.md.
use crate::model_family_registry::{inspect_with_visitor, InspectedBundle, MetadataVisitor};
use anyhow::{ensure, Context, Result};
use serde::Serialize;
use serde_json::Value;
use std::{collections::BTreeMap, path::Path};
pub const QWEN38_REVISION: &str = "37561816e66b5b9153b1b64c10968c18c1e6f4a0";
pub const EXPLICIT_TENSOR_COUNT: usize = 1199;
pub const BF16_TENSOR_BYTES: u64 = 55_562_855_904;
pub const MAX_CONTEXT: u32 = 262144;
const H: u64 = 5120;
const I: u64 = 17408;
const V: u64 = 248320;
const Q: u64 = 24 * 256;
const KV: u64 = 4 * 256;
const LK: u64 = 16 * 128;
const LV: u64 = 48 * 128;
const VIS: u64 = 1152;
const VI: u64 = 4304;
const MERGE: u64 = VIS * 4;

/// Verify the actual variant's architecture, dimensions, activation/rotary
/// conventions and exact full-vs-recurrent layer schedule before mapping
/// tensors. Any other quantization/variant needs its own adapter.
pub fn validate_declared_profile(c: &Value) -> Result<()> {
    ensure!(
        c.get("model_type").and_then(Value::as_str) == Some("qwen3_5")
            && c.get("architectures")
                == Some(&serde_json::json!(["Qwen3_5ForConditionalGeneration"])),
        "not published Qwen3.8 dense schema"
    );
    ensure!(
        c.get("quantization_config").is_none()
            && c.get("language_model_only").and_then(Value::as_bool) == Some(false),
        "not unquantized conditional-generation profile"
    );
    let t = c.get("text_config").context("missing text_config")?;
    for (key, want) in [
        ("hidden_size", H),
        ("intermediate_size", I),
        ("vocab_size", V),
        ("num_hidden_layers", 64),
        ("num_attention_heads", 24),
        ("num_key_value_heads", 4),
        ("head_dim", 256),
        ("linear_num_key_heads", 16),
        ("linear_num_value_heads", 48),
        ("linear_key_head_dim", 128),
        ("linear_value_head_dim", 128),
        ("linear_conv_kernel_dim", 4),
        ("full_attention_interval", 4),
        ("mtp_num_hidden_layers", 1),
        ("max_position_embeddings", u64::from(MAX_CONTEXT)),
    ] {
        ensure!(
            t.get(key).and_then(Value::as_u64) == Some(want),
            "Qwen3.8 profile field differs: {key}"
        );
    }
    for (key, want) in [
        ("attn_output_gate", true),
        ("tie_word_embeddings", false),
        ("attention_bias", false),
        ("mtp_use_dedicated_embeddings", false),
    ] {
        ensure!(
            t.get(key).and_then(Value::as_bool) == Some(want),
            "Qwen3.8 profile flag differs: {key}"
        );
    }
    for (key, want) in [
        ("model_type", "qwen3_5_text"),
        ("dtype", "bfloat16"),
        ("hidden_act", "silu"),
        ("mamba_ssm_dtype", "float32"),
        ("output_gate_type", "swish"),
    ] {
        ensure!(
            t.get(key).and_then(Value::as_str) == Some(want),
            "Qwen3.8 profile convention differs: {key}"
        );
    }
    ensure!(
        t.get("rms_norm_eps").and_then(Value::as_f64) == Some(1e-6)
            && t.get("attention_dropout").and_then(Value::as_f64) == Some(0.),
        "norm/dropout convention"
    );
    let layer = t
        .get("layer_types")
        .and_then(Value::as_array)
        .context("missing explicit layer_types")?;
    ensure!(layer.len() == 64, "wrong layer count");
    for (i, x) in layer.iter().enumerate() {
        ensure!(
            x.as_str()
                == Some(if i % 4 == 3 {
                    "full_attention"
                } else {
                    "linear_attention"
                }),
            "linear/full schedule differs at {i}"
        );
    }
    let rope = t
        .get("rope_parameters")
        .context("missing rotary parameters")?;
    ensure!(
        rope.get("rope_type").and_then(Value::as_str) == Some("default")
            && rope.get("rope_theta").and_then(Value::as_f64) == Some(10_000_000.)
            && rope.get("mrope_interleaved").and_then(Value::as_bool) == Some(true)
            && rope.get("mrope_section") == Some(&serde_json::json!([11, 11, 10]))
            && rope.get("partial_rotary_factor").and_then(Value::as_f64) == Some(0.25)
            && t.get("partial_rotary_factor").and_then(Value::as_f64) == Some(0.25),
        "rotary convention differs"
    );
    let vis = c.get("vision_config").context("missing vision_config")?;
    for (key, want) in [
        ("hidden_size", VIS),
        ("intermediate_size", VI),
        ("depth", 27),
        ("in_channels", 3),
        ("num_heads", 16),
        ("num_position_embeddings", 2304),
        ("out_hidden_size", H),
        ("patch_size", 16),
        ("spatial_merge_size", 2),
        ("temporal_patch_size", 2),
    ] {
        ensure!(
            vis.get(key).and_then(Value::as_u64) == Some(want),
            "vision profile field differs: {key}"
        );
    }
    ensure!(
        vis.get("deepstack_visual_indexes") == Some(&serde_json::json!([]))
            && vis.get("hidden_act").and_then(Value::as_str) == Some("gelu_pytorch_tanh"),
        "visual convention differs"
    );
    for (key, want) in [
        ("image_token_id", 248056),
        ("video_token_id", 248057),
        ("vision_start_token_id", 248053),
        ("vision_end_token_id", 248054),
    ] {
        ensure!(
            c.get(key).and_then(Value::as_u64) == Some(want),
            "visual token id differs: {key}"
        );
    }
    ensure!(
        t.get("bos_token_id").and_then(Value::as_u64) == Some(248044)
            && t.get("eos_token_id").and_then(Value::as_u64) == Some(248044),
        "text special ids differ"
    );
    Ok(())
}

fn add(m: &mut BTreeMap<String, Vec<u64>>, prefix: &str, name: &str, dims: &[u64]) {
    let key = if prefix.is_empty() {
        name.into()
    } else {
        format!("{prefix}.{name}")
    };
    assert!(m.insert(key, dims.to_vec()).is_none());
}
fn decoder(m: &mut BTreeMap<String, Vec<u64>>, p: &str, linear: bool) {
    let mut put = |n: &str, d: &[u64]| add(m, p, n, d);
    put("input_layernorm.weight", &[H]);
    put("post_attention_layernorm.weight", &[H]);
    put("mlp.gate_proj.weight", &[I, H]);
    put("mlp.up_proj.weight", &[I, H]);
    put("mlp.down_proj.weight", &[H, I]);
    if linear {
        put("linear_attn.A_log", &[48]);
        put("linear_attn.dt_bias", &[48]);
        put("linear_attn.conv1d.weight", &[2 * LK + LV, 1, 4]);
        put("linear_attn.in_proj_a.weight", &[48, H]);
        put("linear_attn.in_proj_b.weight", &[48, H]);
        put("linear_attn.in_proj_qkv.weight", &[2 * LK + LV, H]);
        put("linear_attn.in_proj_z.weight", &[LV, H]);
        put("linear_attn.norm.weight", &[128]);
        put("linear_attn.out_proj.weight", &[H, LV]);
    } else {
        put("self_attn.q_proj.weight", &[2 * Q, H]);
        put("self_attn.k_proj.weight", &[KV, H]);
        put("self_attn.v_proj.weight", &[KV, H]);
        put("self_attn.o_proj.weight", &[H, Q]);
        put("self_attn.q_norm.weight", &[256]);
        put("self_attn.k_norm.weight", &[256]);
    }
}
/// Real loader mapping: all names and shapes for the checked BF16 variant,
/// no missing encoder/MTP tensors, no accepting a merely cardinality-matched map.
pub fn expected_tensor_shapes() -> BTreeMap<String, Vec<u64>> {
    let mut m = BTreeMap::new();
    for i in 0..64 {
        decoder(
            &mut m,
            &format!("model.language_model.layers.{i}"),
            i % 4 != 3,
        );
    }
    add(
        &mut m,
        "model.language_model",
        "embed_tokens.weight",
        &[V, H],
    );
    add(&mut m, "model.language_model", "norm.weight", &[H]);
    add(&mut m, "", "lm_head.weight", &[V, H]);
    for i in 0..27 {
        let p = format!("model.visual.blocks.{i}");
        let mut put = |n: &str, d: &[u64]| add(&mut m, &p, n, d);
        for ln in ["norm1", "norm2"] {
            put(&format!("{ln}.weight"), &[VIS]);
            put(&format!("{ln}.bias"), &[VIS]);
        }
        put("attn.qkv.weight", &[3 * VIS, VIS]);
        put("attn.qkv.bias", &[3 * VIS]);
        put("attn.proj.weight", &[VIS, VIS]);
        put("attn.proj.bias", &[VIS]);
        put("mlp.linear_fc1.weight", &[VI, VIS]);
        put("mlp.linear_fc1.bias", &[VI]);
        put("mlp.linear_fc2.weight", &[VIS, VI]);
        put("mlp.linear_fc2.bias", &[VIS]);
    }
    for (n, d) in [
        ("patch_embed.proj.weight", vec![VIS, 3, 2, 16, 16]),
        ("patch_embed.proj.bias", vec![VIS]),
        ("pos_embed.weight", vec![2304, VIS]),
        ("merger.norm.weight", vec![VIS]),
        ("merger.norm.bias", vec![VIS]),
        ("merger.linear_fc1.weight", vec![MERGE, MERGE]),
        ("merger.linear_fc1.bias", vec![MERGE]),
        ("merger.linear_fc2.weight", vec![H, MERGE]),
        ("merger.linear_fc2.bias", vec![H]),
    ] {
        add(&mut m, "model.visual", n, &d);
    }
    decoder(&mut m, "mtp.layers.0", false);
    add(&mut m, "mtp", "fc.weight", &[H, 2 * H]);
    for n in [
        "norm.weight",
        "pre_fc_norm_embedding.weight",
        "pre_fc_norm_hidden.weight",
    ] {
        add(&mut m, "mtp", n, &[H]);
    }
    m
}
struct ShapeCheck {
    left: BTreeMap<String, Vec<u64>>,
    checked: usize,
    bytes: u64,
}
impl ShapeCheck {
    fn new() -> Self {
        Self {
            left: expected_tensor_shapes(),
            checked: 0,
            bytes: 0,
        }
    }
    fn complete(&self) -> Result<()> {
        ensure!(
            self.left.is_empty()
                && self.checked == EXPLICIT_TENSOR_COUNT
                && self.bytes == BF16_TENSOR_BYTES,
            "missing/wrong tensors: {} left",
            self.left.len()
        );
        Ok(())
    }
}
impl MetadataVisitor for ShapeCheck {
    fn config(&mut self, c: &Value, native: bool) -> Result<()> {
        ensure!(!native, "not HF Qwen layout");
        validate_declared_profile(c)
    }
    fn tensor(&mut self, name: &str, dtype: &str, dims: &[u64]) -> Result<()> {
        let expected = self
            .left
            .get(name)
            .with_context(|| format!("unexpected/duplicate tensor {name}"))?;
        ensure!(
            dtype == "BF16" && dims == expected,
            "wrong BF16 tensor dtype/shape: {name}"
        );
        self.bytes = self
            .bytes
            .checked_add(expected.iter().product::<u64>() * 2)
            .context("tensor byte overflow")?;
        self.left.remove(name);
        self.checked += 1;
        Ok(())
    }
}
#[derive(Debug, Clone, Serialize)]
pub struct Qwen38ShapeReceipt {
    pub bundle: InspectedBundle,
    pub exact_layout_tensor_count: usize,
    pub tensor_payload_bytes: u64,
    pub stage: &'static str,
    pub loadable: bool,
}
/// The actual registry reads the same bounded headers and visits shapes.
pub fn inspect_qwen38_bundle(dir: &Path) -> Result<Qwen38ShapeReceipt> {
    let mut verifier = ShapeCheck::new();
    let bundle = inspect_with_visitor(dir, &mut verifier)?;
    ensure!(
        bundle.family_candidate.as_deref() == Some("qwen38"),
        "unexpected family registry result"
    );
    verifier.complete()?;
    Ok(Qwen38ShapeReceipt {
        bundle,
        exact_layout_tensor_count: verifier.checked,
        tensor_payload_bytes: verifier.bytes,
        stage: "metadata_layout_verified_only",
        loadable: false,
    })
}
#[derive(Debug, Clone, Serialize)]
pub struct CoreCachePlan {
    pub context: u32,
    pub full_attention_kv_bf16_bytes: u64,
    pub recurrent_state_fp32_bytes: u64,
    pub conv_state_bf16_bytes: u64,
    pub main_state_only_bytes: u64,
}
/// Single-sequence main-text state only; excludes MTP verification, visual
/// embedding, activations, runtime/allocator overhead and simultaneous sessions.
pub fn main_cache_plan(context: u32) -> Result<CoreCachePlan> {
    ensure!(
        (1..=MAX_CONTEXT).contains(&context),
        "context beyond profile"
    );
    let kv = 16 * 2 * 4 * 256 * 2 * u64::from(context);
    let rec = 48 * 48 * 128 * 128 * 4;
    let conv = 48 * (2 * LK + LV) * 4 * 2;
    Ok(CoreCachePlan {
        context,
        full_attention_kv_bf16_bytes: kv,
        recurrent_state_fp32_bytes: rec,
        conv_state_bf16_bytes: conv,
        main_state_only_bytes: kv + rec + conv,
    })
}

/// Tiny scalar reference for a single post-convolution, normalized GDN
/// head. Caller supplies q/k normalized, log(decay)<=0 and sigmoid(beta)
/// already computed. The full model's conv, projections, head expansion
/// 16->48, output gating, norms and BF16 conversions are separate.
pub fn recurrent_head_step(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    log_decay: f32,
    beta: f32,
    state: &mut [f32],
) -> Result<Vec<f32>> {
    let (kd, vd) = (q.len(), v.len());
    ensure!(
        kd > 0 && vd > 0 && kd <= 256 && vd <= 256 && k.len() == kd && state.len() == kd * vd,
        "reference head shape"
    );
    ensure!(
        log_decay.is_finite()
            && log_decay <= 0.
            && beta.is_finite()
            && (0. ..=1.).contains(&beta)
            && q.iter()
                .chain(k)
                .chain(v)
                .chain(state.iter())
                .all(|x| x.is_finite()),
        "nonfinite/range input"
    );
    let decay = log_decay.exp();
    let mut next = state.iter().map(|x| x * decay).collect::<Vec<_>>();
    let mut delta = vec![0.; vd];
    for j in 0..vd {
        let pred = (0..kd).map(|i| k[i] * next[i * vd + j]).sum::<f32>();
        delta[j] = (v[j] - pred) * beta;
    }
    for i in 0..kd {
        for j in 0..vd {
            next[i * vd + j] += k[i] * delta[j];
        }
    }
    let scaling = 1.0 / (kd as f32).sqrt();
    let mut out = vec![0.; vd];
    for j in 0..vd {
        out[j] = (0..kd).map(|i| q[i] * next[i * vd + j]).sum::<f32>() * scaling;
    }
    ensure!(
        out.iter().chain(&next).all(|x| x.is_finite()),
        "reference overflow"
    );
    state.copy_from_slice(&next);
    Ok(out)
}
/// Reference full-attention query projection separates per-head Q and
/// output gate; a [all-Q | all-gate] split would be wrong.
pub fn split_q_gate(projection: &[f32], heads: usize, dim: usize) -> Result<(Vec<f32>, Vec<f32>)> {
    ensure!(
        (1..=64).contains(&heads)
            && (1..=256).contains(&dim)
            && projection.len() == heads * 2 * dim,
        "Q/gate projection shape"
    );
    ensure!(
        projection.iter().all(|x| x.is_finite()),
        "nonfinite projection"
    );
    let (mut q, mut gate) = (Vec::new(), Vec::new());
    for h in projection.chunks_exact(2 * dim) {
        q.extend_from_slice(&h[..dim]);
        gate.extend_from_slice(&h[dim..]);
    }
    Ok((q, gate))
}
/// Tiny post-RoPE GQA reference: flattened Q [q_heads,dim], K/V
/// [tokens,kv_heads,dim], group mapping, stable causal softmax and sigmoid
/// gate. Produces pre-o_proj output. Excludes RoPE, q/k norm, projection,
/// batched cache, padding and attention dropout.
pub fn causal_gqa_step(
    q: &[f32],
    gate: &[f32],
    keys: &[f32],
    values: &[f32],
    q_heads: usize,
    kv_heads: usize,
    dim: usize,
    position: usize,
) -> Result<Vec<f32>> {
    ensure!(
        (1..=64).contains(&q_heads)
            && (1..=64).contains(&kv_heads)
            && q_heads % kv_heads == 0
            && (1..=256).contains(&dim),
        "reference GQA shape"
    );
    let stride = kv_heads * dim;
    ensure!(
        q.len() == q_heads * dim
            && gate.len() == q.len()
            && keys.len() == values.len()
            && keys.len() % stride == 0
            && position < keys.len() / stride
            && keys.len() / stride <= 4096,
        "reference GQA input extent"
    );
    ensure!(
        q.iter()
            .chain(gate)
            .chain(keys)
            .chain(values)
            .all(|x| x.is_finite()),
        "nonfinite input"
    );
    let mut out = vec![0.; q.len()];
    let scale = (dim as f32).sqrt();
    for h in 0..q_heads {
        let khead = h / (q_heads / kv_heads);
        let q0 = h * dim;
        let start = |token: usize| token * stride + khead * dim;
        let mut score = Vec::with_capacity(position + 1);
        for t in 0..=position {
            let a = start(t);
            score.push((0..dim).map(|i| q[q0 + i] * keys[a + i]).sum::<f32>() / scale);
        }
        ensure!(
            score.iter().all(|x| x.is_finite()),
            "attention score overflow"
        );
        let max = score.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        for s in &mut score {
            *s = (*s - max).exp();
        }
        let z = score.iter().sum::<f32>();
        for (t, s) in score.into_iter().enumerate() {
            let a = start(t);
            for j in 0..dim {
                out[q0 + j] += values[a + j] * (s / z);
            }
        }
        for j in 0..dim {
            let g = gate[q0 + j];
            out[q0 + j] /= 1. + (-g).exp();
        }
    }
    ensure!(
        out.iter().all(|x| x.is_finite()),
        "attention output overflow"
    );
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn profile() -> Value {
        json!({"model_type":"qwen3_5","architectures":["Qwen3_5ForConditionalGeneration"],"language_model_only":false,
   "image_token_id":248056,"video_token_id":248057,"vision_start_token_id":248053,"vision_end_token_id":248054,
   "text_config":{"hidden_size":5120,"intermediate_size":17408,"vocab_size":248320,"num_hidden_layers":64,
    "num_attention_heads":24,"num_key_value_heads":4,"head_dim":256,"linear_num_key_heads":16,"linear_num_value_heads":48,
    "linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,"full_attention_interval":4,
    "mtp_num_hidden_layers":1,"max_position_embeddings":262144,"layer_types":(0..64).map(|i|if i%4==3{"full_attention"}else{"linear_attention"}).collect::<Vec<_>>(),
    "attn_output_gate":true,"tie_word_embeddings":false,"attention_bias":false,"mtp_use_dedicated_embeddings":false,"model_type":"qwen3_5_text",
    "dtype":"bfloat16","hidden_act":"silu","mamba_ssm_dtype":"float32","output_gate_type":"swish","rms_norm_eps":1e-6,"attention_dropout":0.,
    "partial_rotary_factor":0.25,"rope_parameters":{"rope_type":"default","rope_theta":10_000_000,"mrope_interleaved":true,"mrope_section":[11,11,10],"partial_rotary_factor":0.25},
    "bos_token_id":248044,"eos_token_id":248044},
    "vision_config":{"hidden_size":1152,"intermediate_size":4304,"depth":27,"in_channels":3,"num_heads":16,"num_position_embeddings":2304,
     "out_hidden_size":5120,"patch_size":16,"spatial_merge_size":2,"temporal_patch_size":2,"deepstack_visual_indexes":[],"hidden_act":"gelu_pytorch_tanh"}})
    }
    #[test]
    fn metadata_profile_exact_rejects_lookalikes() {
        let c = profile();
        validate_declared_profile(&c).unwrap();
        for ptr in [
            "/text_config/linear_num_value_heads",
            "/text_config/num_key_value_heads",
            "/text_config/layer_types/0",
            "/text_config/rope_parameters/mrope_interleaved",
            "/text_config/output_gate_type",
            "/video_token_id",
            "/vision_config/patch_size",
        ] {
            let mut patched = c.clone();
            *patched.pointer_mut(ptr).unwrap() = Value::Null;
            assert!(validate_declared_profile(&patched).is_err(), "{ptr}");
        }
        let mut patched = c;
        patched["quantization_config"] = json!({"quant_method":"int4"});
        assert!(validate_declared_profile(&patched).is_err());
    }
    #[test]
    fn layout_matches_official_count_and_bytes() {
        let m = expected_tensor_shapes();
        assert_eq!(m.len(), EXPLICIT_TENSOR_COUNT);
        let bytes = m
            .values()
            .map(|d| d.iter().product::<u64>() * 2)
            .sum::<u64>();
        assert_eq!(bytes, BF16_TENSOR_BYTES);
        assert_eq!(
            m["model.language_model.layers.3.self_attn.q_proj.weight"],
            [12288, 5120]
        );
        assert_eq!(
            m["model.visual.patch_embed.proj.weight"],
            [1152, 3, 2, 16, 16]
        );
        assert_eq!(m["mtp.fc.weight"], [5120, 10240]);
    }
    #[test]
    fn exact_tensor_validator_rejects_size_correct_wrong_shape_wrong_type() {
        let mut v = ShapeCheck::new();
        let k = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight";
        assert!(v.tensor(k, "F16", &[10240, 5120]).is_err());
        assert!(v.tensor(k, "BF16", &[5120, 10240]).is_err());
        v.tensor(k, "BF16", &[10240, 5120]).unwrap();
        assert!(v.tensor(k, "BF16", &[10240, 5120]).is_err());
        assert!(v
            .tensor(
                "model.language_model.layers.3.linear_attn.A_log",
                "BF16",
                &[48]
            )
            .is_err());
        assert!(v.complete().is_err());
        let mut v = ShapeCheck::new();
        for (k, d) in expected_tensor_shapes() {
            v.tensor(&k, "BF16", &d).unwrap();
        }
        v.complete().unwrap();
    }
    #[test]
    fn generic_registry_does_not_grant_qwen_shape_adapter() {
        use std::{fs, io::Write};
        let p = std::env::temp_dir().join(format!("qwen38-shape-fixture-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&p).unwrap();
        fs::write(
            p.join("config.json"),
            serde_json::to_vec(&profile()).unwrap(),
        )
        .unwrap();
        let h=br#"{"model.language_model.layers.0.linear_attn.A_log":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#;
        let mut f = fs::File::create(p.join("model.safetensors")).unwrap();
        f.write_all(&(h.len() as u64).to_le_bytes()).unwrap();
        f.write_all(h).unwrap();
        f.write_all(&[0, 0]).unwrap();
        drop(f);
        let meta = crate::model_family_registry::inspect_safetensors(&p).unwrap();
        assert_eq!(meta.family_candidate.as_deref(), Some("qwen38"));
        assert!(!meta.loadable);
        assert!(inspect_qwen38_bundle(&p).is_err());
        fs::remove_dir_all(p).unwrap();
    }
    #[test]
    fn cache_sizes_match_distinct_attention_state() {
        let c = main_cache_plan(4096).unwrap();
        assert_eq!(c.full_attention_kv_bf16_bytes, 268_435_456);
        assert_eq!(c.recurrent_state_fp32_bytes, 150_994_944);
        assert_eq!(c.conv_state_bf16_bytes, 3_932_160);
        assert_eq!(
            main_cache_plan(MAX_CONTEXT)
                .unwrap()
                .full_attention_kv_bf16_bytes,
            17_179_869_184
        );
        assert!(main_cache_plan(MAX_CONTEXT + 1).is_err());
    }
    fn close(a: f32, b: f32) {
        assert!((a - b).abs() < 1e-6, "{a} != {b}");
    }
    #[test]
    fn q_gate_per_head_not_global_split() {
        let (q, g) = split_q_gate(&[1., 2., 100., 200., 3., 4., 300., 400.], 2, 2).unwrap();
        assert_eq!(q, [1., 2., 3., 4.]);
        assert_eq!(g, [100., 200., 300., 400.]);
        assert!(split_q_gate(&[0.; 5], 2, 2).is_err());
    }
    #[test]
    fn recurrent_two_step_state_and_nonfinite_rejection() {
        let mut s = [0.; 4];
        let out = recurrent_head_step(&[1., 0.], &[1., 0.], &[4., 8.], 0., 0.5, &mut s).unwrap();
        assert_eq!(s, [2., 4., 0., 0.]);
        close(out[0], 2. / 2f32.sqrt());
        close(out[1], 4. / 2f32.sqrt());
        let out =
            recurrent_head_step(&[1., 0.], &[1., 0.], &[4., 8.], 0.5f32.ln(), 0.5, &mut s).unwrap();
        close(s[0], 2.5);
        close(s[1], 5.);
        close(out[0], 2.5 / 2f32.sqrt());
        close(out[1], 5. / 2f32.sqrt());
        let before = s;
        assert!(
            recurrent_head_step(&[1., 0.], &[1., 0.], &[f32::NAN, 8.], 0., 0.5, &mut s).is_err()
        );
        assert_eq!(before, s);
    }
    #[test]
    fn gqa_group_mapping_mask_gate_and_softmax() {
        let q = [0.; 4];
        let gate = [0.; 4];
        let k = [1., 2., 3., 4., 100., 100.];
        let v = [2., 10., 6., 14., 9999., 9999.];
        let o = causal_gqa_step(&q, &gate, &k, &v, 4, 2, 1, 1).unwrap();
        assert_eq!(o, [2., 2., 6., 6.]);
        let q = [1.];
        let g = [0.];
        let out = causal_gqa_step(&q, &g, &[0., 1.], &[2., 6.], 1, 1, 1, 1).unwrap();
        close(out[0], (2. + 6. * 1f32.exp()) / (1. + 1f32.exp()) / 2.);
        assert!(causal_gqa_step(&q, &g, &[0., 1.], &[2., 6.], 1, 1, 1, 2).is_err());
    }
}
#[cfg(test)]
#[test]
fn all_18_real_publisher_header_maps_match() {
    // Collected using exact HTTP 206 ranges. This file contains only publisher
    // config, tensor names/types/shapes, file lengths and header SHA evidence.
    let observed: Value = serde_json::from_str(include_str!(
        "../tests/fixtures/qwen38-official-headers.json"
    ))
    .unwrap();
    assert_eq!(observed["revision"], QWEN38_REVISION);
    assert_eq!(observed["metadata_bytes_read"], 150872);
    assert_eq!(observed["tensor_payload_bytes_not_read"], BF16_TENSOR_BYTES);
    assert_eq!(observed["shards"].as_object().unwrap().len(), 18);
    let mut validator = ShapeCheck::new();
    validator.config(&observed["config"], false).unwrap();
    for (name, v) in observed["tensors"].as_object().unwrap() {
        let shape = v["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|n| n.as_u64().unwrap())
            .collect::<Vec<_>>();
        validator
            .tensor(name, v["dtype"].as_str().unwrap(), &shape)
            .unwrap();
    }
    validator.complete().unwrap();
    assert_eq!(validator.checked, EXPLICIT_TENSOR_COUNT);
}
