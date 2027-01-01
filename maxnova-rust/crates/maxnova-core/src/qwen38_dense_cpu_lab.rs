//! Small synthetic Qwen3.5-style dense CPU chain for the Qwen3.8-27B
//! integration lab. One complete GDN decoder block and one complete GQA block.
//! No production loader, model payload, GPU code, sampling, or API routing.
//! All weights are procedural tiny floats. F32 chain; independent F64 reference
//! resides in the test module. This is not a model or full architecture pass.
use crate::qwen38_shape_adapter::{causal_gqa_step, recurrent_head_step, split_q_gate};
use anyhow::{ensure, Result};
use serde::Serialize;

const H: usize = 8;
const FF: usize = 12;
const VOCAB: usize = 17;
const KH: usize = 2;
const VH: usize = 6; // same 3:1 value-to-key grouping as actual 48:16
const KD: usize = 4;
const VD: usize = 4;
const K_WIDTH: usize = KH * KD;
const V_WIDTH: usize = VH * VD;
const CONV_WIDTH: usize = 2 * K_WIDTH + V_WIDTH;
const CONV_K: usize = 4;
const QH: usize = 6;
const KVH: usize = 1; // same 6:1 Q:KV grouping as actual 24:4
const HD: usize = 16;
const ROT: usize = HD / 4;
const Q_WIDTH: usize = QH * HD;
const KV_WIDTH: usize = KVH * HD;
const LIMIT: usize = 32;
const EPS: f32 = 1e-6;
const THETA: f32 = 10_000_000.;

#[derive(Clone)]
struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f32>,
}
impl Matrix {
    fn make(rows: usize, cols: usize, r: &mut Generator, scale: f32) -> Self {
        Self {
            rows,
            cols,
            data: r.vec(rows * cols, scale),
        }
    }
    fn dot(&self, x: &[f32]) -> Result<Vec<f32>> {
        ensure!(x.len() == self.cols, "matrix input width mismatch");
        let o = self
            .data
            .chunks_exact(self.cols)
            .map(|row| row.iter().zip(x).map(|(w, a)| w * a).sum::<f32>())
            .collect::<Vec<_>>();
        ensure!(
            o.len() == self.rows && finite(&o),
            "nonfinite or malformed matrix result"
        );
        Ok(o)
    }
    fn row(&self, i: usize) -> Result<Vec<f32>> {
        ensure!(i < self.rows, "synthetic token ID out of range");
        Ok(self.data[i * self.cols..(i + 1) * self.cols].to_vec())
    }
}
struct Generator(u64);
impl Generator {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let n = ((self.0 >> 40) as u32) as f32 / 16777215.;
        n * 2. - 1.
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next() * scale).collect()
    }
}
#[derive(Clone)]
struct DenseBlock {
    input_norm: Vec<f32>,
    post_norm: Vec<f32>,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
}
impl DenseBlock {
    fn new(r: &mut Generator) -> Self {
        Self {
            input_norm: r.vec(H, 0.08),
            post_norm: r.vec(H, 0.08),
            gate: Matrix::make(FF, H, r, 0.32),
            up: Matrix::make(FF, H, r, 0.33),
            down: Matrix::make(H, FF, r, 0.31),
        }
    }
    fn finish(&self, residual: &[f32], mixed: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        let attn_res = residual_add(residual, mixed)?;
        let post = zero_centered_rms(&attn_res, &self.post_norm)?;
        let g = self.gate.dot(&post)?;
        let u = self.up.dot(&post)?;
        let mid = g
            .iter()
            .zip(&u)
            .map(|(&a, &b)| silu(a) * b)
            .collect::<Vec<_>>();
        let ffn = self.down.dot(&mid)?;
        Ok((attn_res.clone(), residual_add(&attn_res, &ffn)?))
    }
}
#[derive(Clone)]
struct Gdn {
    dense: DenseBlock,
    qkv: Matrix,
    z: Matrix,
    b: Matrix,
    a: Matrix,
    conv: Vec<f32>,
    dt_bias: Vec<f32>,
    a_log: Vec<f32>,
    norm: Vec<f32>,
    out: Matrix,
}
#[derive(Clone)]
struct Gqa {
    dense: DenseBlock,
    q_gate: Matrix,
    k: Matrix,
    v: Matrix,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    out: Matrix,
}
#[derive(Clone)]
struct Weights {
    emb: Matrix,
    gdn: Gdn,
    gqa: Gqa,
    final_norm: Vec<f32>,
    head: Matrix,
}
impl Weights {
    fn new(seed: u64) -> Self {
        let mut r = Generator(seed);
        let emb = Matrix::make(VOCAB, H, &mut r, 0.6);
        let gdn = Gdn {
            dense: DenseBlock::new(&mut r),
            qkv: Matrix::make(CONV_WIDTH, H, &mut r, 0.4),
            z: Matrix::make(V_WIDTH, H, &mut r, 0.31),
            b: Matrix::make(VH, H, &mut r, 0.2),
            a: Matrix::make(VH, H, &mut r, 0.23),
            conv: r.vec(CONV_WIDTH * CONV_K, 0.65),
            dt_bias: r.vec(VH, 0.2),
            a_log: r.vec(VH, 0.3),
            norm: r.vec(VD, 0.1).into_iter().map(|w| 1. + w).collect(),
            out: Matrix::make(H, V_WIDTH, &mut r, 0.29),
        };
        let gqa = Gqa {
            dense: DenseBlock::new(&mut r),
            q_gate: Matrix::make(2 * Q_WIDTH, H, &mut r, 0.32),
            k: Matrix::make(KV_WIDTH, H, &mut r, 0.34),
            v: Matrix::make(KV_WIDTH, H, &mut r, 0.36),
            q_norm: r.vec(HD, 0.07),
            k_norm: r.vec(HD, 0.07),
            out: Matrix::make(H, Q_WIDTH, &mut r, 0.11),
        };
        Self {
            emb,
            gdn,
            gqa,
            final_norm: r.vec(H, 0.08),
            head: Matrix::make(VOCAB, H, &mut r, 0.36),
        }
    }
}
#[derive(Clone, Debug, PartialEq)]
struct State {
    position: usize,
    conv: Vec<f32>,
    recurrent: Vec<f32>,
    keys: Vec<f32>,
    values: Vec<f32>,
}
impl State {
    fn new() -> Self {
        Self {
            position: 0,
            conv: vec![0.; CONV_WIDTH * CONV_K],
            recurrent: vec![0.; VH * KD * VD],
            keys: vec![],
            values: vec![],
        }
    }
    fn consistent(&self) -> bool {
        self.position <= LIMIT
            && self.keys.len() == self.position * KV_WIDTH
            && self.values.len() == self.keys.len()
            && self.conv.len() == CONV_WIDTH * CONV_K
            && self.recurrent.len() == VH * KD * VD
            && finite(&self.conv)
            && finite(&self.recurrent)
            && finite(&self.keys)
            && finite(&self.values)
    }
}
fn finite(x: &[f32]) -> bool {
    x.iter().all(|v| v.is_finite())
}
fn sigmoid(x: f32) -> f32 {
    if x >= 0. {
        1. / (1. + (-x).exp())
    } else {
        let e = x.exp();
        e / (1. + e)
    }
}
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}
fn softplus(x: f32) -> f32 {
    x.max(0.) + (-x.abs()).exp().ln_1p()
}
fn residual_add(x: &[f32], y: &[f32]) -> Result<Vec<f32>> {
    ensure!(
        x.len() == y.len() && !x.is_empty(),
        "residual width mismatch"
    );
    let r = x.iter().zip(y).map(|(a, b)| a + b).collect::<Vec<_>>();
    ensure!(finite(&r), "nonfinite residual");
    Ok(r)
}
/// Qwen3.5 zero-centered RMSNorm, not conventional RMSNorm(w).
fn zero_centered_rms(x: &[f32], w: &[f32]) -> Result<Vec<f32>> {
    ensure!(!x.is_empty() && x.len() == w.len(), "RMS norm width");
    let inv = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + EPS)
        .sqrt()
        .recip();
    let r = x
        .iter()
        .zip(w)
        .map(|(a, b)| a * inv * (1. + b))
        .collect::<Vec<_>>();
    ensure!(finite(&r), "nonfinite RMS");
    Ok(r)
}
/// GDN head gate uses ordinary scale weight after norm then SiLU(z), no +1.
fn gated_rms(x: &[f32], w: &[f32], z: &[f32]) -> Result<Vec<f32>> {
    ensure!(
        !x.is_empty() && x.len() == w.len() && x.len() == z.len(),
        "gated norm width"
    );
    let inv = (x.iter().map(|a| a * a).sum::<f32>() / x.len() as f32 + EPS)
        .sqrt()
        .recip();
    let y = x
        .iter()
        .zip(w)
        .zip(z)
        .map(|((&a, &b), &c)| a * inv * b * silu(c))
        .collect::<Vec<_>>();
    ensure!(finite(&y), "nonfinite gated RMS");
    Ok(y)
}
fn l2(x: &[f32]) -> Vec<f32> {
    let inv = (x.iter().map(|a| a * a).sum::<f32>() + EPS).sqrt().recip();
    x.iter().map(|a| a * inv).collect()
}
/// Text-only equal-axis mRoPE reduction, rotate first 25% with split halves.
/// No image/video position handling. Never rotates cached values or the tail.
fn text_rotary(x: &mut [f32], pos: usize) {
    for j in 0..ROT / 2 {
        let a = pos as f32 * THETA.powf(-2. * j as f32 / ROT as f32);
        let (s, c) = a.sin_cos();
        let r = x[j];
        let i = x[j + ROT / 2];
        x[j] = r * c - i * s;
        x[j + ROT / 2] = i * c + r * s;
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TinyStep {
    pub position: usize,
    pub token: u32,
    pub gdn_attention_residual: Vec<f32>,
    pub gdn_layer_output: Vec<f32>,
    pub gqa_attention_residual: Vec<f32>,
    pub gqa_layer_output: Vec<f32>,
    pub final_hidden: Vec<f32>,
    pub logits: Vec<f32>,
    pub stage: &'static str,
    pub loadable: bool,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LabStateReceipt {
    pub processed: usize,
    pub convolution_elements: usize,
    pub recurrence_elements: usize,
    pub key_elements: usize,
    pub value_elements: usize,
}
/// A self-contained two-block synthetic lab. No API taking model path/weights.
/// Bounded to 32 positions/17 IDs, always returns loadable=false.
pub struct TinyQwenDenseLab {
    weights: Weights,
    state: State,
}
impl TinyQwenDenseLab {
    pub fn synthetic(seed: u64) -> Self {
        Self {
            weights: Weights::new(seed),
            state: State::new(),
        }
    }
    pub fn reset(&mut self) {
        self.state = State::new();
    }
    pub fn receipt(&self) -> LabStateReceipt {
        LabStateReceipt {
            processed: self.state.position,
            convolution_elements: self.state.conv.len(),
            recurrence_elements: self.state.recurrent.len(),
            key_elements: self.state.keys.len(),
            value_elements: self.state.values.len(),
        }
    }
    pub fn step(&mut self, token: u32) -> Result<TinyStep> {
        let out = self.run_tokens(&[token])?;
        Ok(out.into_iter().next().expect("one checked step"))
    }
    /// Sequential canonical execution (not a vectorized/chunk GPU prefill).
    /// Whole batch is transactionally committed, so invalid IDs/errors cannot
    /// leave partially advanced convolution/recurrent/KV/position state.
    pub fn run_tokens(&mut self, tokens: &[u32]) -> Result<Vec<TinyStep>> {
        ensure!(self.state.consistent(), "invalid starting state");
        ensure!(
            !tokens.is_empty()
                && tokens.len() <= LIMIT - self.state.position
                && tokens.iter().all(|&t| (t as usize) < VOCAB),
            "synthetic context / token range"
        );
        let mut candidate = self.state.clone();
        let mut outputs = Vec::with_capacity(tokens.len());
        for &t in tokens {
            outputs.push(one_step(&self.weights, &mut candidate, t)?);
        }
        self.state = candidate;
        Ok(outputs)
    }
}
fn one_step(w: &Weights, s: &mut State, token: u32) -> Result<TinyStep> {
    ensure!(s.consistent() && s.position < LIMIT, "invalid lab state");
    let x = w.emb.row(token as usize)?;
    // Complete GDN block: input RMS, four projections, causal depthwise
    // conv activation and grouped recurrence, gated norm, output projection,
    // residual and dense SiLU gated FFN with another norm/residual.
    let g = &w.gdn;
    let xn = zero_centered_rms(&x, &g.dense.input_norm)?;
    let mixed = g.qkv.dot(&xn)?;
    let z = g.z.dot(&xn)?;
    let a = g.a.dot(&xn)?;
    let b = g.b.dot(&xn)?;
    let mut convolved = vec![0.; CONV_WIDTH];
    for c in 0..CONV_WIDTH {
        let start = c * CONV_K;
        let hist = &mut s.conv[start..start + CONV_K];
        hist.copy_within(1.., 0);
        hist[CONV_K - 1] = mixed[c];
        convolved[c] = silu(
            hist.iter()
                .zip(&g.conv[start..start + CONV_K])
                .map(|(h, k)| h * k)
                .sum(),
        );
    }
    let (q, k, v) = (
        &convolved[..K_WIDTH],
        &convolved[K_WIDTH..2 * K_WIDTH],
        &convolved[2 * K_WIDTH..],
    );
    let mut heads = Vec::with_capacity(V_WIDTH);
    for h in 0..VH {
        let kh = h / (VH / KH);
        let kh0 = kh * KD;
        let vh0 = h * VD;
        let qh = l2(&q[kh0..kh0 + KD]);
        let key = l2(&k[kh0..kh0 + KD]);
        let lo = h * KD * VD;
        let rec = recurrent_head_step(
            &qh,
            &key,
            &v[vh0..vh0 + VD],
            -g.a_log[h].exp() * softplus(a[h] + g.dt_bias[h]),
            sigmoid(b[h]),
            &mut s.recurrent[lo..lo + KD * VD],
        )?;
        heads.extend(gated_rms(&rec, &g.norm, &z[vh0..vh0 + VD])?);
    }
    let g_out = g.out.dot(&heads)?;
    let (gdn_attention_residual, gdn_layer_output) = g.dense.finish(&x, &g_out)?;
    // Complete full-attention block with per-head Q/gate separation, q/k
    // norms, text rotary, append-only KV and causal softmax + gate.
    let f = &w.gqa;
    let fnorm = zero_centered_rms(&gdn_layer_output, &f.dense.input_norm)?;
    let (mut q, gate) = split_q_gate(&f.q_gate.dot(&fnorm)?, QH, HD)?;
    let mut key = f.k.dot(&fnorm)?;
    let value = f.v.dot(&fnorm)?;
    for h in q.chunks_exact_mut(HD) {
        let mut n = zero_centered_rms(h, &f.q_norm)?;
        text_rotary(&mut n, s.position);
        h.copy_from_slice(&n);
    }
    for h in key.chunks_exact_mut(HD) {
        let mut n = zero_centered_rms(h, &f.k_norm)?;
        text_rotary(&mut n, s.position);
        h.copy_from_slice(&n);
    }
    s.keys.extend_from_slice(&key);
    s.values.extend_from_slice(&value);
    let out = causal_gqa_step(&q, &gate, &s.keys, &s.values, QH, KVH, HD, s.position)?;
    let out = f.out.dot(&out)?;
    let (gqa_attention_residual, gqa_layer_output) = f.dense.finish(&gdn_layer_output, &out)?;
    let final_hidden = zero_centered_rms(&gqa_layer_output, &w.final_norm)?;
    let logits = w.head.dot(&final_hidden)?;
    let position = s.position;
    s.position += 1;
    ensure!(s.consistent(), "nonfinite/incorrect lab state after step");
    Ok(TinyStep {
        position,
        token,
        gdn_attention_residual,
        gdn_layer_output,
        gqa_attention_residual,
        gqa_layer_output,
        final_hidden,
        logits,
        stage: "synthetic_two_block_cpu_only",
        loadable: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    // Independent f64 mathematical oracle. Same tiny exact f32 weight values,
    // separate formulas/storage/projection/conv/recurrence/attention: no calls to
    // native chain functions or the scalar GDN/GQA helpers.
    struct RefState {
        frames: Vec<Vec<f64>>,
        rec: Vec<f64>,
        keys: Vec<Vec<f64>>,
        vals: Vec<Vec<f64>>,
    }
    impl RefState {
        fn new() -> Self {
            Self {
                frames: vec![],
                rec: vec![0.; VH * KD * VD],
                keys: vec![],
                vals: vec![],
            }
        }
    }
    fn mat(w: &Matrix, x: &[f64]) -> Vec<f64> {
        (0..w.rows)
            .map(|i| {
                let mut v = 0.;
                for j in 0..w.cols {
                    v += f64::from(w.data[i * w.cols + j]) * x[j];
                }
                v
            })
            .collect()
    }
    fn norm(x: &[f64], offset: &[f32]) -> Vec<f64> {
        let mag = (x.iter().map(|t| t.powi(2)).sum::<f64>() / x.len() as f64 + 1e-6).powf(-0.5);
        (0..x.len())
            .map(|i| x[i] * (1. + f64::from(offset[i])) * mag)
            .collect()
    }
    fn logistic(x: f64) -> f64 {
        (-x).exp().mul_add(1., 1.).recip()
    }
    fn add(a: &[f64], b: &[f64]) -> Vec<f64> {
        a.iter().zip(b).map(|(x, y)| x + y).collect()
    }
    fn block(w: &DenseBlock, x: &[f64], mixed: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let r = add(x, mixed);
        let n = norm(&r, &w.post_norm);
        let (g, u) = (mat(&w.gate, &n), mat(&w.up, &n));
        let mid = (0..FF)
            .map(|i| g[i] * u[i] * logistic(g[i]))
            .collect::<Vec<_>>();
        let y = add(&r, &mat(&w.down, &mid));
        (r, y)
    }
    fn normalized_l2(v: &[f64]) -> Vec<f64> {
        let div = (v.iter().map(|t| t.powi(2)).sum::<f64>() + 1e-6).sqrt();
        v.iter().map(|t| t / div).collect()
    }
    fn rotary(x: &mut [f64], position: usize) {
        let temp = x[..ROT].to_vec();
        for i in 0..ROT {
            let freq = 10_000_000f64.powf(-((i % (ROT / 2)) as f64) * 2. / ROT as f64);
            let angle = freq * position as f64;
            let rotated = if i < ROT / 2 {
                -temp[i + ROT / 2]
            } else {
                temp[i - ROT / 2]
            };
            x[i] = temp[i] * angle.cos() + rotated * angle.sin();
        }
    }
    fn conv_tail(s: &RefState) -> Vec<f64> {
        let mut out = vec![];
        for c in 0..CONV_WIDTH {
            for j in 0..CONV_K {
                let frame = s.frames.len() as isize - CONV_K as isize + j as isize;
                out.push(if frame < 0 {
                    0.
                } else {
                    s.frames[frame as usize][c]
                });
            }
        }
        out
    }
    struct RefStep {
        gdn_res: Vec<f64>,
        gdn: Vec<f64>,
        gqa_res: Vec<f64>,
        gqa: Vec<f64>,
        hidden: Vec<f64>,
        logits: Vec<f64>,
    }
    fn reference_step(w: &Weights, s: &mut RefState, id: u32) -> RefStep {
        let x = w.emb.data[(id as usize) * H..(id as usize + 1) * H]
            .iter()
            .copied()
            .map(f64::from)
            .collect::<Vec<_>>();
        let g = &w.gdn;
        let xn = norm(&x, &g.dense.input_norm);
        let mixed = mat(&g.qkv, &xn);
        let z = mat(&g.z, &xn);
        let a = mat(&g.a, &xn);
        let b = mat(&g.b, &xn);
        // Reference keeps entire projected-token history rather than shifting per-channel GPU layout.
        s.frames.push(mixed);
        let tail = conv_tail(s);
        let raw = (0..CONV_WIDTH)
            .map(|c| {
                let sum = (0..CONV_K)
                    .map(|j| tail[c * CONV_K + j] * f64::from(g.conv[c * CONV_K + j]))
                    .sum::<f64>();
                sum * logistic(sum)
            })
            .collect::<Vec<_>>();
        let mut y = vec![0.; V_WIDTH];
        for vh in 0..VH {
            let kh = vh / (VH / KH);
            let q = normalized_l2(&raw[kh * KD..(kh + 1) * KD]);
            let k = normalized_l2(&raw[K_WIDTH + kh * KD..K_WIDTH + (kh + 1) * KD]);
            let v = &raw[2 * K_WIDTH + vh * VD..2 * K_WIDTH + (vh + 1) * VD];
            let coeff = logistic(b[vh]);
            let log_g = -f64::from(g.a_log[vh]).exp()
                * (1. + (a[vh] + f64::from(g.dt_bias[vh])).exp()).ln();
            let decay = log_g.exp();
            let base = vh * KD * VD;
            let old = s.rec[base..base + KD * VD].to_vec();
            // Algebraically independent update: build prior-memory projection
            // on UNDECAYED state, then distribute decay into the closed form
            // S' = decay*(S - beta*k*k^T*S) + beta*k*v^T.
            let mut memory = vec![0.; VD];
            for j in 0..VD {
                for i in 0..KD {
                    memory[j] += k[i] * old[i * VD + j];
                }
            }
            let mut raw_y = vec![0.; VD];
            for i in 0..KD {
                for j in 0..VD {
                    let next =
                        decay * (old[i * VD + j] - coeff * k[i] * memory[j]) + coeff * k[i] * v[j];
                    s.rec[base + i * VD + j] = next;
                    raw_y[j] += q[i] * next / (KD as f64).sqrt();
                }
            }
            let div = (raw_y.iter().map(|v| v.powi(2)).sum::<f64>() / VD as f64 + 1e-6).sqrt();
            for j in 0..VD {
                let zg = z[vh * VD + j];
                y[vh * VD + j] = raw_y[j] / div * f64::from(g.norm[j]) * zg * logistic(zg);
            }
        }
        let (gdn_res, gdn) = block(&g.dense, &x, &mat(&g.out, &y));
        let f = &w.gqa;
        let xn = norm(&gdn, &f.dense.input_norm);
        let qg = mat(&f.q_gate, &xn);
        let kk = mat(&f.k, &xn);
        let vv = mat(&f.v, &xn);
        let mut keys = vec![];
        let position = s.keys.len();
        for head in 0..KVH {
            let mut key = norm(&kk[head * HD..(head + 1) * HD], &f.k_norm);
            rotary(&mut key, position);
            keys.extend(key);
        }
        s.keys.push(keys);
        s.vals.push(vv);
        let mut attention = vec![0.; Q_WIDTH];
        for head in 0..QH {
            let mut q = norm(&qg[head * 2 * HD..head * 2 * HD + HD], &f.q_norm);
            rotary(&mut q, position);
            let kv = head / (QH / KVH);
            let offset = kv * HD;
            let energy = s
                .keys
                .iter()
                .map(|key| {
                    q.iter()
                        .enumerate()
                        .map(|(j, x)| x * key[offset + j])
                        .sum::<f64>()
                        / (HD as f64).sqrt()
                })
                .collect::<Vec<_>>();
            let max = energy.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let e = energy.iter().map(|n| (n - max).exp()).collect::<Vec<_>>();
            let denom = e.iter().sum::<f64>();
            for j in 0..HD {
                let numerator = (0..e.len())
                    .map(|t| e[t] * s.vals[t][offset + j])
                    .sum::<f64>();
                attention[head * HD + j] = numerator / denom * logistic(qg[head * 2 * HD + HD + j]);
            }
        }
        let (gqa_res, gqa) = block(&f.dense, &gdn, &mat(&f.out, &attention));
        let hidden = norm(&gqa, &w.final_norm);
        let logits = mat(&w.head, &hidden);
        RefStep {
            gdn_res,
            gdn,
            gqa_res,
            gqa,
            hidden,
            logits,
        }
    }
    fn err(a: &[f32], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(&x, y)| (f64::from(x) - y).abs())
            .fold(0.0, f64::max)
    }
    fn flat(v: &[Vec<f64>]) -> Vec<f64> {
        v.iter().flat_map(|x| x.iter().copied()).collect()
    }
    fn softmax64(x: &[f64]) -> Vec<f64> {
        let max = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let z = x.iter().map(|v| (v - max).exp()).sum::<f64>();
        x.iter().map(|v| (v - max).exp() / z).collect()
    }
    #[test]
    fn native_two_layer_chain_against_independent_f64_every_stage_and_state() {
        let tokens = [1, 6, 4, 1, 8, 15, 2, 0, 16, 3, 3, 9];
        let mut maxes = [0.0f64; 10];
        let mut worst_kl = 0.0f64;
        for seed in [1, 42, 0x9a83b576] {
            let mut lab = TinyQwenDenseLab::synthetic(seed);
            let mut oracle = RefState::new();
            for (position, &id) in tokens.iter().enumerate() {
                let a = lab.step(id).unwrap();
                let b = reference_step(&lab.weights, &mut oracle, id);
                assert_eq!(a.position, position);
                assert_eq!(a.logits.len(), VOCAB);
                assert!(!a.loadable);
                let d = [
                    err(&a.gdn_attention_residual, &b.gdn_res),
                    err(&a.gdn_layer_output, &b.gdn),
                    err(&a.gqa_attention_residual, &b.gqa_res),
                    err(&a.gqa_layer_output, &b.gqa),
                    err(&a.final_hidden, &b.hidden),
                    err(&a.logits, &b.logits),
                    err(&lab.state.conv, &conv_tail(&oracle)),
                    err(&lab.state.recurrent, &oracle.rec),
                    err(&lab.state.keys, &flat(&oracle.keys)),
                    err(&lab.state.values, &flat(&oracle.vals)),
                ];
                for i in 0..d.len() {
                    maxes[i] = maxes[i].max(d[i]);
                }
                let p = softmax64(&b.logits);
                let q = softmax64(&a.logits.iter().map(|x| f64::from(*x)).collect::<Vec<_>>());
                worst_kl =
                    worst_kl.max(p.iter().zip(&q).map(|(p, q)| p * (p / q).ln()).sum::<f64>());
                assert!(
                    d.iter().all(|x| x.is_finite() && *x < 3e-5),
                    "seed={seed} pos={position} diffs={d:?}"
                );
            }
        }
        assert!(worst_kl < 1e-8);
        eprintln!("36 synthetic token steps; max_abs [gdn-attn,gdn-layer,gqa-attn,gqa-layer,final-norm,logits,conv,recurrence,K,V] = {maxes:?}; synthetic KL {worst_kl:.3e}");
    }
    #[test]
    fn chronological_run_and_split_prefix_are_identical_and_future_does_not_leak() {
        let ids = [1, 2, 3, 4, 5, 6];
        let mut all = TinyQwenDenseLab::synthetic(8);
        let canonical = all.run_tokens(&ids).unwrap();
        let mut chunks = TinyQwenDenseLab::synthetic(8);
        let first = chunks.run_tokens(&ids[..3]).unwrap();
        assert_eq!(first, &canonical[..3]);
        let second = chunks.run_tokens(&ids[3..]).unwrap();
        assert_eq!(second, &canonical[3..]);
        assert_eq!(chunks.state, all.state);
        let mut prefix = TinyQwenDenseLab::synthetic(8);
        assert_eq!(prefix.run_tokens(&[1, 2, 3]).unwrap(), &canonical[..3]);
        let changed = prefix.run_tokens(&[7, 8, 9]).unwrap();
        assert_ne!(changed[0].logits, canonical[3].logits);
    }
    #[test]
    fn history_matters_and_reset_restores_exact_state() {
        let mut a = TinyQwenDenseLab::synthetic(19);
        let start = a.step(4).unwrap();
        let with_history = a.run_tokens(&[5, 4]).unwrap().pop().unwrap();
        let mut b = TinyQwenDenseLab::synthetic(19);
        let alternate = b.run_tokens(&[9, 5, 4]).unwrap().pop().unwrap();
        let difference = with_history
            .logits
            .iter()
            .zip(&alternate.logits)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(difference > 1e-4, "history ignored");
        a.reset();
        assert_eq!(a.step(4).unwrap(), start);
        assert_eq!(
            a.receipt(),
            LabStateReceipt {
                processed: 1,
                convolution_elements: CONV_WIDTH * CONV_K,
                recurrence_elements: VH * KD * VD,
                key_elements: KV_WIDTH,
                value_elements: KV_WIDTH
            }
        );
    }
    #[test]
    fn error_does_not_commit_any_partial_layer_or_batch_state() {
        let mut lab = TinyQwenDenseLab::synthetic(3);
        lab.run_tokens(&[1, 2, 3]).unwrap();
        let before = lab.state.clone();
        assert!(lab.run_tokens(&[4, 17]).is_err());
        assert_eq!(lab.state, before);
        // Force a late (head projection) failure after both layers modified the
        // candidate state. Original committed convolution/recurrent/KV/position
        // MUST remain bit-identical.
        lab.weights.head.data[0] = f32::NAN;
        assert!(lab.step(4).is_err());
        assert_eq!(lab.state, before);
    }
    #[test]
    fn rms_modes_partial_rotary_and_context_limit() {
        let x = [1., -2.];
        let zero = [0., 0.];
        let ones = [1., 1.];
        let z = zero_centered_rms(&x, &zero).unwrap();
        let g = gated_rms(&x, &ones, &zero).unwrap();
        assert!(z[0] > 0. && z[1] < 0. && g == vec![0., 0.]); // sigmoid/SiLU gate differs
        let r = zero_centered_rms(&x, &ones).unwrap();
        assert_eq!(r, [2. * z[0], 2. * z[1]]);
        let mut x = (0..HD).map(|x| x as f32).collect::<Vec<_>>();
        let origin = x.clone();
        text_rotary(&mut x, 0);
        assert_eq!(x, origin);
        text_rotary(&mut x, 3);
        assert_ne!(x[..ROT], origin[..ROT]);
        assert_eq!(x[ROT..], origin[ROT..]);
        let mut lab = TinyQwenDenseLab::synthetic(2);
        lab.run_tokens(&[1; LIMIT]).unwrap();
        let before = lab.state.clone();
        assert!(lab.step(1).is_err());
        assert_eq!(lab.state, before);
    }
}
