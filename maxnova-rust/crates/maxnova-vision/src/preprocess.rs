//! Zero-Python native image decoding, Qwen2/3/4-VL smart resize, and `VIMG` patchify.

use anyhow::{bail, Context, Result};
use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use image::imageops::FilterType;
use image::RgbImage;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::Path;

pub const VIMG_MAGIC: u32 = 0x5649_4D31; // "VIM1" LE
pub const VIMG_PATCH_SIZE: usize = 16;
pub const VIMG_TEMPORAL_SIZE: usize = 2;
pub const VIMG_MERGE_SIZE: usize = 2;
/// Floats per merged patch: temporal(2) * merge_h(2) * merge_w(2) * channels(3) * patch_h(16) * patch_w(16) / (2*2) = 1536
pub const VIMG_FLOATS_PER_PATCH: usize = 1536;

/// Resolve named (`low`/`std`/`high`) or numeric (`512`/`768`/`1024`/`1280`/`1536`) resolution tier to max edge px.
pub fn resolve_tier_px(tier: &str) -> u32 {
    let t = tier.trim().to_ascii_lowercase();
    match t.as_str() {
        "low" => 384,
        "std" | "standard" | "medium" | "" => 768,
        "high" => 1024,
        "ultra" => 1536,
        other => other.parse::<u32>().unwrap_or(768).clamp(64, 1536),
    }
}

/// Compute SHA-256 hex digest of arbitrary bytes.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

/// Load raw image bytes from a `data:` URI, `file://` URI, raw base64 string, or local file path.
pub fn load_image_source(src: &str) -> Result<Vec<u8>> {
    let s = src.trim();
    if s.is_empty() {
        bail!("empty image source");
    }
    if let Some(rest) = s.strip_prefix("data:") {
        let (header, payload) = rest
            .split_once(',')
            .context("invalid data URI (missing comma)")?;
        if header.to_ascii_lowercase().contains(";base64") {
            let cleaned: String = payload.chars().filter(|c| !c.is_whitespace()).collect();
            return BASE64
                .decode(cleaned)
                .context("failed to decode base64 data URI");
        }
        return Ok(payload.as_bytes().to_vec());
    }
    if let Some(mut local) = s.strip_prefix("file://").map(|x| x.to_string()) {
        if cfg!(windows) && local.starts_with('/') && local.as_bytes().get(2) == Some(&b':') {
            local.remove(0);
        }
        return fs::read(&local).with_context(|| format!("read image file {}", local));
    }
    let p = Path::new(s);
    if p.is_file() {
        return fs::read(p).with_context(|| format!("read image file {}", p.display()));
    }
    // Try raw base64 fallback
    if s.len() >= 16 && !s.contains(' ') && !s.contains('\\') {
        let cleaned: String = s.chars().filter(|c| !c.is_whitespace()).collect();
        if let Ok(raw) = BASE64.decode(cleaned) {
            if !raw.is_empty() {
                return Ok(raw);
            }
        }
    }
    bail!("unsupported or missing image source: {}", &s[..s.len().min(80)])
}

/// Decode PNG / JPEG / WebP / BMP / GIF raw bytes into an RGB8 image (zero Python / PIL).
pub fn decode_image_rgb(raw: &[u8]) -> Result<RgbImage> {
    let img = image::load_from_memory(raw).context("failed to decode image bytes")?;
    Ok(img.to_rgb8())
}

/// Aspect-ratio preserving Qwen2-VL / Qwen3-VL / Qwen4-VL smart resize.
/// Uses `factor=32` (`patch=16 * merge=2`) for Qwen3/4-VL or `factor=28` (`patch=14 * merge=2`) for Qwen2-VL.
/// Returns `(out_w, out_h, nx, ny)` where `nx = out_w / factor`, `ny = out_h / factor`.
pub fn smart_resize(
    width: u32,
    height: u32,
    max_px: u32,
    min_px: u32,
    factor: u32,
) -> Result<(u32, u32, u32, u32)> {
    if width == 0 || height == 0 {
        bail!("invalid image dimensions {}x{}", width, height);
    }
    let factor = factor.max(1);
    let max_side = factor.max((max_px / factor) * factor);
    let min_side = factor.max(max_side.min((min_px / factor) * factor));
    let long_side = width.max(height);
    let scale = if long_side > max_side {
        max_side as f64 / long_side as f64
    } else if long_side < min_side {
        min_side as f64 / long_side as f64
    } else {
        1.0
    };
    let mut out_w = factor.max((((width as f64 * scale) / factor as f64).round() as u32) * factor);
    let mut out_h = factor.max((((height as f64 * scale) / factor as f64).round() as u32) * factor);
    if out_w > max_side {
        out_w = max_side;
    }
    if out_h > max_side {
        out_h = max_side;
    }
    Ok((out_w, out_h, out_w / factor, out_h / factor))
}

/// Deterministic RGB summary statistics (matches `nova_vision.py::summarize_rgb_features`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisualStats {
    pub width: u32,
    pub height: u32,
    pub mean_rgb: [f32; 3],
    pub brightness: f32,
    pub contrast: f32,
    pub edge_density: f32,
    pub dominant_tone: String,
}

pub fn summarize_rgb_features(img: &RgbImage) -> VisualStats {
    let (w, h) = img.dimensions();
    let n = (w as f64 * h as f64).max(1.0);
    let mut sum_r = 0.0f64;
    let mut sum_g = 0.0f64;
    let mut sum_b = 0.0f64;
    let mut luma = Vec::with_capacity((w * h) as usize);
    let mut sum_l = 0.0f64;

    for p in img.pixels() {
        let r = p[0] as f64 / 255.0;
        let g = p[1] as f64 / 255.0;
        let b = p[2] as f64 / 255.0;
        sum_r += r;
        sum_g += g;
        sum_b += b;
        let y = 0.299 * r + 0.587 * g + 0.114 * b;
        sum_l += y;
        luma.push(y as f32);
    }

    let mr = (sum_r / n) as f32;
    let mg = (sum_g / n) as f32;
    let mb = (sum_b / n) as f32;
    let bright = (sum_l / n) as f32;
    let var: f64 = luma.iter().map(|&y| {
        let d = y as f64 - (sum_l / n);
        d * d
    }).sum::<f64>() / n;
    let contrast = var.sqrt() as f32;

    let mut gx = 0.0f64;
    if w > 1 {
        for y in 0..h as usize {
            for x in 0..(w as usize - 1) {
                gx += (luma[y * w as usize + x + 1] - luma[y * w as usize + x]).abs() as f64;
            }
        }
        gx /= (h as f64) * ((w - 1) as f64);
    }
    let mut gy = 0.0f64;
    if h > 1 {
        for y in 0..(h as usize - 1) {
            for x in 0..w as usize {
                gy += (luma[(y + 1) * w as usize + x] - luma[y * w as usize + x]).abs() as f64;
            }
        }
        gy /= ((h - 1) as f64) * (w as f64);
    }
    let edge = (0.5 * (gx + gy)) as f32;

    let max_c = mr.max(mg).max(mb);
    let min_c = mr.min(mg).min(mb);
    let tone = if max_c - min_c < 0.05 {
        "偏灰/中性"
    } else if mr >= mg && mr >= mb {
        "偏暖红/橙"
    } else if mg >= mr && mg >= mb {
        "偏绿"
    } else {
        "偏冷蓝"
    };

    let r3 = |x: f32| (x * 1000.0).round() / 1000.0;
    let r4 = |x: f32| (x * 10000.0).round() / 10000.0;
    VisualStats {
        width: w,
        height: h,
        mean_rgb: [r3(mr), r3(mg), r3(mb)],
        brightness: r3(bright),
        contrast: r3(contrast),
        edge_density: r4(edge),
        dominant_tone: tone.to_string(),
    }
}

/// Output of Qwen3/4-VL `VIMG` patchification.
#[derive(Debug, Clone)]
pub struct VimgPatches {
    pub grid_t: u32,
    pub grid_h: u32,
    pub grid_w: u32,
    /// Number of merged visual tokens `(grid_h / 2) * (grid_w / 2)`.
    pub n_img: usize,
    pub width: u32,
    pub height: u32,
    /// Normalized `(rgb/255 - 0.5) / 0.5` fp32 patch tensor in exact `VIMG` layout.
    pub data: Vec<f32>,
    /// SHA-256 hex of the original input image bytes.
    pub sha256_hex: String,
    pub visual_stats: VisualStats,
}

impl VimgPatches {
    /// Pack into exact `VIMG` binary wire frame (`0x56494D31` LE + `u32 n_patches` + `u64 payload_bytes` + fp32 payload).
    pub fn pack_vimg_frame(&self) -> Vec<u8> {
        let n_floats = self.data.len();
        let n_patches = (n_floats / VIMG_FLOATS_PER_PATCH) as u32;
        let payload_bytes = (n_floats * 4) as u64;
        let mut out = Vec::with_capacity(16 + n_floats * 4);
        out.extend_from_slice(&VIMG_MAGIC.to_le_bytes());
        out.extend_from_slice(&n_patches.to_le_bytes());
        out.extend_from_slice(&payload_bytes.to_le_bytes());
        for &f in &self.data {
            out.extend_from_slice(&f.to_le_bytes());
        }
        out
    }
}

/// Decode, smart-resize (`factor=32`, Catmull-Rom bicubic), normalize (`mean=0.5, std=0.5`),
/// and patchify into exact Qwen3/4-VL `VIMG` layout:
/// `(gh/2, gw/2, merge_h=2, merge_w=2, c=3, t=2, ph=16, pw=16)`.
pub fn preprocess_and_patchify_vimg(src: &str, max_px: u32) -> Result<VimgPatches> {
    let raw = load_image_source(src)?;
    patchify_image_bytes_vimg(&raw, max_px)
}

/// Same as `preprocess_and_patchify_vimg`, starting from already-loaded image bytes.
pub fn patchify_image_bytes_vimg(raw: &[u8], max_px: u32) -> Result<VimgPatches> {
    let digest = sha256_hex(raw);
    let rgb = decode_image_rgb(raw)?;
    let (orig_w, orig_h) = rgb.dimensions();
    let stats = summarize_rgb_features(&rgb);

    let factor = (VIMG_PATCH_SIZE * VIMG_MERGE_SIZE) as u32; // 32
    let (nw, nh, _nx, _ny) = smart_resize(orig_w, orig_h, max_px, 64, factor)?;

    let resized = if nw != orig_w || nh != orig_h {
        image::imageops::resize(&rgb, nw, nh, FilterType::CatmullRom)
    } else {
        rgb
    };

    let gh = (nh as usize) / VIMG_PATCH_SIZE;
    let gw = (nw as usize) / VIMG_PATCH_SIZE;
    let mh_blocks = gh / VIMG_MERGE_SIZE;
    let mw_blocks = gw / VIMG_MERGE_SIZE;
    let n_img = mh_blocks * mw_blocks;

    // Total elements: mh_blocks * mw_blocks * 2 * 2 * 3 * 2 * 16 * 16
    let total = mh_blocks * mw_blocks * 2 * 2 * 3 * VIMG_TEMPORAL_SIZE * VIMG_PATCH_SIZE * VIMG_PATCH_SIZE;
    let mut data = Vec::with_capacity(total);
    let buf = resized.as_raw();
    let stride_w = nw as usize;

    for by in 0..mh_blocks {
        for bx in 0..mw_blocks {
            for my in 0..VIMG_MERGE_SIZE {
                for mx in 0..VIMG_MERGE_SIZE {
                    let y0 = (by * VIMG_MERGE_SIZE + my) * VIMG_PATCH_SIZE;
                    let x0 = (bx * VIMG_MERGE_SIZE + mx) * VIMG_PATCH_SIZE;
                    for c in 0..3 {
                        for _t in 0..VIMG_TEMPORAL_SIZE {
                            for py in 0..VIMG_PATCH_SIZE {
                                let row_off = (y0 + py) * stride_w;
                                for px in 0..VIMG_PATCH_SIZE {
                                    let val = buf[(row_off + x0 + px) * 3 + c] as f32;
                                    // (val / 255.0 - 0.5) / 0.5 == (val / 127.5) - 1.0
                                    data.push((val / 255.0 - 0.5) / 0.5);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(VimgPatches {
        grid_t: 1,
        grid_h: gh as u32,
        grid_w: gw as u32,
        n_img,
        width: nw,
        height: nh,
        data,
        sha256_hex: digest,
        visual_stats: stats,
    })
}

/// Extract image URLs/data-URIs from OpenAI multi-part chat messages.
pub fn extract_images_from_messages(messages: &[serde_json::Value]) -> Vec<String> {
    let mut urls = Vec::new();
    for m in messages {
        let Some(arr) = m.get("content").and_then(|v| v.as_array()) else {
            continue;
        };
        for item in arr {
            let Some(obj) = item.as_object() else {
                continue;
            };
            let itype = obj
                .get("type")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if matches!(itype.as_str(), "image_url" | "input_image") {
                if let Some(iu) = obj.get("image_url").or_else(|| obj.get("url")) {
                    if let Some(s) = iu.as_str() {
                        if !s.is_empty() {
                            urls.push(s.to_string());
                        }
                    } else if let Some(s) = iu.get("url").and_then(|v| v.as_str()) {
                        if !s.is_empty() {
                            urls.push(s.to_string());
                        }
                    }
                }
            }
        }
    }
    urls
}
