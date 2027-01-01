use image::{ImageFormat, Rgb, RgbImage};
use maxnova_vision::{
    build_vision_status_json, extract_images_from_messages, inspect_mmproj,
    patchify_image_bytes_vimg, resolve_tier_px, sha256_hex, smart_resize, VisionCache,
    VIMG_FLOATS_PER_PATCH, VIMG_MAGIC,
};
use serde_json::json;
use std::io::Cursor;
use std::path::Path;

fn encode_rgb_png(img: &RgbImage) -> Vec<u8> {
    let mut buf = Cursor::new(Vec::new());
    img.write_to(&mut buf, ImageFormat::Png).expect("encode PNG");
    buf.into_inner()
}

fn encode_rgb_bmp(img: &RgbImage) -> Vec<u8> {
    let mut buf = Cursor::new(Vec::new());
    img.write_to(&mut buf, ImageFormat::Bmp).expect("encode BMP");
    buf.into_inner()
}

#[test]
fn smart_resize_factor_32_and_28() {
    assert_eq!(resolve_tier_px("low"), 384);
    assert_eq!(resolve_tier_px("std"), 768);
    assert_eq!(resolve_tier_px("high"), 1024);
    assert_eq!(resolve_tier_px("512"), 512);
    assert_eq!(resolve_tier_px("1280"), 1280);
    assert_eq!(resolve_tier_px("1536"), 1536);

    // Factor=32 (Qwen3/4-VL)
    let (w, h, nx, ny) = smart_resize(1920, 1080, 768, 64, 32).unwrap();
    assert_eq!(w % 32, 0);
    assert_eq!(h % 32, 0);
    assert!(w <= 768 && h <= 768);
    assert_eq!(nx, w / 32);
    assert_eq!(ny, h / 32);

    // Factor=28 (Qwen2-VL)
    let (w2, h2, nx2, ny2) = smart_resize(1000, 500, 560, 56, 28).unwrap();
    assert_eq!(w2 % 28, 0);
    assert_eq!(h2 % 28, 0);
    assert!(w2 <= 560 && h2 <= 560);
    assert_eq!(nx2, w2 / 28);
    assert_eq!(ny2, h2 / 28);
}

#[test]
fn vimg_patchify_dimensions_normalization_and_frame_header() {
    // Solid black (0, 0, 0) image -> all normalized values must be -1.0
    let black = RgbImage::from_pixel(64, 64, Rgb([0, 0, 0]));
    let black_png = encode_rgb_png(&black);
    let p_blk = patchify_image_bytes_vimg(&black_png, 768).unwrap();
    assert_eq!((p_blk.grid_t, p_blk.grid_h, p_blk.grid_w), (1, 4, 4));
    assert_eq!(p_blk.n_img, 4); // (4/2) * (4/2)
    // Total floats: 4 merged tokens * 4 subpatches * 3 channels * 2 temporal * 16 * 16 = 24576
    assert_eq!(p_blk.data.len(), 24576);
    assert!(p_blk.data.iter().all(|&v| (v - (-1.0)).abs() < 1e-6));

    // Solid white (255, 255, 255) BMP -> all normalized values must be +1.0
    let white = RgbImage::from_pixel(64, 64, Rgb([255, 255, 255]));
    let white_bmp = encode_rgb_bmp(&white);
    let p_wht = patchify_image_bytes_vimg(&white_bmp, 768).unwrap();
    assert!(p_wht.data.iter().all(|&v| (v - 1.0).abs() < 1e-6));

    // Pack VIMG binary frame
    let frame = p_blk.pack_vimg_frame();
    assert_eq!(frame.len(), 16 + p_blk.data.len() * 4);
    let magic = u32::from_le_bytes(frame[0..4].try_into().unwrap());
    let n_patches = u32::from_le_bytes(frame[4..8].try_into().unwrap());
    let payload_bytes = u64::from_le_bytes(frame[8..16].try_into().unwrap());
    assert_eq!(magic, VIMG_MAGIC);
    assert_eq!(n_patches as usize, p_blk.data.len() / VIMG_FLOATS_PER_PATCH);
    assert_eq!(payload_bytes as usize, p_blk.data.len() * 4);
}

#[test]
fn vision_cache_sha256_isolation_and_reuse() {
    let img_a = encode_rgb_png(&RgbImage::from_pixel(64, 64, Rgb([255, 0, 0])));
    let img_b = encode_rgb_png(&RgbImage::from_pixel(64, 64, Rgb([0, 0, 255])));
    assert_ne!(sha256_hex(&img_a), sha256_hex(&img_b));

    let cache = VisionCache::new(8);
    // First insert of A -> miss
    let r1 = cache.get_or_patchify(&img_a, 768, "model-a", true).unwrap();
    assert!(!r1.cached);
    // Repeat A -> hit
    let r2 = cache.get_or_patchify(&img_a, 768, "model-a", true).unwrap();
    assert!(r2.cached);
    assert_eq!(r1.patches.sha256_hex, r2.patches.sha256_hex);

    // Same-size different image B -> MUST miss (100% isolated!)
    let r3 = cache.get_or_patchify(&img_b, 768, "model-a", true).unwrap();
    assert!(!r3.cached);
    assert_ne!(r1.patches.sha256_hex, r3.patches.sha256_hex);

    // Same image A with different tier -> MUST miss
    let r4 = cache.get_or_patchify(&img_a, 1024, "model-a", true).unwrap();
    assert!(!r4.cached);

    // Same image A with different model -> MUST miss
    let r5 = cache.get_or_patchify(&img_a, 768, "model-b", true).unwrap();
    assert!(!r5.cached);
    assert_eq!(cache.len(), 4);
}

#[test]
fn extract_images_and_status_json() {
    let msgs = vec![json!({
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
            {"type": "input_image", "url": "file:///tmp/x.png"},
            {"type": "text", "text": "describe"}
        ]
    })];
    let urls = extract_images_from_messages(&msgs);
    assert_eq!(urls.len(), 2);

    let status = build_vision_status_json("", "std", None, &[], 12.34, [24, 24], 3, 2);
    assert!(status.get("available").is_some());
    assert!(status.get("backend").is_some());
    assert_eq!(status["resolution_tier"], "std");
    assert_eq!(status["max_edge_px"], 768);
    assert_eq!(status["cache_entries"], 2);

    let mmproj = Path::new(r"C:\AI-work\qwenox-models\mmproj-BF16.gguf");
    if mmproj.is_file() {
        let info = inspect_mmproj(mmproj);
        assert!(info.size_mb > 100.0);
        assert!(info.proj_dim.is_some());
    }
}

#[cfg(windows)]
#[test]
fn mp4_decoded_frame_rgb_ground_truth_fwd_rev_dist() {
    use maxnova_vision::media_decode::extract_video_keyframes;

    fn classify_center_rgb(w: u32, h: u32, rgb: &[u8]) -> &'static str {
        let cx = (w / 2) as usize;
        let cy = (h / 2) as usize;
        let idx = (cy * (w as usize) + cx) * 3;
        let (r, g, b) = (rgb[idx] as i32, rgb[idx + 1] as i32, rgb[idx + 2] as i32);
        if r > 170 && g > 170 && b < 90 {
            "yellow"
        } else if r > 110 && b > 140 && g < 100 {
            "purple"
        } else if r > 160 && g < 90 && b < 90 {
            "red"
        } else if g > 150 && r < 90 && b < 100 {
            "green"
        } else if b > 160 && r < 90 && g < 120 {
            "blue"
        } else {
            "other"
        }
    }

    let cases: [(&str, usize, &[&str]); 3] = [
        (
            r"C:\AI-work\MaxNova-v62-product-candidate\evidence\live-gpu-mn-r4-multimodal\fixture_video_3frames.mp4",
            3,
            &["red", "blue", "green"],
        ),
        (
            r"C:\AI-work\MaxNova-v62-product-candidate\evidence\live-gpu-mn-r4-multimodal\fixture_video_rev_3frames.mp4",
            3,
            &["green", "blue", "red"],
        ),
        (
            r"C:\AI-work\MaxNova-v62-product-candidate\evidence\live-gpu-mn-r4-multimodal\fixture_video_dist_2frames.mp4",
            2,
            &["yellow", "purple"],
        ),
    ];

    for (p, n, expected) in cases {
        if !Path::new(p).is_file() {
            continue;
        }
        let dec = extract_video_keyframes(p, n).expect("decode H.264 MP4 keyframes");
        assert_eq!(dec.frames.len(), expected.len(), "frame count mismatch for {p}");
        let got: Vec<&str> = dec
            .frames
            .iter()
            .map(|f| classify_center_rgb(f.width, f.height, &f.rgb24))
            .collect();
        assert_eq!(
            got.as_slice(),
            expected,
            "decoded RGB frame sequence mismatch for {p}: got={got:?} expected={expected:?}"
        );
    }
}
