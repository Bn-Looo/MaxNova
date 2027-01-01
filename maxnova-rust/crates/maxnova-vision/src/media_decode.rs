//! Native Windows Media Foundation video keyframe extraction & audio PCM/ASR decoding.
//! Zero external tools (no ffmpeg, no python); links built-in Windows mfplat/mfreadwrite.

use anyhow::{bail, ensure, Context, Result};
use base64::Engine as _;
use image::AnimationDecoder;
use serde::{Deserialize, Serialize};
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

#[derive(Debug, Clone)]
pub struct DecodedVideoFrame {
    pub width: u32,
    pub height: u32,
    pub timestamp_sec: f64,
    pub rgb24: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct DecodedVideo {
    pub duration_sec: f64,
    pub frames: Vec<DecodedVideoFrame>,
    pub decoder: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecodedAudioTranscript {
    pub duration_sec: f64,
    pub sample_rate: u32,
    pub channels: u16,
    pub rms_dbfs: f64,
    pub recognizer: String,
    pub transcript: String,
    pub confidence: f64,
}

struct TempMediaFile {
    path: PathBuf,
}

impl TempMediaFile {
    fn write_bytes(ext: &str, data: &[u8]) -> Result<Self> {
        let dir = std::env::temp_dir().join("maxnova-media-decode");
        std::fs::create_dir_all(&dir)?;
        let clean_ext: String = ext
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .take(8)
            .collect();
        let clean_ext = if clean_ext.is_empty() {
            "bin".to_string()
        } else {
            clean_ext.to_ascii_lowercase()
        };
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tid = std::process::id();
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let seq = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = dir.join(format!("mn-{tid}-{stamp}-{seq}.{clean_ext}"));
        std::fs::write(&path, data)?;
        Ok(Self { path })
    }
}

impl Drop for TempMediaFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn decode_media_source_bytes(source: &str, default_ext: &str, max_bytes: usize) -> Result<(Vec<u8>, String)> {
    let s = source.trim();
    ensure!(!s.is_empty(), "empty media source");
    if let Some(rest) = s.strip_prefix("data:") {
        let (meta, b64) = rest
            .split_once(',')
            .context("malformed data URI (missing comma)")?;
        ensure!(meta.ends_with(";base64"), "media data URI must be base64");
        let mime = meta.split(';').next().unwrap_or("").to_ascii_lowercase();
        let ext = match mime.as_str() {
            "video/mp4" => "mp4",
            "video/quicktime" => "mov",
            "video/x-msvideo" | "video/avi" => "avi",
            "video/x-ms-wmv" => "wmv",
            "video/webm" => "webm",
            "video/x-matroska" => "mkv",
            "image/gif" => "gif",
            "audio/wav" | "audio/x-wav" | "audio/wave" => "wav",
            "audio/mpeg" | "audio/mp3" => "mp3",
            "audio/mp4" | "audio/m4a" | "audio/aac" => "m4a",
            "audio/x-ms-wma" => "wma",
            "audio/ogg" => "ogg",
            "audio/flac" => "flac",
            _ => default_ext,
        };
        let clean: String = b64.chars().filter(|c| !c.is_whitespace()).collect();
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(clean.as_bytes())
            .context("invalid base64 media payload")?;
        ensure!(!bytes.is_empty() && bytes.len() <= max_bytes, "media payload size out of bounds");
        return Ok((bytes, ext.to_string()));
    }
    if s.starts_with("http://") || s.starts_with("https://") {
        bail!("remote HTTP/HTTPS media URLs are disabled for security; pass data URI or local file path");
    }
    let path_str = s.strip_prefix("file:///").or_else(|| s.strip_prefix("file://")).unwrap_or(s);
    let path = Path::new(path_str);
    ensure!(path.is_file(), "media file not found: {}", path.display());
    let meta = std::fs::metadata(path)?;
    ensure!(meta.len() > 0 && meta.len() <= max_bytes as u64, "media file size out of bounds");
    let bytes = std::fs::read(path)?;
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or(default_ext)
        .to_ascii_lowercase();
    Ok((bytes, ext))
}

fn decode_gif_frames(bytes: &[u8], max_frames: usize) -> Result<DecodedVideo> {
    let decoder = image::codecs::gif::GifDecoder::new(Cursor::new(bytes))
        .context("failed to open GIF decoder")?;
    let raw_frames = decoder.into_frames().collect_frames().context("failed to decode GIF frames")?;
    ensure!(!raw_frames.is_empty(), "GIF contains 0 frames");
    let mut times = Vec::with_capacity(raw_frames.len());
    let mut acc = 0.0_f64;
    for f in &raw_frames {
        times.push(acc);
        let (num, den) = f.delay().numer_denom_ms();
        let dt = if den == 0 { 0.1 } else { (num as f64 / den as f64) / 1000.0 };
        acc += dt.max(0.02);
    }
    let pick = raw_frames.len().min(max_frames.max(1));
    let mut out = Vec::with_capacity(pick);
    for i in 0..pick {
        let idx = if pick == 1 {
            0
        } else {
            ((i as f64) * ((raw_frames.len() - 1) as f64) / ((pick - 1) as f64)).round() as usize
        };
        let rgba = raw_frames[idx].buffer();
        let (w, h) = rgba.dimensions();
        let mut rgb = Vec::with_capacity((w as usize) * (h as usize) * 3);
        for px in rgba.pixels() {
            rgb.push(px[0]);
            rgb.push(px[1]);
            rgb.push(px[2]);
        }
        out.push(DecodedVideoFrame {
            width: w,
            height: h,
            timestamp_sec: times[idx],
            rgb24: rgb,
        });
    }
    Ok(DecodedVideo {
        duration_sec: acc,
        frames: out,
        decoder: "image-gif".into(),
    })
}

#[cfg(windows)]
extern "C" {
    fn mn_mf_extract_video_frames(
        path_w: *const u16,
        max_frames: i32,
        cb: extern "C" fn(u32, u32, f64, *const u8, usize, *mut std::ffi::c_void) -> i32,
        user_ctx: *mut std::ffi::c_void,
        out_duration_sec: *mut f64,
        err: *mut std::os::raw::c_char,
        err_cap: i32,
    ) -> i32;

    fn mn_mf_decode_audio_pcm16(
        path_w: *const u16,
        target_sr: i32,
        out_samples: *mut *mut i16,
        out_count: *mut usize,
        out_sr: *mut i32,
        out_ch: *mut i32,
        err: *mut std::os::raw::c_char,
        err_cap: i32,
    ) -> i32;

    fn mn_mf_free(p: *mut std::ffi::c_void);

    fn mn_sapi_probe_recognizer(out_id: *mut std::os::raw::c_char, out_cap: i32) -> i32;

    fn mn_sapi_transcribe_wav(
        wav_path: *const u16,
        out_text: *mut std::os::raw::c_char,
        out_cap: i32,
        out_conf: *mut f64,
        out_rec_id: *mut std::os::raw::c_char,
        rec_cap: i32,
        err: *mut std::os::raw::c_char,
        err_cap: i32,
    ) -> i32;
}

#[cfg(windows)]
extern "C" fn collect_video_frame_cb(
    width: u32,
    height: u32,
    timestamp_sec: f64,
    rgb24: *const u8,
    rgb24_len: usize,
    user_ctx: *mut std::ffi::c_void,
) -> i32 {
    if rgb24.is_null() || user_ctx.is_null() || rgb24_len != (width as usize) * (height as usize) * 3 {
        return -1;
    }
    let frames = unsafe { &mut *(user_ctx as *mut Vec<DecodedVideoFrame>) };
    let slice = unsafe { std::slice::from_raw_parts(rgb24, rgb24_len) };
    frames.push(DecodedVideoFrame {
        width,
        height,
        timestamp_sec,
        rgb24: slice.to_vec(),
    });
    0
}

#[cfg(windows)]
fn to_wide_null(path: &Path) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    path.as_os_str().encode_wide().chain(std::iter::once(0)).collect()
}

/// Extract evenly-spaced RGB24 keyframes from a video (`mp4`/`mov`/`avi`/`wmv`/`mkv`/`webm`/`gif`).
pub fn extract_video_keyframes(source: &str, max_frames: usize) -> Result<DecodedVideo> {
    let max_frames = max_frames.clamp(1, 16);
    let (bytes, ext) = decode_media_source_bytes(source, "mp4", 128 * 1024 * 1024)?;
    if ext == "gif" || bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        return decode_gif_frames(&bytes, max_frames);
    }
    #[cfg(windows)]
    {
        let tmp = TempMediaFile::write_bytes(&ext, &bytes)?;
        let wide = to_wide_null(&tmp.path);
        let mut frames: Vec<DecodedVideoFrame> = Vec::with_capacity(max_frames);
        let mut duration = 0.0_f64;
        let mut err_buf = [0i8; 256];
        let rc = unsafe {
            mn_mf_extract_video_frames(
                wide.as_ptr(),
                max_frames as i32,
                collect_video_frame_cb,
                (&mut frames as *mut Vec<DecodedVideoFrame>) as *mut std::ffi::c_void,
                &mut duration,
                err_buf.as_mut_ptr(),
                err_buf.len() as i32,
            )
        };
        if rc <= 0 || frames.is_empty() {
            let err_msg = unsafe {
                std::ffi::CStr::from_ptr(err_buf.as_ptr())
                    .to_string_lossy()
                    .into_owned()
            };
            bail!("Windows Media Foundation video decode failed (rc={rc}): {err_msg}");
        }
        Ok(DecodedVideo {
            duration_sec: duration,
            frames,
            decoder: "windows-media-foundation".into(),
        })
    }
    #[cfg(not(windows))]
    {
        bail!("native video decoding requires Windows Media Foundation or GIF")
    }
}

/// Encode RGB24 frame as PNG bytes for seamless integration into `VisionCache` / `patchify_image_bytes_vimg`.
pub fn rgb24_to_png_bytes(width: u32, height: u32, rgb24: &[u8]) -> Result<Vec<u8>> {
    let img = image::RgbImage::from_raw(width, height, rgb24.to_vec())
        .context("invalid RGB24 frame buffer size")?;
    let mut out = Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(img)
        .write_to(&mut out, image::ImageFormat::Png)
        .context("failed to encode keyframe PNG")?;
    Ok(out.into_inner())
}

/// Build a standard 16-bit PCM WAV byte buffer from mono/interleaved i16 samples.
fn build_wav_bytes(samples: &[i16], sample_rate: u32, channels: u16) -> Vec<u8> {
    let data_bytes = (samples.len() * 2) as u32;
    let byte_rate = sample_rate * (channels as u32) * 2;
    let block_align = channels * 2;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

/// Decode any supported audio (`wav`/`mp3`/`m4a`/`wma`/`mp4`) into mono 16-bit PCM WAV + acoustic stats.
pub fn decode_audio_to_pcm16_wav(
    source_or_raw_b64: &str,
    format_hint: Option<&str>,
) -> Result<(Vec<u8>, u32, u16, f64, f64)> {
    let default_ext = format_hint.unwrap_or("wav").trim().to_ascii_lowercase();
    let (bytes, ext) = if source_or_raw_b64.starts_with("data:")
        || Path::new(source_or_raw_b64.trim()).is_file()
        || source_or_raw_b64.starts_with("file://")
    {
        decode_media_source_bytes(source_or_raw_b64, &default_ext, 64 * 1024 * 1024)?
    } else {
        // OpenAI `input_audio` sends raw base64 without `data:` prefix
        let clean: String = source_or_raw_b64.chars().filter(|c| !c.is_whitespace()).collect();
        let raw = base64::engine::general_purpose::STANDARD
            .decode(clean.as_bytes())
            .context("invalid base64 input_audio payload")?;
        ensure!(!raw.is_empty() && raw.len() <= 64 * 1024 * 1024, "audio payload out of bounds");
        (raw, if default_ext.is_empty() { "wav".into() } else { default_ext })
    };

    #[cfg(windows)]
    {
        let tmp = TempMediaFile::write_bytes(&ext, &bytes)?;
        let wide = to_wide_null(&tmp.path);
        let mut samples_ptr: *mut i16 = std::ptr::null_mut();
        let mut sample_count: usize = 0;
        let mut sr: i32 = 0;
        let mut ch: i32 = 0;
        let mut err_buf = [0i8; 256];
        let rc = unsafe {
            mn_mf_decode_audio_pcm16(
                wide.as_ptr(),
                16000,
                &mut samples_ptr,
                &mut sample_count,
                &mut sr,
                &mut ch,
                err_buf.as_mut_ptr(),
                err_buf.len() as i32,
            )
        };
        if rc != 0 || samples_ptr.is_null() || sample_count == 0 {
            if !samples_ptr.is_null() {
                unsafe { mn_mf_free(samples_ptr as *mut std::ffi::c_void) };
            }
            let err_msg = unsafe {
                std::ffi::CStr::from_ptr(err_buf.as_ptr())
                    .to_string_lossy()
                    .into_owned()
            };
            bail!("Windows Media Foundation audio decode failed (rc={rc}): {err_msg}");
        }
        let samples: Vec<i16> = unsafe { std::slice::from_raw_parts(samples_ptr, sample_count).to_vec() };
        unsafe { mn_mf_free(samples_ptr as *mut std::ffi::c_void) };

        let sr_u = (sr.max(8000)) as u32;
        let ch_u = (ch.max(1)) as u16;
        // Downmix to mono if Media Foundation returned multi-channel
        let mono: Vec<i16> = if ch_u > 1 {
            samples
                .chunks_exact(ch_u as usize)
                .map(|frame| {
                    let sum: i32 = frame.iter().map(|&v| v as i32).sum();
                    (sum / (ch_u as i32)).clamp(i16::MIN as i32, i16::MAX as i32) as i16
                })
                .collect()
        } else {
            samples
        };
        let duration_sec = mono.len() as f64 / sr_u as f64;
        let mean_sq = mono.iter().map(|&s| {
            let f = s as f64 / 32768.0;
            f * f
        }).sum::<f64>() / (mono.len().max(1) as f64);
        let rms_dbfs = if mean_sq > 1e-12 {
            10.0 * mean_sq.log10()
        } else {
            -120.0
        };
        let wav = build_wav_bytes(&mono, sr_u, 1);
        Ok((wav, sr_u, 1, duration_sec, rms_dbfs))
    }
    #[cfg(not(windows))]
    {
        bail!("native audio decoding requires Windows Media Foundation")
    }
}

/// Probe whether Windows built-in offline Speech Recognizer (SAPI 5.4 COM) is installed.
pub fn probe_local_asr_recognizer() -> Option<String> {
    static CACHED: OnceLock<Option<String>> = OnceLock::new();
    CACHED
        .get_or_init(|| {
            #[cfg(windows)]
            {
                let mut buf = [0i8; 256];
                let rc = unsafe { mn_sapi_probe_recognizer(buf.as_mut_ptr(), buf.len() as i32) };
                if rc != 0 {
                    return None;
                }
                let s = unsafe { std::ffi::CStr::from_ptr(buf.as_ptr()) }
                    .to_string_lossy()
                    .trim()
                    .to_string();
                if s.is_empty() { None } else { Some(s) }
            }
            #[cfg(not(windows))]
            {
                None
            }
        })
        .clone()
}

/// Decode audio and run real offline speech recognition via installed Windows SAPI 5.4 COM recognizer.
/// Never spawns external shells; fails closed if no local speech recognizer is installed.
pub fn transcribe_audio_source(
    source_or_raw_b64: &str,
    format_hint: Option<&str>,
) -> Result<DecodedAudioTranscript> {
    let recognizer = probe_local_asr_recognizer()
        .context("本机未检测到离线语音识别引擎 (Windows SAPI 5.4)，无法处理音频附件")?;
    let (wav_bytes, sr, ch, duration_sec, rms_dbfs) =
        decode_audio_to_pcm16_wav(source_or_raw_b64, format_hint)?;
    let tmp = TempMediaFile::write_bytes("wav", &wav_bytes)?;

    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        let path_w: Vec<u16> = tmp
            .path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let mut text_buf = vec![0i8; 65536];
        let mut rec_buf = [0i8; 256];
        let mut err_buf = [0i8; 512];
        let mut conf = 0.0_f64;
        let rc = unsafe {
            mn_sapi_transcribe_wav(
                path_w.as_ptr(),
                text_buf.as_mut_ptr(),
                text_buf.len() as i32,
                &mut conf,
                rec_buf.as_mut_ptr(),
                rec_buf.len() as i32,
                err_buf.as_mut_ptr(),
                err_buf.len() as i32,
            )
        };
        if rc != 0 {
            let err_s = unsafe { std::ffi::CStr::from_ptr(err_buf.as_ptr()) }
                .to_string_lossy()
                .trim()
                .to_string();
            bail!("Windows SAPI 5.4 COM speech recognition failed (rc={rc}): {err_s}");
        }
        let text = unsafe { std::ffi::CStr::from_ptr(text_buf.as_ptr()) }
            .to_string_lossy()
            .trim()
            .to_string();
        let rec_actual = unsafe { std::ffi::CStr::from_ptr(rec_buf.as_ptr()) }
            .to_string_lossy()
            .trim()
            .to_string();
        Ok(DecodedAudioTranscript {
            duration_sec: (duration_sec * 100.0).round() / 100.0,
            sample_rate: sr,
            channels: ch,
            rms_dbfs: (rms_dbfs * 10.0).round() / 10.0,
            recognizer: if rec_actual.is_empty() { recognizer } else { rec_actual },
            transcript: text,
            confidence: (conf * 10000.0).round() / 10000.0,
        })
    }
    #[cfg(not(windows))]
    {
        bail!("offline audio recognition requires Windows SAPI 5.4 COM")
    }
}
