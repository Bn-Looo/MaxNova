//! MaxNova v5.0 zero-Python native vision preprocessing (Qwen2/3/4-VL VIMG patchify & cache).

pub mod cache;
pub mod media_decode;
pub mod mmproj;
pub mod preprocess;

pub use cache::{CachedVimgResult, VisionCache, VisionCacheKey};
pub use media_decode::{
    decode_audio_to_pcm16_wav, extract_video_keyframes, probe_local_asr_recognizer,
    rgb24_to_png_bytes, transcribe_audio_source, DecodedAudioTranscript, DecodedVideo,
    DecodedVideoFrame,
};
pub use mmproj::{
    build_vision_status_json, derive_search_dirs, discover_mmproj_files, discover_vision_binaries,
    inspect_mmproj, inspect_model_modalities, match_mmproj_for_model, validate_request_modalities,
    MmprojInfo, ModelModalityCapabilities, VisionBinaries,
};
pub use preprocess::{
    decode_image_rgb, extract_images_from_messages, load_image_source, patchify_image_bytes_vimg,
    preprocess_and_patchify_vimg, resolve_tier_px, sha256_hex, smart_resize,
    summarize_rgb_features, VimgPatches, VisualStats, VIMG_FLOATS_PER_PATCH, VIMG_MAGIC,
    VIMG_MERGE_SIZE, VIMG_PATCH_SIZE, VIMG_TEMPORAL_SIZE,
};

pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
