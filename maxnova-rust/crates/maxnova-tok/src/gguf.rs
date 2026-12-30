//! Fast streaming GGUF v2/v3 header & tokenizer metadata parser.
//! Reads only the metadata header without mapping tensor payloads.

use anyhow::{bail, Context, Result};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";

// GGUF value type tags
const GGUF_TYPE_UINT8: u32 = 0;
const GGUF_TYPE_INT8: u32 = 1;
const GGUF_TYPE_UINT16: u32 = 2;
const GGUF_TYPE_INT16: u32 = 3;
const GGUF_TYPE_UINT32: u32 = 4;
const GGUF_TYPE_INT32: u32 = 5;
const GGUF_TYPE_FLOAT32: u32 = 6;
const GGUF_TYPE_BOOL: u32 = 7;
const GGUF_TYPE_STRING: u32 = 8;
const GGUF_TYPE_ARRAY: u32 = 9;
const GGUF_TYPE_UINT64: u32 = 10;
const GGUF_TYPE_INT64: u32 = 11;
const GGUF_TYPE_FLOAT64: u32 = 12;

/// Normalized vocabulary and metadata parsed from a `.gguf` or `.basalt` file.
#[derive(Debug, Clone, Default)]
pub struct VocabData {
    pub tokens: Vec<String>,
    pub merges: Vec<String>,
    pub token_types: Vec<i32>,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub pad_token_id: Option<u32>,
    pub chat_template: Option<String>,
    pub pre_tokenizer: Option<String>,
    pub architecture: Option<String>,
    pub context_length: Option<u64>,
    pub embedding_length: Option<u64>,
    pub has_embedded_vision: bool,
}

fn scalar_size(t: u32) -> Option<u64> {
    match t {
        GGUF_TYPE_UINT8 | GGUF_TYPE_INT8 | GGUF_TYPE_BOOL => Some(1),
        GGUF_TYPE_UINT16 | GGUF_TYPE_INT16 => Some(2),
        GGUF_TYPE_UINT32 | GGUF_TYPE_INT32 | GGUF_TYPE_FLOAT32 => Some(4),
        GGUF_TYPE_UINT64 | GGUF_TYPE_INT64 | GGUF_TYPE_FLOAT64 => Some(8),
        _ => None,
    }
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_i32<R: Read>(r: &mut R) -> Result<i32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(i32::from_le_bytes(buf))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

fn read_i64<R: Read>(r: &mut R) -> Result<i64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(i64::from_le_bytes(buf))
}

fn read_string<R: Read>(r: &mut R) -> Result<String> {
    let len = read_u64(r)? as usize;
    if len > 64 * 1024 * 1024 {
        bail!("GGUF string length {} exceeds safety limit", len);
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn read_int_like<R: Read + Seek>(r: &mut R, vtype: u32) -> Result<Option<u64>> {
    let val = match vtype {
        GGUF_TYPE_UINT32 => Some(read_u32(r)? as u64),
        GGUF_TYPE_INT32 => {
            let v = read_i32(r)?;
            if v >= 0 { Some(v as u64) } else { None }
        }
        GGUF_TYPE_UINT64 => Some(read_u64(r)?),
        GGUF_TYPE_INT64 => {
            let v = read_i64(r)?;
            if v >= 0 { Some(v as u64) } else { None }
        }
        _ => {
            skip_value(r, vtype)?;
            None
        }
    };
    Ok(val)
}

fn skip_value<R: Read + Seek>(r: &mut R, vtype: u32) -> Result<()> {
    if vtype == GGUF_TYPE_STRING {
        let len = read_u64(r)?;
        r.seek(SeekFrom::Current(len as i64))?;
        return Ok(());
    }
    if vtype == GGUF_TYPE_ARRAY {
        let elem_type = read_u32(r)?;
        let count = read_u64(r)?;
        if let Some(sz) = scalar_size(elem_type) {
            let bytes = count
                .checked_mul(sz)
                .context("GGUF array byte size overflow")?;
            r.seek(SeekFrom::Current(bytes as i64))?;
            return Ok(());
        }
        for _ in 0..count {
            skip_value(r, elem_type)?;
        }
        return Ok(());
    }
    if let Some(sz) = scalar_size(vtype) {
        r.seek(SeekFrom::Current(sz as i64))?;
        return Ok(());
    }
    bail!("unsupported GGUF value type {}", vtype);
}

fn read_string_array<R: Read + Seek>(r: &mut R) -> Result<Vec<String>> {
    let elem_type = read_u32(r)?;
    let count = read_u64(r)? as usize;
    if elem_type != GGUF_TYPE_STRING {
        if let Some(sz) = scalar_size(elem_type) {
            r.seek(SeekFrom::Current((count as u64 * sz) as i64))?;
        } else {
            for _ in 0..count {
                skip_value(r, elem_type)?;
            }
        }
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        out.push(read_string(r)?);
    }
    Ok(out)
}

fn read_i32_array<R: Read + Seek>(r: &mut R) -> Result<Vec<i32>> {
    let elem_type = read_u32(r)?;
    let count = read_u64(r)? as usize;
    let mut out = Vec::with_capacity(count);
    match elem_type {
        GGUF_TYPE_INT32 => {
            for _ in 0..count {
                out.push(read_i32(r)?);
            }
        }
        GGUF_TYPE_UINT32 => {
            for _ in 0..count {
                out.push(read_u32(r)? as i32);
            }
        }
        GGUF_TYPE_UINT8 | GGUF_TYPE_INT8 => {
            let mut buf = vec![0u8; count];
            r.read_exact(&mut buf)?;
            for b in buf {
                out.push(b as i32);
            }
        }
        _ => {
            if let Some(sz) = scalar_size(elem_type) {
                r.seek(SeekFrom::Current((count as u64 * sz) as i64))?;
            } else {
                for _ in 0..count {
                    skip_value(r, elem_type)?;
                }
            }
            return Ok(Vec::new());
        }
    }
    Ok(out)
}

/// Parse tokenizer vocabulary, merges, token types, special ids, and chat template
/// directly from a GGUF v2/v3 file header without loading any tensor weights.
pub fn parse_gguf_vocab(path: impl AsRef<Path>) -> Result<VocabData> {
    let p = path.as_ref();
    let file = File::open(p).with_context(|| format!("open GGUF {}", p.display()))?;
    let mut r = BufReader::with_capacity(256 * 1024, file);

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)
        .with_context(|| format!("read GGUF magic from {}", p.display()))?;
    if &magic != GGUF_MAGIC {
        bail!("invalid GGUF magic in {}: {:?}", p.display(), magic);
    }
    let version = read_u32(&mut r)?;
    if version != 2 && version != 3 {
        bail!("unsupported GGUF version {} in {}", version, p.display());
    }
    let _n_tensors = read_u64(&mut r)?;
    let n_kv = read_u64(&mut r)?;

    let mut data = VocabData::default();
    let mut arch_prefix = String::new();

    for _ in 0..n_kv {
        let key = read_string(&mut r)?;
        let vtype = read_u32(&mut r)?;

        match key.as_str() {
            "general.architecture" if vtype == GGUF_TYPE_STRING => {
                let s = read_string(&mut r)?;
                arch_prefix = s.clone();
                data.architecture = Some(s);
            }
            "tokenizer.ggml.tokens" if vtype == GGUF_TYPE_ARRAY => {
                data.tokens = read_string_array(&mut r)?;
            }
            "tokenizer.ggml.merges" if vtype == GGUF_TYPE_ARRAY => {
                data.merges = read_string_array(&mut r)?;
            }
            "tokenizer.ggml.token_type" if vtype == GGUF_TYPE_ARRAY => {
                data.token_types = read_i32_array(&mut r)?;
            }
            "tokenizer.ggml.bos_token_id" => {
                data.bos_token_id = read_int_like(&mut r, vtype)?.map(|v| v as u32);
            }
            "tokenizer.ggml.eos_token_id" => {
                data.eos_token_id = read_int_like(&mut r, vtype)?.map(|v| v as u32);
            }
            "tokenizer.ggml.padding_token_id" => {
                data.pad_token_id = read_int_like(&mut r, vtype)?.map(|v| v as u32);
            }
            "tokenizer.chat_template" if vtype == GGUF_TYPE_STRING => {
                data.chat_template = Some(read_string(&mut r)?);
            }
            "tokenizer.ggml.pre" if vtype == GGUF_TYPE_STRING => {
                data.pre_tokenizer = Some(read_string(&mut r)?);
            }
            k if !arch_prefix.is_empty()
                && k == format!("{}.context_length", arch_prefix) =>
            {
                data.context_length = read_int_like(&mut r, vtype)?;
            }
            k if !arch_prefix.is_empty()
                && k == format!("{}.embedding_length", arch_prefix) =>
            {
                data.embedding_length = read_int_like(&mut r, vtype)?;
            }
            _ => {
                skip_value(&mut r, vtype)?;
            }
        }
    }

    Ok(data)
}

/// Lightweight GGUF header probe for mmproj discovery (does not load token arrays).
#[derive(Debug, Clone, Default)]
pub struct GgufQuickMeta {
    pub architecture: Option<String>,
    pub proj_dim: Option<u32>,
    pub n_blocks: Option<u32>,
    pub patch_size: Option<u32>,
    pub spatial_merge_size: Option<u32>,
    pub projector_type: Option<String>,
    pub context_length: Option<u64>,
    pub embedding_length: Option<u64>,
}

pub fn probe_gguf_quick_meta(path: impl AsRef<Path>) -> Result<GgufQuickMeta> {
    let p = path.as_ref();
    let file = File::open(p).with_context(|| format!("open GGUF {}", p.display()))?;
    let mut r = BufReader::with_capacity(64 * 1024, file);

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != GGUF_MAGIC {
        bail!("invalid GGUF magic in {}", p.display());
    }
    let version = read_u32(&mut r)?;
    if version != 2 && version != 3 {
        bail!("unsupported GGUF version {}", version);
    }
    let _n_tensors = read_u64(&mut r)?;
    let n_kv = read_u64(&mut r)?;

    let mut meta = GgufQuickMeta::default();
    let mut arch_prefix = String::new();
    for _ in 0..n_kv {
        let key = read_string(&mut r)?;
        let vtype = read_u32(&mut r)?;
        match key.as_str() {
            "general.architecture" if vtype == GGUF_TYPE_STRING => {
                let s = read_string(&mut r)?;
                arch_prefix = s.clone();
                meta.architecture = Some(s);
            }
            "clip.vision.projection_dim" => {
                meta.proj_dim = read_int_like(&mut r, vtype)?.map(|v| v as u32);
            }
            "clip.vision.block_count" => {
                meta.n_blocks = read_int_like(&mut r, vtype)?.map(|v| v as u32);
            }
            "clip.vision.patch_size" => {
                meta.patch_size = read_int_like(&mut r, vtype)?.map(|v| v as u32);
            }
            "clip.vision.spatial_merge_size" => {
                meta.spatial_merge_size = read_int_like(&mut r, vtype)?.map(|v| v as u32);
            }
            "clip.projector_type" if vtype == GGUF_TYPE_STRING => {
                meta.projector_type = Some(read_string(&mut r)?);
            }
            k if !arch_prefix.is_empty() && k == format!("{}.context_length", arch_prefix) => {
                meta.context_length = read_int_like(&mut r, vtype)?;
            }
            k if !arch_prefix.is_empty() && k == format!("{}.embedding_length", arch_prefix) => {
                meta.embedding_length = read_int_like(&mut r, vtype)?;
            }
            _ => {
                skip_value(&mut r, vtype)?;
            }
        }
    }
    Ok(meta)
}
