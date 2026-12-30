//! Fast streaming `.basalt` (`BASALTMF`) embedded tokenizer section reader.
//! Reads only the section directory and tokenizer sections without touching model weights.

use crate::gguf::VocabData;
use anyhow::{bail, Context, Result};
use serde_json::Value;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

pub const BASALT_MAGIC: &[u8; 8] = b"BASALTMF";

#[derive(Debug, Clone)]
pub struct BasaltSection {
    pub name: String,
    pub offset: u64,
    pub nbytes: u64,
}

/// Read the `BASALTMF` header and section table from a `.basalt` file.
pub fn read_basalt_sections(path: impl AsRef<Path>) -> Result<(u32, Vec<BasaltSection>)> {
    let p = path.as_ref();
    let mut f = File::open(p).with_context(|| format!("open basalt {}", p.display()))?;
    let mut hdr = [0u8; 64];
    f.read_exact(&mut hdr)
        .with_context(|| format!("read BASALTMF header from {}", p.display()))?;
    if &hdr[..8] != BASALT_MAGIC {
        bail!("invalid BASALTMF magic in {}", p.display());
    }
    let version = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
    let n_sec = u32::from_le_bytes(hdr[12..16].try_into().unwrap());
    let mut sections = Vec::with_capacity(n_sec as usize);
    let mut ent = [0u8; 128];
    for _ in 0..n_sec {
        if f.read_exact(&mut ent).is_err() {
            break;
        }
        let end = ent[..64].iter().position(|&b| b == 0).unwrap_or(64);
        let name = String::from_utf8_lossy(&ent[..end]).into_owned();
        let offset = u64::from_le_bytes(ent[64..72].try_into().unwrap());
        let nbytes = u64::from_le_bytes(ent[72..80].try_into().unwrap());
        sections.push(BasaltSection { name, offset, nbytes });
    }
    Ok((version, sections))
}

fn read_section_bytes(f: &mut File, sec: &BasaltSection) -> Result<Vec<u8>> {
    if sec.nbytes > 128 * 1024 * 1024 {
        bail!(
            "basalt section '{}' size {} exceeds 128 MiB safety limit",
            sec.name,
            sec.nbytes
        );
    }
    f.seek(SeekFrom::Start(sec.offset))?;
    let mut buf = vec![0u8; sec.nbytes as usize];
    f.read_exact(&mut buf)?;
    Ok(buf)
}

/// Parse embedded tokenizer (`vocab.json`, `merges.txt`, `token_type.json`, `tokenizer.json`)
/// from a `.basalt` container.
pub fn parse_basalt_vocab(path: impl AsRef<Path>) -> Result<VocabData> {
    let p = path.as_ref();
    let (_ver, sections) = read_basalt_sections(p)?;
    let mut sec_map: HashMap<String, BasaltSection> = HashMap::new();
    let mut has_vision = false;
    for s in sections {
        if s.name.starts_with("vision/") {
            has_vision = true;
        }
        sec_map.insert(s.name.clone(), s);
    }

    let vocab_sec = sec_map
        .get("tokenizer/vocab.json")
        .with_context(|| format!("missing tokenizer/vocab.json in {}", p.display()))?;

    let mut f = File::open(p)?;
    let vocab_bytes = read_section_bytes(&mut f, vocab_sec)?;
    let vocab_json: HashMap<String, i64> = serde_json::from_slice(&vocab_bytes)
        .with_context(|| format!("parse tokenizer/vocab.json in {}", p.display()))?;

    let max_id = vocab_json.values().copied().max().unwrap_or(-1);
    let mut tokens = vec![String::new(); (max_id + 1).max(0) as usize];
    for (tok, tid) in vocab_json {
        if tid >= 0 && (tid as usize) < tokens.len() {
            tokens[tid as usize] = tok;
        }
    }

    let mut data = VocabData {
        tokens,
        has_embedded_vision: has_vision,
        ..VocabData::default()
    };

    if let Some(merges_sec) = sec_map.get("tokenizer/merges.txt") {
        let mb = read_section_bytes(&mut f, merges_sec)?;
        let text = String::from_utf8_lossy(&mb);
        data.merges = text
            .lines()
            .filter(|line| !line.is_empty() && !line.starts_with("#version:"))
            .map(|line| line.to_string())
            .collect();
    }

    if let Some(tt_sec) = sec_map.get("tokenizer/token_type.json") {
        let tb = read_section_bytes(&mut f, tt_sec)?;
        if let Ok(arr) = serde_json::from_slice::<Vec<i32>>(&tb) {
            data.token_types = arr;
        }
    }

    if let Some(cfg_sec) = sec_map.get("tokenizer/tokenizer.json") {
        let cb = read_section_bytes(&mut f, cfg_sec)?;
        if let Ok(v) = serde_json::from_slice::<Value>(&cb) {
            if let Some(pre) = v.get("pre").and_then(|x| x.as_str()) {
                data.pre_tokenizer = Some(pre.to_string());
            }
            if let Some(sp) = v.get("special_ids").and_then(|x| x.as_object()) {
                if let Some(eos) = sp.get("tokenizer.ggml.eos_token_id").and_then(|x| x.as_u64()) {
                    data.eos_token_id = Some(eos as u32);
                }
                if let Some(bos) = sp.get("tokenizer.ggml.bos_token_id").and_then(|x| x.as_u64()) {
                    data.bos_token_id = Some(bos as u32);
                }
                if let Some(pad) = sp.get("tokenizer.ggml.padding_token_id").and_then(|x| x.as_u64()) {
                    data.pad_token_id = Some(pad as u32);
                }
            }
        }
    }

    Ok(data)
}

/// Check if a `.basalt` file embeds native vision sections.
pub fn basalt_has_embedded_vision(path: impl AsRef<Path>) -> bool {
    read_basalt_sections(path)
        .map(|(_, secs)| secs.iter().any(|s| s.name.starts_with("vision/")))
        .unwrap_or(false)
}
