//! Fast HuggingFace `tokenizer.json` loader for verified EXL3 checkpoint directories.
//! Produces standard `VocabData` so `maxnova_tok::Tokenizer` works identically
//! across `.gguf`, `.basalt`, and EXL3 directories (chat templates, streaming decode,
//! thinking splitter, tool-call parser, and token counting).

use anyhow::{Context, Result};
use serde_json::Value;
use std::fs;
use std::path::Path;

use crate::gguf::VocabData;

/// Parse HuggingFace `tokenizer.json` (plus optional `generation_config.json` & `config.json`)
/// from a model directory into normalized `VocabData`.
pub fn parse_hf_tokenizer_dir(dir: &Path) -> Result<VocabData> {
    let tok_path = dir.join("tokenizer.json");
    let raw = fs::read(&tok_path)
        .with_context(|| format!("读取 tokenizer.json 失败: {}", tok_path.display()))?;
    let root: Value = serde_json::from_slice(&raw).context("解析 tokenizer.json 失败")?;

    let vocab_obj = root
        .get("model")
        .and_then(|m| m.get("vocab"))
        .and_then(Value::as_object)
        .context("tokenizer.json 缺少 model.vocab")?;

    let mut max_id = 0usize;
    for (_, v) in vocab_obj {
        if let Some(id) = v.as_u64() {
            max_id = max_id.max(id as usize);
        }
    }
    let added = root
        .get("added_tokens")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    for item in &added {
        if let Some(id) = item.get("id").and_then(Value::as_u64) {
            max_id = max_id.max(id as usize);
        }
    }

    anyhow::ensure!(max_id < 1_048_576, "tokenizer.json 词表 ID 超出安全上限");
    let mut tokens = vec![String::new(); max_id + 1];
    let mut token_types = vec![1i32; max_id + 1]; // 1 = normal

    for (tok, v) in vocab_obj {
        if let Some(id) = v.as_u64() {
            let idx = id as usize;
            if idx < tokens.len() {
                tokens[idx] = tok.clone();
            }
        }
    }
    for item in &added {
        let Some(id) = item.get("id").and_then(Value::as_u64) else {
            continue;
        };
        let Some(content) = item.get("content").and_then(Value::as_str) else {
            continue;
        };
        let idx = id as usize;
        if idx < tokens.len() {
            tokens[idx] = content.to_owned();
            // 3 = control/special token in GGUF convention
            token_types[idx] = 3;
        }
    }

    let mut merges = Vec::new();
    if let Some(arr) = root
        .get("model")
        .and_then(|m| m.get("merges"))
        .and_then(Value::as_array)
    {
        merges.reserve(arr.len());
        for m in arr {
            if let Some(s) = m.as_str() {
                merges.push(s.to_owned());
            } else if let Some(pair) = m.as_array() {
                if pair.len() == 2 {
                    if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str()) {
                        merges.push(format!("{a} {b}"));
                    }
                }
            }
        }
    }

    let mut bos_token_id = None;
    let mut eos_token_id = None;
    let mut pad_token_id = None;

    if let Ok(g_raw) = fs::read(dir.join("generation_config.json")) {
        if let Ok(g) = serde_json::from_slice::<Value>(&g_raw) {
            bos_token_id = g.get("bos_token_id").and_then(Value::as_u64).map(|v| v as u32);
            pad_token_id = g.get("pad_token_id").and_then(Value::as_u64).map(|v| v as u32);
            eos_token_id = match g.get("eos_token_id") {
                Some(Value::Number(n)) => n.as_u64().map(|v| v as u32),
                Some(Value::Array(a)) => a.first().and_then(Value::as_u64).map(|v| v as u32),
                _ => None,
            };
        }
    }
    if eos_token_id.is_none() {
        eos_token_id = tokens
            .iter()
            .position(|t| t == "<|im_end|>")
            .map(|i| i as u32);
    }

    let mut architecture = None;
    let mut context_length = None;
    let mut embedding_length = None;
    if let Ok(c_raw) = fs::read(dir.join("config.json")) {
        if let Ok(c) = serde_json::from_slice::<Value>(&c_raw) {
            architecture = c.get("model_type").and_then(Value::as_str).map(ToOwned::to_owned);
            let tc = c.get("text_config").unwrap_or(&c);
            context_length = tc
                .get("max_position_embeddings")
                .or_else(|| c.get("max_position_embeddings"))
                .and_then(Value::as_u64);
            embedding_length = tc
                .get("hidden_size")
                .or_else(|| c.get("hidden_size"))
                .and_then(Value::as_u64);
        }
    }

    Ok(VocabData {
        tokens,
        merges,
        token_types,
        bos_token_id,
        eos_token_id,
        pad_token_id,
        chat_template: None,
        pre_tokenizer: Some("qwen2".into()),
        architecture,
        context_length,
        embedding_length,
        has_embedded_vision: false,
    })
}
