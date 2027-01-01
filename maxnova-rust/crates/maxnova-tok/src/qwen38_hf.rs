//! Strict, pinned Qwen3.8-27B HF JSON tokenizer. No GGUF greedy fallback,
//! no guessed vocabulary IDs, no Qwen4 chat-template reuse. Text-only
//! template subset, independently checked against publisher + CPU oracle.
//! Real model inference remains disabled outside this module.
use crate::bpe::ByteAlphabet;
use anyhow::{ensure, Context, Result};
use regex::Regex;
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
    fs::{self, OpenOptions},
    io::Read,
    path::Path,
};
use unicode_normalization_alignments::UnicodeNormalization;

pub const REVISION: &str = "37561816e66b5b9153b1b64c10968c18c1e6f4a0";
pub const TOKENIZER_SHA: &str = "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3";
pub const TOKENIZER_CONFIG_SHA: &str =
    "207c03c41a06a9c3b0cc527d8a56115159c1eac6b59a4ffae85b646e773d074e";
pub const TEMPLATE_SHA: &str = "af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375";
pub const GENERATION_SHA: &str = "e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e";
pub const BASE_VOCAB: usize = 248044;
pub const ADDED_VOCAB: usize = 33;
pub const TOKENIZER_EOS_ID: u32 = 248046;
pub const MODEL_CONFIG_EOS_ID: u32 = 248044;
pub const GENERATION_STOP_IDS: [u32; 2] = [248046, 248044];
pub const PAD_ID: u32 = 248044;
pub const TOKEN_LIMIT: usize = 262144;
pub const NFC_UNICODE_VERSION: (u64, u64, u64) = unicode_normalization_alignments::UNICODE_VERSION;
const INPUT_LIMIT: usize = 1 << 20;
const TEXT_BYTES_LIMIT: usize = 4 << 20;
const REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub(crate) fn exact_file(dir: &Path, name: &str, size: u64, sha: &str) -> Result<Vec<u8>> {
    let p = dir.join(name);
    let pre = fs::symlink_metadata(&p).with_context(|| format!("missing pinned {name}"))?;
    ensure!(
        pre.is_file() && pre.len() == size,
        "unexpected ordinary-file size: {name}"
    );
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        ensure!(
            pre.file_attributes() & 0x400 == 0,
            "refuse tokenizer reparse point"
        );
    }
    #[cfg(windows)]
    let mut f = {
        use std::os::windows::fs::OpenOptionsExt;
        OpenOptions::new()
            .read(true)
            .custom_flags(0x00200000)
            .open(&p)?
    };
    #[cfg(target_os = "linux")]
    let mut f = {
        use std::os::unix::fs::OpenOptionsExt;
        OpenOptions::new()
            .read(true)
            .custom_flags(0x20000 | 0x800)
            .open(&p)?
    };
    #[cfg(not(any(windows, target_os = "linux")))]
    let mut f = std::fs::File::open(&p)?;
    let metadata = f.metadata()?;
    ensure!(
        metadata.is_file() && metadata.len() == size,
        "tokenizer changed before open"
    );
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        ensure!(
            metadata.file_attributes() & 0x400 == 0,
            "refuse opened reparse point"
        );
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::MetadataExt;
        ensure!(
            (pre.dev(), pre.ino()) == (metadata.dev(), metadata.ino()),
            "tokenizer object changed"
        );
    }

    // Even if a file changes between checks, no more than exact bound+1 is
    // read, and no unverified bytes can be parsed or evaluated.
    let mut v = Vec::new();
    (&mut f).take(size + 1).read_to_end(&mut v)?;
    ensure!(
        v.len() as u64 == size && format!("{:x}", Sha256::digest(&v)) == sha,
        "not the pinned publisher artifact: {name}"
    );
    Ok(v)
}
#[derive(Deserialize)]
struct Added {
    id: u32,
    content: String,
    special: bool,
    single_word: bool,
    lstrip: bool,
    rstrip: bool,
    normalized: bool,
}
#[derive(Deserialize)]
struct Model {
    #[serde(rename = "type")]
    kind: String,
    vocab: HashMap<String, u32>,
    merges: Vec<String>,
    dropout: Option<f32>,
    unk_token: Option<String>,
    continuing_subword_prefix: String,
    end_of_word_suffix: String,
    fuse_unk: bool,
    byte_fallback: bool,
    ignore_merges: bool,
}
#[derive(Deserialize)]
struct Document {
    version: String,
    normalizer: Value,
    pre_tokenizer: Value,
    post_processor: Value,
    decoder: Value,
    truncation: Value,
    padding: Value,
    added_tokens: Vec<Added>,
    model: Model,
}
#[derive(Clone, Copy)]
struct Merge {
    rank: u32,
    out: u32,
}
#[derive(Clone, Copy)]
struct Symbol {
    id: u32,
    before: Option<usize>,
    after: Option<usize>,
    live: bool,
}
fn pair(a: u32, b: u32) -> u64 {
    (u64::from(a) << 32) | u64::from(b)
}

/// Zero external runtime engine. Construction requires all four exact
/// publisher metadata resources (no model weights). Public methods are
/// fallible, no fallback or silent text/token truncation.
pub struct Qwen38Tokenizer {
    vocab: HashMap<String, u32>,
    bytes: Vec<Vec<u8>>,
    added: HashMap<String, u32>,
    added_special: Vec<bool>,
    added_re: Regex,
    prefix_re: Regex,
    whitespace_re: Regex,
    alphabet: ByteAlphabet,
    byte_ids: [u32; 256],
    merge: HashMap<u64, Merge>,
}
impl Qwen38Tokenizer {
    pub fn load(dir: &Path) -> Result<Self> {
        let document = exact_file(dir, "tokenizer.json", 12_809_320, TOKENIZER_SHA)?;
        let conf = exact_file(dir, "tokenizer_config.json", 9_984, TOKENIZER_CONFIG_SHA)?;
        let _template = exact_file(dir, "chat_template.jinja", 9_004, TEMPLATE_SHA)?;
        let generation = exact_file(dir, "generation_config.json", 202, GENERATION_SHA)?;
        let j: Document = serde_json::from_slice(&document)?;
        let cfg: Value = serde_json::from_slice(&conf)?;
        let gen: Value = serde_json::from_slice(&generation)?;
        let bytelevel = json!({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false});
        ensure!(
            j.version == "1.0"
                && j.normalizer == json!({"type":"NFC"})
                && j.padding.is_null()
                && j.truncation.is_null(),
            "unsupported HF normalization or padding schema"
        );
        ensure!(
            j.pre_tokenizer
                == json!({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":REGEX},"behavior":"Isolated","invert":false},bytelevel.clone()]})
                && j.post_processor == bytelevel
                && j.decoder == bytelevel,
            "unsupported exact tokenizer split/byte-level schema"
        );
        ensure!(
            cfg.get("tokenizer_class").and_then(Value::as_str) == Some("Qwen2Tokenizer")
                && cfg.get("bos_token").is_some_and(Value::is_null)
                && cfg.get("eos_token").and_then(Value::as_str) == Some("<|im_end|>")
                && cfg.get("pad_token").and_then(Value::as_str) == Some("<|endoftext|>"),
            "unexpected tokenizer special-token schema"
        );
        ensure!(
            gen.get("bos_token_id").and_then(Value::as_u64) == Some(u64::from(PAD_ID))
                && gen.get("pad_token_id").and_then(Value::as_u64) == Some(u64::from(PAD_ID))
                && gen.get("eos_token_id") == Some(&json!(GENERATION_STOP_IDS)),
            "unexpected generation stop metadata"
        );
        let m = j.model;
        ensure!(
            m.kind == "BPE"
                && m.vocab.len() == BASE_VOCAB
                && m.merges.len() == 247587
                && m.dropout.is_none()
                && m.unk_token.is_none()
                && m.continuing_subword_prefix.is_empty()
                && m.end_of_word_suffix.is_empty()
                && !m.fuse_unk
                && !m.byte_fallback
                && !m.ignore_merges,
            "unsupported BPE schema"
        );
        ensure!(
            j.added_tokens.len() == ADDED_VOCAB,
            "unexpected added token count"
        );
        let alphabet = ByteAlphabet::new();
        let mut bytes = vec![vec![]; BASE_VOCAB + ADDED_VOCAB];
        for (token, id) in &m.vocab {
            ensure!(
                (*id as usize) < BASE_VOCAB && !token.is_empty() && bytes[*id as usize].is_empty(),
                "duplicate/unmapped base token ID"
            );
            let raw = alphabet.decode_str(token);
            ensure!(
                alphabet.encode_bytes(&raw) == *token,
                "not reversible byte-alphabet token"
            );
            bytes[*id as usize] = raw;
        }
        ensure!(
            bytes[..BASE_VOCAB].iter().all(|b| !b.is_empty()),
            "base vocabulary has holes"
        );
        let mut byte_ids = [0u32; 256];
        for (i, x) in byte_ids.iter_mut().enumerate() {
            *x = *m
                .vocab
                .get(&alphabet.encode_bytes(&[i as u8]))
                .context("missing byte symbol")?;
        }
        let mut merge = HashMap::with_capacity(m.merges.len());
        for (rank, s) in m.merges.iter().enumerate() {
            let (a, b) = s.split_once(' ').context("invalid merge row")?;
            let left = *m.vocab.get(a).context("missing left merge symbol")?;
            let right = *m.vocab.get(b).context("missing right merge symbol")?;
            let out = *m
                .vocab
                .get(&format!("{a}{b}"))
                .context("missing concatenated merge symbol")?;
            ensure!(
                merge
                    .insert(
                        pair(left, right),
                        Merge {
                            rank: rank as u32,
                            out
                        }
                    )
                    .is_none(),
                "duplicate merge row"
            );
        }
        let mut added = HashMap::new();
        let mut flags = vec![false; BASE_VOCAB + ADDED_VOCAB];
        for a in j.added_tokens {
            let i = a.id as usize;
            ensure!(
                i >= BASE_VOCAB
                    && i < bytes.len()
                    && bytes[i].is_empty()
                    && !a.content.is_empty()
                    && !m.vocab.contains_key(&a.content)
                    && !a.single_word
                    && !a.lstrip
                    && !a.rstrip
                    && !a.normalized,
                "unknown added-token semantics"
            );
            bytes[i] = a.content.as_bytes().to_vec();
            flags[i] = a.special;
            ensure!(
                added.insert(a.content, a.id).is_none(),
                "duplicate added-token text"
            );
        }
        ensure!(
            bytes.iter().all(|b| !b.is_empty())
                && added.get("<|im_end|>") == Some(&TOKENIZER_EOS_ID)
                && added.get("<|endoftext|>") == Some(&PAD_ID),
            "special ids mismatch"
        );
        let mut lits = added.keys().cloned().collect::<Vec<_>>();
        lits.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        let added_re = Regex::new(
            &lits
                .iter()
                .map(|s| regex::escape(s))
                .collect::<Vec<_>>()
                .join("|"),
        )?;
        // Reproduce the first five ordered alternatives. Rust regex has no
        // lookahead; the last two whitespace alternatives use explicit
        // greedy backtracking below rather than changing their semantics.
        let prefix_re = Regex::new(
            r"\A(?:(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+)",
        )?;
        let whitespace_re = Regex::new(r"\A\s+")?;
        Ok(Self {
            vocab: m.vocab,
            bytes,
            added,
            added_special: flags,
            added_re,
            prefix_re,
            whitespace_re,
            alphabet,
            byte_ids,
            merge,
        })
    }
    pub fn len(&self) -> usize {
        self.bytes.len()
    }
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }
    pub fn token_id(&self, text: &str) -> Option<u32> {
        self.added
            .get(text)
            .or_else(|| self.vocab.get(text))
            .copied()
    }
    pub fn is_special(&self, id: u32) -> Result<bool> {
        self.added_special
            .get(id as usize)
            .copied()
            .context("unknown tokenizer id")
    }
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> Result<String> {
        ensure!(ids.len() <= TOKEN_LIMIT, "token count exceeds profile");
        let mut out = vec![];
        for &id in ids {
            let raw = self
                .bytes
                .get(id as usize)
                .context("unknown/unassigned tokenizer ID")?;
            if skip_special && self.is_special(id)? {
                continue;
            }
            ensure!(
                out.len() + raw.len() <= TEXT_BYTES_LIMIT,
                "decoded bytes exceed bound"
            );
            out.extend_from_slice(raw);
        }
        bounded_lossy_utf8(out)
    }
    fn push_pair(
        &self,
        syms: &[Symbol],
        i: usize,
        heap: &mut BinaryHeap<Reverse<(u32, usize, u32, u32, u32)>>,
    ) {
        if !syms[i].live {
            return;
        }
        let Some(j) = syms[i].after else {
            return;
        };
        let l = syms[i].id;
        let r = syms[j].id;
        if let Some(m) = self.merge.get(&pair(l, r)) {
            heap.push(Reverse((m.rank, i, l, r, m.out)));
        }
    }
    fn merge_piece(&self, s: &str, result: &mut Vec<u32>) -> Result<()> {
        if s.is_empty() {
            return Ok(());
        }
        let raw = s.as_bytes();
        let n = raw.len();
        let mut syms = Vec::with_capacity(n);
        for (i, b) in raw.iter().enumerate() {
            syms.push(Symbol {
                id: self.byte_ids[*b as usize],
                before: i.checked_sub(1),
                after: if i + 1 < n { Some(i + 1) } else { None },
                live: true,
            });
        }
        let mut heap = BinaryHeap::new();
        for i in 0..n {
            self.push_pair(&syms, i, &mut heap);
        }
        while let Some(Reverse((rank, i, left, right, merged))) = heap.pop() {
            if !syms[i].live || syms[i].id != left {
                continue;
            }
            let Some(j) = syms[i].after else {
                continue;
            };
            if !syms[j].live
                || syms[j].id != right
                || !self
                    .merge
                    .get(&pair(left, right))
                    .is_some_and(|m| m.rank == rank && m.out == merged)
            {
                continue;
            }
            let after = syms[j].after;
            let before = syms[i].before;
            syms[i].id = merged;
            syms[i].after = after;
            syms[j].live = false;
            if let Some(k) = after {
                syms[k].before = Some(i);
            }
            if let Some(k) = before {
                self.push_pair(&syms, k, &mut heap);
            }
            self.push_pair(&syms, i, &mut heap);
        }
        let mut cursor = Some(0);
        while let Some(i) = cursor {
            result.push(syms[i].id);
            ensure!(result.len() <= TOKEN_LIMIT, "token count exceeds profile");
            cursor = syms[i].after;
        }
        Ok(())
    }
    /// The publisher's added tokens are all normalized=false. Scan them in
    /// original text first, then NFC on ordinary segments. Thus no accidental
    /// normalization of inserted delimiters; no heuristic special classification.
    fn ordinary(&self, text: &str, out: &mut Vec<u32>) -> Result<()> {
        let normalized: String = text.nfc().map(|(c, _)| c).collect();
        ensure!(
            normalized.len() <= TEXT_BYTES_LIMIT,
            "normalized bytes exceed bound"
        );
        let mut rem = normalized.as_str();
        while !rem.is_empty() {
            let end = if let Some(m) = self.prefix_re.find(rem) {
                m.end()
            } else {
                let w = self
                    .whitespace_re
                    .find(rem)
                    .context("pretokenizer has uncovered character")?;
                let mut e = w.end();
                // \s+(?!\S) greedily consumes a full terminal run; otherwise
                // leaves its last whitespace for the next alternative if a
                // preceding part exists. A lone whitespace falls to \s+.
                if e < rem.len() {
                    if let Some((last, _)) = rem[..e].char_indices().last() {
                        if last > 0 {
                            e = last;
                        }
                    }
                }
                e
            };
            ensure!(end > 0, "pretokenizer made no progress");
            self.merge_piece(&rem[..end], out)?;
            rem = &rem[end..];
        }
        Ok(())
    }
    /// Raw HF encode, no automatic BOS/EOS. Literal added tokens have their
    /// published IDs. User content sent through the text chat API below is
    /// separated from these control markers by explicit validation.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        ensure!(
            text.len() <= INPUT_LIMIT,
            "input bytes exceed bounded reference"
        );
        let mut out = Vec::new();
        let mut begin = 0;
        for m in self.added_re.find_iter(text) {
            self.ordinary(&text[begin..m.start()], &mut out)?;
            out.push(*self.added.get(m.as_str()).context("unknown added token")?);
            ensure!(out.len() <= TOKEN_LIMIT, "token count exceeds profile");
            begin = m.end();
        }
        self.ordinary(&text[begin..], &mut out)?;
        Ok(out)
    }
    pub fn byte_roundtrip_symbol(&self, b: u8) -> Result<Vec<u8>> {
        ensure!(
            self.alphabet.encode_bytes(&[b]).chars().count() == 1,
            "invalid byte alphabet"
        );
        Ok(self.bytes[self.byte_ids[b as usize] as usize].clone())
    }
    pub fn render_text_chat(
        &self,
        turns: &[Qwen38TextTurn<'_>],
        options: Qwen38TemplateOptions,
    ) -> Result<String> {
        ensure!(
            !turns.is_empty() && turns.len() <= 4096,
            "empty/oversize messages"
        );
        let mut i = 0usize;
        let mut system = None;
        let mut last_user = None;
        if turns[0].role == Role::System {
            system = Some(turns[0].content);
            i = 1;
        }
        let start = i;
        let mut next = Role::User;
        let mut content_bytes = 0usize;
        for (index, t) in turns.iter().enumerate() {
            content_bytes = content_bytes
                .checked_add(t.content.len())
                .and_then(|n| n.checked_add(t.reasoning.unwrap_or("").len()))
                .context("message size overflow")?;
            ensure!(
                content_bytes <= INPUT_LIMIT
                    && !self.added_re.is_match(t.content)
                    && !t.reasoning.is_some_and(|s| self.added_re.is_match(s)),
                "chat control marker injection/oversize content"
            );
            ensure!(
                t.role == Role::Assistant || t.reasoning.is_none(),
                "reasoning outside assistant"
            );
            if index < start {
                continue;
            }
            ensure!(
                t.role == next,
                "only alternating text user/assistant and optional initial system are supported"
            );
            if t.role == Role::User {
                last_user = Some(index);
                next = Role::Assistant;
            } else {
                next = Role::User;
            }
        }
        let last = last_user.context("no user query")?;
        ensure!(
            !options.add_generation_prompt || turns.last().is_some_and(|t| t.role == Role::User),
            "generation prompt requires final user turn in this subset"
        );
        let mut out = String::new();
        let instruction = options.reasoning.instructions();
        let s = system.map(trim).unwrap_or("");
        if !s.is_empty() || !instruction.is_empty() {
            out.push_str("<|im_start|>system\n");
            out.push_str(instruction);
            if !instruction.is_empty() && !s.is_empty() {
                out.push_str("\n\n");
            }
            out.push_str(s);
            out.push_str("<|im_end|>\n");
        }
        while i < turns.len() {
            let t = &turns[i];
            match t.role {
                Role::User => out.push_str("<|im_start|>user\n"),
                Role::Assistant => {
                    out.push_str("<|im_start|>assistant\n");
                    if options.preserve_thinking || i > last {
                        out.push_str("<think>\n");
                        out.push_str(trim(t.reasoning.unwrap_or("")));
                        out.push_str("\n</think>\n\n");
                    }
                }
                Role::System => unreachable!("validated text role order"),
            }
            out.push_str(trim(t.content));
            out.push_str("<|im_end|>\n");
            i += 1;
        }
        if options.add_generation_prompt {
            out.push_str("<|im_start|>assistant\n<think>\n");
            if options.reasoning == ReasoningMode::Disabled {
                out.push_str("\n</think>\n\n");
            }
        }
        ensure!(
            out.len() <= INPUT_LIMIT,
            "rendered prompt exceeds input budget"
        );
        Ok(out)
    }
    pub fn encode_text_chat(
        &self,
        turns: &[Qwen38TextTurn<'_>],
        opts: Qwen38TemplateOptions,
    ) -> Result<Vec<u32>> {
        self.encode(&self.render_text_chat(turns, opts)?)
    }
}
// Python/Jinja trim includes these four C0 separators beyond Unicode WS.
/// Keep both the input byte buffer and final lossy UTF-8 output within the
/// advertised text bound. Invalid byte sequences can expand to U+FFFD (3B).
fn bounded_lossy_utf8(bytes: Vec<u8>) -> Result<String> {
    ensure!(
        bytes.len() <= TEXT_BYTES_LIMIT,
        "decoded bytes exceed bound"
    );
    match String::from_utf8(bytes) {
        Ok(s) => Ok(s),
        Err(e) => {
            let bytes = e.into_bytes();
            let mut out = String::with_capacity(bytes.len());
            for chunk in bytes.utf8_chunks() {
                let valid = chunk.valid();
                let replacement = if chunk.invalid().is_empty() {
                    ""
                } else {
                    "\u{fffd}"
                };
                let next = out
                    .len()
                    .checked_add(valid.len())
                    .and_then(|v| v.checked_add(replacement.len()));
                ensure!(
                    next.is_some_and(|v| v <= TEXT_BYTES_LIMIT),
                    "decoded UTF-8 text exceeds bound"
                );
                out.push_str(valid);
                out.push_str(replacement);
            }
            Ok(out)
        }
    }
}

#[cfg(test)]
mod decode_bounds {
    use super::*;
    #[test]
    fn utf8_lossy_expansion_is_bounded_without_truncation() {
        for raw in [
            b"abc".as_slice(),
            &[0xff, b'a', 0xe2, 0x82],
            &[0xf0, 0x90, 0x80, 0x80],
        ] {
            assert_eq!(
                bounded_lossy_utf8(raw.to_vec()).unwrap(),
                String::from_utf8_lossy(raw)
            );
        }
        assert!(bounded_lossy_utf8(vec![0xff; TEXT_BYTES_LIMIT / 3 + 1]).is_err());
        assert_eq!(
            bounded_lossy_utf8(vec![b' '; TEXT_BYTES_LIMIT])
                .unwrap()
                .len(),
            TEXT_BYTES_LIMIT
        );
        assert!(bounded_lossy_utf8(vec![b' '; TEXT_BYTES_LIMIT + 1]).is_err());
    }
}

fn trim(s: &str) -> &str {
    s.trim_matches(|c: char| c.is_whitespace() || ('\u{001c}'..='\u{001f}').contains(&c))
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningMode {
    Disabled,
    Low,
    Medium,
    XHigh,
}
impl ReasoningMode {
    fn instructions(self) -> &'static str {
        // Prompt literals required by the checked Apache-2.0 publisher
        // template. Independently implemented text-only control flow.
        match self{
            Self::XHigh=>"Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.",
            Self::Low=>"Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.",
            _=>"",
        }
    }
}
#[derive(Debug, Clone, Copy)]
pub struct Qwen38TextTurn<'a> {
    pub role: Role,
    pub content: &'a str,
    pub reasoning: Option<&'a str>,
}
#[derive(Debug, Clone, Copy)]
pub struct Qwen38TemplateOptions {
    pub reasoning: ReasoningMode,
    pub preserve_thinking: bool,
    pub add_generation_prompt: bool,
}
