//! Exact byte-level BPE & greedy-parity tokenizer for Qwen3/Qwen4 GGUF and `.basalt` models.

use crate::basalt_vocab::parse_basalt_vocab;
use crate::gguf::{parse_gguf_vocab, VocabData};
use anyhow::Result;
use parking_lot::Mutex;
use regex::Regex;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;

pub const DEFAULT_EOS_TOKEN_ID: u32 = 248046;
pub const DEFAULT_PAD_TOKEN_ID: u32 = 248044;
pub const VISION_START_TOKEN_ID: u32 = 248053;
pub const VISION_END_TOKEN_ID: u32 = 248054;
pub const VISION_PAD_TOKEN_ID: u32 = 248056;
pub const VIDEO_PAD_TOKEN_ID: u32 = 248057;

const LRU_CACHE_CAPACITY: usize = 4096;

/// GPT-2 byte-to-unicode bijection table (256 entries).
#[derive(Debug, Clone)]
pub struct ByteAlphabet {
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
}

impl Default for ByteAlphabet {
    fn default() -> Self {
        Self::new()
    }
}

impl ByteAlphabet {
    pub fn new() -> Self {
        let mut bs: Vec<u8> = Vec::with_capacity(256);
        for b in b'!'..=b'~' {
            bs.push(b);
        }
        for b in 0xA1u8..=0xACu8 {
            bs.push(b);
        }
        for b in 0xAEu8..=0xFFu8 {
            bs.push(b);
        }
        let mut present = [false; 256];
        for &b in &bs {
            present[b as usize] = true;
        }
        let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
        let mut n = 0u32;
        for b in 0u16..=255u16 {
            if !present[b as usize] {
                bs.push(b as u8);
                cs.push(256 + n);
                n += 1;
            }
        }
        let mut byte_to_char = ['\0'; 256];
        let mut char_to_byte = HashMap::with_capacity(256);
        for (b, c) in bs.into_iter().zip(cs.into_iter()) {
            let ch = char::from_u32(c).expect("valid GPT-2 unicode char");
            byte_to_char[b as usize] = ch;
            char_to_byte.insert(ch, b);
        }
        Self {
            byte_to_char,
            char_to_byte,
        }
    }

    #[inline]
    pub fn encode_bytes(&self, bytes: &[u8]) -> String {
        let mut out = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            out.push(self.byte_to_char[b as usize]);
        }
        out
    }

    #[inline]
    pub fn decode_str(&self, tok: &str) -> Vec<u8> {
        let mut out = Vec::with_capacity(tok.len());
        for ch in tok.chars() {
            if let Some(&b) = self.char_to_byte.get(&ch) {
                out.push(b);
            } else {
                let mut buf = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
        out
    }
}

struct TokenCache {
    map: HashMap<String, Vec<u32>>,
    order: VecDeque<String>,
    cap: usize,
}

impl TokenCache {
    fn new(cap: usize) -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
            cap,
        }
    }

    fn get(&self, key: &str) -> Option<Vec<u32>> {
        self.map.get(key).cloned()
    }

    fn insert(&mut self, key: String, val: Vec<u32>) {
        if self.cap == 0 || key.len() > 2048 {
            return;
        }
        if self.map.contains_key(&key) {
            return;
        }
        while self.order.len() >= self.cap {
            if let Some(old) = self.order.pop_front() {
                self.map.remove(&old);
            }
        }
        self.order.push_back(key.clone());
        self.map.insert(key, val);
    }
}

/// Native Rust byte-level tokenizer supporting both:
/// - Exact merge-rank BPE (`encode`) when `merges` are available
/// - Exact `mte_server.py::BasaltTokenizer` greedy longest-match (`encode_greedy`)
pub struct Tokenizer {
    pub id_to_tok: Vec<String>,
    pub tok_to_id: HashMap<String, u32>,
    /// Merge table: ((left_id as u64) << 32) | right_id -> ((rank as u64) << 32) | merged_id
    merges: HashMap<u64, u64>,
    special_tokens_sorted: Vec<(String, u32)>,
    special_first_byte: [bool; 256],
    special_ids: HashSet<u32>,
    /// Exact regex matching `mte_server.py::BasaltTokenizer._special_re`.
    greedy_special_re: Option<Regex>,
    /// Qwen3/Qwen4 pre-tokenizer pattern (without lookahead; lookahead handled in code).
    pre_re: Regex,
    alphabet: ByteAlphabet,
    pub eos_id: u32,
    pub bos_id: Option<u32>,
    pub pad_id: u32,
    pub chat_template: Option<String>,
    pub has_embedded_vision: bool,
    cache: Mutex<TokenCache>,
}

impl std::fmt::Debug for Tokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tokenizer")
            .field("vocab_size", &self.id_to_tok.len())
            .field("merges", &self.merges.len())
            .field("specials", &self.special_tokens_sorted.len())
            .field("eos_id", &self.eos_id)
            .finish()
    }
}

impl Tokenizer {
    /// Load tokenizer directly from a `.gguf` or `.basalt` model file (read-only header read).
    pub fn from_model_path(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        let lower = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let data = if lower.ends_with(".basalt") {
            parse_basalt_vocab(p)?
        } else {
            parse_gguf_vocab(p)?
        };
        Ok(Self::from_vocab_data(data))
    }

    /// Build a tokenizer from parsed `VocabData`.
    pub fn from_vocab_data(data: VocabData) -> Self {
        let mut tok_to_id = HashMap::with_capacity(data.tokens.len());
        let have_tt = data.token_types.len() == data.tokens.len();
        let mut special_tokens_sorted: Vec<(String, u32)> = Vec::new();
        let mut special_first_byte = [false; 256];
        let mut special_ids = HashSet::new();
        let mut greedy_special_set: HashSet<String> = HashSet::new();

        let base_specials = [
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
            "<tool_response>",
            "</tool_response>",
            "<|vision_start|>",
            "<|image_pad|>",
            "<|vision_end|>",
            "<|video_pad|>",
        ];
        let pipe_re = Regex::new(r"^<\|[^|\s]+\|>$").expect("valid special regex");

        for (idx, tok) in data.tokens.iter().enumerate() {
            let tid = idx as u32;
            if tok.is_empty() {
                continue;
            }
            tok_to_id.entry(tok.clone()).or_insert(tid);

            let tt = if have_tt { data.token_types[idx] } else { 1 };
            let is_base_special = base_specials.contains(&tok.as_str());
            let is_pipe_special = pipe_re.is_match(tok);

            // Track exact set used by mte_server.py::BasaltTokenizer._special_re
            if matches!(
                tok.as_str(),
                "<|im_start|>" | "<|im_end|>" | "<|endoftext|>" | "<think>" | "</think>"
            ) || is_pipe_special
            {
                greedy_special_set.insert(tok.clone());
            }

            if tt == 3 || tt == 4 || tt == 6 || is_base_special || is_pipe_special {
                special_ids.insert(tid);
                special_first_byte[tok.as_bytes()[0] as usize] = true;
                special_tokens_sorted.push((tok.clone(), tid));
            }
        }
        special_tokens_sorted.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        // Build greedy_special_re matching mte_server.py
        let mut greedy_avail: Vec<String> = greedy_special_set.into_iter().collect();
        greedy_avail.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        let greedy_special_re = if greedy_avail.is_empty() {
            None
        } else {
            let pat = greedy_avail
                .iter()
                .map(|t| regex::escape(t))
                .collect::<Vec<_>>()
                .join("|");
            Regex::new(&format!("({})", pat)).ok()
        };

        // Build merge table: (left_id, right_id) -> (rank, merged_id)
        let mut merges = HashMap::with_capacity(data.merges.len());
        for (rank, m) in data.merges.iter().enumerate() {
            if let Some((a, b)) = m.split_once(' ') {
                if let (Some(&ia), Some(&ib)) = (tok_to_id.get(a), tok_to_id.get(b)) {
                    let mut ab = String::with_capacity(a.len() + b.len());
                    ab.push_str(a);
                    ab.push_str(b);
                    if let Some(&im) = tok_to_id.get(&ab) {
                        let key = ((ia as u64) << 32) | (ib as u64);
                        let val = ((rank as u64) << 32) | (im as u64);
                        merges.entry(key).or_insert(val);
                    }
                }
            }
        }

        let eos_id = data
            .eos_token_id
            .or_else(|| tok_to_id.get("<|im_end|>").copied())
            .unwrap_or(DEFAULT_EOS_TOKEN_ID);
        let pad_id = data
            .pad_token_id
            .or_else(|| tok_to_id.get("<|endoftext|>").copied())
            .unwrap_or(DEFAULT_PAD_TOKEN_ID);

        // Pre-tokenizer pattern (Qwen35/Qwen4; trailing whitespace lookahead refined in pretokenize())
        let pre_re = Regex::new(
            r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+",
        )
        .expect("valid pretokenizer regex");

        Self {
            id_to_tok: data.tokens,
            tok_to_id,
            merges,
            special_tokens_sorted,
            special_first_byte,
            special_ids,
            greedy_special_re,
            pre_re,
            alphabet: ByteAlphabet::new(),
            eos_id,
            bos_id: data.bos_token_id,
            pad_id,
            chat_template: data.chat_template,
            has_embedded_vision: data.has_embedded_vision,
            cache: Mutex::new(TokenCache::new(LRU_CACHE_CAPACITY)),
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_tok.len()
    }

    pub fn has_merges(&self) -> bool {
        !self.merges.is_empty()
    }

    pub fn token_id(&self, tok: &str) -> Option<u32> {
        self.tok_to_id.get(tok).copied()
    }

    pub fn is_special_token(&self, id: u32) -> bool {
        self.special_ids.contains(&id)
    }

    /// Match a special/added token at byte position `pos` (longest-match-first).
    fn match_special(&self, text: &str, pos: usize, exclude: Option<&HashSet<u32>>) -> Option<(&str, u32)> {
        let bytes = text.as_bytes();
        if pos >= bytes.len() || !self.special_first_byte[bytes[pos] as usize] {
            return None;
        }
        let tail = &text[pos..];
        for (tok, id) in &self.special_tokens_sorted {
            if tail.starts_with(tok.as_str()) {
                if let Some(ex) = exclude {
                    if ex.contains(id) {
                        continue;
                    }
                }
                return Some((tok.as_str(), *id));
            }
        }
        None
    }

    /// Encode using exact merge-rank byte-level BPE (falls back to greedy if no merges loaded).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        if self.tok_to_id.is_empty() {
            return vec![785, 6722, 315, 9625, 374];
        }
        if self.merges.is_empty() {
            return self.encode_greedy(text);
        }
        if let Some(cached) = self.cache.lock().get(text) {
            return cached;
        }
        let out = self.encode_with_options(text, None);
        self.cache.lock().insert(text.to_string(), out.clone());
        out
    }

    /// Encode with optional set of special/added token IDs excluded from special matching.
    pub fn encode_with_options(&self, text: &str, exclude_added: Option<&HashSet<u32>>) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        if self.merges.is_empty() {
            return self.encode_greedy(text);
        }
        let mut out = Vec::with_capacity(text.len() / 2 + 4);
        let mut pos = 0usize;
        let n = text.len();
        while pos < n {
            if let Some((tok, id)) = self.match_special(text, pos, exclude_added) {
                out.push(id);
                pos += tok.len();
                continue;
            }
            let mut end = pos + 1;
            while end < n && (!text.is_char_boundary(end) || self.match_special(text, end, exclude_added).is_none()) {
                end += 1;
            }
            let piece = &text[pos..end];
            self.encode_bpe_piece(piece, &mut out);
            pos = end;
        }
        out
    }

    fn encode_bpe_piece(&self, piece: &str, out: &mut Vec<u32>) {
        let mut pos = 0usize;
        while pos < piece.len() {
            let Some(m) = self.pre_re.find(&piece[pos..]) else {
                break;
            };
            let start = pos + m.start();
            let mut end = pos + m.end();
            // Apply `\s+(?!\S)` refinement when a whitespace run precedes non-whitespace
            if end < piece.len() {
                let seg = &piece[start..end];
                if seg.chars().all(|c| c.is_whitespace()) && !seg.contains('\n') && !seg.contains('\r') {
                    if let Some((last_idx, _)) = seg.char_indices().last() {
                        if last_idx > 0 {
                            end = start + last_idx;
                        }
                    }
                }
            }
            if start > pos {
                self.bpe_chunk(&piece[pos..start], out);
            }
            self.bpe_chunk(&piece[start..end], out);
            pos = end;
        }
    }

    fn bpe_chunk(&self, chunk: &str, out: &mut Vec<u32>) {
        if chunk.is_empty() {
            return;
        }
        let encoded = self.alphabet.encode_bytes(chunk.as_bytes());
        if let Some(&whole) = self.tok_to_id.get(&encoded) {
            if !self.special_ids.contains(&whole) {
                out.push(whole);
                return;
            }
        }
        let mut word: Vec<u32> = Vec::with_capacity(encoded.chars().count());
        let mut buf = [0u8; 4];
        for ch in encoded.chars() {
            let s = ch.encode_utf8(&mut buf);
            if let Some(&id) = self.tok_to_id.get(s) {
                word.push(id);
            }
        }
        while word.len() > 1 {
            let mut best_rank = u32::MAX;
            let mut best_id = u32::MAX;
            for w in word.windows(2) {
                let key = ((w[0] as u64) << 32) | (w[1] as u64);
                if let Some(&val) = self.merges.get(&key) {
                    let rank = (val >> 32) as u32;
                    if rank < best_rank {
                        best_rank = rank;
                        best_id = val as u32;
                    }
                }
            }
            if best_rank == u32::MAX {
                break;
            }
            let mut nw = Vec::with_capacity(word.len());
            let mut k = 0;
            while k < word.len() {
                if k + 1 < word.len() {
                    let key = ((word[k] as u64) << 32) | (word[k + 1] as u64);
                    if let Some(&val) = self.merges.get(&key) {
                        if (val >> 32) as u32 == best_rank {
                            nw.push(best_id);
                            k += 2;
                            continue;
                        }
                    }
                }
                nw.push(word[k]);
                k += 1;
            }
            word = nw;
        }
        out.extend(word);
    }

    /// Exact parity with `mte_server.py::BasaltTokenizer.encode()` (32-char greedy longest-match).
    pub fn encode_greedy(&self, text: &str) -> Vec<u32> {
        if self.tok_to_id.is_empty() {
            return vec![785, 6722, 315, 9625, 374];
        }
        let mut ids = Vec::with_capacity(text.len() / 2 + 4);
        let mut parts: Vec<&str> = Vec::new();
        if let Some(ref re) = self.greedy_special_re {
            let mut last = 0;
            for m in re.find_iter(text) {
                if m.start() > last {
                    parts.push(&text[last..m.start()]);
                }
                parts.push(m.as_str());
                last = m.end();
            }
            if last < text.len() {
                parts.push(&text[last..]);
            }
        } else {
            parts.push(text);
        }

        for part in parts {
            if part.is_empty() {
                continue;
            }
            if let Some(ref re) = self.greedy_special_re {
                if let Some(m) = re.find(part) {
                    if m.start() == 0 && m.end() == part.len() {
                        if let Some(&sp_id) = self.tok_to_id.get(part) {
                            ids.push(sp_id);
                            continue;
                        }
                    }
                }
            }
            let enc_str = self.alphabet.encode_bytes(part.as_bytes());
            let char_indices: Vec<usize> = enc_str.char_indices().map(|(i, _)| i).collect();
            let n = char_indices.len();
            let mut i = 0;
            while i < n {
                let max_l = (n - i).min(32);
                let byte_start = char_indices[i];
                let mut matched = false;
                for l in (1..=max_l).rev() {
                    let byte_end = if i + l < n {
                        char_indices[i + l]
                    } else {
                        enc_str.len()
                    };
                    if let Some(&tid) = self.tok_to_id.get(&enc_str[byte_start..byte_end]) {
                        ids.push(tid);
                        i += l;
                        matched = true;
                        break;
                    }
                }
                if !matched {
                    let byte_end = if i + 1 < n {
                        char_indices[i + 1]
                    } else {
                        enc_str.len()
                    };
                    let tid = self
                        .tok_to_id
                        .get(&enc_str[byte_start..byte_end])
                        .copied()
                        .unwrap_or(0);
                    ids.push(tid);
                    i += 1;
                }
            }
        }
        ids
    }

    /// Raw bytes for a single token id (matches `mte_server.py::BasaltTokenizer.token_bytes`).
    pub fn token_bytes(&self, tid: u32) -> Vec<u8> {
        let Some(tok) = self.id_to_tok.get(tid as usize) else {
            return Vec::new();
        };
        if tid == self.eos_id || tok == "<|im_end|>" || tok == "<|endoftext|>" {
            return Vec::new();
        }
        self.alphabet.decode_str(tok)
    }

    /// Decode token IDs back to UTF-8 string (lossy replacement on ill-formed sequences).
    pub fn decode(&self, ids: &[u32]) -> String {
        self.decode_with_options(ids, true)
    }

    /// Decode token IDs with optional special-token skipping.
    pub fn decode_with_options(&self, ids: &[u32], skip_special_tokens: bool) -> String {
        if self.id_to_tok.is_empty() {
            return ids
                .iter()
                .map(|x| x.to_string())
                .collect::<Vec<_>>()
                .join(" ");
        }
        let mut out = Vec::with_capacity(ids.len() * 4);
        for &tid in ids {
            let Some(tok) = self.id_to_tok.get(tid as usize) else {
                continue;
            };
            if skip_special_tokens
                && (tid == self.eos_id || tok == "<|im_end|>" || tok == "<|endoftext|>")
            {
                continue;
            }
            if self.special_ids.contains(&tid) {
                if !skip_special_tokens {
                    out.extend_from_slice(tok.as_bytes());
                }
                continue;
            }
            out.extend_from_slice(&self.alphabet.decode_str(tok));
        }
        String::from_utf8_lossy(&out).into_owned()
    }
}

/// Stateful incremental UTF-8 decoder for byte-level BPE token streams.
/// Holds back incomplete multi-byte sequences until the following token completes them.
pub struct StreamingTokenDecoder<'a> {
    tok: &'a Tokenizer,
    pending: Vec<u8>,
}

impl<'a> StreamingTokenDecoder<'a> {
    pub fn new(tok: &'a Tokenizer) -> Self {
        Self {
            tok,
            pending: Vec::new(),
        }
    }

    pub fn push(&mut self, tid: u32) -> String {
        if self.tok.id_to_tok.is_empty() {
            return tid.to_string();
        }
        let raw = self.tok.token_bytes(tid);
        if raw.is_empty() {
            return String::new();
        }
        self.pending.extend_from_slice(&raw);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        let s = std::str::from_utf8(&self.pending[..valid_up_to]).unwrap();
                        out.push_str(s);
                        self.pending.drain(..valid_up_to);
                    }
                    if let Some(error_len) = err.error_len() {
                        // Definitely invalid bytes: emit U+FFFD and drop them.
                        out.push('\u{FFFD}');
                        self.pending.drain(..error_len);
                    } else {
                        // Incomplete multi-byte UTF-8 sequence at end: wait for next token.
                        break;
                    }
                }
            }
        }
        out
    }

    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}
