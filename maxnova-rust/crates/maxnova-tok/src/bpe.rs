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
const LITERAL_CACHE_MIN_BYTES: usize = 64;
const LITERAL_CACHE_MAX_BYTES: usize = 2 * 1024 * 1024;
const LITERAL_CACHE_CAPACITY: usize = 128;
const LITERAL_CACHE_MAX_TOTAL_TOKENS: usize = 4 * 1024 * 1024; // ~16 MiB max cached IDs

struct LiteralTokenCache {
    map: HashMap<([u8; 32], usize), Vec<u32>>,
    order: VecDeque<([u8; 32], usize)>,
    total_tokens: usize,
    cap: usize,
    max_tokens: usize,
}

impl LiteralTokenCache {
    fn new(cap: usize, max_tokens: usize) -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
            total_tokens: 0,
            cap,
            max_tokens,
        }
    }

    fn key(text: &str) -> ([u8; 32], usize) {
        use sha2::{Digest, Sha256};
        let digest: [u8; 32] = Sha256::digest(text.as_bytes()).into();
        (digest, text.len())
    }

    fn get(&self, key: &([u8; 32], usize)) -> Option<Vec<u32>> {
        self.map.get(key).cloned()
    }

    fn insert(&mut self, key: ([u8; 32], usize), val: Vec<u32>) {
        if self.cap == 0 || val.len() > self.max_tokens || self.map.contains_key(&key) {
            return;
        }
        while self.order.len() >= self.cap || self.total_tokens + val.len() > self.max_tokens {
            if let Some(old_key) = self.order.pop_front() {
                if let Some(old_val) = self.map.remove(&old_key) {
                    self.total_tokens = self.total_tokens.saturating_sub(old_val.len());
                }
            } else {
                break;
            }
        }
        self.total_tokens += val.len();
        self.order.push_back(key);
        self.map.insert(key, val);
    }
}

/// GPT-2 byte-to-unicode bijection table (256 entries).
#[derive(Debug, Clone)]
pub struct ByteAlphabet {
    #[allow(dead_code)]
    byte_to_char: [char; 256],
    /// Pre-encoded UTF-8 bytes for each raw input byte (len 1 or 2).
    byte_to_utf8: [[u8; 2]; 256],
    byte_to_utf8_len: [u8; 256],
    char_to_byte: HashMap<char, u8>,
}

/// Fast SWAR check: returns true iff all 8 bytes are printable ASCII (`!`..=`~`).
/// Note: `'!'` (0x21) ..= `'~'` (0x7E) are identity-mapped in GPT-2 byte-to-unicode.
#[inline(always)]
fn all_identity_ascii_8(word: u64) -> bool {
    const LO: u64 = 0x2121_2121_2121_2121;
    const HI: u64 = 0x7E7E_7E7E_7E7E_7E7E;
    const MSB: u64 = 0x8080_8080_8080_8080;
    let has_high = word & MSB;
    let ge_lo = word.wrapping_sub(LO) & MSB;
    let le_hi = HI.wrapping_sub(word) & MSB;
    (has_high | ge_lo | le_hi) == 0
}

#[inline(always)]
fn is_identity_ascii(b: u8) -> bool {
    b >= b'!' && b <= b'~'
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
        let mut byte_to_utf8 = [[0u8; 2]; 256];
        let mut byte_to_utf8_len = [0u8; 256];
        let mut char_to_byte = HashMap::with_capacity(256);
        for (b, c) in bs.into_iter().zip(cs.into_iter()) {
            let ch = char::from_u32(c).expect("valid GPT-2 unicode char");
            byte_to_char[b as usize] = ch;
            let mut tmp = [0u8; 4];
            let s = ch.encode_utf8(&mut tmp);
            debug_assert!(s.len() <= 2);
            byte_to_utf8_len[b as usize] = s.len() as u8;
            byte_to_utf8[b as usize][..s.len()].copy_from_slice(s.as_bytes());
            char_to_byte.insert(ch, b);
        }
        Self {
            byte_to_char,
            byte_to_utf8,
            byte_to_utf8_len,
            char_to_byte,
        }
    }

    #[inline]
    pub fn encode_bytes_into(&self, bytes: &[u8], out: &mut String) {
        out.clear();
        out.reserve(bytes.len() * 2);
        let mut i = 0usize;
        let len = bytes.len();
        // Fast path: bulk-copy contiguous identity-mapped printable ASCII runs using SWAR.
        while i < len {
            let run_start = i;
            while i + 8 <= len {
                let mut arr = [0u8; 8];
                arr.copy_from_slice(&bytes[i..i + 8]);
                if all_identity_ascii_8(u64::from_ne_bytes(arr)) {
                    i += 8;
                } else {
                    break;
                }
            }
            while i < len && is_identity_ascii(bytes[i]) {
                i += 1;
            }
            if i > run_start {
                // SAFETY: bytes[run_start..i] are strictly in 0x21..=0x7E (valid ASCII UTF-8).
                let s = unsafe { std::str::from_utf8_unchecked(&bytes[run_start..i]) };
                out.push_str(s);
                continue;
            }
            let b = bytes[i] as usize;
            let n = self.byte_to_utf8_len[b] as usize;
            // SAFETY: byte_to_utf8[b][..n] came from char::encode_utf8.
            let s = unsafe { std::str::from_utf8_unchecked(&self.byte_to_utf8[b][..n]) };
            out.push_str(s);
            i += 1;
        }
    }

    #[inline]
    pub fn encode_bytes(&self, bytes: &[u8]) -> String {
        let mut out = String::new();
        self.encode_bytes_into(bytes, &mut out);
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
    /// O(1) raw-byte -> single-byte token ID table (`u32::MAX` if absent in vocab).
    byte_to_id: [u32; 256],
    /// Precomputed flag: whether `byte_to_id[b]` is a reserved/special/stop/BOS/PAD ID.
    byte_is_reserved: [bool; 256],
    pub eos_id: u32,
    verified_qwen_stops: std::result::Result<Vec<i32>,String>,
    pub bos_id: Option<u32>,
    pub pad_id: u32,
    pub chat_template: Option<String>,
    pub has_embedded_vision: bool,
    cache: Mutex<TokenCache>,
    literal_cache: Mutex<LiteralTokenCache>,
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
        let data = if p.is_dir() && p.join("tokenizer.json").is_file() {
            crate::hf_json::parse_hf_tokenizer_dir(p)?
        } else if lower.ends_with(".basalt") {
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

        // Resolve once per real model vocab, not once per generated request.
        let verified_qwen_stops=(||->Result<Vec<i32>> {
            let mut result=Vec::new();
            if let Some(id)=data.eos_token_id {
                anyhow::ensure!((id as usize)<data.tokens.len()&&
                    !data.tokens[id as usize].is_empty()&&id<=i32::MAX as u32,
                    "declared EOS outside loaded vocabulary");
                result.push(id as i32);
            }
            for name in ["<|im_end|>","<|endoftext|>"] {
                let mut ids=data.tokens.iter().enumerate().filter(|(_,t)|t.as_str()==name);
                if let Some((id,_))=ids.next() {
                    anyhow::ensure!(ids.next().is_none()&&id<=i32::MAX as usize,
                        "ambiguous Qwen stop token {name}");
                    let id=id as i32;
                    if !result.contains(&id){result.push(id);}
                }
            }
            anyhow::ensure!(!result.is_empty(),"no verified EOS in loaded Qwen vocabulary");
            result.sort_unstable();
            Ok(result)
        })().map_err(|e|e.to_string());

        // Pre-tokenizer pattern (Qwen35/Qwen4; trailing whitespace lookahead refined in pretokenize())
        let pattern=if data.pre_tokenizer.as_deref()==Some("qwen4"){
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+"
        }else{
            r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+"
        };
        let pre_re=Regex::new(pattern)
        .expect("valid pretokenizer regex");

        let alphabet = ByteAlphabet::new();
        let mut byte_to_id = [u32::MAX; 256];
        let mut byte_is_reserved = [false; 256];
        for b in 0u16..=255u16 {
            let bi = b as usize;
            let n = alphabet.byte_to_utf8_len[bi] as usize;
            let s = unsafe { std::str::from_utf8_unchecked(&alphabet.byte_to_utf8[bi][..n]) };
            if let Some(&id) = tok_to_id.get(s) {
                byte_to_id[bi] = id;
                byte_is_reserved[bi] = special_ids.contains(&id)
                    || data.bos_token_id == Some(id)
                    || id == pad_id
                    || verified_qwen_stops
                        .as_ref()
                        .is_ok_and(|v| v.iter().any(|&x| x >= 0 && x as u32 == id));
            }
        }

        Self {
            id_to_tok: data.tokens,
            tok_to_id,
            merges,
            special_tokens_sorted,
            special_first_byte,
            special_ids,
            greedy_special_re,
            pre_re,
            alphabet,
            byte_to_id,
            byte_is_reserved,
            eos_id,
            verified_qwen_stops,
            bos_id: data.bos_token_id,
            pad_id,
            chat_template: data.chat_template,
            has_embedded_vision: data.has_embedded_vision,
            cache: Mutex::new(TokenCache::new(LRU_CACHE_CAPACITY)),
            literal_cache: Mutex::new(LiteralTokenCache::new(
                LITERAL_CACHE_CAPACITY,
                LITERAL_CACHE_MAX_TOTAL_TOKENS,
            )),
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

    /// Native Qwen stop list must be tied to the loaded vocabulary, not
    /// Qwen4's numeric IDs copied into another model. Keep the legacy eos_id
    /// decoding convenience separate from a generation permission.
    pub fn verified_qwen_stop_ids(&self) -> Result<Vec<i32>> {
        self.verified_qwen_stops.clone().map_err(anyhow::Error::msg)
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
            return Vec::new();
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

    /// Inference/token-count callers must not turn an incomplete vocabulary
    /// into fabricated IDs, silently dropped bytes or a greedy substitute.
    /// This checks byte coverage; family-specific token parity remains a
    /// separate oracle (e.g. native Qwen4 tiktoken or Qwen3.8).
    pub fn encode_verified(&self,text:&str)->Result<Vec<u32>>{
        anyhow::ensure!(!self.tok_to_id.is_empty()&&!self.merges.is_empty(),
            "verified BPE vocabulary/merges unavailable");
        anyhow::ensure!(text.len()<=4*1024*1024,"tokenizer input byte budget exceeded");
        let ids=self.encode(text);
        anyhow::ensure!(ids.len()<=1_048_576&&ids.iter().all(|id|(*id as usize)<self.id_to_tok.len()),
            "encoded token count or ID exceeds verified vocabulary");
        anyhow::ensure!(self.decode_with_options(&ids,false)==text,
            "encoded text failed exact byte round-trip; refusing partial/fabricated tokens");
        Ok(ids)
    }

    fn reserved_literal_id(&self,id:u32)->bool{
        self.special_ids.contains(&id)||self.bos_id==Some(id)||id==self.pad_id||
            self.verified_qwen_stops.as_ref().is_ok_and(|v|v.iter().any(|&x|x>=0&&x as u32==id))
    }
    /// A trusted template control must identify one exact special token in
    /// this loaded vocabulary. Numeric constants or duplicate labels are not
    /// valid evidence of control identity.
    pub fn verified_control_id(&self,label:&str)->Result<u32>{
        let mut hits=self.special_tokens_sorted.iter().filter(|(s,_)|s==label);
        let (_,id)=hits.next().ok_or_else(||anyhow::anyhow!("required template control absent: {label}"))?;
        anyhow::ensure!(hits.next().is_none()&&self.tok_to_id.get(label)==Some(id)&&self.id_to_tok.get(*id as usize).is_some_and(|s|s==label),"ambiguous template control: {label}");
        Ok(*id)
    }
    /// Literal text, including strings spelling protocol markers, must go
    /// through byte-level BPE without admitting any special/stop/BOS/PAD ID.
    /// No special-token cache and no greedy or lossy fallback. Byte equality
    /// is checked before UTF-8 decoding so U+FFFD cannot hide missing bytes.
    ///
    /// Uses a bounded SHA-256-keyed LRU cache for literal fragments in
    /// `[64 B, 2 MiB]` so repeated large system/#Tools prompts (e.g. ~300 KB)
    /// reuse their exact verified token IDs in sub-millisecond time.
    pub fn encode_literal_verified(&self, text: &str) -> Result<Vec<u32>> {
        if text.len() >= LITERAL_CACHE_MIN_BYTES && text.len() <= LITERAL_CACHE_MAX_BYTES {
            let key = LiteralTokenCache::key(text);
            if let Some(hit) = self.literal_cache.lock().get(&key) {
                return Ok(hit);
            }
            let ids = self.encode_literal_verified_uncached(text)?;
            self.literal_cache.lock().insert(key, ids.clone());
            return Ok(ids);
        }
        self.encode_literal_verified_uncached(text)
    }

    /// Uncached exact byte-level literal encoding (used by cache misses and parity tests).
    pub fn encode_literal_verified_uncached(&self, text: &str) -> Result<Vec<u32>> {
        anyhow::ensure!(!self.tok_to_id.is_empty() && !self.merges.is_empty(), "verified BPE vocabulary/merges unavailable");
        anyhow::ensure!(text.len() <= 4 * 1024 * 1024, "tokenizer input byte budget exceeded");
        let mut ids = Vec::new();
        self.encode_bpe_piece(text, &mut ids, true);
        anyhow::ensure!(ids.len() <= 1_048_576, "literal token count bound");
        let mut at = 0usize;
        for &id in &ids {
            anyhow::ensure!(!self.reserved_literal_id(id), "literal generated a reserved token ID");
            let token = self.id_to_tok.get(id as usize).ok_or_else(|| anyhow::anyhow!("literal token out of vocabulary"))?;
            let bytes = self.alphabet.decode_str(token);
            let next = at.checked_add(bytes.len()).ok_or_else(|| anyhow::anyhow!("literal byte overflow"))?;
            anyhow::ensure!(!bytes.is_empty() && text.as_bytes().get(at..next) == Some(bytes.as_slice()), "literal failed exact byte round-trip; refusing partial/fabricated tokens");
            at = next;
        }
        anyhow::ensure!(at == text.len(), "literal failed exact byte round-trip; refusing partial/fabricated tokens");
        Ok(ids)
    }

    /// Encode a batch of texts using scoped worker threads when workload is large enough.
    /// Guarantees 100% identical token IDs to calling `self.encode(t)` sequentially.
    pub fn encode_batch_parallel(&self, texts: &[&str]) -> Vec<Vec<u32>> {
        let total_bytes: usize = texts.iter().map(|t| t.len()).sum();
        if texts.len() < 4 || total_bytes < 8192 {
            return texts.iter().map(|t| self.encode(t)).collect();
        }
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(texts.len())
            .min(8);
        if n_threads <= 1 {
            return texts.iter().map(|t| self.encode(t)).collect();
        }
        let chunk_size = (texts.len() + n_threads - 1) / n_threads;
        let mut results: Vec<Vec<Vec<u32>>> = std::thread::scope(|s| {
            let handles: Vec<_> = texts
                .chunks(chunk_size)
                .map(|chunk| s.spawn(move || chunk.iter().map(|t| self.encode(t)).collect()))
                .collect();
            handles.into_iter().map(|h| h.join().expect("tok worker")).collect()
        });
        let mut out = Vec::with_capacity(texts.len());
        for mut part in results.drain(..) {
            out.append(&mut part);
        }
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
        let bytes = text.as_bytes();
        let n = bytes.len();
        let mut pos = 0usize;
        let mut enc_scratch = String::with_capacity(64);
        let mut word_scratch = Vec::with_capacity(64);
        while pos < n {
            if let Some((tok, id)) = self.match_special(text, pos, exclude_added) {
                out.push(id);
                pos += tok.len();
                continue;
            }
            // Fast byte scan: skip all bytes whose value cannot begin any special token.
            let mut end = pos + 1;
            while end < n {
                if self.special_first_byte[bytes[end] as usize]
                    && text.is_char_boundary(end)
                    && self.match_special(text, end, exclude_added).is_some()
                {
                    break;
                }
                end += 1;
            }
            let piece = &text[pos..end];
            self.encode_bpe_piece_scratch(piece, &mut out, false, &mut enc_scratch, &mut word_scratch);
            pos = end;
        }
        out
    }

    fn encode_bpe_piece(&self, piece: &str, out: &mut Vec<u32>, literal: bool) {
        let mut enc_scratch = String::with_capacity(64);
        let mut word_scratch = Vec::with_capacity(64);
        self.encode_bpe_piece_scratch(piece, out, literal, &mut enc_scratch, &mut word_scratch);
    }

    fn encode_bpe_piece_scratch(
        &self,
        piece: &str,
        out: &mut Vec<u32>,
        literal: bool,
        enc_scratch: &mut String,
        word_scratch: &mut Vec<u32>,
    ) {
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
                let first_b = seg.as_bytes()[0];
                // Fast skip: only check whitespace runs when first byte is ASCII space/tab/etc. or non-ASCII
                if (first_b <= b' ' || first_b >= 0x80)
                    && seg.chars().all(|c| c.is_whitespace())
                    && !seg.contains('\n')
                    && !seg.contains('\r')
                {
                    if let Some((last_idx, _)) = seg.char_indices().last() {
                        if last_idx > 0 {
                            end = start + last_idx;
                        }
                    }
                }
            }
            if start > pos {
                self.bpe_chunk_scratch(&piece[pos..start], out, literal, enc_scratch, word_scratch);
            }
            self.bpe_chunk_scratch(&piece[start..end], out, literal, enc_scratch, word_scratch);
            pos = end;
        }
    }

    fn bpe_chunk_scratch(
        &self,
        chunk: &str,
        out: &mut Vec<u32>,
        literal: bool,
        encoded: &mut String,
        word: &mut Vec<u32>,
    ) {
        if chunk.is_empty() {
            return;
        }
        let chunk_bytes = chunk.as_bytes();
        self.alphabet.encode_bytes_into(chunk_bytes, encoded);
        if let Some(&whole) = self.tok_to_id.get(encoded.as_str()) {
            if !self.special_ids.contains(&whole) && (!literal || !self.reserved_literal_id(whole)) {
                out.push(whole);
                return;
            }
        }
        // O(1) raw-byte lookup table instead of UTF-8 re-encoding + HashMap lookup per byte.
        word.clear();
        word.reserve(chunk_bytes.len());
        for &b in chunk_bytes {
            let id = self.byte_to_id[b as usize];
            if id != u32::MAX && (!literal || !self.byte_is_reserved[b as usize]) {
                word.push(id);
            }
        }
        // In-place BPE merge loop (zero heap allocations per merge iteration).
        while word.len() > 1 {
            let mut best_rank = u32::MAX;
            let mut best_id = u32::MAX;
            let mut best_pos = 0usize;
            for i in 0..(word.len() - 1) {
                let key = ((word[i] as u64) << 32) | (word[i + 1] as u64);
                if let Some(&val) = self.merges.get(&key) {
                    let rank = (val >> 32) as u32;
                    if rank < best_rank && (!literal || !self.reserved_literal_id(val as u32)) {
                        best_rank = rank;
                        best_id = val as u32;
                        best_pos = i;
                    }
                }
            }
            if best_rank == u32::MAX {
                break;
            }
            // Merge first winning pair at `best_pos` and scan remaining pairs from `best_pos + 2`
            // (exact same left-to-right semantics for equal-rank pairs).
            word[best_pos] = best_id;
            let mut write = best_pos + 1;
            let mut read = best_pos + 2;
            let len = word.len();
            while read < len {
                if read + 1 < len {
                    let key = ((word[read] as u64) << 32) | (word[read + 1] as u64);
                    if let Some(&val) = self.merges.get(&key) {
                        if (val >> 32) as u32 == best_rank && val as u32 == best_id {
                            word[write] = best_id;
                            write += 1;
                            read += 2;
                            continue;
                        }
                    }
                }
                word[write] = word[read];
                write += 1;
                read += 1;
            }
            word.truncate(write);
        }
        out.extend_from_slice(word);
    }

    /// Exact parity with `mte_server.py::BasaltTokenizer.encode()` (32-char greedy longest-match).
    pub fn encode_greedy(&self, text: &str) -> Vec<u32> {
        if self.tok_to_id.is_empty() {
            return Vec::new();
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
                    let Some(&tid)=self.tok_to_id.get(&enc_str[byte_start..byte_end]) else{
                        return Vec::new(); // never invent ID zero for missing bytes
                    };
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
            return String::new(); // no invented numeric "decoded" prose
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
