//! Streaming & final `<think>...</think>` splitter and `<tool_call>` JSON/XML parser.
//! Compatible with OpenAI Chat Completions, OpenAI Responses, and Anthropic Messages.

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::LazyLock;
use std::time::{SystemTime, UNIX_EPOCH};

static CALL_SEQ: AtomicU64 = AtomicU64::new(1);

static TOOL_CALL_TAG_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)<tool_call>\s*(.*?)\s*</tool_call>").unwrap());
static TOOL_CALL_UNCLOSED_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)<tool_call>\s*(\{.*?\})\s*(?:</tool_call>|$)").unwrap());
static FENCED_JSON_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?is)```(?:json)?\s*(.*?)\s*```").unwrap());
static XML_FN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?is)<function\s*=\s*([^\s>]+)\s*>(.*?)</function>").unwrap());
static XML_PARAM_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?is)<parameter\s*=\s*([^\s>]+)\s*>(.*?)</parameter>").unwrap());
static DUP_COMMA_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r",\s*,+").unwrap());
static TRAIL_COMMA_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r",\s*([}\]])").unwrap());

/// Parsed tool call normalized for OpenAI and Anthropic responses.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    /// Raw JSON string of arguments (OpenAI `function.arguments`).
    pub arguments: String,
}

impl ParsedToolCall {
    pub fn new(name: impl Into<String>, args_val: Value) -> Self {
        let arguments = match args_val {
            Value::String(s) => s,
            other => serde_json::to_string(&other).unwrap_or_else(|_| "{}".to_string()),
        };
        let seq = CALL_SEQ.fetch_add(1, Ordering::Relaxed);
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.subsec_nanos() as u64)
            .unwrap_or(0);
        let mixed = ((ts & 0xFFFF_FFFF) << 16) ^ (seq & 0xFFFF_FFFF_FFFF);
        Self {
            id: format!("call_{:012x}", mixed & 0xFFFF_FFFF_FFFF),
            name: name.into(),
            arguments,
        }
    }

    pub fn arguments_value(&self) -> Value {
        serde_json::from_str(&self.arguments).unwrap_or_else(|_| json!({}))
    }

    /// OpenAI Chat Completions tool_call object.
    pub fn to_openai_json(&self) -> Value {
        json!({
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": self.arguments,
            }
        })
    }

    /// Anthropic Messages `tool_use` content block.
    pub fn to_anthropic_block(&self) -> Value {
        json!({
            "type": "tool_use",
            "id": self.id.replace("call_", "toolu_"),
            "name": self.name,
            "input": self.arguments_value(),
        })
    }
}

fn repair_json_text(raw: &str) -> String {
    let s = raw.trim();
    if s.is_empty() {
        return String::new();
    }
    let s = DUP_COMMA_RE.replace_all(s, ",");
    TRAIL_COMMA_RE.replace_all(&s, "$1").into_owned()
}

fn safe_json_loads(raw: &str) -> Option<Value> {
    if let Ok(v) = serde_json::from_str::<Value>(raw) {
        return Some(v);
    }
    let repaired = repair_json_text(raw);
    serde_json::from_str::<Value>(&repaired).ok()
}

fn normalize_tool_call_obj(obj: &Value) -> Option<ParsedToolCall> {
    let map = obj.as_object()?;
    let name = map
        .get("name")
        .and_then(|v| v.as_str())
        .or_else(|| {
            map.get("function")
                .and_then(|f| f.get("name"))
                .and_then(|v| v.as_str())
        })?;
    if name.is_empty() {
        return None;
    }
    let args = map
        .get("arguments")
        .or_else(|| map.get("input"))
        .or_else(|| map.get("function").and_then(|f| f.get("arguments")))
        .cloned()
        .unwrap_or_else(|| json!({}));
    Some(ParsedToolCall::new(name, args))
}

fn parse_xml_tool_call(raw: &str) -> Option<ParsedToolCall> {
    let fm = XML_FN_RE.captures(raw)?;
    let fn_name = fm.get(1)?.as_str().trim().trim_matches(|c| c == '"' || c == '\'');
    let fn_body = fm.get(2)?.as_str();
    let mut args = Map::new();
    for pm in XML_PARAM_RE.captures_iter(fn_body) {
        let k = pm.get(1)?.as_str().trim().trim_matches(|c| c == '"' || c == '\'');
        let v_raw = pm.get(2)?.as_str().trim();
        let v = serde_json::from_str::<Value>(v_raw)
            .unwrap_or_else(|_| Value::String(v_raw.to_string()));
        args.insert(k.to_string(), v);
    }
    Some(ParsedToolCall::new(fn_name, Value::Object(args)))
}

/// Extract `<tool_call>...</tool_call>` (JSON or Qwen XML `<function=...>`) into tool calls.
/// Returns `(cleaned_visible_text, calls)`.
pub fn extract_tool_calls(text: &str) -> (String, Vec<ParsedToolCall>) {
    if text.is_empty() {
        return (String::new(), Vec::new());
    }
    let mut calls = Vec::new();
    let parse_inner = |raw: &str| -> Option<ParsedToolCall> {
        let trimmed = raw.trim();
        if trimmed.contains("<function=") {
            if let Some(c) = parse_xml_tool_call(trimmed) {
                return Some(c);
            }
        }
        if let Some(obj) = safe_json_loads(trimmed) {
            if let Some(c) = normalize_tool_call_obj(&obj) {
                return Some(c);
            }
        }
        parse_xml_tool_call(trimmed)
    };

    let mut cleaned = TOOL_CALL_TAG_RE
        .replace_all(text, |caps: &regex::Captures| {
            if let Some(tc) = parse_inner(&caps[1]) {
                calls.push(tc);
                String::new()
            } else {
                caps[0].to_string()
            }
        })
        .into_owned();

    if calls.is_empty() && cleaned.contains("<tool_call>") {
        cleaned = TOOL_CALL_UNCLOSED_RE
            .replace_all(&cleaned, |caps: &regex::Captures| {
                if let Some(tc) = parse_inner(&caps[1]) {
                    calls.push(tc);
                    String::new()
                } else {
                    caps[0].to_string()
                }
            })
            .into_owned();
    }

    if calls.is_empty() {
        cleaned = FENCED_JSON_RE
            .replace_all(&cleaned, |caps: &regex::Captures| {
                if let Some(obj) = safe_json_loads(caps[1].trim()) {
                    if let Some(m) = obj.as_object() {
                        if m.contains_key("name") && (m.contains_key("arguments") || m.contains_key("input")) {
                            if let Some(tc) = normalize_tool_call_obj(&obj) {
                                calls.push(tc);
                                return String::new();
                            }
                        }
                    }
                }
                caps[0].to_string()
            })
            .into_owned();
    }

    (cleaned.trim().to_string(), calls)
}

/// Strip optional `<think>...</think>` prefix and markdown fences, repairing common comma glitches.
pub fn extract_json_content(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    let mut think_part = "";
    let mut body = text;
    if let Some(pos) = body.rfind("</think>") {
        let end = pos + "</think>".len();
        think_part = &body[..end];
        body = body[end..].trim();
    }
    let body_owned = if let Some(caps) = FENCED_JSON_RE.captures(body) {
        caps[1].trim().to_string()
    } else {
        body.to_string()
    };
    if let Some(parsed) = safe_json_loads(&body_owned) {
        let clean = serde_json::to_string(&parsed).unwrap_or(body_owned);
        if !think_part.is_empty() {
            format!("{}{}", think_part, clean)
        } else {
            clean
        }
    } else {
        text.to_string()
    }
}

/// Split `<think>...</think>` blocks into `(reasoning_content, visible_content)`.
pub fn split_think_content(text: &str) -> (String, String) {
    const OPEN: &str = "<think>";
    const CLOSE: &str = "</think>";
    let mut reasoning_parts = Vec::new();
    let mut content_parts = Vec::new();
    let mut pos = 0usize;
    while pos < text.len() {
        let rest = &text[pos..];
        let Some(o_rel) = rest.find(OPEN) else {
            content_parts.push(rest);
            break;
        };
        if o_rel > 0 {
            content_parts.push(&rest[..o_rel]);
        }
        let after_open = &rest[o_rel + OPEN.len()..];
        let Some(c_rel) = after_open.find(CLOSE) else {
            reasoning_parts.push(after_open);
            break;
        };
        reasoning_parts.push(&after_open[..c_rel]);
        pos += o_rel + OPEN.len() + c_rel + CLOSE.len();
    }
    let reasoning = reasoning_parts.join("").trim().to_string();
    let content = content_parts.join("").trim().to_string();
    (reasoning, content)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ThinkEvent {
    Reasoning(String),
    Content(String),
}

/// Chunk-boundary-safe streaming splitter emitting `Reasoning(s)` or `Content(s)`.
#[derive(Debug, Clone, Default)]
pub struct ThinkStreamSplitter {
    buf: String,
    in_think: bool,
}

impl ThinkStreamSplitter {
    const OPEN: &'static str = "<think>";
    const CLOSE: &'static str = "</think>";

    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_initial_think(in_think: bool) -> Self {
        Self {
            buf: String::new(),
            in_think,
        }
    }

    pub fn in_think(&self) -> bool {
        self.in_think
    }

    fn partial_suffix_len(s: &str, tag: &str) -> usize {
        let max_k = s.len().min(tag.len() - 1);
        for k in (1..=max_k).rev() {
            if s.is_char_boundary(s.len() - k) && s.ends_with(&tag[..k]) {
                return k;
            }
        }
        0
    }

    pub fn feed(&mut self, chunk: &str) -> Vec<ThinkEvent> {
        if chunk.is_empty() {
            return Vec::new();
        }
        self.buf.push_str(chunk);
        let mut events = Vec::new();
        while !self.buf.is_empty() {
            if self.in_think {
                if let Some(idx) = self.buf.find(Self::CLOSE) {
                    if idx > 0 {
                        events.push(ThinkEvent::Reasoning(self.buf[..idx].to_string()));
                    }
                    self.buf.drain(..idx + Self::CLOSE.len());
                    self.in_think = false;
                    continue;
                }
                let keep = Self::partial_suffix_len(&self.buf, Self::CLOSE);
                let emit_end = self.buf.len() - keep;
                if emit_end > 0 {
                    events.push(ThinkEvent::Reasoning(self.buf[..emit_end].to_string()));
                    self.buf.drain(..emit_end);
                }
                break;
            } else {
                if let Some(idx) = self.buf.find(Self::OPEN) {
                    if idx > 0 {
                        events.push(ThinkEvent::Content(self.buf[..idx].to_string()));
                    }
                    self.buf.drain(..idx + Self::OPEN.len());
                    self.in_think = true;
                    continue;
                }
                let keep = Self::partial_suffix_len(&self.buf, Self::OPEN);
                let emit_end = self.buf.len() - keep;
                if emit_end > 0 {
                    events.push(ThinkEvent::Content(self.buf[..emit_end].to_string()));
                    self.buf.drain(..emit_end);
                }
                break;
            }
        }
        events
    }

    pub fn flush(&mut self) -> Vec<ThinkEvent> {
        if self.buf.is_empty() {
            return Vec::new();
        }
        let rem = std::mem::take(&mut self.buf);
        if self.in_think {
            vec![ThinkEvent::Reasoning(rem)]
        } else {
            vec![ThinkEvent::Content(rem)]
        }
    }
}
