//! Structured Output / LLGuidance integration contract (#29) and OpenAI
//! `prediction` field validation/forwarding (#37).

use crate::backend::BackendError;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub const MAX_PREDICTION_BYTES: usize = 256 * 1024;
pub const MAX_GUARDED_JSON_BYTES: usize = 4 * 1024 * 1024;

/// Parsed OpenAI Predicted Outputs field (`prediction: { type: "content", content: ... }`).
///
/// Forwarded to the speculative decoding engine so known prefixes can be verified in parallel
/// instead of skipping the main model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PredictionSpec {
    pub kind: String,
    pub content: String,
    pub byte_len: usize,
}

impl PredictionSpec {
    /// Parse and validate an optional `prediction` field from OpenAI/compatible request JSON.
    pub fn parse_from_body(body: &Value) -> Result<Option<Self>, BackendError> {
        let Some(raw) = body.get("prediction").filter(|v| !v.is_null()) else {
            return Ok(None);
        };
        let obj = raw
            .as_object()
            .ok_or_else(|| BackendError::bad_request("prediction must be a JSON object"))?;
        let kind = obj
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| BackendError::bad_request("prediction.type must be 'content'"))?;
        if kind != "content" {
            return Err(BackendError::bad_request(
                "unsupported prediction.type; only 'content' is supported",
            ));
        }
        let content = match obj.get("content") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Array(parts)) => {
                let mut joined = String::new();
                for p in parts {
                    let pt = p.get("type").and_then(Value::as_str).unwrap_or("");
                    if pt != "text" {
                        return Err(BackendError::bad_request(
                            "prediction.content array items must have type 'text'",
                        ));
                    }
                    let t = p.get("text").and_then(Value::as_str).ok_or_else(|| {
                        BackendError::bad_request("prediction.content text item missing text")
                    })?;
                    joined.push_str(t);
                    if joined.len() > MAX_PREDICTION_BYTES {
                        return Err(BackendError::new(413, "prediction.content exceeds byte limit"));
                    }
                }
                joined
            }
            _ => {
                return Err(BackendError::bad_request(
                    "prediction.content must be a string or array of text parts",
                ));
            }
        };
        if content.len() > MAX_PREDICTION_BYTES {
            return Err(BackendError::new(413, "prediction.content exceeds byte limit"));
        }
        if content.is_empty() {
            return Ok(None);
        }
        let byte_len = content.len();
        Ok(Some(Self {
            kind: "content".to_string(),
            content,
            byte_len,
        }))
    }

    pub fn to_metadata(&self) -> Value {
        json!({
            "type": self.kind,
            "byte_len": self.byte_len,
            "forwarded": true,
        })
    }
}

/// Grammar backend identifier reported for #29 LLGuidance / native JGEN observability.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GrammarBackendKind {
    NativeJgen,
    Llguidance,
    PromptToolAdapter,
}

impl GrammarBackendKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NativeJgen => "native_jgen",
            Self::Llguidance => "llguidance",
            Self::PromptToolAdapter => "prompt_tool_adapter",
        }
    }
}

/// Zero-leak incremental JSON byte guard used when structured output is requested.
///
/// Ensures no invalid prefix bytes (e.g. non-JSON prose, unbalanced closers, or trailing garbage
/// after the root JSON object closes) are ever leaked into the SSE stream.
#[derive(Debug, Default)]
pub struct ZeroLeakJsonGuard {
    buf: String,
    depth: usize,
    in_string: bool,
    escape: bool,
    started: bool,
    finished: bool,
}

impl ZeroLeakJsonGuard {
    pub fn new() -> Self {
        Self::default()
    }

    /// Push a chunk and verify it remains a valid prefix of a single JSON object/array.
    pub fn push(&mut self, chunk: &str) -> Result<(), &'static str> {
        if self.buf.len().saturating_add(chunk.len()) > MAX_GUARDED_JSON_BYTES {
            return Err("structured output exceeded byte limit");
        }
        for ch in chunk.chars() {
            if self.finished {
                if ch.is_ascii_whitespace() {
                    continue;
                }
                return Err("trailing non-whitespace token after JSON root");
            }
            if !self.started {
                if ch.is_ascii_whitespace() {
                    continue;
                }
                if ch == '{' || ch == '[' {
                    self.started = true;
                    self.depth = 1;
                    continue;
                }
                return Err("invalid leading token before JSON root");
            }
            if self.in_string {
                if self.escape {
                    self.escape = false;
                } else if ch == '\\' {
                    self.escape = true;
                } else if ch == '"' {
                    self.in_string = false;
                }
                continue;
            }
            match ch {
                '"' => self.in_string = true,
                '{' | '[' => self.depth += 1,
                '}' | ']' => {
                    if self.depth == 0 {
                        return Err("unexpected closing bracket in JSON stream");
                    }
                    self.depth -= 1;
                    if self.depth == 0 {
                        self.finished = true;
                    }
                }
                _ => {}
            }
        }
        self.buf.push_str(chunk);
        Ok(())
    }

    /// Verify that the buffered output is complete and valid JSON.
    pub fn finalize(&self) -> Result<&str, &'static str> {
        if !self.started || !self.finished || self.in_string || self.depth != 0 {
            return Err("incomplete JSON output at end of stream");
        }
        serde_json::from_str::<Value>(&self.buf).map_err(|_| "invalid JSON syntax at finalization")?;
        Ok(&self.buf)
    }

    pub fn is_finished(&self) -> bool {
        self.finished
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prediction_parses_string_and_text_array_and_rejects_bad() {
        assert!(PredictionSpec::parse_from_body(&json!({})).unwrap().is_none());
        assert!(PredictionSpec::parse_from_body(&json!({ "prediction": { "type": "content", "content": "" } }))
            .unwrap()
            .is_none());

        let p = PredictionSpec::parse_from_body(&json!({
            "prediction": { "type": "content", "content": "fn main() {}" }
        }))
        .unwrap()
        .unwrap();
        assert_eq!(p.content, "fn main() {}");
        assert_eq!(p.byte_len, 12);

        let p2 = PredictionSpec::parse_from_body(&json!({
            "prediction": {
                "type": "content",
                "content": [
                    { "type": "text", "text": "hello " },
                    { "type": "text", "text": "world" }
                ]
            }
        }))
        .unwrap()
        .unwrap();
        assert_eq!(p2.content, "hello world");

        assert!(PredictionSpec::parse_from_body(&json!({
            "prediction": { "type": "other", "content": "x" }
        }))
        .is_err());
        assert!(PredictionSpec::parse_from_body(&json!({
            "prediction": "bad"
        }))
        .is_err());
    }

    #[test]
    fn zero_leak_json_guard_rejects_invalid_prefixes_and_trailing_garbage() {
        let mut g = ZeroLeakJsonGuard::new();
        assert!(g.push("  {\"a\":\"b\\\"}\"").is_ok());
        assert!(!g.is_finished());
        assert!(g.push("}").is_ok());
        assert!(g.is_finished());
        assert!(g.push("  \n").is_ok());
        assert!(g.finalize().is_ok());

        let mut g_bad_lead = ZeroLeakJsonGuard::new();
        assert!(g_bad_lead.push("Sure! {\"a\":1}").is_err());

        let mut g_bad_trail = ZeroLeakJsonGuard::new();
        assert!(g_bad_trail.push("{\"a\":1} oops").is_err());

        let mut g_incomplete = ZeroLeakJsonGuard::new();
        assert!(g_incomplete.push("{\"a\":1").is_ok());
        assert!(g_incomplete.finalize().is_err());
    }
}
