//! Protocol conversions (Anthropic Messages, OpenAI Responses, OpenAI Chat Completions),
//! think-tag streaming splitter, tool-call XML/JSON extractor, sampling validation & timings.
use crate::backend::DoneMetrics;
use serde_json::{json, Map, Value};
use uuid::Uuid;

pub const CTX_1M: usize = 1_048_576;

pub fn short_hex(len: usize) -> String {
    let s = Uuid::new_v4().simple().to_string();
    s[..len.min(s.len())].to_string()
}

pub fn now_unix_secs() -> u64 {
    chrono::Utc::now().timestamp().max(0) as u64
}

pub fn build_usage_dict(prompt_n: usize, comp_n: usize, reused_n: usize) -> Value {
    let hit = reused_n.min(prompt_n);
    json!({
        "prompt_tokens": prompt_n,
        "completion_tokens": comp_n,
        "total_tokens": prompt_n + comp_n,
        "prompt_tokens_details": { "cached_tokens": hit },
        "prompt_cache_hit_tokens": hit,
        "prompt_cache_miss_tokens": prompt_n.saturating_sub(hit),
    })
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

pub fn make_timings(
    done: &DoneMetrics,
    prompt_n: usize,
    comp_fallback: usize,
    request_id: &str,
    mode: &str,
    stream: bool,
    total_ms: f64,
    ttft_model_ms: Option<f64>,
    ttft_visible_ms: Option<f64>,
    first_32_ms: Option<f64>,
    max_itl_ms: f64,
) -> Value {
    let pf_ms = done.prompt_ms;
    let net_read_ms = done.net_read_ms;
    let dec_ms = done.decode_ms;
    let comp_n = if done.gen_n > 0 { done.gen_n } else { comp_fallback };
    let reused_n = done.reused;
    let read_n = done.read_n.unwrap_or_else(|| prompt_n.saturating_sub(reused_n));
    let eff_pf_ms = if net_read_ms > 0.0 && read_n > 0 {
        net_read_ms
    } else {
        pf_ms
    };
    let pf_tps = if eff_pf_ms > 0.0 && read_n > 0 {
        read_n as f64 * 1000.0 / eff_pf_ms
    } else {
        0.0
    };
    let dec_tps = if dec_ms > 0.0 && comp_n > 1 {
        (comp_n - 1) as f64 * 1000.0 / dec_ms
    } else if dec_ms > 0.0 {
        comp_n as f64 * 1000.0 / dec_ms
    } else {
        0.0
    };
    let d_pct = if done.drafts_offered > 0 {
        Some(round1(done.drafts_accepted as f64 * 100.0 / done.drafts_offered as f64))
    } else {
        None
    };
    let e_pct = if done.expert_lookups > 0 {
        Some(round1(done.expert_hits as f64 * 100.0 / done.expert_lookups as f64))
    } else {
        None
    };
    let kv_pct = if prompt_n > 0 {
        round1(reused_n as f64 * 100.0 / prompt_n as f64)
    } else {
        0.0
    };
    let tok_per_win = if done.windows > 0 && comp_n > 0 {
        Some(round2(comp_n as f64 / done.windows as f64))
    } else {
        None
    };
    let finish_reason = if done.finish_reason.is_empty() {
        "stop"
    } else {
        &done.finish_reason
    };

    json!({
        "request_id": request_id,
        "mode": mode,
        "streaming": stream,
        "delivery_mode": if stream { "sse_stream" } else { "buffered_full" },
        "tokenize_ms": 0.0,
        "ttft_model_ms": ttft_model_ms.map(round2),
        "ttft_visible_ms": ttft_visible_ms.map(round2),
        "first_32_ms": round2(first_32_ms.unwrap_or(total_ms)),
        "max_itl_ms": round2(max_itl_ms),
        "total_ms": round2(total_ms),
        "prefill_ms": round2(pf_ms),
        "net_read_ms": round2(net_read_ms),
        "prefill_tok_s": round2(pf_tps),
        "decode_ms": round2(dec_ms),
        "decode_tok_s": round2(dec_tps),
        "prompt_tokens": prompt_n,
        "prompt_read": read_n,
        "reused_tokens": reused_n,
        "kv_hit_pct": kv_pct,
        "kv_tier": if done.kv_tier.is_empty() { "none" } else { &done.kv_tier },
        "completion_tokens": comp_n,
        "drafts_accepted": done.drafts_accepted,
        "drafts_offered": done.drafts_offered,
        "draft_accept_pct": d_pct,
        "expert_hits": done.expert_hits,
        "expert_lookups": done.expert_lookups,
        "expert_hit_pct": e_pct,
        "file_reads": done.file_reads,
        "offloaded": done.offloaded,
        "windows": done.windows,
        "tok_per_window": tok_per_win,
        "spec_mode": if done.spec_mode.is_empty() { "unknown" } else { &done.spec_mode },
        "finish_reason": finish_reason,
    })
}

pub fn is_thinking_enabled(body: &Value) -> bool {
    let Some(obj) = body.as_object() else {
        return true;
    };
    if obj.get("enable_thinking").and_then(Value::as_bool) == Some(false) {
        return false;
    }
    if let Some(eff) = obj.get("reasoning_effort") {
        if eff.as_bool() == Some(false) {
            return false;
        }
        if let Some(s) = eff.as_str() {
            let low = s.trim().to_ascii_lowercase();
            if matches!(low.as_str(), "off" | "none" | "disabled" | "false" | "0") {
                return false;
            }
        }
    }
    if let Some(ctk) = obj.get("chat_template_kwargs").and_then(Value::as_object) {
        if ctk.get("enable_thinking").and_then(Value::as_bool) == Some(false) {
            return false;
        }
    }
    if let Some(th) = obj.get("thinking") {
        if th.as_bool() == Some(false) {
            return false;
        }
        if let Some(th_obj) = th.as_object() {
            let t = th_obj
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            if matches!(t.as_str(), "disabled" | "off" | "none") {
                return false;
            }
        }
    }
    true
}

pub fn resolve_reasoning_effort(body: &Value) -> String {
    if !is_thinking_enabled(body) {
        return "off".to_string();
    }
    let raw = body
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    match raw.as_str() {
        "xhigh" | "high" | "low" => raw,
        "medium" => "low".to_string(),
        _ => String::new(),
    }
}

pub fn resolve_request_max_tokens(body: &Value, ctx_ceiling: usize) -> Result<usize, String> {
    let raw = ["max_tokens", "max_completion_tokens", "max_output_tokens"]
        .iter()
        .find_map(|k| body.get(*k).filter(|v| !v.is_null()));
    let val = match raw {
        None => 16384_i64,
        Some(v) => {
            if let Some(i) = v.as_i64() {
                i
            } else if let Some(u) = v.as_u64() {
                u.min(i64::MAX as u64) as i64
            } else if let Some(f) = v.as_f64() {
                f as i64
            } else if let Some(s) = v.as_str() {
                s.trim()
                    .parse::<i64>()
                    .map_err(|_| "max_tokens must be an integer".to_string())?
            } else {
                return Err("max_tokens must be an integer".to_string());
            }
        }
    };
    if val < 1 {
        return Err("max_tokens must be >= 1".to_string());
    }
    let cap = ctx_ceiling.clamp(131_072, CTX_1M);
    Ok((val as usize).min(cap))
}

pub fn parse_stop_seqs(body: &Value) -> Vec<String> {
    match body.get("stop") {
        Some(Value::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(Value::as_str)
            .filter(|s| !s.is_empty())
            .take(8)
            .map(ToString::to_string)
            .collect(),
        _ => Vec::new(),
    }
}

pub fn parse_sampling_params(body: &Value, active_mode: &str) -> Result<Value, String> {
    let mut s = Map::new();
    let get_f64 = |k: &str| -> Result<Option<f64>, String> {
        match body.get(k) {
            None | Some(Value::Null) => Ok(None),
            Some(v) => v
                .as_f64()
                .ok_or_else(|| format!("{k} must be a number"))
                .map(Some),
        }
    };
    let get_i64 = |k: &str| -> Result<Option<i64>, String> {
        match body.get(k) {
            None | Some(Value::Null) => Ok(None),
            Some(v) => {
                if let Some(i) = v.as_i64() {
                    Ok(Some(i))
                } else if let Some(str_v) = v.as_str() {
                    if str_v.trim().is_empty() {
                        Ok(None)
                    } else {
                        str_v
                            .trim()
                            .parse::<i64>()
                            .map(Some)
                            .map_err(|_| format!("{k} must be an integer"))
                    }
                } else {
                    Err(format!("{k} must be an integer"))
                }
            }
        }
    };

    if let Some(tv) = get_f64("temperature")? {
        if !(0.0..=2.0).contains(&tv) {
            return Err("temperature must be in [0.0, 2.0]".to_string());
        }
        s.insert("temperature".to_string(), json!(tv));
    }
    if let Some(tp) = get_f64("top_p")? {
        if !(tp > 0.0 && tp <= 1.0) {
            return Err("top_p must be in (0.0, 1.0]".to_string());
        }
        s.insert("top_p".to_string(), json!(tp));
    }
    if let Some(tk) = get_i64("top_k")? {
        if !(0..=512).contains(&tk) {
            return Err("top_k must be in [0, 512]".to_string());
        }
        s.insert("top_k".to_string(), json!(tk));
    }
    if let Some(mp) = get_f64("min_p")? {
        if !(0.0..=1.0).contains(&mp) {
            return Err("min_p must be in [0.0, 1.0]".to_string());
        }
        s.insert("min_p".to_string(), json!(mp));
    }
    let rp_opt = if body.get("repetition_penalty").is_some() {
        get_f64("repetition_penalty")?
    } else {
        get_f64("repeat_penalty")?
    };
    if let Some(rp) = rp_opt {
        if !(0.5..=2.0).contains(&rp) {
            return Err("repetition_penalty must be in [0.5, 2.0]".to_string());
        }
        s.insert("repetition_penalty".to_string(), json!(rp));
    }
    let pln_opt = if body.get("penalty_last_n").is_some() {
        get_i64("penalty_last_n")?
    } else {
        get_i64("repeat_last_n")?
    };
    if let Some(pln) = pln_opt {
        if !(0..=4096).contains(&pln) {
            return Err("penalty_last_n must be in [0, 4096]".to_string());
        }
        s.insert("penalty_last_n".to_string(), json!(pln));
    }
    if let Some(fp) = get_f64("frequency_penalty")? {
        if !(-2.0..=2.0).contains(&fp) {
            return Err("frequency_penalty must be in [-2.0, 2.0]".to_string());
        }
        s.insert("frequency_penalty".to_string(), json!(fp));
    }
    if let Some(pp) = get_f64("presence_penalty")? {
        if !(-2.0..=2.0).contains(&pp) {
            return Err("presence_penalty must be in [-2.0, 2.0]".to_string());
        }
        s.insert("presence_penalty".to_string(), json!(pp));
    }
    if let Some(sv) = get_i64("seed")? {
        if sv < -1 {
            return Err("seed must be >= -1".to_string());
        }
        s.insert("seed".to_string(), json!(sv));
    }
    if let Some(mtp_v) = body.get("mtp").filter(|v| !v.is_null()) {
        if let Some(b) = mtp_v.as_bool() {
            s.insert("mtp".to_string(), json!(if b { 2 } else { 0 }));
        } else if let Some(i) = mtp_v.as_i64() {
            if !(-1..=4).contains(&i) {
                return Err("mtp must be in [-1, 4]".to_string());
            }
            s.insert("mtp".to_string(), json!(i));
        } else if let Some(st) = mtp_v.as_str() {
            if !st.trim().is_empty() {
                let i = st
                    .trim()
                    .parse::<i64>()
                    .map_err(|_| "mtp must be in [-1, 4]".to_string())?;
                if !(-1..=4).contains(&i) {
                    return Err("mtp must be in [-1, 4]".to_string());
                }
                s.insert("mtp".to_string(), json!(i));
            }
        }
    }
    if let Some(sf_v) = body.get("script_filter").filter(|v| !v.is_null()) {
        let sf = sf_v.as_str().unwrap_or("").trim().to_ascii_lowercase();
        if !matches!(sf.as_str(), "off" | "auto" | "ban-cjk" | "ban-latin") {
            return Err("script_filter must be off/auto/ban-cjk/ban-latin".to_string());
        }
        if sf != "off" && active_mode != "egpu" {
            return Err("当前 GGUF 后端没有脚本过滤，请选择关闭".to_string());
        }
        s.insert("script_filter".to_string(), json!(sf));
    }
    if let Some(rd_v) = body.get("relaxed_drafting").filter(|v| !v.is_null()) {
        let normalized = if let Some(b) = rd_v.as_bool() {
            json!(b)
        } else if let Some(f) = rd_v.as_f64() {
            if !f.is_finite() || !(0.0..=1.0).contains(&f) {
                return Err("relaxed_drafting must be bool or float in [0.0, 1.0]".to_string());
            }
            if f == 0.0 { json!(false) } else { json!(f) }
        } else {
            return Err("relaxed_drafting must be bool or float in [0.0, 1.0]".to_string());
        };
        if normalized != json!(false) && active_mode != "egpu" {
            return Err("当前 GGUF 后端固定严格无损草稿，不支持宽松草稿加速 (relaxed_drafting)".to_string());
        }
        s.insert("relaxed_drafting".to_string(), normalized);
    }

    Ok(Value::Object(s))
}

/// Extract image URLs (data: URI, http, or local path) from OpenAI chat messages.
pub fn extract_images_from_messages(messages: &[Value]) -> Vec<String> {
    let mut out = Vec::new();
    for m in messages {
        if let Some(parts) = m.get("content").and_then(Value::as_array) {
            for p in parts {
                let pt = p.get("type").and_then(Value::as_str).unwrap_or("");
                if matches!(pt, "image_url" | "input_image") {
                    if let Some(u) = p
                        .get("image_url")
                        .and_then(|v| v.as_str().or_else(|| v.get("url").and_then(Value::as_str)))
                        .or_else(|| p.get("url").and_then(Value::as_str))
                    {
                        if !u.trim().is_empty() {
                            out.push(u.trim().to_string());
                        }
                    }
                }
            }
        }
    }
    out
}

/// Extract video URLs from OpenAI chat messages.
pub fn extract_videos_from_messages(messages: &[Value]) -> Vec<String> {
    let mut out = Vec::new();
    for m in messages {
        if let Some(parts) = m.get("content").and_then(Value::as_array) {
            for p in parts {
                let pt = p.get("type").and_then(Value::as_str).unwrap_or("");
                if matches!(pt, "video_url" | "input_video") {
                    if let Some(u) = p
                        .get("video_url")
                        .and_then(|v| v.as_str().or_else(|| v.get("url").and_then(Value::as_str)))
                        .or_else(|| p.get("url").and_then(Value::as_str))
                    {
                        if !u.trim().is_empty() {
                            out.push(u.trim().to_string());
                        }
                    }
                }
            }
        }
    }
    out
}

/// Fallback token estimator matching `mte_server.py`.
pub fn estimate_tokens(text: &str) -> usize {
    let mut cjk = 0usize;
    let mut other = 0usize;
    for ch in text.chars() {
        if ('\u{4e00}'..='\u{9fff}').contains(&ch) {
            cjk += 1;
        } else {
            other += 1;
        }
    }
    ((cjk as f64 * 1.1) + (other as f64 / 3.8)).max(1.0) as usize
}

/// Split `<think>...</think>` blocks into `(reasoning_content, visible_content)`.
pub fn split_think_content(text: &str) -> (String, String) {
    let open_tag = "<think>";
    let close_tag = "</think>";
    let mut reasoning_parts = Vec::new();
    let mut content_parts = Vec::new();
    let mut pos = 0usize;
    while pos < text.len() {
        let rest = &text[pos..];
        let Some(o_rel) = rest.find(open_tag) else {
            content_parts.push(rest);
            break;
        };
        if o_rel > 0 {
            content_parts.push(&rest[..o_rel]);
        }
        let after_open = pos + o_rel + open_tag.len();
        if let Some(c_rel) = text[after_open..].find(close_tag) {
            reasoning_parts.push(&text[after_open..after_open + c_rel]);
            pos = after_open + c_rel + close_tag.len();
        } else {
            reasoning_parts.push(&text[after_open..]);
            break;
        }
    }
    (
        reasoning_parts.concat().trim().to_string(),
        content_parts.concat().trim().to_string(),
    )
}

/// Chunk-boundary-safe splitter emitting `("reasoning", text)` or `("content", text)`.
#[derive(Debug, Default)]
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

    fn partial_suffix_len(s: &str, tag: &str) -> usize {
        let max_k = s.len().min(tag.len().saturating_sub(1));
        for k in (1..=max_k).rev() {
            if s.ends_with(&tag[..k]) {
                return k;
            }
        }
        0
    }

    pub fn feed(&mut self, text: &str) -> Vec<(&'static str, String)> {
        if text.is_empty() {
            return Vec::new();
        }
        self.buf.push_str(text);
        let mut events = Vec::new();
        while !self.buf.is_empty() {
            if self.in_think {
                if let Some(idx) = self.buf.find(Self::CLOSE) {
                    if idx > 0 {
                        events.push(("reasoning", self.buf[..idx].to_string()));
                    }
                    self.buf.drain(..idx + Self::CLOSE.len());
                    self.in_think = false;
                    continue;
                }
                let keep = Self::partial_suffix_len(&self.buf, Self::CLOSE);
                let emit_len = self.buf.len() - keep;
                if emit_len > 0 {
                    events.push(("reasoning", self.buf[..emit_len].to_string()));
                    self.buf.drain(..emit_len);
                }
                break;
            } else {
                if let Some(idx) = self.buf.find(Self::OPEN) {
                    if idx > 0 {
                        events.push(("content", self.buf[..idx].to_string()));
                    }
                    self.buf.drain(..idx + Self::OPEN.len());
                    self.in_think = true;
                    continue;
                }
                let keep = Self::partial_suffix_len(&self.buf, Self::OPEN);
                let emit_len = self.buf.len() - keep;
                if emit_len > 0 {
                    events.push(("content", self.buf[..emit_len].to_string()));
                    self.buf.drain(..emit_len);
                }
                break;
            }
        }
        events
    }

    pub fn flush(&mut self) -> Vec<(&'static str, String)> {
        if self.buf.is_empty() {
            return Vec::new();
        }
        let rem = std::mem::take(&mut self.buf);
        let ch = if self.in_think { "reasoning" } else { "content" };
        vec![(ch, rem)]
    }
}

fn normalize_tool_call_obj(obj: &Value) -> Option<Value> {
    let map = obj.as_object()?;
    let (name, args_val, id_opt) = if let Some(fn_obj) = map.get("function").and_then(Value::as_object) {
        (
            fn_obj.get("name").and_then(Value::as_str)?,
            fn_obj.get("arguments").cloned().unwrap_or_else(|| json!({})),
            map.get("id").and_then(Value::as_str),
        )
    } else {
        (
            map.get("name").and_then(Value::as_str)?,
            map.get("arguments").cloned().unwrap_or_else(|| json!({})),
            map.get("id").and_then(Value::as_str),
        )
    };
    if name.trim().is_empty() {
        return None;
    }
    let args_str = match args_val {
        Value::String(s) => s,
        other => serde_json::to_string(&other).unwrap_or_else(|_| "{}".to_string()),
    };
    let id = id_opt
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .unwrap_or_else(|| format!("call_{}", short_hex(10)));
    Some(json!({
        "id": id,
        "type": "function",
        "function": {
            "name": name.trim(),
            "arguments": args_str,
        }
    }))
}

fn parse_xml_tool_call(raw: &str) -> Option<Value> {
    let fn_start = raw.find("<function=")?;
    let rest = &raw[fn_start + "<function=".len()..];
    let gt = rest.find('>')?;
    let name = rest[..gt].trim().trim_matches('"').trim_matches('\'');
    if name.is_empty() {
        return None;
    }
    let body = &rest[gt + 1..];
    let body = body.split("</function>").next().unwrap_or(body);
    let mut args = Map::new();
    let mut pos = 0usize;
    while let Some(p_rel) = body[pos..].find("<parameter=") {
        let p_rest = &body[pos + p_rel + "<parameter=".len()..];
        let Some(p_gt) = p_rest.find('>') else {
            break;
        };
        let p_name = p_rest[..p_gt].trim().trim_matches('"').trim_matches('\'');
        let val_start = pos + p_rel + "<parameter=".len() + p_gt + 1;
        let Some(end_rel) = body[val_start..].find("</parameter>") else {
            break;
        };
        let p_val_raw = body[val_start..val_start + end_rel].trim();
        let p_val = serde_json::from_str::<Value>(p_val_raw)
            .unwrap_or_else(|_| Value::String(p_val_raw.to_string()));
        if !p_name.is_empty() {
            args.insert(p_name.to_string(), p_val);
        }
        pos = val_start + end_rel + "</parameter>".len();
    }
    Some(json!({
        "id": format!("call_{}", short_hex(10)),
        "type": "function",
        "function": {
            "name": name,
            "arguments": serde_json::to_string(&Value::Object(args)).unwrap_or_else(|_| "{}".to_string()),
        }
    }))
}

fn parse_single_tool_call_inner(raw: &str) -> Option<Value> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.contains("<function=") {
        if let Some(tc) = parse_xml_tool_call(trimmed) {
            return Some(tc);
        }
    }
    if let Ok(obj) = serde_json::from_str::<Value>(trimmed) {
        if let Some(tc) = normalize_tool_call_obj(&obj) {
            return Some(tc);
        }
    }
    parse_xml_tool_call(trimmed)
}

/// Extract `<tool_call>...</tool_call>` (JSON or Qwen XML `<function=...>`) or fenced JSON tool calls.
pub fn extract_tool_calls(text: &str) -> (String, Vec<Value>) {
    if text.is_empty() {
        return (String::new(), Vec::new());
    }
    let open = "<tool_call>";
    let close = "</tool_call>";
    let mut calls = Vec::new();
    let mut cleaned = String::with_capacity(text.len());
    let mut pos = 0usize;

    while let Some(o_rel) = text[pos..].find(open) {
        let o_idx = pos + o_rel;
        cleaned.push_str(&text[pos..o_idx]);
        let inner_start = o_idx + open.len();
        if let Some(c_rel) = text[inner_start..].find(close) {
            let inner = &text[inner_start..inner_start + c_rel];
            if let Some(tc) = parse_single_tool_call_inner(inner) {
                calls.push(tc);
            } else {
                cleaned.push_str(&text[o_idx..inner_start + c_rel + close.len()]);
            }
            pos = inner_start + c_rel + close.len();
        } else {
            // Unclosed <tool_call>
            let inner = &text[inner_start..];
            if calls.is_empty() {
                if let Some(tc) = parse_single_tool_call_inner(inner) {
                    calls.push(tc);
                    pos = text.len();
                    break;
                }
            }
            cleaned.push_str(&text[o_idx..]);
            pos = text.len();
            break;
        }
    }
    if pos < text.len() {
        cleaned.push_str(&text[pos..]);
    }

    // Fallback: fenced JSON block containing {"name": ..., "arguments": ...}
    if calls.is_empty() && cleaned.contains("```") {
        let src = cleaned.clone();
        let mut out = String::with_capacity(src.len());
        let mut p = 0usize;
        while let Some(f_start_rel) = src[p..].find("```json") {
            let f_start = p + f_start_rel;
            let body_start = f_start + "```json".len();
            let Some(f_end_rel) = src[body_start..].find("```") else {
                break;
            };
            let raw = src[body_start..body_start + f_end_rel].trim();
            if let Ok(obj) = serde_json::from_str::<Value>(raw) {
                if obj.get("name").is_some() && obj.get("arguments").is_some() {
                    if let Some(tc) = normalize_tool_call_obj(&obj) {
                        out.push_str(&src[p..f_start]);
                        calls.push(tc);
                        p = body_start + f_end_rel + 3;
                        continue;
                    }
                }
            }
            out.push_str(&src[p..body_start + f_end_rel + 3]);
            p = body_start + f_end_rel + 3;
        }
        if !calls.is_empty() {
            out.push_str(&src[p..]);
            cleaned = out;
        }
    }

    (cleaned.trim().to_string(), calls)
}

/// Strip optional `<think>...</think>` and markdown code fences to normalize JSON content.
pub fn extract_json_content(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    let (think_part, mut body) = if let Some(idx) = text.rfind("</think>") {
        let end = idx + "</think>".len();
        (&text[..end], text[end..].trim())
    } else {
        ("", text.trim())
    };
    if let Some(s) = body.find("```json") {
        let after = &body[s + "```json".len()..];
        if let Some(e) = after.find("```") {
            body = after[..e].trim();
        }
    } else if let Some(s) = body.find("```") {
        let after = &body[s + 3..];
        let after = after.find('\n').map(|nl| &after[nl + 1..]).unwrap_or(after);
        if let Some(e) = after.find("```") {
            body = after[..e].trim();
        }
    }
    match serde_json::from_str::<Value>(body) {
        Ok(parsed) => {
            let clean = serde_json::to_string(&parsed).unwrap_or_else(|_| body.to_string());
            if think_part.is_empty() {
                clean
            } else {
                format!("{think_part}{clean}")
            }
        }
        Err(_) => text.to_string(),
    }
}

/// Translate Anthropic `POST /v1/messages` payload into OpenAI-compatible chat request.
pub fn anthropic_to_openai_request(body: &Value, default_model: &str) -> Result<Value, String> {
    let obj = body
        .as_object()
        .ok_or_else(|| "invalid JSON body".to_string())?;
    let mut oai_msgs: Vec<Value> = Vec::new();

    if let Some(sys_val) = obj.get("system") {
        if let Some(s) = sys_val.as_str() {
            if !s.trim().is_empty() {
                oai_msgs.push(json!({ "role": "system", "content": s }));
            }
        } else if let Some(arr) = sys_val.as_array() {
            let joined: Vec<&str> = arr
                .iter()
                .filter_map(|b| b.get("text").and_then(Value::as_str))
                .collect();
            let s = joined.join("\n");
            if !s.trim().is_empty() {
                oai_msgs.push(json!({ "role": "system", "content": s }));
            }
        }
    }

    if let Some(msgs) = obj.get("messages").and_then(Value::as_array) {
        for m in msgs {
            let Some(m_obj) = m.as_object() else {
                continue;
            };
            let role = m_obj.get("role").and_then(Value::as_str).unwrap_or("user");
            let content = m_obj.get("content");
            match content {
                Some(Value::String(s)) => {
                    oai_msgs.push(json!({ "role": role, "content": s }));
                }
                Some(Value::Array(blocks)) => {
                    if role == "assistant" {
                        let mut text_parts = Vec::new();
                        let mut tcs = Vec::new();
                        for blk in blocks {
                            let bt = blk.get("type").and_then(Value::as_str).unwrap_or("");
                            match bt {
                                "text" => {
                                    text_parts.push(
                                        blk.get("text").and_then(Value::as_str).unwrap_or(""),
                                    );
                                }
                                "tool_use" => {
                                    let id = blk
                                        .get("id")
                                        .and_then(Value::as_str)
                                        .filter(|s| !s.is_empty())
                                        .map(ToString::to_string)
                                        .unwrap_or_else(|| format!("call_{}", short_hex(10)));
                                    let args = serde_json::to_string(
                                        blk.get("input").unwrap_or(&json!({})),
                                    )
                                    .unwrap_or_else(|_| "{}".to_string());
                                    tcs.push(json!({
                                        "id": id,
                                        "type": "function",
                                        "function": {
                                            "name": blk.get("name").and_then(Value::as_str).unwrap_or(""),
                                            "arguments": args,
                                        }
                                    }));
                                }
                                _ => {}
                            }
                        }
                        let mut out_m = json!({
                            "role": "assistant",
                            "content": text_parts.join("\n"),
                        });
                        if !tcs.is_empty() {
                            out_m["tool_calls"] = Value::Array(tcs);
                        }
                        oai_msgs.push(out_m);
                    } else {
                        let mut user_parts: Vec<Value> = Vec::new();
                        let mut tool_msgs: Vec<Value> = Vec::new();
                        for blk in blocks {
                            let bt = blk.get("type").and_then(Value::as_str).unwrap_or("");
                            match bt {
                                "text" => {
                                    user_parts.push(json!({
                                        "type": "text",
                                        "text": blk.get("text").and_then(Value::as_str).unwrap_or(""),
                                    }));
                                }
                                "image" => {
                                    if let Some(src) = blk.get("source").and_then(Value::as_object) {
                                        if src.get("type").and_then(Value::as_str) == Some("base64") {
                                            let mt = src
                                                .get("media_type")
                                                .and_then(Value::as_str)
                                                .unwrap_or("image/png");
                                            let data = src
                                                .get("data")
                                                .and_then(Value::as_str)
                                                .unwrap_or("");
                                            user_parts.push(json!({
                                                "type": "image_url",
                                                "image_url": { "url": format!("data:{mt};base64,{data}") }
                                            }));
                                        } else if let Some(u) = src.get("url").and_then(Value::as_str) {
                                            user_parts.push(json!({
                                                "type": "image_url",
                                                "image_url": { "url": u }
                                            }));
                                        }
                                    }
                                }
                                "tool_result" => {
                                    let tr_txt = match blk.get("content") {
                                        Some(Value::Array(arr)) => arr
                                            .iter()
                                            .filter_map(|x| x.get("text").and_then(Value::as_str))
                                            .collect::<Vec<_>>()
                                            .join("\n"),
                                        Some(Value::String(s)) => s.clone(),
                                        Some(other) => other.to_string(),
                                        None => String::new(),
                                    };
                                    tool_msgs.push(json!({
                                        "role": "tool",
                                        "tool_call_id": blk.get("tool_use_id").and_then(Value::as_str).unwrap_or(""),
                                        "content": tr_txt,
                                    }));
                                }
                                _ => {}
                            }
                        }
                        for tm in tool_msgs {
                            oai_msgs.push(tm);
                        }
                        if !user_parts.is_empty() {
                            let all_text = user_parts
                                .iter()
                                .all(|p| p.get("type").and_then(Value::as_str) == Some("text"));
                            if all_text {
                                let joined = user_parts
                                    .iter()
                                    .filter_map(|p| p.get("text").and_then(Value::as_str))
                                    .collect::<Vec<_>>()
                                    .join("\n");
                                oai_msgs.push(json!({ "role": role, "content": joined }));
                            } else {
                                oai_msgs.push(json!({ "role": role, "content": user_parts }));
                            }
                        }
                    }
                }
                _ => {
                    oai_msgs.push(json!({ "role": role, "content": "" }));
                }
            }
        }
    }

    let mut out = Map::new();
    out.insert(
        "model".to_string(),
        json!(obj.get("model").and_then(Value::as_str).unwrap_or(default_model)),
    );
    out.insert("messages".to_string(), Value::Array(oai_msgs));
    out.insert(
        "max_tokens".to_string(),
        json!(obj.get("max_tokens").and_then(Value::as_u64).unwrap_or(4096)),
    );
    out.insert(
        "stream".to_string(),
        json!(obj.get("stream").and_then(Value::as_bool).unwrap_or(false)),
    );
    for k in [
        "temperature",
        "top_p",
        "top_k",
        "seed",
        "thinking",
        "enable_thinking",
        "reasoning_effort",
        "thinking_max_codeblocks",
    ] {
        if let Some(v) = obj.get(k).filter(|v| !v.is_null()) {
            out.insert(k.to_string(), v.clone());
        }
    }
    if let Some(stops) = obj.get("stop_sequences").filter(|v| !v.is_null()) {
        out.insert("stop".to_string(), stops.clone());
    }
    if let Some(tools) = obj.get("tools").and_then(Value::as_array) {
        let mut oai_tools = Vec::new();
        for t in tools {
            if let Some(name) = t.get("name").and_then(Value::as_str) {
                if !name.is_empty() {
                    oai_tools.push(json!({
                        "type": "function",
                        "function": {
                            "name": name,
                            "description": t.get("description").and_then(Value::as_str).unwrap_or(""),
                            "parameters": t.get("input_schema").cloned().unwrap_or_else(|| json!({"type": "object", "properties": {}})),
                        }
                    }));
                }
            }
        }
        if !oai_tools.is_empty() {
            out.insert("tools".to_string(), Value::Array(oai_tools));
        }
    }
    Ok(Value::Object(out))
}

/// Convert OpenAI chat completion result to native Anthropic Message JSON.
pub fn openai_to_anthropic_response(oai_resp: &Value, req_model: &str) -> Value {
    let choice = oai_resp
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .cloned()
        .unwrap_or_else(|| json!({}));
    let msg = choice.get("message").cloned().unwrap_or_else(|| json!({}));
    let usage = oai_resp.get("usage").cloned().unwrap_or_else(|| json!({}));
    let reused_n = usage
        .get("prompt_tokens_details")
        .and_then(|d| d.get("cached_tokens"))
        .and_then(Value::as_u64)
        .or_else(|| usage.get("prompt_cache_hit_tokens").and_then(Value::as_u64))
        .unwrap_or(0);

    let mut content = Vec::new();
    if let Some(rc) = msg.get("reasoning_content").and_then(Value::as_str) {
        if !rc.is_empty() {
            content.push(json!({ "type": "thinking", "thinking": rc }));
        }
    }
    if let Some(txt) = msg.get("content").and_then(Value::as_str) {
        if !txt.is_empty() {
            content.push(json!({ "type": "text", "text": txt }));
        }
    }
    if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
        for tc in tcs {
            let fn_obj = tc.get("function").cloned().unwrap_or_else(|| json!({}));
            let args_val = match fn_obj.get("arguments") {
                Some(Value::String(s)) => serde_json::from_str::<Value>(s)
                    .unwrap_or_else(|_| json!({ "raw": s })),
                Some(other) => other.clone(),
                None => json!({}),
            };
            let input_obj = if args_val.is_object() {
                args_val
            } else {
                json!({ "value": args_val })
            };
            content.push(json!({
                "type": "tool_use",
                "id": tc.get("id").and_then(Value::as_str).filter(|s| !s.is_empty())
                    .map(ToString::to_string)
                    .unwrap_or_else(|| format!("toolu_{}", short_hex(12))),
                "name": fn_obj.get("name").and_then(Value::as_str).unwrap_or(""),
                "input": input_obj,
            }));
        }
    }
    if content.is_empty() {
        content.push(json!({ "type": "text", "text": "" }));
    }

    let fr = choice.get("finish_reason").and_then(Value::as_str).unwrap_or("stop");
    let stop_reason = match fr {
        "length" => "max_tokens",
        "tool_calls" => "tool_use",
        _ => "end_turn",
    };
    let model = if !req_model.is_empty() {
        req_model
    } else {
        oai_resp.get("model").and_then(Value::as_str).unwrap_or("")
    };

    json!({
        "id": format!("msg_{}", short_hex(16)),
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": Value::Null,
        "usage": {
            "input_tokens": usage.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0),
            "output_tokens": usage.get("completion_tokens").and_then(Value::as_u64).unwrap_or(0),
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": reused_n,
        },
        "timings": oai_resp.get("timings").cloned().unwrap_or(Value::Null),
    })
}

/// Translate OpenAI `POST /v1/responses` payload into OpenAI-compatible chat request.
pub fn responses_to_openai_request(body: &Value, default_model: &str) -> Result<Value, String> {
    let obj = body
        .as_object()
        .ok_or_else(|| "invalid JSON body".to_string())?;
    let mut oai_msgs: Vec<Value> = Vec::new();
    if let Some(inst) = obj.get("instructions").and_then(Value::as_str) {
        if !inst.is_empty() {
            oai_msgs.push(json!({ "role": "system", "content": inst }));
        }
    }
    match obj.get("input") {
        Some(Value::String(s)) => {
            oai_msgs.push(json!({ "role": "user", "content": s }));
        }
        Some(Value::Array(items)) => {
            for item in items {
                if let Some(s) = item.as_str() {
                    oai_msgs.push(json!({ "role": "user", "content": s }));
                } else if let Some(io) = item.as_object() {
                    let role = io.get("role").and_then(Value::as_str).unwrap_or("user");
                    if let Some(parts) = io.get("content").and_then(Value::as_array) {
                        let mut out_parts = Vec::new();
                        for p in parts {
                            let pt = p.get("type").and_then(Value::as_str).unwrap_or("");
                            match pt {
                                "input_text" | "text" | "output_text" => {
                                    out_parts.push(json!({
                                        "type": "text",
                                        "text": p.get("text").and_then(Value::as_str).unwrap_or(""),
                                    }));
                                }
                                "input_image" | "image_url" => {
                                    if let Some(u) = p
                                        .get("image_url")
                                        .and_then(|v| v.as_str().or_else(|| v.get("url").and_then(Value::as_str)))
                                    {
                                        out_parts.push(json!({
                                            "type": "image_url",
                                            "image_url": { "url": u },
                                        }));
                                    }
                                }
                                "input_video" | "video_url" => {
                                    if let Some(u) = p
                                        .get("video_url")
                                        .and_then(|v| v.as_str().or_else(|| v.get("url").and_then(Value::as_str)))
                                    {
                                        out_parts.push(json!({
                                            "type": "video_url",
                                            "video_url": { "url": u },
                                        }));
                                    }
                                }
                                _ => {}
                            }
                        }
                        let all_text = out_parts
                            .iter()
                            .all(|x| x.get("type").and_then(Value::as_str) == Some("text"));
                        if all_text {
                            let joined = out_parts
                                .iter()
                                .filter_map(|x| x.get("text").and_then(Value::as_str))
                                .collect::<Vec<_>>()
                                .join("\n");
                            oai_msgs.push(json!({ "role": role, "content": joined }));
                        } else {
                            oai_msgs.push(json!({ "role": role, "content": out_parts }));
                        }
                    } else {
                        let c = io.get("content").and_then(Value::as_str).unwrap_or("");
                        oai_msgs.push(json!({ "role": role, "content": c }));
                    }
                }
            }
        }
        _ => {}
    }

    let mut out = Map::new();
    out.insert(
        "model".to_string(),
        json!(obj.get("model").and_then(Value::as_str).unwrap_or(default_model)),
    );
    out.insert("messages".to_string(), Value::Array(oai_msgs));
    out.insert(
        "stream".to_string(),
        json!(obj.get("stream").and_then(Value::as_bool).unwrap_or(false)),
    );
    if let Some(mot) = obj.get("max_output_tokens").filter(|v| !v.is_null()) {
        out.insert("max_tokens".to_string(), mot.clone());
    } else if let Some(mt) = obj.get("max_tokens").filter(|v| !v.is_null()) {
        out.insert("max_tokens".to_string(), mt.clone());
    }
    for k in [
        "temperature",
        "top_p",
        "top_k",
        "seed",
        "tools",
        "tool_choice",
        "enable_thinking",
        "reasoning_effort",
        "thinking_max_codeblocks",
    ] {
        if let Some(v) = obj.get(k).filter(|v| !v.is_null()) {
            out.insert(k.to_string(), v.clone());
        }
    }
    if let Some(eff) = obj
        .get("reasoning")
        .and_then(|r| r.get("effort"))
        .filter(|v| !v.is_null())
    {
        out.insert("reasoning_effort".to_string(), eff.clone());
    }
    Ok(Value::Object(out))
}

/// Convert OpenAI chat completion result to native OpenAI Responses API JSON.
pub fn openai_to_responses_response(oai_resp: &Value, req_model: &str) -> Value {
    let choice = oai_resp
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .cloned()
        .unwrap_or_else(|| json!({}));
    let msg = choice.get("message").cloned().unwrap_or_else(|| json!({}));
    let usage = oai_resp.get("usage").cloned().unwrap_or_else(|| json!({}));
    let reused_n = usage
        .get("prompt_tokens_details")
        .and_then(|d| d.get("cached_tokens"))
        .and_then(Value::as_u64)
        .or_else(|| usage.get("prompt_cache_hit_tokens").and_then(Value::as_u64))
        .unwrap_or(0);
    let out_text = msg.get("content").and_then(Value::as_str).unwrap_or("");
    let mut output_items = Vec::new();
    if let Some(rc) = msg.get("reasoning_content").and_then(Value::as_str) {
        if !rc.is_empty() {
            output_items.push(json!({
                "id": format!("rs_{}", short_hex(14)),
                "type": "reasoning",
                "summary": [{ "type": "summary_text", "text": rc }],
            }));
        }
    }
    output_items.push(json!({
        "id": format!("msg_{}", short_hex(14)),
        "type": "message",
        "status": "completed",
        "role": "assistant",
        "content": [{ "type": "output_text", "text": out_text, "annotations": [] }],
    }));
    if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
        for tc in tcs {
            let fn_obj = tc.get("function").cloned().unwrap_or_else(|| json!({}));
            output_items.push(json!({
                "id": format!("fc_{}", short_hex(14)),
                "type": "function_call",
                "call_id": tc.get("id").and_then(Value::as_str).filter(|s| !s.is_empty())
                    .map(ToString::to_string)
                    .unwrap_or_else(|| format!("call_{}", short_hex(10))),
                "name": fn_obj.get("name").and_then(Value::as_str).unwrap_or(""),
                "arguments": fn_obj.get("arguments").and_then(Value::as_str).unwrap_or("{}"),
                "status": "completed",
            }));
        }
    }
    let fr = choice.get("finish_reason").and_then(Value::as_str).unwrap_or("stop");
    let model = if !req_model.is_empty() {
        req_model
    } else {
        oai_resp.get("model").and_then(Value::as_str).unwrap_or("")
    };

    json!({
        "id": format!("resp_{}", short_hex(16)),
        "object": "response",
        "created_at": now_unix_secs(),
        "status": if fr != "length" { "completed" } else { "incomplete" },
        "model": model,
        "output": output_items,
        "output_text": out_text,
        "usage": {
            "input_tokens": usage.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0),
            "output_tokens": usage.get("completion_tokens").and_then(Value::as_u64).unwrap_or(0),
            "total_tokens": usage.get("total_tokens").and_then(Value::as_u64).unwrap_or(0),
            "input_tokens_details": { "cached_tokens": reused_n },
        },
        "timings": oai_resp.get("timings").cloned().unwrap_or(Value::Null),
    })
}
