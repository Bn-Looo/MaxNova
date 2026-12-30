//! Qwen3 / Qwen4 ChatML template renderer, tool schema formatter, and vision placeholder expander.

use crate::bpe::{VISION_END_TOKEN_ID, VISION_PAD_TOKEN_ID, VISION_START_TOKEN_ID};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolFunction {
    pub name: String,
    #[serde(default = "empty_json_args")]
    pub arguments: Value,
}

fn empty_json_args() -> Value {
    Value::String("{}".to_string())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    #[serde(default)]
    pub id: String,
    #[serde(default = "default_tool_type", rename = "type")]
    pub call_type: String,
    pub function: ToolFunction,
}

fn default_tool_type() -> String {
    "function".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Value,
    #[serde(default)]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub reasoning_content: Option<String>,
}

impl ChatMessage {
    pub fn text(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: Value::String(content.into()),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TemplateOptions {
    pub tools: Option<Vec<Value>>,
    pub tool_choice: Option<Value>,
    pub response_format: Option<Value>,
    pub vision_note: String,
    pub enable_thinking: bool,
    pub qwen4_protocol: bool,
    pub reasoning_effort: String,
    pub inline_vision_markers: bool,
    pub max_inline_images: usize,
    pub add_generation_prompt: bool,
}

impl Default for TemplateOptions {
    fn default() -> Self {
        Self {
            tools: None,
            tool_choice: None,
            response_format: None,
            vision_note: String::new(),
            enable_thinking: true,
            qwen4_protocol: true,
            reasoning_effort: String::new(),
            inline_vision_markers: false,
            max_inline_images: 16,
            add_generation_prompt: true,
        }
    }
}

/// Detect explicit thinking disable flags from OpenAI / pi-ai / Qwen / Anthropic request bodies.
pub fn is_thinking_enabled(body: &Value) -> bool {
    let Some(obj) = body.as_object() else {
        return true;
    };
    if obj.get("enable_thinking").and_then(|v| v.as_bool()) == Some(false) {
        return false;
    }
    if let Some(eff) = obj.get("reasoning_effort") {
        if eff.as_bool() == Some(false) {
            return false;
        }
        if let Some(s) = eff.as_str() {
            if matches!(s.trim().to_ascii_lowercase().as_str(), "off" | "none" | "disabled" | "false" | "0") {
                return false;
            }
        }
    }
    if let Some(ctk) = obj.get("chat_template_kwargs").and_then(|v| v.as_object()) {
        if ctk.get("enable_thinking").and_then(|v| v.as_bool()) == Some(false) {
            return false;
        }
    }
    if let Some(th) = obj.get("thinking") {
        if th.as_bool() == Some(false) {
            return false;
        }
        if let Some(to) = th.as_object() {
            if let Some(ty) = to.get("type").and_then(|v| v.as_str()) {
                if matches!(ty.trim().to_ascii_lowercase().as_str(), "disabled" | "off" | "none") {
                    return false;
                }
            }
        }
    }
    true
}

/// Return explicit Qwen4 reasoning effort override (`"off"`/`"low"`/`"high"`/`"xhigh"`) or `""`.
pub fn resolve_reasoning_effort(body: &Value) -> String {
    if !is_thinking_enabled(body) {
        return "off".to_string();
    }
    let raw = body
        .get("reasoning_effort")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    match raw.as_str() {
        "xhigh" | "high" | "low" => raw,
        "medium" => "low".to_string(),
        _ => String::new(),
    }
}

/// Format OpenAI tools/functions definitions using Qwen native `<tools>` XML protocol.
pub fn build_tools_prompt_block(tools: Option<&[Value]>, tool_choice: Option<&Value>) -> String {
    let Some(tools) = tools else {
        return String::new();
    };
    if tools.is_empty() {
        return String::new();
    }
    if tool_choice.and_then(|v| v.as_str()) == Some("none") {
        return String::new();
    }

    let mut norm_tools = Vec::new();
    for t in tools {
        let Some(obj) = t.as_object() else {
            continue;
        };
        if obj.get("type").and_then(|v| v.as_str()) == Some("function")
            && obj.get("function").map(|v| v.is_object()).unwrap_or(false)
        {
            norm_tools.push(t.clone());
        } else if obj.contains_key("name") && obj.contains_key("parameters") {
            let mut wrap = serde_json::Map::new();
            wrap.insert("type".to_string(), Value::String("function".to_string()));
            wrap.insert("function".to_string(), t.clone());
            norm_tools.push(Value::Object(wrap));
        }
    }
    if norm_tools.is_empty() {
        return String::new();
    }

    let mut lines = vec![
        "# Tools".to_string(),
        "You may call one or more functions to assist with the user query.".to_string(),
        "You are provided with function signatures within <tools></tools> XML tags:".to_string(),
        "<tools>".to_string(),
    ];
    for nt in norm_tools {
        lines.push(serde_json::to_string(&nt).unwrap_or_default());
    }
    lines.push("</tools>".to_string());
    lines.push(
        "For each function call, return a json object with function name and arguments within \
<tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": \"<function-name>\", \"arguments\": <args-json-object>}\n</tool_call>"
            .to_string(),
    );

    if let Some(tc) = tool_choice {
        if let Some(obj) = tc.as_object() {
            let fn_name = obj
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(|n| n.as_str())
                .or_else(|| obj.get("name").and_then(|n| n.as_str()));
            if let Some(name) = fn_name {
                if !name.is_empty() {
                    lines.push(format!("You MUST call the function \"{}\".", name));
                }
            }
        } else if tc.as_str() == Some("required") {
            lines.push("You MUST call at least one function from <tools>.".to_string());
        }
    }
    lines.join("\n")
}

/// Format OpenAI `response_format` into a concise instruction block.
pub fn build_response_format_instruction(rf: Option<&Value>) -> String {
    let Some(obj) = rf.and_then(|v| v.as_object()) else {
        return String::new();
    };
    let rf_type = obj
        .get("type")
        .and_then(|v| v.as_str())
        .unwrap_or("text")
        .trim()
        .to_ascii_lowercase();
    match rf_type.as_str() {
        "json_object" => "Output MUST be a single valid JSON object only. Do not include markdown fences or extra prose outside the JSON object.".to_string(),
        "json_schema" => {
            let schema = obj.get("json_schema").cloned().unwrap_or(Value::Object(Default::default()));
            let s = serde_json::to_string(&schema).unwrap_or_else(|_| "{}".to_string());
            format!(
                "Output MUST be valid JSON strictly conforming to this schema (no markdown fences or extra prose): {}",
                s
            )
        }
        _ => String::new(),
    }
}

/// Render chat messages into Qwen3/Qwen4 ChatML text (matches `mte_server.py::format_chat_messages_qwen`).
pub fn format_chat_messages_qwen(messages: &[ChatMessage], opts: &TemplateOptions) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut tools_blk = build_tools_prompt_block(opts.tools.as_deref(), opts.tool_choice.as_ref());
    let rf_blk = build_response_format_instruction(opts.response_format.as_ref());

    let q4_eff = if opts.qwen4_protocol {
        if !opts.enable_thinking {
            "off"
        } else if matches!(opts.reasoning_effort.as_str(), "xhigh" | "high" | "low" | "off") {
            opts.reasoning_effort.as_str()
        } else {
            ""
        }
    } else {
        ""
    };

    if !q4_eff.is_empty() {
        let mut head = format!("Reasoning effort is set to {}.", q4_eff);
        if !tools_blk.is_empty() {
            head.push_str("\n\n");
            head.push_str(&tools_blk);
            tools_blk.clear();
        }
        parts.push(format!("<|im_start|>system\n{}<|im_end|>\n", head));
    }

    let mut sys_extras = Vec::new();
    if !tools_blk.is_empty() {
        sys_extras.push(tools_blk);
    }
    if !rf_blk.is_empty() {
        sys_extras.push(rf_blk);
    }
    let has_sys = messages.iter().any(|m| m.role == "system");
    if !sys_extras.is_empty() && !has_sys {
        parts.push(format!(
            "<|im_start|>system\n{}<|im_end|>\n",
            sys_extras.join("\n\n")
        ));
    }

    let mut sys_injected = sys_extras.is_empty() || !has_sys;
    let mut emitted_imgs = 0usize;

    for m in messages {
        let role = m.role.as_str();
        let mut content = extract_message_content(
            &m.content,
            opts.inline_vision_markers,
            opts.max_inline_images,
            &mut emitted_imgs,
        );

        if role == "system" && !sys_injected {
            let trimmed = content.trim_end();
            content = format!("{}\n\n{}", trimmed, sys_extras.join("\n\n"))
                .trim()
                .to_string();
            sys_injected = true;
            parts.push(format!("<|im_start|>system\n{}<|im_end|>\n", content));
        } else if role == "assistant" && m.tool_calls.as_ref().map(|v| !v.is_empty()).unwrap_or(false) {
            let mut tc_lines = Vec::new();
            for tc in m.tool_calls.as_ref().unwrap() {
                let args_obj = match &tc.function.arguments {
                    Value::String(s) => serde_json::from_str::<Value>(s)
                        .unwrap_or_else(|_| Value::String(s.clone())),
                    other => other.clone(),
                };
                let payload = serde_json::json!({
                    "name": tc.function.name,
                    "arguments": args_obj,
                });
                tc_lines.push(format!(
                    "<tool_call>\n{}\n</tool_call>",
                    serde_json::to_string(&payload).unwrap_or_default()
                ));
            }
            let body = if !content.trim().is_empty() {
                format!("{}\n{}", content, tc_lines.join("\n"))
            } else {
                tc_lines.join("\n")
            };
            parts.push(format!("<|im_start|>assistant\n{}<|im_end|>\n", body));
        } else if role == "tool" {
            parts.push(format!(
                "<|im_start|>user\n<tool_response>\n{}\n</tool_response><|im_end|>\n",
                content
            ));
        } else if role == "assistant"
            && opts.qwen4_protocol
            && !opts.enable_thinking
            && !content.contains("<think>")
        {
            parts.push(format!(
                "<|im_start|>assistant\n<think></think>{}<|im_end|>\n",
                content
            ));
        } else {
            parts.push(format!("<|im_start|>{}\n{}<|im_end|>\n", role, content));
        }
    }

    if !opts.vision_note.is_empty() {
        parts.push(format!("<|im_start|>user\n{}<|im_end|>\n", opts.vision_note));
    }

    if opts.add_generation_prompt {
        if opts.enable_thinking {
            parts.push("<|im_start|>assistant\n".to_string());
        } else if opts.qwen4_protocol {
            parts.push("<|im_start|>assistant\n<think></think>".to_string());
        } else {
            parts.push("<|im_start|>assistant\n<think>\n\n</think>\n\n".to_string());
        }
    }

    parts.join("")
}

fn extract_message_content(
    val: &Value,
    inline_vision_markers: bool,
    max_inline_images: usize,
    emitted_imgs: &mut usize,
) -> String {
    match val {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        Value::Array(items) => {
            let mut c_parts = Vec::new();
            for item in items {
                if let Some(obj) = item.as_object() {
                    let itype = obj
                        .get("type")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    if matches!(itype.as_str(), "image_url" | "input_image" | "video_url" | "input_video") {
                        let iu = match itype.as_str() {
                            "image_url" => obj.get("image_url"),
                            "input_image" => obj.get("image_url").or_else(|| obj.get("url")),
                            _ => obj.get("video_url").or_else(|| obj.get("url")),
                        };
                        let has_u = match iu {
                            Some(Value::String(s)) => !s.is_empty(),
                            Some(Value::Object(o)) => o
                                .get("url")
                                .and_then(|v| v.as_str())
                                .map(|s| !s.is_empty())
                                .unwrap_or(false),
                            _ => false,
                        };
                        if inline_vision_markers && has_u && *emitted_imgs < max_inline_images {
                            c_parts.push("<|vision_start|><|image_pad|><|vision_end|>".to_string());
                            *emitted_imgs += 1;
                        }
                    } else {
                        c_parts.push(
                            obj.get("text")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_string(),
                        );
                    }
                } else if let Some(s) = item.as_str() {
                    c_parts.push(s.to_string());
                } else {
                    c_parts.push(item.to_string());
                }
            }
            c_parts.join("\n")
        }
        other => other.to_string(),
    }
}

/// Insert or expand `<|vision_start|> + n_img * <|image_pad|> + <|vision_end|>` blocks.
/// When `prompt_ids` already contains one `pad_token_id` marker per image (from `inline_vision_markers`),
/// expands each marker in-place so earlier turns' positions never shift (KV cache stays reusable!).
pub fn inject_vision_pad_blocks(
    prompt_ids: &[u32],
    n_img_list: &[usize],
    pad_token_id: Option<u32>,
    vision_start_id: Option<u32>,
    vision_end_id: Option<u32>,
) -> Vec<u32> {
    let pad_id = pad_token_id.unwrap_or(VISION_PAD_TOKEN_ID);
    let start_id = vision_start_id.unwrap_or(VISION_START_TOKEN_ID);
    let end_id = vision_end_id.unwrap_or(VISION_END_TOKEN_ID);

    let counts: Vec<usize> = n_img_list.iter().copied().filter(|&n| n > 0).collect();
    if counts.is_empty() {
        return prompt_ids.to_vec();
    }

    let marker_count = prompt_ids.iter().filter(|&&id| id == pad_id).count();
    if marker_count == counts.len() {
        let mut out = Vec::with_capacity(prompt_ids.len() + counts.iter().sum::<usize>());
        let mut m_idx = 0usize;
        for &tid in prompt_ids {
            if tid == pad_id && m_idx < counts.len() {
                out.extend(std::iter::repeat_n(pad_id, counts[m_idx]));
                m_idx += 1;
            } else {
                out.push(tid);
            }
        }
        return out;
    }

    if marker_count > 0 {
        return prompt_ids.to_vec();
    }

    let mut blocks = Vec::new();
    for n in counts {
        blocks.push(start_id);
        blocks.extend(std::iter::repeat_n(pad_id, n));
        blocks.push(end_id);
    }

    let ins_at = if !prompt_ids.is_empty() && prompt_ids[0] == 248045 {
        1
    } else {
        0
    };
    let mut out = Vec::with_capacity(prompt_ids.len() + blocks.len());
    out.extend_from_slice(&prompt_ids[..ins_at]);
    out.extend_from_slice(&blocks);
    out.extend_from_slice(&prompt_ids[ins_at..]);
    out
}
