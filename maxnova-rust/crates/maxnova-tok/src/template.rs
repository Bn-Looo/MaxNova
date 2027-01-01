//! Qwen3 / Qwen4 ChatML template renderer, tool schema formatter, and vision placeholder expander.

use crate::bpe::{Tokenizer,VISION_END_TOKEN_ID, VISION_PAD_TOKEN_ID, VISION_START_TOKEN_ID, VIDEO_PAD_TOKEN_ID};
use anyhow::{ensure,Result};
use std::collections::HashMap;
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
            max_inline_images: 64,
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

/// Internal representation separates template-generated control tokens from
/// ordinary text at construction time. Never tokenize a flattened ChatML
/// string for inference: dynamic descriptions, user text and result JSON can
/// spell any control label and must remain literal.
#[derive(Clone,Debug)]enum Fragment{Literal(String),Control(&'static str)}
#[derive(Clone,Debug,Default)]struct Prompt{parts:Vec<Fragment>,prefix_end_part:usize}
impl Prompt{
    fn text(&mut self,s:impl AsRef<str>){let s=s.as_ref();if s.is_empty(){return;}if let Some(Fragment::Literal(last))=self.parts.last_mut(){last.push_str(s)}else{self.parts.push(Fragment::Literal(s.to_owned()))}}
    fn control(&mut self,tag:&'static str){self.parts.push(Fragment::Control(tag));}
    fn append(&mut self,p:Prompt){for part in p.parts{match part{Fragment::Literal(x)=>self.text(x),Fragment::Control(x)=>self.control(x)}}}
    fn render(&self)->String{self.parts.iter().map(|x|match x{Fragment::Literal(s)=>s.as_str(),Fragment::Control(t)=>*t}).collect()}
    fn is_empty(&self)->bool{self.parts.is_empty()}
    fn trim_edges(&mut self){if let Some(Fragment::Literal(x))=self.parts.first_mut(){*x=x.trim_start().to_owned();}if let Some(Fragment::Literal(x))=self.parts.last_mut(){*x=x.trim_end().to_owned();}}
    fn trim_end(&mut self){if let Some(Fragment::Literal(x))=self.parts.last_mut(){*x=x.trim_end().to_owned();}}
    fn frame(&mut self,role:&str,body:Prompt){self.control("<|im_start|>");self.text(role);self.text("\n");self.append(body);self.control("<|im_end|>");self.text("\n");}
    fn mark_shared_prefix_end(&mut self){self.prefix_end_part=self.parts.len();}
    fn encode_with_cut(&self,tok:&Tokenizer)->Result<(Vec<u32>,usize)>{
        let bytes=self.parts.iter().try_fold(0usize,|n,x|n.checked_add(match x{Fragment::Literal(t)=>t.len(),Fragment::Control(t)=>t.len()})).ok_or_else(||anyhow::anyhow!("template byte overflow"))?;
        ensure!(bytes<=4*1024*1024&&self.parts.len()<=65_536,"chat template byte/fragment budget");
        let mut out=Vec::new();let mut checked=HashMap::<&'static str,u32>::new();let mut cut=0usize;
        for (idx,part) in self.parts.iter().enumerate(){
            if idx==self.prefix_end_part{cut=out.len();}
            match part{
                Fragment::Literal(t)=>{let ids=tok.encode_literal_verified(t)?;ensure!(ids.len()<=1_048_576usize.saturating_sub(out.len()),"chat template token budget");out.extend(ids);}
                Fragment::Control(label)=>{let id=if let Some(id)=checked.get(label){*id}else{let id=tok.verified_control_id(label)?;checked.insert(label,id);id};ensure!(out.len()<1_048_576,"chat template token budget");out.push(id);}
            }
        }
        if self.prefix_end_part==self.parts.len(){cut=out.len();}
        Ok((out,cut))
    }
}
fn normalize_tool_spec(t:&Value)->Option<Value>{
    let obj=t.as_object()?;
    if obj.get("type").and_then(Value::as_str)==Some("function")&&obj.get("function").is_some_and(Value::is_object){Some(t.clone())}
    else if let Some(f)=obj.get("function"){Some(serde_json::json!({"type":"function","function":f}))}
    else if obj.contains_key("name")&&obj.contains_key("parameters"){Some(serde_json::json!({"type":"function","function":t}))}
    else{None}
}
fn append_tool_choice_note(p:&mut Prompt,tool_choice:Option<&Value>){
    if let Some(tc)=tool_choice{if let Some(obj)=tc.as_object(){if let Some(n)=obj.get("function").and_then(|f|f.get("name")).and_then(Value::as_str).or_else(||obj.get("name").and_then(Value::as_str)).filter(|x|!x.is_empty()){p.text(format!("\nYou MUST call the function \"{}\".",n));}}else if tc.as_str()==Some("required"){p.text("\nYou MUST call at least one function from <tools>.");}}
}
fn tools_prompt_qwen4(tools:Option<&[Value]>,tool_choice:Option<&Value>)->Prompt{
    let mut p=Prompt::default();let Some(tools)=tools else{return p};
    if tools.is_empty()||tool_choice.and_then(Value::as_str)==Some("none"){return p;}
    let norm:Vec<Value>=tools.iter().filter_map(normalize_tool_spec).collect();
    if norm.is_empty(){return p;}
    p.text("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
    for t in norm{p.text(t.to_string());p.text("\n");}
    p.text("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
    p.control("<tool_call>");p.text("\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");p.control("</tool_call>");
    append_tool_choice_note(&mut p,tool_choice);
    p
}
fn tools_prompt(tools:Option<&[Value]>,tool_choice:Option<&Value>)->Prompt{
    let mut p=Prompt::default();let Some(tools)=tools else{return p};
    if tools.is_empty()||tool_choice.and_then(Value::as_str)==Some("none"){return p;}
    let mut norm=Vec::new();for t in tools{let Some(obj)=t.as_object()else{continue};if obj.get("type").and_then(Value::as_str)==Some("function")&&obj.get("function").is_some_and(Value::is_object){norm.push(t.clone());}else if obj.contains_key("name")&&obj.contains_key("parameters"){norm.push(serde_json::json!({"type":"function","function":t}));}}
    if norm.is_empty(){return p;}
    p.text("# Tools\nYou may call one or more functions to assist with the user query.\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>");
    for t in norm{p.text("\n");p.text(t.to_string());}
    p.text("\n</tools>\nFor each function call, return a json object with function name and arguments within ");
    p.control("<tool_call>");p.control("</tool_call>");p.text(" XML tags:\n");p.control("<tool_call>");p.text("\n{\"name\": \"<function-name>\", \"arguments\": <args-json-object>}\n");p.control("</tool_call>");
    append_tool_choice_note(&mut p,tool_choice);
    p
}
/// Rendering for diagnostics only, never for production tokenization.
pub fn build_tools_prompt_block(tools:Option<&[Value]>,tool_choice:Option<&Value>)->String{tools_prompt(tools,tool_choice).render()}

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

/// Strict structured messages parser shared by real count and generation.
/// Do not recover a serde error by silently dropping tool history or changing
/// a role to user: invalid history must be rejected.
pub fn parse_chat_messages(raw:&[Value])->Result<Vec<ChatMessage>>{
    ensure!(raw.len()<=4096,"chat history limit");
    raw.iter().map(|v|serde_json::from_value::<ChatMessage>(v.clone()).map_err(Into::into)).collect()
}
/// Exact contiguous tool-result reordering from official Qwen4 chat_template.jinja:123-177.
/// Text-only tool runs whose explicit tool_call_id matches the preceding assistant turn's
/// tool_calls IDs are sorted into call order; any unresolved/media run keeps input order.
fn reorder_tool_messages_qwen4<'a>(messages:&'a[ChatMessage])->Vec<&'a ChatMessage>{
    let mut out:Vec<&'a ChatMessage>=Vec::with_capacity(messages.len());
    let mut call_ids:Vec<&str>=Vec::new();
    let mut pending:Vec<(Option<usize>,&'a ChatMessage)>=Vec::new();
    let mut unresolved=false;
    for m in messages{
        if m.role!="tool"{
            if !pending.is_empty(){
                if !unresolved{pending.sort_by_key(|(pos,_)|pos.unwrap_or(usize::MAX));}
                out.extend(pending.drain(..).map(|(_,msg)|msg));
            }
            unresolved=false;
            if m.role=="assistant"{
                call_ids.clear();
                if let Some(calls)=&m.tool_calls{
                    for c in calls{if !c.id.is_empty(){call_ids.push(c.id.as_str());}}
                }
            }
            out.push(m);
        }else{
            let text_only=match &m.content{
                Value::Null|Value::String(_)=>true,
                Value::Array(items)=>items.iter().all(|part|part.is_string()||part.as_object().is_some_and(|o|o.get("type").and_then(Value::as_str)==Some("text"))),
                _=>false,
            };
            if !text_only{unresolved=true;}
            let pos=m.tool_call_id.as_deref().and_then(|cid|call_ids.iter().position(|id|*id==cid));
            if pos.is_none(){unresolved=true;}
            pending.push((pos,m));
        }
    }
    if !pending.is_empty(){
        if !unresolved{pending.sort_by_key(|(pos,_)|pos.unwrap_or(usize::MAX));}
        out.extend(pending.drain(..).map(|(_,msg)|msg));
    }
    out
}

fn append_qwen4_xml_tool_calls(body:&mut Prompt,calls:&[ToolCall]){
    for tc in calls{
        body.control("<tool_call>");
        body.text("\n<function=");
        body.text(&tc.function.name);
        body.text(">\n");
        let parsed_args=match &tc.function.arguments{
            Value::String(s)=>{
                let trimmed=s.trim();
                if trimmed.is_empty(){Value::Null}
                else{serde_json::from_str::<Value>(trimmed).unwrap_or_else(|_|Value::String(s.clone()))}
            }
            v=>v.clone(),
        };
        if let Some(map)=parsed_args.as_object(){
            for (k,v) in map{
                body.text("<parameter=");
                body.text(k);
                body.text(">\n");
                match v{
                    Value::String(sv)=>body.text(sv),
                    other=>body.text(other.to_string()),
                }
                body.text("\n</parameter>\n");
            }
        }
        body.text("</function>\n");
        body.control("</tool_call>");
    }
}

fn structured_prompt(messages:&[ChatMessage],opts:&TemplateOptions)->Prompt{
    let mut p=Prompt::default();
    let rf=build_response_format_instruction(opts.response_format.as_ref());
    if opts.qwen4_protocol{
        let mut tools=tools_prompt_qwen4(opts.tools.as_deref(),opts.tool_choice.as_ref());
        let q4_eff=if !opts.enable_thinking{
            "off"
        }else if matches!(opts.reasoning_effort.as_str(),"xhigh"|"high"|"low"){
            opts.reasoning_effort.as_str()
        }else{
            "high"
        };
        let mut head=Prompt::default();
        head.text(format!("Reasoning effort is set to {}.",q4_eff));
        if !tools.is_empty(){head.text("\n\n");head.append(std::mem::take(&mut tools));}
        p.frame("system",head);
        p.mark_shared_prefix_end();

        let mut rf_pending=rf;
        let ordered=reorder_tool_messages_qwen4(messages);
        let has_sys=ordered.iter().any(|m|matches!(m.role.as_str(),"system"|"developer"));
        if !rf_pending.is_empty()&&!has_sys{
            let mut rfb=Prompt::default();rfb.text(std::mem::take(&mut rf_pending));
            p.frame("system",rfb);
            p.mark_shared_prefix_end();
        }
        let mut emitted=0usize;
        let mut in_leading_sys=true;
        for m in ordered{
            let role=if m.role=="developer"{"system"}else{m.role.as_str()};
            let mut content=message_content(&m.content,opts,&mut emitted);
            if role=="system"{
                if !rf_pending.is_empty(){content.trim_end();content.text("\n\n");content.text(std::mem::take(&mut rf_pending));content.trim_edges();}
                p.frame("system",content);
                if in_leading_sys{p.mark_shared_prefix_end();}
            }else{
                in_leading_sys=false;
                if role=="assistant"{
                    let mut body=Prompt::default();
                    let reasoning=m.reasoning_content.as_deref().unwrap_or("").trim();
                    body.control("<think>");
                    if !reasoning.is_empty(){body.text(reasoning);}
                    body.control("</think>");
                    content.trim_edges();
                    if !content.is_empty(){body.append(content);}
                    if let Some(calls)=&m.tool_calls{
                        if !calls.is_empty(){append_qwen4_xml_tool_calls(&mut body,calls);}
                    }
                    p.frame("assistant",body);
                }else if role=="tool"{
                    let mut body=Prompt::default();
                    body.append(content);
                    body.text("\n");
                    p.frame("tool",body);
                }else{
                    p.frame(role,content);
                }
            }
        }
        if !opts.vision_note.is_empty(){let mut b=Prompt::default();b.text(&opts.vision_note);p.frame("user",b);}
        if opts.add_generation_prompt{
            p.control("<|im_start|>");
            p.text("assistant\n");
            p.control("<think>");
            if !opts.enable_thinking{p.control("</think>");}
        }
        return p;
    }

    // Legacy Qwen3 compatibility path (qwen4_protocol == false)
    let tools=tools_prompt(opts.tools.as_deref(),opts.tool_choice.as_ref());
    let mut extras=tools;if !rf.is_empty(){if !extras.is_empty(){extras.text("\n\n");}extras.text(rf);}
    let has_sys=messages.iter().any(|m|matches!(m.role.as_str(),"system"|"developer"));
    if !extras.is_empty()&&!has_sys{p.frame("system",std::mem::take(&mut extras));p.mark_shared_prefix_end();}
    let mut emitted=0usize;
    let mut in_leading_sys=true;
    for m in messages{
        let role=m.role.as_str();let mut content=message_content(&m.content,opts,&mut emitted);
        if matches!(role,"system"|"developer")&&!extras.is_empty(){
            content.trim_end();content.text("\n\n");content.append(std::mem::take(&mut extras));content.trim_edges();p.frame("system",content);
            if in_leading_sys{p.mark_shared_prefix_end();}
        }else if matches!(role,"system"|"developer"){
            p.frame("system",content);
            if in_leading_sys{p.mark_shared_prefix_end();}
        }else{
            in_leading_sys=false;
            if role=="assistant"&&m.tool_calls.as_ref().is_some_and(|v|!v.is_empty()){
                let mut body=Prompt::default();if !content.render().trim().is_empty(){body.append(content);body.text("\n");}
                for(i,tc)in m.tool_calls.as_ref().unwrap().iter().enumerate(){if i>0{body.text("\n");}let args=match &tc.function.arguments{Value::String(s)=>serde_json::from_str::<Value>(s).unwrap_or_else(|_|Value::String(s.clone())),v=>v.clone()};let mut payload=serde_json::json!({"name":tc.function.name,"arguments":args});if !tc.id.is_empty(){payload["id"]=serde_json::json!(&tc.id);}body.control("<tool_call>");body.text("\n");body.text(payload.to_string());body.text("\n");body.control("</tool_call>");}p.frame("assistant",body);
            }else if role=="tool"{let mut body=Prompt::default();body.control("<tool_response>");body.text("\n");if let Some(id)=m.tool_call_id.as_deref().filter(|s|!s.is_empty()){body.text(serde_json::json!({"tool_call_id":id,"content":content.render()}).to_string());}else{body.append(content);}body.text("\n");body.control("</tool_response>");p.frame("user",body);}
            else{p.frame(role,content);}
        }
    }
    if !opts.vision_note.is_empty(){let mut b=Prompt::default();b.text(&opts.vision_note);p.frame("user",b);}
    if opts.add_generation_prompt{p.control("<|im_start|>");p.text("assistant\n");if !opts.enable_thinking{p.control("<think>");p.text("\n\n");p.control("</think>");p.text("\n\n");}}
    p
}
/// Display-only ChatML rendering. The bytes alone do not retain trust
/// provenance; inference MUST use `encode_chat_messages_qwen` instead.
pub fn format_chat_messages_qwen(messages:&[ChatMessage],opts:&TemplateOptions)->String{structured_prompt(messages,opts).render()}
/// Actual compatibility Qwen ChatML path returning `(token_ids, shared_prefix_tokens)`,
/// where `shared_prefix_tokens` is the exact token count right after all leading
/// `system`/`developer` + `# Tools` frames (for KV prefix caching).
pub fn encode_chat_messages_qwen_with_cuts(tok:&Tokenizer,messages:&[ChatMessage],opts:&TemplateOptions)->Result<(Vec<u32>,usize)>{
    ensure!(messages.len()<=4096,"chat history limit");let mut images=0usize;
    for m in messages{
        ensure!(matches!(m.role.as_str(),"system"|"developer"|"user"|"assistant"|"tool"),"invalid chat role");
        if let Some(calls)=&m.tool_calls{ensure!(m.role=="assistant"&&calls.len()<=32&&calls.iter().all(|c|c.call_type=="function"&&!c.function.name.is_empty()&&!c.id.is_empty()),"invalid historical tool calls");}
        if m.role=="tool"{ensure!(m.content.is_string()&&m.tool_call_id.as_deref().is_some_and(|id|!id.is_empty()),"invalid tool result");}
        if let Some(items)=m.content.as_array(){for item in items{if let Some(obj)=item.as_object(){let ty=obj.get("type").and_then(Value::as_str).unwrap_or("");let normalized=ty.to_ascii_lowercase();ensure!(!matches!(normalized.as_str(),"image_url"|"input_image"|"video_url"|"input_video"|"input_audio"|"audio_url")||normalized==ty,"invalid media part type");if matches!(ty,"image_url"|"input_image"){ensure!(opts.inline_vision_markers&&m.role=="user"&&image_url(obj).is_some(),"unverified image content/role or missing media data");images+=1;}else if matches!(ty,"video_url"|"input_video"){anyhow::bail!("当前模型模板与推理后端不支持视频附件 (video_url/input_video)，请移除视频或切换支持视频编码的模型");}else if matches!(ty,"input_audio"|"audio_url"){anyhow::bail!("当前模型模板与推理后端不支持音频附件 (input_audio/audio_url)，请移除音频或切换支持音频编码的模型");}}}}
    }
    ensure!(images<=opts.max_inline_images,"too many image placeholders");
    let prompt=structured_prompt(messages,opts);prompt.encode_with_cut(tok)
}
/// Actual compatibility Qwen ChatML path, distinct from the official native
/// Qwen4 text-only oracle. Literal BPE excludes all reserved IDs; exact
/// structural controls come from the loaded vocabulary, not from message
/// strings. Refuse malformed roles/media/history rather than fabricating.
pub fn encode_chat_messages_qwen(tok:&Tokenizer,messages:&[ChatMessage],opts:&TemplateOptions)->Result<Vec<u32>>{
    encode_chat_messages_qwen_with_cuts(tok,messages,opts).map(|(ids,_)|ids)
}
fn image_url(obj:&serde_json::Map<String,Value>)->Option<&str>{obj.get("image_url").and_then(|v|v.as_str().or_else(||v.get("url").and_then(Value::as_str))).or_else(||obj.get("url").and_then(Value::as_str)).filter(|s|!s.trim().is_empty())}
fn message_content(val:&Value,opts:&TemplateOptions,emitted:&mut usize)->Prompt{
    let mut p=Prompt::default();match val{
        Value::Null=>{},Value::String(s)=>p.text(s),Value::Array(items)=>{let mut first=true;for item in items{
            if let Some(obj)=item.as_object(){let ty=obj.get("type").and_then(Value::as_str).unwrap_or("");if matches!(ty,"image_url"|"input_image"|"video_url"|"input_video"|"input_audio"|"audio_url"){
                if !matches!(ty,"image_url"|"input_image")||!opts.inline_vision_markers||image_url(obj).is_none()||*emitted>=opts.max_inline_images{continue;}
                if !first{p.text("\n");}first=false;*emitted+=1;p.control("<|vision_start|>");p.control("<|image_pad|>");p.control("<|vision_end|>");continue;
            }}if !first{p.text("\n");}first=false;if let Some(o)=item.as_object(){p.text(o.get("text").and_then(Value::as_str).unwrap_or(""));}else if let Some(s)=item.as_str(){p.text(s);}else{p.text(item.to_string());}
        }},other=>p.text(other.to_string())
    }p
}
/// The current native worker ABI uses these exact media IDs. No fallback
/// insertion, zero-count filtering, or apparent success for mismatched frames.
pub fn inject_vision_pad_blocks_verified(tok:&Tokenizer,prompt:&[u32],counts:&[usize])->Result<Vec<u32>>{
    ensure!(!counts.is_empty()&&counts.len()<=64&&counts.iter().all(|n|*n>0),"invalid media frame token counts");
    let start=tok.verified_control_id("<|vision_start|>")?;let pad=tok.verified_control_id("<|image_pad|>")?;let end=tok.verified_control_id("<|vision_end|>")?;
    ensure!((start,pad,end)==(VISION_START_TOKEN_ID,VISION_PAD_TOKEN_ID,VISION_END_TOKEN_ID),"loaded vision marker IDs do not match native worker ABI");
    let n=counts.iter().try_fold(prompt.len().saturating_sub(counts.len()),|n,x|n.checked_add(*x)).ok_or_else(||anyhow::anyhow!("media token count overflow"))?;ensure!(n<=1_048_576,"media token budget");
    let mut out=Vec::with_capacity(n);let mut i=0;let mut frame=0;while i<prompt.len(){let id=prompt[i];if id==start{ensure!(prompt.get(i..i+3)==Some(&[start,pad,end][..])&&frame<counts.len(),"vision placeholder/frame mismatch");out.push(start);out.extend(std::iter::repeat_n(pad,counts[frame]));out.push(end);i+=3;frame+=1;}else{ensure!(![pad,end,VIDEO_PAD_TOKEN_ID].contains(&id),"unpaired media token");out.push(id);i+=1;}}
    ensure!(frame==counts.len(),"vision placeholder/frame mismatch");Ok(out)
}
/// Raw token input is an explicit local-only contract, but cannot pretend it
/// owns actual media frames or rely on the native worker interpreting them.
pub fn reject_raw_media_tokens(tok:&Tokenizer,ids:&[u32])->Result<()>{
    let mut media=vec![VISION_START_TOKEN_ID,VISION_PAD_TOKEN_ID,VISION_END_TOKEN_ID,VIDEO_PAD_TOKEN_ID];for s in ["<|vision_start|>","<|image_pad|>","<|vision_end|>","<|video_pad|>"]{if let Some(id)=tok.token_id(s){media.push(id);}}
    ensure!(!ids.iter().any(|id|media.contains(id)),"raw prompt IDs cannot carry media placeholders");Ok(())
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
