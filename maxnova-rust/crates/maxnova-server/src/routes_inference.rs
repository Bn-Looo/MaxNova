//! Inference & multimodal routes:
//! - POST /v1/chat/completions (OpenAI Chat Completions, SSE + JSON)
//! - POST /v1/responses        (OpenAI Responses API, SSE + JSON)
//! - POST /v1/messages         (Anthropic Messages API, SSE + JSON)
//! - POST /v1/messages/count_tokens
use crate::backend::{DoneMetrics, GenerateEvent, GenerateRequest};
use crate::protocol::{
    anthropic_to_openai_request, build_usage_dict, extract_images_from_messages,
    extract_videos_from_messages, is_thinking_enabled,
    make_timings, now_unix_secs, openai_to_anthropic_response, openai_to_responses_response,
    parse_sampling_params, parse_stop_seqs, resolve_reasoning_effort, resolve_request_max_tokens,
    responses_to_openai_request, short_hex, split_think_content, ThinkStreamSplitter,
};
use crate::AppState;
use crate::gateway_contract::{NativeRequest,ToolContract,output_plan,parse_unique,strict_prompt_extract,split_tool_reasoning};
use crate::structured_output::{PredictionSpec, ZeroLeakJsonGuard};
use crate::thinking_guard::{GuardAction, StopState, ThinkGuardConfig, ThreeStageThinkingGuard};
const MAX_BUFFERED_OUTPUT:usize=4*1024*1024;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures_util::stream;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::convert::Infallible;
use std::time::Instant;
use tokio::sync::mpsc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ApiProtocol {
    OpenAiChat,
    Anthropic,
    Responses,
}

impl ApiProtocol {
    fn as_str(self) -> &'static str {
        match self {
            ApiProtocol::OpenAiChat => "openai_chat",
            ApiProtocol::Anthropic => "anthropic",
            ApiProtocol::Responses => "responses",
        }
    }
}

struct HttpRequestLease { st:AppState, id:String, cancel_on_drop:bool }
impl HttpRequestLease {
    fn reserve(st:&AppState,id:&str)->Option<Self>{
        if !st.in_flight.lock().insert(id.to_owned()){return None}
        Some(Self{st:st.clone(),id:id.to_owned(),cancel_on_drop:false})
    }
}
impl Drop for HttpRequestLease{
    fn drop(&mut self){
        // Keep the ID reserved until cancellation completes: a later request cannot be hit.
        if self.cancel_on_drop{let _=self.st.backend.cancel_request(&self.id);}
        self.st.in_flight.lock().remove(&self.id);
    }
}

fn backend_error(e: crate::BackendError) -> Response {
    let status = StatusCode::from_u16(e.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    let mut resp = (status, Json(e.to_json())).into_response();
    if matches!(status, StatusCode::TOO_MANY_REQUESTS | StatusCode::SERVICE_UNAVAILABLE)
        && !resp.headers().contains_key(header::RETRY_AFTER)
    {
        resp.headers_mut()
            .insert(header::RETRY_AFTER, HeaderValue::from_static("5"));
    }
    resp
}
fn find_earliest_stop(haystack: &str, stops: &[String]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for sq in stops {
        if let Some(idx) = haystack.find(sq.as_str()) {
            best = Some(match best {
                Some(b) => b.min(idx),
                None => idx,
            });
        }
    }
    best
}

pub async fn post_messages_count_tokens(State(state): State<AppState>, body: Bytes) -> Response {
    let raw_body: Value = if body.is_empty() {
        json!({})
    } else {
        match serde_json::from_slice(&body) {
            Ok(v) => v,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({
                        "type": "error",
                        "error": { "type": "invalid_request_error", "message": format!("invalid JSON: {e}") }
                    })),
                )
                    .into_response();
            }
        }
    };
    let requested=match raw_body.get("model"){None=>None,Some(Value::String(s)) if !s.trim().is_empty() && s.len()<=256=>Some(s.clone()),_=>return (StatusCode::BAD_REQUEST,Json(json!({"error":"invalid model ID"}))).into_response()};
    if state.lan_request && requested.as_deref().is_some_and(|id|id.starts_with("profile:")){return (StatusCode::NOT_FOUND,Json(json!({"error":"unknown model"}))).into_response();}
    let route=match state.backend.prepare_count_route(requested).await{Ok(r)=>r,Err(e)=>return (StatusCode::from_u16(e.status).unwrap_or(StatusCode::BAD_REQUEST),Json(e.to_json())).into_response()};
    let model_name = route.model.clone();
    let oai_req = match anthropic_to_openai_request(&raw_body, &model_name) {
        Ok(v) => v,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "type": "error",
                    "error": { "type": "invalid_request_error", "message": e }
                })),
            )
                .into_response();
        }
    };
    let messages=oai_req["messages"].as_array().map(Vec::as_slice).unwrap_or_default();
    if !extract_images_from_messages(messages).is_empty() || !extract_videos_from_messages(messages).is_empty(){
        return (StatusCode::UNPROCESSABLE_ENTITY,Json(json!({"error":"exact multimodal token count is not available"}))).into_response();
    }
    let tools=oai_req.get("tools").and_then(Value::as_array).map(Vec::as_slice);
    let contract=match ToolContract::parse(tools,oai_req.get("tool_choice"),messages,true){Ok(v)=>v,Err(e)=>return backend_error(e)};
    let format=raw_body.get("output_format").or_else(||raw_body.pointer("/output_config/format"));
    match output_plan(format,&contract,false){Ok(None)=>{},Ok(Some(_))=>return backend_error(crate::BackendError::new(422,"exact native constrained template token count not available")),Err(e)=>return backend_error(e)}
    let enable_thinking=is_thinking_enabled(&raw_body);
    match state.backend.count_tokens(&oai_req, enable_thinking) {
        Ok(_) if !state.backend.generation_matches(route.generation)=>(StatusCode::CONFLICT,Json(json!({"error":"model changed during count"}))).into_response(),
        Ok(input_tokens) => Json(json!({ "input_tokens": input_tokens })).into_response(),
        Err(e) => {
            let status = StatusCode::from_u16(e.status).unwrap_or(StatusCode::BAD_REQUEST);
            (
                status,
                Json(json!({
                    "type": "error",
                    "error": { "type": "invalid_request_error", "message": e.message }
                })),
            )
                .into_response()
        }
    }
}

pub async fn post_chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    handle_inference(state, headers, body, ApiProtocol::OpenAiChat).await
}

pub async fn post_messages(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    handle_inference(state, headers, body, ApiProtocol::Anthropic).await
}

pub async fn post_responses(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    handle_inference(state, headers, body, ApiProtocol::Responses).await
}

async fn handle_inference(
    state: AppState,
    headers: HeaderMap,
    raw_bytes: Bytes,
    proto: ApiProtocol,
) -> Response {
    let t_arrive = Instant::now();
    let raw_body=match parse_unique(&raw_bytes){Ok(v) if v.is_object()=>v,Ok(_)=>return backend_error(crate::BackendError::bad_request("request must be an object")),Err(e)=>return backend_error(e)};

    // Reject explicit sampler contracts that the registered native workers cannot honor.
    // Do not accept a GBNF/guide/logit request and silently return ordinary unconstrained text.
    let nonnull=|k:&str|raw_body.get(k).filter(|v|!v.is_null());
    // An empty GBNF source/template or empty structured-output *configuration* is a common no-op.
    // A JSON Schema {} still requires valid JSON; a false schema or empty token allowlist is not a no-op.
    let constrained=["grammar","guided_grammar"].iter().any(|k|nonnull(k).is_some_and(|v|!v.as_str().is_some_and(|s|s.trim().is_empty())))
        || ["guided_json","guided_regex","guided_choice","json_schema","allowed_token_ids"].iter().any(|k|nonnull(k).is_some())
        || nonnull("structured_outputs").is_some_and(|v|!v.as_object().is_some_and(|m|m.is_empty() || m.values().all(Value::is_null)));
    let bias=raw_body.get("logit_bias").is_some_and(|v|!v.is_null() && !v.as_object().is_some_and(|m|m.is_empty()));
    let logprobs=raw_body.get("logprobs").is_some_and(|v|!v.is_null() && v!=false)
        || raw_body.get("top_logprobs").is_some_and(|v|!v.is_null() && v.as_u64()!=Some(0));
    if constrained || bias || logprobs{return (StatusCode::UNPROCESSABLE_ENTITY,Json(json!({"error":"requested native sampler/grammar/logit constraint is not implemented for this worker"}))).into_response();}
    if raw_body.get("n").is_some_and(|v|!v.is_null() && v.as_u64()!=Some(1)){
        return (StatusCode::UNPROCESSABLE_ENTITY,Json(json!({"error":"only one completion per request is supported; n must be 1"}))).into_response()
    }
    let priority=match raw_body.get("priority"){
        None=>0,Some(_) if state.lan_request=>return (StatusCode::FORBIDDEN,Json(json!({"error":"priority is a local-only control"}))).into_response(),
        Some(v)=>match v.as_i64(){Some(n @ -2..=2)=>n as i8,_=>return (StatusCode::BAD_REQUEST,Json(json!({"error":"priority must be an integer in -2..2"}))).into_response()}
    };
    let model_name = state.backend.model_name();
    let body = match proto {
        ApiProtocol::Anthropic => match anthropic_to_openai_request(&raw_body, &model_name) {
            Ok(v) => v,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "error": format!("invalid JSON body: {e}") })),
                )
                    .into_response();
            }
        },
        ApiProtocol::Responses => match responses_to_openai_request(&raw_body, &model_name) {
            Ok(v) => v,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "error": format!("invalid JSON body: {e}") })),
                )
                    .into_response();
            }
        },
        ApiProtocol::OpenAiChat => raw_body.clone(),
    };

    let messages: Vec<Value> = body
        .get("messages")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let prompt_token_ids = match body.get("prompt_token_ids") {
        None | Some(Value::Null) => None,
        Some(Value::Array(xs)) if !xs.is_empty() => {
            let ids:Option<Vec<u32>>=xs.iter().map(|x|x.as_u64().and_then(|n|i32::try_from(n).ok()).map(|n|n as u32)).collect();
            if ids.is_none(){return (StatusCode::BAD_REQUEST,Json(json!({"error":"prompt_token_ids must be nonnegative signed-32-bit token IDs"}))).into_response();}
            ids
        },
        _ =>return (StatusCode::BAD_REQUEST,Json(json!({"error":"prompt_token_ids must be a nonempty array"}))).into_response()
    };
    if prompt_token_ids.is_none() && messages.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "messages or prompt_token_ids must be non-empty" })),
        )
            .into_response();
    }

    let tools:Option<Vec<Value>>=match body.get("tools").or_else(||body.get("functions")){
        None|Some(Value::Null)=>None,Some(Value::Array(a))=>Some(a.clone()),_=>return backend_error(crate::BackendError::bad_request("tools must be an array"))};
    let tool_choice: Option<Value> = body
        .get("tool_choice")
        .or_else(|| body.get("function_call"))
        .filter(|v| !v.is_null())
        .cloned();
    let response_format: Option<Value> = body
        .get("response_format").or_else(||raw_body.pointer("/text/format")).or_else(||raw_body.pointer("/output_config/format")).or_else(||raw_body.get("output_format"))
        .filter(|v| !v.is_null())
        .cloned();
    let stream_mode = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let ignore_eos = body.get("ignore_eos").and_then(Value::as_bool).unwrap_or(false);
    let stop_seqs = parse_stop_seqs(&body);
    let parallel=match body.get("parallel_tool_calls").or_else(||raw_body.get("parallel_tool_calls")){None=>true,Some(Value::Bool(v))=>*v,_=>return backend_error(crate::BackendError::bad_request("parallel_tool_calls must be boolean"))};
    let contract=match ToolContract::parse(tools.as_deref(),tool_choice.as_ref(),&messages,parallel){Ok(v)=>v,Err(e)=>return backend_error(e)};
    let native=match output_plan(response_format.as_ref(),&contract,stream_mode){Ok(v)=>v,Err(e)=>return backend_error(e)};
    // JSON grammar masks EOS until completion; user stop markers must not
    // truncate it and explicit thinking/media may not be silently ignored.
    if native.is_some()&&(ignore_eos||!stop_seqs.is_empty()||((body.get("enable_thinking").is_some()||body.get("thinking").is_some()||body.get("reasoning_effort").is_some()||body.pointer("/chat_template_kwargs/enable_thinking").is_some())&&is_thinking_enabled(&body))){return backend_error(crate::BackendError::new(422,"native grammar requires non-thinking generation without custom stop/ignore_eos"));}
    let mut enable_thinking=if native.is_some(){false}else{is_thinking_enabled(&body)};
    let mut reasoning_effort=if native.is_some(){"off".into()}else{resolve_reasoning_effort(&body)};

    let rid = headers
        .get("x-request-id")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .unwrap_or_else(|| format!("chatcmpl-{}", short_hex(12)));

    let mut session_key = headers
        .get("x-session-id")
        .and_then(|v| v.to_str().ok())
        .or_else(|| body.get("user").and_then(Value::as_str))
        .unwrap_or("")
        .trim()
        .to_string();

    let image_urls = extract_images_from_messages(&messages);
    let video_urls = extract_videos_from_messages(&messages);
    let audio_urls_or_b64: Vec<String> = messages
        .iter()
        .filter_map(|m| m.get("content").and_then(Value::as_array))
        .flatten()
        .filter_map(|part| {
            let ty = part.get("type").and_then(Value::as_str).unwrap_or("");
            if ty == "input_audio" || part.get("input_audio").is_some() {
                part.get("input_audio")
                    .and_then(|a| a.get("data").and_then(Value::as_str))
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            } else if ty == "audio_url" || part.get("audio_url").is_some() {
                part.get("audio_url")
                    .and_then(|a| a.as_str().or_else(|| a.get("url").and_then(Value::as_str)))
                    .or_else(|| part.get("url").and_then(Value::as_str))
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            } else {
                None
            }
        })
        .collect();
    let has_audio = !audio_urls_or_b64.is_empty()
        || messages.iter().any(|m| {
            m.get("content")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .any(|part| {
                    matches!(
                        part.get("type").and_then(Value::as_str),
                        Some("input_audio" | "audio_url")
                    ) || part.get("audio_url").is_some()
                        || part.get("input_audio").is_some()
                })
        });

    if state.lan_request {
        if image_urls.iter().any(|s|!s.starts_with("data:image/") || !s.split_once(',').is_some_and(|(head,_)|head.ends_with(";base64"))){
            return (StatusCode::BAD_REQUEST,Json(json!({"error":"LAN images must be inline base64 data; file paths and URLs are not accepted"}))).into_response();
        }
        if video_urls.iter().any(|s|!s.starts_with("data:video/") && !s.starts_with("data:image/gif") || !s.split_once(',').is_some_and(|(head,_)|head.ends_with(";base64"))){
            return (StatusCode::BAD_REQUEST,Json(json!({"error":"LAN videos must be inline base64 data; file paths and URLs are not accepted"}))).into_response();
        }
        if audio_urls_or_b64.iter().any(|s| s.starts_with("file://") || s.contains(":\\") || s.starts_with('/')){
            return (StatusCode::BAD_REQUEST,Json(json!({"error":"LAN audio must be inline base64 data; file paths are not accepted"}))).into_response();
        }
        if prompt_token_ids.is_some(){return (StatusCode::BAD_REQUEST,Json(json!({"error":"raw token IDs are local-only"}))).into_response();}
        // Isolate KV/session caches per verified remote API key so different users never share state.
        let key_salt = headers
            .get("x-maxnova-remote-key-id")
            .and_then(|v| v.to_str().ok())
            .filter(|s| !s.is_empty() && s.len() <= 64)
            .unwrap_or("ephemeral");
        if session_key.is_empty() {
            session_key = format!("remote:{key_salt}:{}", uuid::Uuid::new_v4().simple());
        } else {
            session_key = format!("remote:{key_salt}:{session_key}");
        }
    }
    if !crate::valid_request_id(&rid) {return (StatusCode::BAD_REQUEST,Json(json!({"error":"invalid X-Request-Id"}))).into_response();}
    if native.is_some() && (!image_urls.is_empty()||!video_urls.is_empty()||has_audio||prompt_token_ids.is_some()) {
        return backend_error(crate::BackendError::new(422,"native grammar currently supports text messages only"));
    }
    // JGEN remains private loopback even when LAN inference is enabled.
    if native.is_some()&&state.lan_request{return backend_error(crate::BackendError::new(403,"native grammar lab is loopback-only"));}
    let requested = match raw_body.get("model") {
        Some(Value::String(v)) if !v.trim().is_empty() && v.len()<=256=>Some(v.clone()),
        None=>None,
        _=>return (StatusCode::BAD_REQUEST,Json(json!({"error":"model must be a nonempty registered ID"}))).into_response()
    };
    if state.lan_request && requested.as_deref().is_some_and(|id|id.starts_with("profile:")){return (StatusCode::NOT_FOUND,Json(json!({"error":"unknown model"}))).into_response();}
    let Some(mut owned_request)=HttpRequestLease::reserve(&state,&rid) else{return (StatusCode::CONFLICT,Json(json!({"error":"request ID already in flight"}))).into_response()};
    let route=match state.backend.prepare_route_with_constraint(requested,native.is_some()).await {Ok(v)=>v,Err(e)=>return backend_error(e)};
    state.backend.record_client_handshake();
    if native.is_some()&&stream_mode&&!state.backend.native_grammar_streaming_supported(route.generation){return backend_error(crate::BackendError::new(422,"native token-delta streaming not confirmed on current worker"));}
    let model_name=route.model.clone();
    let req_model_echo=model_name.clone();
    if !image_urls.is_empty() || !video_urls.is_empty() || has_audio {
        let status = state.backend.get_vision_status();
        let image_supported = state.backend.active_mode() == "igpu"
            && status["worker_reports_vision"].as_bool() == Some(true);
        let audio_supported = maxnova_vision::probe_local_asr_recognizer().is_some();
        let caps = maxnova_vision::ModelModalityCapabilities {
            model_path: model_name.clone(),
            model_format: state.backend.active_mode(),
            text_supported: true,
            image_supported,
            image_component: if image_supported {
                Some("worker_vision".into())
            } else {
                None
            },
            image_missing_reason: if image_supported {
                None
            } else {
                Some("当前模型/后端未启用或缺少视觉编码组件，无法处理图片附件（禁止纯文本盲答）".into())
            },
            video_supported: image_supported,
            video_missing_reason: if image_supported {
                None
            } else {
                Some("当前模型/后端未启用或缺少视觉编码组件，无法对视频关键帧进行视觉理解（禁止纯文本盲答）".into())
            },
            audio_supported,
            audio_missing_reason: if audio_supported {
                None
            } else {
                Some("当前主机未检测到本地离线语音识别引擎 (Windows System.Speech)，不支持 input_audio/audio_url 附件".into())
            },
        };
        if let Err(e) = maxnova_vision::validate_request_modalities(
            &caps,
            !image_urls.is_empty(),
            !video_urls.is_empty(),
            has_audio,
        ) {
            return (
                StatusCode::UNPROCESSABLE_ENTITY,
                Json(json!({ "error": e.to_string() })),
            )
                .into_response();
        }
    }
    let active_mode=state.backend.active_mode();let dual=active_mode=="dual_gguf";
    if dual {
        if state.lan_request{return backend_error(crate::BackendError::new(403,"private OV59 dual experiment is loopback-only"));}
        if stream_mode||ignore_eos||!stop_seqs.is_empty()||native.is_some()||((body.get("enable_thinking").is_some()||body.get("thinking").is_some()||body.get("reasoning_effort").is_some()||body.pointer("/chat_template_kwargs/enable_thinking").is_some())&&enable_thinking){return backend_error(crate::BackendError::new(422,"private OV59 dual requires nonstreaming greedy text with fixed EOS, no custom stop/thinking/native grammar"));}
        enable_thinking=false;reasoning_effort="off".into();
    }
    let ceiling=if native.is_some()||dual{state.backend.max_context_ceiling().min(4096)}else{state.backend.max_context_ceiling()};
    let max_tokens = match resolve_request_max_tokens(&body,ceiling) {
        Ok(m) => m,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response(),
    };
    let explicit_thinking_requested = body.get("enable_thinking").and_then(Value::as_bool) == Some(true)
        || body.pointer("/chat_template_kwargs/enable_thinking").and_then(Value::as_bool) == Some(true)
        || body.get("reasoning_effort").is_some_and(|v| !v.is_null() && v.as_bool() != Some(false))
        || body.get("thinking").is_some_and(|v| !v.is_null() && v.as_bool() != Some(false));
    let short_budget_auto_off = enable_thinking && !explicit_thinking_requested && max_tokens <= 192;
    if short_budget_auto_off {
        enable_thinking = false;
        reasoning_effort = "off".into();
    }

    if native.is_some()&&max_tokens>4096{return backend_error(crate::BackendError::new(422,"native grammar output limit is 4096 tokens"));}
    let sampling = match parse_sampling_params(&body, &active_mode) {
        Ok(s) => s,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response(),
    };
    let prediction = match PredictionSpec::parse_from_body(&body) {
        Ok(p) => p,
        Err(e) => return backend_error(e),
    };
    let strict_exact = dual
        || body
            .get("strict_exact")
            .and_then(Value::as_bool)
            .unwrap_or(false);
    let max_codeblocks = body
        .get("thinking_max_codeblocks")
        .and_then(Value::as_u64)
        .map(|n| n as usize);

    let gen_req = GenerateRequest {
        request_id: rid.clone(),
        generation: route.generation,
        priority,
        protocol: proto.as_str().to_string(),
        model: Some(req_model_echo.clone()),
        messages,
        prompt_token_ids,
        tools: tools.clone(),
        tool_choice: tool_choice.clone(),
        response_format: response_format.clone(),
        native_json:native.clone(),
        max_tokens,
        stream: stream_mode,
        ignore_eos,
        stop: stop_seqs.clone(),
        sampling: sampling.clone(),
        enable_thinking,
        reasoning_effort,
        session_key,
        image_urls,
        video_urls,
        prediction: prediction.clone(),
        raw_body,
    };

    let handle = match state.backend.generate(gen_req).await {
        Ok(h) => h,
        Err(e) => return backend_error(e),
    };

    // Always cancel on drop until a terminal Done/Error event is observed,
    // including streaming tasks that panic or return early on disconnect.
    owned_request.cancel_on_drop = true;
    let created = now_unix_secs();
    let allow_tools=contract.allowed();
    let think_guard_cfg = ThinkGuardConfig::for_request(
        enable_thinking,
        strict_exact,
        allow_tools,
        native.is_some(),
        max_tokens,
        max_codeblocks,
    );

    if stream_mode {
        let (tx, rx) = mpsc::channel::<Event>(64);
        let backend_clone = state.backend.clone();
        let is_lan=state.lan_request;
        let rid_task = rid.clone();
        let model_task = model_name.clone();
        let echo_task = req_model_echo.clone();
        let mode_task = active_mode.clone();
        let sampling_task = sampling.clone();
        let prediction_task = prediction.clone();
        let guard_cfg_task = think_guard_cfg.clone();

        tokio::spawn(async move {
            let _pinned_model = route;
            let mut owned_request = owned_request;
            run_sse_stream(
                tx,
                handle.rx,
                proto,
                rid_task,
                created,
                model_task,
                echo_task,
                mode_task,
                handle.estimated_prompt_tokens,
                stop_seqs,
                contract,
                native,
                max_tokens,
                t_arrive,
                sampling_task,
                prediction_task,
                guard_cfg_task,
                backend_clone,
                is_lan,
                &mut owned_request.cancel_on_drop,
            )
            .await;
        });

        let ev_stream = stream::unfold(rx, |mut r| async move {
            r.recv().await.map(|ev| (Ok::<Event, Infallible>(ev), r))
        });

        let mut resp = Sse::new(ev_stream).into_response();
        let hdrs = resp.headers_mut();
        hdrs.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        if let Ok(v) = HeaderValue::from_str(&rid) {
            hdrs.insert("X-Request-Id", v);
        }
        return resp;
    }

    // ── Non-streaming path ────────────────────────────────────────────────────
    let mut rx = handle.rx;
    let mut actual_prompt_n = handle.estimated_prompt_tokens;
    let mut t_first_tok: Option<Instant> = None;
    let mut t_first32: Option<Instant> = None;
    let mut t_prev_tok: Option<Instant> = None;
    let mut max_itl_ms = 0.0_f64;
    let mut emitted_ids: Vec<u32> = Vec::new();
    let mut full_text = String::new();
    let mut direct_tcs: Vec<Value> = Vec::new();
    let mut native_json_text=None;
    let mut done_metrics: Option<DoneMetrics> = None;

    while let Some(ev) = rx.recv().await {
        match ev {
            GenerateEvent::PromptTokens { prompt_tokens } => {
                actual_prompt_n = prompt_tokens;
            }
            GenerateEvent::Resume { prompt_tokens, .. } => {
                if prompt_tokens > 0 {
                    actual_prompt_n = prompt_tokens;
                }
            }
            GenerateEvent::Prefill { total, .. } => {
                if total > 0 {
                    actual_prompt_n = actual_prompt_n.max(total);
                }
            }
            GenerateEvent::NativeJsonChunk{..}=>{let _=state.backend.cancel_request(&rid);return backend_error(crate::BackendError::new(502,"unexpected provisional native delta in nonstreaming request"));}
            GenerateEvent::NativeJson{text}=>{
                if native.is_none()||native_json_text.is_some()||!full_text.is_empty()||!direct_tcs.is_empty()||text.len()>MAX_BUFFERED_OUTPUT{return backend_error(crate::BackendError::new(502,"unexpected/multiple native JSON receipt"));}
                native_json_text=Some(text);
            }
            GenerateEvent::Token { token_id, text } => {
                if native.is_some()||text.len()>MAX_BUFFERED_OUTPUT.saturating_sub(full_text.len()){return backend_error(crate::BackendError::new(502,"non-native or oversized output"));}
                if token_id.is_none() && text == "<think>" && full_text.is_empty() && emitted_ids.is_empty() {
                    full_text.push_str("<think>");
                    continue;
                }
                let now = Instant::now();
                if t_first_tok.is_none() {
                    t_first_tok = Some(now);
                }
                if let Some(prev) = t_prev_tok {
                    let dt_ms = now.duration_since(prev).as_secs_f64() * 1000.0;
                    if dt_ms > max_itl_ms {
                        max_itl_ms = dt_ms;
                    }
                }
                t_prev_tok = Some(now);
                if let Some(tid) = token_id {
                    emitted_ids.push(tid);
                    if emitted_ids.len() == 32 && t_first32.is_none() {
                        t_first32 = Some(now);
                    }
                }
                if full_text == "<think>" {
                    let trimmed = text.trim_start();
                    if let Some(rest) = trimmed.strip_prefix("<think>") {
                        full_text.push_str(rest);
                    } else {
                        full_text.push_str(&text);
                    }
                } else {
                    full_text.push_str(&text);
                }
            }
            GenerateEvent::ToolCall { id, name, arguments } => {
                if native.is_some()||!allow_tools||direct_tcs.len()>=32{return backend_error(crate::BackendError::new(502,"unexpected/too many tool calls"));}
                direct_tcs.push(json!({
                    "id": id,
                    "type": "function",
                    "function": { "name": name, "arguments": arguments }
                }));
            }
            GenerateEvent::Done { metrics } => {
                done_metrics = Some(metrics);owned_request.cancel_on_drop=false;
                break;
            }
            GenerateEvent::Error { message } => {
                owned_request.cancel_on_drop=false;
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({ "error": message })),
                )
                    .into_response();
            }
        }
    }

    let t_end = Instant::now();
    let total_ms = t_end.duration_since(t_arrive).as_secs_f64() * 1000.0;
    let ttft_model_ms = t_first_tok.map(|t| t.duration_since(t_arrive).as_secs_f64() * 1000.0);
    let first_32_ms = t_first32.map(|t| t.duration_since(t_arrive).as_secs_f64() * 1000.0);

    let Some(dm)=done_metrics else {return (StatusCode::BAD_GATEWAY,Json(json!({"error":"backend stream ended without terminal record"}))).into_response();};
    let final_prompt_n = if dm.prompt_n > 0 { dm.prompt_n } else { actual_prompt_n };
    let comp_n = if dm.gen_n > 0 { dm.gen_n } else { emitted_ids.len() };
    let mut timings = make_timings(
        &dm,
        final_prompt_n,
        comp_n,
        &rid,
        &active_mode,
        false,
        total_ms,
        ttft_model_ms,
        None,
        first_32_ms,
        max_itl_ms,
    );

    if !stop_seqs.is_empty() {
        if let Some(hit) = find_earliest_stop(&full_text, &stop_seqs) {
            full_text.truncate(hit);
        }
    }
    let (reasoning_text,visible_text)=if let Some(n)=native.as_ref(){
        let Some(text)=native_json_text else{return backend_error(crate::BackendError::new(502,"worker did not return a native token-constrained JSON terminal receipt"));};
        if dm.gen_n==0||dm.spec_mode!="jgen_native_serial"{return backend_error(crate::BackendError::new(502,"native JSON terminal metrics lack JGEN evidence"));}
        if let Err(e)=n.grammar.validate_output(&text){return backend_error(crate::BackendError::new(502,format!("native JSON terminal schema check failed: {e}")));}
        (String::new(),text)
    }else if allow_tools{split_tool_reasoning(&full_text)}else{split_think_content(&full_text)};
    let mut msg_out = json!({
        "role": "assistant",
        "content": visible_text,
    });
    if !reasoning_text.is_empty() {
        msg_out["reasoning_content"] = json!(reasoning_text);
    }

    let mut finish_out = timings
        .get("finish_reason")
        .and_then(Value::as_str)
        .unwrap_or("stop")
        .to_string();

    if let Some(n)=native.as_ref(){
        if let Some(name)=&n.forced_tool {
            let call=json!({"function":{"name":name,"arguments":visible_text}});
            let tc=match contract.sanitize_call(&call,&[]){Ok(v)=>v,Err(e)=>return backend_error(e)};
            msg_out["content"]=Value::Null;msg_out["tool_calls"]=json!([tc]);finish_out="tool_calls".into();timings["finish_reason"]=json!(finish_out);
        }
        timings["constraint_mode"]=json!("native_token_mask");
    }else if allow_tools {
        let (cleaned,mut calls)=match strict_prompt_extract(&visible_text){Ok(v)=>v,Err(e)=>return backend_error(e)};
        calls.extend(direct_tcs);let mut validated=Vec::new();
        for c in &calls{match contract.sanitize_call(c,&validated){Ok(v)=>validated.push(v),Err(e)=>return backend_error(e)}}
        if let Err(e)=contract.require_output(&validated){return backend_error(e)}
        if !validated.is_empty(){msg_out["content"]=if cleaned.is_empty(){Value::Null}else{json!(cleaned)};msg_out["tool_calls"]=json!(validated);finish_out="tool_calls".into();timings["finish_reason"]=json!(finish_out);}
        timings["constraint_mode"]=json!("prompt_tool_adapter");
    }

    if let Some(p) = prediction.as_ref() {
        timings["prediction"] = p.to_metadata();
    }
    if visible_text.is_empty() && reasoning_text.is_empty() && msg_out.get("tool_calls").is_none() {
        timings["empty_response_warning"] = json!(format!(
            "模型返回空响应 (finish_reason={finish_out}, gen_n={comp_n}); 请检查上下文长度或停止序列"
        ));
    }
    let mut non_stream_guard = ThreeStageThinkingGuard::new(think_guard_cfg, false);
    non_stream_guard.transition_stop(StopState::from_finish_reason(
        timings
            .get("finish_reason")
            .and_then(Value::as_str)
            .unwrap_or("stop"),
    ));
    if let Some(obj) = timings.as_object_mut() {
        obj.insert("think_guard_short_budget_auto_off".into(), json!(short_budget_auto_off));
        if let Some(meta) = non_stream_guard.timings_metadata().as_object() {
            for (k, v) in meta {
                obj.insert(k.clone(), v.clone());
            }
        }
    }

    state
        .backend
        .record_timings(&timings, &active_mode, &model_name, &sampling);

    let reused_n = timings
        .get("reused_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;
    let oai_payload = json!({
        "id": rid,
        "object": "chat.completion",
        "created": created,
        "model": model_name,
        "choices": [{
            "index": 0,
            "message": msg_out,
            "finish_reason": finish_out,
        }],
        "usage": build_usage_dict(final_prompt_n, comp_n, reused_n),
        "timings": timings,
        "vision": handle.vision_meta,
        "token_ids": emitted_ids,
    });

    match proto {
        ApiProtocol::Anthropic => Json(openai_to_anthropic_response(&oai_payload, &req_model_echo)).into_response(),
        ApiProtocol::Responses => Json(openai_to_responses_response(&oai_payload, &req_model_echo)).into_response(),
        ApiProtocol::OpenAiChat => Json(oai_payload).into_response(),
    }
}

async fn send_sse_data(tx: &mpsc::Sender<Event>, val: &Value) -> bool {
    let s = serde_json::to_string(val).unwrap_or_else(|_| "{}".to_string());
    tx.send(Event::default().data(s)).await.is_ok()
}

async fn send_sse_named(tx: &mpsc::Sender<Event>, name: &str, val: &Value) -> bool {
    let s = serde_json::to_string(val).unwrap_or_else(|_| "{}".to_string());
    tx.send(Event::default().event(name).data(s)).await.is_ok()
}

// Error is a real terminal failure, NOT a normal resource completion. No
// `[DONE]`, message_stop, response.completed or synthetic finish reason.
async fn native_stream_error(tx:&mpsc::Sender<Event>,proto:ApiProtocol,message:&str){
    match proto {
        ApiProtocol::OpenAiChat=>{let _=send_sse_data(tx,&json!({"error":{"type":"backend_error","code":"native_grammar_failed","message":message}})).await;}
        ApiProtocol::Anthropic=>{let _=send_sse_named(tx,"error",&json!({"type":"error","error":{"type":"api_error","message":message}})).await;}
        ApiProtocol::Responses=>{let _=send_sse_named(tx,"error",&json!({"type":"error","code":"native_grammar_failed","message":message})).await;}
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_sse_stream(
    tx: mpsc::Sender<Event>,
    mut rx: mpsc::Receiver<GenerateEvent>,
    proto: ApiProtocol,
    rid: String,
    created: u64,
    model_name: String,
    req_model_echo: String,
    active_mode: String,
    est_prompt_n: usize,
    stop_seqs: Vec<String>,
    contract:ToolContract,
    native:Option<NativeRequest>,
    budget:usize,
    t_arrive: Instant,
    sampling: Value,
    prediction: Option<PredictionSpec>,
    guard_cfg: ThinkGuardConfig,
    backend: std::sync::Arc<dyn crate::backend::CoreBackend>,
    is_lan:bool,
    cancel_on_drop: &mut bool,
) {
    let mut actual_prompt_n = est_prompt_n;
    let mut reused_live = 0usize;
    let mut t_first_tok: Option<Instant> = None;
    let mut t_first_vis: Option<Instant> = None;
    let mut t_first32: Option<Instant> = None;
    let mut t_prev_tok: Option<Instant> = None;
    let mut max_itl_ms = 0.0_f64;
    let mut tok_times: VecDeque<Instant> = VecDeque::with_capacity(40);
    let mut emitted_count = 0usize;
    let mut full_text = String::new();
    let allow_tools=contract.allowed();
    let buffer_all_for_tools = allow_tools && contract.requires_tool();
    let intercept_tools_live = allow_tools && !buffer_all_for_tools;
    let mut tool_text=String::new();let mut pending_tool_calls=Vec::new();
    let mut emitted_tool_calls:Vec<Value>=Vec::new();
    let mut live_emitted_tool_count: usize = 0;
    let mut live_xml_tools = (intercept_tools_live
        && matches!(
            proto,
            ApiProtocol::Anthropic | ApiProtocol::OpenAiChat | ApiProtocol::Responses
        ))
        .then(crate::gateway_contract::LiveXmlToolStreamer::new);
    let mut tool_line_buf = String::new();
    let mut tool_at_line_start = true;
    let mut tool_pending_nl = false;
    let mut tool_fence: Option<(u8, usize)> = None;
    let mut tool_html: Option<&'static str> = None;
    let mut tool_inline: Option<usize> = None;
    let mut tool_line_indented = false;
    let mut tool_block_inline_start = false;
    let mut tool_leading_think_started = false;
    let mut tool_leading_think_done = false;
    let mut in_tool_block = false;
    let mut splitter = ThinkStreamSplitter::new();
    let mut think_guard = ThreeStageThinkingGuard::new(guard_cfg, false);
    let mut zero_leak_guard = if native.is_some() {
        Some(ZeroLeakJsonGuard::new())
    } else {
        None
    };
    let mut done_metrics: Option<DoneMetrics> = None;
    let mut native_text=String::new();let mut native_seen=0u64;let mut native_verified=false;
    let mut last_stats_emit = t_arrive;
    let mut in_think_vis = false;
    let mut think_vis_buf = String::new();

    let anth_msg_id = format!("msg_{}", short_hex(16));
    let mut anth_block_idx: i32 = -1;
    let mut anth_block_type: Option<&'static str> = None;

    let resp_id = format!("resp_{}", short_hex(16));
    let resp_item_id = format!("msg_{}", &resp_id[5..]);
    let mut resp_text_buf = String::new();
    let mut resp_reasoning_buf = String::new();
    // Pre-formatted OpenAI SSE JSON prefix avoids rebuilding serde_json::Value DOM every token.
    let oai_chunk_prefix = format!(
        "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{",
        serde_json::to_string(&rid).unwrap_or_else(|_| "\"\"".to_string()),
        serde_json::to_string(&model_name).unwrap_or_else(|_| "\"\"".to_string()),
    );
    let mut sse_scratch = String::with_capacity(oai_chunk_prefix.len() + 256);

    // Opening protocol events
    match proto {
        ApiProtocol::Anthropic => {
            let ok = send_sse_named(
                &tx,
                "message_start",
                &json!({
                    "type": "message_start",
                    "message": {
                        "id": anth_msg_id,
                        "type": "message",
                        "role": "assistant",
                        "model": req_model_echo,
                        "content": [],
                        "stop_reason": Value::Null,
                        "stop_sequence": Value::Null,
                        "usage": {
                            "input_tokens": actual_prompt_n,
                            "output_tokens": 0,
                            "cache_read_input_tokens": 0,
                        }
                    }
                }),
            )
            .await;
            if !ok {
                let _ = backend.cancel_request(&rid);
                return;
            }
        }
        ApiProtocol::Responses => {
            let ok = send_sse_named(
                &tx,
                "response.created",
                &json!({
                    "type": "response.created",
                    "response": {
                        "id": resp_id,
                        "object": "response",
                        "status": "in_progress",
                        "model": req_model_echo,
                        "output": [],
                    }
                }),
            )
            .await;
            if !ok {
                let _ = backend.cancel_request(&rid);
                return;
            }
        }
        ApiProtocol::OpenAiChat => {
            if native.is_some()&&!send_sse_data(&tx,&json!({"id":rid,"object":"chat.completion.chunk","created":created,"model":model_name,"choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":Value::Null}]})).await{let _=backend.cancel_request(&rid);return;}
        }
    }
    if native.is_some() && proto==ApiProtocol::Responses {
        if !send_sse_named(&tx,"response.output_item.added",&json!({"type":"response.output_item.added","output_index":0,"item":{"id":resp_item_id,"type":"message","status":"in_progress","role":"assistant","content":[]}})).await ||
            !send_sse_named(&tx,"response.content_part.added",&json!({"type":"response.content_part.added","item_id":resp_item_id,"output_index":0,"content_index":0,"part":{"type":"output_text","text":"","annotations":[]}})).await {let _=backend.cancel_request(&rid);return;}
    }

    // Helper closure to emit a reasoning/content delta across all 3 protocols.
    macro_rules! emit_delta {
        ($channel:expr, $txt:expr, $live_meta:expr) => {{
            let ch_kind: &'static str = $channel;
            let ch_txt: &str = $txt;
            if !ch_txt.is_empty() {
                match proto {
                    ApiProtocol::Anthropic => {
                        let btype = if ch_kind == "reasoning" { "thinking" } else { "text" };
                        if anth_block_type != Some(btype) {
                            if anth_block_type.is_some() {
                                if !send_sse_named(
                                    &tx,
                                    "content_block_stop",
                                    &json!({ "type": "content_block_stop", "index": anth_block_idx }),
                                )
                                .await
                                {
                                    let _ = backend.cancel_request(&rid);
                                    return;
                                }
                            }
                            anth_block_idx += 1;
                            anth_block_type = Some(btype);
                            let blk = if btype == "thinking" {
                                json!({ "type": "thinking", "thinking": "" })
                            } else {
                                json!({ "type": "text", "text": "" })
                            };
                            if !send_sse_named(
                                &tx,
                                "content_block_start",
                                &json!({
                                    "type": "content_block_start",
                                    "index": anth_block_idx,
                                    "content_block": blk,
                                }),
                            )
                            .await
                            {
                                let _ = backend.cancel_request(&rid);
                                return;
                            }
                        }
                        let delta = if btype == "thinking" {
                            json!({ "type": "thinking_delta", "thinking": ch_txt })
                        } else {
                            json!({ "type": "text_delta", "text": ch_txt })
                        };
                        if !send_sse_named(
                            &tx,
                            "content_block_delta",
                            &json!({
                                "type": "content_block_delta",
                                "index": anth_block_idx,
                                "delta": delta,
                            }),
                        )
                        .await
                        {
                            let _ = backend.cancel_request(&rid);
                            return;
                        }
                    }
                    ApiProtocol::Responses => {
                        if ch_kind == "reasoning" {
                            resp_reasoning_buf.push_str(ch_txt);
                            if !send_sse_named(
                                &tx,
                                "response.reasoning_summary_text.delta",
                                &json!({
                                    "type": "response.reasoning_summary_text.delta",
                                    "item_id": format!("rs_{}", &resp_id[5..]),
                                    "output_index": 0,
                                    "summary_index": 0,
                                    "delta": ch_txt,
                                }),
                            )
                            .await
                            {
                                let _ = backend.cancel_request(&rid);
                                return;
                            }
                        } else {
                            resp_text_buf.push_str(ch_txt);
                            if !send_sse_named(
                                &tx,
                                "response.output_text.delta",
                                &json!({
                                    "type": "response.output_text.delta",
                                    "item_id": resp_item_id,
                                    "output_index": 0,
                                    "content_index": 0,
                                    "delta": ch_txt,
                                }),
                            )
                            .await
                            {
                                let _ = backend.cancel_request(&rid);
                                return;
                            }
                        }
                    }
                    ApiProtocol::OpenAiChat => {
                        let d_key = if ch_kind == "reasoning" {
                            "\"reasoning_content\":"
                        } else {
                            "\"content\":"
                        };
                        sse_scratch.clear();
                        sse_scratch.push_str(&oai_chunk_prefix);
                        sse_scratch.push_str(d_key);
                        if let Ok(esc) = serde_json::to_string(ch_txt) {
                            sse_scratch.push_str(&esc);
                        } else {
                            sse_scratch.push_str("\"\"");
                        }
                        sse_scratch.push_str("},\"finish_reason\":null}]");
                        let lm_opt: Option<Value> = $live_meta;
                        if let Some(lm) = lm_opt {
                            sse_scratch.push_str(",\"live\":");
                            if let Ok(ls) = serde_json::to_string(&lm) {
                                sse_scratch.push_str(&ls);
                            } else {
                                sse_scratch.push_str("null");
                            }
                        }
                        sse_scratch.push('}');
                        if tx.send(Event::default().data(sse_scratch.as_str())).await.is_err() {
                            let _ = backend.cancel_request(&rid);
                            return;
                        }
                    }
                }
            }
        }};
    }

    macro_rules! emit_live_tool_events {
        ($evs:expr) => {{
            for tev in $evs {
                match tev {
                    crate::gateway_contract::LiveToolEvent::Start { index, id, name } => {
                        match proto {
                            ApiProtocol::Anthropic => {
                                if anth_block_type.is_some() {
                                    if !send_sse_named(
                                        &tx,
                                        "content_block_stop",
                                        &json!({ "type": "content_block_stop", "index": anth_block_idx }),
                                    )
                                    .await
                                    {
                                        let _ = backend.cancel_request(&rid);
                                        return;
                                    }
                                }
                                anth_block_idx += 1;
                                anth_block_type = Some("tool_use");
                                if !send_sse_named(
                                    &tx,
                                    "content_block_start",
                                    &json!({
                                        "type": "content_block_start",
                                        "index": anth_block_idx,
                                        "content_block": {
                                            "type": "tool_use",
                                            "id": id,
                                            "name": name,
                                            "input": {},
                                        }
                                    }),
                                )
                                .await
                                {
                                    let _ = backend.cancel_request(&rid);
                                    return;
                                }
                            }
                            ApiProtocol::OpenAiChat => {
                                let chunk = json!({
                                    "id": rid,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_name,
                                    "choices": [{
                                        "index": 0,
                                        "delta": {
                                            "tool_calls": [{
                                                "index": index,
                                                "id": id,
                                                "type": "function",
                                                "function": { "name": name, "arguments": "" }
                                            }]
                                        },
                                        "finish_reason": Value::Null,
                                    }]
                                });
                                if !send_sse_data(&tx, &chunk).await {
                                    let _ = backend.cancel_request(&rid);
                                    return;
                                }
                            }
                            ApiProtocol::Responses => {
                                let reasoning_offset = usize::from(!resp_reasoning_buf.is_empty());
                                let out_idx = 1 + reasoning_offset + index;
                                if !send_sse_named(
                                    &tx,
                                    "response.output_item.added",
                                    &json!({
                                        "type": "response.output_item.added",
                                        "output_index": out_idx,
                                        "item": {
                                            "id": format!("fc_{}", id),
                                            "type": "function_call",
                                            "call_id": id,
                                            "name": name,
                                            "arguments": "",
                                            "status": "in_progress"
                                        }
                                    }),
                                )
                                .await
                                {
                                    let _ = backend.cancel_request(&rid);
                                    return;
                                }
                            }
                        }
                    }
                    crate::gateway_contract::LiveToolEvent::ArgsDelta { index, partial_json } => {
                        if partial_json.is_empty() {
                            continue;
                        }
                        match proto {
                            ApiProtocol::Anthropic => {
                                if !send_sse_named(
                                    &tx,
                                    "content_block_delta",
                                    &json!({
                                        "type": "content_block_delta",
                                        "index": anth_block_idx,
                                        "delta": {
                                            "type": "input_json_delta",
                                            "partial_json": partial_json,
                                        }
                                    }),
                                )
                                .await
                                {
                                    let _ = backend.cancel_request(&rid);
                                    return;
                                }
                            }
                            ApiProtocol::OpenAiChat => {
                                let chunk = json!({
                                    "id": rid,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_name,
                                    "choices": [{
                                        "index": 0,
                                        "delta": {
                                            "tool_calls": [{
                                                "index": index,
                                                "function": { "arguments": partial_json }
                                            }]
                                        },
                                        "finish_reason": Value::Null,
                                    }]
                                });
                                if !send_sse_data(&tx, &chunk).await {
                                    let _ = backend.cancel_request(&rid);
                                    return;
                                }
                            }
                            ApiProtocol::Responses => {
                                let reasoning_offset = usize::from(!resp_reasoning_buf.is_empty());
                                let out_idx = 1 + reasoning_offset + index;
                                if !send_sse_named(
                                    &tx,
                                    "response.function_call_arguments.delta",
                                    &json!({
                                        "type": "response.function_call_arguments.delta",
                                        "output_index": out_idx,
                                        "delta": partial_json,
                                    }),
                                )
                                .await
                                {
                                    let _ = backend.cancel_request(&rid);
                                    return;
                                }
                            }
                        }
                    }
                    crate::gateway_contract::LiveToolEvent::End { call_obj, .. } => {
                        if proto == ApiProtocol::Anthropic && anth_block_type == Some("tool_use") {
                            if !send_sse_named(
                                &tx,
                                "content_block_stop",
                                &json!({ "type": "content_block_stop", "index": anth_block_idx }),
                            )
                            .await
                            {
                                let _ = backend.cancel_request(&rid);
                                return;
                            }
                            anth_block_type = None;
                        } else if proto == ApiProtocol::Responses {
                            let call_id = call_obj.get("id").and_then(Value::as_str).unwrap_or("");
                            let name = call_obj
                                .get("function")
                                .and_then(|f| f.get("name"))
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            let args = call_obj
                                .get("function")
                                .and_then(|f| f.get("arguments"))
                                .and_then(Value::as_str)
                                .unwrap_or("{}");
                            let reasoning_offset = usize::from(!resp_reasoning_buf.is_empty());
                            let out_idx = 1 + reasoning_offset + live_emitted_tool_count;
                            if !send_sse_named(
                                &tx,
                                "response.output_item.done",
                                &json!({
                                    "type": "response.output_item.done",
                                    "output_index": out_idx,
                                    "item": {
                                        "id": format!("fc_{}", call_id),
                                        "type": "function_call",
                                        "call_id": call_id,
                                        "name": name,
                                        "arguments": args,
                                        "status": "completed"
                                    }
                                }),
                            )
                            .await
                            {
                                let _ = backend.cancel_request(&rid);
                                return;
                            }
                        }
                        emitted_tool_calls.push(call_obj);
                        live_emitted_tool_count += 1;
                    }
                }
            }
        }};
    }

    macro_rules! emit_tool_call {
        ($tc_obj:expr) => {{
            let tc_val: Value = $tc_obj;
            let idx = emitted_tool_calls.len();
            let mut tc_delta = tc_val.clone();
            tc_delta["index"] = json!(idx);
            emitted_tool_calls.push(tc_val.clone());
            match proto {
                ApiProtocol::OpenAiChat => {
                    let chunk = json!({
                        "id": rid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{
                            "index": 0,
                            "delta": { "tool_calls": [tc_delta] },
                            "finish_reason": Value::Null,
                        }]
                    });
                    if !send_sse_data(&tx, &chunk).await {
                        let _ = backend.cancel_request(&rid);
                        return;
                    }
                }
                ApiProtocol::Responses => {
                    let call_id = tc_val.get("id").and_then(Value::as_str).unwrap_or("");
                    let name = tc_val
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    let args = tc_val
                        .get("function")
                        .and_then(|f| f.get("arguments"))
                        .and_then(Value::as_str)
                        .unwrap_or("{}");
                    let reasoning_offset = usize::from(!resp_reasoning_buf.is_empty());
                    let out_idx = 1 + reasoning_offset + idx;
                    let item_id = format!("fc_{}", call_id);
                    let added_ok = send_sse_named(
                        &tx,
                        "response.output_item.added",
                        &json!({
                            "type": "response.output_item.added",
                            "output_index": out_idx,
                            "item": {
                                "id": item_id,
                                "type": "function_call",
                                "call_id": call_id,
                                "name": name,
                                "arguments": "",
                                "status": "in_progress"
                            }
                        }),
                    )
                    .await;
                    if !added_ok {
                        let _ = backend.cancel_request(&rid);
                        return;
                    }
                    let delta_ok = send_sse_named(
                        &tx,
                        "response.function_call_arguments.delta",
                        &json!({
                            "type": "response.function_call_arguments.delta",
                            "item_id": item_id,
                            "output_index": out_idx,
                            "delta": args,
                        }),
                    )
                    .await;
                    if !delta_ok {
                        let _ = backend.cancel_request(&rid);
                        return;
                    }
                    let done_ok = send_sse_named(
                        &tx,
                        "response.output_item.done",
                        &json!({
                            "type": "response.output_item.done",
                            "output_index": out_idx,
                            "item": {
                                "id": item_id,
                                "type": "function_call",
                                "call_id": call_id,
                                "name": name,
                                "arguments": args,
                                "status": "completed"
                            }
                        }),
                    )
                    .await;
                    if !done_ok {
                        let _ = backend.cancel_request(&rid);
                        return;
                    }
                }
                ApiProtocol::Anthropic => {
                    // Emitted as tool_use content blocks during finalization.
                }
            }
        }};
    }

    loop {
        let ev=tokio::select!{
            _=tx.closed()=>{let _=backend.cancel_request(&rid);return;},
            v=rx.recv()=>match v{Some(v)=>v,None=>break}
        };
        match ev {
            GenerateEvent::PromptTokens { prompt_tokens } => {
                actual_prompt_n = prompt_tokens;
            }
            GenerateEvent::Resume { reused, prompt_tokens } => {
                reused_live = reused;
                if prompt_tokens > 0 {
                    actual_prompt_n = prompt_tokens;
                }
                let kv_pct = if actual_prompt_n > 0 {
                    ((reused_live as f64 * 1000.0) / actual_prompt_n as f64).round() / 10.0
                } else {
                    0.0
                };
                if proto == ApiProtocol::OpenAiChat {
                    let prog = json!({
                        "id": rid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{ "index": 0, "delta": {}, "finish_reason": Value::Null }],
                        "progress": {
                            "phase": "resume",
                            "prompt_tokens": actual_prompt_n,
                            "reused": reused_live,
                            "kv_hit_pct": kv_pct,
                        }
                    });
                    if !send_sse_data(&tx, &prog).await {
                        let _ = backend.cancel_request(&rid);
                        return;
                    }
                }
            }
            GenerateEvent::Prefill { read, total, ms, tok_s } => {
                if total > 0 {
                    actual_prompt_n = actual_prompt_n.max(total);
                }
                if proto == ApiProtocol::OpenAiChat {
                    let prog = json!({
                        "id": rid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{ "index": 0, "delta": {}, "finish_reason": Value::Null }],
                        "progress": {
                            "phase": "prefill",
                            "read": read,
                            "total": total,
                            "ms": ms,
                            "tok_s": tok_s,
                            "reused": reused_live,
                            "prompt_tokens": actual_prompt_n,
                        }
                    });
                    if !send_sse_data(&tx, &prog).await {
                        let _ = backend.cancel_request(&rid);
                        return;
                    }
                }
            }
            GenerateEvent::NativeJsonChunk{text,tokens_seen}=>{
                if native.is_none()||native_verified||text.is_empty()||tokens_seen<=native_seen||tokens_seen>budget as u64||text.len()>MAX_BUFFERED_OUTPUT.saturating_sub(native_text.len()){
                    let _=backend.cancel_request(&rid);native_stream_error(&tx,proto,"invalid or unexpected provisional native JSON delta").await;return;
                }
                if let Some(g) = zero_leak_guard.as_mut() {
                    if let Err(reason) = g.push(&text) {
                        let _ = backend.cancel_request(&rid);
                        think_guard.transition_stop(StopState::Error);
                        native_stream_error(&tx, proto, reason).await;
                        return;
                    }
                }
                native_text.push_str(&text);native_seen=tokens_seen;
                if t_first_vis.is_none(){t_first_vis=Some(Instant::now());}
                // Raw JSON strings may literally contain `<think>`, XML tool
                // tags, etc. Never pass native grammar deltas through the
                // ordinary prompt/think parser or stop-marker heuristics.
                emit_delta!("content",&text,None::<Value>);
            }
            GenerateEvent::NativeJson{text}=>{
                let Some(n)=native.as_ref() else{let _=backend.cancel_request(&rid);native_stream_error(&tx,proto,"unexpected native JSON terminal").await;return;};
                if native_verified||native_seen==0||text!=native_text||n.grammar.validate_output(&text).is_err(){let _=backend.cancel_request(&rid);native_stream_error(&tx,proto,"native JSON terminal mismatch or schema failure; partial output invalid").await;return;}
                native_verified=true; // final receipt is not emitted twice
            }
            GenerateEvent::ToolCall{id,name,arguments}=>{
                if native.is_some(){let _=backend.cancel_request(&rid);native_stream_error(&tx,proto,"unexpected tool event in native JSON stream").await;return;}
                if !allow_tools||pending_tool_calls.len()>=32 {let _=backend.cancel_request(&rid);let _=send_sse_data(&tx,&json!({"error":"unexpected/too many tool calls"})).await;return;}
                pending_tool_calls.push(json!({"id":id,"type":"function","function":{"name":name,"arguments":arguments}}));
            }
            GenerateEvent::Token { token_id, text } => {
                if native.is_some(){let _=backend.cancel_request(&rid);native_stream_error(&tx,proto,"ordinary text cannot substitute for native token constrained stream").await;return;}
                // Pre-opened `<think>` signal from core_adapter when the prompt template already
                // ended with `<think>`: enter think mode without skewing emitted_count or ttft_ms.
                if token_id.is_none() && text == "<think>" && emitted_count == 0 {
                    splitter.open_think();
                    tool_leading_think_started = true;
                    in_think_vis = true;
                    if buffer_all_for_tools {
                        tool_text.push_str("<think>");
                    }
                    continue;
                }
                let now = Instant::now();
                if t_first_tok.is_none() {
                    t_first_tok = Some(now);
                }
                if let Some(prev) = t_prev_tok {
                    let dt_ms = now.duration_since(prev).as_secs_f64() * 1000.0;
                    if dt_ms > max_itl_ms {
                        max_itl_ms = dt_ms;
                    }
                }
                t_prev_tok = Some(now);
                emitted_count += 1;
                if tok_times.len() == 40 {
                    tok_times.pop_front();
                }
                tok_times.push_back(now);
                if emitted_count == 32 && t_first32.is_none() {
                    t_first32 = Some(now);
                }

                if buffer_all_for_tools {
                    if text.len()>MAX_BUFFERED_OUTPUT.saturating_sub(tool_text.len()){let _=backend.cancel_request(&rid);let _=send_sse_data(&tx,&json!({"error":"tool result buffer limit"})).await;return;}
                    if tool_text == "<think>" {
                        let trimmed = text.trim_start();
                        if let Some(rest) = trimmed.strip_prefix("<think>") {
                            tool_text.push_str(rest);
                        } else {
                            tool_text.push_str(&text);
                        }
                    } else {
                        tool_text.push_str(&text);
                    }
                    continue;
                }
                if intercept_tools_live && in_tool_block {
                    if text.len()>MAX_BUFFERED_OUTPUT.saturating_sub(tool_text.len()){let _=backend.cancel_request(&rid);let _=send_sse_data(&tx,&json!({"error":"tool result buffer limit"})).await;return;}
                    tool_text.push_str(&text);continue;
                }
                // Keep only the suffix that could be the start of a stop marker. Never emit a
                // partial marker in one SSE frame and try to retract it in a later frame.
                let text=if stop_seqs.is_empty(){text}else{
                    full_text.push_str(&text);
                    if let Some(hit)=find_earliest_stop(&full_text,&stop_seqs){
                        for (ck,ct) in splitter.feed(&full_text[..hit]){emit_delta!(ck,&ct,None);}
                        full_text.clear();
                        let _=backend.cancel_request(&rid);
                        *cancel_on_drop = false;
                        think_guard.transition_stop(StopState::UserStop);
                        // This is an observed client stop, not a fabricated backend terminal event.
                        done_metrics=Some(DoneMetrics{prompt_n:actual_prompt_n,gen_n:emitted_count,reused:reused_live,finish_reason:"stop".into(),..Default::default()});
                        break;
                    }
                    let hold=stop_seqs.iter().flat_map(|stop|stop.char_indices().map(|(i,_)|&stop[..i])).filter(|prefix|full_text.ends_with(prefix)).map(str::len).max().unwrap_or(0);
                    let end=full_text.len()-hold;
                    let pending=full_text.split_off(end);
                    std::mem::replace(&mut full_text,pending)
                };
                if t_first_vis.is_none() && !text.is_empty() {
                    think_vis_buf.push_str(&text);
                    if think_vis_buf.contains("<think>") && !think_vis_buf.contains("</think>") {
                        in_think_vis = true;
                    } else if let Some((_, after)) = think_vis_buf.split_once("</think>") {
                        in_think_vis = false;
                        if !after.trim().is_empty() {
                            t_first_vis = Some(now);
                        }
                    } else if !in_think_vis && !text.trim().is_empty() {
                        t_first_vis = Some(now);
                    }
                }

                let live_meta = if emitted_count == 1
                    || now.duration_since(last_stats_emit).as_secs_f64() >= 0.18
                {
                    last_stats_emit = now;
                    let dec_s = now
                        .duration_since(t_first_tok.unwrap_or(now))
                        .as_secs_f64()
                        .max(1e-6);
                    let avg_tg = if emitted_count > 1 {
                        (emitted_count - 1) as f64 / dec_s
                    } else {
                        0.0
                    };
                    let win_tg = if tok_times.len() >= 6 {
                        let span = tok_times
                            .back()
                            .unwrap()
                            .duration_since(*tok_times.front().unwrap())
                            .as_secs_f64()
                            .max(1e-6);
                        (tok_times.len() - 1) as f64 / span
                    } else {
                        avg_tg
                    };
                    let ttft_ms = t_first_tok
                        .map(|t| t.duration_since(t_arrive).as_secs_f64() * 1000.0)
                        .unwrap_or(0.0);
                    Some(json!({
                        "emitted": emitted_count,
                        "avg_tg": (avg_tg * 10.0).round() / 10.0,
                        "win_tg": (win_tg * 10.0).round() / 10.0,
                        "ttft_ms": ttft_ms.round(),
                        "prompt_tokens": actual_prompt_n,
                        "reused": reused_live,
                    }))
                } else {
                    None
                };

                // Run ThinkStreamSplitter FIRST on leading `<think>...</think>`, then apply
                // the zero-leak live `<tool_call>` interceptor ONLY on the `"content"` channel
                // so `</think><tool_call>` (with or without newline) is always intercepted cleanly.
                if intercept_tools_live && !tool_leading_think_done && !tool_leading_think_started {
                    let trimmed = text.trim_start();
                    if !trimmed.is_empty() {
                        if trimmed.starts_with("<think>") || "<think>".starts_with(trimmed) {
                            tool_leading_think_started = true;
                        } else {
                            tool_leading_think_done = true;
                        }
                    }
                }
                let raw_evs: Vec<(&'static str, String)> = if intercept_tools_live && tool_leading_think_done {
                    if text.is_empty() { Vec::new() } else { vec![("content", text.clone())] }
                } else {
                    splitter.feed(&text)
                };
                let mut live_tool_events: Vec<crate::gateway_contract::LiveToolEvent> = Vec::new();
                let split_evs: Vec<(&'static str, String)> = if intercept_tools_live {
                    let update_html_tag = |s: &str, html: &mut Option<&'static str>| {
                        let low = s.to_ascii_lowercase();
                        let mut rest = low.as_str();
                        loop {
                            if let Some(close) = *html {
                                let Some(i) = rest.find(close) else { return; };
                                *html = None;
                                rest = &rest[i + close.len()..];
                                continue;
                            }
                            let open = [
                                ("<!--", "-->"), ("<pre", "</pre>"), ("<code", "</code>"),
                                ("<script", "</script>"), ("<style", "</style>"),
                                ("<textarea", "</textarea>"), ("<xmp", "</xmp>"),
                            ]
                            .into_iter()
                            .filter_map(|(o, c)| {
                                rest.match_indices(o)
                                    .find(|(i, _)| {
                                        o == "<!--"
                                            || rest[i + o.len()..]
                                                .bytes()
                                                .next()
                                                .is_none_or(|b| matches!(b, b'>' | b'/' | b' ' | b'\t' | b'\r' | b'\n'))
                                    })
                                    .map(|(i, _)| (i, o.len(), c))
                            })
                            .min_by_key(|x| x.0);
                            let Some((i, n, close)) = open else { return; };
                            *html = Some(close);
                            rest = &rest[i + n..];
                        }
                    };
                    let mut out_evs: Vec<(&'static str, String)> = Vec::new();
                    for (ck, ct) in raw_evs {
                        if ck == "reasoning" {
                            if !ct.is_empty() {
                                out_evs.push(("reasoning", ct));
                            }
                            continue;
                        }
                        if ct.is_empty() {
                            continue;
                        }
                        // Once non-empty content begins, leading `<think>` phase is over;
                        // any later literal `<think>` inside fenced code stays literal content.
                        if !tool_leading_think_done && !ct.trim().is_empty() {
                            tool_leading_think_done = true;
                        }
                        if in_tool_block {
                            if ct.len() > MAX_BUFFERED_OUTPUT.saturating_sub(tool_text.len()) {
                                let _ = backend.cancel_request(&rid);
                                let _ = send_sse_data(&tx, &json!({"error":"tool result buffer limit"})).await;
                                return;
                            }
                            tool_text.push_str(&ct);
                            if let Some(st) = live_xml_tools.as_mut() {
                                live_tool_events.extend(st.feed(&ct, &contract));
                            }
                            continue;
                        }
                        tool_line_buf.push_str(&ct);
                        let mut out_vis = String::new();
                        loop {
                            if tool_line_buf.is_empty() {
                                break;
                            }
                            if !tool_at_line_start {
                                if tool_fence.is_some() || tool_line_indented || tool_html.is_some() {
                                    if let Some(nl) = tool_line_buf.find('\n') {
                                        let seg = &tool_line_buf[..nl];
                                        if tool_fence.is_none() {
                                            update_html_tag(seg, &mut tool_html);
                                        }
                                        out_vis.push_str(seg);
                                        tool_line_buf.drain(..=nl);
                                        tool_pending_nl = true;
                                        tool_at_line_start = true;
                                        tool_line_indented = false;
                                        continue;
                                    } else {
                                        if tool_fence.is_none() && tool_html.is_none() && tool_line_buf.ends_with('<') {
                                            break;
                                        }
                                        if tool_fence.is_none() {
                                            update_html_tag(&tool_line_buf, &mut tool_html);
                                        }
                                        out_vis.push_str(&tool_line_buf);
                                        tool_line_buf.clear();
                                        break;
                                    }
                                }
                                // Outside fenced/indented code and literal HTML: scan inline for
                                // backtick spans, HTML literal openers, and unescaped `<tool_call>`.
                                const TAG: &str = "<tool_call>";
                                const HTML_OPENS: [(&str, &str); 7] = [
                                    ("<!--", "-->"), ("<pre", "</pre>"), ("<code", "</code>"),
                                    ("<script", "</script>"), ("<style", "</style>"),
                                    ("<textarea", "</textarea>"), ("<xmp", "</xmp>"),
                                ];
                                let bytes = tool_line_buf.as_bytes();
                                let mut i = 0usize;
                                let mut action = 0u8; // 0=flush_all, 1=hold_from(i), 2=nl_at(i), 3=tool_at(i), 4=reloop_from(i)
                                while i < bytes.len() {
                                    if bytes[i] == b'\n' {
                                        action = 2;
                                        break;
                                    }
                                    if bytes[i] == b'`' {
                                        let start = i;
                                        let mut end = i;
                                        while end < bytes.len() && bytes[end] == b'`' {
                                            end += 1;
                                        }
                                        if end == bytes.len() {
                                            action = 1;
                                            break;
                                        }
                                        let mut slash = 0usize;
                                        let mut k = start;
                                        while k > 0 && bytes[k - 1] == b'\\' {
                                            slash += 1;
                                            k -= 1;
                                        }
                                        if slash % 2 == 0 {
                                            let run = end - start;
                                            match tool_inline {
                                                None => tool_inline = Some(run),
                                                Some(old) if old == run => tool_inline = None,
                                                _ => {}
                                            }
                                        }
                                        i = end;
                                        continue;
                                    }
                                    if tool_inline.is_none() && bytes[i] == b'\\' && i + 1 == bytes.len() {
                                        action = 1;
                                        break;
                                    }
                                    if tool_inline.is_none() && bytes[i] == b'<' {
                                        let mut slash = 0usize;
                                        let mut k = i;
                                        while k > 0 && bytes[k - 1] == b'\\' {
                                            slash += 1;
                                            k -= 1;
                                        }
                                        if slash % 2 != 0 {
                                            i += 1;
                                            continue;
                                        }
                                        let rem = &tool_line_buf[i..];
                                        if rem.starts_with(TAG) {
                                            action = 3;
                                            break;
                                        }
                                        if TAG.starts_with(rem) {
                                            action = 1;
                                            break;
                                        }
                                        let low = rem.to_ascii_lowercase();
                                        let mut matched_html = false;
                                        let mut maybe_html = false;
                                        for (open, close) in HTML_OPENS {
                                            if low.starts_with(open) {
                                                if open == "<!--" {
                                                    tool_html = Some(close);
                                                    i += open.len();
                                                    matched_html = true;
                                                    break;
                                                } else if let Some(&nb) = low.as_bytes().get(open.len()) {
                                                    if matches!(nb, b'>' | b'/' | b' ' | b'\t' | b'\r' | b'\n') {
                                                        tool_html = Some(close);
                                                        i += open.len();
                                                        matched_html = true;
                                                        break;
                                                    }
                                                } else {
                                                    maybe_html = true;
                                                    break;
                                                }
                                            } else if open.starts_with(&low) {
                                                maybe_html = true;
                                                break;
                                            }
                                        }
                                        if matched_html {
                                            action = 4;
                                            break;
                                        }
                                        if maybe_html {
                                            action = 1;
                                            break;
                                        }
                                    }
                                    i += 1;
                                }
                                match action {
                                    0 => {
                                        out_vis.push_str(&tool_line_buf);
                                        tool_line_buf.clear();
                                        break;
                                    }
                                    1 => {
                                        if i > 0 {
                                            out_vis.push_str(&tool_line_buf[..i]);
                                            tool_line_buf.drain(..i);
                                        }
                                        break;
                                    }
                                    2 => {
                                        out_vis.push_str(&tool_line_buf[..i]);
                                        tool_line_buf.drain(..=i);
                                        tool_pending_nl = true;
                                        tool_at_line_start = true;
                                        tool_line_indented = false;
                                        continue;
                                    }
                                    3 => {
                                        out_vis.push_str(&tool_line_buf[..i]);
                                        in_tool_block = true;
                                        tool_block_inline_start = true;
                                        let tc_slice = &tool_line_buf[i..];
                                        tool_text.push_str(tc_slice);
                                        if let Some(st) = live_xml_tools.as_mut() {
                                            live_tool_events.extend(st.feed(tc_slice, &contract));
                                        }
                                        tool_line_buf.clear();
                                        break;
                                    }
                                    _ => {
                                        out_vis.push_str(&tool_line_buf[..i]);
                                        tool_line_buf.drain(..i);
                                        continue;
                                    }
                                }
                            }
                            let lead_sp = tool_line_buf.bytes().take_while(|&b| b == b' ').count();
                            let is_tab_or_quote = matches!(tool_line_buf.as_bytes().get(lead_sp), Some(b'\t' | b'>'));
                            if lead_sp > 3 || is_tab_or_quote {
                                if tool_pending_nl {
                                    out_vis.push('\n');
                                    tool_pending_nl = false;
                                }
                                tool_at_line_start = false;
                                tool_line_indented = true;
                                continue;
                            }
                            let rest = &tool_line_buf[lead_sp..];
                            if rest.is_empty() {
                                break;
                            }
                            let first_b = rest.as_bytes()[0];
                            if tool_html.is_none() && (first_b == b'`' || first_b == b'~') {
                                let run = rest.bytes().take_while(|&b| b == first_b).count();
                                if run < 3 && run == rest.len() {
                                    break;
                                }
                                if run >= 3 {
                                    if let Some(nl) = tool_line_buf.find('\n') {
                                        if tool_pending_nl {
                                            out_vis.push('\n');
                                        }
                                        let line_slice = &tool_line_buf[lead_sp..nl];
                                        let trail = line_slice[run..].trim();
                                        match tool_fence {
                                            None => tool_fence = Some((first_b, run)),
                                            Some((fc, fn_)) if fc == first_b && run >= fn_ && trail.is_empty() => {
                                                tool_fence = None;
                                            }
                                            _ => {}
                                        }
                                        out_vis.push_str(&tool_line_buf[..nl]);
                                        tool_line_buf.drain(..=nl);
                                        tool_pending_nl = true;
                                        tool_at_line_start = true;
                                        continue;
                                    } else {
                                        break;
                                    }
                                }
                            }
                            if tool_fence.is_none() && tool_html.is_none() && tool_inline.is_none() {
                                const TAG: &str = "<tool_call>";
                                if rest.starts_with(TAG) {
                                    in_tool_block = true;
                                    tool_block_inline_start = false;
                                    tool_pending_nl = false;
                                    tool_text.push_str(&tool_line_buf);
                                    if let Some(st) = live_xml_tools.as_mut() {
                                        live_tool_events.extend(st.feed(&tool_line_buf, &contract));
                                    }
                                    tool_line_buf.clear();
                                    break;
                                }
                                if TAG.starts_with(rest) {
                                    break;
                                }
                            }
                            if tool_pending_nl {
                                out_vis.push('\n');
                                tool_pending_nl = false;
                            }
                            tool_at_line_start = false;
                        }
                        if !out_vis.is_empty() {
                            out_evs.push(("content", out_vis));
                        }
                    }
                    out_evs
                } else {
                    raw_evs
                };
                if !split_evs.is_empty() {
                    let last_i = split_evs.len() - 1;
                    for (i_ev, (ck, ct)) in split_evs.into_iter().enumerate() {
                        let lm = if i_ev == last_i {
                            live_meta.clone()
                        } else {
                            None
                        };
                        emit_delta!(ck, &ct, lm);
                    }
                } else if live_tool_events.is_empty() {
                    if let Some(lm) = live_meta {
                        if proto == ApiProtocol::OpenAiChat {
                            let prog_live = json!({
                                "id": rid,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [{ "index": 0, "delta": {}, "finish_reason": Value::Null }],
                                "live": lm,
                            });
                            if !send_sse_data(&tx, &prog_live).await {
                                let _ = backend.cancel_request(&rid);
                                return;
                            }
                        }
                    }
                }
                if !live_tool_events.is_empty() {
                    emit_live_tool_events!(live_tool_events);
                }
                if let Some(err_msg) = live_xml_tools.as_ref().and_then(|st| st.failure()) {
                    let _ = backend.cancel_request(&rid);
                    *cancel_on_drop = false;
                    let _ = send_sse_data(&tx, &crate::BackendError::new(502, err_msg.to_owned()).to_json()).await;
                    return;
                }
                match think_guard.feed(&text, 1) {
                    GuardAction::Continue => {}
                    GuardAction::Dampen { reason, penalty_boost } => {
                        if proto == ApiProtocol::OpenAiChat {
                            let damp = json!({
                                "id": rid,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [{ "index": 0, "delta": {}, "finish_reason": Value::Null }],
                                "think_guard": { "stage": 1, "action": "dampen", "reason": reason, "penalty_boost": penalty_boost },
                            });
                            if !send_sse_data(&tx, &damp).await {
                                let _ = backend.cancel_request(&rid);
                                return;
                            }
                        }
                    }
                    GuardAction::ForceClose { reason, close_seq } => {
                        let stop_state = match reason {
                            "budget" => StopState::ThinkGuardBudget,
                            "codeblocks" => StopState::ThinkGuardCodeblocks,
                            _ => StopState::ThinkGuardRepeat,
                        };
                        think_guard.transition_stop(stop_state);
                        for (ck, ct) in splitter.feed(close_seq) {
                            emit_delta!(ck, &ct, None);
                        }
                        let _ = backend.cancel_request(&rid);
                        *cancel_on_drop = false;
                        done_metrics = Some(DoneMetrics {
                            prompt_n: actual_prompt_n,
                            gen_n: emitted_count,
                            reused: reused_live,
                            finish_reason: "stop".into(),
                            ..Default::default()
                        });
                        break;
                    }
                }
            }
            GenerateEvent::Done { metrics } => {
                if native.is_some()&&(!native_verified||metrics.spec_mode!="jgen_native_serial"||metrics.gen_n as u64!=native_seen||metrics.gen_n==0||metrics.drafts_offered!=0||metrics.drafts_accepted!=0||metrics.windows!=0||!((metrics.finish_reason=="length"&&metrics.gen_n==budget)||(metrics.finish_reason=="stop"&&metrics.gen_n<budget))){
                    let _=backend.cancel_request(&rid);native_stream_error(&tx,proto,"missing or inconsistent JGEN terminal receipt; partial output invalid").await;return;
                }
                *cancel_on_drop = false;
                think_guard.transition_stop(if native.is_some() {
                    StopState::GrammarComplete
                } else {
                    StopState::from_finish_reason(&metrics.finish_reason)
                });
                done_metrics = Some(metrics);
                break;
            }
            GenerateEvent::Error { message } => {
                *cancel_on_drop = false;
                think_guard.transition_stop(StopState::Error);
                if native.is_some(){native_stream_error(&tx,proto,&format!("native JSON generation failed; partial output invalid: {message}")).await;return;}
                let err_obj = if is_lan{json!({"error":"backend inference failed; see local controller"})}else{json!({ "error": message })};
                let _ = send_sse_data(&tx, &err_obj).await;
                return;
            }
        }
    }

    if native.is_some()&&done_metrics.is_none(){let _=backend.cancel_request(&rid);native_stream_error(&tx,proto,"native stream ended without verified terminal; partial output invalid").await;return;}
    if !full_text.is_empty(){
        for (kind,delta) in splitter.feed(&full_text){emit_delta!(kind,&delta,None);}
    }
    if buffer_all_for_tools {
        if done_metrics.is_none(){let _=send_sse_data(&tx,&json!({"error":{"message":"backend tool stream ended without terminal record","type":"backend_error"}})).await;return;}
        if let Some(hit)=find_earliest_stop(&tool_text,&stop_seqs){tool_text.truncate(hit);}
        let (reasoning,visible)=split_tool_reasoning(&tool_text);
        let (cleaned,mut calls)=match strict_prompt_extract(&visible){Ok(v)=>v,Err(e)=>{let _=send_sse_data(&tx,&e.to_json()).await;return;}};
        calls.extend(pending_tool_calls);let mut validated=Vec::new();
        for c in &calls{match contract.sanitize_call(c,&validated){Ok(v)=>validated.push(v),Err(e)=>{let _=send_sse_data(&tx,&e.to_json()).await;return;}}}
        if let Err(e)=contract.require_output(&validated){let _=send_sse_data(&tx,&e.to_json()).await;return;}
        if !reasoning.is_empty(){emit_delta!("reasoning",&reasoning,None);}
        if !cleaned.is_empty(){emit_delta!("content",&cleaned,None);}
        for call in validated{emit_tool_call!(call);}
    } else if intercept_tools_live {
        if done_metrics.is_none(){let _=send_sse_data(&tx,&json!({"error":{"message":"backend tool stream ended without terminal record","type":"backend_error"}})).await;return;}
        if tool_pending_nl && !in_tool_block {
            if tool_leading_think_done {
                emit_delta!("content", "\n", None);
            } else {
                for (kind, delta) in splitter.feed("\n") {
                    emit_delta!(kind, &delta, None);
                }
            }
        }
        if !tool_line_buf.is_empty() {
            if tool_leading_think_done {
                emit_delta!("content", &tool_line_buf, None);
            } else {
                for (kind, delta) in splitter.feed(&tool_line_buf) {
                    emit_delta!(kind, &delta, None);
                }
            }
            tool_line_buf.clear();
        }
        let streamed_xml_calls = live_xml_tools.as_ref().is_some_and(|st| st.has_started());
        if streamed_xml_calls {
            let allow_truncated = done_metrics
                .as_ref()
                .is_some_and(|dm| dm.finish_reason == "length");
            if let Some(st) = live_xml_tools.as_mut() {
                match st.finish(&contract, allow_truncated) {
                    Ok(tail_evs) => {
                        if !tail_evs.is_empty() {
                            emit_live_tool_events!(tail_evs);
                        }
                    }
                    Err(e) => {
                        let _ = send_sse_data(&tx, &e.to_json()).await;
                        return;
                    }
                }
            }
        }
        let mut calls = if !streamed_xml_calls && in_tool_block && !tool_text.is_empty() {
            if let Some(hit) = find_earliest_stop(&tool_text, &stop_seqs) {
                tool_text.truncate(hit);
            }
            if tool_block_inline_start {
                if let Some(extracted) = crate::gateway_contract::try_extract_terminal_tool_calls(&tool_text) {
                    extracted
                } else {
                    if tool_leading_think_done {
                        emit_delta!("content", &tool_text, None);
                    } else {
                        for (kind, delta) in splitter.feed(&tool_text) {
                            emit_delta!(kind, &delta, None);
                        }
                    }
                    Vec::new()
                }
            } else {
                let (cleaned, extracted) = match strict_prompt_extract(&tool_text) {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = send_sse_data(&tx, &e.to_json()).await;
                        return;
                    }
                };
                if !cleaned.is_empty() {
                    if tool_leading_think_done {
                        emit_delta!("content", &cleaned, None);
                    } else {
                        for (kind, delta) in splitter.feed(&cleaned) {
                            emit_delta!(kind, &delta, None);
                        }
                    }
                }
                extracted
            }
        } else {
            Vec::new()
        };
        calls.extend(pending_tool_calls);
        let mut validated = Vec::new();
        for c in &emitted_tool_calls {
            if let Err(e) = contract.validate_emitted_call(c, &validated) {
                let _ = send_sse_data(&tx, &e.to_json()).await;
                return;
            }
            validated.push(c.clone());
        }
        let mut pending_validated = Vec::new();
        for c in &calls {
            match contract.sanitize_call(c, &validated) {
                Ok(v) => {
                    validated.push(v.clone());
                    pending_validated.push(v);
                }
                Err(e) => {
                    let _ = send_sse_data(&tx, &e.to_json()).await;
                    return;
                }
            }
        }
        if let Err(e) = contract.require_output(&validated) {
            let _ = send_sse_data(&tx, &e.to_json()).await;
            return;
        }
        for call in pending_validated {
            emit_tool_call!(call);
        }
    }
    for (ck, ct) in splitter.flush() {
        emit_delta!(ck, &ct, None);
    }

    let t_end = Instant::now();
    let total_ms = t_end.duration_since(t_arrive).as_secs_f64() * 1000.0;
    let ttft_model_ms = t_first_tok.map(|t| t.duration_since(t_arrive).as_secs_f64() * 1000.0);
    let ttft_vis_ms = t_first_vis.map(|t| t.duration_since(t_arrive).as_secs_f64() * 1000.0);
    let first_32_ms = t_first32.map(|t| t.duration_since(t_arrive).as_secs_f64() * 1000.0);

    let Some(dm)=done_metrics else {let _=send_sse_data(&tx,&json!({"error":{"message":"backend stream ended without terminal record","type":"backend_error"}})).await;return;};
    let final_prompt_n = if dm.prompt_n > 0 { dm.prompt_n } else { actual_prompt_n };
    let comp_n = if dm.gen_n > 0 { dm.gen_n } else { emitted_count };
    let mut timings = make_timings(
        &dm,
        final_prompt_n,
        comp_n,
        &rid,
        &active_mode,
        true,
        total_ms,
        ttft_model_ms,
        ttft_vis_ms,
        first_32_ms,
        max_itl_ms,
    );
    if native.is_some(){
        timings["constraint_mode"]=json!("native_token_mask");timings["native_json_terminal_verified"]=json!(true);
        timings["delivery_mode"]=json!("native_jgen_utf8_sse_delta");
        timings["ttft_scope"]=json!("first_valid_utf8_native_delta");
        // Native pieces can span multiple tokens; do not invent token-level ITL.
        timings["ttft_model_ms"]=Value::Null;timings["first_32_ms"]=Value::Null;timings["max_itl_ms"]=Value::Null;
    }
    if !emitted_tool_calls.is_empty() {
        timings["finish_reason"] = json!("tool_calls");
    }
    if let Some(p) = prediction.as_ref() {
        timings["prediction"] = p.to_metadata();
    }
    if let Some(obj) = timings.as_object_mut() {
        if let Some(meta) = think_guard.timings_metadata().as_object() {
            for (k, v) in meta {
                obj.insert(k.clone(), v.clone());
            }
        }
    }
    backend.record_timings(&timings, &active_mode, &model_name, &sampling);

    let reused_n = timings
        .get("reused_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;
    let fr = timings
        .get("finish_reason")
        .and_then(Value::as_str)
        .unwrap_or("stop");

    match proto {
        ApiProtocol::Anthropic => {
            if anth_block_type.is_some() {
                let _ = send_sse_named(
                    &tx,
                    "content_block_stop",
                    &json!({ "type": "content_block_stop", "index": anth_block_idx }),
                )
                .await;
            }
            for tc_obj in emitted_tool_calls.iter().skip(live_emitted_tool_count) {
                anth_block_idx += 1;
                let fn_obj = tc_obj.get("function").cloned().unwrap_or_else(|| json!({}));
                let args_str = fn_obj
                    .get("arguments")
                    .and_then(Value::as_str)
                    .unwrap_or("{}");
                let _ = send_sse_named(
                    &tx,
                    "content_block_start",
                    &json!({
                        "type": "content_block_start",
                        "index": anth_block_idx,
                        "content_block": {
                            "type": "tool_use",
                            "id": tc_obj.get("id").and_then(Value::as_str).unwrap_or(""),
                            "name": fn_obj.get("name").and_then(Value::as_str).unwrap_or(""),
                            "input": {},
                        }
                    }),
                )
                .await;
                let _ = send_sse_named(
                    &tx,
                    "content_block_delta",
                    &json!({
                        "type": "content_block_delta",
                        "index": anth_block_idx,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": args_str,
                        }
                    }),
                )
                .await;
                let _ = send_sse_named(
                    &tx,
                    "content_block_stop",
                    &json!({ "type": "content_block_stop", "index": anth_block_idx }),
                )
                .await;
            }
            let sr = match fr {
                "length" => "max_tokens",
                "tool_calls" => "tool_use",
                _ => "end_turn",
            };
            let _ = send_sse_named(
                &tx,
                "message_delta",
                &json!({
                    "type": "message_delta",
                    "delta": { "stop_reason": sr, "stop_sequence": Value::Null },
                    "usage": {
                        "input_tokens": final_prompt_n.saturating_sub(reused_n),
                        "output_tokens": comp_n,
                        "cache_read_input_tokens": reused_n,
                    }
                }),
            )
            .await;
            let _ = send_sse_named(&tx, "message_stop", &json!({ "type": "message_stop" })).await;
        }
        ApiProtocol::Responses => {
            let incomplete=native.is_some()&&fr=="length";
            let response_status=if incomplete{"incomplete"}else{"completed"};
            let response_event=if incomplete{"response.incomplete"}else{"response.completed"};
            let _ = send_sse_named(
                &tx,
                "response.output_text.done",
                &json!({
                    "type": "response.output_text.done",
                    "item_id": resp_item_id,
                    "output_index": 0,
                    "content_index": 0,
                    "text": resp_text_buf,
                }),
            )
            .await;
            let mut output_items = Vec::new();
            if !resp_reasoning_buf.is_empty() {
                output_items.push(json!({
                    "id": format!("rs_{}", &resp_id[5..]),
                    "type": "reasoning",
                    "summary": [{ "type": "summary_text", "text": resp_reasoning_buf }],
                }));
            }
            output_items.push(json!({
                "id": resp_item_id,
                "type": "message",
                "status": response_status,
                "role": "assistant",
                "content": [{ "type": "output_text", "text": resp_text_buf, "annotations": [] }],
            }));
            for tc_obj in &emitted_tool_calls {
                let fn_obj = tc_obj.get("function").cloned().unwrap_or_else(|| json!({}));
                output_items.push(json!({
                    "id": format!("fc_{}", short_hex(14)),
                    "type": "function_call",
                    "call_id": tc_obj.get("id").and_then(Value::as_str).unwrap_or(""),
                    "name": fn_obj.get("name").and_then(Value::as_str).unwrap_or(""),
                    "arguments": fn_obj.get("arguments").and_then(Value::as_str).unwrap_or("{}"),
                    "status": "completed",
                }));
            }
            if native.is_some(){
                let _=send_sse_named(&tx,"response.content_part.done",&json!({"type":"response.content_part.done","item_id":resp_item_id,"output_index":0,"content_index":0,"part":{"type":"output_text","text":resp_text_buf,"annotations":[]}})).await;
                let _=send_sse_named(&tx,"response.output_item.done",&json!({"type":"response.output_item.done","output_index":0,"item":output_items[0]})).await;
            }
            let mut response=json!({
                "type":response_event,
                "response":{"id":resp_id,"object":"response","status":response_status,"model":req_model_echo,
                    "output_text":resp_text_buf,"output":output_items,"usage":{"input_tokens":final_prompt_n,"output_tokens":comp_n,"total_tokens":final_prompt_n+comp_n,"input_tokens_details":{"cached_tokens":reused_n}}}
            });
            if incomplete{response["response"]["incomplete_details"]=json!({"reason":"max_output_tokens"});}
            let _=send_sse_named(&tx,response_event,&response).await;
        }
        ApiProtocol::OpenAiChat => {
            let end_chunk = json!({
                "id": rid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "delta": {},
                    "finish_reason": fr,
                }],
                "usage": build_usage_dict(final_prompt_n, comp_n, reused_n),
                "timings": timings,
            });
            let _ = send_sse_data(&tx, &end_chunk).await;
            let _ = tx.send(Event::default().data("[DONE]")).await;
        }
    }
}
