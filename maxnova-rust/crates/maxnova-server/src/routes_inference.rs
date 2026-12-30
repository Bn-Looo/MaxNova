//! Inference & multimodal routes:
//! - POST /v1/chat/completions (OpenAI Chat Completions, SSE + JSON)
//! - POST /v1/responses        (OpenAI Responses API, SSE + JSON)
//! - POST /v1/messages         (Anthropic Messages API, SSE + JSON)
//! - POST /v1/messages/count_tokens
use crate::backend::{DoneMetrics, GenerateEvent, GenerateRequest};
use crate::protocol::{
    anthropic_to_openai_request, build_usage_dict, extract_images_from_messages,
    extract_json_content, extract_tool_calls, extract_videos_from_messages, is_thinking_enabled,
    make_timings, now_unix_secs, openai_to_anthropic_response, openai_to_responses_response,
    parse_sampling_params, parse_stop_seqs, resolve_reasoning_effort, resolve_request_max_tokens,
    responses_to_openai_request, short_hex, split_think_content, ThinkStreamSplitter,
};
use crate::AppState;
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
    let model_name = state.backend.model_name();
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
    let enable_thinking = is_thinking_enabled(&raw_body);
    match state.backend.count_tokens(&oai_req, enable_thinking) {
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
    if state.backend.is_loading() || !state.backend.is_alive() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "error": "engine not ready" })),
        )
            .into_response();
    }

    let t_arrive = Instant::now();
    let raw_body: Value = match serde_json::from_slice(&raw_bytes) {
        Ok(v) => v,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": format!("invalid JSON body: {e}") })),
            )
                .into_response();
        }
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
    let prompt_token_ids: Option<Vec<u32>> = body
        .get("prompt_token_ids")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_u64().map(|u| u as u32))
                .collect()
        });
    if prompt_token_ids.is_none() && messages.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "messages or prompt_token_ids must be non-empty" })),
        )
            .into_response();
    }

    let max_tokens = match resolve_request_max_tokens(&body, state.backend.max_context_ceiling()) {
        Ok(m) => m,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response(),
    };

    let active_mode = state.backend.active_mode();
    let sampling = match parse_sampling_params(&body, &active_mode) {
        Ok(s) => s,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response(),
    };

    let tools: Option<Vec<Value>> = body
        .get("tools")
        .or_else(|| body.get("functions"))
        .and_then(Value::as_array)
        .cloned();
    let tool_choice: Option<Value> = body
        .get("tool_choice")
        .or_else(|| body.get("function_call"))
        .filter(|v| !v.is_null())
        .cloned();
    let response_format: Option<Value> = body
        .get("response_format")
        .filter(|v| !v.is_null())
        .cloned();
    let stream_mode = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let ignore_eos = body.get("ignore_eos").and_then(Value::as_bool).unwrap_or(false);
    let stop_seqs = parse_stop_seqs(&body);
    let enable_thinking = is_thinking_enabled(&body);
    let reasoning_effort = resolve_reasoning_effort(&body);

    let rid = headers
        .get("x-request-id")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .unwrap_or_else(|| format!("chatcmpl-{}", short_hex(12)));

    let session_key = headers
        .get("x-session-id")
        .and_then(|v| v.to_str().ok())
        .or_else(|| body.get("user").and_then(Value::as_str))
        .unwrap_or("")
        .trim()
        .to_string();

    let req_model_echo = body
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(&model_name)
        .to_string();

    let image_urls = extract_images_from_messages(&messages);
    let video_urls = extract_videos_from_messages(&messages);

    let gen_req = GenerateRequest {
        request_id: rid.clone(),
        protocol: proto.as_str().to_string(),
        model: Some(req_model_echo.clone()),
        messages,
        prompt_token_ids,
        tools: tools.clone(),
        tool_choice: tool_choice.clone(),
        response_format: response_format.clone(),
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
        raw_body,
    };

    let handle = match state.backend.generate(gen_req).await {
        Ok(h) => h,
        Err(e) => {
            let status = StatusCode::from_u16(e.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
            return (status, Json(e.to_json())).into_response();
        }
    };

    let created = now_unix_secs();
    let allow_tools = tools.as_ref().is_some_and(|t| !t.is_empty())
        && tool_choice.as_ref().and_then(Value::as_str) != Some("none");

    if stream_mode {
        let (tx, rx) = mpsc::channel::<Event>(64);
        let backend_clone = state.backend.clone();
        let rid_task = rid.clone();
        let model_task = model_name.clone();
        let echo_task = req_model_echo.clone();
        let mode_task = active_mode.clone();
        let sampling_task = sampling.clone();

        tokio::spawn(async move {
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
                allow_tools,
                t_arrive,
                sampling_task,
                backend_clone,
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
    let mut reused_live = 0usize;
    let mut t_first_tok: Option<Instant> = None;
    let mut t_first32: Option<Instant> = None;
    let mut t_prev_tok: Option<Instant> = None;
    let mut max_itl_ms = 0.0_f64;
    let mut emitted_ids: Vec<u32> = Vec::new();
    let mut full_text = String::new();
    let mut direct_tcs: Vec<Value> = Vec::new();
    let mut done_metrics: Option<DoneMetrics> = None;

    while let Some(ev) = rx.recv().await {
        match ev {
            GenerateEvent::PromptTokens { prompt_tokens } => {
                actual_prompt_n = prompt_tokens;
            }
            GenerateEvent::Resume { reused, prompt_tokens } => {
                reused_live = reused;
                if prompt_tokens > 0 {
                    actual_prompt_n = prompt_tokens;
                }
            }
            GenerateEvent::Prefill { total, .. } => {
                if total > 0 {
                    actual_prompt_n = actual_prompt_n.max(total);
                }
            }
            GenerateEvent::Token { token_id, text } => {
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
                full_text.push_str(&text);
            }
            GenerateEvent::ToolCall { id, name, arguments } => {
                direct_tcs.push(json!({
                    "id": id,
                    "type": "function",
                    "function": { "name": name, "arguments": arguments }
                }));
            }
            GenerateEvent::Done { metrics } => {
                done_metrics = Some(metrics);
                break;
            }
            GenerateEvent::Error { message } => {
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

    let dm = done_metrics.unwrap_or_else(|| DoneMetrics {
        prompt_ms: ttft_model_ms.unwrap_or(0.0),
        decode_ms: t_first_tok
            .map(|t| t_end.duration_since(t).as_secs_f64() * 1000.0)
            .unwrap_or(0.0),
        gen_n: emitted_ids.len(),
        prompt_n: actual_prompt_n,
        reused: reused_live,
        read_n: Some(actual_prompt_n.saturating_sub(reused_live)),
        finish_reason: "stop".to_string(),
        ..Default::default()
    });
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
    let (reasoning_text, visible_text) = split_think_content(&full_text);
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

    if allow_tools {
        let (cleaned_text, mut parsed_tcs) = extract_tool_calls(&visible_text);
        if !direct_tcs.is_empty() {
            parsed_tcs.extend(direct_tcs);
        }
        if !parsed_tcs.is_empty() {
            msg_out["content"] = if cleaned_text.is_empty() {
                Value::Null
            } else {
                json!(cleaned_text)
            };
            msg_out["tool_calls"] = Value::Array(parsed_tcs);
            finish_out = "tool_calls".to_string();
            timings["finish_reason"] = json!("tool_calls");
        }
    } else if let Some(rf) = response_format.as_ref() {
        let rft = rf
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_ascii_lowercase();
        if matches!(rft.as_str(), "json_object" | "json_schema") {
            msg_out["content"] = json!(extract_json_content(&visible_text));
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
    allow_tools: bool,
    t_arrive: Instant,
    sampling: Value,
    backend: std::sync::Arc<dyn crate::backend::CoreBackend>,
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
    let mut tc_buf = String::new();
    let mut tc_buffering = false;
    let mut emitted_tool_calls: Vec<Value> = Vec::new();
    let mut splitter = ThinkStreamSplitter::new();
    let mut done_metrics: Option<DoneMetrics> = None;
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
        ApiProtocol::OpenAiChat => {}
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
                            "reasoning_content"
                        } else {
                            "content"
                        };
                        let mut chunk = json!({
                            "id": rid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{
                                "index": 0,
                                "delta": { d_key: ch_txt },
                                "finish_reason": Value::Null,
                            }]
                        });
                        if let Some(lm) = $live_meta {
                            chunk["live"] = lm;
                        }
                        if !send_sse_data(&tx, &chunk).await {
                            let _ = backend.cancel_request(&rid);
                            return;
                        }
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
                    let args = tc_val
                        .get("function")
                        .and_then(|f| f.get("arguments"))
                        .and_then(Value::as_str)
                        .unwrap_or("{}");
                    let _ = send_sse_named(
                        &tx,
                        "response.function_call_arguments.delta",
                        &json!({
                            "type": "response.function_call_arguments.delta",
                            "item_id": format!("fc_{}", call_id),
                            "output_index": idx,
                            "delta": args,
                        }),
                    )
                    .await;
                }
                ApiProtocol::Anthropic => {
                    // Emitted as tool_use content blocks during finalization.
                }
            }
        }};
    }

    while let Some(ev) = rx.recv().await {
        if tx.is_closed() {
            let _ = backend.cancel_request(&rid);
            return;
        }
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
            GenerateEvent::ToolCall { id, name, arguments } => {
                if allow_tools {
                    emit_tool_call!(json!({
                        "id": id,
                        "type": "function",
                        "function": { "name": name, "arguments": arguments }
                    }));
                }
            }
            GenerateEvent::Token { text, .. } => {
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

                if !stop_seqs.is_empty() {
                    let mut cand = full_text.clone();
                    cand.push_str(&text);
                    if let Some(hit_idx) = find_earliest_stop(&cand, &stop_seqs) {
                        let keep = if hit_idx > full_text.len() {
                            &cand[full_text.len()..hit_idx]
                        } else {
                            ""
                        };
                        for (ck, ct) in splitter.feed(keep) {
                            emit_delta!(ck, &ct, None);
                        }
                        for (ck, ct) in splitter.flush() {
                            emit_delta!(ck, &ct, None);
                        }
                        let _ = backend.cancel_request(&rid);
                        break;
                    }
                    full_text = cand;
                }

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

                // Stream-safe <tool_call> buffering so raw XML never leaks to OpenAI clients.
                if allow_tools {
                    if tc_buffering {
                        tc_buf.push_str(&text);
                        if tc_buf.contains("</tool_call>") {
                            let (_, parsed_tcs) = extract_tool_calls(&tc_buf);
                            for tc_obj in parsed_tcs {
                                emit_tool_call!(tc_obj);
                            }
                            tc_buf.clear();
                            tc_buffering = false;
                        }
                        continue;
                    }
                    let ltrim = text.trim_start();
                    if text.contains("<tool_call>")
                        || (ltrim.starts_with('<') && "<tool_call>".starts_with(ltrim))
                    {
                        tc_buffering = true;
                        tc_buf.push_str(&text);
                        if tc_buf.contains("</tool_call>") {
                            let (_, parsed_tcs) = extract_tool_calls(&tc_buf);
                            for tc_obj in parsed_tcs {
                                emit_tool_call!(tc_obj);
                            }
                            tc_buf.clear();
                            tc_buffering = false;
                        }
                        continue;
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

                let split_evs = splitter.feed(&text);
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
                } else if let Some(lm) = live_meta {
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
            GenerateEvent::Done { metrics } => {
                done_metrics = Some(metrics);
                break;
            }
            GenerateEvent::Error { message } => {
                let err_obj = json!({ "error": message });
                let _ = send_sse_data(&tx, &err_obj).await;
                return;
            }
        }
    }

    // Flush any remaining partial think tag or buffered unclosed tool_call.
    if tc_buffering && !tc_buf.is_empty() {
        let (_, parsed_tcs) = extract_tool_calls(&tc_buf);
        if !parsed_tcs.is_empty() {
            for tc_obj in parsed_tcs {
                emit_tool_call!(tc_obj);
            }
        } else {
            for (ck, ct) in splitter.feed(&tc_buf) {
                emit_delta!(ck, &ct, None);
            }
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

    let dm = done_metrics.unwrap_or_else(|| DoneMetrics {
        prompt_ms: ttft_model_ms.unwrap_or(0.0),
        decode_ms: t_first_tok
            .map(|t| t_end.duration_since(t).as_secs_f64() * 1000.0)
            .unwrap_or(0.0),
        gen_n: emitted_count,
        prompt_n: actual_prompt_n,
        reused: reused_live,
        read_n: Some(actual_prompt_n.saturating_sub(reused_live)),
        finish_reason: "stop".to_string(),
        ..Default::default()
    });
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
    if !emitted_tool_calls.is_empty() {
        timings["finish_reason"] = json!("tool_calls");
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
            for tc_obj in &emitted_tool_calls {
                anth_block_idx += 1;
                let fn_obj = tc_obj.get("function").cloned().unwrap_or_else(|| json!({}));
                let inp_val = fn_obj
                    .get("arguments")
                    .and_then(Value::as_str)
                    .and_then(|s| serde_json::from_str::<Value>(s).ok())
                    .unwrap_or_else(|| json!({}));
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
                            "input": inp_val,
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
                        "output_tokens": comp_n,
                        "cache_read_input_tokens": reused_n,
                    }
                }),
            )
            .await;
            let _ = send_sse_named(&tx, "message_stop", &json!({ "type": "message_stop" })).await;
        }
        ApiProtocol::Responses => {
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
                "status": "completed",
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
            let _ = send_sse_named(
                &tx,
                "response.completed",
                &json!({
                    "type": "response.completed",
                    "response": {
                        "id": resp_id,
                        "object": "response",
                        "status": "completed",
                        "model": req_model_echo,
                        "output_text": resp_text_buf,
                        "output": output_items,
                        "usage": {
                            "input_tokens": final_prompt_n,
                            "output_tokens": comp_n,
                            "total_tokens": final_prompt_n + comp_n,
                            "input_tokens_details": { "cached_tokens": reused_n },
                        }
                    }
                }),
            )
            .await;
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
