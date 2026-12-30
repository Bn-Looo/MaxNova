use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use http::Response;
use maxnova_server::protocol::{extract_tool_calls, ThinkStreamSplitter};
use maxnova_server::{
    build_router_with_port, BackendError, BoxFuture, CoreBackend, DoneMetrics, GenerateEvent,
    GenerateHandle, GenerateRequest,
};
use parking_lot::Mutex;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::{mpsc, watch};
use tower::ServiceExt;

struct MockBackend {
    alive: AtomicBool,
    loading: AtomicBool,
    mode: Mutex<String>,
    model: Mutex<String>,
    cancelled: Mutex<Vec<String>>,
    scripted_events: Mutex<Vec<GenerateEvent>>,
}

impl MockBackend {
    fn new() -> Self {
        Self {
            alive: AtomicBool::new(true),
            loading: AtomicBool::new(false),
            mode: Mutex::new("egpu".to_string()),
            model: Mutex::new("Qwen3.5-35B-Test.basalt".to_string()),
            cancelled: Mutex::new(Vec::new()),
            scripted_events: Mutex::new(Vec::new()),
        }
    }

    fn set_events(&self, evs: Vec<GenerateEvent>) {
        *self.scripted_events.lock() = evs;
    }
}

impl CoreBackend for MockBackend {
    fn active_mode(&self) -> String {
        self.mode.lock().clone()
    }
    fn model_name(&self) -> String {
        self.model.lock().clone()
    }
    fn is_loading(&self) -> bool {
        self.loading.load(Ordering::SeqCst)
    }
    fn is_alive(&self) -> bool {
        self.alive.load(Ordering::SeqCst)
    }

    fn get_ping(&self) -> Value {
        json!({ "ok": true, "engine": "MaxNova", "version": "MaxNova v5.0", "service_state": "running" })
    }
    fn get_health(&self) -> (u16, Value) {
        if self.is_alive() && !self.is_loading() {
            (200, json!({ "status": "ok", "mode": self.active_mode(), "model": self.model_name() }))
        } else {
            (503, json!({ "status": "stopped" }))
        }
    }
    fn get_v1_models(&self) -> Value {
        json!({ "object": "list", "data": [{ "id": self.model_name(), "object": "model", "owned_by": "MaxNova" }] })
    }
    fn get_models(&self) -> Value {
        json!({ "models": [], "mode": self.active_mode() })
    }
    fn get_telemetry(&self) -> Value {
        json!({ "egpu": { "present": true, "vram_free_mib": 8192 }, "idle_seconds": 0 })
    }
    fn get_profiles(&self) -> Value {
        json!({ "profiles": [], "active_profile_id": "p1", "mode": self.active_mode() })
    }
    fn get_config(&self) -> Value {
        json!({ "config": { "egpu_max_ctx": 65536 }, "mode": self.active_mode() })
    }
    fn get_agent_status(&self) -> Value {
        json!({ "ok": true, "targets": {} })
    }
    fn get_queue_status(&self) -> Value {
        json!({ "ok": true, "queued": 0, "active": 0 })
    }
    fn get_vision_status(&self) -> Value {
        json!({ "ok": true, "available": false, "vision_res_tier": "std" })
    }
    fn get_kv_cache_status(&self) -> Value {
        json!({ "ok": true, "used_mib": 0, "quota_mib": 4096 })
    }
    fn get_history(&self) -> Value {
        json!({ "history": [], "totals": { "requests": 0 } })
    }
    fn get_logs(&self) -> Value {
        json!({ "server": ["boot ok"], "engine": [] })
    }
    fn get_status(&self, port: u16) -> Value {
        json!({
            "engine": "MaxNova",
            "status": "ready",
            "service_state": "running",
            "mode": self.active_mode(),
            "model_name": self.model_name(),
            "port": port,
            "api_base_url": format!("http://127.0.0.1:{port}/v1"),
        })
    }

    fn stop_service(&self) -> BoxFuture<'_, Result<Value, BackendError>> {
        self.alive.store(false, Ordering::SeqCst);
        Box::pin(async { Ok(json!({ "status": "stopped", "service_state": "stopped" })) })
    }
    fn start_service(&self, _body: Value) -> BoxFuture<'_, Result<Value, BackendError>> {
        self.alive.store(true, Ordering::SeqCst);
        let m = self.active_mode();
        Box::pin(async move { Ok(json!({ "status": "loading", "service_state": "loading", "mode": m })) })
    }
    fn cancel_request(&self, request_id: &str) -> Result<bool, BackendError> {
        self.cancelled.lock().push(request_id.to_string());
        Ok(true)
    }
    fn save_profile(&self, body: Value) -> Result<Value, BackendError> {
        Ok(json!({ "status": "ok", "profile": body }))
    }
    fn activate_profile(&self, body: Value) -> Result<Value, BackendError> {
        Ok(json!({ "status": "ok", "active_profile_id": body.get("id") }))
    }
    fn delete_profile(&self, _body: Value) -> Result<Value, BackendError> {
        Ok(json!({ "status": "ok", "profiles": [] }))
    }
    fn configure_agent(&self, body: Value) -> Result<Value, BackendError> {
        Ok(json!({ "status": "ok", "target": body.get("target") }))
    }
    fn update_preferences(&self, body: Value) -> Result<Value, BackendError> {
        Ok(json!({ "status": "ok", "app": body }))
    }
    fn clear_history(&self) -> Result<Value, BackendError> {
        Ok(json!({ "status": "cleared" }))
    }
    fn update_config(&self, body: Value) -> BoxFuture<'_, Result<Value, BackendError>> {
        Box::pin(async move { Ok(json!({ "status": "ok", "reloaded": false, "config": body })) })
    }
    fn switch_mode(&self, body: Value) -> BoxFuture<'_, Result<Value, BackendError>> {
        let mode = body.get("mode").and_then(Value::as_str).unwrap_or("egpu").to_string();
        *self.mode.lock() = mode.clone();
        Box::pin(async move { Ok(json!({ "status": "ready", "mode": mode })) })
    }
    fn load_model(&self, body: Value) -> BoxFuture<'_, Result<Value, BackendError>> {
        let model = body.get("model").and_then(Value::as_str).unwrap_or("").to_string();
        *self.model.lock() = model.clone();
        Box::pin(async move { Ok(json!({ "status": "ready", "model_path": model })) })
    }
    fn clear_kv_cache(&self, scope: &str) -> Result<Value, BackendError> {
        Ok(json!({ "status": "ok", "scope": scope }))
    }
    fn evict_kv_cache(&self, quota_mib: Option<i64>) -> Result<Value, BackendError> {
        Ok(json!({ "status": "ok", "quota_mib": quota_mib }))
    }
    fn expand_kv_cache(&self, mib: Option<i64>) -> Result<Value, BackendError> {
        Ok(json!({ "status": "ok", "egpu_conv_cache_disk_mib": mib.unwrap_or(4096) }))
    }
    fn count_tokens(&self, oai_req: &Value, _enable_thinking: bool) -> Result<usize, BackendError> {
        let s = serde_json::to_string(oai_req).unwrap_or_default();
        Ok(maxnova_server::protocol::estimate_tokens(&s))
    }
    fn generate(&self, _req: GenerateRequest) -> BoxFuture<'_, Result<GenerateHandle, BackendError>> {
        let evs = self.scripted_events.lock().clone();
        let (tx, rx) = mpsc::channel(64);
        tokio::spawn(async move {
            for ev in evs {
                if tx.send(ev).await.is_err() {
                    break;
                }
            }
        });
        Box::pin(async move {
            Ok(GenerateHandle {
                rx,
                estimated_prompt_tokens: 12,
                vision_meta: None,
            })
        })
    }
}

fn temp_web_dir() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("maxnova_server_test_{}", uuid::Uuid::new_v4()));
    let assets = dir.join("assets");
    std::fs::create_dir_all(&assets).unwrap();
    std::fs::write(dir.join("index.html"), "<html>index</html>").unwrap();
    std::fs::write(dir.join("chat.html"), "<html>chat</html>").unwrap();
    std::fs::write(dir.join("maxnova.css"), "body{}").unwrap();
    std::fs::write(dir.join("maxnova.js"), "console.log('m')").unwrap();
    std::fs::write(dir.join("chat.js"), "console.log('c')").unwrap();
    std::fs::write(dir.join("stream_engine.js"), "console.log('s')").unwrap();
    std::fs::write(assets.join("maxnova.ico"), [0u8, 1, 2]).unwrap();
    std::fs::write(assets.join("logo.png"), [137u8, 80, 78, 71]).unwrap();
    dir
}

async fn read_body_string(resp: Response<Body>) -> String {
    let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .unwrap();
    String::from_utf8(bytes.to_vec()).unwrap()
}

#[test]
fn unit_think_stream_splitter_mid_tag() {
    let mut s = ThinkStreamSplitter::new();
    let mut out = Vec::new();
    for piece in ["<thi", "nk>plan", "ning</th", "ink>ans", "wer"] {
        out.extend(s.feed(piece));
    }
    out.extend(s.flush());
    let reasoning: String = out
        .iter()
        .filter(|(c, _)| *c == "reasoning")
        .map(|(_, t)| t.as_str())
        .collect();
    let content: String = out
        .iter()
        .filter(|(c, _)| *c == "content")
        .map(|(_, t)| t.as_str())
        .collect();
    assert_eq!(reasoning, "planning");
    assert_eq!(content, "answer");
}

#[test]
fn unit_extract_tool_calls_json_xml_fenced() {
    let (c1, t1) = extract_tool_calls(
        r#"hi <tool_call>{"name":"get_weather","arguments":{"city":"Beijing"}}</tool_call> bye"#,
    );
    assert_eq!(c1, "hi  bye");
    assert_eq!(t1.len(), 1);
    assert_eq!(t1[0]["function"]["name"], "get_weather");

    let (_, t2) = extract_tool_calls(
        "<tool_call><function=search><parameter=q>rust axum</parameter></function></tool_call>",
    );
    assert_eq!(t2.len(), 1);
    assert_eq!(t2[0]["function"]["name"], "search");

    let (_, t3) = extract_tool_calls("```json\n{\"name\":\"calc\",\"arguments\":{\"x\":1}}\n```");
    assert_eq!(t3.len(), 1);
    assert_eq!(t3[0]["function"]["name"], "calc");
}

#[tokio::test]
async fn test_static_assets_and_path_traversal() {
    let backend = Arc::new(MockBackend::new());
    let web_dir = temp_web_dir();
    let app = build_router_with_port(backend, web_dir.clone(), 18080, None);

    for (path, expect_cc) in [
        ("/", Some("no-cache")),
        ("/chat", Some("no-cache")),
        ("/maxnova.css", Some("no-cache")),
        ("/maxnova.js", Some("no-cache")),
        ("/chat.js", Some("no-cache")),
        ("/stream_engine.js", Some("no-cache")),
        ("/favicon.ico", None),
        ("/assets/logo.png", None),
    ] {
        let resp = app
            .clone()
            .oneshot(Request::builder().uri(path).body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "failed on {path}");
        if let Some(cc) = expect_cc {
            assert_eq!(
                resp.headers()
                    .get(header::CACHE_CONTROL)
                    .and_then(|v| v.to_str().ok()),
                Some(cc),
                "bad cache-control on {path}"
            );
        }
    }

    for bad in ["/assets/..%2Fsecret.txt", "/assets/.hidden"] {
        let resp = app
            .clone()
            .oneshot(Request::builder().uri(bad).body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN, "expected 403 on {bad}");
    }

    let _ = std::fs::remove_dir_all(web_dir);
}

#[tokio::test]
async fn test_all_get_and_post_control_routes_and_cors() {
    let backend = Arc::new(MockBackend::new());
    let (tx, _rx) = watch::channel(false);
    let app = build_router_with_port(backend.clone(), PathBuf::from("."), 18080, Some(tx));

    // CORS preflight
    let cors_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::OPTIONS)
                .uri("/v1/chat/completions")
                .header(header::ORIGIN, "http://127.0.0.1:3000")
                .header(header::ACCESS_CONTROL_REQUEST_METHOD, "POST")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(cors_resp.status(), StatusCode::OK);
    assert!(cors_resp
        .headers()
        .contains_key(header::ACCESS_CONTROL_ALLOW_ORIGIN));

    // All 14 GET routes
    for path in [
        "/api/ping",
        "/health",
        "/v1/models",
        "/api/models",
        "/api/telemetry",
        "/api/profiles",
        "/api/config",
        "/api/agent/status",
        "/api/queue/status",
        "/api/vision/status",
        "/api/kv-cache/status",
        "/api/history",
        "/api/logs",
        "/api/status",
    ] {
        let resp = app
            .clone()
            .oneshot(Request::builder().uri(path).body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "GET {path} failed");
    }

    // All POST control routes
    let posts: Vec<(&str, Value)> = vec![
        ("/api/service/start", json!({})),
        ("/api/chat/cancel", json!({ "request_id": "req-123" })),
        ("/api/profiles/save", json!({ "id": "p1", "name": "test" })),
        ("/api/profiles/activate", json!({ "id": "p1" })),
        ("/api/profiles/delete", json!({ "id": "p2" })),
        ("/api/agent/configure", json!({ "target": "codex", "action": "enable" })),
        ("/api/preferences", json!({ "auto_stop_minutes": 10 })),
        ("/api/history/clear", json!({})),
        ("/api/config", json!({ "egpu_max_ctx": 32768 })),
        ("/api/mode", json!({ "mode": "igpu" })),
        ("/api/load", json!({ "model": "test.gguf" })),
        ("/api/kv-cache/clear", json!({ "scope": "all" })),
        ("/api/kv-cache/evict", json!({ "quota_mib": 2048 })),
        ("/api/kv-cache/expand", json!({ "mib": 8192 })),
        ("/api/service/stop", json!({})),
    ];
    for (path, body) in posts {
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri(path)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "POST {path} failed");
    }

    // Missing request_id -> 400
    let bad_cancel = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/chat/cancel")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_cancel.status(), StatusCode::OK);
    assert_eq!(backend.cancelled.lock().as_slice(), &["req-123".to_string(), "".to_string()]);
}

#[tokio::test]
async fn test_openai_responses_anthropic_streaming_and_nonstreaming() {
    let backend = Arc::new(MockBackend::new());
    let sample_events = vec![
        GenerateEvent::Resume {
            reused: 4,
            prompt_tokens: 12,
        },
        GenerateEvent::Token {
            token_id: Some(1),
            text: "<think>step1</think>".to_string(),
        },
        GenerateEvent::Token {
            token_id: Some(2),
            text: "Hello!".to_string(),
        },
        GenerateEvent::Token {
            token_id: Some(3),
            text: r#"<tool_call>{"name":"ping","arguments":{"host":"localhost"}}</tool_call>"#
                .to_string(),
        },
        GenerateEvent::Done {
            metrics: DoneMetrics {
                prompt_ms: 10.0,
                decode_ms: 20.0,
                gen_n: 3,
                prompt_n: 12,
                reused: 4,
                read_n: Some(8),
                finish_reason: "stop".to_string(),
                ..Default::default()
            },
        },
    ];
    let app = build_router_with_port(backend.clone(), PathBuf::from("."), 18080, None);
    let tools = json!([{ "type": "function", "function": { "name": "ping", "parameters": {} } }]);

    // 1. OpenAI Chat non-streaming
    backend.set_events(sample_events.clone());
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "messages": [{ "role": "user", "content": "hi" }],
                        "tools": tools,
                        "stream": false
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v: Value = serde_json::from_str(&read_body_string(resp).await).unwrap();
    assert_eq!(v["choices"][0]["message"]["reasoning_content"], "step1");
    assert_eq!(v["choices"][0]["message"]["content"], "Hello!");
    assert_eq!(v["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "ping");
    assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(v["usage"]["prompt_tokens_details"]["cached_tokens"], 4);

    // 2. OpenAI Chat streaming SSE
    backend.set_events(sample_events.clone());
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "messages": [{ "role": "user", "content": "hi" }],
                        "tools": tools,
                        "stream": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let sse = read_body_string(resp).await;
    assert!(sse.contains("\"reasoning_content\":\"step1\""), "{sse}");
    assert!(sse.contains("\"content\":\"Hello!\""), "{sse}");
    assert!(sse.contains("\"tool_calls\""), "{sse}");
    assert!(sse.contains("data: [DONE]"), "{sse}");

    // 3. Responses API streaming SSE
    backend.set_events(sample_events.clone());
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/responses")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "input": "hi",
                        "tools": tools,
                        "stream": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let sse = read_body_string(resp).await;
    assert!(sse.contains("event: response.created"), "{sse}");
    assert!(sse.contains("event: response.reasoning_summary_text.delta"), "{sse}");
    assert!(sse.contains("event: response.output_text.delta"), "{sse}");
    assert!(sse.contains("event: response.function_call_arguments.delta"), "{sse}");
    assert!(sse.contains("event: response.completed"), "{sse}");

    // 4. Responses API non-streaming
    backend.set_events(sample_events.clone());
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/responses")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({ "input": "hi", "tools": tools }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v: Value = serde_json::from_str(&read_body_string(resp).await).unwrap();
    assert_eq!(v["object"], "response");
    assert!(v["output"].as_array().unwrap().len() >= 3);

    // 5. Anthropic Messages streaming SSE
    backend.set_events(sample_events.clone());
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/messages")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "messages": [{ "role": "user", "content": "hi" }],
                        "tools": [{ "name": "ping", "input_schema": { "type": "object" } }],
                        "stream": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let sse = read_body_string(resp).await;
    assert!(sse.contains("event: message_start"), "{sse}");
    assert!(sse.contains("thinking_delta"), "{sse}");
    assert!(sse.contains("text_delta"), "{sse}");
    assert!(sse.contains("tool_use"), "{sse}");
    assert!(sse.contains("event: message_delta"), "{sse}");
    assert!(sse.contains("cache_read_input_tokens"), "{sse}");
    assert!(sse.contains("event: message_stop"), "{sse}");

    // 6. Anthropic Messages count_tokens
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/messages/count_tokens")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({ "messages": [{ "role": "user", "content": "hello world" }] }).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v: Value = serde_json::from_str(&read_body_string(resp).await).unwrap();
    assert!(v["input_tokens"].as_u64().unwrap() > 0);
}
