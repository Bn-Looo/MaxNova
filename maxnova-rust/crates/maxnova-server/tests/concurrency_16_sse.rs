//! Real HTTP/SSE 1/2/4/8/16-way concurrency stress test with targeted cancellation,
//! zero cross-talk verification, zero-residue lease release, and continuous
//! `/api/status` latency checks (p95 < 30ms).
use maxnova_server::{
    build_router_with_port, serve_bound_listener, BackendError, BoxFuture, CoreBackend,
    DoneMetrics, GenerateEvent, GenerateHandle, GenerateRequest,
};
use parking_lot::Mutex;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{mpsc, watch};

struct ConcurrentMockBackend {
    cancelled: Mutex<HashSet<String>>,
    completed: Arc<AtomicUsize>,
    active: Arc<AtomicUsize>,
    peak_active: Arc<AtomicUsize>,
}

impl ConcurrentMockBackend {
    fn new() -> Self {
        Self {
            cancelled: Mutex::new(HashSet::new()),
            completed: Arc::new(AtomicUsize::new(0)),
            active: Arc::new(AtomicUsize::new(0)),
            peak_active: Arc::new(AtomicUsize::new(0)),
        }
    }
}

struct ActiveGuard(Arc<AtomicUsize>);
impl Drop for ActiveGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

impl CoreBackend for ConcurrentMockBackend {
    fn active_mode(&self) -> String { "igpu".into() }
    fn model_name(&self) -> String { "qwen38-flash-next-v2.hgn".into() }
    fn is_loading(&self) -> bool { false }
    fn is_alive(&self) -> bool { true }
    fn get_ping(&self) -> Value { json!({ "ok": true, "engine": "MaxNova", "service_state": "running" }) }
    fn get_health(&self) -> (u16, Value) { (200, json!({ "status": "ok", "model": self.model_name() })) }
    fn get_v1_models(&self) -> Value {
        json!({ "object": "list", "data": [{ "id": self.model_name(), "object": "model", "owned_by": "MaxNova" }] })
    }
    fn get_models(&self) -> Value { json!({ "models": [], "mode": "igpu" }) }
    fn get_telemetry(&self) -> Value { json!({ "idle_seconds": 0 }) }
    fn get_profiles(&self) -> Value { json!({ "profiles": [], "active_profile_id": "p1", "mode": "igpu" }) }
    fn get_config(&self) -> Value { json!({ "config": {}, "mode": "igpu" }) }
    fn get_agent_status(&self) -> Value { json!({ "ok": true }) }
    fn get_queue_status(&self) -> Value { json!({ "ok": true }) }
    fn get_vision_status(&self) -> Value { json!({ "ok": true, "available": false }) }
    fn get_kv_cache_status(&self) -> Value { json!({ "ok": true, "used_mib": 0, "quota_mib": 4096 }) }
    fn get_history(&self) -> Value { json!({ "history": [] }) }
    fn get_logs(&self) -> Value { json!({ "server": [], "engine": [] }) }
    fn get_status(&self, port: u16) -> Value {
        json!({ "status": "ready", "service_state": "running", "model_name": self.model_name(), "port": port })
    }
    fn stop_service(&self) -> BoxFuture<'_, Result<Value, BackendError>> { Box::pin(async { Ok(json!({ "status": "stopped" })) }) }
    fn start_service(&self, _body: Value) -> BoxFuture<'_, Result<Value, BackendError>> { Box::pin(async { Ok(json!({ "status": "loading" })) }) }
    fn cancel_request(&self, request_id: &str) -> Result<bool, BackendError> {
        self.cancelled.lock().insert(request_id.to_string());
        Ok(true)
    }
    fn save_profile(&self, body: Value) -> Result<Value, BackendError> { Ok(body) }
    fn activate_profile(&self, body: Value) -> Result<Value, BackendError> { Ok(body) }
    fn delete_profile(&self, _body: Value) -> Result<Value, BackendError> { Ok(json!({ "status": "ok" })) }
    fn configure_agent(&self, body: Value) -> Result<Value, BackendError> { Ok(body) }
    fn update_preferences(&self, body: Value) -> Result<Value, BackendError> { Ok(body) }
    fn clear_history(&self) -> Result<Value, BackendError> { Ok(json!({ "status": "cleared" })) }
    fn update_config(&self, body: Value) -> BoxFuture<'_, Result<Value, BackendError>> { Box::pin(async move { Ok(body) }) }
    fn switch_mode(&self, body: Value) -> BoxFuture<'_, Result<Value, BackendError>> { Box::pin(async move { Ok(body) }) }
    fn load_model(&self, body: Value) -> BoxFuture<'_, Result<Value, BackendError>> { Box::pin(async move { Ok(body) }) }
    fn clear_kv_cache(&self, scope: &str) -> Result<Value, BackendError> { Ok(json!({ "scope": scope })) }
    fn evict_kv_cache(&self, quota: Option<i64>) -> Result<Value, BackendError> { Ok(json!({ "quota_mib": quota })) }
    fn expand_kv_cache(&self, mib: Option<i64>) -> Result<Value, BackendError> { Ok(json!({ "quota_mib": mib })) }
    fn count_tokens(&self, _oai_req: &Value, _enable_thinking: bool) -> Result<usize, BackendError> { Ok(8) }
    fn generate(&self, req: GenerateRequest) -> BoxFuture<'_, Result<GenerateHandle, BackendError>> {
        let tag = req
            .messages
            .first()
            .and_then(|m| m.get("content"))
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string();
        let req_id = req.request_id.clone();
        let (tx, rx) = mpsc::channel(32);
        let completed = self.completed.clone();
        let active = self.active.clone();
        let peak_active = self.peak_active.clone();
        let cur = active.fetch_add(1, Ordering::Relaxed) + 1;
        let mut prev_peak = peak_active.load(Ordering::Relaxed);
        while cur > prev_peak {
            match peak_active.compare_exchange_weak(
                prev_peak,
                cur,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => prev_peak = actual,
            }
        }
        tokio::spawn(async move {
            let _guard = ActiveGuard(active);
            for i in 0..8 {
                let piece = format!("{tag}#{i}|");
                if tx.send(GenerateEvent::Token { token_id: Some(i as u32), text: piece }).await.is_err() {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
            completed.fetch_add(1, Ordering::Relaxed);
            let _ = tx
                .send(GenerateEvent::Done {
                    metrics: DoneMetrics {
                        gen_n: 8,
                        prompt_n: 4,
                        finish_reason: "stop".into(),
                        ..Default::default()
                    },
                })
                .await;
            let _ = req_id;
        });
        Box::pin(async move {
            Ok(GenerateHandle {
                rx,
                estimated_prompt_tokens: 4,
                vision_meta: None,
            })
        })
    }
}

async fn http_get_status(addr: std::net::SocketAddr) -> Duration {
    let t0 = Instant::now();
    let mut s = TcpStream::connect(addr).await.unwrap();
    let req = format!(
        "GET /api/status HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
        addr.port()
    );
    s.write_all(req.as_bytes()).await.unwrap();
    let mut buf = String::new();
    s.read_to_string(&mut buf).await.unwrap();
    assert!(buf.starts_with("HTTP/1.1 200"), "status failed: {buf}");
    t0.elapsed()
}

async fn run_sse_request(
    addr: std::net::SocketAddr,
    req_id: &str,
    tag: &str,
) -> (String, String) {
    let body = json!({
        "model": "qwen38-flash-next-v2.hgn",
        "stream": true,
        "messages": [{ "role": "user", "content": tag }]
    })
    .to_string();
    let raw = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nX-Request-Id: {}\r\nConnection: close\r\n\r\n{}",
        addr.port(),
        body.len(),
        req_id,
        body
    );
    let mut s = TcpStream::connect(addr).await.unwrap();
    s.write_all(raw.as_bytes()).await.unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).await.unwrap();
    assert!(
        resp.starts_with("HTTP/1.1 200"),
        "req {req_id} bad status: {}",
        &resp[..resp.len().min(200)]
    );
    let (hdrs, body_part) = resp.split_once("\r\n\r\n").unwrap_or((&resp, ""));
    let echoed_hdr = hdrs
        .lines()
        .find_map(|l| {
            let (k, v) = l.split_once(':')?;
            k.eq_ignore_ascii_case("x-request-id")
                .then(|| v.trim().to_string())
        })
        .unwrap_or_default();
    let mut combined = String::new();
    for line in body_part.lines() {
        if let Some(data) = line.strip_prefix("data: ") {
            if data == "[DONE]" {
                continue;
            }
            if let Ok(v) = serde_json::from_str::<Value>(data) {
                if let Some(id) = v.get("id").and_then(Value::as_str) {
                    assert_eq!(id, req_id, "SSE chunk id mismatch for {req_id}");
                }
                if let Some(delta) = v.pointer("/choices/0/delta/content").and_then(Value::as_str) {
                    combined.push_str(delta);
                }
            }
        }
    }
    (echoed_hdr, combined)
}

fn p95_ms(samples: &mut [f64]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let idx = ((samples.len() as f64) * 0.95).ceil() as usize;
    samples[idx.saturating_sub(1).min(samples.len() - 1)]
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sixteen_way_sse_with_four_cancels_zero_crosstalk_and_fast_status() {
    let backend = Arc::new(ConcurrentMockBackend::new());
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = watch::channel(false);
    let router = build_router_with_port(backend.clone(), PathBuf::from("."), addr.port(), Some(tx.clone()));
    let server = tokio::spawn(serve_bound_listener(listener, router, rx));

    // Warm up one status call before measuring latency.
    let _ = http_get_status(addr).await;

    let stop_poll = Arc::new(AtomicBool::new(false));
    let stop_poll_c = stop_poll.clone();
    let poller = tokio::spawn(async move {
        let mut samples = Vec::new();
        let mut max_ms = 0f64;
        while !stop_poll_c.load(Ordering::Relaxed) {
            let dt = http_get_status(addr).await;
            let ms = dt.as_secs_f64() * 1000.0;
            if ms > max_ms { max_ms = ms; }
            assert!(ms < 200.0, "/api/status exceeded 200ms: {ms:.2}ms");
            samples.push(ms);
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
        (samples, max_ms)
    });

    let mut handles = Vec::new();
    for slot in 0..16usize {
        let tag = format!("SLOT{slot:02}");
        let req_id = format!("req-slot-{slot:02}");
        let cancel_me = slot % 4 == 0; // slots 0, 4, 8, 12
        handles.push(tokio::spawn(async move {
            if cancel_me {
                let body = json!({
                    "model": "qwen38-flash-next-v2.hgn",
                    "stream": true,
                    "messages": [{ "role": "user", "content": tag }]
                })
                .to_string();
                let raw = format!(
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nX-Request-Id: {}\r\nConnection: close\r\n\r\n{}",
                    addr.port(),
                    body.len(),
                    req_id,
                    body
                );
                let mut s = TcpStream::connect(addr).await.unwrap();
                s.write_all(raw.as_bytes()).await.unwrap();
                let mut tmp = [0u8; 256];
                let _ = s.read(&mut tmp).await;
                drop(s);
                return (slot, true, String::new());
            }
            let (echoed_hdr, combined) = run_sse_request(addr, &req_id, &tag).await;
            assert_eq!(echoed_hdr, req_id, "X-Request-Id header mismatch");
            (slot, false, combined)
        }));
    }

    let mut completed_ok = 0usize;
    let mut cancelled_cnt = 0usize;
    for h in handles {
        let (slot, was_cancelled, combined) = h.await.unwrap();
        if was_cancelled {
            cancelled_cnt += 1;
            continue;
        }
        let expected_tag = format!("SLOT{slot:02}");
        let expected_full: String = (0..8).map(|i| format!("{expected_tag}#{i}|")).collect();
        assert_eq!(combined, expected_full, "slot {slot} token sequence mismatch");
        for other in 0..16usize {
            if other != slot {
                let bad = format!("SLOT{other:02}");
                assert!(!combined.contains(&bad), "slot {slot} cross-talk with {bad}: {combined}");
            }
        }
        completed_ok += 1;
    }

    stop_poll.store(true, Ordering::Relaxed);
    let (mut samples, max_poll_ms) = poller.await.unwrap();
    let p95 = p95_ms(&mut samples);
    assert_eq!(completed_ok, 12);
    assert_eq!(cancelled_cnt, 4);
    assert!(!samples.is_empty(), "expected at least 1 /api/status poll");
    assert!(p95 < 30.0, "/api/status p95 exceeded 30ms: {p95:.2}ms (max={max_poll_ms:.2}ms)");

    // Verify all 4 cancelled requests were explicitly cancelled and left zero active residue.
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let c_len = backend.cancelled.lock().len();
        let active = backend.active.load(Ordering::Relaxed);
        if c_len == 4 && active == 0 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "cancellation/cleanup did not settle: cancelled={c_len}, active={active}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    for slot in [0usize, 4, 8, 12] {
        let rid = format!("req-slot-{slot:02}");
        assert!(
            backend.cancelled.lock().contains(&rid),
            "expected backend cancel for {rid}"
        );
        // Zero-residue check: reusing the cancelled X-Request-Id must succeed (no 409 Conflict).
        let (echoed, combined) = run_sse_request(addr, &rid, &format!("REUSE{slot:02}")).await;
        assert_eq!(echoed, rid);
        assert!(combined.starts_with(&format!("REUSE{slot:02}#0|")));
    }

    eprintln!(
        "16-way SSE ok: completed={completed_ok}, cancelled={cancelled_cnt}, status_polls={}, p95_status_ms={p95:.2}, max_status_ms={max_poll_ms:.2}",
        samples.len()
    );

    tx.send(true).unwrap();
    server.await.unwrap().unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrency_tiers_1_2_4_8_16_zero_crosstalk_and_status_under_30ms() {
    let backend = Arc::new(ConcurrentMockBackend::new());
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = watch::channel(false);
    let router = build_router_with_port(backend.clone(), PathBuf::from("."), addr.port(), Some(tx.clone()));
    let server = tokio::spawn(serve_bound_listener(listener, router, rx));

    let _ = http_get_status(addr).await;

    for tier in [1usize, 2, 4, 8, 16] {
        backend.peak_active.store(0, Ordering::Relaxed);
        let stop_poll = Arc::new(AtomicBool::new(false));
        let stop_poll_c = stop_poll.clone();
        let poller = tokio::spawn(async move {
            let mut samples = Vec::new();
            while !stop_poll_c.load(Ordering::Relaxed) {
                samples.push(http_get_status(addr).await.as_secs_f64() * 1000.0);
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            samples
        });

        let mut handles = Vec::with_capacity(tier);
        for slot in 0..tier {
            let req_id = format!("tier-{tier}-slot-{slot:02}");
            let tag = format!("T{tier:02}S{slot:02}");
            handles.push(tokio::spawn(async move {
                let (echoed, combined) = run_sse_request(addr, &req_id, &tag).await;
                (slot, req_id, tag, echoed, combined)
            }));
        }

        for h in handles {
            let (slot, req_id, tag, echoed, combined) = h.await.unwrap();
            assert_eq!(echoed, req_id, "tier {tier} slot {slot} header id mismatch");
            let expected: String = (0..8).map(|i| format!("{tag}#{i}|")).collect();
            assert_eq!(combined, expected, "tier {tier} slot {slot} token mismatch");
            for other in 0..tier {
                if other != slot {
                    let bad = format!("T{tier:02}S{other:02}");
                    assert!(!combined.contains(&bad), "tier {tier} cross-talk {slot} <- {other}");
                }
            }
        }

        stop_poll.store(true, Ordering::Relaxed);
        let mut samples = poller.await.unwrap();
        let p95 = p95_ms(&mut samples);
        let max_ms = samples.iter().copied().fold(0.0f64, f64::max);
        assert!(
            p95 < 30.0,
            "tier {tier}: /api/status p95 exceeded 30ms ({p95:.2}ms, max={max_ms:.2}ms)"
        );
        assert_eq!(
            backend.active.load(Ordering::Relaxed),
            0,
            "tier {tier}: residual active backend streams"
        );
        eprintln!(
            "tier={tier:2} ok: peak_active={}, status_polls={}, p95_status_ms={p95:.2}, max_status_ms={max_ms:.2}",
            backend.peak_active.load(Ordering::Relaxed),
            samples.len()
        );
    }

    tx.send(true).unwrap();
    server.await.unwrap().unwrap();
}
