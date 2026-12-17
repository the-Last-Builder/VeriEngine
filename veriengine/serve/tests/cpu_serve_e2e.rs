#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

//! Pure-CPU end-to-end serving gate exercising `veriengine-serve` against in-memory `SimScheduler`
//! implementations with zero GPU dependencies.

use std::collections::{BTreeMap, VecDeque};
use std::str::FromStr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Map as JsonMap, Value as JsonValue, json};
use tokenizers::Tokenizer;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tower::ServiceExt;
use veriengine_contract::{
    Capabilities, ErrorCategory, FatalEngineError, FinishReason, History, MediaModality,
    QueuedRequest, RejectReason, RequestId, RequestLedger, Scheduler, SchedulerMetrics, SimConfig,
    SimScheduler as ContractSimScheduler, TokenOutput, spawn_scheduler,
};
use veriengine_serve::{
    ChatTemplateConfig, MediaContentItem, MediaPreprocessor, PreprocessedMedia, ServeConfig,
    ServeEngine, ServeError, TextFrontend, build_router, start_server_with_scheduler,
};

const EOS_TOKEN: &str = "<|im_end|>";

const TEST_CHAT_TEMPLATE: &str = r#"{%- if tools -%}
{{- '<|im_start|>system\n' -}}
{%- if messages[0].role == 'system' -%}{{- messages[0].content + '\n' -}}{%- endif -%}
{{- 'TOOLS:' -}}
{%- for tool in tools -%}{{- tool | tojson -}}{%- endfor -%}
{{- '<|im_end|>\n' -}}
{%- elif messages[0].role == 'system' -%}
{{- '<|im_start|>system\n' + messages[0].content + '<|im_end|>\n' -}}
{%- endif -%}
{%- for message in messages -%}
{%- if not (loop.first and message.role == 'system') -%}
{{- '<|im_start|>' + message.role + '\n' + (message.content if message.content is string else '') + '<|im_end|>\n' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- '<|im_start|>assistant\n' -}}
{%- endif -%}"#;

/// Builds a lossless 256-byte ByteLevel BPE tokenizer with special tokens in pure memory (zero
/// external files, zero HashMap imports). Every UTF-8 byte sequence round-trips cleanly and
/// multi-byte UTF-8 characters span multiple tokens, exercising incremental UTF-8 holdback.
fn build_test_tokenizer() -> Tokenizer {
    let mut vocab = JsonMap::new();
    let mut next_id = 0u32;

    let mut byte_chars = BTreeMap::<u8, char>::new();
    let mut direct = Vec::<u8>::new();
    for b in 33u8..=126 {
        direct.push(b);
    }
    for b in 161u8..=172 {
        direct.push(b);
    }
    for b in 174u8..=255 {
        direct.push(b);
    }
    for &b in &direct {
        byte_chars.insert(b, char::from(b));
    }
    let mut extra = 0u32;
    for b in 0u8..=255 {
        if let std::collections::btree_map::Entry::Vacant(entry) = byte_chars.entry(b) {
            let ch = char::from_u32(256 + extra).expect("valid unicode scalar");
            entry.insert(ch);
            extra += 1;
        }
    }

    for b in 0u8..=255 {
        let ch = byte_chars[&b];
        vocab.insert(ch.to_string(), JsonValue::from(next_id));
        next_id += 1;
    }

    let specials = [
        "<|im_start|>",
        EOS_TOKEN,
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
    ];
    let mut added_tokens = Vec::new();
    for &tok in &specials {
        let is_control = tok.starts_with("<|");
        vocab.insert(tok.to_owned(), JsonValue::from(next_id));
        added_tokens.push(json!({
            "id": next_id,
            "content": tok,
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": is_control
        }));
        next_id += 1;
    }

    let spec = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added_tokens,
        "normalizer": null,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": false
        },
        "post_processor": null,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": false
        },
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "vocab": vocab,
            "merges": []
        }
    });

    Tokenizer::from_str(&spec.to_string()).expect("valid in-memory tokenizer JSON")
}

fn build_test_frontend() -> Arc<TextFrontend> {
    let tokenizer = build_test_tokenizer();
    let eos_id = tokenizer.token_to_id(EOS_TOKEN).expect("eos token id");
    let cfg = ChatTemplateConfig {
        template: Some(TEST_CHAT_TEMPLATE.to_owned()),
        bos_token: None,
        eos_token: Some(EOS_TOKEN.to_owned()),
        eos_token_ids: vec![eos_id],
        default_enable_thinking: None,
        ..ChatTemplateConfig::default()
    };
    Arc::new(
        TextFrontend::from_tokenizer_json(
            &tokenizer.to_string(false).expect("serialize tokenizer"),
            cfg,
        )
        .expect("frontend builds"),
    )
}

struct ActiveSimSeq {
    req: QueuedRequest,
    script: VecDeque<u32>,
    emitted: usize,
    admitted: bool,
}

#[derive(Clone)]
enum SimBehavior {
    /// Emits `script_tokens` one token per step and finishes with `FinishReason::Stop`.
    Scripted(Vec<u32>),
    /// Emits `initial_tokens` one per step and then stalls indefinitely until aborted.
    StallAfter(Vec<u32>),
    /// Waits until `trigger_count` requests are active, emits one token each, then returns
    /// `FatalEngineError`.
    FatalOnceCountReached {
        trigger_count: usize,
        initial_token: u32,
        error_message: String,
    },
    /// Immediately rejects every request with `RejectReason::QueueFull`.
    AlwaysQueueFull,
}

struct SimScheduler {
    caps: Capabilities,
    behavior: SimBehavior,
    queued: VecDeque<QueuedRequest>,
    active: BTreeMap<RequestId, ActiveSimSeq>,
    recorded_requests: Arc<Mutex<Vec<QueuedRequest>>>,
    retired_aborts: Arc<AtomicUsize>,
    step_delay: Duration,
    fatal_armed: bool,
    metrics: SchedulerMetrics,
}

impl SimScheduler {
    fn new(caps: Capabilities, behavior: SimBehavior) -> Self {
        Self {
            caps,
            behavior,
            queued: VecDeque::new(),
            active: BTreeMap::new(),
            recorded_requests: Arc::new(Mutex::new(Vec::new())),
            retired_aborts: Arc::new(AtomicUsize::new(0)),
            step_delay: Duration::ZERO,
            fatal_armed: false,
            metrics: SchedulerMetrics::default(),
        }
    }

    fn with_recorded(mut self, recorded: Arc<Mutex<Vec<QueuedRequest>>>) -> Self {
        self.recorded_requests = recorded;
        self
    }

    fn with_retired_counter(mut self, counter: Arc<AtomicUsize>) -> Self {
        self.retired_aborts = counter;
        self
    }

    fn with_step_delay(mut self, delay: Duration) -> Self {
        self.step_delay = delay;
        self
    }

    fn refresh_metrics(&mut self) {
        self.metrics.queued = self.queued.len();
        self.metrics.active = self.active.len();
        self.metrics.active_pages = self.active.len();
    }
}

impl Scheduler for SimScheduler {
    fn capabilities(&self) -> Capabilities {
        self.caps.clone()
    }

    fn submit(&mut self, req: QueuedRequest) {
        self.recorded_requests
            .lock()
            .expect("recorded lock")
            .push(req.clone());
        self.queued.push_back(req);
        self.refresh_metrics();
    }

    fn step(&mut self, ledger: &mut RequestLedger) -> Result<(), FatalEngineError> {
        if !self.step_delay.is_zero() {
            std::thread::sleep(self.step_delay);
        }
        self.metrics.logical_step = self.metrics.logical_step.saturating_add(1);

        while let Some(req) = self.queued.pop_front() {
            if req.abort.is_aborted() {
                ledger.cancel(req.id).expect("ledger cancel queued");
                self.metrics.aborted_total += 1;
                self.retired_aborts.fetch_add(1, Ordering::SeqCst);
                continue;
            }
            if matches!(self.behavior, SimBehavior::AlwaysQueueFull) {
                ledger
                    .reject(req.id, RejectReason::QueueFull)
                    .expect("ledger reject");
                self.metrics.rejected_total += 1;
                continue;
            }
            let script: VecDeque<u32> = match &self.behavior {
                SimBehavior::Scripted(toks) | SimBehavior::StallAfter(toks) => {
                    toks.iter().copied().collect()
                }
                SimBehavior::FatalOnceCountReached { initial_token, .. } => {
                    VecDeque::from([*initial_token])
                }
                SimBehavior::AlwaysQueueFull => unreachable!(),
            };
            ledger.admit(req.id).expect("ledger admit");
            self.active.insert(
                req.id,
                ActiveSimSeq {
                    req,
                    script,
                    emitted: 0,
                    admitted: true,
                },
            );
        }

        let ids: Vec<RequestId> = self.active.keys().copied().collect();
        let mut to_remove = Vec::new();
        for id in ids {
            let aborted = self
                .active
                .get(&id)
                .is_some_and(|seq| seq.req.abort.is_aborted());
            if aborted {
                ledger.cancel(id).expect("ledger cancel active");
                self.metrics.aborted_total += 1;
                self.retired_aborts.fetch_add(1, Ordering::SeqCst);
                to_remove.push(id);
                continue;
            }

            let Some(seq) = self.active.get_mut(&id) else {
                continue;
            };
            assert!(seq.admitted);

            match &self.behavior {
                SimBehavior::Scripted(_) => {
                    if let Some(tok) = seq.script.pop_front() {
                        ledger
                            .emit_token(
                                id,
                                TokenOutput {
                                    token_id: tok,
                                    logprob: None,
                                },
                            )
                            .expect("emit token");
                        seq.emitted += 1;
                        if seq.emitted >= seq.req.max_tokens {
                            let reason = if seq.script.is_empty() {
                                FinishReason::Stop
                            } else {
                                FinishReason::Length
                            };
                            ledger.finish(id, reason).expect("finish");
                            self.metrics.finished_total += 1;
                            to_remove.push(id);
                        } else if seq.script.is_empty() {
                            ledger.finish(id, FinishReason::Stop).expect("finish");
                            self.metrics.finished_total += 1;
                            to_remove.push(id);
                        }
                    } else {
                        ledger.finish(id, FinishReason::Stop).expect("finish");
                        self.metrics.finished_total += 1;
                        to_remove.push(id);
                    }
                }
                SimBehavior::StallAfter(_) => {
                    if let Some(tok) = seq.script.pop_front() {
                        ledger
                            .emit_token(
                                id,
                                TokenOutput {
                                    token_id: tok,
                                    logprob: None,
                                },
                            )
                            .expect("emit token");
                        seq.emitted += 1;
                    }
                }
                SimBehavior::FatalOnceCountReached { .. } => {
                    if let Some(tok) = seq.script.pop_front() {
                        ledger
                            .emit_token(
                                id,
                                TokenOutput {
                                    token_id: tok,
                                    logprob: None,
                                },
                            )
                            .expect("emit token");
                        seq.emitted += 1;
                    }
                }
                SimBehavior::AlwaysQueueFull => {}
            }
        }

        for id in to_remove {
            self.active.remove(&id);
        }

        if let SimBehavior::FatalOnceCountReached {
            trigger_count,
            ref error_message,
            ..
        } = self.behavior
            && self.active.len() >= trigger_count
        {
            if self.fatal_armed {
                let msg = error_message.clone();
                self.refresh_metrics();
                return Err(FatalEngineError::new(ErrorCategory::CudaDriver, msg));
            }
            self.fatal_armed = true;
        }

        self.refresh_metrics();
        Ok(())
    }

    fn metrics(&self) -> SchedulerMetrics {
        self.metrics
    }
}

fn default_caps() -> Capabilities {
    Capabilities {
        supports_sampling: false,
        supports_logprobs: false,
        supports_logit_mask: false,
        max_context_tokens: 1024,
        tool_parser_hint: Some("mistral".to_owned()),
        requires_turn_boundaries: false,
        max_speculative_tokens: 0,
        supported_modalities: Vec::new(),
        batch_invariant: false,
    }
}

fn parse_sse_data_lines(body: &str) -> Vec<String> {
    body.lines()
        .filter_map(|line| {
            line.strip_prefix("data:")
                .map(|rest| rest.trim().to_owned())
        })
        .collect()
}

async fn send_json_request(
    router: &axum::Router,
    method: &str,
    uri: &str,
    payload: Option<JsonValue>,
) -> (StatusCode, String) {
    let mut builder = Request::builder().method(method).uri(uri);
    let body = if let Some(val) = payload {
        builder = builder.header("content-type", "application/json");
        Body::from(val.to_string())
    } else {
        Body::empty()
    };
    let req = builder.body(body).expect("valid request");
    let resp = router.clone().oneshot(req).await.expect("router response");
    let status = resp.status();
    let bytes = resp
        .into_body()
        .collect()
        .await
        .expect("read body")
        .to_bytes();
    (
        status,
        String::from_utf8(bytes.to_vec()).expect("utf8 body"),
    )
}

#[tokio::test]
async fn health_and_models_endpoints() {
    let frontend = build_test_frontend();
    let scheduler = SimScheduler::new(default_caps(), SimBehavior::Scripted(vec![]));
    let engine = ServeEngine::new(
        spawn_scheduler(scheduler),
        frontend,
        ServeConfig::new("reference-model-a"),
    )
    .expect("engine starts");
    let router = build_router(engine.clone());

    let (status, body) = send_json_request(&router, "GET", "/health", None).await;
    assert_eq!(status, StatusCode::OK);
    let health: JsonValue = serde_json::from_str(&body).expect("health json");
    assert_eq!(health["status"], "ok");
    assert_eq!(health["model"], "reference-model-a");

    let (status, body) = send_json_request(&router, "GET", "/v1/models", None).await;
    assert_eq!(status, StatusCode::OK);
    let models: JsonValue = serde_json::from_str(&body).expect("models json");
    assert_eq!(models["object"], "list");
    assert_eq!(models["data"][0]["id"], "reference-model-a");
    assert_eq!(models["data"][0]["owned_by"], "veriengine");

    engine.shutdown().await;
}

#[tokio::test]
async fn completions_non_streaming_sse_utf8_and_stop_trim() {
    let frontend = build_test_frontend();
    let generated_text = "Hello 世界 🚀 STOP_HERE trailing";
    let script = frontend
        .encode(generated_text, false)
        .expect("encode generated");

    let scheduler = SimScheduler::new(default_caps(), SimBehavior::Scripted(script));
    let engine = ServeEngine::new(
        spawn_scheduler(scheduler),
        frontend,
        ServeConfig::new("reference-model-a"),
    )
    .expect("engine starts");
    let router = build_router(engine.clone());

    // 1. Non-streaming completion with stop sequence trimming
    let (status, body) = send_json_request(
        &router,
        "POST",
        "/v1/completions",
        Some(json!({
            "model": "reference-model-a",
            "prompt": "Say hi",
            "max_tokens": 64,
            "stop": ["STOP_HERE"]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body: {body}");
    let resp: JsonValue = serde_json::from_str(&body).expect("completion json");
    assert_eq!(resp["object"], "text_completion");
    assert_eq!(resp["choices"][0]["text"], "Hello 世界 🚀 ");
    assert_eq!(resp["choices"][0]["finish_reason"], "stop");
    assert_eq!(resp["choices"][0]["matched_stop"], "STOP_HERE");
    assert!(resp["usage"]["prompt_tokens"].as_u64().unwrap_or(0) > 0);
    assert!(resp["usage"]["completion_tokens"].as_u64().unwrap_or(0) > 0);

    // 2. Streaming SSE completion with multi-byte UTF-8, stop holdback, and usage chunk
    let (status, sse_body) = send_json_request(
        &router,
        "POST",
        "/v1/completions",
        Some(json!({
            "model": "reference-model-a",
            "prompt": "Say hi",
            "max_tokens": 64,
            "stop": ["STOP_HERE"],
            "stream": true,
            "stream_options": { "include_usage": true }
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body: {sse_body}");
    let events = parse_sse_data_lines(&sse_body);
    assert_eq!(events.last().map(String::as_str), Some("[DONE]"));

    let mut assembled = String::new();
    let mut saw_finish = false;
    let mut saw_usage = false;
    for event in &events[..events.len() - 1] {
        let chunk: JsonValue = serde_json::from_str(event).expect("sse json");
        if let Some(choices) = chunk["choices"].as_array()
            && !choices.is_empty()
        {
            if let Some(t) = choices[0]["text"].as_str() {
                assert!(!t.contains('\u{FFFD}'), "UTF-8 replacement leaked: {t:?}");
                assembled.push_str(t);
            }
            if choices[0]["finish_reason"].as_str() == Some("stop") {
                saw_finish = true;
            }
        }
        if chunk.get("usage").is_some_and(|u| !u.is_null()) {
            saw_usage = true;
            assert!(chunk["usage"]["total_tokens"].as_u64().unwrap_or(0) > 0);
        }
    }
    assert_eq!(assembled, "Hello 世界 🚀 ");
    assert!(saw_finish, "missing finish_reason chunk");
    assert!(saw_usage, "missing stream_options usage chunk");

    engine.shutdown().await;
}

#[tokio::test]
async fn chat_completions_multi_turn_history_boundary() {
    let frontend = build_test_frontend();
    let eos_id = frontend.token_to_id(EOS_TOKEN).expect("eos id");
    let mut script = frontend.encode("Third answer", false).expect("encode");
    script.push(eos_id);

    let recorded = Arc::new(Mutex::new(Vec::<QueuedRequest>::new()));
    let mut boundary_caps = default_caps();
    boundary_caps.requires_turn_boundaries = true;
    let scheduler = SimScheduler::new(boundary_caps, SimBehavior::Scripted(script))
        .with_recorded(Arc::clone(&recorded));
    let engine = ServeEngine::new(
        spawn_scheduler(scheduler),
        Arc::clone(&frontend),
        ServeConfig::new("reference-model-a"),
    )
    .expect("engine starts");
    let router = build_router(engine.clone());

    let (status, body) = send_json_request(
        &router,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "reference-model-a",
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": [{"type": "text", "text": "Turn 1"}]},
                {"role": "assistant", "content": "Reply 1"},
                {"role": "user", "content": "Turn 2"},
                {"role": "assistant", "content": "Reply 2"},
                {"role": "user", "content": "Turn 3"}
            ],
            "max_tokens": 32
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body: {body}");
    let resp: JsonValue = serde_json::from_str(&body).expect("chat json");
    assert_eq!(resp["choices"][0]["message"]["content"], "Third answer");
    assert_eq!(resp["choices"][0]["finish_reason"], "stop");

    {
        let captured = recorded.lock().expect("lock");
        assert_eq!(captured.len(), 1);
        let req = &captured[0];
        match &req.history {
            History::Boundary { turn_end_tokens } => {
                assert_eq!(
                    turn_end_tokens.len(),
                    2,
                    "expected 2 prior assistant turn boundaries, got {turn_end_tokens:?}"
                );
                let b1 = turn_end_tokens[0];
                let b2 = turn_end_tokens[1];
                assert!(b1 > 0 && b1 < b2 && b2 < req.prompt_tokens.len());
                let prefix1 = frontend
                    .detokenize(&req.prompt_tokens[..b1], false)
                    .expect("detok prefix1");
                let prefix2 = frontend
                    .detokenize(&req.prompt_tokens[..b2], false)
                    .expect("detok prefix2");
                assert!(
                    prefix1.ends_with("Reply 1<|im_end|>\n"),
                    "prefix1: {prefix1:?}"
                );
                assert!(
                    prefix2.ends_with("Reply 2<|im_end|>\n"),
                    "prefix2: {prefix2:?}"
                );
            }
            History::Flat => panic!("expected History::Boundary for multi-turn chat"),
        }
    }

    engine.shutdown().await;

    // Pure paged-KV engines (`requires_turn_boundaries == false`) skip prefix boundary
    // re-rendering and emit `History::Flat`.
    let flat_recorded = Arc::new(Mutex::new(Vec::<QueuedRequest>::new()));
    let mut flat_script = frontend.encode("Flat answer", false).expect("encode");
    flat_script.push(eos_id);
    let flat_sched = SimScheduler::new(default_caps(), SimBehavior::Scripted(flat_script))
        .with_recorded(Arc::clone(&flat_recorded));
    let flat_engine = ServeEngine::new(
        spawn_scheduler(flat_sched),
        frontend,
        ServeConfig::new("reference-model-flat"),
    )
    .expect("flat engine starts");
    let flat_router = build_router(flat_engine.clone());
    let (flat_status, flat_body) = send_json_request(
        &flat_router,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "reference-model-flat",
            "messages": [
                {"role": "user", "content": "Turn 1"},
                {"role": "assistant", "content": "Reply 1"},
                {"role": "user", "content": "Turn 2"}
            ],
            "max_tokens": 16
        })),
    )
    .await;
    assert_eq!(flat_status, StatusCode::OK, "body: {flat_body}");
    {
        let flat_captured = flat_recorded.lock().expect("lock");
        assert_eq!(flat_captured.len(), 1);
        assert_eq!(flat_captured[0].history, History::Flat);
    }
    flat_engine.shutdown().await;
}

#[tokio::test]
async fn chat_streaming_and_complete_reasoning_plus_tool_calls() {
    let frontend = build_test_frontend();
    let eos_id = frontend.token_to_id(EOS_TOKEN).expect("eos id");
    let full_output = concat!(
        "<think>Need current temperature for Tokyo.</think>",
        "Checking weather now.",
        "[TOOL_CALLS] [{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Tokyo\", \"unit\": \"celsius\"}}]"
    );
    let mut script = frontend.encode(full_output, false).expect("encode");
    script.push(eos_id);

    let scheduler = SimScheduler::new(default_caps(), SimBehavior::Scripted(script));
    let mut cfg = ServeConfig::new("reference-model-a");
    cfg.reasoning_parser = Some("base".to_owned());
    // Leave cfg.tool_parser = None so Capabilities::tool_parser_hint ("mistral") is exercised.

    let engine =
        ServeEngine::new(spawn_scheduler(scheduler), frontend, cfg).expect("engine starts");
    let router = build_router(engine.clone());

    let tools_json = json!([{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Fetch weather for a city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string"}
                },
                "required": ["city"]
            }
        }
    }]);

    // 1. Streaming SSE reasoning + tool call round-trip
    let (status, sse_body) = send_json_request(
        &router,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "reference-model-a",
            "messages": [{"role": "user", "content": "Weather in Tokyo?"}],
            "tools": tools_json,
            "max_tokens": 256,
            "stream": true,
            "stream_options": {"include_usage": true}
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body: {sse_body}");
    let events = parse_sse_data_lines(&sse_body);
    assert_eq!(events.last().map(String::as_str), Some("[DONE]"));

    let mut reasoning_acc = String::new();
    let mut content_acc = String::new();
    let mut tool_id: Option<String> = None;
    let mut tool_name = String::new();
    let mut tool_args = String::new();
    let mut final_finish_reason: Option<String> = None;
    let mut saw_role = false;

    for event in &events[..events.len() - 1] {
        let chunk: JsonValue = serde_json::from_str(event).expect("sse json");
        let Some(choices) = chunk["choices"].as_array() else {
            continue;
        };
        if choices.is_empty() {
            continue;
        }
        let delta = &choices[0]["delta"];
        if delta.get("role").and_then(JsonValue::as_str) == Some("assistant") {
            saw_role = true;
        }
        if let Some(r) = delta.get("reasoning_content").and_then(JsonValue::as_str) {
            reasoning_acc.push_str(r);
        }
        if let Some(c) = delta.get("content").and_then(JsonValue::as_str) {
            content_acc.push_str(c);
        }
        if let Some(calls) = delta.get("tool_calls").and_then(JsonValue::as_array) {
            for call in calls {
                assert_eq!(call["index"], 0);
                if let Some(id) = call.get("id").and_then(JsonValue::as_str) {
                    tool_id = Some(id.to_owned());
                    assert_eq!(call["type"], "function");
                }
                if let Some(name) = call["function"].get("name").and_then(JsonValue::as_str) {
                    tool_name.push_str(name);
                }
                if let Some(args) = call["function"]
                    .get("arguments")
                    .and_then(JsonValue::as_str)
                {
                    tool_args.push_str(args);
                }
            }
        }
        if let Some(fr) = choices[0]["finish_reason"].as_str() {
            final_finish_reason = Some(fr.to_owned());
        }
    }

    assert!(saw_role, "expected initial assistant role delta");
    assert_eq!(reasoning_acc, "Need current temperature for Tokyo.");
    assert_eq!(content_acc, "Checking weather now.");
    assert!(tool_id.as_deref().is_some_and(|id| id.starts_with("call_")));
    assert_eq!(tool_name, "get_weather");
    let parsed_args: JsonValue = serde_json::from_str(&tool_args).expect("valid tool args json");
    assert_eq!(parsed_args, json!({"city": "Tokyo", "unit": "celsius"}));
    assert_eq!(final_finish_reason.as_deref(), Some("tool_calls"));

    // 2. Non-streaming reasoning + tool call round-trip
    let (status, body) = send_json_request(
        &router,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "reference-model-a",
            "messages": [{"role": "user", "content": "Weather in Tokyo?"}],
            "tools": tools_json,
            "max_tokens": 256,
            "stream": false
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body: {body}");
    let resp: JsonValue = serde_json::from_str(&body).expect("non-stream json");
    assert_eq!(
        resp["choices"][0]["message"]["reasoning_content"],
        "Need current temperature for Tokyo."
    );
    assert_eq!(
        resp["choices"][0]["message"]["content"],
        "Checking weather now."
    );
    assert_eq!(resp["choices"][0]["finish_reason"], "tool_calls");
    let non_stream_call = &resp["choices"][0]["message"]["tool_calls"][0];
    assert_eq!(non_stream_call["type"], "function");
    assert_eq!(non_stream_call["function"]["name"], "get_weather");
    let non_stream_args: JsonValue = serde_json::from_str(
        non_stream_call["function"]["arguments"]
            .as_str()
            .expect("arguments string"),
    )
    .expect("valid json args");
    assert_eq!(non_stream_args, json!({"city": "Tokyo", "unit": "celsius"}));

    engine.shutdown().await;
}

#[tokio::test]
async fn unsupported_capabilities_rejected_upfront_http_400() {
    let frontend = build_test_frontend();
    let caps = Capabilities {
        supports_sampling: false,
        supports_logprobs: false,
        supports_logit_mask: false,
        max_context_tokens: 64,
        tool_parser_hint: None,
        requires_turn_boundaries: false,
        max_speculative_tokens: 0,
        supported_modalities: Vec::new(),
        batch_invariant: false,
    };
    let recorded = Arc::new(Mutex::new(Vec::<QueuedRequest>::new()));
    let scheduler =
        SimScheduler::new(caps, SimBehavior::Scripted(vec![])).with_recorded(Arc::clone(&recorded));
    let engine = ServeEngine::new(
        spawn_scheduler(scheduler),
        frontend,
        ServeConfig::new("reference-model-a"),
    )
    .expect("engine starts");
    let router = build_router(engine.clone());

    let cases: Vec<(&str, JsonValue, &str)> = vec![
        (
            "/v1/chat/completions",
            json!({
                "model": "reference-model-a",
                "messages": [{"role": "user", "content": "hi"}],
                "logit_mask": [1, 2, 3],
                "stream": true
            }),
            "unsupported_logit_mask",
        ),
        (
            "/v1/chat/completions",
            json!({
                "model": "reference-model-a",
                "messages": [{"role": "user", "content": "hi"}],
                "response_format": {"type": "json_object"}
            }),
            "unsupported_logit_mask",
        ),
        (
            "/v1/chat/completions",
            json!({
                "model": "reference-model-a",
                "messages": [{"role": "user", "content": "hi"}],
                "regex": "[0-9]+"
            }),
            "unsupported_logit_mask",
        ),
        (
            "/v1/chat/completions",
            json!({
                "model": "reference-model-a",
                "messages": [{"role": "user", "content": "hi"}],
                "logprobs": true
            }),
            "unsupported_logprobs",
        ),
        (
            "/v1/chat/completions",
            json!({
                "model": "reference-model-a",
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": 0.7
            }),
            "unsupported_sampling",
        ),
        (
            "/v1/chat/completions",
            json!({
                "model": "reference-model-a",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 500
            }),
            "context_length_exceeded",
        ),
        (
            "/v1/completions",
            json!({
                "model": "reference-model-a",
                "prompt": "",
                "max_tokens": 8
            }),
            "empty_prompt",
        ),
        (
            "/v1/chat/completions",
            json!({
                "model": "reference-model-a",
                "messages": [{"role": "user", "content": "hi"}],
                "logit_bias": {"1": 5.0}
            }),
            "unsupported_logit_bias",
        ),
        (
            "/v1/chat/completions",
            json!({
                "model": "reference-model-a",
                "messages": [{"role": "user", "content": "hi"}],
                "n": 2
            }),
            "unsupported_n",
        ),
    ];

    for (uri, payload, expected_code) in cases {
        let (status, body) = send_json_request(&router, "POST", uri, Some(payload.clone())).await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "expected 400 for {payload}, got {status}: {body}"
        );
        let err: JsonValue = serde_json::from_str(&body).expect("error json");
        assert_eq!(err["error"]["type"], "invalid_request_error");
        assert_eq!(
            err["error"]["code"], expected_code,
            "unexpected code for {payload}: {body}"
        );
    }

    assert!(
        recorded.lock().expect("lock").is_empty(),
        "rejected requests must never reach the scheduler"
    );

    engine.shutdown().await;
}

#[tokio::test]
async fn client_disconnect_triggers_abort_and_retire_zero_leak() {
    let frontend = build_test_frontend();
    let initial = frontend.encode("Hi", false).expect("encode");
    let retired_aborts = Arc::new(AtomicUsize::new(0));
    let scheduler = SimScheduler::new(default_caps(), SimBehavior::StallAfter(initial))
        .with_retired_counter(Arc::clone(&retired_aborts));

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral port");
    let server = start_server_with_scheduler(
        listener,
        scheduler,
        frontend,
        ServeConfig::new("reference-model-a"),
    )
    .expect("start server");

    let addr = server.addr();
    let body = json!({
        "model": "reference-model-a",
        "messages": [{"role": "user", "content": "stream forever"}],
        "max_tokens": 128,
        "stream": true
    })
    .to_string();
    let raw_http = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );

    let mut stream = TcpStream::connect(addr).await.expect("connect");
    stream
        .write_all(raw_http.as_bytes())
        .await
        .expect("write request");

    // Read until we observe the first SSE data frame, proving the request is actively admitted.
    let mut received = String::new();
    let mut buf = [0u8; 1024];
    let deadline = Instant::now() + Duration::from_secs(2);
    while Instant::now() < deadline {
        let n = tokio::time::timeout(Duration::from_millis(500), stream.read(&mut buf))
            .await
            .expect("read timeout")
            .expect("read ok");
        assert!(n > 0, "unexpected early EOF before first SSE event");
        received.push_str(&String::from_utf8_lossy(&buf[..n]));
        if received.contains("data:") {
            break;
        }
    }
    assert!(received.contains("200 OK"), "response header: {received}");
    assert!(received.contains("data:"), "expected SSE chunk: {received}");

    // Drop the client TCP connection abruptly mid-stream.
    drop(stream);

    // Wait for abort -> retire to settle completely with zero live/active resources.
    let retire_deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let metrics = server.metrics();
        if retired_aborts.load(Ordering::SeqCst) >= 1
            && metrics.active == 0
            && metrics.queued == 0
            && metrics.aborted_total >= 1
        {
            break;
        }
        assert!(
            Instant::now() < retire_deadline,
            "client disconnect did not retire request cleanly; metrics={metrics:?}, retired={}",
            retired_aborts.load(Ordering::SeqCst)
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    server.shutdown().await.expect("clean shutdown");
}

async fn send_raw_tcp_http(addr: std::net::SocketAddr, path: &str, body: &str) -> String {
    let raw_http = format!(
        "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let mut stream = TcpStream::connect(addr).await.expect("connect");
    stream
        .write_all(raw_http.as_bytes())
        .await
        .expect("write request");
    let mut resp = Vec::new();
    stream.read_to_end(&mut resp).await.expect("read full resp");
    String::from_utf8_lossy(&resp).into_owned()
}

#[tokio::test]
async fn fatal_engine_error_settles_all_clients_within_one_second_and_shuts_down() {
    let frontend = build_test_frontend();
    let tok_a = frontend.encode("A", false).expect("encode")[0];

    let scheduler = SimScheduler::new(
        default_caps(),
        SimBehavior::FatalOnceCountReached {
            trigger_count: 2,
            initial_token: tok_a,
            error_message: "injected hardware fault".to_owned(),
        },
    )
    .with_step_delay(Duration::from_millis(15));

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral port");
    let server = start_server_with_scheduler(
        listener,
        scheduler,
        frontend,
        ServeConfig::new("reference-model-a"),
    )
    .expect("start server");
    let addr = server.addr();

    let non_stream_body = json!({
        "model": "reference-model-a",
        "messages": [{"role": "user", "content": "req 1"}],
        "max_tokens": 32,
        "stream": false
    })
    .to_string();
    let stream_body = json!({
        "model": "reference-model-a",
        "messages": [{"role": "user", "content": "req 2"}],
        "max_tokens": 32,
        "stream": true
    })
    .to_string();

    let started = Instant::now();
    let non_stream_task = tokio::spawn(async move {
        send_raw_tcp_http(addr, "/v1/chat/completions", &non_stream_body).await
    });
    let stream_task =
        tokio::spawn(
            async move { send_raw_tcp_http(addr, "/v1/chat/completions", &stream_body).await },
        );

    let (non_stream_resp, stream_resp, server_exit) =
        tokio::time::timeout(Duration::from_secs(1), async {
            let r1 = non_stream_task.await.expect("non-stream join");
            let r2 = stream_task.await.expect("stream join");
            let exit = server.wait().await;
            (r1, r2, exit)
        })
        .await
        .expect("fatal error settlement and server shutdown must complete within 1 second");

    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_secs(1),
        "settlement took too long: {elapsed:?}"
    );
    assert!(server_exit.is_ok(), "server exit error: {server_exit:?}");

    assert!(
        non_stream_resp.starts_with("HTTP/1.1 500"),
        "expected HTTP 500 for non-streaming client, got: {non_stream_resp}"
    );
    assert!(
        non_stream_resp.contains("injected hardware fault"),
        "expected fatal error message in non-streaming body: {non_stream_resp}"
    );

    assert!(
        stream_resp.starts_with("HTTP/1.1 200"),
        "expected SSE 200 header before mid-stream fault, got: {stream_resp}"
    );
    assert!(
        stream_resp.contains("injected hardware fault"),
        "expected fatal error payload in SSE stream: {stream_resp}"
    );
    assert!(
        stream_resp.contains("\"server_error\""),
        "expected server_error envelope in SSE stream: {stream_resp}"
    );
}

#[tokio::test]
async fn queue_full_returns_429_and_unknown_parsers_fail_fast() {
    let frontend = build_test_frontend();

    // 1. Unknown parser fails fast at ServeEngine construction.
    let mut bad_cfg = ServeConfig::new("reference-model-a");
    bad_cfg.reasoning_parser = Some("nonexistent_reasoning_parser".to_owned());
    let bad_sched = SimScheduler::new(default_caps(), SimBehavior::Scripted(vec![]));
    let err = match ServeEngine::new(spawn_scheduler(bad_sched), Arc::clone(&frontend), bad_cfg) {
        Ok(_) => panic!("expected config error for unknown reasoning parser"),
        Err(err) => err,
    };
    assert!(matches!(err, ServeError::Config(_)), "got {err:?}");

    // 2. Runtime QueueFull rejection maps to HTTP 429 Too Many Requests.
    let scheduler = SimScheduler::new(default_caps(), SimBehavior::AlwaysQueueFull);
    let engine = ServeEngine::new(
        spawn_scheduler(scheduler),
        frontend,
        ServeConfig::new("reference-model-a"),
    )
    .expect("engine starts");
    let router = build_router(engine.clone());

    let (status, body) = send_json_request(
        &router,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "reference-model-a",
            "messages": [{"role": "user", "content": "overloaded"}],
            "max_tokens": 8
        })),
    )
    .await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "body: {body}");
    let parsed: JsonValue = serde_json::from_str(&body).expect("429 json");
    assert_eq!(parsed["error"]["code"], "queue_full");
    engine.shutdown().await;
}

#[tokio::test]
async fn contract_sim_scheduler_end_to_end_chat_and_completions() {
    let frontend = build_test_frontend();
    let cfg = SimConfig {
        capabilities: Capabilities {
            supports_sampling: true,
            supports_logprobs: false,
            supports_logit_mask: false,
            max_context_tokens: 256,
            tool_parser_hint: None,
            requires_turn_boundaries: false,
            max_speculative_tokens: 0,
            supported_modalities: Vec::new(),
            batch_invariant: false,
        },
        max_active_batch: 4,
        max_queue_depth: 16,
        vocab_size: 256,
        stop_token: None,
        fail_at_step: None,
    };
    let engine = ServeEngine::new(
        spawn_scheduler(ContractSimScheduler::new(cfg)),
        frontend,
        ServeConfig::new("contract-sim"),
    )
    .expect("engine starts");
    let router = build_router(engine.clone());

    // Deterministic greedy generation produces identical outputs on repeated calls.
    let payload = json!({
        "model": "contract-sim",
        "messages": [{"role": "user", "content": "deterministic prompt"}],
        "temperature": 0.0,
        "max_tokens": 12
    });
    let (s1, b1) = send_json_request(
        &router,
        "POST",
        "/v1/chat/completions",
        Some(payload.clone()),
    )
    .await;
    let (s2, b2) = send_json_request(&router, "POST", "/v1/chat/completions", Some(payload)).await;
    assert_eq!(s1, StatusCode::OK, "body: {b1}");
    assert_eq!(s2, StatusCode::OK, "body: {b2}");
    let r1: JsonValue = serde_json::from_str(&b1).expect("r1 json");
    let r2: JsonValue = serde_json::from_str(&b2).expect("r2 json");
    assert_eq!(
        r1["choices"][0]["message"]["content"],
        r2["choices"][0]["message"]["content"]
    );
    assert_eq!(r1["choices"][0]["finish_reason"], "length");
    assert_eq!(r1["usage"]["completion_tokens"], 12);

    engine.shutdown().await;
}

#[tokio::test]
async fn non_stream_returns_500_when_scheduler_closes_stream_without_terminal() {
    struct AbruptExitScheduler {
        caps: Capabilities,
        pending: VecDeque<QueuedRequest>,
        emitted_partial: bool,
    }

    impl Scheduler for AbruptExitScheduler {
        fn capabilities(&self) -> Capabilities {
            self.caps.clone()
        }

        fn submit(&mut self, req: QueuedRequest) {
            self.pending.push_back(req);
        }

        fn step(&mut self, ledger: &mut RequestLedger) -> Result<(), FatalEngineError> {
            if self.emitted_partial {
                panic!("simulated abrupt scheduler thread termination");
            }
            if let Some(req) = self.pending.pop_front() {
                let id = req.id;
                ledger.admit(id).expect("admit");
                ledger
                    .emit_token(
                        id,
                        TokenOutput {
                            token_id: u32::from(b'A'),
                            logprob: None,
                        },
                    )
                    .expect("emit partial token");
                self.emitted_partial = true;
            }
            Ok(())
        }

        fn metrics(&self) -> SchedulerMetrics {
            SchedulerMetrics::default()
        }
    }

    let frontend = build_test_frontend();
    for (path, payload) in [
        (
            "/v1/completions",
            json!({
                "model": "abrupt-sim",
                "prompt": "hi",
                "max_tokens": 8
            }),
        ),
        (
            "/v1/chat/completions",
            json!({
                "model": "abrupt-sim",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 8
            }),
        ),
    ] {
        let sched = AbruptExitScheduler {
            caps: default_caps(),
            pending: VecDeque::new(),
            emitted_partial: false,
        };
        let engine = ServeEngine::new(
            spawn_scheduler(sched),
            Arc::clone(&frontend),
            ServeConfig::new("abrupt-sim"),
        )
        .expect("engine starts");
        let router = build_router(engine.clone());

        let (status, body) = send_json_request(&router, "POST", path, Some(payload)).await;
        assert_eq!(
            status,
            StatusCode::INTERNAL_SERVER_ERROR,
            "{path} unexpectedly succeeded with body: {body}"
        );
        let parsed: JsonValue = serde_json::from_str(&body).expect("500 json");
        assert!(
            parsed["error"]["message"]
                .as_str()
                .unwrap_or("")
                .contains("closed stream unexpectedly"),
            "unexpected error body for {path}: {body}"
        );
        engine.shutdown().await;
    }
}

#[tokio::test]
async fn body_limit_accepts_over_2mib_payload_and_enforces_configured_cap() {
    let frontend = build_test_frontend();
    let eos_id = frontend.token_to_id(EOS_TOKEN).expect("eos id");

    // 1. Default 64 MiB limit accepts a >2.5 MiB JSON request body without 413 Payload Too Large
    //    (Axum's built-in 2 MiB default would reject this before reaching our handler).
    let mut big_caps = default_caps();
    big_caps.max_context_tokens = 128;
    let engine = ServeEngine::new(
        spawn_scheduler(SimScheduler::new(
            big_caps,
            SimBehavior::Scripted(vec![eos_id]),
        )),
        Arc::clone(&frontend),
        ServeConfig::new("large-body-model"),
    )
    .expect("engine starts");
    let router = build_router(engine.clone());

    let large_text = "a".repeat(2_500_000);
    let (status, body) = send_json_request(
        &router,
        "POST",
        "/v1/completions",
        Some(json!({
            "model": "large-body-model",
            "prompt": large_text,
            "max_tokens": 1
        })),
    )
    .await;
    // Prompt exceeds 128-token context cap -> handler ran and returned 400 (NOT 413!).
    assert_eq!(status, StatusCode::BAD_REQUEST, "body: {body}");
    let parsed: JsonValue = serde_json::from_str(&body).expect("400 json");
    assert_eq!(parsed["error"]["code"], "context_length_exceeded");
    engine.shutdown().await;

    // 2. Custom tight max_body_bytes enforces 413 Payload Too Large cleanly.
    let mut small_cfg = ServeConfig::new("small-body-model");
    small_cfg.max_body_bytes = 256;
    let tight_engine = ServeEngine::new(
        spawn_scheduler(SimScheduler::new(
            default_caps(),
            SimBehavior::Scripted(vec![eos_id]),
        )),
        frontend,
        small_cfg,
    )
    .expect("tight engine starts");
    let tight_router = build_router(tight_engine.clone());
    let (tight_status, _) = send_json_request(
        &tight_router,
        "POST",
        "/v1/completions",
        Some(json!({
            "model": "small-body-model",
            "prompt": "x".repeat(512),
            "max_tokens": 1
        })),
    )
    .await;
    assert_eq!(tight_status, StatusCode::PAYLOAD_TOO_LARGE);
    tight_engine.shutdown().await;
}

#[tokio::test]
async fn chat_reasoning_effort_and_multiturn_tool_call_arguments_reach_template() {
    let tpl = r#"{%- if reasoning_effort is defined and reasoning_effort is not none -%}
{%- if reasoning_effort is string -%}EFF_STR:{{ reasoning_effort }};
{%- else -%}EFF_NUM:{{ reasoning_effort }};
{%- endif -%}
{%- endif -%}
{%- for m in messages -%}
{{ m.role }}:{{ m.content if m.content is string else '' }};
{%- if m.tool_calls -%}
{%- for tc in m.tool_calls -%}
{%- if tc.function.arguments is string -%}{{ raise_exception("arguments must be mapping") }}{%- endif -%}
{%- if tc.function.arguments is not mapping -%}{{ raise_exception("arguments must be object") }}{%- endif -%}
CALL:{{ tc.function.name }}={{ tc.function.arguments | tojson(sort_keys=true, separators=(',', ':')) }};
{%- endfor -%}
{%- endif -%}
{%- endfor -%}"#;

    let tokenizer = build_test_tokenizer();
    let eos_id = tokenizer.token_to_id(EOS_TOKEN).expect("eos id");
    let frontend = Arc::new(
        TextFrontend::from_tokenizer_json(
            &tokenizer.to_string(false).expect("serialize tokenizer"),
            ChatTemplateConfig {
                template: Some(tpl.to_owned()),
                eos_token: Some(EOS_TOKEN.to_owned()),
                eos_token_ids: vec![eos_id],
                ..ChatTemplateConfig::default()
            },
        )
        .expect("frontend builds"),
    );

    let recorded = Arc::new(Mutex::new(Vec::<QueuedRequest>::new()));
    let sched = SimScheduler::new(default_caps(), SimBehavior::Scripted(vec![eos_id]))
        .with_recorded(Arc::clone(&recorded));
    let engine = ServeEngine::new(
        spawn_scheduler(sched),
        Arc::clone(&frontend),
        ServeConfig::new("effort-model"),
    )
    .expect("engine starts");
    let router = build_router(engine.clone());

    // 1. Named string reasoning_effort ("low") reaches template.
    let (s1, b1) = send_json_request(
        &router,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "effort-model",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "low",
            "max_tokens": 4
        })),
    )
    .await;
    assert_eq!(s1, StatusCode::OK, "body: {b1}");

    // 2. Numeric reasoning_effort (0.2) is restored to JSON number for templates expecting numbers.
    let (s2, b2) = send_json_request(
        &router,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "effort-model",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": 0.2,
            "max_tokens": 4
        })),
    )
    .await;
    assert_eq!(s2, StatusCode::OK, "body: {b2}");

    // 3. Multi-turn OpenAI tool_calls JSON string arguments are canonicalized into a mapping.
    let (s3, b3) = send_json_request(
        &router,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "effort-model",
            "messages": [
                {"role": "user", "content": "find docs"},
                {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "search", "arguments": "{\"b\":2,\"a\":1}"}
                    }]
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "ok"}
            ],
            "max_tokens": 4
        })),
    )
    .await;
    assert_eq!(s3, StatusCode::OK, "body: {b3}");

    {
        let reqs = recorded.lock().expect("recorded lock");
        assert_eq!(reqs.len(), 3);
        let p0 = frontend.detokenize(&reqs[0].prompt_tokens, false).unwrap();
        let p1 = frontend.detokenize(&reqs[1].prompt_tokens, false).unwrap();
        let p2 = frontend.detokenize(&reqs[2].prompt_tokens, false).unwrap();
        assert!(p0.starts_with("EFF_STR:low;"), "unexpected p0: {p0}");
        assert!(p1.starts_with("EFF_NUM:0.2;"), "unexpected p1: {p1}");
        assert!(
            p2.contains(r#"CALL:search={"a":1,"b":2};"#),
            "unexpected p2: {p2}"
        );
    }
    engine.shutdown().await;
}

#[tokio::test]
async fn eos_stop_token_flushes_pending_stop_prefix_in_non_stream_and_sse() {
    let frontend = build_test_frontend();
    let eos_id = frontend.token_to_id(EOS_TOKEN).expect("eos id");
    let mut script = frontend.encode("HelFO", false).expect("encode HelFO");
    script.push(eos_id);

    let engine = ServeEngine::new(
        spawn_scheduler(SimScheduler::new(
            default_caps(),
            SimBehavior::Scripted(script),
        )),
        Arc::clone(&frontend),
        ServeConfig::new("stop-flush-model"),
    )
    .expect("engine starts");
    let router = build_router(engine.clone());

    // 1. Non-stream /v1/completions: "FO" is a partial prefix of stop "FOO" right before EOS.
    let (s1, b1) = send_json_request(
        &router,
        "POST",
        "/v1/completions",
        Some(json!({
            "model": "stop-flush-model",
            "prompt": "p",
            "stop": ["FOO"],
            "max_tokens": 16,
            "stream": false
        })),
    )
    .await;
    assert_eq!(s1, StatusCode::OK, "body: {b1}");
    let r1: JsonValue = serde_json::from_str(&b1).unwrap();
    assert_eq!(r1["choices"][0]["text"], "HelFO");
    assert_eq!(r1["choices"][0]["finish_reason"], "stop");
    assert_eq!(r1["choices"][0]["matched_stop"], eos_id);

    // 2. SSE /v1/completions: must also flush "FO" before final chunk.
    let (s2, b2) = send_json_request(
        &router,
        "POST",
        "/v1/completions",
        Some(json!({
            "model": "stop-flush-model",
            "prompt": "p",
            "stop": ["FOO"],
            "max_tokens": 16,
            "stream": true
        })),
    )
    .await;
    assert_eq!(s2, StatusCode::OK, "body: {b2}");
    let mut comp_sse_text = String::new();
    for line in parse_sse_data_lines(&b2) {
        if line == "[DONE]" {
            continue;
        }
        let frame: JsonValue = serde_json::from_str(&line).expect("sse json");
        if let Some(t) = frame["choices"][0]["text"].as_str() {
            comp_sse_text.push_str(t);
        }
    }
    assert_eq!(comp_sse_text, "HelFO");

    // 3. Non-stream /v1/chat/completions.
    let (s3, b3) = send_json_request(
        &router,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "stop-flush-model",
            "messages": [{"role": "user", "content": "hi"}],
            "stop": ["FOO"],
            "max_tokens": 16,
            "stream": false
        })),
    )
    .await;
    assert_eq!(s3, StatusCode::OK, "body: {b3}");
    let r3: JsonValue = serde_json::from_str(&b3).unwrap();
    assert_eq!(r3["choices"][0]["message"]["content"], "HelFO");
    assert_eq!(r3["choices"][0]["matched_stop"], eos_id);

    // 4. SSE /v1/chat/completions.
    let (s4, b4) = send_json_request(
        &router,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "stop-flush-model",
            "messages": [{"role": "user", "content": "hi"}],
            "stop": ["FOO"],
            "max_tokens": 16,
            "stream": true
        })),
    )
    .await;
    assert_eq!(s4, StatusCode::OK, "body: {b4}");
    let mut chat_sse_text = String::new();
    for line in parse_sse_data_lines(&b4) {
        if line == "[DONE]" {
            continue;
        }
        let frame: JsonValue = serde_json::from_str(&line).expect("sse json");
        if let Some(c) = frame["choices"][0]["delta"]["content"].as_str() {
            chat_sse_text.push_str(c);
        }
    }
    assert_eq!(chat_sse_text, "HelFO");
    engine.shutdown().await;
}

#[tokio::test]
async fn tool_parser_special_token_markers_preserved_without_reasoning_parser() {
    // Build a tokenizer where `[TOOL_CALLS]` is marked `special: true` so default
    // `skip_special_tokens=true` would strip it unless `tool_requires_special_tokens()` triggers.
    let base_tok = build_test_tokenizer();
    let mut spec: JsonValue =
        serde_json::from_str(&base_tok.to_string(false).expect("serialize tokenizer"))
            .expect("parse tokenizer json");
    let next_id = spec["model"]["vocab"].as_object().expect("vocab map").len() as u64;
    spec["model"]["vocab"]
        .as_object_mut()
        .expect("vocab map")
        .insert("[TOOL_CALLS]".to_owned(), JsonValue::from(next_id));
    spec["added_tokens"]
        .as_array_mut()
        .expect("added_tokens array")
        .push(json!({
            "id": next_id,
            "content": "[TOOL_CALLS]",
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true
        }));
    let special_tok = Tokenizer::from_str(&spec.to_string()).expect("rebuild tokenizer");
    let eos_id = special_tok.token_to_id(EOS_TOKEN).expect("eos id");
    let frontend = Arc::new(
        TextFrontend::from_tokenizer_json(
            &special_tok.to_string(false).expect("serialize tokenizer"),
            ChatTemplateConfig {
                template: Some(TEST_CHAT_TEMPLATE.to_owned()),
                eos_token: Some(EOS_TOKEN.to_owned()),
                eos_token_ids: vec![eos_id],
                ..ChatTemplateConfig::default()
            },
        )
        .expect("frontend builds"),
    );

    let mut script = frontend
        .encode(
            r#"[TOOL_CALLS] [{"name":"lookup","arguments":{"k":"v"}}]"#,
            false,
        )
        .expect("encode tool call");
    script.push(eos_id);

    let mut cfg = ServeConfig::new("special-tool-model");
    cfg.reasoning_parser = None;
    cfg.tool_parser = Some("mistral".to_owned());
    let engine = ServeEngine::new(
        spawn_scheduler(SimScheduler::new(
            default_caps(),
            SimBehavior::Scripted(script),
        )),
        Arc::clone(&frontend),
        cfg,
    )
    .expect("engine starts");
    assert!(engine.tool_requires_special_tokens());
    let router = build_router(engine.clone());

    let (status, body) = send_json_request(
        &router,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "special-tool-model",
            "messages": [{"role": "user", "content": "call tool"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "lookup value",
                    "parameters": {"type": "object", "properties": {"k": {"type": "string"}}}
                }
            }],
            "max_tokens": 64,
            "stream": false
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body: {body}");
    let resp: JsonValue = serde_json::from_str(&body).unwrap();
    assert_eq!(resp["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(
        resp["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "lookup"
    );
    engine.shutdown().await;
}

struct StubImagePreprocessor;

impl MediaPreprocessor for StubImagePreprocessor {
    fn preprocess(&self, item: &MediaContentItem) -> Result<PreprocessedMedia, ServeError> {
        match item {
            MediaContentItem::ImageUrl { url, .. } => {
                let tag: u8 = if url.ends_with("img_a.png") {
                    0xAA
                } else if url.ends_with("img_b.png") {
                    0xBB
                } else {
                    0xCC
                };
                let mut custom = BTreeMap::new();
                custom.insert("vision_pixels".to_owned(), vec![tag, tag.wrapping_add(1)]);
                Ok(PreprocessedMedia {
                    placeholder_tokens: vec![250, 251, 252],
                    modality: MediaModality::Image,
                    content_sha256: [tag; 32],
                    custom_inputs: custom,
                })
            }
            _ => Err(ServeError::bad_request(
                Some("messages"),
                "unsupported_multimodal_content",
                "only image_url is supported by StubImagePreprocessor",
            )),
        }
    }
}

#[tokio::test]
async fn multimodal_chat_end_to_end_media_spans_custom_inputs_collision_safety_and_boundaries() {
    let base_tok = build_test_tokenizer();
    let eos_id = base_tok.token_to_id(EOS_TOKEN).expect("eos id");
    let tok_json = base_tok.to_string(false).expect("serialize tokenizer");

    // 1. Preprocessor configured, but engine capabilities do NOT advertise Image -> HTTP 400.
    let mm_frontend = Arc::new(
        TextFrontend::from_tokenizer_json(
            &tok_json,
            ChatTemplateConfig {
                template: Some(TEST_CHAT_TEMPLATE.to_owned()),
                eos_token: Some(EOS_TOKEN.to_owned()),
                eos_token_ids: vec![eos_id],
                ..ChatTemplateConfig::default()
            },
        )
        .expect("frontend builds")
        .with_media_preprocessor(Arc::new(StubImagePreprocessor)),
    );
    assert!(mm_frontend.has_media_preprocessor());

    let text_only_engine = ServeEngine::new(
        spawn_scheduler(SimScheduler::new(
            default_caps(),
            SimBehavior::Scripted(vec![eos_id]),
        )),
        Arc::clone(&mm_frontend),
        ServeConfig::new("text-only-model"),
    )
    .expect("engine starts");
    let router_reject = build_router(text_only_engine.clone());
    let (status, body) = send_json_request(
        &router_reject,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "text-only-model",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe"},
                    {"type": "image_url", "image_url": {"url": "https://example.test/img_a.png"}}
                ]
            }],
            "max_tokens": 8,
            "stream": false
        })),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "body: {body}");
    assert!(
        body.contains("unsupported_multimodal_content"),
        "body: {body}"
    );
    text_only_engine.shutdown().await;

    // 2. Engine advertises Image + requires_turn_boundaries -> verify multi-turn multimodal
    //    MediaSpans, concatenated custom_inputs, sentinel collision avoidance, and History::Boundary.
    let mut mm_caps = default_caps();
    mm_caps.requires_turn_boundaries = true;
    mm_caps.supported_modalities = vec![MediaModality::Image];
    let recorded = Arc::new(Mutex::new(Vec::<QueuedRequest>::new()));
    let mut script = mm_frontend.encode("ok", false).expect("encode ok");
    script.push(eos_id);
    let scheduler = SimScheduler::new(mm_caps, SimBehavior::Scripted(script))
        .with_recorded(Arc::clone(&recorded));
    let engine = ServeEngine::new(
        spawn_scheduler(scheduler),
        Arc::clone(&mm_frontend),
        ServeConfig::new("mm-model"),
    )
    .expect("engine starts");
    let router = build_router(engine.clone());

    let (status, body) = send_json_request(
        &router,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "mm-model",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "literal <<__VERIENGINE_MEDIA_0_0__>> "},
                        {"type": "image_url", "image_url": {"url": "https://example.test/img_a.png"}}
                    ]
                },
                {"role": "assistant", "content": "seen first"},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "compare with "},
                        {"type": "image_url", "image_url": {"url": "https://example.test/img_b.png"}}
                    ]
                }
            ],
            "max_tokens": 16,
            "stream": false
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body: {body}");

    {
        let reqs = recorded.lock().unwrap();
        assert_eq!(reqs.len(), 1);
        let req = &reqs[0];
        assert_eq!(req.media_spans.len(), 2);
        assert_eq!(req.media_spans[0].modality, MediaModality::Image);
        assert_eq!(req.media_spans[0].content_sha256, [0xAA; 32]);
        assert_eq!(req.media_spans[0].token_len, 3);
        assert_eq!(
            &req.prompt_tokens[req.media_spans[0].start_pos..req.media_spans[0].end_pos()],
            &[250, 251, 252]
        );
        assert_eq!(req.media_spans[1].content_sha256, [0xBB; 32]);
        assert!(req.media_spans[1].start_pos >= req.media_spans[0].end_pos());
        assert_eq!(
            &req.prompt_tokens[req.media_spans[1].start_pos..req.media_spans[1].end_pos()],
            &[250, 251, 252]
        );
        assert_eq!(
            req.custom_inputs.get("vision_pixels").map(Vec::as_slice),
            Some(&[0xAA, 0xAB, 0xBB, 0xBC][..])
        );
        match &req.history {
            History::Boundary { turn_end_tokens } => {
                assert_eq!(turn_end_tokens.len(), 1);
                assert!(turn_end_tokens[0] > req.media_spans[0].end_pos());
                assert!(turn_end_tokens[0] < req.media_spans[1].start_pos);
            }
            other => {
                panic!("expected History::Boundary for multimodal multi-turn chat, got {other:?}")
            }
        }
    }
    engine.shutdown().await;

    // 3. Template duplicating a sentinel fails closed with HTTP 400 chat_template_error.
    let dup_template = "{%- for m in messages -%}{{ m.content }}{{ m.content }}{%- endfor -%}";
    let dup_frontend = Arc::new(
        TextFrontend::from_tokenizer_json(
            &tok_json,
            ChatTemplateConfig {
                template: Some(dup_template.to_owned()),
                eos_token: Some(EOS_TOKEN.to_owned()),
                eos_token_ids: vec![eos_id],
                ..ChatTemplateConfig::default()
            },
        )
        .expect("dup frontend")
        .with_media_preprocessor(Arc::new(StubImagePreprocessor)),
    );
    let mut dup_caps = default_caps();
    dup_caps.supported_modalities = vec![MediaModality::Image];
    let dup_engine = ServeEngine::new(
        spawn_scheduler(SimScheduler::new(
            dup_caps.clone(),
            SimBehavior::Scripted(vec![eos_id]),
        )),
        dup_frontend,
        ServeConfig::new("dup-model"),
    )
    .expect("engine starts");
    let dup_router = build_router(dup_engine.clone());
    let (status, body) = send_json_request(
        &dup_router,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "dup-model",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "https://example.test/img_a.png"}}
                ]
            }],
            "max_tokens": 8,
            "stream": false
        })),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "body: {body}");
    assert!(body.contains("chat_template_error"), "body: {body}");
    dup_engine.shutdown().await;

    // 4. Template silently omitting a multimodal placeholder fails closed with HTTP 400.
    let drop_template = "{%- for m in messages -%}ignored{%- endfor -%}";
    let drop_frontend = Arc::new(
        TextFrontend::from_tokenizer_json(
            &tok_json,
            ChatTemplateConfig {
                template: Some(drop_template.to_owned()),
                eos_token: Some(EOS_TOKEN.to_owned()),
                eos_token_ids: vec![eos_id],
                ..ChatTemplateConfig::default()
            },
        )
        .expect("drop frontend")
        .with_media_preprocessor(Arc::new(StubImagePreprocessor)),
    );
    let drop_engine = ServeEngine::new(
        spawn_scheduler(SimScheduler::new(
            dup_caps,
            SimBehavior::Scripted(vec![eos_id]),
        )),
        drop_frontend,
        ServeConfig::new("drop-model"),
    )
    .expect("engine starts");
    let drop_router = build_router(drop_engine.clone());
    let (status, body) = send_json_request(
        &drop_router,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "drop-model",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "https://example.test/img_a.png"}}
                ]
            }],
            "max_tokens": 8,
            "stream": false
        })),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "body: {body}");
    assert!(body.contains("chat_template_error"), "body: {body}");
    drop_engine.shutdown().await;
}

#[tokio::test]
async fn metrics_system_fingerprint_batch_invariant_and_admin_gating_work() {
    use veriengine_serve::try_parse_serve_cli_from;

    // 1. CLI flag parsing for --batch-invariant and --enable-admin (default false).
    let cli_default = try_parse_serve_cli_from(["serve"]).expect("default cli");
    assert!(!cli_default.batch_invariant);
    assert!(!cli_default.enable_admin);
    let cli_flags = try_parse_serve_cli_from(["serve", "--batch-invariant", "--enable-admin"])
        .expect("flags cli");
    assert!(cli_flags.batch_invariant);
    assert!(cli_flags.enable_admin);

    // 2. Default server (enable_admin = false, batch_invariant = true):
    //    - GET /metrics returns Prometheus exposition text
    //    - /health, /v1/chat/completions (non-stream + stream), /v1/completions emit consistent system_fingerprint
    //    - Omitted seed resolves to 0 under batch_invariant = true
    //    - POST /admin/* returns 404 Not Found
    let frontend = build_test_frontend();
    let eos_id = *frontend.eos_token_ids().iter().next().expect("eos id");
    let mut script = frontend.encode("ok", false).expect("encode ok");
    script.push(eos_id);
    let mut caps = default_caps();
    caps.supports_sampling = true;
    caps.batch_invariant = true;
    let seen = Arc::new(Mutex::new(Vec::<QueuedRequest>::new()));
    let sim = SimScheduler::new(caps.clone(), SimBehavior::Scripted(script))
        .with_recorded(Arc::clone(&seen));
    let engine = ServeEngine::new(
        spawn_scheduler(sim),
        Arc::clone(&frontend),
        ServeConfig::new("bi-model"),
    )
    .expect("engine starts");
    let router = build_router(engine.clone());

    let (h_status, h_body) = send_json_request(&router, "GET", "/health", None).await;
    assert_eq!(h_status, StatusCode::OK, "health: {h_body}");
    let h_json: serde_json::Value = serde_json::from_str(&h_body).expect("health json");
    let expected_fp = h_json["system_fingerprint"]
        .as_str()
        .expect("health system_fingerprint")
        .to_owned();
    assert!(expected_fp.starts_with("ve-"), "fp={expected_fp}");
    assert!(expected_fp.ends_with("-bi1"), "fp={expected_fp}");

    let (m_status, m_body) = send_json_request(&router, "GET", "/metrics", None).await;
    assert_eq!(m_status, StatusCode::OK, "metrics: {m_body}");
    assert!(
        m_body.contains("veriengine_scheduler_queued "),
        "metrics: {m_body}"
    );
    assert!(
        m_body.contains("veriengine_scheduler_finished_total "),
        "metrics: {m_body}"
    );

    // Admin routes MUST return 404 when enable_admin == false.
    let (a1_status, _) = send_json_request(
        &router,
        "POST",
        "/admin/refresh_weights",
        Some(json!({ "weights_dir": "/tmp/x" })),
    )
    .await;
    assert_eq!(a1_status, StatusCode::NOT_FOUND);
    let (a2_status, _) = send_json_request(
        &router,
        "POST",
        "/admin/swap_graph",
        Some(json!({ "profile_path": "/tmp/p.toml" })),
    )
    .await;
    assert_eq!(a2_status, StatusCode::NOT_FOUND);

    // Non-streaming chat completion emits system_fingerprint and defaults omitted seed to 0.
    let (c_status, c_body) = send_json_request(
        &router,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "bi-model",
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": 0.7,
            "max_tokens": 4,
            "stream": false
        })),
    )
    .await;
    assert_eq!(c_status, StatusCode::OK, "chat: {c_body}");
    let c_json: serde_json::Value = serde_json::from_str(&c_body).expect("chat json");
    assert_eq!(
        c_json["system_fingerprint"].as_str(),
        Some(expected_fp.as_str())
    );
    {
        let reqs = seen.lock().unwrap();
        assert_eq!(reqs.len(), 1);
        assert_eq!(
            reqs[0].sampling.seed, 0,
            "omitted seed must default to 0 under batch_invariant = true"
        );
    }

    // Streaming SSE chat completion emits identical system_fingerprint on every chunk.
    let (s_status, s_body) = send_json_request(
        &router,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "bi-model",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 4,
            "stream": true,
            "stream_options": {"include_usage": true}
        })),
    )
    .await;
    assert_eq!(s_status, StatusCode::OK, "sse: {s_body}");
    let mut sse_chunks = 0usize;
    for line in s_body.lines() {
        if let Some(payload) = line.strip_prefix("data: ")
            && payload != "[DONE]"
        {
            let v: serde_json::Value = serde_json::from_str(payload).expect("sse json");
            assert_eq!(
                v["system_fingerprint"].as_str(),
                Some(expected_fp.as_str()),
                "chunk={payload}"
            );
            sse_chunks += 1;
        }
    }
    assert!(
        sse_chunks >= 2,
        "expected >= 2 SSE chunks, got {sse_chunks}"
    );

    // Non-streaming /v1/completions also emits exact system_fingerprint.
    let (comp_status, comp_body) = send_json_request(
        &router,
        "POST",
        "/v1/completions",
        Some(json!({
            "model": "bi-model",
            "prompt": "hello",
            "max_tokens": 4,
            "stream": false
        })),
    )
    .await;
    assert_eq!(comp_status, StatusCode::OK, "completions: {comp_body}");
    let comp_json: serde_json::Value = serde_json::from_str(&comp_body).expect("comp json");
    assert_eq!(
        comp_json["system_fingerprint"].as_str(),
        Some(expected_fp.as_str())
    );
    engine.shutdown().await;

    // 3. Server with enable_admin = true exposes /admin/* and validates payloads cleanly.
    let admin_engine = ServeEngine::new(
        spawn_scheduler(SimScheduler::new(caps, SimBehavior::Scripted(vec![eos_id]))),
        frontend,
        ServeConfig::new("admin-model")
            .with_enable_admin(true)
            .with_runtime_controller(veriengine_runtime::RuntimeController::new()),
    )
    .expect("admin engine");
    let admin_router = build_router(admin_engine.clone());

    let (empty_status, _) = send_json_request(
        &admin_router,
        "POST",
        "/admin/refresh_weights",
        Some(json!({ "weights_dir": "" })),
    )
    .await;
    assert_eq!(empty_status, StatusCode::BAD_REQUEST);

    // Detached RuntimeController reports clean 400 (CallerApi) without panicking.
    let (det_status, det_body) = send_json_request(
        &admin_router,
        "POST",
        "/admin/refresh_weights",
        Some(json!({ "weights_dir": "/nonexistent" })),
    )
    .await;
    assert_eq!(det_status, StatusCode::BAD_REQUEST, "det: {det_body}");

    let (both_status, _) = send_json_request(
        &admin_router,
        "POST",
        "/admin/swap_graph",
        Some(json!({ "profile_path": "a.toml", "graph_path": "b.json" })),
    )
    .await;
    assert_eq!(both_status, StatusCode::BAD_REQUEST);
    admin_engine.shutdown().await;
}

#[tokio::test]
async fn pd_routes_opt_in_and_inline_handoff_decode_accounts_first_token_cleanly() {
    let frontend = build_test_frontend();
    let eos_id = *frontend
        .eos_token_ids()
        .iter()
        .next()
        .expect("eos token id");
    let tok_hello = frontend.encode("hello", false).expect("encode hello")[0];
    let tok_world = frontend.encode(" world", false).expect("encode world")[0];
    let caps = Capabilities {
        supports_sampling: true,
        supports_logprobs: false,
        supports_logit_mask: false,
        max_context_tokens: 128,
        tool_parser_hint: None,
        requires_turn_boundaries: false,
        max_speculative_tokens: 0,
        supported_modalities: Vec::new(),
        batch_invariant: false,
    };

    // 1. Default ServeConfig (pd_controller = None): all /pd/* routes return 404.
    let no_pd_engine = ServeEngine::new(
        spawn_scheduler(SimScheduler::new(
            caps.clone(),
            SimBehavior::Scripted(vec![tok_hello, eos_id]),
        )),
        Arc::clone(&frontend),
        ServeConfig::new("no-pd-model"),
    )
    .expect("no-pd engine");
    let no_pd_router = build_router(no_pd_engine.clone());
    let (st_404, _) = send_json_request(&no_pd_router, "GET", "/pd/endpoint", None).await;
    assert_eq!(st_404, StatusCode::NOT_FOUND);
    no_pd_engine.shutdown().await;

    // 2. ServeConfig with PdController exposes /pd/* and supports inline `veriengine_pd_handoff`.
    let recorded = Arc::new(Mutex::new(Vec::<QueuedRequest>::new()));
    let pd_ctrl = veriengine_runtime::PdController::new();
    let pd_engine = ServeEngine::new(
        spawn_scheduler(
            SimScheduler::new(caps, SimBehavior::Scripted(vec![tok_world, eos_id]))
                .with_recorded(Arc::clone(&recorded)),
        ),
        Arc::clone(&frontend),
        ServeConfig::new("pd-model").with_pd_controller(pd_ctrl.clone()),
    )
    .expect("pd engine");
    let pd_router = build_router(pd_engine.clone());

    // Unbound PdController reports 503 on GET /pd/endpoint rather than 404 or panic.
    let (ep_status, _) = send_json_request(&pd_router, "GET", "/pd/endpoint", None).await;
    assert_eq!(ep_status, StatusCode::SERVICE_UNAVAILABLE);

    let handoff_json = json!({
        "source_node_id": 1,
        "prompt_tokens": [10, 11, 12],
        "media_spans": [],
        "first_token": { "token_id": tok_hello, "logprob": null },
        "rank_manifests": [{
            "source_node_id": 1,
            "layout_fingerprint": vec![0u8; 32],
            "weight_epoch": 0,
            "tokens_per_page": 16,
            "token_len": 3,
            "page_grants": [],
            "per_seq_grant": null
        }]
    });

    // 2a. M >= 2: Decode submits `consumer_prompt_tokens` (len = P + 1 = 4) with `max_tokens = M - 1`
    // and prepends `first_token` seamlessly (`usage.prompt_tokens = 3`, `completion_tokens = 2`).
    let (ok_status, ok_body) = send_json_request(
        &pd_router,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "pd-model",
            "messages": [{"role": "user", "content": "ignored"}],
            "max_tokens": 4,
            "stream": false,
            "veriengine_pd_handoff": handoff_json
        })),
    )
    .await;
    assert_eq!(ok_status, StatusCode::OK, "pd consumer: {ok_body}");
    let ok_val: JsonValue = serde_json::from_str(&ok_body).expect("json");
    assert_eq!(ok_val["usage"]["prompt_tokens"], 3);
    assert_eq!(ok_val["usage"]["completion_tokens"], 3); // tok_hello + tok_world + eos
    {
        let rec = recorded.lock().unwrap();
        assert_eq!(rec.len(), 1);
        assert_eq!(rec[0].prompt_tokens, vec![10, 11, 12, tok_hello]);
        assert_eq!(rec[0].max_tokens, 3);
    }

    // 2b. M == 1 short-circuits without submitting to scheduler!
    let (m1_status, m1_body) = send_json_request(
        &pd_router,
        "POST",
        "/v1/completions",
        Some(json!({
            "model": "pd-model",
            "prompt": "ignored",
            "max_tokens": 1,
            "stream": false,
            "veriengine_pd_handoff": handoff_json
        })),
    )
    .await;
    assert_eq!(m1_status, StatusCode::OK, "m1: {m1_body}");
    let m1_val: JsonValue = serde_json::from_str(&m1_body).expect("m1 json");
    assert_eq!(m1_val["usage"]["prompt_tokens"], 3);
    assert_eq!(m1_val["usage"]["completion_tokens"], 1);
    assert_eq!(m1_val["choices"][0]["finish_reason"], "length");
    assert_eq!(recorded.lock().unwrap().len(), 1);

    // 2c. first_token in stop_ids short-circuits without submitting to scheduler!
    let stop_handoff = json!({
        "source_node_id": 1,
        "prompt_tokens": [10, 11, 12],
        "media_spans": [],
        "first_token": { "token_id": eos_id, "logprob": null },
        "rank_manifests": [{
            "source_node_id": 1,
            "layout_fingerprint": vec![0u8; 32],
            "weight_epoch": 0,
            "tokens_per_page": 16,
            "token_len": 3,
            "page_grants": [],
            "per_seq_grant": null
        }]
    });
    let (eos_status, eos_body) = send_json_request(
        &pd_router,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "pd-model",
            "messages": [{"role": "user", "content": "ignored"}],
            "max_tokens": 8,
            "stream": false,
            "veriengine_pd_handoff": stop_handoff
        })),
    )
    .await;
    assert_eq!(eos_status, StatusCode::OK, "eos: {eos_body}");
    let eos_val: JsonValue = serde_json::from_str(&eos_body).expect("eos json");
    assert_eq!(eos_val["usage"]["prompt_tokens"], 3);
    assert_eq!(eos_val["usage"]["completion_tokens"], 1);
    assert_eq!(eos_val["choices"][0]["finish_reason"], "stop");
    assert_eq!(recorded.lock().unwrap().len(), 1);

    // 2d. P == max_context_tokens - 1 (127 tokens when max_context_tokens == 128) short-circuits
    // cleanly without off-by-1 ContextLength rejection under both max_tokens == 1 and first_is_stop!
    let full_prompt: Vec<u32> = (0..127u32).map(|i| 10 + (i % 4)).collect();
    let max_ctx_m1 = json!({
        "source_node_id": 1,
        "prompt_tokens": full_prompt,
        "media_spans": [],
        "first_token": { "token_id": tok_hello, "logprob": null },
        "rank_manifests": [{
            "source_node_id": 1,
            "layout_fingerprint": vec![0u8; 32],
            "weight_epoch": 0,
            "tokens_per_page": 16,
            "token_len": 127,
            "page_grants": [],
            "per_seq_grant": null
        }]
    });
    let (cap_m1_status, cap_m1_body) = send_json_request(
        &pd_router,
        "POST",
        "/v1/completions",
        Some(json!({
            "model": "pd-model",
            "prompt": "ignored",
            "max_tokens": 1,
            "stream": false,
            "veriengine_pd_handoff": max_ctx_m1
        })),
    )
    .await;
    assert_eq!(
        cap_m1_status,
        StatusCode::OK,
        "P = max_ctx - 1, max_tokens = 1 must succeed: {cap_m1_body}"
    );
    let max_ctx_eos = json!({
        "source_node_id": 1,
        "prompt_tokens": (0..127u32).map(|i| 10 + (i % 4)).collect::<Vec<_>>(),
        "media_spans": [],
        "first_token": { "token_id": eos_id, "logprob": null },
        "rank_manifests": [{
            "source_node_id": 1,
            "layout_fingerprint": vec![0u8; 32],
            "weight_epoch": 0,
            "tokens_per_page": 16,
            "token_len": 127,
            "page_grants": [],
            "per_seq_grant": null
        }]
    });
    let (cap_eos_status, cap_eos_body) = send_json_request(
        &pd_router,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "pd-model",
            "messages": [{"role": "user", "content": "ignored"}],
            "max_tokens": 8,
            "stream": false,
            "veriengine_pd_handoff": max_ctx_eos
        })),
    )
    .await;
    assert_eq!(
        cap_eos_status,
        StatusCode::OK,
        "P = max_ctx - 1, first_is_stop must succeed: {cap_eos_body}"
    );
    assert_eq!(recorded.lock().unwrap().len(), 1);

    pd_engine.shutdown().await;
}
