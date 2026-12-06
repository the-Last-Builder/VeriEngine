//! OpenAI-compatible HTTP/SSE routes (`/health`, `/v1/models`, `/v1/completions`,
//! `/v1/chat/completions`) built on `axum` and `openai-protocol`.

use std::collections::{BTreeMap, BTreeSet};
use std::convert::Infallible;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use makos_contract::{
    AbortFlag, Capabilities, FinishReason, History, QueuedRequest, RequestId, SamplingParams,
    SchedulerMetrics, TenantId, TerminalState,
};
use openai_protocol::chat::{
    ChatChoice, ChatCompletionMessage, ChatCompletionRequest, ChatCompletionResponse,
    ChatCompletionStreamResponse, ChatMessageDelta, ChatStreamChoice, DEFAULT_SERVICE_TIER,
};
use openai_protocol::common::{
    ResponseFormat, StringOrArray, Tool, ToolChoice, ToolChoiceValue, Usage,
};
use openai_protocol::completion::{
    CompletionChoice, CompletionPrompt, CompletionRequest, CompletionResponse,
    CompletionStreamChoice, CompletionStreamResponse,
};
use openai_protocol::models::{ListModelsResponse, ModelObject};
use openai_protocol::validated::ValidatedJson;
use serde::Serialize;
use serde_json::{Map as JsonMap, Value as JsonValue};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use crate::bridge::{EngineState, RequestStream, ServeEngine};
use crate::error::ServeError;
use crate::frontend::DefaultSampling;
use crate::parser::{ChatStreamParser, StopTracker, parse_chat_complete};

const SSE_CHANNEL_CAPACITY: usize = 64;
const TENANT_HEADER: &str = "x-makos-tenant";

/// Builds the Axum router exposing `/health`, `/v1/models`, `/v1/completions`, and
/// `/v1/chat/completions`.
pub fn build_router(engine: ServeEngine) -> Router {
    Router::new()
        .route("/health", get(health_handler))
        .route("/v1/models", get(list_models_handler))
        .route("/v1/completions", post(completions_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .with_state(engine)
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    model: String,
    metrics: SchedulerMetrics,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

async fn health_handler(State(engine): State<ServeEngine>) -> Response {
    let metrics = engine.metrics();
    match engine.state() {
        EngineState::Running => (
            StatusCode::OK,
            Json(HealthResponse {
                status: "ok",
                model: engine.model_id().to_owned(),
                metrics,
                error: None,
            }),
        )
            .into_response(),
        EngineState::ShuttingDown => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(HealthResponse {
                status: "shutting_down",
                model: engine.model_id().to_owned(),
                metrics,
                error: Some("server is shutting down".to_owned()),
            }),
        )
            .into_response(),
        EngineState::Fatal(err) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(HealthResponse {
                status: "unhealthy",
                model: engine.model_id().to_owned(),
                metrics,
                error: Some(err),
            }),
        )
            .into_response(),
    }
}

async fn list_models_handler(State(engine): State<ServeEngine>) -> Json<ListModelsResponse> {
    let created = i64::try_from(engine.created_timestamp()).unwrap_or(0);
    Json(ListModelsResponse {
        object: "list".to_owned(),
        data: vec![ModelObject {
            id: engine.model_id().to_owned(),
            object: "model".to_owned(),
            created,
            owned_by: "makos".to_owned(),
        }],
    })
}

async fn completions_handler(
    State(engine): State<ServeEngine>,
    headers: HeaderMap,
    ValidatedJson(req): ValidatedJson<CompletionRequest>,
) -> Result<Response, ServeError> {
    let caps = engine.capabilities();
    validate_common_options(
        caps,
        req.n,
        req.logit_bias.as_ref().is_some_and(|m| !m.is_empty()),
        req.regex.is_some() || req.ebnf.is_some() || req.json_schema.is_some(),
        None,
    )?;

    if req.best_of.is_some_and(|b| b > 1) {
        return Err(ServeError::bad_request(
            Some("best_of"),
            "unsupported_best_of",
            "best_of > 1 is not supported",
        ));
    }
    if req.suffix.is_some() {
        return Err(ServeError::bad_request(
            Some("suffix"),
            "unsupported_suffix",
            "completion suffix insertion is not supported",
        ));
    }

    let (prompt_tokens, echo_text) = resolve_completion_prompt(&engine, &req.prompt, req.echo)?;
    let prompt_len = prompt_tokens.len();
    let max_tokens = resolve_max_tokens(
        req.max_tokens,
        prompt_len,
        engine.default_max_tokens(),
        caps.max_context_tokens,
    );
    let sampling = build_sampling_params(
        caps,
        engine.frontend().default_sampling(),
        req.temperature,
        req.top_p,
        req.top_k,
        req.seed.map(|s| s as u64),
    );
    let logit_mask = extract_logit_mask(&req.other)?;
    let tenant_id = extract_tenant_id(&headers, req.user.as_deref());

    let queued = QueuedRequest {
        id: RequestId(0),
        tenant_id,
        prompt_tokens,
        max_tokens,
        history: History::Flat,
        sampling,
        want_logprobs: req.logprobs.is_some(),
        logit_mask,
        abort: AbortFlag::new(),
    };

    let req_stream = engine.submit(queued)?;
    let stop_strings = collect_stop_strings(req.stop.as_ref());
    let stop_ids = collect_stop_ids(
        engine.frontend().eos_token_ids(),
        req.stop_token_ids.as_deref(),
        req.ignore_eos,
    );
    let include_usage = req
        .stream_options
        .as_ref()
        .and_then(|o| o.include_usage)
        .unwrap_or(false);
    let response_id = format!("cmpl-{}", req_stream.id().0);
    let model_name = resolve_response_model(&req.model, engine.model_id());
    let created = unix_timestamp_secs();

    if req.stream {
        let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(SSE_CHANNEL_CAPACITY);
        let engine_clone = engine.clone();
        let skip_special_tokens = req.skip_special_tokens;
        let no_stop_trim = req.no_stop_trim;

        tokio::spawn(async move {
            run_completion_sse(
                engine_clone,
                req_stream,
                tx,
                response_id,
                model_name,
                created,
                prompt_len,
                echo_text,
                stop_strings,
                stop_ids,
                skip_special_tokens,
                no_stop_trim,
                include_usage,
            )
            .await;
        });

        let stream = ReceiverStream::new(rx);
        return Ok(Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response());
    }

    let response = run_completion_non_stream(
        &engine,
        req_stream,
        response_id,
        model_name,
        created,
        prompt_len,
        echo_text,
        stop_strings,
        stop_ids,
        req.skip_special_tokens,
        req.no_stop_trim,
    )
    .await?;
    Ok(Json(response).into_response())
}

async fn chat_completions_handler(
    State(engine): State<ServeEngine>,
    headers: HeaderMap,
    ValidatedJson(req): ValidatedJson<ChatCompletionRequest>,
) -> Result<Response, ServeError> {
    let caps = engine.capabilities();
    validate_common_options(
        caps,
        req.n,
        req.logit_bias.as_ref().is_some_and(|m| !m.is_empty()),
        req.regex.is_some() || req.ebnf.is_some(),
        req.response_format.as_ref(),
    )?;

    let mut extra_kwargs = BTreeMap::new();
    if let Some(ref kwargs) = req.chat_template_kwargs {
        for (k, v) in kwargs {
            extra_kwargs.insert(k.clone(), v.clone());
        }
    }
    if let Some(thinking) = req.thinking_toggle() {
        extra_kwargs
            .entry("enable_thinking".to_owned())
            .or_insert(JsonValue::Bool(thinking));
    }
    if let Some(enable_val) = req.other.get("enable_thinking") {
        extra_kwargs
            .entry("enable_thinking".to_owned())
            .or_insert_with(|| enable_val.clone());
    }

    let add_generation_prompt = req
        .add_generation_prompt
        .unwrap_or(!req.continue_final_message);
    let tools_arc: Arc<[Tool]> = req
        .tools
        .as_ref()
        .map(Arc::clone)
        .unwrap_or_else(|| Arc::from(Vec::<Tool>::new()));
    let parse_tools = should_parse_tools(req.tool_choice.as_ref(), !tools_arc.is_empty());

    let rendered = engine.frontend().render_chat(
        &req.messages,
        (!tools_arc.is_empty()).then_some(tools_arc.as_ref()),
        add_generation_prompt,
        req.continue_final_message,
        &extra_kwargs,
    )?;
    let prompt_len = rendered.prompt_tokens.len();

    let max_tokens = resolve_max_tokens(
        req.output_token_cap(),
        prompt_len,
        engine.default_max_tokens(),
        caps.max_context_tokens,
    );

    #[allow(deprecated)]
    let seed = req.sampling_seed.or_else(|| req.seed.map(|s| s as u64));
    let sampling = build_sampling_params(
        caps,
        engine.frontend().default_sampling(),
        req.temperature,
        req.top_p,
        req.top_k,
        seed,
    );
    let logit_mask = extract_logit_mask(&req.other)?;
    let fallback_user = req
        .safety_identifier
        .as_deref()
        .or_else(|| req.other.get("user").and_then(JsonValue::as_str));
    let tenant_id = extract_tenant_id(&headers, fallback_user);

    let queued = QueuedRequest {
        id: RequestId(0),
        tenant_id,
        prompt_tokens: rendered.prompt_tokens,
        max_tokens,
        history: rendered.history,
        sampling,
        want_logprobs: req.logprobs || req.top_logprobs.is_some(),
        logit_mask,
        abort: AbortFlag::new(),
    };

    let req_stream = engine.submit(queued)?;
    let stop_strings = collect_stop_strings(req.stop.as_ref());
    let stop_ids = collect_stop_ids(
        engine.frontend().eos_token_ids(),
        req.stop_token_ids.as_deref(),
        req.ignore_eos,
    );
    let skip_special_tokens =
        req.skip_special_tokens && !engine.reasoning_requires_special_tokens();
    let include_usage = req
        .stream_options
        .as_ref()
        .and_then(|o| o.include_usage)
        .unwrap_or(false);
    let response_id = format!("chatcmpl-{}", req_stream.id().0);
    let model_name = resolve_response_model(&req.model, engine.model_id());
    let created = unix_timestamp_secs();

    if req.stream {
        let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(SSE_CHANNEL_CAPACITY);
        let engine_clone = engine.clone();
        let no_stop_trim = req.no_stop_trim;
        let separate_reasoning = req.separate_reasoning;
        let stream_reasoning = req.stream_reasoning;
        let prompt_starts_reasoning = rendered.prompt_starts_reasoning;

        tokio::spawn(async move {
            run_chat_sse(
                engine_clone,
                req_stream,
                tx,
                response_id,
                model_name,
                created,
                prompt_len,
                stop_strings,
                stop_ids,
                skip_special_tokens,
                no_stop_trim,
                separate_reasoning,
                stream_reasoning,
                prompt_starts_reasoning,
                tools_arc,
                parse_tools,
                include_usage,
            )
            .await;
        });

        let stream = ReceiverStream::new(rx);
        return Ok(Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response());
    }

    let response = run_chat_non_stream(
        &engine,
        req_stream,
        response_id,
        model_name,
        created,
        prompt_len,
        stop_strings,
        stop_ids,
        skip_special_tokens,
        req.no_stop_trim,
        req.separate_reasoning,
        rendered.prompt_starts_reasoning,
        &tools_arc,
        parse_tools,
    )
    .await?;
    Ok(Json(response).into_response())
}

#[allow(clippy::too_many_arguments)]
async fn run_completion_non_stream(
    engine: &ServeEngine,
    mut req_stream: RequestStream,
    response_id: String,
    model_name: String,
    created: u64,
    prompt_len: usize,
    echo_text: Option<String>,
    stop_strings: Vec<String>,
    stop_ids: BTreeSet<u32>,
    skip_special_tokens: bool,
    no_stop_trim: bool,
) -> Result<CompletionResponse, ServeError> {
    let mut detok = engine
        .frontend()
        .incremental_detokenizer(skip_special_tokens);
    let mut stop_tracker = StopTracker::new(stop_strings, no_stop_trim);
    let mut out_text = echo_text.unwrap_or_default();
    let mut completion_tokens = 0usize;
    let mut finish_reason = "stop".to_owned();
    let mut matched_stop: Option<JsonValue> = None;

    'outer: while let Some(update) = req_stream.recv().await {
        for tok in update.tokens {
            if stop_ids.contains(&tok.token_id) {
                completion_tokens = completion_tokens.saturating_add(1);
                if no_stop_trim {
                    let chunk = detok.push(tok.token_id)?;
                    let step = stop_tracker.push(&chunk);
                    out_text.push_str(&step.emit);
                }
                matched_stop = Some(JsonValue::from(tok.token_id));
                finish_reason = "stop".to_owned();
                req_stream.abort();
                break 'outer;
            }
            completion_tokens = completion_tokens.saturating_add(1);
            let chunk = detok.push(tok.token_id)?;
            if !chunk.is_empty() {
                let step = stop_tracker.push(&chunk);
                out_text.push_str(&step.emit);
                if let Some(matched) = step.matched {
                    matched_stop = Some(JsonValue::String(matched));
                    finish_reason = "stop".to_owned();
                    req_stream.abort();
                    break 'outer;
                }
            }
        }

        if let Some(terminal) = update.terminal {
            req_stream.mark_completed();
            match terminal {
                TerminalState::Finished(FinishReason::Stop) => {
                    finish_reason = "stop".to_owned();
                    break;
                }
                TerminalState::Finished(FinishReason::Length) => {
                    finish_reason = "length".to_owned();
                    break;
                }
                TerminalState::Finished(FinishReason::EngineError(msg)) => {
                    return Err(ServeError::Internal { message: msg });
                }
                TerminalState::Rejected(reason) => {
                    return Err(ServeError::from_reject(reason));
                }
                TerminalState::Aborted => {
                    return Err(ServeError::ServiceUnavailable {
                        message: "request aborted by scheduler".to_owned(),
                    });
                }
            }
        }
    }

    if matched_stop.is_none() {
        let trailing = detok.finish()?;
        if !trailing.is_empty() {
            let step = stop_tracker.push(&trailing);
            out_text.push_str(&step.emit);
            if let Some(matched) = step.matched {
                matched_stop = Some(JsonValue::String(matched));
                finish_reason = "stop".to_owned();
            }
        }
        out_text.push_str(&stop_tracker.flush());
    }

    Ok(CompletionResponse {
        id: response_id,
        object: "text_completion".to_owned(),
        created,
        model: model_name,
        choices: vec![CompletionChoice {
            text: out_text,
            index: 0,
            logprobs: None,
            finish_reason: Some(finish_reason),
            matched_stop,
        }],
        usage: Some(usage_from_counts(prompt_len, completion_tokens)),
        system_fingerprint: None,
    })
}

#[allow(clippy::too_many_arguments)]
async fn run_completion_sse(
    engine: ServeEngine,
    mut req_stream: RequestStream,
    tx: mpsc::Sender<Result<Event, Infallible>>,
    response_id: String,
    model_name: String,
    created: u64,
    prompt_len: usize,
    echo_text: Option<String>,
    stop_strings: Vec<String>,
    stop_ids: BTreeSet<u32>,
    skip_special_tokens: bool,
    no_stop_trim: bool,
    include_usage: bool,
) {
    let mut detok = engine
        .frontend()
        .incremental_detokenizer(skip_special_tokens);
    let mut stop_tracker = StopTracker::new(stop_strings, no_stop_trim);
    let mut completion_tokens = 0usize;
    let mut finish_reason = "stop".to_owned();
    let mut stopped_early = false;

    if let Some(echo) = echo_text
        && !echo.is_empty()
        && !send_sse_json(
            &tx,
            &CompletionStreamResponse {
                id: response_id.clone(),
                object: "text_completion".to_owned(),
                created,
                choices: vec![CompletionStreamChoice {
                    text: echo,
                    index: 0,
                    logprobs: None,
                    finish_reason: None,
                }],
                model: model_name.clone(),
                system_fingerprint: None,
                usage: None,
            },
        )
        .await
    {
        return;
    }

    loop {
        let update = tokio::select! {
            biased;
            _ = tx.closed() => {
                // Client disconnected: dropping `req_stream` flips AbortFlag immediately.
                return;
            }
            maybe_update = req_stream.recv() => {
                match maybe_update {
                    Some(u) => u,
                    None => {
                        let _ = send_sse_error(
                            &tx,
                            &ServeError::Internal {
                                message: "scheduler closed stream unexpectedly".to_owned(),
                            },
                        )
                        .await;
                        return;
                    }
                }
            }
        };

        for tok in update.tokens {
            if stop_ids.contains(&tok.token_id) {
                completion_tokens = completion_tokens.saturating_add(1);
                if no_stop_trim {
                    match detok.push(tok.token_id) {
                        Ok(chunk) => {
                            let step = stop_tracker.push(&chunk);
                            if !step.emit.is_empty()
                                && !send_sse_json(
                                    &tx,
                                    &CompletionStreamResponse {
                                        id: response_id.clone(),
                                        object: "text_completion".to_owned(),
                                        created,
                                        choices: vec![CompletionStreamChoice {
                                            text: step.emit,
                                            index: 0,
                                            logprobs: None,
                                            finish_reason: None,
                                        }],
                                        model: model_name.clone(),
                                        system_fingerprint: None,
                                        usage: None,
                                    },
                                )
                                .await
                            {
                                return;
                            }
                        }
                        Err(err) => {
                            let _ = send_sse_error(&tx, &err).await;
                            return;
                        }
                    }
                }
                finish_reason = "stop".to_owned();
                stopped_early = true;
                req_stream.abort();
                break;
            }

            completion_tokens = completion_tokens.saturating_add(1);
            let chunk = match detok.push(tok.token_id) {
                Ok(c) => c,
                Err(err) => {
                    let _ = send_sse_error(&tx, &err).await;
                    return;
                }
            };
            if !chunk.is_empty() {
                let step = stop_tracker.push(&chunk);
                if !step.emit.is_empty()
                    && !send_sse_json(
                        &tx,
                        &CompletionStreamResponse {
                            id: response_id.clone(),
                            object: "text_completion".to_owned(),
                            created,
                            choices: vec![CompletionStreamChoice {
                                text: step.emit,
                                index: 0,
                                logprobs: None,
                                finish_reason: None,
                            }],
                            model: model_name.clone(),
                            system_fingerprint: None,
                            usage: None,
                        },
                    )
                    .await
                {
                    return;
                }
                if step.matched.is_some() {
                    finish_reason = "stop".to_owned();
                    stopped_early = true;
                    req_stream.abort();
                    break;
                }
            }
        }

        if stopped_early {
            break;
        }

        if let Some(terminal) = update.terminal {
            req_stream.mark_completed();
            match terminal {
                TerminalState::Finished(FinishReason::Stop) => {
                    finish_reason = "stop".to_owned();
                    break;
                }
                TerminalState::Finished(FinishReason::Length) => {
                    finish_reason = "length".to_owned();
                    break;
                }
                TerminalState::Finished(FinishReason::EngineError(msg)) => {
                    let _ = send_sse_error(&tx, &ServeError::Internal { message: msg }).await;
                    return;
                }
                TerminalState::Rejected(reason) => {
                    let _ = send_sse_error(&tx, &ServeError::from_reject(reason)).await;
                    return;
                }
                TerminalState::Aborted => {
                    return;
                }
            }
        }
    }

    if !stopped_early {
        let mut trailing_emit = String::new();
        match detok.finish() {
            Ok(trailing) => {
                if !trailing.is_empty() {
                    let step = stop_tracker.push(&trailing);
                    trailing_emit.push_str(&step.emit);
                    if step.matched.is_some() {
                        finish_reason = "stop".to_owned();
                    }
                }
                trailing_emit.push_str(&stop_tracker.flush());
            }
            Err(err) => {
                let _ = send_sse_error(&tx, &err).await;
                return;
            }
        }
        if !trailing_emit.is_empty()
            && !send_sse_json(
                &tx,
                &CompletionStreamResponse {
                    id: response_id.clone(),
                    object: "text_completion".to_owned(),
                    created,
                    choices: vec![CompletionStreamChoice {
                        text: trailing_emit,
                        index: 0,
                        logprobs: None,
                        finish_reason: None,
                    }],
                    model: model_name.clone(),
                    system_fingerprint: None,
                    usage: None,
                },
            )
            .await
        {
            return;
        }
    }

    if !send_sse_json(
        &tx,
        &CompletionStreamResponse {
            id: response_id.clone(),
            object: "text_completion".to_owned(),
            created,
            choices: vec![CompletionStreamChoice {
                text: String::new(),
                index: 0,
                logprobs: None,
                finish_reason: Some(finish_reason),
            }],
            model: model_name.clone(),
            system_fingerprint: None,
            usage: None,
        },
    )
    .await
    {
        return;
    }

    if include_usage
        && !send_sse_json(
            &tx,
            &CompletionStreamResponse {
                id: response_id,
                object: "text_completion".to_owned(),
                created,
                choices: Vec::new(),
                model: model_name,
                system_fingerprint: None,
                usage: Some(usage_from_counts(prompt_len, completion_tokens)),
            },
        )
        .await
    {
        return;
    }

    let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
}

#[allow(clippy::too_many_arguments)]
async fn run_chat_non_stream(
    engine: &ServeEngine,
    mut req_stream: RequestStream,
    response_id: String,
    model_name: String,
    created: u64,
    prompt_len: usize,
    stop_strings: Vec<String>,
    stop_ids: BTreeSet<u32>,
    skip_special_tokens: bool,
    no_stop_trim: bool,
    separate_reasoning: bool,
    prompt_starts_reasoning: bool,
    tools: &[Tool],
    parse_tools: bool,
) -> Result<ChatCompletionResponse, ServeError> {
    let request_tag = req_stream.id().0;
    let mut detok = engine
        .frontend()
        .incremental_detokenizer(skip_special_tokens);
    let mut stop_tracker = StopTracker::new(stop_strings, no_stop_trim);
    let mut raw_text = String::new();
    let mut completion_tokens = 0usize;
    let mut finish_reason = "stop".to_owned();
    let mut matched_stop: Option<JsonValue> = None;

    'outer: while let Some(update) = req_stream.recv().await {
        for tok in update.tokens {
            if stop_ids.contains(&tok.token_id) {
                completion_tokens = completion_tokens.saturating_add(1);
                if no_stop_trim {
                    let chunk = detok.push(tok.token_id)?;
                    let step = stop_tracker.push(&chunk);
                    raw_text.push_str(&step.emit);
                }
                matched_stop = Some(JsonValue::from(tok.token_id));
                finish_reason = "stop".to_owned();
                req_stream.abort();
                break 'outer;
            }
            completion_tokens = completion_tokens.saturating_add(1);
            let chunk = detok.push(tok.token_id)?;
            if !chunk.is_empty() {
                let step = stop_tracker.push(&chunk);
                raw_text.push_str(&step.emit);
                if let Some(matched) = step.matched {
                    matched_stop = Some(JsonValue::String(matched));
                    finish_reason = "stop".to_owned();
                    req_stream.abort();
                    break 'outer;
                }
            }
        }

        if let Some(terminal) = update.terminal {
            req_stream.mark_completed();
            match terminal {
                TerminalState::Finished(FinishReason::Stop) => {
                    finish_reason = "stop".to_owned();
                    break;
                }
                TerminalState::Finished(FinishReason::Length) => {
                    finish_reason = "length".to_owned();
                    break;
                }
                TerminalState::Finished(FinishReason::EngineError(msg)) => {
                    return Err(ServeError::Internal { message: msg });
                }
                TerminalState::Rejected(reason) => {
                    return Err(ServeError::from_reject(reason));
                }
                TerminalState::Aborted => {
                    return Err(ServeError::ServiceUnavailable {
                        message: "request aborted by scheduler".to_owned(),
                    });
                }
            }
        }
    }

    if matched_stop.is_none() {
        let trailing = detok.finish()?;
        if !trailing.is_empty() {
            let step = stop_tracker.push(&trailing);
            raw_text.push_str(&step.emit);
            if let Some(matched) = step.matched {
                matched_stop = Some(JsonValue::String(matched));
                finish_reason = "stop".to_owned();
            }
        }
        raw_text.push_str(&stop_tracker.flush());
    }

    let parsed = parse_chat_complete(
        request_tag,
        &raw_text,
        engine.factories(),
        engine.reasoning_parser_name(),
        separate_reasoning,
        prompt_starts_reasoning,
        engine.tool_parser_name(),
        tools,
        parse_tools,
    )
    .await?;

    if !parsed.tool_calls.is_empty() && finish_reason == "stop" {
        finish_reason = "tool_calls".to_owned();
    }

    Ok(ChatCompletionResponse {
        id: response_id,
        object: "chat.completion".to_owned(),
        created,
        model: model_name,
        choices: vec![ChatChoice {
            index: 0,
            message: ChatCompletionMessage {
                role: "assistant".to_owned(),
                content: parsed.content,
                refusal: None,
                annotations: Vec::new(),
                tool_calls: (!parsed.tool_calls.is_empty()).then_some(parsed.tool_calls),
                reasoning_content: parsed.reasoning,
            },
            logprobs: None,
            finish_reason: Some(finish_reason),
            matched_stop,
            hidden_states: None,
        }],
        usage: Some(usage_from_counts(prompt_len, completion_tokens)),
        system_fingerprint: None,
        service_tier: DEFAULT_SERVICE_TIER.to_owned(),
    })
}

#[allow(clippy::too_many_arguments)]
async fn run_chat_sse(
    engine: ServeEngine,
    mut req_stream: RequestStream,
    tx: mpsc::Sender<Result<Event, Infallible>>,
    response_id: String,
    model_name: String,
    created: u64,
    prompt_len: usize,
    stop_strings: Vec<String>,
    stop_ids: BTreeSet<u32>,
    skip_special_tokens: bool,
    no_stop_trim: bool,
    separate_reasoning: bool,
    stream_reasoning: bool,
    prompt_starts_reasoning: bool,
    tools: Arc<[Tool]>,
    parse_tools: bool,
    include_usage: bool,
) {
    let mut detok = engine
        .frontend()
        .incremental_detokenizer(skip_special_tokens);
    let mut parser = ChatStreamParser::new(
        req_stream.id().0,
        StopTracker::new(stop_strings, no_stop_trim),
        engine.factories(),
        engine.reasoning_parser_name(),
        separate_reasoning,
        stream_reasoning,
        prompt_starts_reasoning,
        engine.tool_parser_name(),
        tools,
        parse_tools,
    );
    let mut completion_tokens = 0usize;
    let mut finish_reason = "stop".to_owned();
    let mut matched_stop: Option<JsonValue> = None;
    let mut sent_role = false;
    let mut stopped_early = false;

    loop {
        let update = tokio::select! {
            biased;
            _ = tx.closed() => {
                // Client disconnected: dropping `req_stream` flips AbortFlag immediately.
                return;
            }
            maybe_update = req_stream.recv() => {
                match maybe_update {
                    Some(u) => u,
                    None => {
                        let _ = send_sse_error(
                            &tx,
                            &ServeError::Internal {
                                message: "scheduler closed stream unexpectedly".to_owned(),
                            },
                        )
                        .await;
                        return;
                    }
                }
            }
        };

        for tok in update.tokens {
            if stop_ids.contains(&tok.token_id) {
                completion_tokens = completion_tokens.saturating_add(1);
                if no_stop_trim {
                    match detok.push(tok.token_id) {
                        Ok(chunk) if !chunk.is_empty() => match parser.feed(&chunk).await {
                            Ok(outcome) => {
                                if !emit_chat_delta(
                                    &tx,
                                    &response_id,
                                    &model_name,
                                    created,
                                    &mut sent_role,
                                    outcome.delta,
                                )
                                .await
                                {
                                    return;
                                }
                            }
                            Err(err) => {
                                let _ = send_sse_error(&tx, &err).await;
                                return;
                            }
                        },
                        Ok(_) => {}
                        Err(err) => {
                            let _ = send_sse_error(&tx, &err).await;
                            return;
                        }
                    }
                }
                matched_stop = Some(JsonValue::from(tok.token_id));
                finish_reason = "stop".to_owned();
                stopped_early = true;
                req_stream.abort();
                break;
            }

            completion_tokens = completion_tokens.saturating_add(1);
            let chunk = match detok.push(tok.token_id) {
                Ok(c) => c,
                Err(err) => {
                    let _ = send_sse_error(&tx, &err).await;
                    return;
                }
            };
            if !chunk.is_empty() {
                match parser.feed(&chunk).await {
                    Ok(outcome) => {
                        if !emit_chat_delta(
                            &tx,
                            &response_id,
                            &model_name,
                            created,
                            &mut sent_role,
                            outcome.delta,
                        )
                        .await
                        {
                            return;
                        }
                        if let Some(matched) = outcome.matched_stop {
                            matched_stop = Some(JsonValue::String(matched));
                            finish_reason = "stop".to_owned();
                            stopped_early = true;
                            req_stream.abort();
                            break;
                        }
                    }
                    Err(err) => {
                        let _ = send_sse_error(&tx, &err).await;
                        return;
                    }
                }
            }
        }

        if stopped_early {
            break;
        }

        if let Some(terminal) = update.terminal {
            req_stream.mark_completed();
            match terminal {
                TerminalState::Finished(FinishReason::Stop) => {
                    finish_reason = "stop".to_owned();
                    break;
                }
                TerminalState::Finished(FinishReason::Length) => {
                    finish_reason = "length".to_owned();
                    break;
                }
                TerminalState::Finished(FinishReason::EngineError(msg)) => {
                    let _ = send_sse_error(&tx, &ServeError::Internal { message: msg }).await;
                    return;
                }
                TerminalState::Rejected(reason) => {
                    let _ = send_sse_error(&tx, &ServeError::from_reject(reason)).await;
                    return;
                }
                TerminalState::Aborted => {
                    return;
                }
            }
        }
    }

    if !stopped_early {
        match detok.finish() {
            Ok(trailing) if !trailing.is_empty() => match parser.feed(&trailing).await {
                Ok(outcome) => {
                    if !emit_chat_delta(
                        &tx,
                        &response_id,
                        &model_name,
                        created,
                        &mut sent_role,
                        outcome.delta,
                    )
                    .await
                    {
                        return;
                    }
                    if let Some(matched) = outcome.matched_stop {
                        matched_stop = Some(JsonValue::String(matched));
                        finish_reason = "stop".to_owned();
                    }
                }
                Err(err) => {
                    let _ = send_sse_error(&tx, &err).await;
                    return;
                }
            },
            Ok(_) => {}
            Err(err) => {
                let _ = send_sse_error(&tx, &err).await;
                return;
            }
        }
    }

    match parser.finish().await {
        Ok(final_delta) => {
            if !emit_chat_delta(
                &tx,
                &response_id,
                &model_name,
                created,
                &mut sent_role,
                final_delta,
            )
            .await
            {
                return;
            }
        }
        Err(err) => {
            let _ = send_sse_error(&tx, &err).await;
            return;
        }
    }

    if parser.has_tool_calls() && finish_reason == "stop" {
        finish_reason = "tool_calls".to_owned();
    }

    let final_role = (!sent_role).then(|| "assistant".to_owned());
    if !send_sse_json(
        &tx,
        &ChatCompletionStreamResponse {
            id: response_id.clone(),
            object: "chat.completion.chunk".to_owned(),
            created,
            model: model_name.clone(),
            system_fingerprint: None,
            choices: vec![ChatStreamChoice {
                index: 0,
                delta: ChatMessageDelta {
                    role: final_role,
                    content: None,
                    tool_calls: None,
                    reasoning_content: None,
                },
                logprobs: None,
                finish_reason: Some(finish_reason),
                matched_stop,
            }],
            usage: None,
        },
    )
    .await
    {
        return;
    }

    if include_usage
        && !send_sse_json(
            &tx,
            &ChatCompletionStreamResponse {
                id: response_id,
                object: "chat.completion.chunk".to_owned(),
                created,
                model: model_name,
                system_fingerprint: None,
                choices: Vec::new(),
                usage: Some(usage_from_counts(prompt_len, completion_tokens)),
            },
        )
        .await
    {
        return;
    }

    let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
}

async fn emit_chat_delta(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    response_id: &str,
    model_name: &str,
    created: u64,
    sent_role: &mut bool,
    delta: crate::parser::ParsedChatDelta,
) -> bool {
    if delta.is_empty() {
        return true;
    }
    let role = if !*sent_role {
        *sent_role = true;
        Some("assistant".to_owned())
    } else {
        None
    };
    let tool_calls = (!delta.tool_calls.is_empty()).then_some(delta.tool_calls);
    send_sse_json(
        tx,
        &ChatCompletionStreamResponse {
            id: response_id.to_owned(),
            object: "chat.completion.chunk".to_owned(),
            created,
            model: model_name.to_owned(),
            system_fingerprint: None,
            choices: vec![ChatStreamChoice {
                index: 0,
                delta: ChatMessageDelta {
                    role,
                    content: delta.content,
                    tool_calls,
                    reasoning_content: delta.reasoning,
                },
                logprobs: None,
                finish_reason: None,
                matched_stop: None,
            }],
            usage: None,
        },
    )
    .await
}

async fn send_sse_json<T: Serialize>(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    payload: &T,
) -> bool {
    let Ok(data) = serde_json::to_string(payload) else {
        return false;
    };
    tx.send(Ok(Event::default().data(data))).await.is_ok()
}

async fn send_sse_error(tx: &mpsc::Sender<Result<Event, Infallible>>, err: &ServeError) -> bool {
    send_sse_json(tx, &err.to_error_response()).await
}

fn validate_common_options(
    caps: &Capabilities,
    n: Option<u32>,
    has_logit_bias: bool,
    has_grammar_constraint: bool,
    response_format: Option<&ResponseFormat>,
) -> Result<(), ServeError> {
    if n.is_some_and(|count| count > 1) {
        return Err(ServeError::bad_request(
            Some("n"),
            "unsupported_n",
            "n > 1 multiple choices are not supported",
        ));
    }
    if has_logit_bias {
        return Err(ServeError::bad_request(
            Some("logit_bias"),
            "unsupported_logit_bias",
            "logit_bias is not supported by this engine",
        ));
    }
    let structured_format = matches!(
        response_format,
        Some(ResponseFormat::JsonObject | ResponseFormat::JsonSchema { .. })
    );
    if has_grammar_constraint || structured_format {
        let code = if caps.supports_logit_mask {
            "unsupported_constrained_output"
        } else {
            "unsupported_logit_mask"
        };
        let param = if structured_format {
            "response_format"
        } else {
            "regex"
        };
        return Err(ServeError::bad_request(
            Some(param),
            code,
            "grammar-constrained output is not supported by this engine",
        ));
    }
    Ok(())
}

fn resolve_completion_prompt(
    engine: &ServeEngine,
    prompt: &CompletionPrompt,
    echo: bool,
) -> Result<(Vec<u32>, Option<String>), ServeError> {
    match prompt {
        CompletionPrompt::Text(text) => {
            let tokens = engine.frontend().encode(text, true)?;
            Ok((tokens, echo.then(|| text.clone())))
        }
        CompletionPrompt::Texts(list) => match list.as_slice() {
            [single] => {
                let tokens = engine.frontend().encode(single, true)?;
                Ok((tokens, echo.then(|| single.clone())))
            }
            [] => Err(ServeError::bad_request(
                Some("prompt"),
                "empty_prompt",
                "prompt array must not be empty",
            )),
            _ => Err(ServeError::bad_request(
                Some("prompt"),
                "unsupported_batch_prompt",
                "batched prompts with more than one item are not supported",
            )),
        },
        CompletionPrompt::TokenIds(ids) => {
            let echo_str = if echo {
                Some(engine.frontend().detokenize(ids, false)?)
            } else {
                None
            };
            Ok((ids.clone(), echo_str))
        }
        CompletionPrompt::TokenIdBatches(batches) => match batches.as_slice() {
            [single] => {
                let echo_str = if echo {
                    Some(engine.frontend().detokenize(single, false)?)
                } else {
                    None
                };
                Ok((single.clone(), echo_str))
            }
            [] => Err(ServeError::bad_request(
                Some("prompt"),
                "empty_prompt",
                "prompt array must not be empty",
            )),
            _ => Err(ServeError::bad_request(
                Some("prompt"),
                "unsupported_batch_prompt",
                "batched prompts with more than one item are not supported",
            )),
        },
    }
}

fn resolve_max_tokens(
    requested: Option<u32>,
    prompt_len: usize,
    default_max: usize,
    max_context: usize,
) -> usize {
    match requested {
        Some(n) => usize::try_from(n).unwrap_or(usize::MAX),
        None => {
            let remaining = max_context.saturating_sub(prompt_len);
            if remaining == 0 {
                // Force Capabilities::validate_request to report ContextLength cleanly.
                1
            } else {
                default_max.min(remaining)
            }
        }
    }
}

fn build_sampling_params(
    caps: &Capabilities,
    defaults: DefaultSampling,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i32>,
    seed: Option<u64>,
) -> SamplingParams {
    let resolved_temp = match temperature {
        Some(t) => t,
        None if caps.supports_sampling => defaults.temperature.unwrap_or(1.0),
        None => 0.0,
    };
    let resolved_top_p = match top_p {
        Some(p) => p,
        None if resolved_temp > 0.0 => defaults.top_p.unwrap_or(1.0),
        None => 1.0,
    };
    let resolved_top_k = match top_k {
        Some(k) if k > 0 => u32::try_from(k).unwrap_or(u32::MAX),
        _ if resolved_temp == 0.0 => 1,
        _ => defaults.top_k.unwrap_or(0),
    };
    let resolved_seed = match seed {
        Some(s) => s,
        None if resolved_temp > 0.0 => unix_timestamp_nanos(),
        None => 0,
    };
    SamplingParams {
        temperature: resolved_temp,
        top_p: resolved_top_p,
        top_k: resolved_top_k,
        seed: resolved_seed,
    }
}

fn extract_logit_mask(other: &JsonMap<String, JsonValue>) -> Result<Option<Vec<u8>>, ServeError> {
    let Some(val) = other.get("logit_mask") else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    match val {
        JsonValue::Array(items) => {
            let mut bytes = Vec::with_capacity(items.len());
            for item in items {
                let Some(n) = item.as_u64().and_then(|v| u8::try_from(v).ok()) else {
                    return Err(ServeError::bad_request(
                        Some("logit_mask"),
                        "invalid_logit_mask",
                        "logit_mask array elements must be integers in 0..=255",
                    ));
                };
                bytes.push(n);
            }
            Ok(Some(bytes))
        }
        JsonValue::String(text) => Ok(Some(text.as_bytes().to_vec())),
        other_val => serde_json::to_vec(other_val).map(Some).map_err(|err| {
            ServeError::bad_request(
                Some("logit_mask"),
                "invalid_logit_mask",
                format!("failed to serialize logit_mask payload: {err}"),
            )
        }),
    }
}

fn extract_tenant_id(headers: &HeaderMap, user: Option<&str>) -> TenantId {
    if let Some(val) = headers.get(TENANT_HEADER).and_then(|v| v.to_str().ok()) {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return TenantId(trimmed.to_owned());
        }
    }
    if let Some(u) = user {
        let trimmed = u.trim();
        if !trimmed.is_empty() {
            return TenantId(trimmed.to_owned());
        }
    }
    TenantId::default()
}

fn collect_stop_strings(stop: Option<&StringOrArray>) -> Vec<String> {
    match stop {
        Some(StringOrArray::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(StringOrArray::Array(arr)) => arr.iter().filter(|s| !s.is_empty()).cloned().collect(),
        _ => Vec::new(),
    }
}

fn collect_stop_ids(
    eos_ids: &BTreeSet<u32>,
    extra: Option<&[u32]>,
    ignore_eos: bool,
) -> BTreeSet<u32> {
    let mut ids = BTreeSet::new();
    if !ignore_eos {
        ids.extend(eos_ids.iter().copied());
    }
    if let Some(extra_ids) = extra {
        ids.extend(extra_ids.iter().copied());
    }
    ids
}

fn should_parse_tools(tool_choice: Option<&ToolChoice>, has_tools: bool) -> bool {
    if !has_tools {
        return false;
    }
    !matches!(tool_choice, Some(ToolChoice::Value(ToolChoiceValue::None)))
}

fn resolve_response_model(requested: &str, default_model: &str) -> String {
    if requested.trim().is_empty() {
        default_model.to_owned()
    } else {
        requested.to_owned()
    }
}

fn usage_from_counts(prompt_len: usize, completion_len: usize) -> Usage {
    Usage::from_counts(
        u32::try_from(prompt_len).unwrap_or(u32::MAX),
        u32::try_from(completion_len).unwrap_or(u32::MAX),
    )
}

fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn unix_timestamp_nanos() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(1)
}
