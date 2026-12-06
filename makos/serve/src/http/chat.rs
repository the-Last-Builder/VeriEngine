//! `/v1/chat/completions` handler, reasoning/tool parser wiring, and SSE streaming.

use std::collections::BTreeMap;
use std::convert::Infallible;
use std::sync::Arc;

use axum::Json;
use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use makos_contract::{AbortFlag, QueuedRequest, RequestId};
use openai_protocol::chat::{
    ChatChoice, ChatCompletionMessage, ChatCompletionRequest, ChatCompletionResponse,
    ChatCompletionStreamResponse, ChatMessageDelta, ChatStreamChoice, DEFAULT_SERVICE_TIER,
};
use openai_protocol::common::{Tool, ToolChoice, ToolChoiceValue};
use openai_protocol::validated::ValidatedJson;
use serde_json::Value as JsonValue;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use crate::bridge::{RequestStream, ServeEngine};
use crate::error::ServeError;
use crate::parser::{ChatStreamParser, ParsedChatDelta, StopTracker, parse_chat_complete};

use super::driver::{
    ResponseMeta, SSE_CHANNEL_CAPACITY, SseUpdateControl, StopConfig, TerminalControl,
    collect_non_stream_text, handle_sse_terminal, next_sse_update, send_sse_done, send_sse_error,
    send_sse_json,
};
use super::{
    build_sampling_params, collect_stop_ids, collect_stop_strings, extract_logit_mask,
    extract_tenant_id, resolve_max_tokens, resolve_response_model, unix_timestamp_secs,
    usage_from_counts, validate_common_options,
};

struct ChatParseOptions {
    separate_reasoning: bool,
    stream_reasoning: bool,
    prompt_starts_reasoning: bool,
    tools: Arc<[Tool]>,
    parse_tools: bool,
}

pub(super) async fn chat_completions_handler(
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
    let meta = ResponseMeta {
        id: format!("chatcmpl-{}", req_stream.id().0),
        model: resolve_response_model(&req.model, engine.model_id()),
        created: unix_timestamp_secs(),
        prompt_len,
        include_usage: req
            .stream_options
            .as_ref()
            .and_then(|o| o.include_usage)
            .unwrap_or(false),
    };
    let stop = StopConfig {
        stop_strings: collect_stop_strings(req.stop.as_ref()),
        stop_ids: collect_stop_ids(
            engine.frontend().eos_token_ids(),
            req.stop_token_ids.as_deref(),
            req.ignore_eos,
        ),
        skip_special_tokens: req.skip_special_tokens && !engine.reasoning_requires_special_tokens(),
        no_stop_trim: req.no_stop_trim,
    };
    let chat_opts = ChatParseOptions {
        separate_reasoning: req.separate_reasoning,
        stream_reasoning: req.stream_reasoning,
        prompt_starts_reasoning: rendered.prompt_starts_reasoning,
        tools: tools_arc,
        parse_tools,
    };

    if req.stream {
        let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(SSE_CHANNEL_CAPACITY);
        let engine_clone = engine.clone();
        tokio::spawn(async move {
            run_chat_sse(engine_clone, req_stream, tx, meta, stop, chat_opts).await;
        });

        let stream = ReceiverStream::new(rx);
        return Ok(Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response());
    }

    let response = run_chat_non_stream(&engine, req_stream, meta, stop, chat_opts).await?;
    Ok(Json(response).into_response())
}

async fn run_chat_non_stream(
    engine: &ServeEngine,
    req_stream: RequestStream,
    meta: ResponseMeta,
    stop: StopConfig,
    chat_opts: ChatParseOptions,
) -> Result<ChatCompletionResponse, ServeError> {
    let request_tag = req_stream.id().0;
    let collected = collect_non_stream_text(engine, req_stream, stop, None).await?;

    let parsed = parse_chat_complete(
        request_tag,
        &collected.text,
        engine.factories(),
        engine.reasoning_parser_name(),
        chat_opts.separate_reasoning,
        chat_opts.prompt_starts_reasoning,
        engine.tool_parser_name(),
        &chat_opts.tools,
        chat_opts.parse_tools,
    )
    .await?;

    let mut finish_reason = collected.finish_reason;
    if !parsed.tool_calls.is_empty() && finish_reason == "stop" {
        finish_reason = "tool_calls".to_owned();
    }

    Ok(ChatCompletionResponse {
        id: meta.id,
        object: "chat.completion".to_owned(),
        created: meta.created,
        model: meta.model,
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
            matched_stop: collected.matched_stop,
            hidden_states: None,
        }],
        usage: Some(usage_from_counts(
            meta.prompt_len,
            collected.completion_tokens,
        )),
        system_fingerprint: None,
        service_tier: DEFAULT_SERVICE_TIER.to_owned(),
    })
}

async fn run_chat_sse(
    engine: ServeEngine,
    mut req_stream: RequestStream,
    tx: mpsc::Sender<Result<Event, Infallible>>,
    meta: ResponseMeta,
    stop: StopConfig,
    chat_opts: ChatParseOptions,
) {
    let mut detok = engine
        .frontend()
        .incremental_detokenizer(stop.skip_special_tokens);
    let mut parser = ChatStreamParser::new(
        req_stream.id().0,
        StopTracker::new(stop.stop_strings, stop.no_stop_trim),
        engine.factories(),
        engine.reasoning_parser_name(),
        chat_opts.separate_reasoning,
        chat_opts.stream_reasoning,
        chat_opts.prompt_starts_reasoning,
        engine.tool_parser_name(),
        chat_opts.tools,
        chat_opts.parse_tools,
    );
    let mut completion_tokens = 0usize;
    let mut finish_reason = "stop".to_owned();
    let mut matched_stop: Option<JsonValue> = None;
    let mut sent_role = false;
    let mut stopped_early = false;

    loop {
        let update = match next_sse_update(&tx, &mut req_stream).await {
            SseUpdateControl::Update(u) => u,
            SseUpdateControl::Stop => return,
        };

        for tok in update.tokens {
            if stop.stop_ids.contains(&tok.token_id) {
                completion_tokens = completion_tokens.saturating_add(1);
                if stop.no_stop_trim {
                    match detok.push(tok.token_id) {
                        Ok(chunk) if !chunk.is_empty() => match parser.feed(&chunk).await {
                            Ok(outcome) => {
                                if !emit_chat_delta(&tx, &meta, &mut sent_role, outcome.delta).await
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
                        if !emit_chat_delta(&tx, &meta, &mut sent_role, outcome.delta).await {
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
            match handle_sse_terminal(&tx, &mut req_stream, terminal).await {
                TerminalControl::Finish(reason) => {
                    finish_reason = reason;
                    break;
                }
                TerminalControl::Stop => return,
            }
        }
    }

    if !stopped_early {
        match detok.finish() {
            Ok(trailing) if !trailing.is_empty() => match parser.feed(&trailing).await {
                Ok(outcome) => {
                    if !emit_chat_delta(&tx, &meta, &mut sent_role, outcome.delta).await {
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
            if !emit_chat_delta(&tx, &meta, &mut sent_role, final_delta).await {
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
            id: meta.id.clone(),
            object: "chat.completion.chunk".to_owned(),
            created: meta.created,
            model: meta.model.clone(),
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

    if meta.include_usage
        && !send_sse_json(
            &tx,
            &ChatCompletionStreamResponse {
                id: meta.id,
                object: "chat.completion.chunk".to_owned(),
                created: meta.created,
                model: meta.model,
                system_fingerprint: None,
                choices: Vec::new(),
                usage: Some(usage_from_counts(meta.prompt_len, completion_tokens)),
            },
        )
        .await
    {
        return;
    }

    send_sse_done(&tx).await;
}

async fn emit_chat_delta(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    meta: &ResponseMeta,
    sent_role: &mut bool,
    delta: ParsedChatDelta,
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
            id: meta.id.clone(),
            object: "chat.completion.chunk".to_owned(),
            created: meta.created,
            model: meta.model.clone(),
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

fn should_parse_tools(tool_choice: Option<&ToolChoice>, has_tools: bool) -> bool {
    if !has_tools {
        return false;
    }
    !matches!(tool_choice, Some(ToolChoice::Value(ToolChoiceValue::None)))
}
