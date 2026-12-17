//! `/v1/chat/completions` handler, reasoning/tool parser wiring, and SSE streaming.

use std::collections::BTreeMap;
use std::convert::Infallible;
use std::sync::Arc;

use axum::Json;
use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use openai_protocol::chat::{
    ChatChoice, ChatCompletionMessage, ChatCompletionRequest, ChatCompletionResponse,
    ChatCompletionStreamResponse, ChatMessageDelta, ChatStreamChoice, DEFAULT_SERVICE_TIER,
};
use openai_protocol::common::{Tool, ToolChoice, ToolChoiceValue};
use openai_protocol::validated::ValidatedJson;
use serde_json::Value as JsonValue;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use veriengine_contract::{AbortFlag, History, QueuedRequest, RequestId};

use crate::bridge::{RequestStream, ServeEngine};
use crate::error::ServeError;
use crate::parser::{
    ChatStreamParser, ChatStreamParserConfig, ParsedChatDelta, StopTracker, parse_chat_complete,
};

use super::driver::{
    ResponseMeta, SSE_CHANNEL_CAPACITY, SseChunkAction, SseTextSink, StopConfig,
    collect_non_stream_text, drive_sse_tokens, send_sse_done, send_sse_error, send_sse_json,
};
use super::pd::{PROMPT_STARTS_REASONING_FIELD, extract_pd_handoff};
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

pub(super) fn merge_chat_template_kwargs<'a>(
    base: impl IntoIterator<Item = (&'a String, &'a JsonValue)>,
    thinking_toggle: Option<bool>,
    reasoning_effort: Option<&str>,
    other: &serde_json::Map<String, JsonValue>,
) -> BTreeMap<String, JsonValue> {
    let mut extra_kwargs = BTreeMap::new();
    for (k, v) in base {
        extra_kwargs.insert(k.clone(), v.clone());
    }
    if let Some(thinking) = thinking_toggle {
        extra_kwargs
            .entry("enable_thinking".to_owned())
            .or_insert(JsonValue::Bool(thinking));
    }
    if let Some(enable_val) = other.get("enable_thinking") {
        extra_kwargs
            .entry("enable_thinking".to_owned())
            .or_insert_with(|| enable_val.clone());
    }
    if let Some(effort) = reasoning_effort {
        extra_kwargs
            .entry("reasoning_effort".to_owned())
            .or_insert_with(|| parse_reasoning_effort_value(effort));
    } else if let Some(effort_val) = other.get("reasoning_effort") {
        extra_kwargs
            .entry("reasoning_effort".to_owned())
            .or_insert_with(|| effort_val.clone());
    }
    extra_kwargs
}

fn build_chat_template_kwargs(req: &ChatCompletionRequest) -> BTreeMap<String, JsonValue> {
    merge_chat_template_kwargs(
        req.chat_template_kwargs.iter().flatten(),
        req.thinking_toggle(),
        req.reasoning_effort.as_deref(),
        &req.other,
    )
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

    let extra_kwargs = build_chat_template_kwargs(&req);

    let add_generation_prompt = req
        .add_generation_prompt
        .unwrap_or(!req.continue_final_message);
    let tools_arc: Arc<[Tool]> = req
        .tools
        .as_ref()
        .map(Arc::clone)
        .unwrap_or_else(|| Arc::from(Vec::<Tool>::new()));
    let parse_tools = should_parse_tools(req.tool_choice.as_ref(), !tools_arc.is_empty());

    let pd_handoff = extract_pd_handoff(&req.other)?;
    let output_token_cap = req.output_token_cap();
    let (prompt_tokens, history, media_spans, custom_inputs, prompt_starts_reasoning, prompt_len) =
        if let Some(ref handoff) = pd_handoff {
            let starts_reasoning = req
                .other
                .get(PROMPT_STARTS_REASONING_FIELD)
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            (
                Vec::new(),
                History::Flat,
                Vec::new(),
                BTreeMap::new(),
                starts_reasoning,
                handoff.prompt_tokens().len(),
            )
        } else {
            let frontend = engine.frontend_arc();
            let messages = req.messages;
            let tools_for_render = Arc::clone(&tools_arc);
            let continue_final_message = req.continue_final_message;
            let compute_turn_boundaries = caps.requires_turn_boundaries;
            let rendered = tokio::task::spawn_blocking(move || {
                frontend.render_chat(
                    &messages,
                    (!tools_for_render.is_empty()).then_some(tools_for_render.as_ref()),
                    add_generation_prompt,
                    continue_final_message,
                    &extra_kwargs,
                    compute_turn_boundaries,
                )
            })
            .await
            .map_err(|err| ServeError::Internal {
                message: format!("chat rendering task failed: {err}"),
            })??;
            let len = rendered.prompt_tokens.len();
            (
                rendered.prompt_tokens,
                rendered.history,
                rendered.media_spans,
                rendered.custom_inputs,
                rendered.prompt_starts_reasoning,
                len,
            )
        };

    let max_tokens = resolve_max_tokens(
        output_token_cap,
        prompt_len,
        engine.default_max_tokens(),
        caps.max_context_tokens,
    );

    #[allow(deprecated)]
    let seed = req
        .sampling_seed
        .or_else(|| req.seed.map(i64::cast_unsigned));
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
    let preserve_special_tokens = (req.separate_reasoning
        && engine.reasoning_requires_special_tokens())
        || (parse_tools && engine.tool_requires_special_tokens());
    let stop = StopConfig {
        stop_strings: collect_stop_strings(req.stop.as_ref()),
        stop_ids: collect_stop_ids(
            engine.frontend().eos_token_ids(),
            req.stop_token_ids.as_deref(),
            req.ignore_eos,
        ),
        skip_special_tokens: req.skip_special_tokens && !preserve_special_tokens,
        no_stop_trim: req.no_stop_trim,
    };

    let mut custom_inputs = custom_inputs;
    if req.ignore_eos {
        custom_inputs.insert("veriengine_ignore_eos".to_owned(), vec![1]);
    }
    let queued = QueuedRequest {
        id: RequestId(0),
        tenant_id,
        prompt_tokens,
        max_tokens,
        history,
        sampling,
        want_logprobs: req.logprobs || req.top_logprobs.is_some(),
        logit_mask,
        abort: AbortFlag::new(),
        media_spans,
        custom_inputs: Arc::new(custom_inputs),
    };

    let req_stream = if let Some(handoff) = pd_handoff {
        let first_is_stop = stop.stop_ids.contains(&handoff.first_token().token_id);
        engine.submit_with_pd_handoff(queued, handoff, max_tokens, first_is_stop)?
    } else {
        engine.submit(queued)?
    };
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
        system_fingerprint: engine.current_system_fingerprint(),
    };
    tracing::debug!(
        request_id = %meta.id,
        endpoint = "/v1/chat/completions",
        stream = req.stream,
        prompt_tokens = prompt_len,
        max_tokens,
        "accepted chat completion request"
    );
    let chat_opts = ChatParseOptions {
        separate_reasoning: req.separate_reasoning,
        stream_reasoning: req.stream_reasoning,
        prompt_starts_reasoning,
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
        system_fingerprint: Some(meta.system_fingerprint),
        service_tier: DEFAULT_SERVICE_TIER.to_owned(),
    })
}

struct ChatSseSink<'a> {
    tx: &'a mpsc::Sender<Result<Event, Infallible>>,
    meta: &'a ResponseMeta,
    parser: &'a mut ChatStreamParser,
    sent_role: &'a mut bool,
}

impl SseTextSink for ChatSseSink<'_> {
    async fn feed_chunk(&mut self, chunk: &str) -> Result<SseChunkAction, ServeError> {
        let outcome = self.parser.feed(chunk).await?;
        if !emit_chat_delta(self.tx, self.meta, self.sent_role, outcome.delta).await {
            return Ok(SseChunkAction::Disconnected);
        }
        Ok(match outcome.matched_stop {
            Some(matched) => SseChunkAction::MatchedStop(matched),
            None => SseChunkAction::Continue,
        })
    }
}

async fn run_chat_sse(
    engine: ServeEngine,
    req_stream: RequestStream,
    tx: mpsc::Sender<Result<Event, Infallible>>,
    meta: ResponseMeta,
    stop: StopConfig,
    chat_opts: ChatParseOptions,
) {
    let mut parser = ChatStreamParser::new(
        engine.factories(),
        ChatStreamParserConfig {
            request_tag: req_stream.id().0,
            stop: StopTracker::new(stop.stop_strings.clone(), stop.no_stop_trim),
            reasoning_parser_name: engine.reasoning_parser_name(),
            separate_reasoning: chat_opts.separate_reasoning,
            stream_reasoning: chat_opts.stream_reasoning,
            prompt_starts_reasoning: chat_opts.prompt_starts_reasoning,
            tool_parser_name: engine.tool_parser_name(),
            tools: chat_opts.tools,
            parse_tools: chat_opts.parse_tools,
        },
    );
    let mut sent_role = false;

    let mut sink = ChatSseSink {
        tx: &tx,
        meta: &meta,
        parser: &mut parser,
        sent_role: &mut sent_role,
    };
    let Some(mut outcome) = drive_sse_tokens(&engine, req_stream, &tx, &stop, &mut sink).await
    else {
        return;
    };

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

    if parser.has_tool_calls() && outcome.finish_reason == "stop" {
        outcome.finish_reason = "tool_calls".to_owned();
    }

    let final_role = (!sent_role).then(|| "assistant".to_owned());
    if !send_sse_json(
        &tx,
        &ChatCompletionStreamResponse {
            id: meta.id.clone(),
            object: "chat.completion.chunk".to_owned(),
            created: meta.created,
            model: meta.model.clone(),
            system_fingerprint: Some(meta.system_fingerprint.clone()),
            choices: vec![ChatStreamChoice {
                index: 0,
                delta: ChatMessageDelta {
                    role: final_role,
                    content: None,
                    tool_calls: None,
                    reasoning_content: None,
                },
                logprobs: None,
                finish_reason: Some(outcome.finish_reason),
                matched_stop: outcome.matched_stop,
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
                system_fingerprint: Some(meta.system_fingerprint),
                choices: Vec::new(),
                usage: Some(usage_from_counts(
                    meta.prompt_len,
                    outcome.completion_tokens,
                )),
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
            system_fingerprint: Some(meta.system_fingerprint.clone()),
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

fn parse_reasoning_effort_value(raw: &str) -> JsonValue {
    let trimmed = raw.trim();
    if let Ok(int_val) = trimmed.parse::<i64>() {
        return JsonValue::from(int_val);
    }
    if let Ok(float_val) = trimmed.parse::<f64>()
        && float_val.is_finite()
        && let Some(num) = serde_json::Number::from_f64(float_val)
    {
        return JsonValue::Number(num);
    }
    JsonValue::String(raw.to_owned())
}
