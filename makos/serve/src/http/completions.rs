//! `/v1/completions` handler and streaming/non-streaming execution.

use std::convert::Infallible;

use axum::Json;
use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use makos_contract::{AbortFlag, History, QueuedRequest, RequestId};
use openai_protocol::completion::{
    CompletionChoice, CompletionPrompt, CompletionRequest, CompletionResponse,
    CompletionStreamChoice, CompletionStreamResponse,
};
use openai_protocol::validated::ValidatedJson;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use crate::bridge::{RequestStream, ServeEngine};
use crate::error::ServeError;
use crate::parser::StopTracker;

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

pub(super) async fn completions_handler(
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
    let meta = ResponseMeta {
        id: format!("cmpl-{}", req_stream.id().0),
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
        skip_special_tokens: req.skip_special_tokens,
        no_stop_trim: req.no_stop_trim,
    };

    if req.stream {
        let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(SSE_CHANNEL_CAPACITY);
        let engine_clone = engine.clone();
        tokio::spawn(async move {
            run_completion_sse(engine_clone, req_stream, tx, meta, stop, echo_text).await;
        });

        let stream = ReceiverStream::new(rx);
        return Ok(Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response());
    }

    let response = run_completion_non_stream(&engine, req_stream, meta, stop, echo_text).await?;
    Ok(Json(response).into_response())
}

async fn run_completion_non_stream(
    engine: &ServeEngine,
    req_stream: RequestStream,
    meta: ResponseMeta,
    stop: StopConfig,
    echo_text: Option<String>,
) -> Result<CompletionResponse, ServeError> {
    let collected = collect_non_stream_text(engine, req_stream, stop, echo_text).await?;

    Ok(CompletionResponse {
        id: meta.id,
        object: "text_completion".to_owned(),
        created: meta.created,
        model: meta.model,
        choices: vec![CompletionChoice {
            text: collected.text,
            index: 0,
            logprobs: None,
            finish_reason: Some(collected.finish_reason),
            matched_stop: collected.matched_stop,
        }],
        usage: Some(usage_from_counts(
            meta.prompt_len,
            collected.completion_tokens,
        )),
        system_fingerprint: None,
    })
}

async fn send_completion_chunk(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    meta: &ResponseMeta,
    text: String,
    finish_reason: Option<String>,
) -> bool {
    send_sse_json(
        tx,
        &CompletionStreamResponse {
            id: meta.id.clone(),
            object: "text_completion".to_owned(),
            created: meta.created,
            choices: vec![CompletionStreamChoice {
                text,
                index: 0,
                logprobs: None,
                finish_reason,
            }],
            model: meta.model.clone(),
            system_fingerprint: None,
            usage: None,
        },
    )
    .await
}

async fn run_completion_sse(
    engine: ServeEngine,
    mut req_stream: RequestStream,
    tx: mpsc::Sender<Result<Event, Infallible>>,
    meta: ResponseMeta,
    stop: StopConfig,
    echo_text: Option<String>,
) {
    let mut detok = engine
        .frontend()
        .incremental_detokenizer(stop.skip_special_tokens);
    let mut stop_tracker = StopTracker::new(stop.stop_strings, stop.no_stop_trim);
    let mut completion_tokens = 0usize;
    let mut finish_reason = "stop".to_owned();
    let mut stopped_early = false;

    if let Some(echo) = echo_text
        && !echo.is_empty()
        && !send_completion_chunk(&tx, &meta, echo, None).await
    {
        return;
    }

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
                        Ok(chunk) => {
                            let step = stop_tracker.push(&chunk);
                            if !step.emit.is_empty()
                                && !send_completion_chunk(&tx, &meta, step.emit, None).await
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
                    && !send_completion_chunk(&tx, &meta, step.emit, None).await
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
            && !send_completion_chunk(&tx, &meta, trailing_emit, None).await
        {
            return;
        }
    }

    if !send_completion_chunk(&tx, &meta, String::new(), Some(finish_reason)).await {
        return;
    }

    if meta.include_usage
        && !send_sse_json(
            &tx,
            &CompletionStreamResponse {
                id: meta.id,
                object: "text_completion".to_owned(),
                created: meta.created,
                choices: Vec::new(),
                model: meta.model,
                system_fingerprint: None,
                usage: Some(usage_from_counts(meta.prompt_len, completion_tokens)),
            },
        )
        .await
    {
        return;
    }

    send_sse_done(&tx).await;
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
