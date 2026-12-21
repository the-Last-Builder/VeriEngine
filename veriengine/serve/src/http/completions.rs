//! `/v1/completions` handler and streaming/non-streaming execution.

use std::collections::BTreeMap;
use std::convert::Infallible;
use std::sync::Arc;

use axum::Json;
use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use openai_protocol::completion::{
    CompletionChoice, CompletionPrompt, CompletionRequest, CompletionResponse,
    CompletionStreamChoice, CompletionStreamResponse,
};
use openai_protocol::validated::ValidatedJson;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use veriengine_contract::{AbortFlag, History, QueuedRequest, RequestId};

use crate::bridge::{RequestStream, ServeEngine};
use crate::error::ServeError;
use crate::frontend::TextFrontend;
use crate::parser::StopTracker;

use super::driver::{
    ResponseMeta, SSE_CHANNEL_CAPACITY, SseChunkAction, SseTextSink, StopConfig,
    collect_non_stream_text, drive_sse_tokens, send_sse_done, send_sse_json,
};
use super::pd::extract_pd_handoff;
use super::{
    build_sampling_params, collect_stop_ids, collect_stop_strings, extract_logit_mask,
    extract_tenant_id, resolve_max_tokens, resolve_response_model, unix_timestamp_secs,
    usage_from_counts, validate_common_options,
};

// Raw prompts have no chat turns. The scheduler rounds these checkpoints down to full
// pages, skips already hydrated positions and leaves a token for computing final logits.
fn completion_history(prompt_len: usize, stride: usize) -> History {
    if stride == 0 || prompt_len < stride {
        return History::Flat;
    }
    History::Boundary {
        turn_end_tokens: (stride..=prompt_len).step_by(stride).collect(),
    }
}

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

    let pd_handoff = extract_pd_handoff(&req.other)?;
    let (prompt_tokens, echo_text, prompt_len) = if let Some(ref handoff) = pd_handoff {
        let echo_text = if req.echo {
            let frontend = engine.frontend_arc();
            let ids = handoff.prompt_tokens().to_vec();
            Some(
                tokio::task::spawn_blocking(move || frontend.detokenize(&ids, false))
                    .await
                    .map_err(|err| ServeError::Internal {
                        message: format!("completion echo detokenization failed: {err}"),
                    })??,
            )
        } else {
            None
        };
        (Vec::new(), echo_text, handoff.prompt_tokens().len())
    } else {
        let frontend = engine.frontend_arc();
        let prompt = req.prompt;
        let echo = req.echo;
        let (tokens, echo_text) = tokio::task::spawn_blocking(move || {
            resolve_completion_prompt(&frontend, &prompt, echo)
        })
        .await
        .map_err(|err| ServeError::Internal {
            message: format!("completion tokenization task failed: {err}"),
        })??;
        let len = tokens.len();
        (tokens, echo_text, len)
    };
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
        req.seed.map(i64::cast_unsigned),
    );
    let logit_mask = extract_logit_mask(&req.other)?;
    let tenant_id = extract_tenant_id(&headers, req.user.as_deref());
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

    let mut custom_inputs = BTreeMap::new();
    if req.ignore_eos {
        custom_inputs.insert("veriengine_ignore_eos".to_owned(), vec![1]);
    }
    let queued = QueuedRequest {
        id: RequestId(0),
        tenant_id,
        history: completion_history(prompt_tokens.len(), engine.prefix_checkpoint_stride()),
        prompt_tokens,
        max_tokens,
        sampling,
        want_logprobs: req.logprobs.is_some(),
        logit_mask,
        abort: AbortFlag::new(),
        media_spans: Vec::new(),
        custom_inputs: Arc::new(custom_inputs),
    };

    let req_stream = if let Some(handoff) = pd_handoff {
        let first_is_stop = stop.stop_ids.contains(&handoff.first_token().token_id);
        engine.submit_with_pd_handoff(queued, handoff, max_tokens, first_is_stop)?
    } else {
        engine.submit(queued)?
    };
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
        system_fingerprint: engine.current_system_fingerprint(),
    };
    tracing::debug!(
        request_id = %meta.id,
        endpoint = "/v1/completions",
        stream = req.stream,
        prompt_tokens = prompt_len,
        max_tokens,
        "accepted completion request"
    );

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
        system_fingerprint: Some(meta.system_fingerprint),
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
            system_fingerprint: Some(meta.system_fingerprint.clone()),
            usage: None,
        },
    )
    .await
}

struct CompletionSseSink<'a> {
    tx: &'a mpsc::Sender<Result<Event, Infallible>>,
    meta: &'a ResponseMeta,
    stop_tracker: StopTracker,
}

impl SseTextSink for CompletionSseSink<'_> {
    async fn feed_chunk(&mut self, chunk: &str) -> Result<SseChunkAction, ServeError> {
        let step = self.stop_tracker.push(chunk);
        if !step.emit.is_empty()
            && !send_completion_chunk(self.tx, self.meta, step.emit, None).await
        {
            return Ok(SseChunkAction::Disconnected);
        }
        Ok(match step.matched {
            Some(matched) => SseChunkAction::MatchedStop(matched),
            None => SseChunkAction::Continue,
        })
    }
}

async fn run_completion_sse(
    engine: ServeEngine,
    req_stream: RequestStream,
    tx: mpsc::Sender<Result<Event, Infallible>>,
    meta: ResponseMeta,
    stop: StopConfig,
    echo_text: Option<String>,
) {
    if let Some(echo) = echo_text
        && !echo.is_empty()
        && !send_completion_chunk(&tx, &meta, echo, None).await
    {
        return;
    }

    let mut sink = CompletionSseSink {
        tx: &tx,
        meta: &meta,
        stop_tracker: StopTracker::new(stop.stop_strings.clone(), stop.no_stop_trim),
    };
    let Some(outcome) = drive_sse_tokens(&engine, req_stream, &tx, &stop, &mut sink).await else {
        return;
    };

    if !outcome.stopped_by_string {
        let flushed = sink.stop_tracker.flush();
        if !flushed.is_empty() && !send_completion_chunk(&tx, &meta, flushed, None).await {
            return;
        }
    }

    if !send_completion_chunk(&tx, &meta, String::new(), Some(outcome.finish_reason)).await {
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
                system_fingerprint: Some(meta.system_fingerprint),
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

pub(super) fn resolve_completion_prompt(
    frontend: &TextFrontend,
    prompt: &CompletionPrompt,
    echo: bool,
) -> Result<(Vec<u32>, Option<String>), ServeError> {
    match prompt {
        CompletionPrompt::Text(text) => {
            let tokens = frontend.encode(text, true)?;
            Ok((tokens, echo.then(|| text.clone())))
        }
        CompletionPrompt::Texts(list) => match list.as_slice() {
            [single] => {
                let tokens = frontend.encode(single, true)?;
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
                Some(frontend.detokenize(ids, false)?)
            } else {
                None
            };
            Ok((ids.clone(), echo_str))
        }
        CompletionPrompt::TokenIdBatches(batches) => match batches.as_slice() {
            [single] => {
                let echo_str = if echo {
                    Some(frontend.detokenize(single, false)?)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn completion_history_uses_full_strides_only() {
        assert_eq!(completion_history(1024, 0), History::Flat);
        assert_eq!(completion_history(511, 512), History::Flat);
        assert_eq!(
            completion_history(1024, 512),
            History::Boundary {
                turn_end_tokens: vec![512, 1024]
            }
        );
        assert_eq!(
            completion_history(260, 128),
            History::Boundary {
                turn_end_tokens: vec![128, 256]
            }
        );
    }
}
