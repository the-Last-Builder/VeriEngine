//! Shared non-streaming token collection and SSE streaming transport helpers.

use std::collections::BTreeSet;
use std::convert::Infallible;

use axum::response::sse::Event;
use serde::Serialize;
use serde_json::Value as JsonValue;
use tokio::sync::mpsc;
use veriengine_contract::{FinishReason, RequestUpdate, TerminalState};

use crate::bridge::{RequestStream, ServeEngine};
use crate::error::ServeError;
use crate::parser::StopTracker;

pub(super) const SSE_CHANNEL_CAPACITY: usize = 64;

pub(super) struct ResponseMeta {
    pub(super) id: String,
    pub(super) model: String,
    pub(super) created: u64,
    pub(super) prompt_len: usize,
    pub(super) include_usage: bool,
    pub(super) system_fingerprint: String,
}

pub(super) struct StopConfig {
    pub(super) stop_strings: Vec<String>,
    pub(super) stop_ids: BTreeSet<u32>,
    pub(super) skip_special_tokens: bool,
    pub(super) no_stop_trim: bool,
}

pub(super) struct CollectedText {
    pub(super) text: String,
    pub(super) completion_tokens: usize,
    pub(super) finish_reason: String,
    pub(super) matched_stop: Option<JsonValue>,
}

pub(super) enum SseChunkAction {
    Continue,
    MatchedStop(String),
    Disconnected,
}

pub(super) struct SseDriveOutcome {
    pub(super) completion_tokens: usize,
    pub(super) finish_reason: String,
    pub(super) matched_stop: Option<JsonValue>,
    pub(super) stopped_by_string: bool,
}

pub(super) trait SseTextSink {
    async fn feed_chunk(&mut self, chunk: &str) -> Result<SseChunkAction, ServeError>;
}

enum SseUpdateControl {
    Update(RequestUpdate),
    Stop,
}

enum TerminalControl {
    Finish(String),
    Stop,
}

/// Drains a non-streaming [`RequestStream`] into detokenized text while enforcing stop token IDs,
/// stop strings, `no_stop_trim`, and terminal settlement checks.
pub(super) async fn collect_non_stream_text(
    engine: &ServeEngine,
    mut req_stream: RequestStream,
    stop: StopConfig,
    prefix_text: Option<String>,
) -> Result<CollectedText, ServeError> {
    let mut detok = engine
        .frontend()
        .incremental_detokenizer(stop.skip_special_tokens);
    let mut stop_tracker = StopTracker::new(stop.stop_strings, stop.no_stop_trim);
    let mut text = prefix_text.unwrap_or_default();
    let mut completion_tokens = 0usize;
    let mut finish_reason = "stop".to_owned();
    let mut matched_stop: Option<JsonValue> = None;
    let mut matched_stop_string = false;
    let mut settled = false;

    'outer: while let Some(update) = req_stream.recv().await {
        for tok in update.tokens {
            if stop.stop_ids.contains(&tok.token_id) {
                completion_tokens = completion_tokens.saturating_add(1);
                if stop.no_stop_trim {
                    let chunk = detok.push(tok.token_id)?;
                    let step = stop_tracker.push(&chunk);
                    text.push_str(&step.emit);
                    if let Some(matched) = step.matched {
                        matched_stop = Some(JsonValue::String(matched));
                        matched_stop_string = true;
                    }
                }
                if matched_stop.is_none() {
                    matched_stop = Some(JsonValue::from(tok.token_id));
                }
                finish_reason = "stop".to_owned();
                settled = true;
                req_stream.abort();
                break 'outer;
            }
            completion_tokens = completion_tokens.saturating_add(1);
            let chunk = detok.push(tok.token_id)?;
            if !chunk.is_empty() {
                let step = stop_tracker.push(&chunk);
                text.push_str(&step.emit);
                if let Some(matched) = step.matched {
                    matched_stop = Some(JsonValue::String(matched));
                    matched_stop_string = true;
                    finish_reason = "stop".to_owned();
                    settled = true;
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
                    settled = true;
                    break;
                }
                TerminalState::Finished(FinishReason::Length) => {
                    finish_reason = "length".to_owned();
                    settled = true;
                    break;
                }
                TerminalState::Finished(FinishReason::EngineError(msg)) => {
                    return Err(ServeError::Internal { message: msg });
                }
                TerminalState::Finished(_) => {
                    finish_reason = "stop".to_owned();
                    settled = true;
                    break;
                }
                TerminalState::Rejected(reason) => {
                    return Err(ServeError::from_reject(reason));
                }
                TerminalState::Aborted => {
                    return Err(ServeError::ServiceUnavailable {
                        message: "request aborted by scheduler".to_owned(),
                    });
                }
                _ => {
                    return Err(ServeError::Internal {
                        message: "unrecognized terminal state from scheduler".to_owned(),
                    });
                }
            }
        }
    }

    if !settled {
        return Err(ServeError::Internal {
            message: "scheduler closed stream unexpectedly".to_owned(),
        });
    }

    if !matched_stop_string {
        let trailing = detok.finish()?;
        if !trailing.is_empty() {
            let step = stop_tracker.push(&trailing);
            text.push_str(&step.emit);
            if let Some(matched) = step.matched {
                if matched_stop.is_none() {
                    matched_stop = Some(JsonValue::String(matched));
                }
                finish_reason = "stop".to_owned();
            }
        }
        text.push_str(&stop_tracker.flush());
    }

    Ok(CollectedText {
        text,
        completion_tokens,
        finish_reason,
        matched_stop,
    })
}

/// Drives a streaming [`RequestStream`] through incremental detokenization, stop-token-ID checks,
/// `no_stop_trim`, client-disconnect cancellation, and terminal event handling, forwarding each
/// non-empty detokenized text chunk to `sink`.
///
/// Returns `None` if the client disconnected or an error frame was already sent.
pub(super) async fn drive_sse_tokens<S: SseTextSink>(
    engine: &ServeEngine,
    mut req_stream: RequestStream,
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    stop: &StopConfig,
    sink: &mut S,
) -> Option<SseDriveOutcome> {
    let mut detok = engine
        .frontend()
        .incremental_detokenizer(stop.skip_special_tokens);
    let mut completion_tokens = 0usize;
    let mut finish_reason = "stop".to_owned();
    let mut matched_stop: Option<JsonValue> = None;
    let mut stopped_early = false;
    let mut stopped_by_string = false;

    loop {
        let update = match next_sse_update(tx, &mut req_stream).await {
            SseUpdateControl::Update(u) => u,
            SseUpdateControl::Stop => return None,
        };

        for tok in update.tokens {
            if stop.stop_ids.contains(&tok.token_id) {
                completion_tokens = completion_tokens.saturating_add(1);
                if stop.no_stop_trim {
                    match detok.push(tok.token_id) {
                        Ok(chunk) if !chunk.is_empty() => match sink.feed_chunk(&chunk).await {
                            Ok(SseChunkAction::Disconnected) => return None,
                            Ok(SseChunkAction::Continue) => {}
                            Ok(SseChunkAction::MatchedStop(matched)) => {
                                matched_stop = Some(JsonValue::String(matched));
                                stopped_by_string = true;
                            }
                            Err(err) => {
                                let _ = send_sse_error(tx, &err).await;
                                return None;
                            }
                        },
                        Ok(_) => {}
                        Err(err) => {
                            let _ = send_sse_error(tx, &err).await;
                            return None;
                        }
                    }
                }
                if matched_stop.is_none() {
                    matched_stop = Some(JsonValue::from(tok.token_id));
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
                    let _ = send_sse_error(tx, &err).await;
                    return None;
                }
            };
            if !chunk.is_empty() {
                match sink.feed_chunk(&chunk).await {
                    Ok(SseChunkAction::Continue) => {}
                    Ok(SseChunkAction::MatchedStop(matched)) => {
                        matched_stop = Some(JsonValue::String(matched));
                        finish_reason = "stop".to_owned();
                        stopped_early = true;
                        stopped_by_string = true;
                        req_stream.abort();
                        break;
                    }
                    Ok(SseChunkAction::Disconnected) => return None,
                    Err(err) => {
                        let _ = send_sse_error(tx, &err).await;
                        return None;
                    }
                }
            }
        }

        if stopped_early {
            break;
        }

        if let Some(terminal) = update.terminal {
            match handle_sse_terminal(tx, &mut req_stream, terminal).await {
                TerminalControl::Finish(reason) => {
                    finish_reason = reason;
                    break;
                }
                TerminalControl::Stop => return None,
            }
        }
    }

    if !stopped_by_string {
        match detok.finish() {
            Ok(trailing) if !trailing.is_empty() => match sink.feed_chunk(&trailing).await {
                Ok(SseChunkAction::Continue) => {}
                Ok(SseChunkAction::MatchedStop(matched)) => {
                    if matched_stop.is_none() {
                        matched_stop = Some(JsonValue::String(matched));
                    }
                    finish_reason = "stop".to_owned();
                    stopped_by_string = true;
                }
                Ok(SseChunkAction::Disconnected) => return None,
                Err(err) => {
                    let _ = send_sse_error(tx, &err).await;
                    return None;
                }
            },
            Ok(_) => {}
            Err(err) => {
                let _ = send_sse_error(tx, &err).await;
                return None;
            }
        }
    }

    Some(SseDriveOutcome {
        completion_tokens,
        finish_reason,
        matched_stop,
        stopped_by_string,
    })
}

/// Awaits the next scheduler update for an SSE stream while cancelling immediately on client drop.
async fn next_sse_update(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    req_stream: &mut RequestStream,
) -> SseUpdateControl {
    tokio::select! {
        biased;
        _ = tx.closed() => {
            // Client disconnected: dropping `req_stream` flips AbortFlag immediately.
            SseUpdateControl::Stop
        }
        maybe_update = req_stream.recv() => {
            match maybe_update {
                Some(u) => SseUpdateControl::Update(u),
                None => {
                    tracing::warn!("scheduler closed SSE stream unexpectedly");
                    let _ = send_sse_error(
                        tx,
                        &ServeError::Internal {
                            message: "scheduler closed stream unexpectedly".to_owned(),
                        },
                    )
                    .await;
                    SseUpdateControl::Stop
                }
            }
        }
    }
}

/// Settles a terminal scheduler event on an SSE stream, emitting an error frame when appropriate.
async fn handle_sse_terminal(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    req_stream: &mut RequestStream,
    terminal: TerminalState,
) -> TerminalControl {
    req_stream.mark_completed();
    match terminal {
        TerminalState::Finished(FinishReason::Stop) => TerminalControl::Finish("stop".to_owned()),
        TerminalState::Finished(FinishReason::Length) => {
            TerminalControl::Finish("length".to_owned())
        }
        TerminalState::Finished(FinishReason::EngineError(msg)) => {
            let _ = send_sse_error(tx, &ServeError::Internal { message: msg }).await;
            TerminalControl::Stop
        }
        TerminalState::Finished(_) => TerminalControl::Finish("stop".to_owned()),
        TerminalState::Rejected(reason) => {
            let _ = send_sse_error(tx, &ServeError::from_reject(reason)).await;
            TerminalControl::Stop
        }
        TerminalState::Aborted => TerminalControl::Stop,
        _ => {
            let _ = send_sse_error(
                tx,
                &ServeError::Internal {
                    message: "unrecognized terminal state from scheduler".to_owned(),
                },
            )
            .await;
            TerminalControl::Stop
        }
    }
}

pub(super) async fn send_sse_json<T: Serialize>(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    payload: &T,
) -> bool {
    let Ok(data) = serde_json::to_string(payload) else {
        return false;
    };
    tx.send(Ok(Event::default().data(data))).await.is_ok()
}

pub(super) async fn send_sse_error(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    err: &ServeError,
) -> bool {
    tracing::warn!(error = %err, "sending SSE error frame");
    send_sse_json(tx, &err.to_error_response()).await
}

pub(super) async fn send_sse_done(tx: &mpsc::Sender<Result<Event, Infallible>>) {
    let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
}
