//! Optional disaggregated Prefill/Decode (`/pd/*`) HTTP control endpoints and inline
//! `"veriengine_pd_handoff"` payload parser.

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::Arc;

use axum::Json;
use axum::extract::State;
use axum::http::HeaderMap;
use openai_protocol::chat::ChatMessage;
use openai_protocol::common::Tool;
use openai_protocol::completion::CompletionPrompt;
use serde::{Deserialize, Serialize};
use serde_json::{Map as JsonMap, Value as JsonValue};
use veriengine_contract::{
    AbortFlag, FinishReason, History, QueuedRequest, RequestId, TerminalState,
};
use veriengine_runtime::{PdController, PdHandoffToken};

use crate::bridge::ServeEngine;
use crate::error::ServeError;

use super::chat::merge_chat_template_kwargs;
use super::completions::resolve_completion_prompt;
use super::{build_sampling_params, extract_logit_mask, extract_tenant_id, map_admin_diagnostic};

pub(super) const PD_HANDOFF_FIELD: &str = "veriengine_pd_handoff";
pub(super) const PROMPT_STARTS_REASONING_FIELD: &str = "veriengine_prompt_starts_reasoning";

#[derive(Serialize)]
pub(super) struct PdEndpointResponse {
    node_id: u64,
    bound_addr: String,
}

#[derive(Deserialize)]
pub(super) struct PdConnectPeerRequest {
    peer_addr: String,
}

#[derive(Serialize)]
pub(super) struct PdConnectPeerResponse {
    peer_node_id: u64,
}

#[derive(Deserialize)]
pub(super) struct PdRevokeExportRequest {
    request_id: u64,
}

#[derive(Serialize)]
pub(super) struct PdRevokeExportResponse {
    revoked: bool,
    request_id: u64,
}

#[derive(Deserialize)]
pub(super) struct PdExportRequest {
    peer_node_id: u64,
    #[serde(default)]
    messages: Option<Vec<ChatMessage>>,
    #[serde(default)]
    prompt: Option<CompletionPrompt>,
    #[serde(default)]
    tools: Option<Vec<Tool>>,
    #[serde(default)]
    chat_template_kwargs: Option<BTreeMap<String, JsonValue>>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    add_generation_prompt: Option<bool>,
    #[serde(default)]
    continue_final_message: bool,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<i32>,
    #[serde(default)]
    seed: Option<i64>,
    #[serde(default)]
    user: Option<String>,
    #[serde(flatten)]
    other: JsonMap<String, JsonValue>,
}

#[derive(Serialize)]
pub(super) struct PdExportResponse {
    request_id: u64,
    first_token_id: u32,
    prompt_starts_reasoning: bool,
    handoff_token: PdHandoffToken,
}

struct PdExportCleanupGuard {
    pd: PdController,
    req_id: RequestId,
    armed: bool,
}

impl PdExportCleanupGuard {
    fn new(pd: PdController, req_id: RequestId) -> Self {
        Self {
            pd,
            req_id,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for PdExportCleanupGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        if self.pd.cancel_pending_export(self.req_id).is_some() {
            let pd = self.pd.clone();
            let req_id = self.req_id;
            drop(tokio::task::spawn_blocking(move || {
                let _ = pd.revoke_export(req_id);
            }));
        }
    }
}

pub(super) fn extract_pd_handoff(
    other: &JsonMap<String, JsonValue>,
) -> Result<Option<PdHandoffToken>, ServeError> {
    let Some(val) = other.get(PD_HANDOFF_FIELD) else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let token = match val {
        JsonValue::String(raw) => PdHandoffToken::from_json(raw).map_err(|err| {
            ServeError::bad_request(
                Some(PD_HANDOFF_FIELD),
                "invalid_pd_handoff",
                err.to_string(),
            )
        })?,
        JsonValue::Object(_) => {
            serde_json::from_value::<PdHandoffToken>(val.clone()).map_err(|err| {
                ServeError::bad_request(
                    Some(PD_HANDOFF_FIELD),
                    "invalid_pd_handoff",
                    format!("failed to parse veriengine_pd_handoff object: {err}"),
                )
            })?
        }
        _ => {
            return Err(ServeError::bad_request(
                Some(PD_HANDOFF_FIELD),
                "invalid_pd_handoff",
                "veriengine_pd_handoff must be a PdHandoffToken JSON object or JSON string",
            ));
        }
    };
    Ok(Some(token))
}

pub(super) async fn pd_endpoint_handler(
    State(engine): State<ServeEngine>,
) -> Result<Json<PdEndpointResponse>, ServeError> {
    let Some(pd) = engine.pd_controller() else {
        return Err(ServeError::ServiceUnavailable {
            message: "no PdController attached to this serving engine".to_owned(),
        });
    };
    let (Some(node_id), Some(bound_addr)) = (pd.node_id(), pd.bound_addr()) else {
        return Err(ServeError::ServiceUnavailable {
            message: "P/D endpoint is not yet bound by the scheduler backend".to_owned(),
        });
    };
    Ok(Json(PdEndpointResponse {
        node_id,
        bound_addr: bound_addr.to_string(),
    }))
}

pub(super) async fn pd_connect_peer_handler(
    State(engine): State<ServeEngine>,
    Json(req): Json<PdConnectPeerRequest>,
) -> Result<Json<PdConnectPeerResponse>, ServeError> {
    let Some(pd) = engine.pd_controller().cloned() else {
        return Err(ServeError::ServiceUnavailable {
            message: "no PdController attached to this serving engine".to_owned(),
        });
    };
    let peer_addr: SocketAddr = req.peer_addr.trim().parse().map_err(|err| {
        ServeError::bad_request(
            Some("peer_addr"),
            "invalid_peer_addr",
            format!("invalid peer SocketAddr `{}`: {err}", req.peer_addr),
        )
    })?;
    let peer_node_id = tokio::task::spawn_blocking(move || pd.connect_peer(peer_addr))
        .await
        .map_err(|err| ServeError::Internal {
            message: format!("pd connect_peer task join failed: {err}"),
        })?
        .map_err(map_admin_diagnostic)?;
    Ok(Json(PdConnectPeerResponse { peer_node_id }))
}

pub(super) async fn pd_revoke_export_handler(
    State(engine): State<ServeEngine>,
    Json(req): Json<PdRevokeExportRequest>,
) -> Result<Json<PdRevokeExportResponse>, ServeError> {
    let Some(pd) = engine.pd_controller().cloned() else {
        return Err(ServeError::ServiceUnavailable {
            message: "no PdController attached to this serving engine".to_owned(),
        });
    };
    let req_id = RequestId(req.request_id);
    tokio::task::spawn_blocking(move || pd.revoke_export(req_id))
        .await
        .map_err(|err| ServeError::Internal {
            message: format!("pd revoke_export task join failed: {err}"),
        })?
        .map_err(map_admin_diagnostic)?;
    Ok(Json(PdRevokeExportResponse {
        revoked: true,
        request_id: req.request_id,
    }))
}

pub(super) async fn pd_export_handler(
    State(engine): State<ServeEngine>,
    headers: HeaderMap,
    Json(req): Json<PdExportRequest>,
) -> Result<Json<PdExportResponse>, ServeError> {
    let Some(pd) = engine.pd_controller().cloned() else {
        return Err(ServeError::ServiceUnavailable {
            message: "no PdController attached to this serving engine".to_owned(),
        });
    };
    let caps = engine.capabilities();
    let frontend = engine.frontend_arc();

    let (prompt_tokens, history, media_spans, custom_inputs, prompt_starts_reasoning) =
        match (req.messages, req.prompt) {
            (Some(messages), None) => {
                let tools = req.tools.unwrap_or_default();
                let extra_kwargs = merge_chat_template_kwargs(
                    req.chat_template_kwargs.iter().flatten(),
                    None,
                    req.reasoning_effort.as_deref(),
                    &req.other,
                );
                let add_gen = req
                    .add_generation_prompt
                    .unwrap_or(!req.continue_final_message);
                let continue_final = req.continue_final_message;
                let compute_boundaries = caps.requires_turn_boundaries;
                let rendered = tokio::task::spawn_blocking(move || {
                    frontend.render_chat(
                        &messages,
                        (!tools.is_empty()).then_some(tools.as_slice()),
                        add_gen,
                        continue_final,
                        &extra_kwargs,
                        compute_boundaries,
                    )
                })
                .await
                .map_err(|err| ServeError::Internal {
                    message: format!("pd export chat rendering failed: {err}"),
                })??;
                (
                    rendered.prompt_tokens,
                    rendered.history,
                    rendered.media_spans,
                    Arc::new(rendered.custom_inputs),
                    rendered.prompt_starts_reasoning,
                )
            }
            (None, Some(prompt)) => {
                let (tokens, _) = tokio::task::spawn_blocking(move || {
                    resolve_completion_prompt(&frontend, &prompt, false)
                })
                .await
                .map_err(|err| ServeError::Internal {
                    message: format!("pd export prompt tokenization failed: {err}"),
                })??;
                (
                    tokens,
                    History::Flat,
                    Vec::new(),
                    Arc::new(BTreeMap::new()),
                    false,
                )
            }
            _ => {
                return Err(ServeError::bad_request(
                    Some("messages"),
                    "invalid_pd_export_request",
                    "specify exactly one of `messages` or `prompt`",
                ));
            }
        };

    let seed = req.seed.map(i64::cast_unsigned);
    let sampling = build_sampling_params(
        caps,
        engine.frontend().default_sampling(),
        req.temperature,
        req.top_p,
        req.top_k,
        seed,
    );
    let logit_mask = extract_logit_mask(&req.other)?;
    let tenant_id = extract_tenant_id(&headers, req.user.as_deref());

    let queued = QueuedRequest {
        id: RequestId(0),
        tenant_id,
        prompt_tokens,
        max_tokens: 1,
        history,
        sampling,
        want_logprobs: false,
        logit_mask,
        abort: AbortFlag::new(),
        media_spans,
        custom_inputs,
    };

    let mut req_stream = engine.submit_for_pd_export(queued, req.peer_node_id)?;
    let req_id = req_stream.id();
    let mut guard = PdExportCleanupGuard::new(pd.clone(), req_id);

    let mut settled = false;
    while let Some(update) = req_stream.recv().await {
        if let Some(terminal) = update.terminal {
            req_stream.mark_completed();
            match terminal {
                TerminalState::Finished(FinishReason::EngineError(msg)) => {
                    return Err(ServeError::Internal { message: msg });
                }
                TerminalState::Finished(_) => {
                    settled = true;
                    break;
                }
                TerminalState::Rejected(reason) => {
                    return Err(ServeError::from_reject(reason));
                }
                TerminalState::Aborted => {
                    return Err(ServeError::ServiceUnavailable {
                        message: "pd export request aborted by scheduler".to_owned(),
                    });
                }
                _ => {
                    return Err(ServeError::Internal {
                        message: "unrecognized terminal state during pd export".to_owned(),
                    });
                }
            }
        }
    }
    if !settled {
        return Err(ServeError::Internal {
            message: "scheduler closed stream before pd export completed".to_owned(),
        });
    }

    let Some(handoff_token) = pd.take_exported_handoff(req_id) else {
        return Err(ServeError::Internal {
            message: format!(
                "pd export for request {} completed without producing a PdHandoffToken",
                req_id.0
            ),
        });
    };
    guard.disarm();
    let first_token_id = handoff_token.first_token().token_id;
    Ok(Json(PdExportResponse {
        request_id: req_id.0,
        first_token_id,
        prompt_starts_reasoning,
        handoff_token,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pd_export_request_preserves_enable_thinking_and_reasoning_effort() {
        let req_float: PdExportRequest = serde_json::from_value(serde_json::json!({
            "peer_node_id": 2,
            "messages": [{"role": "user", "content": "hi"}],
            "enable_thinking": false,
            "reasoning_effort": "0.5"
        }))
        .expect("parse PdExportRequest with float reasoning_effort");
        let kwargs = merge_chat_template_kwargs(
            req_float.chat_template_kwargs.iter().flatten(),
            None,
            req_float.reasoning_effort.as_deref(),
            &req_float.other,
        );
        assert_eq!(kwargs.get("enable_thinking"), Some(&JsonValue::Bool(false)));
        assert_eq!(
            kwargs.get("reasoning_effort"),
            Some(&serde_json::json!(0.5))
        );

        let req_str: PdExportRequest = serde_json::from_value(serde_json::json!({
            "peer_node_id": 2,
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"custom_flag": true},
            "enable_thinking": true,
            "reasoning_effort": "high"
        }))
        .expect("parse PdExportRequest with string reasoning_effort");
        let kwargs_str = merge_chat_template_kwargs(
            req_str.chat_template_kwargs.iter().flatten(),
            None,
            req_str.reasoning_effort.as_deref(),
            &req_str.other,
        );
        assert_eq!(kwargs_str.get("custom_flag"), Some(&JsonValue::Bool(true)));
        assert_eq!(
            kwargs_str.get("enable_thinking"),
            Some(&JsonValue::Bool(true))
        );
        assert_eq!(
            kwargs_str.get("reasoning_effort"),
            Some(&JsonValue::String("high".to_owned()))
        );
    }
}
