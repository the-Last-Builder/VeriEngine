//! OpenAI-compatible HTTP/SSE routes (`/health`, `/v1/models`, `/v1/completions`,
//! `/v1/chat/completions`) built on `axum` and `openai-protocol`.

mod chat;
mod completions;
mod driver;

use std::collections::BTreeSet;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::{DefaultBodyLimit, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use makos_contract::{Capabilities, SamplingParams, SchedulerMetrics, TenantId};
use openai_protocol::common::{ResponseFormat, StringOrArray, Usage};
use openai_protocol::models::{ListModelsResponse, ModelObject};
use serde::Serialize;
use serde_json::{Map as JsonMap, Value as JsonValue};

use crate::bridge::{EngineState, ServeEngine};
use crate::error::ServeError;
use crate::frontend::DefaultSampling;

use chat::chat_completions_handler;
use completions::completions_handler;

const TENANT_HEADER: &str = "x-makos-tenant";

/// Builds the Axum router exposing `/health`, `/v1/models`, `/v1/completions`, and
/// `/v1/chat/completions`, enforcing [`ServeEngine::max_body_bytes`] via [`DefaultBodyLimit`].
pub fn build_router(engine: ServeEngine) -> Router {
    let max_body_bytes = engine.max_body_bytes();
    Router::new()
        .route("/health", get(health_handler))
        .route("/v1/models", get(list_models_handler))
        .route("/v1/completions", post(completions_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .layer(DefaultBodyLimit::max(max_body_bytes))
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
