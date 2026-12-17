//! OpenAI-compatible HTTP/SSE routes (`/health`, `/v1/models`, `/v1/completions`,
//! `/v1/chat/completions`) built on `axum` and `openai-protocol`.

mod chat;
mod completions;
mod driver;
mod pd;

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::{ConnectInfo, DefaultBodyLimit, Extension, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use openai_protocol::common::{ResponseFormat, StringOrArray, Usage};
use openai_protocol::models::{ListModelsResponse, ModelObject};
use serde::{Deserialize, Serialize};
use serde_json::{Map as JsonMap, Value as JsonValue};
use veriengine_contract::{
    Capabilities, ErrorCategory, SamplingParams, SchedulerMetrics, TenantId,
};
use veriengine_runtime::RuntimeStatusSnapshot;

use crate::bridge::{EngineState, ServeEngine};
use crate::error::ServeError;
use crate::frontend::DefaultSampling;

use chat::chat_completions_handler;
use completions::completions_handler;
use pd::{
    pd_connect_peer_handler, pd_endpoint_handler, pd_export_handler, pd_revoke_export_handler,
};

const TENANT_HEADER: &str = "x-veriengine-tenant";

/// Builds the Axum router exposing `/health`, `/metrics`, `/v1/models`, `/v1/completions`,
/// `/v1/chat/completions`, optional `/admin/{refresh_weights,swap_graph,reset_cache}` (only when
/// `ServeConfig.enable_admin == true`), and optional `/pd/{endpoint,connect_peer,export,revoke_export}`
/// (only when `ServeConfig.pd_controller.is_some()`), enforcing [`ServeEngine::max_body_bytes`].
pub fn build_router(engine: ServeEngine) -> Router {
    let max_body_bytes = engine.max_body_bytes();
    let mut router = Router::new()
        .route("/health", get(health_handler))
        .route("/metrics", get(metrics_handler))
        .route("/v1/models", get(list_models_handler))
        .route("/v1/completions", post(completions_handler))
        .route("/v1/chat/completions", post(chat_completions_handler));
    if engine.enable_admin() {
        router = router
            .route(
                "/admin/refresh_weights",
                post(admin_refresh_weights_handler),
            )
            .route("/admin/swap_graph", post(admin_swap_graph_handler))
            .route("/admin/reset_cache", post(admin_reset_cache_handler));
    }
    if engine.pd_controller().is_some() {
        router = router
            .route("/pd/endpoint", get(pd_endpoint_handler))
            .route("/pd/connect_peer", post(pd_connect_peer_handler))
            .route("/pd/export", post(pd_export_handler))
            .route("/pd/revoke_export", post(pd_revoke_export_handler));
    }
    router
        .layer(DefaultBodyLimit::max(max_body_bytes))
        .with_state(engine)
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    model: String,
    system_fingerprint: String,
    metrics: SchedulerMetrics,
    #[serde(skip_serializing_if = "Option::is_none")]
    runtime: Option<RuntimeStatusSnapshot>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

async fn health_handler(State(engine): State<ServeEngine>) -> Response {
    let metrics = engine.metrics();
    let system_fingerprint = engine.current_system_fingerprint();
    let runtime = engine.runtime_status();
    match engine.state() {
        EngineState::Running => (
            StatusCode::OK,
            Json(HealthResponse {
                status: "ok",
                model: engine.model_id().to_owned(),
                system_fingerprint,
                metrics,
                runtime,
                error: None,
            }),
        )
            .into_response(),
        EngineState::ShuttingDown => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(HealthResponse {
                status: "shutting_down",
                model: engine.model_id().to_owned(),
                system_fingerprint,
                metrics,
                runtime,
                error: Some("server is shutting down".to_owned()),
            }),
        )
            .into_response(),
        EngineState::Fatal(err) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(HealthResponse {
                status: "unhealthy",
                model: engine.model_id().to_owned(),
                system_fingerprint,
                metrics,
                runtime,
                error: Some(err),
            }),
        )
            .into_response(),
    }
}

async fn metrics_handler(State(engine): State<ServeEngine>) -> Response {
    let m = engine.metrics();
    let mut body = String::with_capacity(1024);
    let _ = writeln!(body, "# TYPE veriengine_scheduler_queued gauge");
    let _ = writeln!(body, "veriengine_scheduler_queued {}", m.queued);
    let _ = writeln!(body, "# TYPE veriengine_scheduler_active gauge");
    let _ = writeln!(body, "veriengine_scheduler_active {}", m.active);
    let _ = writeln!(body, "# TYPE veriengine_scheduler_active_pages gauge");
    let _ = writeln!(body, "veriengine_scheduler_active_pages {}", m.active_pages);
    let _ = writeln!(body, "# TYPE veriengine_scheduler_cached_pages gauge");
    let _ = writeln!(body, "veriengine_scheduler_cached_pages {}", m.cached_pages);
    let _ = writeln!(body, "# TYPE veriengine_scheduler_finished_total counter");
    let _ = writeln!(
        body,
        "veriengine_scheduler_finished_total {}",
        m.finished_total
    );
    let _ = writeln!(body, "# TYPE veriengine_scheduler_rejected_total counter");
    let _ = writeln!(
        body,
        "veriengine_scheduler_rejected_total {}",
        m.rejected_total
    );
    let _ = writeln!(body, "# TYPE veriengine_scheduler_aborted_total counter");
    let _ = writeln!(
        body,
        "veriengine_scheduler_aborted_total {}",
        m.aborted_total
    );
    if let Some(rt) = engine.runtime_status() {
        let _ = writeln!(body, "# TYPE veriengine_runtime_weight_epoch gauge");
        let _ = writeln!(body, "veriengine_runtime_weight_epoch {}", rt.weight_epoch);
        let _ = writeln!(body, "# TYPE veriengine_runtime_graph_generation gauge");
        let _ = writeln!(
            body,
            "veriengine_runtime_graph_generation {}",
            rt.graph_generation
        );
        let _ = writeln!(body, "# TYPE veriengine_runtime_batch_invariant gauge");
        let _ = writeln!(
            body,
            "veriengine_runtime_batch_invariant {}",
            u8::from(rt.batch_invariant)
        );
        let _ = writeln!(body, "# TYPE veriengine_runtime_draining gauge");
        let _ = writeln!(
            body,
            "veriengine_runtime_draining {}",
            u8::from(rt.draining)
        );
        let _ = writeln!(body, "# TYPE veriengine_runtime_vram_used_bytes gauge");
        let _ = writeln!(
            body,
            "veriengine_runtime_vram_used_bytes {}",
            rt.vram_used_bytes
        );
        let _ = writeln!(body, "# TYPE veriengine_runtime_vram_total_bytes gauge");
        let _ = writeln!(
            body,
            "veriengine_runtime_vram_total_bytes {}",
            rt.vram_total_bytes
        );
        let _ = writeln!(body, "# TYPE veriengine_runtime_rss_bytes gauge");
        let _ = writeln!(body, "veriengine_runtime_rss_bytes {}", rt.rss_bytes);
        let _ = writeln!(body, "# TYPE veriengine_runtime_free_pages gauge");
        let _ = writeln!(body, "veriengine_runtime_free_pages {}", rt.free_pages);
        let _ = writeln!(body, "# TYPE veriengine_runtime_active_slots gauge");
        let _ = writeln!(body, "veriengine_runtime_active_slots {}", rt.active_slots);
        let _ = writeln!(body, "# TYPE veriengine_runtime_free_slots gauge");
        let _ = writeln!(body, "veriengine_runtime_free_slots {}", rt.free_slots);
        let _ = writeln!(body, "# TYPE veriengine_runtime_dram_cached_blocks gauge");
        let _ = writeln!(
            body,
            "veriengine_runtime_dram_cached_blocks {}",
            rt.dram_cached_blocks
        );
        let _ = writeln!(body, "# TYPE veriengine_runtime_nvme_cached_blocks gauge");
        let _ = writeln!(
            body,
            "veriengine_runtime_nvme_cached_blocks {}",
            rt.nvme_cached_blocks
        );
    }
    (
        StatusCode::OK,
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        body,
    )
        .into_response()
}

#[derive(Deserialize)]
struct AdminRefreshWeightsRequest {
    weights_dir: String,
}

#[derive(Deserialize)]
struct AdminSwapGraphRequest {
    #[serde(default)]
    profile_path: Option<String>,
    #[serde(default)]
    graph_path: Option<String>,
    #[serde(default)]
    artifact_roots: Vec<String>,
}

fn map_admin_diagnostic(diag: veriengine_contract::Diagnostic) -> ServeError {
    match diag.category {
        ErrorCategory::Verify
        | ErrorCategory::WeightArtifact
        | ErrorCategory::KernelArtifact
        | ErrorCategory::CallerApi => ServeError::bad_request(
            Some(&diag.subject),
            "admin_operation_failed",
            diag.to_string(),
        ),
        ErrorCategory::CudaDriver => ServeError::Internal {
            message: diag.to_string(),
        },
    }
}

async fn admin_reset_cache_handler(
    State(engine): State<ServeEngine>,
    peer: Option<Extension<ConnectInfo<SocketAddr>>>,
) -> Result<Response, ServeError> {
    // Trust the transport peer only, never forwarding headers or the requested host.
    if !peer.is_some_and(|Extension(ConnectInfo(addr))| addr.ip().to_canonical().is_loopback()) {
        return Ok(StatusCode::FORBIDDEN.into_response());
    }
    let Some(ctrl) = engine.runtime_controller().cloned() else {
        return Err(ServeError::ServiceUnavailable {
            message: "no RuntimeController attached to this serving engine".to_owned(),
        });
    };
    let evicted =
        tokio::task::spawn_blocking(move || veriengine_runtime::controller::reset_cache(&ctrl))
            .await
            .map_err(|err| ServeError::Internal {
                message: format!("admin reset_cache task join failed: {err}"),
            })?
            .map_err(map_admin_diagnostic)?;
    Ok(Json(serde_json::json!({"ok": true, "evicted_checkpoints": evicted})).into_response())
}

async fn admin_refresh_weights_handler(
    State(engine): State<ServeEngine>,
    Json(req): Json<AdminRefreshWeightsRequest>,
) -> Result<Json<RuntimeStatusSnapshot>, ServeError> {
    if req.weights_dir.trim().is_empty() {
        return Err(ServeError::bad_request(
            Some("weights_dir"),
            "invalid_weights_dir",
            "weights_dir must not be empty",
        ));
    }
    let Some(ctrl) = engine.runtime_controller().cloned() else {
        return Err(ServeError::ServiceUnavailable {
            message: "no RuntimeController attached to this serving engine".to_owned(),
        });
    };
    let dir = PathBuf::from(req.weights_dir);
    let snap = tokio::task::spawn_blocking(move || ctrl.refresh_weights_from_dir(&dir))
        .await
        .map_err(|err| ServeError::Internal {
            message: format!("admin refresh_weights task join failed: {err}"),
        })?
        .map_err(map_admin_diagnostic)?;
    Ok(Json(snap))
}

async fn admin_swap_graph_handler(
    State(engine): State<ServeEngine>,
    Json(req): Json<AdminSwapGraphRequest>,
) -> Result<Json<RuntimeStatusSnapshot>, ServeError> {
    let target = match (req.profile_path, req.graph_path) {
        (Some(profile), None) => Ok((true, PathBuf::from(profile))),
        (None, Some(graph)) => Ok((false, PathBuf::from(graph))),
        _ => Err(ServeError::bad_request(
            Some("profile_path"),
            "invalid_swap_graph_request",
            "specify exactly one of profile_path or graph_path",
        )),
    }?;
    let Some(ctrl) = engine.runtime_controller().cloned() else {
        return Err(ServeError::ServiceUnavailable {
            message: "no RuntimeController attached to this serving engine".to_owned(),
        });
    };
    let roots: Vec<PathBuf> = req.artifact_roots.into_iter().map(PathBuf::from).collect();
    let snap = tokio::task::spawn_blocking(move || {
        if target.0 {
            ctrl.swap_graph_from_profile(&target.1)
        } else {
            ctrl.swap_graph_from_json_file(&target.1, roots)
        }
    })
    .await
    .map_err(|err| ServeError::Internal {
        message: format!("admin swap_graph task join failed: {err}"),
    })?
    .map_err(map_admin_diagnostic)?;
    Ok(Json(snap))
}

async fn list_models_handler(State(engine): State<ServeEngine>) -> Json<ListModelsResponse> {
    let created = i64::try_from(engine.created_timestamp()).unwrap_or(0);
    Json(ListModelsResponse {
        object: "list".to_owned(),
        data: vec![ModelObject {
            id: engine.model_id().to_owned(),
            object: "model".to_owned(),
            created,
            owned_by: "veriengine".to_owned(),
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
        None if caps.batch_invariant => 0,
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

#[cfg(test)]
mod tests;
