//! Explicit HTTP error envelopes and startup configuration errors for `veriengine-serve`.

use std::fmt;

use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use openai_protocol::common::{ErrorDetail, ErrorResponse};
use veriengine_contract::RejectReason;

/// Error surfaced by configuration loading, request validation, or backend execution.
#[must_use]
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ServeError {
    /// Client request violated protocol rules or advertised engine capabilities (HTTP 400).
    BadRequest {
        param: Option<String>,
        code: &'static str,
        message: String,
    },
    /// Scheduler intake queue is saturated (HTTP 429).
    TooManyRequests { message: String },
    /// Engine is unavailable, shutting down, or has terminated fatally (HTTP 503).
    ServiceUnavailable { message: String },
    /// Unexpected engine or runtime failure while servicing a request (HTTP 500).
    Internal { message: String },
    /// Invalid startup configuration or missing tokenizer/parser artifact.
    Config(String),
}

impl ServeError {
    /// Builds a client validation error (HTTP 400).
    pub fn bad_request(
        param: Option<&str>,
        code: &'static str,
        message: impl Into<String>,
    ) -> Self {
        Self::BadRequest {
            param: param.map(str::to_owned),
            code,
            message: message.into(),
        }
    }

    /// Builds a startup configuration error.
    pub fn config(message: impl Into<String>) -> Self {
        Self::Config(message.into())
    }

    /// Maps a northbound contract [`RejectReason`] into the corresponding HTTP error.
    pub fn from_reject(reason: RejectReason) -> Self {
        let message = reason.to_string();
        match reason {
            RejectReason::QueueFull => Self::TooManyRequests { message },
            RejectReason::EmptyPrompt => Self::bad_request(Some("prompt"), "empty_prompt", message),
            RejectReason::ContextLength { .. } => {
                Self::bad_request(Some("max_tokens"), "context_length_exceeded", message)
            }
            RejectReason::UnsupportedSampling => {
                Self::bad_request(Some("temperature"), "unsupported_sampling", message)
            }
            RejectReason::InvalidSamplingParams { .. } => {
                Self::bad_request(Some("temperature"), "invalid_sampling_params", message)
            }
            RejectReason::UnsupportedLogprobs => {
                Self::bad_request(Some("logprobs"), "unsupported_logprobs", message)
            }
            RejectReason::UnsupportedLogitMask => {
                Self::bad_request(Some("logit_mask"), "unsupported_logit_mask", message)
            }
            RejectReason::InvalidBoundary { .. } => {
                Self::bad_request(Some("messages"), "invalid_boundary", message)
            }
            RejectReason::UnsupportedModality { .. } => {
                Self::bad_request(Some("messages"), "unsupported_multimodal_content", message)
            }
            RejectReason::InvalidMediaSpan { .. } => {
                Self::bad_request(Some("messages"), "invalid_media_span", message)
            }
            _ => Self::bad_request(None, "request_rejected", message),
        }
    }

    /// Returns the HTTP status code associated with this error.
    pub(crate) fn status_code(&self) -> StatusCode {
        match self {
            Self::BadRequest { .. } => StatusCode::BAD_REQUEST,
            Self::TooManyRequests { .. } => StatusCode::TOO_MANY_REQUESTS,
            Self::ServiceUnavailable { .. } => StatusCode::SERVICE_UNAVAILABLE,
            Self::Internal { .. } | Self::Config(_) => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }

    /// Converts this error into an OpenAI-compatible JSON [`ErrorResponse`].
    pub(crate) fn to_error_response(&self) -> ErrorResponse {
        match self {
            Self::BadRequest {
                param,
                code,
                message,
            } => ErrorResponse {
                error: ErrorDetail {
                    message: message.clone(),
                    error_type: "invalid_request_error".to_owned(),
                    param: param.clone(),
                    code: Some((*code).to_owned()),
                },
            },
            Self::TooManyRequests { message } => ErrorResponse {
                error: ErrorDetail {
                    message: message.clone(),
                    error_type: "rate_limit_error".to_owned(),
                    param: None,
                    code: Some("queue_full".to_owned()),
                },
            },
            Self::ServiceUnavailable { message } => ErrorResponse {
                error: ErrorDetail {
                    message: message.clone(),
                    error_type: "service_unavailable".to_owned(),
                    param: None,
                    code: Some("engine_unavailable".to_owned()),
                },
            },
            Self::Internal { message } | Self::Config(message) => ErrorResponse {
                error: ErrorDetail {
                    message: message.clone(),
                    error_type: "server_error".to_owned(),
                    param: None,
                    code: Some("engine_error".to_owned()),
                },
            },
        }
    }
}

impl fmt::Display for ServeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadRequest { message, .. }
            | Self::TooManyRequests { message }
            | Self::ServiceUnavailable { message }
            | Self::Internal { message }
            | Self::Config(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for ServeError {}

impl IntoResponse for ServeError {
    fn into_response(self) -> Response {
        match &self {
            Self::ServiceUnavailable { message } => {
                tracing::warn!(status = 503, error = %message, "request rejected: service unavailable");
            }
            Self::Internal { message } | Self::Config(message) => {
                tracing::error!(status = 500, error = %message, "internal serve error");
            }
            _ => {}
        }
        (self.status_code(), Json(self.to_error_response())).into_response()
    }
}
