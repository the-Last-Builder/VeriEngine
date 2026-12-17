//! Core token-level northbound contract types and capability validation.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use veriengine_pool::{MediaModality, MediaSpan};
use veriengine_step::{Diagnostic, ErrorCategory};

/// Monotonic unique request identifier assigned by the frontend or driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct RequestId(pub u64);

impl fmt::Display for RequestId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "req-{}", self.0)
    }
}

/// Multi-tenant isolation identifier forwarded to state-pool key derivation.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct TenantId(pub String);

impl Default for TenantId {
    fn default() -> Self {
        Self("default".to_owned())
    }
}

type AbortWaker = Arc<dyn Fn() + Send + Sync>;

/// Shared atomic cancellation handle flipped by the frontend on client disconnect.
///
/// When submitted to a background scheduler via [`crate::SubmitHandle`], flipping the flag
/// immediately wakes a stalled scheduler thread without busy polling.
#[derive(Clone, Default)]
pub struct AbortFlag {
    aborted: Arc<AtomicBool>,
    waker: Arc<Mutex<Option<AbortWaker>>>,
}

impl fmt::Debug for AbortFlag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AbortFlag")
            .field("aborted", &self.is_aborted())
            .finish()
    }
}

impl AbortFlag {
    /// Creates an initially non-aborted flag.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Signals cancellation to the scheduler (safe from any thread) and triggers any
    /// attached scheduler wake callback immediately.
    pub fn abort(&self) {
        self.aborted.store(true, Ordering::Release);
        let waker = {
            let guard = self
                .waker
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.clone()
        };
        if let Some(wake) = waker {
            wake();
        }
    }

    /// Returns `true` if cancellation has been requested.
    #[must_use]
    pub fn is_aborted(&self) -> bool {
        self.aborted.load(Ordering::Acquire)
    }

    pub(crate) fn attach_waker(&self, waker: AbortWaker) {
        {
            let mut guard = self
                .waker
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *guard = Some(Arc::clone(&waker));
        }
        if self.aborted.load(Ordering::Acquire) {
            waker();
        }
    }
}

/// Conversation turn-boundary metadata forwarded from chat rendering.
///
/// Models carrying per-sequence recurrent state align persistent cache snapshots
/// strictly to [`History::Boundary`] token positions.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum History {
    /// Single-turn prompt without explicit prior turn boundaries.
    #[default]
    Flat,
    /// Multi-turn prompt recording exact token lengths at the end of completed prior turns.
    Boundary { turn_end_tokens: Vec<usize> },
}

impl History {
    /// Validates that turn boundaries are strictly ascending and within `prompt_tokens`.
    pub fn validate(&self, prompt_tokens: usize) -> Result<(), RejectReason> {
        if let History::Boundary { turn_end_tokens } = self {
            let mut prev = 0usize;
            for &boundary in turn_end_tokens {
                if boundary == 0 || boundary <= prev || boundary > prompt_tokens {
                    return Err(RejectReason::InvalidBoundary {
                        boundary,
                        prompt_tokens,
                    });
                }
                prev = boundary;
            }
        }
        Ok(())
    }
}

/// Per-request token sampling parameters.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub seed: u64,
}

impl SamplingParams {
    /// Deterministic greedy decoding (`temperature = 0.0`).
    pub const fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 1,
            seed: 0,
        }
    }

    /// Returns `true` when greedy argmax decoding is requested.
    #[must_use]
    pub fn is_greedy(&self) -> bool {
        self.temperature == 0.0
    }

    /// Validates numeric ranges of sampling parameters (rejecting NaN, infinities, negative
    /// temperature, or out-of-range `top_p`).
    pub fn validate(&self) -> Result<(), RejectReason> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(RejectReason::InvalidSamplingParams {
                detail: format!(
                    "temperature must be finite and >= 0.0, got {}",
                    self.temperature
                ),
            });
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(RejectReason::InvalidSamplingParams {
                detail: format!("top_p must be finite and in (0.0, 1.0], got {}", self.top_p),
            });
        }
        Ok(())
    }
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self::greedy()
    }
}

/// Engine capability advertisement inspected by frontends before accepting requests.
#[must_use]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Capabilities {
    /// Whether non-greedy sampling is supported by the loaded model/runtime.
    pub supports_sampling: bool,
    /// Whether per-token logprobs are supported.
    pub supports_logprobs: bool,
    /// Whether per-step external logit masks (for constrained decoding) are supported.
    pub supports_logit_mask: bool,
    /// Maximum total context length (prompt + generated tokens) supported by this engine.
    pub max_context_tokens: usize,
    /// Optional default tool-call parser hint advertised by the model package.
    pub tool_parser_hint: Option<String>,
    /// Whether the engine maintains `PerSeq` recurrent state that requires exact conversation
    /// turn boundaries ([`History::Boundary`]) for safe prefix-checkpoint alignment.
    #[serde(default)]
    pub requires_turn_boundaries: bool,
    /// Maximum number of speculative draft tokens verified per step (`0` = non-speculative).
    #[serde(default)]
    pub max_speculative_tokens: usize,
    /// Multimodal input modalities accepted by this engine (empty = text-only).
    #[serde(default)]
    pub supported_modalities: Vec<MediaModality>,
    /// Whether bitwise batch-invariant execution mode is enabled on this engine.
    #[serde(default)]
    pub batch_invariant: bool,
}

/// Computes a deterministic OpenAI-compatible `system_fingerprint` summarizing the active
/// compiled graph manifest, weight epoch, graph generation, and batch-invariance mode.
#[must_use]
pub fn compute_system_fingerprint(
    manifest_sha256: &str,
    weight_epoch: u64,
    graph_generation: u64,
    batch_invariant: bool,
) -> String {
    let short_manifest: String = manifest_sha256.chars().take(12).collect();
    let mode = if batch_invariant { "bi1" } else { "bi0" };
    format!("ve-{short_manifest}-e{weight_epoch}-g{graph_generation}-{mode}")
}

impl Capabilities {
    /// Validates a [`QueuedRequest`] against advertised engine capabilities.
    pub fn validate_request(&self, req: &QueuedRequest) -> Result<(), RejectReason> {
        if req.prompt_tokens.is_empty() {
            return Err(RejectReason::EmptyPrompt);
        }
        match req.prompt_tokens.len().checked_add(req.max_tokens) {
            Some(total_tokens) if total_tokens <= self.max_context_tokens => {}
            Some(total_tokens) => {
                return Err(RejectReason::ContextLength {
                    requested_tokens: total_tokens,
                    max_context_tokens: self.max_context_tokens,
                });
            }
            None => {
                return Err(RejectReason::ContextLength {
                    requested_tokens: usize::MAX,
                    max_context_tokens: self.max_context_tokens,
                });
            }
        }
        req.sampling.validate()?;
        if !self.supports_sampling && !req.sampling.is_greedy() {
            return Err(RejectReason::UnsupportedSampling);
        }
        if !self.supports_logprobs && req.want_logprobs {
            return Err(RejectReason::UnsupportedLogprobs);
        }
        if !self.supports_logit_mask && req.logit_mask.is_some() {
            return Err(RejectReason::UnsupportedLogitMask);
        }
        req.history.validate(req.prompt_tokens.len())?;
        let mut prev_end = 0usize;
        for (idx, span) in req.media_spans.iter().enumerate() {
            if span.token_len == 0 {
                return Err(RejectReason::InvalidMediaSpan {
                    detail: format!("media_spans[{idx}] has token_len == 0"),
                });
            }
            let Some(end) = span.start_pos.checked_add(span.token_len) else {
                return Err(RejectReason::InvalidMediaSpan {
                    detail: format!("media_spans[{idx}] end position overflows usize"),
                });
            };
            if end > req.prompt_tokens.len() {
                return Err(RejectReason::InvalidMediaSpan {
                    detail: format!(
                        "media_spans[{idx}] range {}..{end} exceeds prompt length {}",
                        span.start_pos,
                        req.prompt_tokens.len()
                    ),
                });
            }
            if span.start_pos < prev_end {
                return Err(RejectReason::InvalidMediaSpan {
                    detail: format!(
                        "media_spans[{idx}] start_pos {} overlaps or precedes prior end {prev_end}",
                        span.start_pos
                    ),
                });
            }
            if !self.supported_modalities.contains(&span.modality) {
                return Err(RejectReason::UnsupportedModality {
                    modality: span.modality,
                });
            }
            prev_end = end;
        }
        Ok(())
    }
}

/// Tokenized inference request submitted across the northbound contract boundary.
#[derive(Clone, Debug)]
pub struct QueuedRequest {
    pub id: RequestId,
    pub tenant_id: TenantId,
    pub prompt_tokens: Vec<u32>,
    pub max_tokens: usize,
    pub history: History,
    pub sampling: SamplingParams,
    pub want_logprobs: bool,
    /// Optional per-step external logit mask payload (valid only when `supports_logit_mask`).
    pub logit_mask: Option<Vec<u8>>,
    /// Sorted, non-overlapping multimodal content spans aligned to `prompt_tokens`.
    pub media_spans: Vec<MediaSpan>,
    /// Opaque preprocessed multimodal or custom step input byte buffers keyed by model-defined name.
    pub custom_inputs: Arc<BTreeMap<String, Vec<u8>>>,
    pub abort: AbortFlag,
}

/// Explicit rejection reason returned before admission without blocking HTTP intake.
#[must_use]
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RejectReason {
    EmptyPrompt,
    ContextLength {
        requested_tokens: usize,
        max_context_tokens: usize,
    },
    QueueFull,
    UnsupportedSampling,
    InvalidSamplingParams {
        detail: String,
    },
    UnsupportedLogprobs,
    UnsupportedLogitMask,
    InvalidBoundary {
        boundary: usize,
        prompt_tokens: usize,
    },
    UnsupportedModality {
        modality: MediaModality,
    },
    InvalidMediaSpan {
        detail: String,
    },
}

impl fmt::Display for RejectReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RejectReason::EmptyPrompt => write!(f, "prompt must contain at least 1 token"),
            RejectReason::ContextLength {
                requested_tokens,
                max_context_tokens,
            } => write!(
                f,
                "requested context {requested_tokens} exceeds max_context_tokens {max_context_tokens}"
            ),
            RejectReason::QueueFull => write!(f, "scheduler queue is full"),
            RejectReason::UnsupportedSampling => {
                write!(f, "non-greedy sampling is not supported by this engine")
            }
            RejectReason::InvalidSamplingParams { detail } => {
                write!(f, "invalid sampling parameters: {detail}")
            }
            RejectReason::UnsupportedLogprobs => {
                write!(f, "logprobs output is not supported by this engine")
            }
            RejectReason::UnsupportedLogitMask => {
                write!(f, "per-step logit_mask is not supported by this engine")
            }
            RejectReason::InvalidBoundary {
                boundary,
                prompt_tokens,
            } => write!(
                f,
                "invalid history turn boundary {boundary} for prompt length {prompt_tokens}"
            ),
            RejectReason::UnsupportedModality { modality } => {
                write!(
                    f,
                    "multimodal modality {modality:?} is not supported by this engine"
                )
            }
            RejectReason::InvalidMediaSpan { detail } => {
                write!(f, "invalid multimodal span: {detail}")
            }
        }
    }
}

impl std::error::Error for RejectReason {}

/// Reason an admitted request reached completion.
///
/// Client cancellations are represented exclusively by [`TerminalState::Aborted`].
#[must_use]
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FinishReason {
    Stop,
    Length,
    EngineError(String),
}

/// Single emitted token and optional log-probability.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TokenOutput {
    pub token_id: u32,
    pub logprob: Option<f32>,
}

/// Terminal disposition for a request inside a [`RequestUpdate`].
#[must_use]
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TerminalState {
    Finished(FinishReason),
    Rejected(RejectReason),
    Aborted,
}

/// Coalesced per-step delta for a single touched request.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RequestUpdate {
    pub id: RequestId,
    pub admitted: bool,
    pub tokens: Vec<TokenOutput>,
    pub terminal: Option<TerminalState>,
}

/// Logical scheduler counters exported on every step for routing and graceful shutdown.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchedulerMetrics {
    pub logical_step: u64,
    pub queued: usize,
    pub active: usize,
    pub finished_total: u64,
    pub rejected_total: u64,
    pub aborted_total: u64,
    pub active_pages: usize,
    pub cached_pages: usize,
    /// Cumulative number of speculative draft tokens submitted to verification steps.
    #[serde(default)]
    pub spec_drafted_tokens: u64,
    /// Cumulative number of speculative draft tokens accepted by target verification.
    #[serde(default)]
    pub spec_accepted_tokens: u64,
}

/// Batched outputs emitted once per scheduler step toward the frontend demultiplexer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StepOutputs {
    pub step: u64,
    pub updates: Vec<RequestUpdate>,
    pub metrics: SchedulerMetrics,
}

/// Unrecoverable engine error triggering deterministic settlement of all live requests.
#[must_use]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FatalEngineError {
    pub category: ErrorCategory,
    pub message: String,
}

impl FatalEngineError {
    /// Creates a fatal engine error with explicit blame attribution.
    pub fn new(category: ErrorCategory, message: impl Into<String>) -> Self {
        Self {
            category,
            message: message.into(),
        }
    }
}

impl fmt::Display for FatalEngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[{}] fatal engine error: {}",
            self.category, self.message
        )
    }
}

impl std::error::Error for FatalEngineError {}

impl From<veriengine_step::Diagnostic> for FatalEngineError {
    fn from(diag: veriengine_step::Diagnostic) -> Self {
        Self::new(diag.category, diag.to_string())
    }
}

impl From<crate::ledger::LedgerError> for FatalEngineError {
    fn from(err: crate::ledger::LedgerError) -> Self {
        Self::new(ErrorCategory::CallerApi, err.to_string())
    }
}

/// Role of one message in a model-agnostic structured conversation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatRole {
    System,
    User,
    Assistant,
    Tool,
}

impl ChatRole {
    /// Canonical lowercase role label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            ChatRole::System => "system",
            ChatRole::User => "user",
            ChatRole::Assistant => "assistant",
            ChatRole::Tool => "tool",
        }
    }
}

/// Single conversation message shared across chat rendering, CLI tooling, and corpora.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: String,
}

/// Minimal model-supplied tokenizer hook bridging CLI/corpus text inputs and token IDs
/// while keeping the shared core 100% model-agnostic and frontend-free.
pub trait ModelTokenizer: Send + Sync {
    /// Encodes a structured chat conversation into rendered model prompt tokens.
    fn encode_conversation(&self, messages: &[ChatMessage]) -> Result<Vec<u32>, Diagnostic>;

    /// Encodes a plain user text string into rendered prompt tokens (for `run --prompt`).
    fn encode_text(&self, text: &str) -> Result<Vec<u32>, Diagnostic>;

    /// Decodes generated token IDs back into human-readable text.
    fn decode_tokens(&self, tokens: &[u32]) -> Result<String, Diagnostic>;
}

/// Sink receiving per-step scheduled sequence shapes `(step, program, q_lens, seq_lens, step_us)`
/// for offline workload synthesis and fidelity self-checking.
pub trait StepTraceSink: Send {
    /// Records one scheduled batch's logical step, dispatched program name, per-sequence
    /// `(query_len, seq_len)` vectors, and measured GPU step latency in microseconds.
    fn record_step(
        &mut self,
        step: u64,
        program: &str,
        q_lens: &[u32],
        seq_lens: &[u32],
        step_us: u64,
    ) -> Result<(), Diagnostic>;

    /// Flushes any buffered trace rows and finalizes the underlying sink (idempotent).
    fn finish(&mut self) -> Result<(), Diagnostic>;
}

/// Sink receiving anonymized request lifecycle events for offline deterministic policy replay.
pub trait RequestTraceSink: Send {
    /// Records one anonymized request event (zero raw prompt text).
    fn record_request(
        &mut self,
        event: &crate::trace::AnonymizedRequestEvent,
    ) -> Result<(), Diagnostic>;

    /// Flushes and finalizes the underlying trace file (idempotent).
    fn finish(&mut self) -> Result<(), Diagnostic>;
}
