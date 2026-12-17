//! Thread-safe bridge connecting asynchronous HTTP handlers to a background `veriengine_contract`
//! scheduler thread via a single-reader demultiplexer.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{SystemTime, UNIX_EPOCH};

use tokio::sync::{mpsc, watch};
use veriengine_contract::{
    AbortFlag, Capabilities, FinishReason, QueuedRequest, RequestId, RequestUpdate,
    SchedulerHandle, SchedulerMetrics, SubmitHandle, TerminalState, TokenOutput,
    compute_system_fingerprint,
};
use veriengine_runtime::{PdController, PdHandoffToken, RuntimeController, RuntimeStatusSnapshot};

use crate::error::ServeError;
use crate::frontend::TextFrontend;
use crate::parser::ParserFactories;

const DEFAULT_MAX_TOKENS: usize = 1024;
const DEFAULT_PREFIX_CHECKPOINT_STRIDE: usize = 512;

fn prefix_checkpoint_stride(value: Option<std::ffi::OsString>) -> Result<usize, ServeError> {
    let Some(value) = value else {
        return Ok(DEFAULT_PREFIX_CHECKPOINT_STRIDE);
    };
    value.to_str().and_then(|s| s.parse().ok()).ok_or_else(|| {
        ServeError::config(format!(
            "VERIENGINE_PREFIX_CHECKPOINT_STRIDE must be a non-negative token count, got {value:?}"
        ))
    })
}

/// Default HTTP request body size limit (64 MiB) supporting long-context multi-turn and tool payloads.
pub const DEFAULT_MAX_BODY_BYTES: usize = 64 * 1024 * 1024;

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Configuration for the HTTP/SSE inference server.
#[must_use]
#[derive(Clone, Debug)]
pub struct ServeConfig {
    /// Public model identifier reported by `/v1/models` and response objects.
    pub model_id: String,
    /// Optional explicit reasoning parser name from `reasoning-parser` (e.g. `"deepseek_r1"`).
    pub reasoning_parser: Option<String>,
    /// Optional explicit tool parser name from `tool-parser` (overrides `Capabilities::tool_parser_hint`).
    pub tool_parser: Option<String>,
    /// Default completion token budget when a client omits `max_tokens` / `max_completion_tokens`.
    pub default_max_tokens: usize,
    /// Maximum accepted HTTP request body size in bytes (defaults to 64 MiB).
    pub max_body_bytes: usize,
    /// Unix timestamp (seconds) reported in `/v1/models`. Defaults to current wall time.
    pub created_timestamp: u64,
    /// When `true`, exposes administrative endpoints (`POST /admin/refresh_weights`,
    /// `POST /admin/swap_graph`, loopback `POST /admin/reset_cache`). Defaults to `false` (404).
    pub enable_admin: bool,
    /// Optional attached [`RuntimeController`] supplying live `system_fingerprint`, memory/cache
    /// telemetry for `/health` and `/metrics`, and atomic admin mutations.
    pub runtime_controller: Option<RuntimeController>,
    /// Optional attached [`PdController`] enabling disaggregated P/D endpoints
    /// (`/pd/{endpoint,connect_peer,export,revoke_export}`) and inline P/D handoff consumer
    /// payloads.
    pub pd_controller: Option<PdController>,
}

impl ServeConfig {
    /// Creates a minimal configuration with the given public model identifier.
    pub fn new(model_id: impl Into<String>) -> Self {
        let created_timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        Self {
            model_id: model_id.into(),
            reasoning_parser: None,
            tool_parser: None,
            default_max_tokens: DEFAULT_MAX_TOKENS,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            created_timestamp,
            enable_admin: false,
            runtime_controller: None,
            pd_controller: None,
        }
    }

    /// Enables or disables optional `/admin/*` runtime control endpoints (default `false`).
    pub fn with_enable_admin(mut self, enable: bool) -> Self {
        self.enable_admin = enable;
        self
    }

    /// Attaches a [`RuntimeController`] backing `/health`, `/metrics`, `system_fingerprint`, and
    /// optional `/admin/*` endpoints.
    pub fn with_runtime_controller(mut self, controller: RuntimeController) -> Self {
        self.runtime_controller = Some(controller);
        self
    }

    /// Attaches a [`PdController`] enabling the 4 `/pd/*` endpoints and inline P/D handoff decode
    /// imports.
    pub fn with_pd_controller(mut self, controller: PdController) -> Self {
        self.pd_controller = Some(controller);
        self
    }
}

/// Lifecycle state observed by `/health`, request intake, and graceful server shutdown.
#[must_use]
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EngineState {
    Running,
    ShuttingDown,
    Fatal(String),
}

struct ServeEngineInner {
    model_id: String,
    created_timestamp: u64,
    default_max_tokens: usize,
    prefix_checkpoint_stride: usize,
    max_body_bytes: usize,
    enable_admin: bool,
    runtime_controller: Option<RuntimeController>,
    pd_controller: Option<PdController>,
    static_system_fingerprint: String,
    capabilities: Capabilities,
    frontend: Arc<TextFrontend>,
    factories: ParserFactories,
    reasoning_parser_name: Option<String>,
    tool_parser_name: Option<String>,
    reasoning_requires_special_tokens: bool,
    tool_requires_special_tokens: bool,
    submit_handle: SubmitHandle,
    next_request_id: AtomicU64,
    pending: Mutex<BTreeMap<RequestId, mpsc::UnboundedSender<RequestUpdate>>>,
    metrics: Mutex<SchedulerMetrics>,
    state_tx: watch::Sender<EngineState>,
    demux_thread: Mutex<Option<JoinHandle<()>>>,
}

impl Drop for ServeEngineInner {
    fn drop(&mut self) {
        // Signal the demux/scheduler pipeline to wind down without blocking the caller's thread
        // (which may be a Tokio async worker dropping the last `Arc<ServeEngineInner>`).
        self.submit_handle.request_shutdown();
    }
}

/// Cloneable async serving engine bridging Axum handlers to a [`SchedulerHandle`].
#[must_use]
#[derive(Clone)]
pub struct ServeEngine {
    inner: Arc<ServeEngineInner>,
}

impl ServeEngine {
    /// Starts the dedicated demultiplexer thread over `scheduler_handle` and validates configured
    /// parsers upfront.
    pub fn new(
        scheduler_handle: SchedulerHandle,
        frontend: Arc<TextFrontend>,
        config: ServeConfig,
    ) -> Result<Self, ServeError> {
        if config.model_id.trim().is_empty() {
            return Err(ServeError::config("model_id must not be empty"));
        }

        let capabilities = scheduler_handle.capabilities().clone();
        let prefix_checkpoint_stride = if capabilities.requires_turn_boundaries {
            prefix_checkpoint_stride(std::env::var_os("VERIENGINE_PREFIX_CHECKPOINT_STRIDE"))?
        } else {
            0
        };
        let factories = ParserFactories::new();

        let reasoning_parser_name = config.reasoning_parser.filter(|s| !s.trim().is_empty());
        let tool_parser_name = config
            .tool_parser
            .filter(|s| !s.trim().is_empty())
            .or_else(|| capabilities.tool_parser_hint.clone());

        factories.validate_reasoning_parser(reasoning_parser_name.as_deref())?;
        factories.validate_tool_parser(tool_parser_name.as_deref())?;
        let reasoning_requires_special_tokens =
            factories.reasoning_requires_special_tokens(reasoning_parser_name.as_deref());
        let tool_requires_special_tokens = factories
            .tool_requires_special_tokens(tool_parser_name.as_deref(), frontend.special_tokens());

        let submit_handle = scheduler_handle.submitter();
        let (state_tx, _state_rx) = watch::channel(EngineState::Running);
        let static_system_fingerprint =
            compute_system_fingerprint("static", 0, 1, capabilities.batch_invariant);

        let inner = Arc::new(ServeEngineInner {
            model_id: config.model_id,
            created_timestamp: config.created_timestamp,
            default_max_tokens: config.default_max_tokens.max(1),
            prefix_checkpoint_stride,
            max_body_bytes: config.max_body_bytes.max(1),
            enable_admin: config.enable_admin,
            runtime_controller: config.runtime_controller,
            pd_controller: config.pd_controller,
            static_system_fingerprint,
            capabilities,
            frontend,
            factories,
            reasoning_parser_name,
            tool_parser_name,
            reasoning_requires_special_tokens,
            tool_requires_special_tokens,
            submit_handle,
            next_request_id: AtomicU64::new(1),
            pending: Mutex::new(BTreeMap::new()),
            metrics: Mutex::new(SchedulerMetrics::default()),
            state_tx,
            demux_thread: Mutex::new(None),
        });

        let demux_inner = Arc::clone(&inner);
        let join = thread::Builder::new()
            .name("veriengine-serve-demux".to_owned())
            .spawn(move || run_demux_loop(scheduler_handle, demux_inner))
            .map_err(|err| ServeError::config(format!("failed to spawn demux thread: {err}")))?;

        *lock_unpoisoned(&inner.demux_thread) = Some(join);

        tracing::info!(
            model_id = %inner.model_id,
            max_context_tokens = inner.capabilities.max_context_tokens,
            requires_turn_boundaries = inner.capabilities.requires_turn_boundaries,
            max_body_bytes = inner.max_body_bytes,
            reasoning_parser = ?inner.reasoning_parser_name,
            tool_parser = ?inner.tool_parser_name,
            "serve engine initialized"
        );

        Ok(Self { inner })
    }

    /// Public model identifier configured for this server.
    pub fn model_id(&self) -> &str {
        &self.inner.model_id
    }

    /// Startup Unix timestamp (seconds) reported by `/v1/models`.
    pub fn created_timestamp(&self) -> u64 {
        self.inner.created_timestamp
    }

    /// Default completion token budget when requests omit `max_tokens`.
    #[must_use]
    pub fn default_max_tokens(&self) -> usize {
        self.inner.default_max_tokens
    }

    /// Configured HTTP request body size limit in bytes.
    #[must_use]
    pub fn max_body_bytes(&self) -> usize {
        self.inner.max_body_bytes
    }

    /// Advertised engine capabilities.
    pub fn capabilities(&self) -> &Capabilities {
        &self.inner.capabilities
    }

    /// Shared tokenizer and chat-template frontend.
    pub fn frontend(&self) -> &TextFrontend {
        &self.inner.frontend
    }

    /// Clones a shared handle to [`TextFrontend`] for offloading CPU-bound rendering/tokenization
    /// onto `tokio::task::spawn_blocking`.
    #[must_use]
    pub fn frontend_arc(&self) -> Arc<TextFrontend> {
        Arc::clone(&self.inner.frontend)
    }

    /// Shared upstream reasoning and tool parser factories.
    pub fn factories(&self) -> &ParserFactories {
        &self.inner.factories
    }

    /// Active reasoning parser name, if configured.
    pub fn reasoning_parser_name(&self) -> Option<&str> {
        self.inner.reasoning_parser_name.as_deref()
    }

    /// Active tool parser name, if configured or advertised by capabilities.
    pub fn tool_parser_name(&self) -> Option<&str> {
        self.inner.tool_parser_name.as_deref()
    }

    /// Whether the active reasoning parser requires preserving special tokens during detokenization.
    pub fn reasoning_requires_special_tokens(&self) -> bool {
        self.inner.reasoning_requires_special_tokens
    }

    /// Whether the active tool parser relies on tokenizer special tokens as tool-call markers.
    pub fn tool_requires_special_tokens(&self) -> bool {
        self.inner.tool_requires_special_tokens
    }

    /// Most recently observed scheduler metrics snapshot.
    pub fn metrics(&self) -> SchedulerMetrics {
        *lock_unpoisoned(&self.inner.metrics)
    }

    pub(crate) fn prefix_checkpoint_stride(&self) -> usize {
        self.inner.prefix_checkpoint_stride
    }

    /// Whether optional `/admin/*` endpoints are enabled on this server.
    #[must_use]
    pub fn enable_admin(&self) -> bool {
        self.inner.enable_admin
    }

    /// Attached [`RuntimeController`], if configured.
    #[must_use]
    pub fn runtime_controller(&self) -> Option<&RuntimeController> {
        self.inner.runtime_controller.as_ref()
    }

    /// Attached [`PdController`], if disaggregated Prefill/Decode mode is enabled.
    #[must_use]
    pub fn pd_controller(&self) -> Option<&PdController> {
        self.inner.pd_controller.as_ref()
    }

    /// Non-blocking cached [`RuntimeStatusSnapshot`] if a [`RuntimeController`] is attached
    /// (strictly zero CUDA Driver calls).
    #[must_use]
    pub fn runtime_status(&self) -> Option<RuntimeStatusSnapshot> {
        let ctrl = self.inner.runtime_controller.as_ref()?;
        if !ctrl.is_attached() {
            return None;
        }
        Some(ctrl.status())
    }

    /// Current deterministic OpenAI-compatible `system_fingerprint` (read once at request
    /// admission so SSE streams never change fingerprint mid-response).
    #[must_use]
    pub fn current_system_fingerprint(&self) -> String {
        if let Some(snap) = self.runtime_status()
            && !snap.system_fingerprint.is_empty()
        {
            return snap.system_fingerprint;
        }
        self.inner.static_system_fingerprint.clone()
    }

    /// Current engine lifecycle state.
    pub fn state(&self) -> EngineState {
        self.inner.state_tx.borrow().clone()
    }

    /// Subscribes to lifecycle state changes (used for fatal-error graceful server shutdown).
    pub fn subscribe_state(&self) -> watch::Receiver<EngineState> {
        self.inner.state_tx.subscribe()
    }

    fn ensure_running(&self) -> Result<(), ServeError> {
        match self.state() {
            EngineState::Running => Ok(()),
            EngineState::ShuttingDown => Err(ServeError::ServiceUnavailable {
                message: "server is shutting down".to_owned(),
            }),
            EngineState::Fatal(ref reason) => Err(ServeError::ServiceUnavailable {
                message: format!("engine terminated fatally: {reason}"),
            }),
        }
    }

    /// Validates `req` against advertised capabilities, registers an async output stream, and
    /// submits `req` non-blockingly to the scheduler thread.
    pub fn submit(&self, mut req: QueuedRequest) -> Result<RequestStream, ServeError> {
        self.ensure_running()?;
        self.inner
            .capabilities
            .validate_request(&req)
            .map_err(ServeError::from_reject)?;

        let id = RequestId(self.inner.next_request_id.fetch_add(1, Ordering::Relaxed));
        req.id = id;

        let (tx, rx) = mpsc::unbounded_channel();
        lock_unpoisoned(&self.inner.pending).insert(id, tx);

        let prompt_len = req.prompt_tokens.len();
        let max_tokens = req.max_tokens;
        match self.inner.submit_handle.submit(req) {
            Ok(abort) => {
                tracing::debug!(
                    request_id = id.0,
                    prompt_tokens = prompt_len,
                    max_tokens,
                    "submitted request to scheduler"
                );
                Ok(RequestStream {
                    id,
                    abort,
                    rx,
                    inner: Arc::clone(&self.inner),
                    completed: false,
                    deferred_first_token: None,
                    pd_import_registered: false,
                })
            }
            Err(err) => {
                lock_unpoisoned(&self.inner.pending).remove(&id);
                tracing::warn!(request_id = id.0, error = %err, "scheduler rejected submission");
                Err(ServeError::ServiceUnavailable {
                    message: err.to_string(),
                })
            }
        }
    }

    /// Atomically registers a P/D export for `peer_node_id` on the attached [`PdController`]
    /// BEFORE submitting `req` (`max_tokens == 1`) to the scheduler thread.
    pub fn submit_for_pd_export(
        &self,
        mut req: QueuedRequest,
        peer_node_id: u64,
    ) -> Result<RequestStream, ServeError> {
        let Some(pd) = self.inner.pd_controller.as_ref() else {
            return Err(ServeError::bad_request(
                Some("pd"),
                "pd_not_enabled",
                "disaggregated P/D mode is not enabled on this server",
            ));
        };
        self.ensure_running()?;
        req.max_tokens = 1;
        self.inner
            .capabilities
            .validate_request(&req)
            .map_err(ServeError::from_reject)?;

        let id = RequestId(self.inner.next_request_id.fetch_add(1, Ordering::Relaxed));
        req.id = id;

        let (tx, rx) = mpsc::unbounded_channel();
        lock_unpoisoned(&self.inner.pending).insert(id, tx);
        pd.register_export(id, peer_node_id);

        match self.inner.submit_handle.submit(req) {
            Ok(abort) => Ok(RequestStream {
                id,
                abort,
                rx,
                inner: Arc::clone(&self.inner),
                completed: false,
                deferred_first_token: None,
                pd_import_registered: false,
            }),
            Err(err) => {
                lock_unpoisoned(&self.inner.pending).remove(&id);
                let _ = pd.cancel_pending_export(id);
                Err(ServeError::ServiceUnavailable {
                    message: err.to_string(),
                })
            }
        }
    }

    /// Atomically submits a decode continuation hydrated from `token`, prepending
    /// `token.first_token()` onto the resulting [`RequestStream`] so callers observe a seamless
    /// OpenAI completion stream matching monolithic execution.
    pub fn submit_with_pd_handoff(
        &self,
        mut req: QueuedRequest,
        token: PdHandoffToken,
        requested_max_tokens: usize,
        first_is_stop: bool,
    ) -> Result<RequestStream, ServeError> {
        let Some(pd) = self.inner.pd_controller.as_ref() else {
            return Err(ServeError::bad_request(
                Some("veriengine_pd_handoff"),
                "pd_not_enabled",
                "disaggregated P/D mode is not enabled on this server",
            ));
        };
        self.ensure_running()?;
        if token.prompt_tokens().is_empty() || token.rank_count() == 0 {
            return Err(ServeError::bad_request(
                Some("veriengine_pd_handoff"),
                "invalid_pd_handoff",
                "P/D handoff token must carry non-empty prompt_tokens and rank_manifests",
            ));
        }

        let first_tok = token.first_token();
        req.history = token.consumer_history(self.inner.capabilities.requires_turn_boundaries);
        req.media_spans = token.media_spans().to_vec();
        req.custom_inputs = Arc::new(BTreeMap::new());

        if requested_max_tokens <= 1 || first_is_stop {
            req.prompt_tokens = token.prompt_tokens().to_vec();
            req.max_tokens = 1;
            self.inner
                .capabilities
                .validate_request(&req)
                .map_err(ServeError::from_reject)?;
            let id = RequestId(self.inner.next_request_id.fetch_add(1, Ordering::Relaxed));
            let (tx, rx) = mpsc::unbounded_channel();
            let reason = if first_is_stop {
                FinishReason::Stop
            } else {
                FinishReason::Length
            };
            let _ = tx.send(RequestUpdate {
                id,
                admitted: true,
                tokens: vec![first_tok],
                terminal: Some(TerminalState::Finished(reason)),
            });
            return Ok(RequestStream {
                id,
                abort: AbortFlag::new(),
                rx,
                inner: Arc::clone(&self.inner),
                completed: true,
                deferred_first_token: None,
                pd_import_registered: false,
            });
        }

        req.prompt_tokens = token.consumer_prompt_tokens();
        req.max_tokens = requested_max_tokens.saturating_sub(1);
        self.inner
            .capabilities
            .validate_request(&req)
            .map_err(ServeError::from_reject)?;

        let id = RequestId(self.inner.next_request_id.fetch_add(1, Ordering::Relaxed));
        req.id = id;

        let (tx, rx) = mpsc::unbounded_channel();
        lock_unpoisoned(&self.inner.pending).insert(id, tx);
        let _ = pd.register_import_for_request(id, token);

        match self.inner.submit_handle.submit(req) {
            Ok(abort) => Ok(RequestStream {
                id,
                abort,
                rx,
                inner: Arc::clone(&self.inner),
                completed: false,
                deferred_first_token: Some(first_tok),
                pd_import_registered: true,
            }),
            Err(err) => {
                lock_unpoisoned(&self.inner.pending).remove(&id);
                pd.cancel_pending_import(id);
                Err(ServeError::ServiceUnavailable {
                    message: err.to_string(),
                })
            }
        }
    }

    /// Initiates graceful shutdown of the underlying scheduler and asynchronously awaits the
    /// demux OS thread via `tokio::task::spawn_blocking` so Tokio worker threads never block.
    pub async fn shutdown(&self) {
        tracing::info!(model_id = %self.inner.model_id, "serve engine shutdown requested");
        let _ = self.inner.state_tx.send_if_modified(|state| {
            if *state == EngineState::Running {
                *state = EngineState::ShuttingDown;
                true
            } else {
                false
            }
        });
        self.inner.submit_handle.request_shutdown();
        let handle = lock_unpoisoned(&self.inner.demux_thread).take();
        if let Some(join) = handle {
            let _ = tokio::task::spawn_blocking(move || {
                let _ = join.join();
            })
            .await;
        }
    }
}

/// Per-request asynchronous update stream with RAII cancellation on drop.
///
/// Dropping a [`RequestStream`] before [`Self::mark_completed`] automatically flips its
/// [`AbortFlag`], waking a stalled scheduler thread immediately so resources are retired cleanly.
#[must_use]
pub struct RequestStream {
    id: RequestId,
    abort: AbortFlag,
    rx: mpsc::UnboundedReceiver<RequestUpdate>,
    inner: Arc<ServeEngineInner>,
    completed: bool,
    deferred_first_token: Option<TokenOutput>,
    pd_import_registered: bool,
}

impl RequestStream {
    /// Returns the assigned monotonic [`RequestId`].
    pub fn id(&self) -> RequestId {
        self.id
    }

    /// Receives the next coalesced [`RequestUpdate`] for this request, or `None` if the engine
    /// closed the channel unexpectedly.
    pub async fn recv(&mut self) -> Option<RequestUpdate> {
        let mut update = self.rx.recv().await?;
        if let Some(first) = self.deferred_first_token.take() {
            let is_failure = matches!(
                update.terminal,
                Some(
                    TerminalState::Rejected(_)
                        | TerminalState::Aborted
                        | TerminalState::Finished(FinishReason::EngineError(_))
                )
            );
            if !is_failure {
                update.tokens.insert(0, first);
            }
        }
        Some(update)
    }

    /// Explicitly signals cancellation to the scheduler (for example after matching a client stop
    /// sequence) without waiting for drop.
    pub fn abort(&self) {
        self.abort.abort();
    }

    /// Marks the request as terminally settled so dropping the stream will not trigger an abort.
    pub fn mark_completed(&mut self) {
        self.completed = true;
    }
}

impl Drop for RequestStream {
    fn drop(&mut self) {
        if !self.completed {
            self.abort.abort();
            if self.pd_import_registered
                && let Some(ref pd) = self.inner.pd_controller
            {
                pd.cancel_pending_import(self.id);
            }
        }
        lock_unpoisoned(&self.inner.pending).remove(&self.id);
    }
}

fn run_demux_loop(scheduler_handle: SchedulerHandle, inner: Arc<ServeEngineInner>) {
    let mut fatal_message: Option<String> = None;

    while let Some(step) = scheduler_handle.recv_step() {
        *lock_unpoisoned(&inner.metrics) = step.metrics;

        let mut pending = lock_unpoisoned(&inner.pending);
        for update in step.updates {
            if let Some(TerminalState::Finished(FinishReason::EngineError(ref msg))) =
                update.terminal
                && fatal_message.is_none()
            {
                fatal_message = Some(msg.clone());
            }
            let is_terminal = update.terminal.is_some();
            if is_terminal {
                if let Some(tx) = pending.remove(&update.id) {
                    let _ = tx.send(update);
                }
            } else if let Some(tx) = pending.get(&update.id) {
                let _ = tx.send(update);
            }
        }

        if let Some(ref msg) = fatal_message {
            let current = inner.state_tx.borrow().clone();
            if current != EngineState::ShuttingDown {
                tracing::error!(reason = %msg, "scheduler reported fatal engine error");
                let _ = inner.state_tx.send(EngineState::Fatal(msg.clone()));
            }
        }
    }

    // Scheduler output channel closed: drop any remaining per-request senders so all awaiting
    // HTTP handlers settle immediately, and ensure server shutdown state is broadcast.
    let had_pending = {
        let mut pending = lock_unpoisoned(&inner.pending);
        let non_empty = !pending.is_empty();
        pending.clear();
        non_empty
    };

    let current = inner.state_tx.borrow().clone();
    if current == EngineState::Running {
        if let Some(msg) = fatal_message {
            let _ = inner.state_tx.send(EngineState::Fatal(msg));
        } else if had_pending {
            let _ = inner.state_tx.send(EngineState::Fatal(
                "scheduler terminated unexpectedly".to_owned(),
            ));
        } else {
            let _ = inner.state_tx.send(EngineState::ShuttingDown);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_checkpoint_stride_defaults_and_validates_overrides() {
        assert_eq!(prefix_checkpoint_stride(None).unwrap(), 512);
        assert_eq!(prefix_checkpoint_stride(Some("128".into())).unwrap(), 128);
        assert_eq!(prefix_checkpoint_stride(Some("0".into())).unwrap(), 0);
        assert!(prefix_checkpoint_stride(Some("-1".into())).is_err());
        assert!(prefix_checkpoint_stride(Some("invalid".into())).is_err());
    }
}
