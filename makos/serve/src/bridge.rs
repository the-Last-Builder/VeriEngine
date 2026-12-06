//! Thread-safe bridge connecting asynchronous HTTP handlers to a background `makos_contract`
//! scheduler thread via a single-reader demultiplexer.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{SystemTime, UNIX_EPOCH};

use makos_contract::{
    AbortFlag, Capabilities, FinishReason, QueuedRequest, RequestId, RequestUpdate,
    SchedulerHandle, SchedulerMetrics, SubmitHandle, TerminalState,
};
use tokio::sync::{mpsc, watch};

use crate::error::ServeError;
use crate::frontend::TextFrontend;
use crate::parser::ParserFactories;

const DEFAULT_MAX_TOKENS: usize = 1024;

/// Configuration for [`ServeEngine`] and the HTTP server.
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
    /// Unix timestamp (seconds) reported in `/v1/models`. Defaults to current wall time.
    pub created_timestamp: u64,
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
            created_timestamp,
        }
    }
}

/// Lifecycle state observed by `/health`, request intake, and graceful server shutdown.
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
    capabilities: Capabilities,
    frontend: Arc<TextFrontend>,
    factories: ParserFactories,
    reasoning_parser_name: Option<String>,
    tool_parser_name: Option<String>,
    reasoning_requires_special_tokens: bool,
    submit_handle: SubmitHandle,
    next_request_id: AtomicU64,
    pending: Mutex<BTreeMap<RequestId, mpsc::UnboundedSender<RequestUpdate>>>,
    metrics: Mutex<SchedulerMetrics>,
    state_tx: watch::Sender<EngineState>,
    demux_thread: Mutex<Option<JoinHandle<()>>>,
}

impl Drop for ServeEngineInner {
    fn drop(&mut self) {
        self.submit_handle.request_shutdown();
        let handle = {
            let mut guard = self.demux_thread.lock().unwrap_or_else(|p| p.into_inner());
            guard.take()
        };
        if let Some(join) = handle {
            let _ = join.join();
        }
    }
}

/// Cloneable async serving engine bridging Axum handlers to a [`SchedulerHandle`].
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

        let submit_handle = scheduler_handle.submitter();
        let (state_tx, _state_rx) = watch::channel(EngineState::Running);

        let inner = Arc::new(ServeEngineInner {
            model_id: config.model_id,
            created_timestamp: config.created_timestamp,
            default_max_tokens: config.default_max_tokens.max(1),
            capabilities,
            frontend,
            factories,
            reasoning_parser_name,
            tool_parser_name,
            reasoning_requires_special_tokens,
            submit_handle,
            next_request_id: AtomicU64::new(1),
            pending: Mutex::new(BTreeMap::new()),
            metrics: Mutex::new(SchedulerMetrics::default()),
            state_tx,
            demux_thread: Mutex::new(None),
        });

        let demux_inner = Arc::clone(&inner);
        let join = thread::Builder::new()
            .name("makos-serve-demux".to_owned())
            .spawn(move || run_demux_loop(scheduler_handle, demux_inner))
            .map_err(|err| ServeError::config(format!("failed to spawn demux thread: {err}")))?;

        {
            let mut guard = inner.demux_thread.lock().unwrap_or_else(|p| p.into_inner());
            *guard = Some(join);
        }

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
    pub fn default_max_tokens(&self) -> usize {
        self.inner.default_max_tokens
    }

    /// Advertised engine capabilities.
    pub fn capabilities(&self) -> &Capabilities {
        &self.inner.capabilities
    }

    /// Shared tokenizer and chat-template frontend.
    pub fn frontend(&self) -> &TextFrontend {
        &self.inner.frontend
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

    /// Most recently observed scheduler metrics snapshot.
    pub fn metrics(&self) -> SchedulerMetrics {
        *self.inner.metrics.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Current engine lifecycle state.
    pub fn state(&self) -> EngineState {
        self.inner.state_tx.borrow().clone()
    }

    /// Subscribes to lifecycle state changes (used for fatal-error graceful server shutdown).
    pub fn subscribe_state(&self) -> watch::Receiver<EngineState> {
        self.inner.state_tx.subscribe()
    }

    /// Validates `req` against advertised capabilities, registers an async output stream, and
    /// submits `req` non-blockingly to the scheduler thread.
    pub fn submit(&self, mut req: QueuedRequest) -> Result<RequestStream, ServeError> {
        match self.state() {
            EngineState::Running => {}
            EngineState::ShuttingDown => {
                return Err(ServeError::ServiceUnavailable {
                    message: "server is shutting down".to_owned(),
                });
            }
            EngineState::Fatal(ref reason) => {
                return Err(ServeError::ServiceUnavailable {
                    message: format!("engine terminated fatally: {reason}"),
                });
            }
        }

        self.inner
            .capabilities
            .validate_request(&req)
            .map_err(ServeError::from_reject)?;

        let id = RequestId(self.inner.next_request_id.fetch_add(1, Ordering::Relaxed));
        req.id = id;

        let (tx, rx) = mpsc::unbounded_channel();
        {
            let mut pending = self.inner.pending.lock().unwrap_or_else(|p| p.into_inner());
            pending.insert(id, tx);
        }

        match self.inner.submit_handle.submit(req) {
            Ok(abort) => Ok(RequestStream {
                id,
                abort,
                rx,
                inner: Arc::clone(&self.inner),
                completed: false,
            }),
            Err(err) => {
                let mut pending = self.inner.pending.lock().unwrap_or_else(|p| p.into_inner());
                pending.remove(&id);
                Err(ServeError::ServiceUnavailable {
                    message: err.to_string(),
                })
            }
        }
    }

    /// Initiates graceful shutdown of the underlying scheduler and waits for the demux thread.
    pub fn shutdown(&self) {
        let _ = self.inner.state_tx.send_if_modified(|state| {
            if *state == EngineState::Running {
                *state = EngineState::ShuttingDown;
                true
            } else {
                false
            }
        });
        self.inner.submit_handle.request_shutdown();
        let handle = {
            let mut guard = self
                .inner
                .demux_thread
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            guard.take()
        };
        if let Some(join) = handle {
            let _ = join.join();
        }
    }
}

/// Per-request asynchronous update stream with RAII cancellation on drop.
///
/// Dropping a [`RequestStream`] before [`Self::mark_completed`] automatically flips its
/// [`AbortFlag`], waking a stalled scheduler thread immediately so resources are retired cleanly.
pub struct RequestStream {
    id: RequestId,
    abort: AbortFlag,
    rx: mpsc::UnboundedReceiver<RequestUpdate>,
    inner: Arc<ServeEngineInner>,
    completed: bool,
}

impl RequestStream {
    /// Returns the assigned monotonic [`RequestId`].
    pub fn id(&self) -> RequestId {
        self.id
    }

    /// Receives the next coalesced [`RequestUpdate`] for this request, or `None` if the engine
    /// closed the channel unexpectedly.
    pub async fn recv(&mut self) -> Option<RequestUpdate> {
        self.rx.recv().await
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
        }
        let mut pending = self.inner.pending.lock().unwrap_or_else(|p| p.into_inner());
        pending.remove(&self.id);
    }
}

fn run_demux_loop(scheduler_handle: SchedulerHandle, inner: Arc<ServeEngineInner>) {
    let mut fatal_message: Option<String> = None;

    while let Some(step) = scheduler_handle.recv_step() {
        {
            let mut metrics = inner.metrics.lock().unwrap_or_else(|p| p.into_inner());
            *metrics = step.metrics;
        }

        let mut pending = inner.pending.lock().unwrap_or_else(|p| p.into_inner());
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
                let _ = inner.state_tx.send(EngineState::Fatal(msg.clone()));
            }
        }
    }

    // Scheduler output channel closed: drop any remaining per-request senders so all awaiting
    // HTTP handlers settle immediately, and ensure server shutdown state is broadcast.
    let had_pending = {
        let mut pending = inner.pending.lock().unwrap_or_else(|p| p.into_inner());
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
