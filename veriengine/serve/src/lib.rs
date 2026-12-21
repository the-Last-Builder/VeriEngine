#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::todo,
        clippy::unimplemented,
        clippy::unreachable,
        clippy::fn_params_excessive_bools,
        clippy::dbg_macro,
        clippy::print_stdout,
    )
)]

//! Optional OpenAI-compatible HTTP/SSE serving edge built over `veriengine-contract`.
//!
//! `veriengine-serve` isolates HTTP, tokenization, Jinja chat templates, and streaming reasoning /
//! tool-call parsers outside the core workspace `default-members`, talking to any
//! [`veriengine_contract::Scheduler`] exclusively across the token-level northbound contract.

pub mod bridge;
pub mod cli;
pub mod error;
pub mod frontend;
pub mod http;
pub mod parser;

use std::future::Future;
use std::net::SocketAddr;
use std::sync::Arc;

use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;
use veriengine_contract::{Scheduler, SchedulerHandle, spawn_scheduler};

pub use crate::bridge::{
    DEFAULT_MAX_BODY_BYTES, EngineState, RequestStream, ServeConfig, ServeEngine,
};
pub use crate::cli::{
    ServeCliArgs, ServeCliDefaults, run_serve_cli, run_serve_cli_with_scheduler,
    try_parse_serve_cli_from,
};
pub use crate::error::ServeError;
pub use crate::frontend::{
    ChatTemplateConfig, DefaultSampling, IncrementalDetokenizer, MediaContentItem,
    MediaPreprocessor, PreprocessedMedia, RenderedChat, TextFrontend,
};
pub use crate::http::build_router;
pub use crate::parser::{
    ChatFeedOutcome, ChatStreamParser, ChatStreamParserConfig, ParsedChatComplete, ParsedChatDelta,
    ParserFactories, StopStep, StopTracker,
};

/// Handle to a running HTTP/SSE server bound to a local TCP socket.
#[must_use]
pub struct RunningServer {
    addr: SocketAddr,
    engine: ServeEngine,
    shutdown_tx: Option<oneshot::Sender<()>>,
    task: JoinHandle<Result<(), ServeError>>,
}

impl RunningServer {
    /// Bound socket address of the HTTP server.
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// Most recently observed scheduler metrics snapshot.
    pub fn metrics(&self) -> veriengine_contract::SchedulerMetrics {
        self.engine.metrics()
    }

    /// Triggers graceful shutdown and awaits clean termination of the server task.
    pub async fn shutdown(mut self) -> Result<(), ServeError> {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        let res = self.task.await.map_err(|err| ServeError::Internal {
            message: format!("server task join failed: {err}"),
        })?;
        self.engine.shutdown().await;
        res
    }

    /// Waits for the server to exit on its own (for example after a fatal engine error).
    pub async fn wait(self) -> Result<(), ServeError> {
        let engine = self.engine;
        let res = self.task.await.map_err(|err| ServeError::Internal {
            message: format!("server task join failed: {err}"),
        })?;
        engine.shutdown().await;
        res
    }
}

/// Starts an OpenAI-compatible HTTP/SSE server in the background on `listener` backed by any
/// [`Scheduler`].
///
/// The server shuts down cleanly on either [`RunningServer::shutdown`] or an unrecoverable
/// `FatalEngineError` from the scheduler.
pub fn start_server_with_scheduler<S: Scheduler + Send + 'static>(
    listener: TcpListener,
    scheduler: S,
    frontend: Arc<TextFrontend>,
    config: ServeConfig,
) -> Result<RunningServer, ServeError> {
    let handle = spawn_scheduler(scheduler);
    start_server_with_handle(listener, handle, frontend, config)
}

/// Binds a TCP listener on `addr` and starts an OpenAI-compatible HTTP/SSE server in the
/// background backed by any [`Scheduler`].
///
/// The server shuts down cleanly on either [`RunningServer::shutdown`] or an unrecoverable
/// `FatalEngineError` from the scheduler.
pub async fn start_server_on_addr<S: Scheduler + Send + 'static>(
    addr: SocketAddr,
    scheduler: S,
    frontend: Arc<TextFrontend>,
    config: ServeConfig,
) -> Result<RunningServer, ServeError> {
    let listener = TcpListener::bind(addr).await.map_err(|err| {
        ServeError::config(format!("failed to bind HTTP listener on {addr}: {err}"))
    })?;
    start_server_with_scheduler(listener, scheduler, frontend, config)
}

/// Starts an OpenAI-compatible HTTP/SSE server in the background on `listener` backed by an
/// existing [`SchedulerHandle`].
pub fn start_server_with_handle(
    listener: TcpListener,
    scheduler_handle: SchedulerHandle,
    frontend: Arc<TextFrontend>,
    config: ServeConfig,
) -> Result<RunningServer, ServeError> {
    let addr = listener.local_addr().map_err(|err| {
        ServeError::config(format!("failed to query listener local address: {err}"))
    })?;
    let engine = ServeEngine::new(scheduler_handle, frontend, config)?;
    let router = build_router(engine.clone());
    tracing::info!(addr = %addr, model_id = %engine.model_id(), "HTTP/SSE server listening");
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let mut state_rx = engine.subscribe_state();

    let task = tokio::spawn(async move {
        let shutdown_signal = async move {
            tokio::select! {
                _ = shutdown_rx => {}
                _ = wait_for_engine_stop(&mut state_rx) => {}
            }
        };
        axum::serve(
            listener,
            router.into_make_service_with_connect_info::<SocketAddr>(),
        )
        .with_graceful_shutdown(shutdown_signal)
        .await
        .map_err(|err| ServeError::Internal {
            message: format!("HTTP server error: {err}"),
        })
    });

    Ok(RunningServer {
        addr,
        engine,
        shutdown_tx: Some(shutdown_tx),
        task,
    })
}

/// Runs an OpenAI-compatible HTTP/SSE server until `shutdown_signal` resolves or the scheduler
/// terminates fatally.
pub async fn serve_with_scheduler<S, F>(
    listener: TcpListener,
    scheduler: S,
    frontend: Arc<TextFrontend>,
    config: ServeConfig,
    shutdown_signal: F,
) -> Result<(), ServeError>
where
    S: Scheduler + Send + 'static,
    F: Future<Output = ()> + Send + 'static,
{
    let handle = spawn_scheduler(scheduler);
    serve_with_handle(listener, handle, frontend, config, shutdown_signal).await
}

/// Runs an OpenAI-compatible HTTP/SSE server backed by an existing [`SchedulerHandle`] until
/// `shutdown_signal` resolves or the scheduler terminates fatally.
pub async fn serve_with_handle<F>(
    listener: TcpListener,
    scheduler_handle: SchedulerHandle,
    frontend: Arc<TextFrontend>,
    config: ServeConfig,
    shutdown_signal: F,
) -> Result<(), ServeError>
where
    F: Future<Output = ()> + Send + 'static,
{
    let engine = ServeEngine::new(scheduler_handle, frontend, config)?;
    let router = build_router(engine.clone());
    if let Ok(addr) = listener.local_addr() {
        tracing::info!(addr = %addr, model_id = %engine.model_id(), "HTTP/SSE server listening");
    }
    let mut state_rx = engine.subscribe_state();

    let combined_shutdown = async move {
        tokio::select! {
            _ = shutdown_signal => {}
            _ = wait_for_engine_stop(&mut state_rx) => {}
        }
    };

    let res = axum::serve(
        listener,
        router.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(combined_shutdown)
    .await
    .map_err(|err| ServeError::Internal {
        message: format!("HTTP server error: {err}"),
    });
    engine.shutdown().await;
    res
}

async fn wait_for_engine_stop(state_rx: &mut tokio::sync::watch::Receiver<EngineState>) {
    loop {
        if *state_rx.borrow() != EngineState::Running {
            return;
        }
        if state_rx.changed().await.is_err() {
            return;
        }
    }
}
