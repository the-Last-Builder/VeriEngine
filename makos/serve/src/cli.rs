//! Shared `serve` CLI argument parser and server entrypoint for standalone model packages.
//!
//! Model-package binaries parse their own model/artifact flags and delegate the `serve`
//! subcommand to [`try_parse_serve_cli_from`] and [`run_serve_cli`] instead of re-implementing
//! HTTP/SSE bind flags, `VeriCache` options, Tokio runtime setup, and graceful shutdown wiring.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use clap::Parser;
use makos_contract::{
    BaselineParams, BaselineSchedulerFactory, Diagnostic, RequestTraceSink, SchedulerFactory,
    StepTraceSink,
};
use makos_runtime::{
    GpuSchedulerConfig, ModelRuntimeBundle, resolve_graph_override, spawn_gpu_scheduler_with,
};
use tokio::net::TcpListener;

use crate::{DEFAULT_MAX_BODY_BYTES, ServeConfig, TextFrontend, serve_with_handle};

/// Factory callback injected by model-package binaries when `--trace-dir` is enabled, keeping
/// `makos-serve` and `makos-runtime` strictly free of Parquet/Arrow dependencies.
pub type StepTraceSinkFactory = fn(&Path) -> Result<Box<dyn StepTraceSink>, Diagnostic>;

/// Factory callback injected by model-package binaries to record anonymized request arrival traces
/// (`request_trace.jsonl`) when `--trace-dir` is enabled.
pub type RequestTraceSinkFactory = fn(&Path) -> Result<Box<dyn RequestTraceSink>, Diagnostic>;

/// Model-package defaults applied when corresponding `serve` CLI flags are omitted.
#[must_use]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServeCliDefaults {
    /// Default public OpenAI model identifier when `--model-id` is omitted.
    pub model_id: String,
    /// Default reasoning parser name when `--reasoning-parser` is omitted.
    pub reasoning_parser: Option<String>,
    /// Default tool parser name when `--tool-parser` is omitted (falls back to scheduler capability hint if `None`).
    pub tool_parser: Option<String>,
    /// Default completion token budget when `--default-max-tokens` is omitted.
    pub default_max_tokens: usize,
}

impl ServeCliDefaults {
    /// Creates defaults for the given public model identifier with a 2048-token default budget.
    pub fn new(model_id: impl Into<String>) -> Self {
        Self {
            model_id: model_id.into(),
            reasoning_parser: None,
            tool_parser: None,
            default_max_tokens: 2048,
        }
    }
}

/// Shared CLI flags for `makos ... serve [OPTIONS]`.
#[derive(Clone, Debug, Parser)]
#[command(
    name = "serve",
    about = "Run an OpenAI-compatible HTTP/SSE server over a makos model runtime"
)]
pub struct ServeCliArgs {
    /// Bind address for the HTTP listener.
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,

    /// TCP listen port for the HTTP listener.
    #[arg(long, default_value_t = 8080)]
    pub port: u16,

    /// Public OpenAI model identifier (defaults to model package default).
    #[arg(long)]
    pub model_id: Option<String>,

    /// Reasoning parser name or `none` to disable reasoning separation.
    #[arg(long)]
    pub reasoning_parser: Option<String>,

    /// Tool parser name or `none` to force passthrough mode.
    #[arg(long)]
    pub tool_parser: Option<String>,

    /// Default completion token budget when requests omit `max_tokens`.
    #[arg(long)]
    pub default_max_tokens: Option<usize>,

    /// Maximum HTTP request body size in bytes (defaults to 64 MiB).
    #[arg(long, default_value_t = DEFAULT_MAX_BODY_BYTES)]
    pub max_body_bytes: usize,

    /// Optional static profile TOML manifest selecting the serving `StepGraph` (mutually exclusive with `--graph`).
    #[arg(long)]
    pub profile: Option<PathBuf>,

    /// Optional serialized `StepGraph` JSON overriding the package default reference graph.
    #[arg(long)]
    pub graph: Option<PathBuf>,

    /// Disable CUDA Graph capture and execute every step eagerly.
    #[arg(long)]
    pub eager: bool,

    /// Advertise greedy-only generation (reject non-zero temperature requests).
    #[arg(long)]
    pub disable_sampling: bool,

    /// Enable `VeriCache` Host DRAM prefix cache with this frame capacity (`0` = disabled).
    #[arg(long, default_value_t = 0)]
    pub vericache_dram_frames: u32,

    /// Optional `VeriCache` Host DRAM frame override for `PER_SEQ_ARENA` (defaults to `--vericache-dram-frames`).
    #[arg(long)]
    pub vericache_per_seq_dram_frames: Option<u32>,

    /// Optional `VeriCache` NVMe spill directory.
    #[arg(long)]
    pub vericache_nvme_dir: Option<PathBuf>,

    /// `VeriCache` NVMe frame capacity (`0` = disabled).
    #[arg(long, default_value_t = 0)]
    pub vericache_nvme_frames: u32,

    /// Optional `VeriCache` NVMe frame override for `PER_SEQ_ARENA` (defaults to `--vericache-nvme-frames`).
    #[arg(long)]
    pub vericache_per_seq_nvme_frames: Option<u32>,

    /// Write `(step, program, q_lens, seq_lens, step_us)` Parquet trace files to this directory.
    #[arg(long)]
    pub trace_dir: Option<PathBuf>,

    /// Optional hot-reloadable policy `params.toml` checked at step boundaries.
    #[arg(long)]
    pub policy_params: Option<PathBuf>,

    /// Optional comma-separated CUDA Graph shape buckets for single-token autoregressive steps
    /// (e.g., `1,2,4,8,16`).
    #[arg(long, value_delimiter = ',')]
    pub single_token_buckets: Vec<usize>,
}

impl ServeCliArgs {
    /// Resolves a [`ServeConfig`] by overlaying explicit CLI flags onto `defaults`.
    pub fn to_serve_config(&self, defaults: &ServeCliDefaults) -> ServeConfig {
        let model_id = self
            .model_id
            .clone()
            .unwrap_or_else(|| defaults.model_id.clone());
        let mut cfg = ServeConfig::new(model_id);
        cfg.reasoning_parser = match self.reasoning_parser.as_deref() {
            Some(name) if name.eq_ignore_ascii_case("none") => None,
            Some(name) => Some(name.to_owned()),
            None => defaults.reasoning_parser.clone(),
        };
        cfg.tool_parser = match self.tool_parser.as_deref() {
            Some(name) if name.eq_ignore_ascii_case("none") => Some("passthrough".to_owned()),
            Some(name) => Some(name.to_owned()),
            None => defaults.tool_parser.clone(),
        };
        cfg.default_max_tokens = self
            .default_max_tokens
            .unwrap_or(defaults.default_max_tokens)
            .max(1);
        cfg.max_body_bytes = self.max_body_bytes.max(1);
        cfg
    }

    /// Translates runtime and caching flags into a [`GpuSchedulerConfig`].
    #[must_use]
    pub fn to_gpu_scheduler_config(&self) -> GpuSchedulerConfig {
        GpuSchedulerConfig {
            eager_mode: self.eager,
            supports_sampling: !self.disable_sampling,
            vericache_dram_frames: self.vericache_dram_frames,
            vericache_per_seq_dram_frames: self.vericache_per_seq_dram_frames,
            vericache_nvme_dir: self.vericache_nvme_dir.clone(),
            vericache_nvme_frames: self.vericache_nvme_frames,
            vericache_per_seq_nvme_frames: self.vericache_per_seq_nvme_frames,
            policy_params_path: self.policy_params.clone(),
            single_token_batch_buckets: self.single_token_buckets.clone(),
            ..GpuSchedulerConfig::default()
        }
    }
}

/// Parses `serve` CLI arguments from an explicit argv iterator (with argv[0] as the command name,
/// e.g. `&["serve", "--port", "8080"]`) without requiring model packages to depend on `clap`.
///
/// On `--help` / `--version`, prints clap's output to stdout and returns `Err(0)`.
/// On invalid usage or flags, prints clap's diagnostic to stderr and returns `Err(2)`.
pub fn try_parse_serve_cli_from<I, T>(args: I) -> Result<ServeCliArgs, i32>
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    match ServeCliArgs::try_parse_from(args) {
        Ok(parsed) => Ok(parsed),
        Err(err) => {
            let _ = err.print();
            if err.use_stderr() { Err(2) } else { Err(0) }
        }
    }
}

fn resolve_trace_sink(
    trace_dir: Option<&Path>,
    trace_factory: Option<StepTraceSinkFactory>,
) -> Result<Option<Box<dyn StepTraceSink>>, i32> {
    match trace_dir {
        Some(dir) => match trace_factory {
            Some(factory) => match factory(dir) {
                Ok(sink) => Ok(Some(sink)),
                Err(err) => {
                    eprintln!("error: failed to initialize step trace sink: {err}");
                    Err(1)
                }
            },
            None => {
                eprintln!(
                    "error: --trace-dir was requested, but this binary did not wire a StepTraceSinkFactory"
                );
                Err(2)
            }
        },
        None => Ok(None),
    }
}

/// Awaits either `SIGINT` (`Ctrl-C`) or (on Unix) `SIGTERM` so orchestrators and `kill` trigger
/// graceful HTTP draining, scheduler shutdown, and `StepTraceSink` Parquet footer finalization.
async fn shutdown_signal() {
    #[cfg(unix)]
    {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sigterm) => {
                tokio::select! {
                    _ = tokio::signal::ctrl_c() => {
                        eprintln!("[makos-serve] SIGINT received; draining...");
                    }
                    _ = sigterm.recv() => {
                        eprintln!("[makos-serve] SIGTERM received; draining...");
                    }
                }
            }
            Err(err) => {
                eprintln!(
                    "[makos-serve] warning: failed to install SIGTERM handler ({err}); listening for SIGINT only"
                );
                let _ = tokio::signal::ctrl_c().await;
                eprintln!("[makos-serve] SIGINT received; draining...");
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
        eprintln!("[makos-serve] shutdown signal received; draining...");
    }
}

/// Spawns the GPU scheduler thread using a custom generic [`SchedulerFactory`], optional
/// step-trace and anonymized request-trace factories when `--trace-dir` is passed, and runs the
/// OpenAI-compatible HTTP/SSE server until `SIGINT`/`SIGTERM` or fatal engine error.
pub fn run_serve_cli_with_scheduler<F: SchedulerFactory>(
    bundle: ModelRuntimeBundle,
    frontend: Arc<TextFrontend>,
    args: &ServeCliArgs,
    defaults: &ServeCliDefaults,
    scheduler_factory: F,
    trace_factory: Option<StepTraceSinkFactory>,
    request_trace_factory: Option<RequestTraceSinkFactory>,
) -> i32 {
    let serve_cfg = args.to_serve_config(defaults);
    let gpu_cfg = args.to_gpu_scheduler_config();
    let model_id = serve_cfg.model_id.clone();

    let trace_sink = match resolve_trace_sink(args.trace_dir.as_deref(), trace_factory) {
        Ok(sink) => sink,
        Err(code) => return code,
    };
    let request_trace_sink = match (args.trace_dir.as_deref(), request_trace_factory) {
        (Some(dir), Some(factory)) => match factory(dir) {
            Ok(sink) => Some(sink),
            Err(err) => {
                eprintln!("error: failed to initialize request trace sink: {err}");
                return 1;
            }
        },
        _ => None,
    };

    let override_graph =
        match resolve_graph_override(&bundle, args.profile.as_deref(), args.graph.as_deref()) {
            Ok(g) => g,
            Err(err) => {
                eprintln!("error: failed to resolve serve graph override: {err}");
                return 2;
            }
        };

    eprintln!(
        "[makos-serve] loading model `{model_id}` from {} (max_context={}, kv_pool_pages={}, dram_frames={})...",
        bundle.weights_path.display(),
        bundle.package.capabilities().max_context_tokens,
        bundle.kv_pool_pages,
        gpu_cfg.vericache_dram_frames,
    );
    let scheduler_handle = match spawn_gpu_scheduler_with(
        bundle,
        override_graph,
        gpu_cfg,
        scheduler_factory,
        trace_sink,
        request_trace_sink,
    ) {
        Ok(h) => h,
        Err(err) => {
            eprintln!("error: failed to initialize GPU scheduler: {err}");
            return 1;
        }
    };

    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(err) => {
            eprintln!("error: failed to start Tokio runtime: {err}");
            scheduler_handle.shutdown();
            return 1;
        }
    };

    let bind_addr = format!("{}:{}", args.host, args.port);
    let res = runtime.block_on(async move {
        let listener = TcpListener::bind(&bind_addr)
            .await
            .map_err(|err| format!("failed to bind {bind_addr}: {err}"))?;
        let local_addr = listener
            .local_addr()
            .map_err(|err| format!("failed to inspect local address: {err}"))?;
        eprintln!("[makos-serve] ready: http://{local_addr}/v1 (model={model_id})");

        serve_with_handle(
            listener,
            scheduler_handle,
            frontend,
            serve_cfg,
            shutdown_signal(),
        )
        .await
        .map_err(|err| err.to_string())
    });

    match res {
        Ok(()) => 0,
        Err(err) => {
            eprintln!("error: {err}");
            1
        }
    }
}

/// Spawns the GPU scheduler thread, starts the multi-threaded Tokio runtime, binds the HTTP
/// listener, and runs the OpenAI-compatible HTTP/SSE server until `Ctrl-C` or fatal engine error.
///
/// When `--trace-dir` is passed on `args`, constructs the [`StepTraceSink`] via `trace_factory`
/// (failing explicitly with exit code `2` if no factory was supplied).
///
/// Returns exit code `0` on clean shutdown or non-zero on startup/runtime error.
pub fn run_serve_cli(
    bundle: ModelRuntimeBundle,
    frontend: Arc<TextFrontend>,
    args: &ServeCliArgs,
    defaults: &ServeCliDefaults,
    trace_factory: Option<StepTraceSinkFactory>,
) -> i32 {
    let gpu_cfg = args.to_gpu_scheduler_config();
    let default_params = BaselineParams {
        max_batch_tokens: bundle.max_batch_tokens.max(1),
        max_batch_seqs: bundle.max_batch_seqs.max(1),
        max_prompt_chunk_tokens: bundle.max_batch_tokens.max(1),
        max_queue_depth: gpu_cfg.max_queue_depth.max(1),
        prioritize_generating: true,
        min_prefix_cache_tokens: 1,
        ..BaselineParams::default()
    };
    let factory = match BaselineSchedulerFactory::new(default_params) {
        Ok(f) => f,
        Err(err) => {
            eprintln!("error: failed to construct baseline scheduler parameters: {err}");
            return 1;
        }
    };
    run_serve_cli_with_scheduler(
        bundle,
        frontend,
        args,
        defaults,
        factory,
        trace_factory,
        None,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_defaults_and_overrides_work_deterministically() {
        let defaults = ServeCliDefaults {
            model_id: "reference-model".to_owned(),
            reasoning_parser: Some("deepseek_r1".to_owned()),
            tool_parser: None,
            default_max_tokens: 2048,
        };

        let parsed = try_parse_serve_cli_from(["serve"]).unwrap();
        assert_eq!(parsed.host, "127.0.0.1");
        assert_eq!(parsed.port, 8080);
        let serve_cfg = parsed.to_serve_config(&defaults);
        assert_eq!(serve_cfg.model_id, "reference-model");
        assert_eq!(serve_cfg.reasoning_parser.as_deref(), Some("deepseek_r1"));
        assert_eq!(serve_cfg.tool_parser, None);
        assert_eq!(serve_cfg.default_max_tokens, 2048);

        let gpu_cfg = parsed.to_gpu_scheduler_config();
        assert!(!gpu_cfg.eager_mode);
        assert!(gpu_cfg.supports_sampling);
        assert_eq!(gpu_cfg.vericache_dram_frames, 0);

        let custom = try_parse_serve_cli_from([
            "serve",
            "--host",
            "0.0.0.0",
            "--port",
            "9090",
            "--model-id",
            "custom-id",
            "--reasoning-parser",
            "NONE",
            "--tool-parser",
            "none",
            "--default-max-tokens",
            "512",
            "--eager",
            "--disable-sampling",
            "--vericache-dram-frames",
            "64",
            "--vericache-per-seq-dram-frames",
            "16",
            "--vericache-nvme-dir",
            "/tmp/nvme",
            "--vericache-nvme-frames",
            "128",
            "--vericache-per-seq-nvme-frames",
            "8",
            "--profile",
            "profiles/optimized.toml",
            "--trace-dir",
            "/tmp/traces",
        ])
        .unwrap();
        let custom_serve = custom.to_serve_config(&defaults);
        assert_eq!(custom_serve.model_id, "custom-id");
        assert_eq!(custom_serve.reasoning_parser, None);
        assert_eq!(custom_serve.tool_parser.as_deref(), Some("passthrough"));
        assert_eq!(custom_serve.default_max_tokens, 512);

        let custom_gpu = custom.to_gpu_scheduler_config();
        assert!(custom_gpu.eager_mode);
        assert!(!custom_gpu.supports_sampling);
        assert_eq!(custom_gpu.vericache_dram_frames, 64);
        assert_eq!(custom_gpu.vericache_per_seq_dram_frames, Some(16));
        assert_eq!(
            custom_gpu.vericache_nvme_dir,
            Some(PathBuf::from("/tmp/nvme"))
        );
        assert_eq!(custom_gpu.vericache_nvme_frames, 128);
        assert_eq!(custom_gpu.vericache_per_seq_nvme_frames, Some(8));
        assert_eq!(
            custom.profile,
            Some(PathBuf::from("profiles/optimized.toml"))
        );
        assert_eq!(custom.trace_dir, Some(PathBuf::from("/tmp/traces")));
    }

    #[test]
    fn parse_help_and_unknown_flag_return_standard_exit_codes() {
        assert_eq!(
            try_parse_serve_cli_from(["serve", "--help"]).unwrap_err(),
            0
        );
        assert_eq!(
            try_parse_serve_cli_from(["serve", "--unknown-serve-flag"]).unwrap_err(),
            2
        );
    }

    #[test]
    fn resolve_trace_sink_handles_disabled_missing_failing_and_valid_factories() {
        struct NoopSink;
        impl StepTraceSink for NoopSink {
            fn record_step(
                &mut self,
                _step: u64,
                _program: &str,
                _q_lens: &[u32],
                _seq_lens: &[u32],
                _step_us: u64,
            ) -> Result<(), Diagnostic> {
                Ok(())
            }

            fn finish(&mut self) -> Result<(), Diagnostic> {
                Ok(())
            }
        }

        fn ok_factory(_dir: &Path) -> Result<Box<dyn StepTraceSink>, Diagnostic> {
            Ok(Box::new(NoopSink))
        }

        fn failing_factory(_dir: &Path) -> Result<Box<dyn StepTraceSink>, Diagnostic> {
            Err(Diagnostic::caller_api(
                "trace_dir",
                "writable trace directory",
                "injected test error",
                "synthetic factory failure",
            ))
        }

        // Disabled `--trace-dir` returns Ok(None) regardless of factory presence.
        assert!(resolve_trace_sink(None, None).unwrap().is_none());
        assert!(
            resolve_trace_sink(None, Some(failing_factory))
                .unwrap()
                .is_none()
        );

        let dir = Path::new("/tmp/unused-trace-dir");
        // Missing factory fails closed with exit code 2.
        assert_eq!(resolve_trace_sink(Some(dir), None).err(), Some(2));
        // Failing factory returns exit code 1.
        assert_eq!(
            resolve_trace_sink(Some(dir), Some(failing_factory)).err(),
            Some(1)
        );
        // Valid factory produces an active sink.
        assert!(
            resolve_trace_sink(Some(dir), Some(ok_factory))
                .unwrap()
                .is_some()
        );
    }
}
