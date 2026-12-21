//! Shared `serve` CLI argument parser and server entrypoint for standalone model packages.
//!
//! Model-package binaries parse their own model/artifact flags and delegate the `serve`
//! subcommand to [`try_parse_serve_cli_from`] and [`run_serve_cli`] instead of re-implementing
//! HTTP/SSE bind flags, `VeriCache` options, Tokio runtime setup, and graceful shutdown wiring.

use std::ffi::OsString;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use clap::Parser;
use tokio::net::TcpListener;
use veriengine_contract::{
    AnonymizedRequestTraceWriter, BaselineParams, BaselineSchedulerFactory, RequestTraceSink,
    SchedulerFactory, StepTraceSink, StepTraceWriter,
};
use veriengine_runtime::{
    GpuSchedulerConfig, ModelRuntimeBundle, PdController, PdEndpointConfig, RuntimeController,
    resolve_serving_graph, resolve_topology_for_bundle, spawn_gpu_scheduler_with,
};

use crate::{DEFAULT_MAX_BODY_BYTES, ServeConfig, TextFrontend, serve_with_handle};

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

/// Shared CLI flags for `veriengine ... serve [OPTIONS]`.
#[derive(Clone, Debug, Parser)]
#[command(
    name = "serve",
    about = "Run an OpenAI-compatible HTTP/SSE server over a VeriEngine model runtime",
    after_help = "VERIENGINE_PREFIX_CHECKPOINT_STRIDE: token spacing for completion checkpoints on models requiring turn boundaries (default 512, 0 disables extra checkpoints).\n\
        With kv_pool_pages=0, Paged capacity is derived from free VRAM after fixed allocations.\n\
        VERIENGINE_GPU_MEMORY_UTILIZATION: target fraction of total VRAM (default 0.90; >0.10 through 0.98).\n\
        VERIENGINE_CUDAGRAPH_RESERVE_MIB: non-negative MiB to reserve (default 2560 + 160 per bucket, minimum one bucket; 512 without capture).\n\
        VERIENGINE_MAX_CUDA_GRAPHS: maximum cached graphs per engine (default 32, 0 unbounded)."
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

    /// Write `step_trace.jsonl` and `request_trace.jsonl` trace files to this directory.
    #[arg(long)]
    pub trace_dir: Option<PathBuf>,

    /// Optional hot-reloadable policy `params.toml` checked at step boundaries.
    #[arg(long)]
    pub policy_params: Option<PathBuf>,

    /// Optional comma-separated CUDA Graph shape buckets for single-token autoregressive steps
    /// (e.g., `1,2,4,8,16`).
    #[arg(long, value_delimiter = ',')]
    pub single_token_buckets: Vec<usize>,

    /// Enforce bitwise batch-invariant execution (`cuBLASLt` canonical algorithm + fixed seed `0`).
    #[arg(long)]
    pub batch_invariant: bool,

    /// Expose administrative online control endpoints (`POST /admin/refresh_weights`,
    /// `POST /admin/swap_graph`, loopback `POST /admin/reset_cache`). Disabled by default.
    #[arg(long)]
    pub enable_admin: bool,

    /// Comma-separated CUDA device ordinals (e.g. `0,1,2,3`). When 2+ devices are specified,
    /// launches a multi-GPU 1-GPU-per-process cluster.
    #[arg(long, value_delimiter = ',')]
    pub devices: Vec<i32>,

    /// Repeatable topology group assignment (`<name>=<size>[@<stride>]`, e.g. `tp=2@1`, `ep=4@2`).
    #[arg(long = "group")]
    pub groups: Vec<String>,

    /// Bind address for disaggregated RDMA P/D discovery (sole opt-in enabling `/pd/*` routes).
    #[arg(long)]
    pub pd_bind: Option<SocketAddr>,

    /// Logical P/D cluster node identifier (required when `--pd-bind` is set).
    #[arg(long)]
    pub pd_node_id: Option<u64>,

    /// Optional InfiniBand/RoCE HCA name override (`1` HCA for all ranks, or `devices.len()`
    /// comma-separated per-rank HCAs; omit for automatic NUMA-local HCA selection).
    #[arg(long, value_delimiter = ',')]
    pub pd_hca: Vec<String>,

    /// Optional RoCE v2 GID table index override (only valid with `--pd-bind`).
    #[arg(long)]
    pub pd_gid_index: Option<u32>,
}

impl ServeCliArgs {
    /// Resolves a [`ServeConfig`] by overlaying explicit CLI flags onto `defaults`.
    pub(crate) fn to_serve_config(&self, defaults: &ServeCliDefaults) -> ServeConfig {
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
        cfg.enable_admin = self.enable_admin;
        cfg
    }

    /// Translates runtime and caching flags into a [`GpuSchedulerConfig`].
    #[must_use]
    pub(crate) fn to_gpu_scheduler_config(&self) -> GpuSchedulerConfig {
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
            batch_invariant: self.batch_invariant,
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

type TraceSinks = (
    Option<Box<dyn StepTraceSink>>,
    Option<Box<dyn RequestTraceSink>>,
);

fn open_trace_sinks(trace_dir: Option<&Path>) -> Result<TraceSinks, i32> {
    let Some(dir) = trace_dir else {
        return Ok((None, None));
    };
    let step_sink = match StepTraceWriter::create_in_dir(dir) {
        Ok(writer) => Box::new(writer) as Box<dyn StepTraceSink>,
        Err(err) => {
            eprintln!("error: failed to initialize step trace writer: {err}");
            return Err(1);
        }
    };
    let req_sink = match AnonymizedRequestTraceWriter::create_in_dir(dir) {
        Ok(writer) => Box::new(writer) as Box<dyn RequestTraceSink>,
        Err(err) => {
            eprintln!("error: failed to initialize request trace writer: {err}");
            return Err(1);
        }
    };
    Ok((Some(step_sink), Some(req_sink)))
}

/// Awaits either `SIGINT` (`Ctrl-C`) or (on Unix) `SIGTERM` so orchestrators and `kill` trigger
/// graceful HTTP draining, scheduler shutdown, and JSONL trace finalization.
async fn shutdown_signal() {
    #[cfg(unix)]
    {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sigterm) => {
                tokio::select! {
                    _ = tokio::signal::ctrl_c() => {
                        eprintln!("[veriengine-serve] SIGINT received; draining...");
                    }
                    _ = sigterm.recv() => {
                        eprintln!("[veriengine-serve] SIGTERM received; draining...");
                    }
                }
            }
            Err(err) => {
                eprintln!(
                    "[veriengine-serve] warning: failed to install SIGTERM handler ({err}); listening for SIGINT only"
                );
                let _ = tokio::signal::ctrl_c().await;
                eprintln!("[veriengine-serve] SIGINT received; draining...");
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
        eprintln!("[veriengine-serve] shutdown signal received; draining...");
    }
}

/// Spawns the GPU scheduler thread using a custom generic [`SchedulerFactory`], automatically
/// writes `step_trace.jsonl` and `request_trace.jsonl` when `--trace-dir` is passed, and runs
/// the OpenAI-compatible HTTP/SSE server until `SIGINT`/`SIGTERM` or fatal engine error.
pub fn run_serve_cli_with_scheduler<F: SchedulerFactory>(
    mut bundle: ModelRuntimeBundle,
    frontend: Arc<TextFrontend>,
    args: &ServeCliArgs,
    defaults: &ServeCliDefaults,
    scheduler_factory: F,
) -> i32 {
    if let Some(code) = veriengine_runtime::try_run_worker_from_env() {
        return code;
    }
    let mut serve_cfg = args.to_serve_config(defaults);
    let mut gpu_cfg = args.to_gpu_scheduler_config();
    let model_id = serve_cfg.model_id.clone();

    let (trace_sink, request_trace_sink) = match open_trace_sinks(args.trace_dir.as_deref()) {
        Ok(sinks) => sinks,
        Err(code) => return code,
    };

    let resolved_graph =
        match resolve_serving_graph(&bundle, args.profile.as_deref(), args.graph.as_deref()) {
            Ok(g) => g,
            Err(err) => {
                eprintln!("error: failed to resolve serve graph override: {err}");
                return 2;
            }
        };
    gpu_cfg.batch_invariant = gpu_cfg.batch_invariant || resolved_graph.batch_invariant;
    let override_graph = resolved_graph.verified_graph;

    let resolved_topo = match resolve_topology_for_bundle(
        &bundle,
        override_graph.as_ref(),
        &args.devices,
        &args.groups,
    ) {
        Ok(t) => t,
        Err(err) => {
            eprintln!("error: failed to resolve serve topology: {err}");
            return 2;
        }
    };

    if let Err(msg) = configure_serve_topology_and_pd(
        &mut bundle,
        resolved_topo,
        args,
        &mut gpu_cfg,
        &mut serve_cfg,
    ) {
        eprintln!("error: {msg}");
        return 2;
    }

    let runtime_ctrl = RuntimeController::new();
    gpu_cfg.runtime_controller = Some(runtime_ctrl.clone());
    serve_cfg.runtime_controller = Some(runtime_ctrl);

    eprintln!(
        "[veriengine-serve] loading model `{model_id}` from {} (max_context={}, kv_pool_pages={}, dram_frames={})...",
        bundle.weights_path.display(),
        bundle.package.capabilities().max_context_tokens,
        if bundle.kv_pool_pages == 0 {
            "auto".to_owned()
        } else {
            bundle.kv_pool_pages.to_string()
        },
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
        eprintln!("[veriengine-serve] ready: http://{local_addr}/v1 (model={model_id})");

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

fn configure_serve_topology_and_pd(
    bundle: &mut ModelRuntimeBundle,
    mut resolved_topo: Option<veriengine_runtime::DistributedTopology>,
    args: &ServeCliArgs,
    gpu_cfg: &mut GpuSchedulerConfig,
    serve_cfg: &mut ServeConfig,
) -> Result<(), String> {
    if args.devices.len() == 1 {
        let dev = args.devices[0];
        if dev < 0 {
            return Err(format!("--devices ordinal must be >= 0, got {dev}"));
        }
        bundle.device_ordinal = dev;
    }

    let world = resolved_topo
        .as_ref()
        .map_or(1, veriengine_runtime::DistributedTopology::world_size);

    let Some(bind_addr) = args.pd_bind else {
        if args.pd_node_id.is_some() || !args.pd_hca.is_empty() || args.pd_gid_index.is_some() {
            return Err(
                "--pd-node-id, --pd-hca, and --pd-gid-index require --pd-bind to enable P/D mode"
                    .to_owned(),
            );
        }
        bundle.topology = resolved_topo;
        return Ok(());
    };

    let Some(node_id) = args.pd_node_id else {
        return Err("--pd-node-id is required when --pd-bind is set".to_owned());
    };

    let mut pd_ep = PdEndpointConfig::new(node_id, bind_addr);
    if let Some(gid) = args.pd_gid_index {
        pd_ep = pd_ep.with_rdma_gid_index(gid);
    }

    let cleaned_hcas: Vec<String> = args
        .pd_hca
        .iter()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .collect();
    if cleaned_hcas.len() != args.pd_hca.len() {
        return Err("--pd-hca entries must be non-empty HCA device names".to_owned());
    }
    match cleaned_hcas.len() {
        0 => {}
        1 => {
            pd_ep = pd_ep.with_rdma_device(cleaned_hcas[0].clone());
        }
        n if n == world => {
            if let Some(topo) = resolved_topo.take() {
                let per_rank = cleaned_hcas.into_iter().map(Some).collect();
                resolved_topo = Some(
                    topo.with_rdma_devices(per_rank)
                        .map_err(|e| e.to_string())?,
                );
            }
        }
        n => {
            return Err(format!(
                "--pd-hca expects 1 HCA or {world} comma-separated per-rank HCAs, got {n}"
            ));
        }
    }

    let pd_ctrl = PdController::new();
    gpu_cfg.pd_endpoint = Some(pd_ep);
    gpu_cfg.pd_controller = Some(pd_ctrl.clone());
    serve_cfg.pd_controller = Some(pd_ctrl);
    bundle.topology = resolved_topo;
    Ok(())
}

/// Spawns the GPU scheduler thread, starts the multi-threaded Tokio runtime, binds the HTTP
/// listener, and runs the OpenAI-compatible HTTP/SSE server until `SIGINT`/`SIGTERM` or fatal
/// engine error.
///
/// When `--trace-dir` is passed on `args`, automatically records `step_trace.jsonl` and
/// `request_trace.jsonl` inside that directory.
///
/// Returns exit code `0` on clean shutdown or non-zero on startup/runtime error.
pub fn run_serve_cli(
    bundle: ModelRuntimeBundle,
    frontend: Arc<TextFrontend>,
    args: &ServeCliArgs,
    defaults: &ServeCliDefaults,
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
    run_serve_cli_with_scheduler(bundle, frontend, args, defaults, factory)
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
    fn open_trace_sinks_creates_step_and_request_jsonl_writers_when_enabled() {
        assert!(matches!(open_trace_sinks(None), Ok((None, None))));

        let dir =
            std::env::temp_dir().join(format!("veriengine-serve-trace-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (step_sink, req_sink) = open_trace_sinks(Some(&dir)).expect("open trace sinks");
        assert!(step_sink.is_some());
        assert!(req_sink.is_some());
        drop(step_sink);
        drop(req_sink);
        assert!(dir.join("step_trace.jsonl").is_file());
        assert!(dir.join("request_trace.jsonl").is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_distributed_and_pd_flags_validates_strictly() {
        let parsed = try_parse_serve_cli_from([
            "serve",
            "--devices",
            "0,1,2,3",
            "--group",
            "tp=2@1",
            "--group",
            "ep=2@2",
            "--pd-bind",
            "127.0.0.1:0",
            "--pd-node-id",
            "7",
            "--pd-hca",
            "mlx5_0,mlx5_0,mlx5_1,mlx5_1",
            "--pd-gid-index",
            "3",
        ])
        .unwrap();
        assert_eq!(parsed.devices, vec![0, 1, 2, 3]);
        assert_eq!(parsed.groups, vec!["tp=2@1", "ep=2@2"]);
        assert_eq!(
            parsed.pd_bind,
            Some("127.0.0.1:0".parse::<SocketAddr>().unwrap())
        );
        assert_eq!(parsed.pd_node_id, Some(7));
        assert_eq!(parsed.pd_hca, vec!["mlx5_0", "mlx5_0", "mlx5_1", "mlx5_1"]);
        assert_eq!(parsed.pd_gid_index, Some(3));
    }
}
