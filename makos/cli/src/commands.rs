//! Frontend-free CLI subcommands (`verify`, `logits`, `diff`, `sandbox`, `workload`, `bench`,
//! `run`) implementing the unified machine-friendly output contract (`stderr` progress, `stdout`
//! facts + final `PASS` / `FAIL` / `INCONCLUSIVE` verdict token and `--json` / `--report-out`).

mod bench;
mod diff;
mod logits;
mod resolve;
mod run;
mod sandbox;
#[cfg(test)]
mod tests;
mod verify;
mod workload;

use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use clap::{Args, Parser, Subcommand};
use makos_contract::ModelPackage;
use makos_runtime::{DistributedTopology, ModelRuntimeBundle};
use makos_step::{Diagnostic, StepGraph, graph_ir};
use makos_verify::{CommandReport, FactLine, Verdict};
use makos_weights::RankAssignment;

use crate::ModelTokenizer;

use bench::exec_bench;
use diff::exec_diff;
use logits::{exec_logits_check, exec_logits_record};
use run::exec_run;
use sandbox::{exec_sandbox, exec_sandbox_worker};
use verify::exec_verify;
use workload::exec_workload;

pub use bench::GpuBenchSide;

/// Opaque parsed CLI invocation returned by [`try_parse_cli_env`] and [`try_parse_cli_from`].
///
/// Keeping internal clap flag definitions private lets `makos-cli` evolve CLI options without
/// breaking the public `makos` SDK surface.
#[derive(Clone, Debug)]
pub struct ParsedCli(pub(crate) CliArgs);

impl ParsedCli {
    /// Returns `true` for subcommands that execute without loading model safetensors weights
    /// (`verify`, `workload`, `sandbox`, `sandbox-worker`).
    #[must_use]
    pub const fn is_weightless(&self) -> bool {
        is_weightless_command(&self.0.command)
    }
}

/// Shared graph-selection options flattened across subcommands (`verify`, `logits check`, `run`).
#[derive(Clone, Debug, Default, Args)]
pub(crate) struct GraphTargetArgs {
    /// Optional static profile TOML manifest selecting the active graph (mutually exclusive with `--graph`).
    #[arg(long)]
    pub(crate) profile: Option<PathBuf>,

    /// Optional serialized `StepGraph` JSON overriding the default reference graph.
    #[arg(long)]
    pub(crate) graph: Option<PathBuf>,

    /// Optional serialized `OpCandidate` JSON spliced onto the resolved base graph.
    #[arg(long)]
    pub(crate) candidate: Option<PathBuf>,

    /// Optional declarative `OptRecipe` TOML/JSON compiled onto the resolved graph.
    #[arg(long)]
    pub(crate) recipe: Option<PathBuf>,
}

/// Top-level CLI arguments accepted by standalone `makos` model package binaries.
#[derive(Clone, Debug, Parser)]
#[command(
    name = "makos",
    about = "Model-agnostic makos inference, verification, and benchmarking CLI"
)]
pub(crate) struct CliArgs {
    /// Emit structured JSON report to stdout instead of line-oriented fact text.
    #[arg(long, global = true)]
    pub(crate) json: bool,

    /// Archive full JSON report to this path (independent of stdout formatting).
    #[arg(long, global = true)]
    pub(crate) report_out: Option<PathBuf>,

    /// Disable CUDA Graph capture and execute every step eagerly.
    #[arg(long, global = true)]
    pub(crate) eager: bool,

    /// Optional comma-separated CUDA device ordinals for multi-GPU execution (e.g., `0,1`).
    #[arg(long, global = true, value_delimiter = ',')]
    pub(crate) devices: Vec<i32>,

    /// Optional topology group size overrides (`<name>=<world_size>`, repeatable).
    #[arg(long = "group", global = true)]
    pub(crate) groups: Vec<String>,

    #[command(subcommand)]
    pub(crate) command: CliCommand,
}

/// Supported CLI subcommands.
#[derive(Clone, Debug, Subcommand)]
pub(crate) enum CliCommand {
    /// Verify a static profile/graph, OpCandidate, OptRecipe, and assets on CPU.
    Verify(VerifyArgs),
    /// Record or evaluate frozen `.logits` baselines (including strict batch-invariance checks).
    Logits(LogitsArgs),
    /// Localize the first diverging call between two StepGraphs via 64B write-set Span replay.
    Diff(DiffArgs),
    /// Screen an untrusted kernel `OpCandidate` inside an isolated disposable GPU subprocess.
    Sandbox(SandboxArgs),
    /// Synthesize `workload.toml` from a recorded `step_trace.jsonl` with fidelity self-check.
    Workload(WorkloadArgs),
    /// In-situ GPU benchmark: sandbox screen, 8x L2 flush, CUPTI, `when` DP, `confirm`, and `guard`.
    Bench(BenchArgs),
    /// Run single-turn or multi-turn generation, optional tensor dumps, or VeriCache sessions.
    Run(RunArgs),
    /// Internal disposable subprocess worker invoked by `makos sandbox` and `makos bench`.
    #[command(hide = true)]
    SandboxWorker(SandboxWorkerArgs),
}

/// Arguments for `makos verify`.
#[derive(Clone, Debug, Default, Args)]
pub(crate) struct VerifyArgs {
    #[command(flatten)]
    pub(crate) target: GraphTargetArgs,

    /// Verify on-disk kernel artifact existence and SHA-256 digests (pure CPU, no CUDA).
    #[arg(long)]
    pub(crate) check_artifacts: bool,

    /// Verify on-disk frozen `.logits` baseline existence and SHA-256 digests (requires `--profile`).
    #[arg(long)]
    pub(crate) check_baselines: bool,

    /// Optional path to write the verified (and optionally candidate/recipe-compiled) `StepGraph` JSON.
    #[arg(long)]
    pub(crate) emit_graph: Option<PathBuf>,
}

/// Arguments for `makos logits`.
#[derive(Clone, Debug, Args)]
pub(crate) struct LogitsArgs {
    #[command(subcommand)]
    pub(crate) action: LogitsCommand,
}

/// Subcommands under `makos logits`.
#[derive(Clone, Debug, Subcommand)]
pub(crate) enum LogitsCommand {
    /// Record a frozen `.logits` baseline with self-calibrated batch-size noise.
    Record(LogitsRecordArgs),
    /// Evaluate a candidate profile/graph against a frozen `.logits` baseline.
    Check(LogitsCheckArgs),
}

/// Arguments for `makos logits record`.
#[derive(Clone, Debug, Args)]
pub(crate) struct LogitsRecordArgs {
    /// Built-in pinned corpus tier (`smoke` = 16, `standard` = 96, or `custom`).
    #[arg(long, default_value = "smoke")]
    pub(crate) corpus: String,

    /// Optional extra JSONL corpus files appended to the base corpus.
    #[arg(long)]
    pub(crate) extra_corpus: Vec<PathBuf>,

    /// Destination path for the frozen `.logits` baseline file.
    #[arg(long)]
    pub(crate) out: Option<PathBuf>,

    /// Number of top logprobs recorded per generation step.
    #[arg(long, default_value_t = 20)]
    pub(crate) top_k: usize,

    /// Primary batch size during trajectory recording.
    #[arg(long, default_value_t = 4)]
    pub(crate) batch_size: usize,

    /// Alternate batch size for self-calibrated rounding-noise replay.
    #[arg(long, default_value_t = 1)]
    pub(crate) noise_batch_size: usize,

    /// Sampling temperature (`0.0` = deterministic greedy).
    #[arg(long, default_value_t = 0.0)]
    pub(crate) temperature: f32,

    /// Deterministic PRNG seed for non-zero temperature sampling.
    #[arg(long, default_value_t = 42)]
    pub(crate) seed: u64,

    /// Optional cap overriding each corpus entry's `max_output_tokens`.
    #[arg(long)]
    pub(crate) max_tokens: Option<usize>,

    /// Optional `reference` profile TOML manifest (mutually exclusive with `--graph`).
    #[arg(long)]
    pub(crate) profile: Option<PathBuf>,

    /// Optional serialized `StepGraph` JSON overriding the default reference graph.
    #[arg(long)]
    pub(crate) graph: Option<PathBuf>,
}

/// Arguments for `makos logits check`.
#[derive(Clone, Debug, Args)]
pub(crate) struct LogitsCheckArgs {
    #[command(flatten)]
    pub(crate) target: GraphTargetArgs,

    /// Frozen baseline tier (`smoke` | `standard` | `custom`) selected from `--profile` (default `smoke`).
    #[arg(long)]
    pub(crate) tier: Option<String>,

    /// Path to frozen reference `.logits` baseline (mutually exclusive with `--tier`).
    #[arg(long)]
    pub(crate) baseline: Option<PathBuf>,

    /// Optional pinned lowercase 64-hex SHA-256 of the baseline `.logits` file.
    #[arg(long)]
    pub(crate) baseline_sha256: Option<String>,

    /// Batch size for candidate teacher-forcing replay.
    #[arg(long, default_value_t = 4)]
    pub(crate) batch_size: usize,

    /// Optional explicit KL budget (nats) for cross-precision trade-off gates.
    #[arg(long)]
    pub(crate) kl: Option<f64>,

    /// Enforce strict bit-identical `batch_invariant` gate (`bs=1` vs mixed vs reversed batch).
    #[arg(long)]
    pub(crate) batch_invariant: bool,
}

/// Arguments for `makos diff`.
#[derive(Clone, Debug, Args)]
pub(crate) struct DiffArgs {
    /// Optional static profile TOML manifest defining graph A (mutually exclusive with `--graph-a`).
    #[arg(long)]
    pub(crate) profile_a: Option<PathBuf>,

    /// Optional serialized reference `StepGraph` A JSON (defaults to model package reference graph).
    #[arg(long)]
    pub(crate) graph_a: Option<PathBuf>,

    /// Optional static profile TOML manifest defining graph B (mutually exclusive with `--graph-b` / `--candidate`).
    #[arg(long)]
    pub(crate) profile_b: Option<PathBuf>,

    /// Optional serialized candidate `StepGraph` B JSON.
    #[arg(long)]
    pub(crate) graph_b: Option<PathBuf>,

    /// Optional serialized `OpCandidate` JSON spliced onto graph A to form graph B.
    #[arg(long)]
    pub(crate) candidate: Option<PathBuf>,

    /// Frozen baseline tier (`smoke` | `standard` | `custom`) selected from `--profile-a` / `--profile-b`.
    #[arg(long)]
    pub(crate) tier: Option<String>,

    /// Step program name to diff (defaults to first `ProgramKind::Step` in graph A).
    #[arg(long)]
    pub(crate) program: Option<String>,

    /// Explicit comma-separated prompt tokens for the target step.
    #[arg(long)]
    pub(crate) prompt_tokens: Option<String>,

    /// Optional frozen `.logits` baseline to pick a failing conversation from.
    #[arg(long)]
    pub(crate) baseline: Option<PathBuf>,

    /// Conversation `source` id inside `--baseline` (defaults to row 0).
    #[arg(long)]
    pub(crate) source: Option<String>,

    /// Generation step index inside the baseline row (`0` = prompt step, `k > 0` = step `k`).
    #[arg(long, default_value_t = 0)]
    pub(crate) step_index: usize,

    /// Absolute floating-point tolerance for span comparison.
    #[arg(long, default_value_t = 1e-4)]
    pub(crate) atol: f64,

    /// Relative floating-point tolerance for span comparison.
    #[arg(long, default_value_t = 1e-3)]
    pub(crate) rtol: f64,

    /// Optional directory where raw A vs B bytes of the first diverging resource are exported.
    #[arg(long)]
    pub(crate) export_dir: Option<PathBuf>,
}

/// Arguments for `makos workload`.
#[derive(Clone, Debug, Args)]
pub(crate) struct WorkloadArgs {
    /// Path to recorded `step_trace.jsonl`.
    #[arg(long)]
    pub(crate) trace: PathBuf,

    /// Output path for synthesized `workload.toml`.
    #[arg(long)]
    pub(crate) out: PathBuf,

    /// Maximum tolerated relative total-time fidelity error (default `0.05` = 5%).
    #[arg(long, default_value_t = 0.05)]
    pub(crate) max_fidelity_error: f64,

    /// Allow exiting `PASS` even when observed trace fidelity exceeds `--max-fidelity-error`.
    #[arg(long)]
    pub(crate) allow_low_fidelity: bool,
}

/// Arguments for `makos sandbox`.
#[derive(Clone, Debug, Args)]
pub(crate) struct SandboxArgs {
    /// Optional static profile TOML manifest selecting the base graph.
    #[arg(long)]
    pub(crate) profile: Option<PathBuf>,

    /// Optional serialized `StepGraph` JSON selecting the base graph.
    #[arg(long)]
    pub(crate) graph: Option<PathBuf>,

    /// Serialized `OpCandidate` JSON to screen inside the isolated subprocess.
    #[arg(long)]
    pub(crate) candidate: PathBuf,

    /// Wall-clock kill timeout in seconds (catches infinite loops / GPU hangs).
    #[arg(long, default_value_t = 30)]
    pub(crate) timeout_secs: u64,

    /// CUDA device ordinal for sandbox execution.
    #[arg(long, default_value_t = 0)]
    pub(crate) device: i32,

    /// Extra artifact search roots for candidate `.cubin` blobs.
    #[arg(long)]
    pub(crate) artifact_root: Vec<PathBuf>,
}

/// Arguments for `makos bench`.
#[derive(Clone, Debug, Args)]
pub(crate) struct BenchArgs {
    /// Optional static profile TOML manifest selecting the base graph.
    #[arg(long)]
    pub(crate) profile: Option<PathBuf>,

    /// Optional serialized `StepGraph` JSON selecting the base graph.
    #[arg(long)]
    pub(crate) graph: Option<PathBuf>,

    /// Optional `workload.toml` (defaults to synthetic coverage across model bounds).
    #[arg(long)]
    pub(crate) workload: Option<PathBuf>,

    /// One or more serialized `OpCandidate` JSON files to screen, solve `when`, confirm, and guard.
    #[arg(long)]
    pub(crate) candidate: Vec<PathBuf>,

    /// Optional declarative `OptRecipe` TOML/JSON compiled and evaluated against the base graph.
    #[arg(long)]
    pub(crate) recipe: Option<PathBuf>,

    /// Number of timed samples per bucket (default `5`).
    #[arg(long, default_value_t = 5)]
    pub(crate) samples: usize,

    /// Number of unmeasured warmup steps per bucket (default `2`).
    #[arg(long, default_value_t = 2)]
    pub(crate) warmup: usize,

    /// Subprocess sandbox kill timeout per candidate in seconds (default `30`).
    #[arg(long, default_value_t = 30)]
    pub(crate) sandbox_timeout_secs: u64,

    /// Skip subprocess sandbox pre-screening (only for already-trusted candidates).
    #[arg(long)]
    pub(crate) skip_sandbox: bool,

    /// Maximum allowed elementwise `max_abs` diff from baseline logits before disqualification.
    #[arg(long, default_value_t = 1e-2)]
    pub(crate) correctness_max_abs: f32,

    /// Maximum allowed tail `guard` latency regression ratio (`1.10` = +10%).
    #[arg(long, default_value_t = 1.10)]
    pub(crate) guard_max_regression: f64,

    /// Optional shape variable name (`tokens` or `seqs`) for `when` interval solving.
    #[arg(long)]
    pub(crate) when_var: Option<String>,

    /// Export GPU-calibrated `BenchLatencyTable` JSON for policy trace replay simulation.
    #[arg(long)]
    pub(crate) export_table: Option<PathBuf>,

    /// Write the confirmed verified `StepGraph` JSON to this path.
    #[arg(long)]
    pub(crate) out_graph: Option<PathBuf>,

    /// Write the CUPTI `ProfileSummary` JSON to this path.
    #[arg(long)]
    pub(crate) out_profile_summary: Option<PathBuf>,
}

/// Arguments for `makos run`.
#[derive(Clone, Debug, Args)]
pub(crate) struct RunArgs {
    #[command(flatten)]
    pub(crate) target: GraphTargetArgs,

    /// Plain text prompt (encoded via the model package tokenizer).
    #[arg(long)]
    pub(crate) prompt: Option<String>,

    /// Explicit comma-separated prompt token list (e.g. `1,2,3,4`).
    #[arg(long)]
    pub(crate) prompt_tokens: Option<String>,

    /// Path to JSON file containing an array of multi-turn prompts (`Vec<Vec<u32>>`).
    #[arg(long)]
    pub(crate) turns_json: Option<PathBuf>,

    /// Maximum tokens generated per turn.
    #[arg(long, default_value_t = 32)]
    pub(crate) max_tokens: usize,

    /// Sampling temperature (`0.0` = deterministic greedy).
    #[arg(long, default_value_t = 0.0)]
    pub(crate) temperature: f32,

    /// Deterministic sampling seed (used when `temperature > 0.0`).
    #[arg(long, default_value_t = 42)]
    pub(crate) seed: u64,

    /// Dump step-0 raw `f32` logits binary to this path (for external alignment checks).
    #[arg(long)]
    pub(crate) dump_logits: Option<PathBuf>,

    /// Dump requested call output/workspace tensors (`f32` `.bin` + `manifest.json`) to this directory.
    #[arg(long)]
    pub(crate) dump_call_tensors: Option<PathBuf>,

    /// Comma-separated call indices to dump when `--dump-call-tensors` is set.
    #[arg(long)]
    pub(crate) dump_calls: Option<String>,

    /// Enable `VeriCache` Host DRAM session with this many frames.
    #[arg(long)]
    pub(crate) vericache_dram_frames: Option<u32>,

    /// Optional Host DRAM frame override for `PER_SEQ_ARENA` (defaults to `--vericache-dram-frames`).
    #[arg(long)]
    pub(crate) vericache_per_seq_dram_frames: Option<u32>,

    /// Optional local NVMe directory for `VeriCache` cascade spill tier.
    #[arg(long)]
    pub(crate) vericache_nvme_dir: Option<PathBuf>,

    /// Number of NVMe frames when `--vericache-nvme-dir` is set.
    #[arg(long, default_value_t = 64)]
    pub(crate) vericache_nvme_frames: u32,

    /// Optional NVMe frame override for `PER_SEQ_ARENA` (defaults to `--vericache-nvme-frames`).
    #[arg(long)]
    pub(crate) vericache_per_seq_nvme_frames: Option<u32>,

    /// Tenant identifier for `VeriCache` object key isolation.
    #[arg(long, default_value = "cli-default")]
    pub(crate) vericache_tenant: String,

    /// Wipe GPU VMM pages and drop leases between turns to force `VeriCache` hydration.
    #[arg(long)]
    pub(crate) evict_gpu_between_turns: bool,
}

/// Hidden worker arguments used internally by `makos sandbox-worker`.
#[derive(Clone, Debug, Args)]
pub(crate) struct SandboxWorkerArgs {
    #[arg(long)]
    pub(crate) graph: PathBuf,

    #[arg(long)]
    pub(crate) candidate: PathBuf,

    #[arg(long, default_value_t = 0)]
    pub(crate) device: i32,

    #[arg(long)]
    pub(crate) artifact_root: Vec<PathBuf>,
}

/// Parses CLI arguments from an explicit argv iterator without requiring model packages
/// to depend directly on `clap`.
///
/// On `--help` / `--version`, prints clap's output to stdout and returns `Err(0)`.
/// On invalid usage or flags, prints clap's diagnostic to stderr and returns `Err(2)`.
pub fn try_parse_cli_from<I, T>(args: I) -> Result<ParsedCli, i32>
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString> + Clone,
{
    match CliArgs::try_parse_from(args) {
        Ok(parsed) => Ok(ParsedCli(parsed)),
        Err(err) => {
            let _ = err.print();
            if err.use_stderr() {
                Err(Verdict::Inconclusive.exit_code())
            } else {
                Err(Verdict::Pass.exit_code())
            }
        }
    }
}

/// Convenience wrapper calling [`try_parse_cli_from`] on `std::env::args_os()`.
///
/// Automatically dispatches to the isolated 1-GPU distributed worker loop when spawned by a
/// multi-GPU coordinator (`MAKOS_WORKER_CONTROL_SOCK` present in the environment).
pub fn try_parse_cli_env() -> Result<ParsedCli, i32> {
    if let Some(code) = makos_runtime::try_run_worker_from_env() {
        std::process::exit(code);
    }
    try_parse_cli_from(std::env::args_os())
}

pub(crate) fn effective_single_device(bundle: &ModelRuntimeBundle, devices: &[i32]) -> i32 {
    if devices.len() == 1 && bundle.topology.is_none() {
        devices[0]
    } else {
        bundle.device_ordinal
    }
}

pub(crate) fn reject_multi_device_for_command(
    cmd: &str,
    devices: &[i32],
    groups: &[String],
) -> Result<(), Diagnostic> {
    if devices.len() > 1 || !groups.is_empty() {
        return Err(Diagnostic::caller_api(
            format!("{cmd} --devices/--group"),
            "single-GPU execution (<= 1 --devices and no --group)",
            format!("devices={devices:?}, groups={groups:?}"),
            format!("`makos {cmd}` supports single-GPU execution only"),
        ));
    }
    Ok(())
}

pub(crate) fn resolve_cli_topology(
    bundle: &ModelRuntimeBundle,
    graph: &StepGraph,
    devices: &[i32],
    groups: &[String],
) -> Result<Option<DistributedTopology>, Diagnostic> {
    if devices.len() <= 1 {
        if !groups.is_empty() && bundle.topology.is_none() {
            return Err(Diagnostic::caller_api(
                "--group",
                ">= 2 --devices when specifying --group",
                format!("devices={devices:?}, groups={groups:?}"),
                "--group requires multi-GPU --devices selection",
            ));
        }
        return Ok(bundle.topology.clone());
    }
    let world = devices.len();
    let mut group_specs: Vec<(String, u32)> = Vec::new();
    for spec in groups {
        let Some((name, size_str)) = spec.split_once('=') else {
            return Err(Diagnostic::caller_api(
                "--group",
                "<group_name>=<world_size>",
                spec,
                "invalid --group syntax",
            ));
        };
        let size: u32 = size_str.parse().map_err(|_| {
            Diagnostic::caller_api(
                "--group",
                "positive integer world_size",
                size_str,
                "invalid group size in --group",
            )
        })?;
        group_specs.push((name.to_owned(), size));
    }
    if group_specs.is_empty() {
        let ir = graph_ir(graph);
        let matching: Vec<(String, u32)> = ir
            .groups
            .iter()
            .filter(|g| g.size as usize == world)
            .map(|g| (g.name.clone(), g.size))
            .collect();
        if matching.len() == 1 {
            group_specs = matching;
        } else if !ir.groups.is_empty() {
            return Err(Diagnostic::caller_api(
                "--group",
                format!("explicit --group <name>=<size> matching {} devices", world),
                format!("{} declared groups", ir.groups.len()),
                "ambiguous topology groups in StepGraph; specify --group explicitly",
            ));
        }
    }
    let mut assignments = Vec::with_capacity(world);
    for rank in 0..world {
        let mut ra = RankAssignment::single_gpu();
        for (name, size) in &group_specs {
            let group_rank = (rank as u32) % (*size).max(1);
            ra = ra.with_group(name.clone(), group_rank, *size)?;
        }
        assignments.push(ra);
    }
    let topo = DistributedTopology::spmd(devices.to_vec(), assignments)?;
    Ok(Some(topo))
}

const fn is_weightless_command(cmd: &CliCommand) -> bool {
    matches!(
        cmd,
        CliCommand::Verify(_)
            | CliCommand::Workload(_)
            | CliCommand::Sandbox(_)
            | CliCommand::SandboxWorker(_)
    )
}

/// Executes any weightless subcommand (`verify`, `workload`, `sandbox`, or hidden
/// `sandbox-worker`) without opening or materializing model safetensors weights.
pub fn run_weightless_with_package(
    package: &dyn ModelPackage,
    artifact_roots: &[PathBuf],
    cli: &ParsedCli,
) -> i32 {
    let args = &cli.0;
    if let CliCommand::SandboxWorker(ref worker_args) = args.command {
        return exec_sandbox_worker(package, worker_args);
    }

    let start = Instant::now();
    let cmd_name = command_name(&args.command);
    let report = match &args.command {
        CliCommand::Verify(verify_args) => exec_verify(package, artifact_roots, verify_args, start),
        CliCommand::Workload(wl_args) => exec_workload(wl_args, start),
        CliCommand::Sandbox(sb_args) => exec_sandbox(package, artifact_roots, sb_args, start),
        other => Err(Diagnostic::caller_api(
            "run_weightless_with_package",
            "weightless subcommand (verify/workload/sandbox/sandbox-worker)",
            command_name(other),
            "command requires a loaded ModelRuntimeBundle with model weights",
        )),
    };
    let report = match report {
        Ok(rep) => rep,
        Err(err) => inconclusive_report(cmd_name, err, start.elapsed().as_millis() as u64),
    };
    emit_report(args, &report)
}

/// Parses OS command-line arguments and executes the selected subcommand against `bundle`
/// and `tokenizer`, printing the unified report to `stdout` and returning the contract exit code
/// (`0`/`1`/`2`).
pub fn run_cli_with_bundle(bundle: &ModelRuntimeBundle, tokenizer: &dyn ModelTokenizer) -> i32 {
    let cli = match try_parse_cli_env() {
        Ok(a) => a,
        Err(code) => return code,
    };
    run_cli_args(bundle, tokenizer, &cli)
}

/// Executes pre-parsed [`ParsedCli`] against `bundle` and `tokenizer`, emits the formatted report
/// to `stdout` (plus optional `--report-out`), and returns exit code `0` (`PASS`), `1` (`FAIL`),
/// or `2` (`INCONCLUSIVE`).
pub fn run_cli_args(
    bundle: &ModelRuntimeBundle,
    tokenizer: &dyn ModelTokenizer,
    cli: &ParsedCli,
) -> i32 {
    if cli.is_weightless() {
        return run_weightless_with_package(bundle.package.as_ref(), &bundle.artifact_roots, cli);
    }

    let args = &cli.0;
    let start = Instant::now();
    let cmd_name = command_name(&args.command);

    let report = match execute_command(bundle, tokenizer, args, start) {
        Ok(rep) => rep,
        Err(err) => inconclusive_report(cmd_name, err, start.elapsed().as_millis() as u64),
    };

    emit_report(args, &report)
}

fn command_name(cmd: &CliCommand) -> &'static str {
    match cmd {
        CliCommand::Verify(_) => "verify",
        CliCommand::Logits(l) => match l.action {
            LogitsCommand::Record(_) => "logits record",
            LogitsCommand::Check(_) => "logits check",
        },
        CliCommand::Diff(_) => "diff",
        CliCommand::Workload(_) => "workload",
        CliCommand::Sandbox(_) => "sandbox",
        CliCommand::Bench(_) => "bench",
        CliCommand::Run(_) => "run",
        CliCommand::SandboxWorker(_) => "sandbox-worker",
    }
}

fn inconclusive_report(cmd_name: &str, err: Diagnostic, elapsed_ms: u64) -> CommandReport {
    CommandReport {
        command: cmd_name.to_owned(),
        verdict: Verdict::Inconclusive,
        summary: err.to_string(),
        facts: vec![
            FactLine::new("error", Some(elapsed_ms))
                .field("category", err.category)
                .field("subject", &err.subject)
                .field("expected", &err.expected)
                .field("actual", &err.actual),
        ],
        total_duration_ms: Some(elapsed_ms),
        details: serde_json::json!({
            "category": err.category.to_string(),
            "subject": err.subject,
            "expected": err.expected,
            "actual": err.actual,
            "message": err.message,
        }),
    }
}

fn emit_report(args: &CliArgs, report: &CommandReport) -> i32 {
    if let Some(ref out_path) = args.report_out
        && let Ok(pretty) = report.to_json_pretty()
    {
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            let _ = fs::create_dir_all(parent);
        }
        if let Err(err) = fs::write(out_path, pretty) {
            eprintln!(
                "warning: failed to write --report-out {}: {err}",
                out_path.display()
            );
        }
    }

    if args.json {
        match report.to_json_pretty() {
            Ok(s) => println!("{s}"),
            Err(err) => {
                eprintln!("error: failed to serialize JSON report: {err}");
                return Verdict::Inconclusive.exit_code();
            }
        }
    } else {
        println!("{}", report.format_text());
    }

    report.verdict.exit_code()
}

fn execute_command(
    bundle: &ModelRuntimeBundle,
    tokenizer: &dyn ModelTokenizer,
    args: &CliArgs,
    start: Instant,
) -> Result<CommandReport, Diagnostic> {
    match &args.command {
        CliCommand::Verify(verify_args) => exec_verify(
            bundle.package.as_ref(),
            &bundle.artifact_roots,
            verify_args,
            start,
        ),
        CliCommand::Logits(logits_args) => match &logits_args.action {
            LogitsCommand::Record(rec_args) => exec_logits_record(
                bundle,
                tokenizer,
                rec_args,
                args.eager,
                &args.devices,
                &args.groups,
                start,
            ),
            LogitsCommand::Check(chk_args) => exec_logits_check(
                bundle,
                chk_args,
                args.eager,
                &args.devices,
                &args.groups,
                start,
            ),
        },
        CliCommand::Diff(diff_args) => {
            reject_multi_device_for_command("diff", &args.devices, &args.groups)?;
            let device = effective_single_device(bundle, &args.devices);
            exec_diff(bundle, diff_args, device, start)
        }
        CliCommand::Bench(bench_args) => {
            reject_multi_device_for_command("bench", &args.devices, &args.groups)?;
            let device = effective_single_device(bundle, &args.devices);
            exec_bench(bundle, bench_args, args.eager, device, start)
        }
        CliCommand::Workload(wl_args) => exec_workload(wl_args, start),
        CliCommand::Sandbox(sb_args) => exec_sandbox(
            bundle.package.as_ref(),
            &bundle.artifact_roots,
            sb_args,
            start,
        ),
        CliCommand::Run(run_args) => exec_run(
            bundle,
            tokenizer,
            run_args,
            args.eager,
            &args.devices,
            &args.groups,
            start,
        ),
        CliCommand::SandboxWorker(_) => Err(Diagnostic::caller_api(
            "sandbox-worker",
            "weightless dispatch",
            "execute_command",
            "sandbox-worker should be dispatched via run_weightless_with_package",
        )),
    }
}
