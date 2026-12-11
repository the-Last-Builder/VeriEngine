//! Frontend-free CLI subcommands (`verify`, `run`, `record`, `test`, `diff`) implementing the
//! unified machine-friendly output contract (`stderr` progress, `stdout` facts + final
//! `PASS` / `FAIL` / `INCONCLUSIVE` verdict token and `--json` / `--report-out` support).

mod bench;
mod diff;
mod recipe;
mod record;
mod resolve;
mod run;
mod sandbox;
mod test;
#[cfg(test)]
mod tests;
mod verify;
mod workload;

use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use clap::{Args, Parser, Subcommand};
use makos_contract::ModelPackage;
use makos_runtime::ModelRuntimeBundle;
use makos_verify::{CommandReport, FactLine, Verdict, VerifyError};

use crate::ModelTokenizer;

use bench::exec_bench;
use diff::exec_diff;
use recipe::exec_recipe;
use record::exec_record;
use run::exec_run;
use sandbox::{exec_sandbox, exec_sandbox_worker};
use test::exec_test;
use verify::exec_verify;
use workload::exec_workload;

pub use bench::GpuBenchSide;

/// Top-level CLI arguments accepted by standalone `makos` model package binaries.
#[derive(Clone, Debug, Parser)]
#[command(
    name = "makos",
    about = "Model-agnostic makos inference & verification CLI"
)]
pub struct CliArgs {
    /// Emit structured JSON report to stdout instead of line-oriented fact text.
    #[arg(long, global = true)]
    pub json: bool,

    /// Archive full JSON report to this path (independent of stdout formatting).
    #[arg(long, global = true)]
    pub report_out: Option<PathBuf>,

    /// Disable CUDA Graph capture and execute every step eagerly.
    #[arg(long, global = true)]
    pub eager: bool,

    #[command(subcommand)]
    pub command: CliCommand,
}

/// Supported CLI subcommands.
#[derive(Clone, Debug, Subcommand)]
pub enum CliCommand {
    /// Verify a static profile/graph, driver role projection, state specs, kernel_index, and assets on CPU.
    Verify(VerifyArgs),
    /// Run single-turn or multi-turn generation, optional tensor dumps, or VeriCache DRAM/NVMe turns.
    Run(RunArgs),
    /// Record a frozen `e2e-logits` Parquet baseline with self-calibrated batch-size noise.
    Record(RecordArgs),
    /// Verify a candidate profile/graph against a frozen `e2e-logits` Parquet baseline.
    Test(TestArgs),
    /// Localize the first diverging call between two StepGraphs via 64B write-set Span replay.
    Diff(DiffArgs),
    /// Synthesize `workload.toml` from a recorded step_trace Parquet with fidelity self-check.
    Workload(WorkloadArgs),
    /// Compile and verify a declarative step-graph optimization `StepRecipe` on CPU.
    Recipe(RecipeArgs),
    /// Screen an untrusted kernel `Candidate` inside an isolated disposable GPU subprocess.
    Sandbox(SandboxArgs),
    /// In-situ GPU benchmark: sandbox screen, independent prefixes, 8x L2 flush, CUPTI, `when` DP, `confirm`, and `guard`.
    Bench(BenchArgs),
    /// Internal disposable subprocess worker invoked by `makos sandbox` and `makos bench`.
    #[command(hide = true)]
    SandboxWorker(SandboxWorkerArgs),
}

/// Arguments for `makos verify`.
#[derive(Clone, Debug, Args)]
pub struct VerifyArgs {
    /// Optional static profile TOML manifest to resolve and verify.
    #[arg(long)]
    pub profile: Option<PathBuf>,

    /// Optional serialized `StepGraph` JSON overriding the default reference graph.
    #[arg(long)]
    pub graph: Option<PathBuf>,

    /// Optional serialized `Candidate` JSON spliced onto the resolved base graph.
    #[arg(long)]
    pub candidate: Option<PathBuf>,

    /// Optional declarative `StepRecipe` TOML/JSON compiled and swap_graph-checked onto the base graph.
    #[arg(long)]
    pub recipe: Option<PathBuf>,

    /// Optional `kernel_index/<family>.toml` manifest to validate exhaustively on CPU.
    #[arg(long)]
    pub kernel_index: Option<PathBuf>,

    /// Optional content-addressed `blobs/` root verified alongside `--kernel-index`.
    #[arg(long)]
    pub blobs_dir: Option<PathBuf>,

    /// Verify on-disk kernel artifact existence and SHA-256 digests (pure CPU, no CUDA).
    #[arg(long)]
    pub check_artifacts: bool,

    /// Verify on-disk frozen baseline Parquet existence and SHA-256 digests (requires `--profile`).
    #[arg(long)]
    pub check_baselines: bool,
}

/// Arguments for `makos run`.
#[derive(Clone, Debug, Args)]
pub struct RunArgs {
    /// Plain text prompt (encoded via the model package tokenizer).
    #[arg(long)]
    pub prompt: Option<String>,

    /// Explicit comma-separated prompt token list (e.g. `1,2,3,4`).
    #[arg(long)]
    pub prompt_tokens: Option<String>,

    /// Path to JSON file containing an array of multi-turn prompts (`Vec<Vec<u32>>`).
    #[arg(long)]
    pub turns_json: Option<PathBuf>,

    /// Maximum tokens generated per turn.
    #[arg(long, default_value_t = 32)]
    pub max_tokens: usize,

    /// Sampling temperature (`0.0` = deterministic greedy).
    #[arg(long, default_value_t = 0.0)]
    pub temperature: f32,

    /// Deterministic sampling seed (used when `temperature > 0.0`).
    #[arg(long, default_value_t = 42)]
    pub seed: u64,

    /// Optional static profile TOML manifest selecting the active graph (mutually exclusive with `--graph`).
    #[arg(long)]
    pub profile: Option<PathBuf>,

    /// Optional serialized `StepGraph` JSON overriding the default reference graph.
    #[arg(long)]
    pub graph: Option<PathBuf>,

    /// Optional serialized `Candidate` JSON spliced onto the resolved base graph.
    #[arg(long)]
    pub candidate: Option<PathBuf>,

    /// Export the active verified `StepGraph` JSON to this path before running (or exit if no prompt).
    #[arg(long)]
    pub export_graph: Option<PathBuf>,

    /// Dump step-0 raw `f32` logits binary to this path (for external alignment checks).
    #[arg(long)]
    pub dump_logits: Option<PathBuf>,

    /// Dump requested call output/workspace tensors (`f32` `.bin` + `manifest.json`) to this directory.
    #[arg(long)]
    pub dump_call_tensors: Option<PathBuf>,

    /// Comma-separated call indices to dump when `--dump-call-tensors` is set.
    #[arg(long)]
    pub dump_calls: Option<String>,

    /// Enable `VeriCache` Host DRAM session with this many frames.
    #[arg(long)]
    pub vericache_dram_frames: Option<u32>,

    /// Optional Host DRAM frame override for `PER_SEQ_ARENA` (defaults to `--vericache-dram-frames`).
    #[arg(long)]
    pub vericache_per_seq_dram_frames: Option<u32>,

    /// Optional local NVMe directory for `VeriCache` cascade spill tier.
    #[arg(long)]
    pub vericache_nvme_dir: Option<PathBuf>,

    /// Number of NVMe frames when `--vericache-nvme-dir` is set.
    #[arg(long, default_value_t = 64)]
    pub vericache_nvme_frames: u32,

    /// Optional NVMe frame override for `PER_SEQ_ARENA` (defaults to `--vericache-nvme-frames`).
    #[arg(long)]
    pub vericache_per_seq_nvme_frames: Option<u32>,

    /// Tenant identifier for `VeriCache` object key isolation.
    #[arg(long, default_value = "cli-default")]
    pub vericache_tenant: String,

    /// Wipe GPU VMM pages and drop leases between turns to force `VeriCache` hydration.
    #[arg(long)]
    pub evict_gpu_between_turns: bool,
}

/// Arguments for `makos record`.
#[derive(Clone, Debug, Args)]
pub struct RecordArgs {
    /// Built-in pinned corpus tier (`smoke` = 16, `standard` = 96, or `custom`).
    #[arg(long, default_value = "smoke")]
    pub corpus: String,

    /// Optional extra JSONL corpus files appended to the base corpus.
    #[arg(long)]
    pub extra_corpus: Vec<PathBuf>,

    /// Destination path for the frozen Apache Parquet baseline file.
    #[arg(long)]
    pub out: Option<PathBuf>,

    /// Number of top logprobs recorded per generation step.
    #[arg(long, default_value_t = 20)]
    pub top_k: usize,

    /// Primary batch size during trajectory recording.
    #[arg(long, default_value_t = 4)]
    pub batch_size: usize,

    /// Alternate batch size for self-calibrated rounding-noise replay.
    #[arg(long, default_value_t = 1)]
    pub noise_batch_size: usize,

    /// Sampling temperature (`0.0` = deterministic greedy).
    #[arg(long, default_value_t = 0.0)]
    pub temperature: f32,

    /// Deterministic PRNG seed for non-zero temperature sampling.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,

    /// Optional cap overriding each corpus entry's `max_output_tokens`.
    #[arg(long)]
    pub max_tokens: Option<usize>,

    /// Optional `reference` profile TOML manifest (mutually exclusive with `--graph`).
    #[arg(long)]
    pub profile: Option<PathBuf>,

    /// Optional serialized `StepGraph` JSON overriding the default reference graph.
    #[arg(long)]
    pub graph: Option<PathBuf>,
}

/// Arguments for `makos test`.
#[derive(Clone, Debug, Args)]
pub struct TestArgs {
    /// Optional static profile TOML manifest supplying graph, frozen baseline, and gates.
    #[arg(long)]
    pub profile: Option<PathBuf>,

    /// Frozen baseline tier (`smoke` | `standard` | `custom`) selected from `--profile` (default `smoke`).
    #[arg(long)]
    pub tier: Option<String>,

    /// Path to frozen reference `e2e-logits` Parquet baseline (mutually exclusive with `--tier`).
    #[arg(long)]
    pub baseline: Option<PathBuf>,

    /// Optional pinned lowercase 64-hex SHA-256 of the baseline Parquet file.
    #[arg(long)]
    pub baseline_sha256: Option<String>,

    /// Optional serialized `StepGraph` JSON to evaluate instead of the default graph.
    #[arg(long)]
    pub graph: Option<PathBuf>,

    /// Optional serialized `Candidate` JSON spliced onto the resolved base graph.
    #[arg(long)]
    pub candidate: Option<PathBuf>,

    /// Batch size for candidate teacher-forcing replay.
    #[arg(long, default_value_t = 4)]
    pub batch_size: usize,

    /// Optional explicit KL budget (nats) for cross-precision trade-off gates.
    #[arg(long)]
    pub kl: Option<f64>,

    /// Enforce strict bit-identical `batch_invariant` gate (`bs=1` vs mixed vs reversed batch).
    #[arg(long)]
    pub batch_invariant: bool,
}

/// Arguments for `makos diff`.
#[derive(Clone, Debug, Args)]
pub struct DiffArgs {
    /// Optional static profile TOML manifest defining graph A (mutually exclusive with `--graph-a`).
    #[arg(long)]
    pub profile_a: Option<PathBuf>,

    /// Optional serialized reference `StepGraph` A JSON (defaults to model package reference graph).
    #[arg(long)]
    pub graph_a: Option<PathBuf>,

    /// Optional static profile TOML manifest defining graph B (mutually exclusive with `--graph-b` / `--candidate`).
    #[arg(long)]
    pub profile_b: Option<PathBuf>,

    /// Optional serialized candidate `StepGraph` B JSON.
    #[arg(long)]
    pub graph_b: Option<PathBuf>,

    /// Optional serialized `Candidate` JSON spliced onto graph A to form graph B.
    #[arg(long)]
    pub candidate: Option<PathBuf>,

    /// Frozen baseline tier (`smoke` | `standard` | `custom`) selected from `--profile-a` / `--profile-b`.
    #[arg(long)]
    pub tier: Option<String>,

    /// Step program name to diff (defaults to first `ProgramKind::Step` in graph A).
    #[arg(long)]
    pub program: Option<String>,

    /// Explicit comma-separated prompt tokens for the target step.
    #[arg(long)]
    pub prompt_tokens: Option<String>,

    /// Optional frozen baseline Parquet to pick a failing conversation from.
    #[arg(long)]
    pub baseline: Option<PathBuf>,

    /// Conversation `source` id inside `--baseline` (defaults to row 0).
    #[arg(long)]
    pub source: Option<String>,

    /// Generation step index inside the baseline row (`0` = prompt step, `k > 0` = step `k`).
    #[arg(long, default_value_t = 0)]
    pub step_index: usize,

    /// Absolute floating-point tolerance for span comparison.
    #[arg(long, default_value_t = 1e-4)]
    pub atol: f64,

    /// Relative floating-point tolerance for span comparison.
    #[arg(long, default_value_t = 1e-3)]
    pub rtol: f64,

    /// Optional directory where raw A vs B bytes of the first diverging resource are exported.
    #[arg(long)]
    pub export_dir: Option<PathBuf>,
}

/// Arguments for `makos workload`.
#[derive(Clone, Debug, Args)]
pub struct WorkloadArgs {
    /// Path to recorded `step_trace.parquet`.
    #[arg(long)]
    pub trace: PathBuf,

    /// Output path for synthesized `workload.toml`.
    #[arg(long)]
    pub out: PathBuf,

    /// Maximum tolerated relative total-time fidelity error (default `0.05` = 5%).
    #[arg(long, default_value_t = 0.05)]
    pub max_fidelity_error: f64,

    /// Allow exiting `PASS` even when observed trace fidelity exceeds `--max-fidelity-error`.
    #[arg(long)]
    pub allow_low_fidelity: bool,
}

/// Arguments for `makos recipe`.
#[derive(Clone, Debug, Args)]
pub struct RecipeArgs {
    /// Optional static profile TOML manifest selecting the base graph.
    #[arg(long)]
    pub profile: Option<PathBuf>,

    /// Optional serialized `StepGraph` JSON selecting the base graph.
    #[arg(long)]
    pub graph: Option<PathBuf>,

    /// Path to declarative `StepRecipe` TOML or JSON file.
    #[arg(long)]
    pub recipe: PathBuf,

    /// Optional path to write the compiled, verified `StepGraph` JSON.
    #[arg(long)]
    pub out: Option<PathBuf>,
}

/// Arguments for `makos sandbox`.
#[derive(Clone, Debug, Args)]
pub struct SandboxArgs {
    /// Optional static profile TOML manifest selecting the base graph.
    #[arg(long)]
    pub profile: Option<PathBuf>,

    /// Optional serialized `StepGraph` JSON selecting the base graph.
    #[arg(long)]
    pub graph: Option<PathBuf>,

    /// Serialized `Candidate` JSON to screen inside the isolated subprocess.
    #[arg(long)]
    pub candidate: PathBuf,

    /// Wall-clock kill timeout in seconds (catches infinite loops / GPU hangs).
    #[arg(long, default_value_t = 30)]
    pub timeout_secs: u64,

    /// CUDA device ordinal for sandbox execution.
    #[arg(long, default_value_t = 0)]
    pub device: i32,

    /// Extra artifact search roots for candidate `.cubin` blobs.
    #[arg(long)]
    pub artifact_root: Vec<PathBuf>,
}

/// Arguments for `makos bench`.
#[derive(Clone, Debug, Args)]
pub struct BenchArgs {
    /// Optional static profile TOML manifest selecting the base graph.
    #[arg(long)]
    pub profile: Option<PathBuf>,

    /// Optional serialized `StepGraph` JSON selecting the base graph.
    #[arg(long)]
    pub graph: Option<PathBuf>,

    /// Optional `workload.toml` (defaults to synthetic coverage across model bounds).
    #[arg(long)]
    pub workload: Option<PathBuf>,

    /// One or more serialized `Candidate` JSON files to screen, solve `when`, confirm, and guard.
    #[arg(long)]
    pub candidate: Vec<PathBuf>,

    /// Optional declarative `StepRecipe` TOML/JSON compiled and evaluated against the base graph.
    #[arg(long)]
    pub recipe: Option<PathBuf>,

    /// Number of timed samples per bucket (default `5`).
    #[arg(long, default_value_t = 5)]
    pub samples: usize,

    /// Number of unmeasured warmup steps per bucket (default `2`).
    #[arg(long, default_value_t = 2)]
    pub warmup: usize,

    /// Subprocess sandbox kill timeout per candidate in seconds (default `30`).
    #[arg(long, default_value_t = 30)]
    pub sandbox_timeout_secs: u64,

    /// Skip subprocess sandbox pre-screening (only for already-trusted candidates).
    #[arg(long)]
    pub skip_sandbox: bool,

    /// Maximum allowed elementwise `max_abs` diff from baseline logits before disqualification.
    #[arg(long, default_value_t = 1e-2)]
    pub correctness_max_abs: f32,

    /// Maximum allowed tail `guard` latency regression ratio (`1.10` = +10%).
    #[arg(long, default_value_t = 1.10)]
    pub guard_max_regression: f64,

    /// Optional shape variable name (`tokens` or `seqs`) for `when` interval solving.
    #[arg(long)]
    pub when_var: Option<String>,

    /// Export GPU-calibrated `BenchLatencyTable` JSON for policy trace replay simulation.
    #[arg(long)]
    pub export_table: Option<PathBuf>,

    /// Write the confirmed verified `StepGraph` JSON to this path.
    #[arg(long)]
    pub out_graph: Option<PathBuf>,

    /// Write the CUPTI bottleneck/bubble/fusion ROI `ProfileAnalysisReport` JSON to this path.
    #[arg(long)]
    pub out_profile_analysis: Option<PathBuf>,
}

/// Hidden worker arguments used internally by `makos sandbox-worker`.
#[derive(Clone, Debug, Args)]
pub struct SandboxWorkerArgs {
    #[arg(long)]
    pub graph: PathBuf,

    #[arg(long)]
    pub candidate: PathBuf,

    #[arg(long, default_value_t = 0)]
    pub device: i32,

    #[arg(long)]
    pub artifact_root: Vec<PathBuf>,
}

/// Parses CLI arguments from an explicit argv iterator without requiring model packages
/// to depend directly on `clap`.
///
/// On `--help` / `--version`, prints clap's output to stdout and returns `Err(0)`.
/// On invalid usage or flags, prints clap's diagnostic to stderr and returns `Err(2)`.
pub fn try_parse_cli_from<I, T>(args: I) -> Result<CliArgs, i32>
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString> + Clone,
{
    match CliArgs::try_parse_from(args) {
        Ok(parsed) => Ok(parsed),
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
pub fn try_parse_cli_env() -> Result<CliArgs, i32> {
    try_parse_cli_from(std::env::args_os())
}

/// Returns `true` for subcommands that do not require loading model safetensors weights
/// (`verify`, `workload`, `recipe`, `sandbox`, `sandbox-worker`).
#[must_use]
pub const fn is_weightless_command(cmd: &CliCommand) -> bool {
    matches!(
        cmd,
        CliCommand::Verify(_)
            | CliCommand::Workload(_)
            | CliCommand::Recipe(_)
            | CliCommand::Sandbox(_)
            | CliCommand::SandboxWorker(_)
    )
}

/// Executes any weightless subcommand (`verify`, `workload`, `recipe`, `sandbox`, or hidden
/// `sandbox-worker`) without opening or materializing model safetensors weights.
pub fn run_weightless_with_package(
    package: &dyn ModelPackage,
    default_graph_name: &str,
    artifact_roots: &[PathBuf],
    args: &CliArgs,
) -> i32 {
    if let CliCommand::SandboxWorker(ref worker_args) = args.command {
        return exec_sandbox_worker(package, worker_args);
    }

    let start = Instant::now();
    let cmd_name = command_name(&args.command);
    let report = match &args.command {
        CliCommand::Verify(verify_args) => exec_verify(
            package,
            default_graph_name,
            artifact_roots,
            verify_args,
            start,
        ),
        CliCommand::Workload(wl_args) => exec_workload(wl_args, start),
        CliCommand::Recipe(rec_args) => exec_recipe(package, default_graph_name, rec_args, start),
        CliCommand::Sandbox(sb_args) => {
            exec_sandbox(package, default_graph_name, artifact_roots, sb_args, start)
        }
        other => Err(VerifyError::caller_api(
            "run_weightless_with_package",
            "weightless subcommand (verify/workload/recipe/sandbox/sandbox-worker)",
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

/// Executes `CliCommand::Verify` purely on CPU (zero GPU, zero tokenizer, zero safetensors weights),
/// emits the formatted report to `stdout` (plus optional `--report-out`), and returns exit code
/// `0` (`PASS`), `1` (`FAIL`), or `2` (`INCONCLUSIVE`).
pub fn run_verify_with_package(
    package: &dyn ModelPackage,
    default_graph_name: &str,
    artifact_roots: &[PathBuf],
    args: &CliArgs,
) -> i32 {
    run_weightless_with_package(package, default_graph_name, artifact_roots, args)
}

/// Parses OS command-line arguments and executes the selected subcommand against `bundle`
/// and `tokenizer`, printing the unified report to `stdout` and returning the contract exit code
/// (`0`/`1`/`2`).
pub fn run_cli_with_bundle(bundle: &ModelRuntimeBundle, tokenizer: &dyn ModelTokenizer) -> i32 {
    let args = match try_parse_cli_env() {
        Ok(a) => a,
        Err(code) => return code,
    };
    run_cli_args(bundle, tokenizer, &args)
}

/// Executes pre-parsed [`CliArgs`] against `bundle` and `tokenizer`, emits the formatted report
/// to `stdout` (plus optional `--report-out`), and returns exit code `0` (`PASS`), `1` (`FAIL`),
/// or `2` (`INCONCLUSIVE`).
pub fn run_cli_args(
    bundle: &ModelRuntimeBundle,
    tokenizer: &dyn ModelTokenizer,
    args: &CliArgs,
) -> i32 {
    if is_weightless_command(&args.command) {
        return run_weightless_with_package(
            bundle.package.as_ref(),
            &bundle.default_graph_name,
            &bundle.artifact_roots,
            args,
        );
    }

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
        CliCommand::Run(_) => "run",
        CliCommand::Record(_) => "record",
        CliCommand::Test(_) => "test",
        CliCommand::Diff(_) => "diff",
        CliCommand::Workload(_) => "workload",
        CliCommand::Recipe(_) => "recipe",
        CliCommand::Sandbox(_) => "sandbox",
        CliCommand::Bench(_) => "bench",
        CliCommand::SandboxWorker(_) => "sandbox-worker",
    }
}

fn inconclusive_report(cmd_name: &str, err: VerifyError, elapsed_ms: u64) -> CommandReport {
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
) -> Result<CommandReport, VerifyError> {
    match &args.command {
        CliCommand::Verify(verify_args) => exec_verify(
            bundle.package.as_ref(),
            &bundle.default_graph_name,
            &bundle.artifact_roots,
            verify_args,
            start,
        ),
        CliCommand::Run(run_args) => exec_run(bundle, tokenizer, run_args, args.eager, start),
        CliCommand::Record(rec_args) => exec_record(bundle, tokenizer, rec_args, args.eager, start),
        CliCommand::Test(test_args) => exec_test(bundle, test_args, args.eager, start),
        CliCommand::Diff(diff_args) => exec_diff(bundle, diff_args, start),
        CliCommand::Bench(bench_args) => exec_bench(bundle, bench_args, args.eager, start),
        CliCommand::Workload(wl_args) => exec_workload(wl_args, start),
        CliCommand::Recipe(rec_args) => exec_recipe(
            bundle.package.as_ref(),
            &bundle.default_graph_name,
            rec_args,
            start,
        ),
        CliCommand::Sandbox(sb_args) => exec_sandbox(
            bundle.package.as_ref(),
            &bundle.default_graph_name,
            &bundle.artifact_roots,
            sb_args,
            start,
        ),
        CliCommand::SandboxWorker(_) => Err(VerifyError::caller_api(
            "sandbox-worker",
            "weightless dispatch",
            "execute_command",
            "sandbox-worker should be dispatched via run_weightless_with_package",
        )),
    }
}
