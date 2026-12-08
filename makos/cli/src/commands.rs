//! Frontend-free CLI subcommands (`verify`, `run`, `record`, `test`, `diff`) implementing the
//! unified machine-friendly output contract (`stderr` progress, `stdout` facts + final
//! `PASS` / `FAIL` / `INCONCLUSIVE` verdict token and `--json` / `--report-out` support).

mod diff;
mod record;
mod resolve;
mod run;
mod test;
#[cfg(test)]
mod tests;
mod verify;

use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use clap::{Args, Parser, Subcommand};
use makos_contract::ModelPackage;
use makos_runtime::ModelRuntimeBundle;
use makos_verify::{CommandReport, FactLine, Verdict, VerifyError};

use crate::ModelTokenizer;

use diff::exec_diff;
use record::exec_record;
use run::exec_run;
use test::exec_test;
use verify::exec_verify;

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
    /// Verify a static profile/graph, driver role projection, state specs, and optional assets on CPU.
    Verify(VerifyArgs),
    /// Run single-turn or multi-turn generation, optional tensor dumps, or VeriCache DRAM/NVMe turns.
    Run(RunArgs),
    /// Record a frozen `e2e-logits` Parquet baseline with self-calibrated batch-size noise.
    Record(RecordArgs),
    /// Verify a candidate profile/graph against a frozen `e2e-logits` Parquet baseline.
    Test(TestArgs),
    /// Localize the first diverging call between two StepGraphs via 64B write-set Span replay.
    Diff(DiffArgs),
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

    /// Optional local NVMe directory for `VeriCache` cascade spill tier.
    #[arg(long)]
    pub vericache_nvme_dir: Option<PathBuf>,

    /// Number of NVMe frames when `--vericache-nvme-dir` is set.
    #[arg(long, default_value_t = 64)]
    pub vericache_nvme_frames: u32,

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

/// Executes `CliCommand::Verify` purely on CPU (zero GPU, zero tokenizer, zero safetensors weights),
/// emits the formatted report to `stdout` (plus optional `--report-out`), and returns exit code
/// `0` (`PASS`), `1` (`FAIL`), or `2` (`INCONCLUSIVE`).
pub fn run_verify_with_package(
    package: &dyn ModelPackage,
    default_graph_name: &str,
    artifact_roots: &[PathBuf],
    args: &CliArgs,
) -> i32 {
    let start = Instant::now();
    let report = match &args.command {
        CliCommand::Verify(verify_args) => {
            match exec_verify(
                package,
                default_graph_name,
                artifact_roots,
                verify_args,
                start,
            ) {
                Ok(rep) => rep,
                Err(err) => inconclusive_report("verify", err, start.elapsed().as_millis() as u64),
            }
        }
        other => inconclusive_report(
            command_name(other),
            VerifyError::caller_api(
                "run_verify_with_package",
                "CliCommand::Verify",
                command_name(other),
                "run_verify_with_package only executes the `verify` subcommand",
            ),
            start.elapsed().as_millis() as u64,
        ),
    };
    emit_report(args, &report)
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
    if matches!(args.command, CliCommand::Verify(_)) {
        return run_verify_with_package(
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
    }
}
