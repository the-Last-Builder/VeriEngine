//! Frontend-free CLI subcommands (`verify`, `run`, `record`, `test`, `diff`) implementing the
//! unified machine-friendly output contract (`stderr` progress, `stdout` facts + final
//! `PASS` / `FAIL` / `INCONCLUSIVE` verdict token and `--json` / `--report-out` support).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Args, Parser, Subcommand};
use makos_contract::{ModelPackage, ProjectedDriver};
use makos_cuda::load_verified_artifact_bytes;
use makos_pool::{PoolConfig, StateSpec, recommended_frame_size};
use makos_step::{
    BaselineTier, Candidate, Diagnostic, ErrorCategory, ProfileKind, ProgramKind,
    ResolvedGraphSource, ResolvedProfile, StateKind, StepGraph, VerifiedStepGraph, resolve_profile,
    sha256_hex, splice_and_verify, verify,
};
use makos_verify::{
    BatchInvariantConfig, CommandReport, CorpusTier, E2eEvalConfig, FactLine, RecordConfig,
    RecordSampling, SpanDiffConfig, Verdict, VerifyError, evaluate_batch_invariant,
    evaluate_e2e_logits, load_corpus_with_extra, read_baseline_parquet, record_baseline,
    run_span_diff, write_baseline_parquet,
};

use crate::ModelRuntimeBundle;
use crate::driver::{GpuModelSide, VeriCacheRunConfig};
use crate::span_driver::GpuSpanDiffSide;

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

/// Parses OS command-line arguments and executes the selected subcommand against `bundle`,
/// printing the unified report to `stdout` and returning the contract exit code (`0`/`1`/`2`).
pub fn run_cli_with_bundle(bundle: &ModelRuntimeBundle) -> i32 {
    let args = match try_parse_cli_env() {
        Ok(a) => a,
        Err(code) => return code,
    };
    run_cli_args(bundle, &args)
}

/// Executes pre-parsed [`CliArgs`] against `bundle`, emits the formatted report to `stdout`
/// (plus optional `--report-out`), and returns exit code `0` (`PASS`), `1` (`FAIL`), or `2` (`INCONCLUSIVE`).
pub fn run_cli_args(bundle: &ModelRuntimeBundle, args: &CliArgs) -> i32 {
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

    let report = match execute_command(bundle, args, start) {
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
        CliCommand::Run(run_args) => exec_run(bundle, run_args, args.eager, start),
        CliCommand::Record(rec_args) => exec_record(bundle, rec_args, args.eager, start),
        CliCommand::Test(test_args) => exec_test(bundle, test_args, args.eager, start),
        CliCommand::Diff(diff_args) => exec_diff(bundle, diff_args, start),
    }
}

fn exec_verify(
    package: &dyn ModelPackage,
    default_graph_name: &str,
    artifact_roots: &[PathBuf],
    args: &VerifyArgs,
    start: Instant,
) -> Result<CommandReport, VerifyError> {
    if args.profile.is_some() && args.graph.is_some() {
        return Err(VerifyError::caller_api(
            "verify",
            "at most one of --profile or --graph",
            "both provided",
            "cannot combine --profile and --graph simultaneously",
        ));
    }
    if args.check_baselines && args.profile.is_none() {
        return Err(VerifyError::caller_api(
            "verify.check_baselines",
            "--profile <path.toml>",
            "missing --profile",
            "--check-baselines requires --profile",
        ));
    }

    let mut facts: Vec<FactLine> = Vec::new();
    let mut diagnostics: Vec<Diagnostic> = Vec::new();

    let mut graphs = package.build_reference_graphs();
    let Some(default_graph) = graphs.remove(default_graph_name) else {
        diagnostics.push(Diagnostic::verify(
            format!("graphs.{default_graph_name}"),
            "declared reference graph",
            default_graph_name,
            "default reference graph missing from ModelPackage::build_reference_graphs()",
        ));
        return Ok(finalize_verify_report(
            facts,
            diagnostics,
            None,
            None,
            args,
            start,
        ));
    };

    // 1. Resolve base graph (via --profile, --graph, or default package graph).
    let step1_t0 = Instant::now();
    let mut resolved_profile: Option<ResolvedProfile> = None;
    let mut base_verified: Option<VerifiedStepGraph> = None;
    let mut source_label = "package_default";

    if let Some(ref profile_path) = args.profile {
        match resolve_profile(profile_path, package.package_id(), &default_graph) {
            Ok(prof) => {
                let profile_ms = step1_t0.elapsed().as_millis() as u64;
                source_label = match prof.graph_source {
                    ResolvedGraphSource::PackageDefault => "package_default",
                    ResolvedGraphSource::File(_) => "file",
                };
                facts.push(
                    FactLine::new("profile", Some(profile_ms))
                        .field("name", &prof.name)
                        .field("kind", prof.kind)
                        .field("package", &prof.package)
                        .field("target_sm", &prof.target_sm)
                        .field("inherits", prof.inheritance_chain.len()),
                );
                base_verified = Some(prof.verified_graph.clone());
                resolved_profile = Some(prof);
            }
            Err(errs) => {
                if let Some(caller_diag) = errs
                    .diagnostics
                    .iter()
                    .find(|d| d.category == ErrorCategory::CallerApi)
                {
                    return Err(diag_to_verify_error(caller_diag));
                }
                diagnostics.extend(errs.diagnostics);
            }
        }
    } else if let Some(ref graph_path) = args.graph {
        source_label = "file";
        let raw = fs::read_to_string(graph_path).map_err(|err| {
            VerifyError::caller_api(
                graph_path.display().to_string(),
                "readable StepGraph JSON file",
                err.to_string(),
                "failed to read StepGraph file",
            )
        })?;
        match serde_json::from_str::<StepGraph>(&raw) {
            Ok(graph) => match verify(graph) {
                Ok(v) => base_verified = Some(v),
                Err(errs) => diagnostics.extend(errs.diagnostics),
            },
            Err(err) => diagnostics.push(Diagnostic::verify(
                graph_path.display().to_string(),
                "valid StepGraph JSON",
                err.to_string(),
                "failed to deserialize StepGraph JSON",
            )),
        }
    } else {
        match verify(default_graph) {
            Ok(v) => base_verified = Some(v),
            Err(errs) => diagnostics.extend(errs.diagnostics),
        }
    }

    // 2. Optional candidate splicing (and SM re-verification when stacked on --profile).
    let active_verified = match (&args.candidate, base_verified) {
        (Some(cand_path), Some(base)) => {
            let raw = fs::read_to_string(cand_path).map_err(|err| {
                VerifyError::caller_api(
                    cand_path.display().to_string(),
                    "readable Candidate JSON file",
                    err.to_string(),
                    "failed to read Candidate JSON file",
                )
            })?;
            match serde_json::from_str::<Candidate>(&raw) {
                Ok(cand) => {
                    let spliced_res = if let Some(ref prof) = resolved_profile {
                        prof.splice_candidate(&cand)
                    } else {
                        splice_and_verify(base.graph(), &cand)
                    };
                    match spliced_res {
                        Ok(v) => Some(v),
                        Err(errs) => {
                            diagnostics.extend(errs.diagnostics);
                            None
                        }
                    }
                }
                Err(err) => {
                    diagnostics.push(Diagnostic::verify(
                        cand_path.display().to_string(),
                        "valid Candidate JSON",
                        err.to_string(),
                        "failed to deserialize Candidate JSON",
                    ));
                    None
                }
            }
        }
        (_, base_verified) => base_verified,
    };

    let graph_ms = step1_t0.elapsed().as_millis() as u64;
    let mut step_calls_total: Option<usize> = None;

    if let Some(ref verified) = active_verified {
        let step_calls = count_step_calls(verified.graph());
        step_calls_total = Some(step_calls);
        let mut graph_fact = FactLine::new("graph", Some(graph_ms))
            .field("source", source_label)
            .field("programs", verified.graph().programs.len())
            .field("calls", step_calls)
            .field("modules", verified.graph().modules.len())
            .field("digest", verified.digest_hex());
        if args.candidate.is_some() {
            graph_fact = graph_fact.field("candidate", true);
        }
        facts.push(graph_fact);

        // 3. ProjectedDriver semantic role projection.
        let proj_t0 = Instant::now();
        let caps = package.capabilities();
        match ProjectedDriver::from_verified(
            verified,
            caps.max_context_tokens,
            caps.tool_parser_hint,
        ) {
            Ok(projected) => {
                facts.push(
                    FactLine::new("projection", Some(proj_t0.elapsed().as_millis() as u64))
                        .field("inputs", projected.inputs.len())
                        .field("outputs", projected.outputs.len())
                        .field("states", projected.states.len())
                        .field("step_programs", projected.step_programs.len()),
                );
            }
            Err(proj_errs) => {
                for err in proj_errs.errors {
                    diagnostics.push(Diagnostic::verify(
                        "ProjectedDriver",
                        "valid driver role projection",
                        err.to_string(),
                        "StepGraph failed driver role projection",
                    ));
                }
            }
        }

        // 4. Exact StateSpec <-> graph.states agreement + PoolConfig + recommended_frame_size.
        let pool_t0 = Instant::now();
        let specs = package.state_specs();
        diagnostics.extend(validate_state_specs_match_graph(&specs, verified.graph()));

        let has_paged = specs.iter().any(|s| matches!(s, StateSpec::Paged { .. }));
        let has_per_seq = specs.iter().any(|s| matches!(s, StateSpec::PerSeq { .. }));
        if has_paged || has_per_seq {
            let probe_pages = u32::from(has_paged);
            let probe_slots = if has_per_seq { 2 } else { 0 };
            if let Err(err) = PoolConfig::from_specs(&specs, probe_pages, probe_slots) {
                diagnostics.push(Diagnostic::verify(
                    "state_pool",
                    "valid pure-CPU PoolConfig",
                    err.to_string(),
                    "ModelPackage::state_specs() failed PoolConfig validation",
                ));
            }
        }
        let frame_bytes = if specs.is_empty() {
            0usize
        } else {
            match recommended_frame_size(&specs) {
                Ok(bytes) => bytes,
                Err(err) => {
                    diagnostics.push(Diagnostic::verify(
                        "state_pool.frame_size",
                        "valid 4096-byte aligned frame size",
                        err.to_string(),
                        "ModelPackage::state_specs() failed recommended_frame_size validation",
                    ));
                    0
                }
            }
        };
        facts.push(
            FactLine::new("state_pool", Some(pool_t0.elapsed().as_millis() as u64))
                .field("paged_frame_bytes", frame_bytes)
                .field("specs", specs.len()),
        );

        // 5. Optional pure-CPU KernelArtifact existence + SHA-256 check.
        let art_t0 = Instant::now();
        let module_count = verified.graph().modules.len();
        if args.check_artifacts {
            let mut art_failed = 0usize;
            for (mod_name, decl) in &verified.graph().modules {
                if let Err(cuda_err) = load_verified_artifact_bytes(mod_name, decl, artifact_roots)
                {
                    art_failed += 1;
                    diagnostics.push(Diagnostic::new(
                        cuda_err.category,
                        cuda_err.subject,
                        cuda_err.expected,
                        cuda_err.actual,
                        cuda_err.message,
                    ));
                }
            }
            let mut fact = FactLine::new("artifacts", Some(art_t0.elapsed().as_millis() as u64))
                .field("checked", true)
                .field("modules", module_count);
            if art_failed > 0 {
                fact = fact.field("failed", art_failed);
            }
            facts.push(fact);
        } else {
            facts.push(
                FactLine::new("artifacts", Some(0))
                    .field("checked", false)
                    .field("modules", module_count),
            );
        }

        // 6. Optional pure-CPU frozen baseline Parquet existence + SHA-256 check.
        let bl_t0 = Instant::now();
        let tier_count = resolved_profile.as_ref().map_or(0, |p| p.baselines.len());
        if args.check_baselines {
            let mut bl_failed = 0usize;
            if let Some(ref prof) = resolved_profile {
                for (tier, baseline) in &prof.baselines {
                    match fs::read(&baseline.path) {
                        Ok(bytes) => {
                            let actual = sha256_hex(&bytes);
                            if actual != baseline.sha256 {
                                bl_failed += 1;
                                diagnostics.push(Diagnostic::verify(
                                    format!("baselines.{tier}.sha256"),
                                    &baseline.sha256,
                                    actual,
                                    format!(
                                        "frozen baseline Parquet SHA-256 mismatch at `{}`",
                                        baseline.path.display()
                                    ),
                                ));
                            }
                        }
                        Err(err) => {
                            bl_failed += 1;
                            diagnostics.push(Diagnostic::verify(
                                format!("baselines.{tier}"),
                                format!(
                                    "readable baseline Parquet at `{}`",
                                    baseline.path.display()
                                ),
                                err.to_string(),
                                "frozen baseline Parquet file not found or unreadable",
                            ));
                        }
                    }
                }
            }
            let mut fact = FactLine::new("baselines", Some(bl_t0.elapsed().as_millis() as u64))
                .field("checked", true)
                .field("tiers", tier_count);
            if bl_failed > 0 {
                fact = fact.field("failed", bl_failed);
            }
            facts.push(fact);
        } else {
            facts.push(
                FactLine::new("baselines", Some(0))
                    .field("checked", false)
                    .field("tiers", tier_count),
            );
        }
    }

    Ok(finalize_verify_report(
        facts,
        diagnostics,
        resolved_profile.as_ref(),
        step_calls_total,
        args,
        start,
    ))
}

fn finalize_verify_report(
    mut facts: Vec<FactLine>,
    diagnostics: Vec<Diagnostic>,
    resolved_profile: Option<&ResolvedProfile>,
    step_calls: Option<usize>,
    args: &VerifyArgs,
    start: Instant,
) -> CommandReport {
    let total_ms = start.elapsed().as_millis() as u64;
    if diagnostics.is_empty() {
        let calls = step_calls.unwrap_or(0);
        let summary = match resolved_profile {
            Some(prof) => format!(
                "verified profile `{}` ({}, {} calls, 0 errors)",
                prof.name, prof.target_sm, calls
            ),
            None => format!("verified StepGraph ({calls} calls, 0 errors)"),
        };
        CommandReport {
            command: "verify".to_owned(),
            verdict: Verdict::Pass,
            summary,
            facts,
            total_duration_ms: Some(total_ms),
            details: serde_json::json!({
                "profile": resolved_profile.map(|p| serde_json::json!({
                    "name": p.name,
                    "kind": p.kind.as_str(),
                    "package": p.package,
                    "target_sm": p.target_sm,
                    "inherits": p.inheritance_chain.len(),
                    "graph_digest": p.graph_digest,
                    "batch_invariant": p.batch_invariant,
                    "kl_budget": p.kl_budget,
                    "baselines": p.baselines.len(),
                })),
                "check_artifacts": args.check_artifacts,
                "check_baselines": args.check_baselines,
                "errors": 0,
            }),
        }
    } else {
        for diag in &diagnostics {
            facts.push(
                FactLine::new("error", None)
                    .field("category", diag.category)
                    .field("subject", &diag.subject)
                    .field("expected", &diag.expected)
                    .field("actual", &diag.actual),
            );
        }
        let first_summary = diagnostics
            .first()
            .map(|d| format!("[{}] {}", d.category, d.subject))
            .unwrap_or_else(|| "unknown error".to_owned());
        let summary = format!(
            "verification failed with {} error(s) (first: {})",
            diagnostics.len(),
            first_summary
        );
        let details = serde_json::json!({
            "check_artifacts": args.check_artifacts,
            "check_baselines": args.check_baselines,
            "errors": diagnostics.len(),
            "diagnostics": diagnostics,
        });
        CommandReport {
            command: "verify".to_owned(),
            verdict: Verdict::Fail,
            summary,
            facts,
            total_duration_ms: Some(total_ms),
            details,
        }
    }
}

fn count_step_calls(graph: &StepGraph) -> usize {
    graph
        .programs
        .values()
        .filter(|prog| matches!(prog.kind, ProgramKind::Step { .. }))
        .map(|prog| prog.calls.len())
        .sum()
}

fn validate_state_specs_match_graph(specs: &[StateSpec], graph: &StepGraph) -> Vec<Diagnostic> {
    let mut diags = Vec::new();
    let mut spec_map: BTreeMap<&str, StateKind> = BTreeMap::new();

    for spec in specs {
        let kind = match spec {
            StateSpec::Paged {
                bytes_per_token,
                tokens_per_page,
                ..
            } => StateKind::Paged {
                bytes_per_token: *bytes_per_token,
                tokens_per_page: *tokens_per_page,
            },
            StateSpec::PerSeq { bytes_per_seq, .. } => StateKind::PerSeq {
                bytes_per_seq: *bytes_per_seq,
            },
            StateSpec::Fixed { bytes, .. } => StateKind::Fixed { bytes: *bytes },
        };
        if spec_map.insert(spec.name(), kind).is_some() {
            diags.push(Diagnostic::verify(
                format!("state_specs.{}", spec.name()),
                "unique state name in ModelPackage::state_specs()",
                spec.name(),
                "duplicate state name returned by ModelPackage::state_specs()",
            ));
        }
    }

    for (name, expected_kind) in &spec_map {
        match graph.states.get(*name) {
            None => diags.push(Diagnostic::verify(
                format!("states.{name}"),
                format!(
                    "declared graph state matching ModelPackage::state_specs() ({expected_kind:?})"
                ),
                "missing",
                "StepGraph is missing a persistent state declared by ModelPackage::state_specs()",
            )),
            Some(decl) if &decl.kind != expected_kind => diags.push(Diagnostic::verify(
                format!("states.{name}"),
                format!("{expected_kind:?}"),
                format!("{:?}", decl.kind),
                "StepGraph state layout does not match ModelPackage::state_specs()",
            )),
            Some(_) => {}
        }
    }

    for (name, decl) in &graph.states {
        if !spec_map.contains_key(name.as_str()) {
            diags.push(Diagnostic::verify(
                format!("states.{name}"),
                "state declared in ModelPackage::state_specs()",
                format!("{:?}", decl.kind),
                "StepGraph declares an unexpected persistent state absent from ModelPackage::state_specs()",
            ));
        }
    }

    diags
}

fn exec_run(
    bundle: &ModelRuntimeBundle,
    args: &RunArgs,
    eager: bool,
    start: Instant,
) -> Result<CommandReport, VerifyError> {
    let (verified, resolved_profile) = resolve_command_graph(
        bundle.package.as_ref(),
        &bundle.default_graph_name,
        args.profile.as_deref(),
        args.graph.as_deref(),
        args.candidate.as_deref(),
    )?;

    if let Some(ref export_path) = args.export_graph {
        let graph_digest = verified.digest_hex();
        let json = serde_json::to_string_pretty(verified.graph()).map_err(|err| {
            VerifyError::verify(
                "export_graph",
                "serializable StepGraph",
                err.to_string(),
                "failed to serialize StepGraph",
            )
        })?;
        if let Some(parent) = export_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|err| {
                VerifyError::caller_api(
                    parent.display().to_string(),
                    "creatable directory",
                    err.to_string(),
                    "failed to create export_graph parent dir",
                )
            })?;
        }
        fs::write(export_path, json).map_err(|err| {
            VerifyError::caller_api(
                export_path.display().to_string(),
                "writable path",
                err.to_string(),
                "failed to write exported StepGraph JSON",
            )
        })?;
        if args.prompt.is_none() && args.prompt_tokens.is_none() && args.turns_json.is_none() {
            let ms = start.elapsed().as_millis() as u64;
            let mut facts = Vec::new();
            if let Some(ref prof) = resolved_profile {
                facts.push(profile_fact_line(prof));
            }
            facts.push(
                FactLine::new("export_graph", Some(ms))
                    .field("path", export_path.display())
                    .field("programs", verified.graph().programs.len())
                    .field("graph_digest", &graph_digest),
            );
            return Ok(CommandReport {
                command: "run".to_owned(),
                verdict: Verdict::Pass,
                summary: format!("exported verified StepGraph to {}", export_path.display()),
                facts,
                total_duration_ms: Some(ms),
                details: serde_json::json!({
                    "export_graph": export_path,
                    "graph_digest": graph_digest,
                }),
            });
        }
    }

    eprintln!("[makos] loading model engine (eager={eager})...");
    let load_t0 = Instant::now();
    let mut side = GpuModelSide::load(bundle, Some(verified), eager)?;
    let load_ms = load_t0.elapsed().as_millis() as u64;

    let sampling = RecordSampling {
        temperature: args.temperature,
        seed: args.seed,
        record_batch_size: 1,
        noise_batch_size: 1,
    };

    // Multi-turn VeriCache mode when `--vericache-dram-frames` is specified.
    if let Some(dram_frames) = args.vericache_dram_frames {
        let turns = resolve_turns_input(bundle, args)?;
        let vc_cfg = VeriCacheRunConfig {
            dram_frames,
            nvme_dir: args.vericache_nvme_dir.clone(),
            nvme_frames: args.vericache_nvme_frames,
            tenant_id: args.vericache_tenant.clone(),
            evict_gpu_between_turns: args.evict_gpu_between_turns,
        };
        let run_t0 = Instant::now();
        let vc_rep =
            side.run_multi_turn_with_vericache(&turns, args.max_tokens, &sampling, &vc_cfg)?;
        let run_ms = run_t0.elapsed().as_millis() as u64;
        let total_ms = start.elapsed().as_millis() as u64;

        let mut facts = Vec::new();
        if let Some(ref prof) = resolved_profile {
            facts.push(profile_fact_line(prof));
        }
        facts.push(FactLine::new("load", Some(load_ms)).field("eager", eager));
        facts.push(
            FactLine::new("vericache", Some(run_ms))
                .field("frame_bytes", vc_rep.frame_size_bytes)
                .field("dram_frames", vc_rep.dram_frames)
                .field("nvme_frames", vc_rep.nvme_frames)
                .field("dram_hits", vc_rep.total_dram_hits)
                .field("nvme_hits", vc_rep.total_nvme_hits)
                .field("published", vc_rep.total_published_chunks),
        );
        for t in &vc_rep.turns {
            facts.push(
                FactLine::new("turn", None)
                    .field("idx", t.turn_index)
                    .field("prompt_len", t.prompt_len)
                    .field("hydrated_tokens", t.hydrated_tokens)
                    .field("dram_hits", t.dram_hit_pages)
                    .field("nvme_hits", t.nvme_hit_pages)
                    .field("output_len", t.output_tokens.len()),
            );
        }

        let details = serde_json::to_value(&vc_rep).unwrap_or(serde_json::Value::Null);
        return Ok(CommandReport {
            command: "run".to_owned(),
            verdict: Verdict::Pass,
            summary: format!(
                "completed {} turns (dram_hits={}, nvme_hits={})",
                vc_rep.turns.len(),
                vc_rep.total_dram_hits,
                vc_rep.total_nvme_hits
            ),
            facts,
            total_duration_ms: Some(total_ms),
            details,
        });
    }

    let prompt_toks = resolve_single_prompt(bundle, args)?;
    let run_t0 = Instant::now();
    let mut dumped_calls = Vec::new();
    let mut dumped_logits = None;

    if let Some(ref dump_dir) = args.dump_call_tensors {
        let call_indices = parse_usize_csv(args.dump_calls.as_deref().unwrap_or(""))?;
        let (logits, dumps) =
            side.dump_prompt_call_tensors(&prompt_toks, dump_dir, &call_indices)?;
        dumped_calls = dumps;
        dumped_logits = Some(logits);
    }

    let turn_out = side.run_single_turn(&prompt_toks, args.max_tokens, &sampling)?;
    let run_ms = run_t0.elapsed().as_millis() as u64;

    if let Some(ref logits_path) = args.dump_logits {
        let logits_ref = dumped_logits
            .as_deref()
            .unwrap_or(turn_out.first_step_logits.as_slice());
        write_f32_bin(logits_path, logits_ref)?;
    }

    let decoded_text = bundle.tokenizer.decode_tokens(&turn_out.output_tokens)?;
    let total_ms = start.elapsed().as_millis() as u64;

    let mut facts = Vec::new();
    if let Some(ref prof) = resolved_profile {
        facts.push(profile_fact_line(prof));
    }
    facts.push(FactLine::new("load", Some(load_ms)).field("eager", eager));
    facts.push(
        FactLine::new("generate", Some(run_ms))
            .field("prompt_len", turn_out.prompt_len)
            .field("output_len", turn_out.output_tokens.len())
            .field(
                "top1",
                turn_out.first_step_top5_ids.first().copied().unwrap_or(0),
            ),
    );
    if !dumped_calls.is_empty() {
        facts.push(FactLine::new("call_dumps", None).field("count", dumped_calls.len()));
    }

    Ok(CommandReport {
        command: "run".to_owned(),
        verdict: Verdict::Pass,
        summary: format!(
            "generated {} tokens from {} prompt tokens",
            turn_out.output_tokens.len(),
            turn_out.prompt_len
        ),
        facts,
        total_duration_ms: Some(total_ms),
        details: serde_json::json!({
            "prompt": prompt_toks,
            "output_tokens": turn_out.output_tokens,
            "output_text": decoded_text,
            "first_step_top5_ids": turn_out.first_step_top5_ids,
            "first_step_top5_logprobs": turn_out.first_step_top5_logprobs,
            "dumped_calls": dumped_calls,
        }),
    })
}

struct ResolvedRecordPlan {
    tier: CorpusTier,
    verified: VerifiedStepGraph,
    profile: Option<ResolvedProfile>,
    out_path: PathBuf,
}

fn resolve_record_plan(
    package: &dyn ModelPackage,
    default_graph_name: &str,
    args: &RecordArgs,
) -> Result<ResolvedRecordPlan, VerifyError> {
    let tier = CorpusTier::parse(&args.corpus)?;
    let (verified, profile) = resolve_command_graph(
        package,
        default_graph_name,
        args.profile.as_deref(),
        args.graph.as_deref(),
        None,
    )?;

    if let Some(ref prof) = profile {
        if prof.kind != ProfileKind::Reference {
            return Err(VerifyError::verify(
                "record.profile",
                "profile with kind = \"reference\"",
                prof.kind.as_str(),
                "baselines may only be recorded from a `reference` profile",
            ));
        }
        let baseline_tier = corpus_tier_to_baseline_tier(tier);
        if let Some(existing) = prof.baselines.get(&baseline_tier) {
            return Err(VerifyError::caller_api(
                format!("record.baselines.{baseline_tier}"),
                "unfrozen baseline tier absent from reference profile",
                format!(
                    "already frozen at `{}` (sha256 {})",
                    existing.path.display(),
                    &existing.sha256[..16]
                ),
                "refusing to overwrite a frozen baseline tier already locked in the reference profile",
            ));
        }
    }

    let out_path = args.out.clone().ok_or_else(|| {
        VerifyError::caller_api(
            "record.out",
            "--out <path.parquet>",
            "missing",
            "record requires --out to specify the destination Parquet path",
        )
    })?;

    Ok(ResolvedRecordPlan {
        tier,
        verified,
        profile,
        out_path,
    })
}

fn exec_record(
    bundle: &ModelRuntimeBundle,
    args: &RecordArgs,
    eager: bool,
    start: Instant,
) -> Result<CommandReport, VerifyError> {
    let plan = resolve_record_plan(bundle.package.as_ref(), &bundle.default_graph_name, args)?;
    let extra_refs: Vec<&Path> = args.extra_corpus.iter().map(PathBuf::as_path).collect();
    let base_tier = if plan.tier == CorpusTier::Custom {
        None
    } else {
        Some(plan.tier)
    };
    let corpus = load_corpus_with_extra(base_tier, &extra_refs)?;

    let mut prompts = Vec::with_capacity(corpus.entries.len());
    for entry in &corpus.entries {
        prompts.push(bundle.tokenizer.encode_conversation(&entry.messages)?);
    }

    eprintln!(
        "[makos] recording baseline: tier={} entries={} out={}",
        corpus.tier.as_str(),
        corpus.entries.len(),
        plan.out_path.display()
    );

    let load_t0 = Instant::now();
    let mut side = GpuModelSide::load(bundle, Some(plan.verified), eager)?;
    let load_ms = load_t0.elapsed().as_millis() as u64;

    let rec_t0 = Instant::now();
    let outcome = record_baseline(
        &mut side,
        &corpus,
        &prompts,
        &RecordConfig {
            top_k: args.top_k,
            sampling: RecordSampling {
                temperature: args.temperature,
                seed: args.seed,
                record_batch_size: args.batch_size,
                noise_batch_size: args.noise_batch_size,
            },
            max_output_tokens_override: args.max_tokens,
        },
    )?;
    let rec_ms = rec_t0.elapsed().as_millis() as u64;

    let io_t0 = Instant::now();
    let file_sha = write_baseline_parquet(&plan.out_path, &outcome.baseline)?;
    let io_ms = io_t0.elapsed().as_millis() as u64;
    let total_ms = start.elapsed().as_millis() as u64;

    let zero_noise_warning = outcome.noise_mean == 0.0 && args.batch_size != args.noise_batch_size;
    if zero_noise_warning {
        eprintln!(
            "[makos] warning: self-calibrated noise_mean is 0.0 across batch_size={} vs noise_batch_size={}; non-batch-invariant candidates will have a zero KL threshold",
            args.batch_size, args.noise_batch_size
        );
    }

    let mut facts = Vec::new();
    if let Some(ref prof) = plan.profile {
        facts.push(profile_fact_line(prof));
    }
    facts.push(FactLine::new("load", Some(load_ms)).field("eager", eager));
    facts.push(
        FactLine::new("record", Some(rec_ms))
            .field("tier", corpus.tier.as_str())
            .field("conversations", outcome.baseline.rows.len())
            .field("steps", outcome.total_steps)
            .field("noise_mean", format!("{:.6e}", outcome.noise_mean))
            .field("noise_se", format!("{:.6e}", outcome.noise_se))
            .field("noise_max", format!("{:.6e}", outcome.noise_max)),
    );
    facts.push(
        FactLine::new("parquet", Some(io_ms))
            .field("path", plan.out_path.display())
            .field("baseline_sha256", &file_sha),
    );
    if zero_noise_warning {
        facts.push(
            FactLine::new("warning", None)
                .field("kind", "zero_noise_calibration")
                .field("batch_size", args.batch_size)
                .field("noise_batch_size", args.noise_batch_size),
        );
    }

    Ok(CommandReport {
        command: "record".to_owned(),
        verdict: Verdict::Pass,
        summary: format!(
            "recorded {} conversations ({} steps), noise_mean={:.6e}, sha256={}",
            outcome.baseline.rows.len(),
            outcome.total_steps,
            outcome.noise_mean,
            &file_sha[..16]
        ),
        facts,
        total_duration_ms: Some(total_ms),
        details: serde_json::json!({
            "path": plan.out_path,
            "baseline_sha256": file_sha,
            "manifest_sha256": outcome.baseline.meta.manifest_sha256,
            "corpus_tier": corpus.tier.as_str(),
            "corpus_sha256": corpus.sha256,
            "conversations": outcome.baseline.rows.len(),
            "total_steps": outcome.total_steps,
            "noise_mean": outcome.noise_mean,
            "noise_se": outcome.noise_se,
            "noise_max": outcome.noise_max,
            "zero_noise_warning": zero_noise_warning,
        }),
    })
}

struct ResolvedTestPlan {
    verified: VerifiedStepGraph,
    profile: Option<ResolvedProfile>,
    baseline_path: PathBuf,
    baseline_sha256: Option<String>,
    effective_kl: Option<f64>,
    effective_batch_invariant: bool,
}

fn resolve_test_plan(
    package: &dyn ModelPackage,
    default_graph_name: &str,
    args: &TestArgs,
) -> Result<ResolvedTestPlan, VerifyError> {
    let (verified, profile) = resolve_command_graph(
        package,
        default_graph_name,
        args.profile.as_deref(),
        args.graph.as_deref(),
        args.candidate.as_deref(),
    )?;

    let (baseline_path, baseline_sha256) = if let Some(ref explicit_path) = args.baseline {
        if args.tier.is_some() {
            return Err(VerifyError::caller_api(
                "test",
                "at most one of --baseline or --tier",
                "both provided",
                "cannot combine --baseline and --tier simultaneously",
            ));
        }
        (explicit_path.clone(), args.baseline_sha256.clone())
    } else if let Some(ref prof) = profile {
        let tier_str = args.tier.as_deref().unwrap_or("smoke");
        let tier = BaselineTier::parse(tier_str).map_err(|d| diag_to_verify_error(&d))?;
        let locked = prof.baselines.get(&tier).ok_or_else(|| {
            VerifyError::verify(
                format!("profile.baselines.{tier}"),
                format!("frozen baseline entry for tier `{tier}` locked in reference profile"),
                "missing",
                "profile has no frozen baseline locked for the requested tier",
            )
        })?;
        if let Some(ref cli_sha) = args.baseline_sha256 {
            let normalized = cli_sha.trim().to_ascii_lowercase();
            if normalized != locked.sha256 {
                return Err(VerifyError::caller_api(
                    "test.baseline_sha256",
                    &locked.sha256,
                    normalized,
                    "--baseline-sha256 conflicts with the frozen baseline SHA-256 locked in the profile",
                ));
            }
        }
        (locked.path.clone(), Some(locked.sha256.clone()))
    } else {
        return Err(VerifyError::caller_api(
            "test",
            "--baseline <path.parquet> or --profile <path.toml>",
            "neither provided",
            "test requires --baseline or --profile to select a frozen reference baseline",
        ));
    };

    let effective_batch_invariant =
        args.batch_invariant || profile.as_ref().is_some_and(|p| p.batch_invariant);
    let effective_kl = args
        .kl
        .or_else(|| profile.as_ref().and_then(|p| p.kl_budget));

    Ok(ResolvedTestPlan {
        verified,
        profile,
        baseline_path,
        baseline_sha256,
        effective_kl,
        effective_batch_invariant,
    })
}

fn exec_test(
    bundle: &ModelRuntimeBundle,
    args: &TestArgs,
    eager: bool,
    start: Instant,
) -> Result<CommandReport, VerifyError> {
    let plan = resolve_test_plan(bundle.package.as_ref(), &bundle.default_graph_name, args)?;
    let (baseline, baseline_sha) =
        read_baseline_parquet(&plan.baseline_path, plan.baseline_sha256.as_deref())?;

    eprintln!(
        "[makos] testing candidate against {} ({} conversations, eager={eager})...",
        plan.baseline_path.display(),
        baseline.rows.len()
    );

    let mut side = GpuModelSide::load(bundle, Some(plan.verified), eager)?;
    let eval_report = evaluate_e2e_logits(
        &mut side,
        &baseline,
        &E2eEvalConfig {
            batch_size: args.batch_size,
            kl_budget: plan.effective_kl,
        },
    )?;

    let mut cmd_rep = eval_report.into_command_report(None);
    cmd_rep.facts.insert(
        0,
        FactLine::new("baseline_file", None)
            .field("path", plan.baseline_path.display())
            .field("sha256", &baseline_sha[..16]),
    );
    if let Some(ref prof) = plan.profile {
        let mut pfact =
            profile_fact_line(prof).field("batch_invariant", plan.effective_batch_invariant);
        if let Some(kl) = plan.effective_kl {
            pfact = pfact.field("kl_budget", format!("{kl:.6e}"));
        }
        cmd_rep.facts.insert(0, pfact);
    }

    if plan.effective_batch_invariant {
        let prompt_refs: Vec<&[u32]> = baseline.rows.iter().map(|r| r.prompt.as_slice()).collect();
        let bi_rep =
            evaluate_batch_invariant(&mut side, &prompt_refs, &BatchInvariantConfig::default())?;
        cmd_rep.facts.push(
            FactLine::new("batch_invariant", None)
                .field("verdict", bi_rep.verdict)
                .field("prompts", bi_rep.prompts_checked)
                .field("mismatch_mixed", bi_rep.mismatch_elements_mixed)
                .field("mismatch_reversed", bi_rep.mismatch_elements_reversed)
                .field(
                    "max_abs_mixed",
                    format!("{:.6e}", bi_rep.max_abs_diff_mixed),
                )
                .field("step_mismatch_mixed", bi_rep.step_mismatch_elements_mixed)
                .field(
                    "step_mismatch_reversed",
                    bi_rep.step_mismatch_elements_reversed,
                )
                .field(
                    "step_max_abs_mixed",
                    format!("{:.6e}", bi_rep.step_max_abs_diff_mixed),
                ),
        );
        if bi_rep.verdict != Verdict::Pass {
            cmd_rep.verdict = Verdict::Fail;
            cmd_rep.summary = format!(
                "{}; batch_invariant FAILED (prompt_mixed={}, prompt_rev={}, step_mixed={}, step_rev={})",
                cmd_rep.summary,
                bi_rep.mismatch_elements_mixed,
                bi_rep.mismatch_elements_reversed,
                bi_rep.step_mismatch_elements_mixed,
                bi_rep.step_mismatch_elements_reversed
            );
        }
        if let Some(obj) = cmd_rep.details.as_object_mut() {
            obj.insert(
                "batch_invariant".to_owned(),
                serde_json::to_value(&bi_rep).unwrap_or(serde_json::Value::Null),
            );
        }
    }

    cmd_rep.total_duration_ms = Some(start.elapsed().as_millis() as u64);
    Ok(cmd_rep)
}

type ResolvedDiffGraphs = (
    VerifiedStepGraph,
    Option<ResolvedProfile>,
    VerifiedStepGraph,
    Option<ResolvedProfile>,
);

fn resolve_diff_graphs(
    package: &dyn ModelPackage,
    default_graph_name: &str,
    args: &DiffArgs,
) -> Result<ResolvedDiffGraphs, VerifyError> {
    let (graph_a, profile_a) = resolve_command_graph(
        package,
        default_graph_name,
        args.profile_a.as_deref(),
        args.graph_a.as_deref(),
        None,
    )?;

    let b_choices = usize::from(args.profile_b.is_some())
        + usize::from(args.graph_b.is_some())
        + usize::from(args.candidate.is_some());
    if b_choices == 0 {
        return Err(VerifyError::caller_api(
            "diff",
            "exactly one of --profile-b, --graph-b, or --candidate",
            "none provided",
            "diff requires --profile-b, --graph-b, or --candidate to specify graph B",
        ));
    }
    if b_choices > 1 {
        return Err(VerifyError::caller_api(
            "diff",
            "exactly one of --profile-b, --graph-b, or --candidate",
            format!("{b_choices} provided"),
            "specify only one of --profile-b, --graph-b, or --candidate",
        ));
    }

    let (graph_b, profile_b) = if let Some(ref prof_b_path) = args.profile_b {
        let (vb, pb) = resolve_command_graph(
            package,
            default_graph_name,
            Some(prof_b_path.as_path()),
            None,
            None,
        )?;
        (vb, pb)
    } else if let Some(ref path_b) = args.graph_b {
        (load_verified_graph_file(path_b)?, None)
    } else if let Some(ref cand_path) = args.candidate {
        let cand = load_candidate_file(cand_path)?;
        let spliced = splice_and_verify(graph_a.graph(), &cand).map_err(|errs| {
            VerifyError::verify(
                cand_path.display().to_string(),
                "valid spliceable Candidate",
                format!("{} errors", errs.len()),
                errs.to_string(),
            )
        })?;
        if let Some(ref pa) = profile_a {
            pa.check_graph_target_sm(&spliced).map_err(|errs| {
                VerifyError::verify(
                    cand_path.display().to_string(),
                    format!(
                        "candidate modules compatible with profile `{}`",
                        pa.target_sm
                    ),
                    format!("{} errors", errs.len()),
                    errs.to_string(),
                )
            })?;
        }
        (spliced, None)
    } else {
        return Err(VerifyError::caller_api(
            "diff",
            "exactly one of --profile-b, --graph-b, or --candidate",
            "none provided",
            "diff requires --profile-b, --graph-b, or --candidate to specify graph B",
        ));
    };

    Ok((graph_a, profile_a, graph_b, profile_b))
}

fn exec_diff(
    bundle: &ModelRuntimeBundle,
    args: &DiffArgs,
    start: Instant,
) -> Result<CommandReport, VerifyError> {
    let (graph_a, profile_a, graph_b, profile_b) =
        resolve_diff_graphs(bundle.package.as_ref(), &bundle.default_graph_name, args)?;

    let (prompt_tokens, output_prefix) =
        resolve_diff_step_input(args, profile_a.as_ref(), profile_b.as_ref())?;

    let mut side = GpuSpanDiffSide::new(bundle, graph_a, graph_b, &prompt_tokens, &output_prefix)?;
    let dispatched = side.dispatched_program().to_owned();
    let program = match &args.program {
        Some(requested) if requested != &dispatched => {
            return Err(VerifyError::caller_api(
                "diff.program",
                format!("program matching staged step input (`{dispatched}`)"),
                requested.clone(),
                format!(
                    "staged step_index={} dispatches `{dispatched}`; omit --program or select a matching --step-index",
                    args.step_index
                ),
            ));
        }
        Some(requested) => requested.clone(),
        None => dispatched,
    };

    eprintln!(
        "[makos] running 64B write-set Span diff on program `{}` (prompt_len={}, step_index={})...",
        program,
        prompt_tokens.len(),
        args.step_index
    );

    let mut cfg = SpanDiffConfig::new(&program);
    cfg.atol = args.atol;
    cfg.rtol = args.rtol;
    cfg.state_dtypes = bundle.state_dtypes.clone();
    cfg.capture_failing_tensors = args.export_dir.is_some();

    let outcome = run_span_diff(&mut side, &cfg)?;
    let load_stats = side.load_stats().clone();

    if let Some(ref export_dir) = args.export_dir
        && !outcome.exported_tensors.is_empty()
    {
        fs::create_dir_all(export_dir).map_err(|err| {
            VerifyError::caller_api(
                export_dir.display().to_string(),
                "creatable export_dir",
                err.to_string(),
                "failed to create diff tensor export directory",
            )
        })?;
        for (res_label, dtype_name, bytes_a, bytes_b) in &outcome.exported_tensors {
            let safe = res_label.replace('.', "_");
            fs::write(
                export_dir.join(format!("{safe}_{dtype_name}_a.bin")),
                bytes_a,
            )
            .map_err(|err| {
                VerifyError::caller_api(
                    export_dir.display().to_string(),
                    "writable export file",
                    err.to_string(),
                    "failed to write tensor A dump",
                )
            })?;
            fs::write(
                export_dir.join(format!("{safe}_{dtype_name}_b.bin")),
                bytes_b,
            )
            .map_err(|err| {
                VerifyError::caller_api(
                    export_dir.display().to_string(),
                    "writable export file",
                    err.to_string(),
                    "failed to write tensor B dump",
                )
            })?;
        }
    }

    let total_ms = start.elapsed().as_millis() as u64;
    let mut cmd_rep = outcome.report.into_command_report(Some(total_ms));
    cmd_rep.facts.push(
        FactLine::new("load_over", None)
            .field("disk_bytes_a", load_stats.disk_bytes_after_load_a)
            .field("swap_disk_bytes", load_stats.disk_bytes_read_during_swap)
            .field("weight_ptrs_preserved", load_stats.weight_ptrs_preserved)
            .field("state_ptrs_preserved", load_stats.state_ptrs_preserved),
    );
    Ok(cmd_rep)
}

fn resolve_command_graph(
    package: &dyn ModelPackage,
    default_graph_name: &str,
    profile_path: Option<&Path>,
    graph_path: Option<&Path>,
    candidate_path: Option<&Path>,
) -> Result<(VerifiedStepGraph, Option<ResolvedProfile>), VerifyError> {
    if profile_path.is_some() && graph_path.is_some() {
        return Err(VerifyError::caller_api(
            "graph_override",
            "at most one of --profile or --graph",
            "both provided",
            "cannot combine --profile and --graph simultaneously",
        ));
    }

    let (base_verified, resolved_profile) = if let Some(pp) = profile_path {
        let default_graph = extract_default_graph(package, default_graph_name)?;
        let prof = resolve_profile(pp, package.package_id(), &default_graph).map_err(|errs| {
            if let Some(caller_diag) = errs
                .diagnostics
                .iter()
                .find(|d| d.category == ErrorCategory::CallerApi)
            {
                diag_to_verify_error(caller_diag)
            } else {
                VerifyError::verify(
                    pp.display().to_string(),
                    "0 profile verification errors",
                    format!("{} errors", errs.len()),
                    errs.to_string(),
                )
            }
        })?;
        let verified = prof.verified_graph.clone();
        (verified, Some(prof))
    } else if let Some(gp) = graph_path {
        (load_verified_graph_file(gp)?, None)
    } else {
        let base = extract_default_graph(package, default_graph_name)?;
        let verified = verify(base).map_err(|errs| {
            VerifyError::verify(
                "StepGraph",
                "0 verification errors",
                format!("{} errors", errs.len()),
                errs.to_string(),
            )
        })?;
        (verified, None)
    };

    if let Some(cp) = candidate_path {
        let cand = load_candidate_file(cp)?;
        let spliced = if let Some(ref prof) = resolved_profile {
            prof.splice_candidate(&cand)
        } else {
            splice_and_verify(base_verified.graph(), &cand)
        }
        .map_err(|errs| {
            VerifyError::verify(
                cp.display().to_string(),
                "valid spliceable Candidate",
                format!("{} errors", errs.len()),
                errs.to_string(),
            )
        })?;
        return Ok((spliced, resolved_profile));
    }

    Ok((base_verified, resolved_profile))
}

fn extract_default_graph(
    package: &dyn ModelPackage,
    default_graph_name: &str,
) -> Result<StepGraph, VerifyError> {
    let mut graphs = package.build_reference_graphs();
    graphs.remove(default_graph_name).ok_or_else(|| {
        VerifyError::verify(
            format!("graphs.{default_graph_name}"),
            "declared reference graph",
            default_graph_name,
            "default reference graph missing",
        )
    })
}

fn load_verified_graph_file(path: &Path) -> Result<VerifiedStepGraph, VerifyError> {
    let raw = fs::read_to_string(path).map_err(|err| {
        VerifyError::caller_api(
            path.display().to_string(),
            "readable StepGraph JSON file",
            err.to_string(),
            "failed to read StepGraph file",
        )
    })?;
    let graph: StepGraph = serde_json::from_str(&raw).map_err(|err| {
        VerifyError::verify(
            path.display().to_string(),
            "valid StepGraph JSON",
            err.to_string(),
            "failed to deserialize StepGraph JSON",
        )
    })?;
    verify(graph).map_err(|errs| {
        VerifyError::verify(
            path.display().to_string(),
            "0 verification errors",
            format!("{} errors", errs.len()),
            errs.to_string(),
        )
    })
}

fn load_candidate_file(path: &Path) -> Result<Candidate, VerifyError> {
    let raw = fs::read_to_string(path).map_err(|err| {
        VerifyError::caller_api(
            path.display().to_string(),
            "readable Candidate JSON file",
            err.to_string(),
            "failed to read Candidate JSON file",
        )
    })?;
    serde_json::from_str(&raw).map_err(|err| {
        VerifyError::verify(
            path.display().to_string(),
            "valid Candidate JSON",
            err.to_string(),
            "failed to deserialize Candidate JSON",
        )
    })
}

fn corpus_tier_to_baseline_tier(tier: CorpusTier) -> BaselineTier {
    match tier {
        CorpusTier::Smoke => BaselineTier::Smoke,
        CorpusTier::Standard => BaselineTier::Standard,
        CorpusTier::Custom => BaselineTier::Custom,
    }
}

fn diag_to_verify_error(diag: &Diagnostic) -> VerifyError {
    VerifyError::new(
        diag.category,
        &diag.subject,
        &diag.expected,
        &diag.actual,
        &diag.message,
    )
}

fn profile_fact_line(prof: &ResolvedProfile) -> FactLine {
    FactLine::new("profile", None)
        .field("name", &prof.name)
        .field("kind", prof.kind)
        .field("target_sm", &prof.target_sm)
}

fn resolve_single_prompt(
    bundle: &ModelRuntimeBundle,
    args: &RunArgs,
) -> Result<Vec<u32>, VerifyError> {
    if let Some(ref csv) = args.prompt_tokens {
        return parse_u32_csv(csv);
    }
    if let Some(ref text) = args.prompt {
        return bundle.tokenizer.encode_text(text);
    }
    Err(VerifyError::caller_api(
        "run",
        "--prompt, --prompt-tokens, or --turns-json",
        "none provided",
        "run requires an input prompt",
    ))
}

fn resolve_turns_input(
    bundle: &ModelRuntimeBundle,
    args: &RunArgs,
) -> Result<Vec<Vec<u32>>, VerifyError> {
    if let Some(ref path) = args.turns_json {
        let raw = fs::read_to_string(path).map_err(|err| {
            VerifyError::caller_api(
                path.display().to_string(),
                "readable turns JSON",
                err.to_string(),
                "failed to read --turns-json file",
            )
        })?;
        let turns: Vec<Vec<u32>> = serde_json::from_str(&raw).map_err(|err| {
            VerifyError::verify(
                path.display().to_string(),
                "JSON array of token arrays Vec<Vec<u32>>",
                err.to_string(),
                "failed to parse --turns-json",
            )
        })?;
        return Ok(turns);
    }
    Ok(vec![resolve_single_prompt(bundle, args)?])
}

fn resolve_diff_step_input(
    args: &DiffArgs,
    profile_a: Option<&ResolvedProfile>,
    profile_b: Option<&ResolvedProfile>,
) -> Result<(Vec<u32>, Vec<u32>), VerifyError> {
    if let Some(ref csv) = args.prompt_tokens {
        return Ok((parse_u32_csv(csv)?, Vec::new()));
    }

    let baseline_target: Option<(PathBuf, Option<String>)> = if let Some(ref path) = args.baseline {
        Some((path.clone(), None))
    } else if let Some(prof) = profile_a.or(profile_b) {
        let tier_str = args.tier.as_deref().unwrap_or("smoke");
        let tier = BaselineTier::parse(tier_str).map_err(|d| diag_to_verify_error(&d))?;
        let locked = prof.baselines.get(&tier).ok_or_else(|| {
            VerifyError::verify(
                format!("diff.profile.baselines.{tier}"),
                format!("frozen baseline entry for tier `{tier}` locked in profile"),
                "missing",
                "profile has no frozen baseline locked for the requested tier",
            )
        })?;
        Some((locked.path.clone(), Some(locked.sha256.clone())))
    } else {
        None
    };

    if let Some((base_path, expected_sha)) = baseline_target {
        let (baseline, _) = read_baseline_parquet(&base_path, expected_sha.as_deref())?;
        let row = match &args.source {
            Some(src) => baseline
                .rows
                .iter()
                .find(|r| r.source == *src)
                .ok_or_else(|| {
                    VerifyError::caller_api(
                        "diff.source",
                        "source id present in baseline Parquet",
                        src,
                        "requested source id not found in baseline",
                    )
                })?,
            None => baseline.rows.first().ok_or_else(|| {
                VerifyError::verify(
                    base_path.display().to_string(),
                    "at least 1 baseline row",
                    "0 rows",
                    "baseline Parquet contains no conversation rows",
                )
            })?,
        };
        if args.step_index > row.output.len() {
            return Err(VerifyError::caller_api(
                "diff.step_index",
                format!("0..={}", row.output.len()),
                args.step_index.to_string(),
                "requested step_index exceeds baseline row output length",
            ));
        }
        return Ok((row.prompt.clone(), row.output[..args.step_index].to_vec()));
    }

    Err(VerifyError::caller_api(
        "diff",
        "--prompt-tokens, --baseline, or a profile with frozen baselines",
        "none provided",
        "diff requires --prompt-tokens, --baseline, or a profile with frozen baselines to define the target step",
    ))
}

fn parse_u32_csv(raw: &str) -> Result<Vec<u32>, VerifyError> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: u32 = trimmed.parse().map_err(|err| {
            VerifyError::caller_api(
                "prompt_tokens",
                "comma-separated u32 integers",
                format!("{trimmed} ({err})"),
                "failed to parse token integer",
            )
        })?;
        out.push(val);
    }
    if out.is_empty() {
        return Err(VerifyError::caller_api(
            "prompt_tokens",
            "at least 1 token integer",
            "empty list",
            "prompt token list must not be empty",
        ));
    }
    Ok(out)
}

fn parse_usize_csv(raw: &str) -> Result<Vec<usize>, VerifyError> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: usize = trimmed.parse().map_err(|err| {
            VerifyError::caller_api(
                "dump_calls",
                "comma-separated usize call indices",
                format!("{trimmed} ({err})"),
                "failed to parse call index",
            )
        })?;
        out.push(val);
    }
    Ok(out)
}

fn write_f32_bin(path: &Path, values: &[f32]) -> Result<(), VerifyError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|err| {
            VerifyError::caller_api(
                parent.display().to_string(),
                "creatable directory",
                err.to_string(),
                "failed to create output directory for logits dump",
            )
        })?;
    }
    let mut raw = Vec::with_capacity(values.len() * 4);
    for &v in values {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, raw).map_err(|err| {
        VerifyError::caller_api(
            path.display().to_string(),
            "writable logits dump path",
            err.to_string(),
            "failed to write raw f32 logits binary",
        )
    })
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use makos_contract::{Capabilities, StepBatch, StepDispatch, StepInputs, WeightPlan};
    use makos_step::{
        BatchRole, BufferDecl, BufferKind, CallArg, CallDecl, CandidateProvenance, CandidateTarget,
        DType, InputRole, LaunchArg, LaunchDecl, LaunchTarget, ModuleDecl, ModuleKind, OpDecl,
        OpImpl, OpParam, OutputRole, ParamAccess, ParamKind, ProgramDecl, ProvenanceKind,
        ScalarExpr, StateDecl, StepBuilder,
    };
    use makos_verify::{LogitsBaseline, LogitsBaselineMeta, LogitsConversationRow};

    use super::*;

    static CLI_TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            let seq = CLI_TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "makos-cli-cmd-{label}-{}-{seq}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        fn write(&self, rel: &str, content: impl AsRef<[u8]>) -> PathBuf {
            let full = self.path.join(rel);
            if let Some(parent) = full.parent() {
                fs::create_dir_all(parent).unwrap();
            }
            fs::write(&full, content).unwrap();
            full
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    struct StubPackage {
        id: String,
        graph: StepGraph,
        specs: Vec<StateSpec>,
    }

    impl ModelPackage for StubPackage {
        fn package_id(&self) -> &str {
            &self.id
        }

        fn capabilities(&self) -> Capabilities {
            Capabilities {
                max_context_tokens: 64,
                supports_sampling: false,
                supports_logprobs: false,
                supports_logit_mask: false,
                tool_parser_hint: None,
            }
        }

        fn state_specs(&self) -> Vec<StateSpec> {
            self.specs.clone()
        }

        fn weight_plan(&self) -> WeightPlan {
            WeightPlan::default()
        }

        fn build_reference_graphs(&self) -> BTreeMap<String, StepGraph> {
            BTreeMap::from([("reference".to_owned(), self.graph.clone())])
        }

        fn plan_step(&self, _batch: &StepBatch, _out: &mut StepInputs) -> StepDispatch {
            StepDispatch {
                graph_name: "reference".to_owned(),
                program_name: "forward_step".to_owned(),
            }
        }
    }

    fn build_stub_graph(mod_sha: String, target_sm: &str, state_bpt: u64) -> StepGraph {
        StepBuilder::new()
            .var("n_tok", 16)
            .var("n_seq", 4)
            .buffer(
                "in_ids",
                BufferDecl {
                    kind: BufferKind::Input {
                        fill: Some(InputRole::TokenIds),
                    },
                    dtype: DType::U32,
                    size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 4),
                    export: false,
                },
            )
            .buffer(
                "in_pt",
                BufferDecl {
                    kind: BufferKind::Input {
                        fill: Some(InputRole::PageTable {
                            state: "kv".to_owned(),
                        }),
                    },
                    dtype: DType::U32,
                    size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_seq"), 32),
                    export: false,
                },
            )
            .buffer(
                "out_logits",
                BufferDecl {
                    kind: BufferKind::Output {
                        role: Some(OutputRole::Logits),
                    },
                    dtype: DType::F32,
                    size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 32),
                    export: false,
                },
            )
            .state(
                "kv",
                StateDecl {
                    kind: StateKind::Paged {
                        bytes_per_token: state_bpt,
                        tokens_per_page: 8,
                    },
                    export: false,
                    shard: None,
                },
            )
            .module(
                "m0",
                ModuleDecl {
                    sha256: mod_sha,
                    source: "m0.cubin".to_owned(),
                    kind: ModuleKind::Cubin,
                    target_sm: target_sm.to_owned(),
                },
            )
            .op(
                "step_op",
                OpDecl {
                    params: vec![
                        OpParam {
                            name: "ids".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::U32 },
                            access: ParamAccess::In,
                        },
                        OpParam {
                            name: "pt".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::U32 },
                            access: ParamAccess::In,
                        },
                        OpParam {
                            name: "kv".to_owned(),
                            kind: ParamKind::State,
                            access: ParamAccess::InOut,
                        },
                        OpParam {
                            name: "out".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::F32 },
                            access: ParamAccess::Out,
                        },
                    ],
                    implementation: OpImpl {
                        scratch: BTreeMap::new(),
                        launches: vec![LaunchDecl {
                            target: LaunchTarget::Kernel {
                                module: "m0".to_owned(),
                                entry: "step_run".to_owned(),
                            },
                            grid: [
                                ScalarExpr::var("n_tok"),
                                ScalarExpr::constant(1),
                                ScalarExpr::constant(1),
                            ],
                            block: [32, 1, 1],
                            shared_mem: ScalarExpr::constant(0),
                            cluster: None,
                            pdl: false,
                            when: None,
                            args: vec![
                                LaunchArg::Param {
                                    name: "ids".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "pt".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "kv".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "out".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ],
                        }],
                    },
                },
            )
            .program(
                "forward_step",
                ProgramDecl {
                    kind: ProgramKind::Step {
                        graph_capture: true,
                        batch_role: Some(BatchRole {
                            tokens_var: "n_tok".to_owned(),
                            seqs_var: Some("n_seq".to_owned()),
                        }),
                    },
                    calls: vec![CallDecl {
                        op: "step_op".to_owned(),
                        args: BTreeMap::from([
                            (
                                "ids".to_owned(),
                                CallArg::Buffer {
                                    name: "in_ids".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "pt".to_owned(),
                                CallArg::Buffer {
                                    name: "in_pt".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "kv".to_owned(),
                                CallArg::State {
                                    name: "kv".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "out".to_owned(),
                                CallArg::Buffer {
                                    name: "out_logits".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                        ]),
                        lane: 0,
                        after: vec![],
                    }],
                },
            )
            .build()
    }

    fn stub_pkg(mod_sha: String) -> StubPackage {
        StubPackage {
            id: "stub-model-pkg".to_owned(),
            graph: build_stub_graph(mod_sha, "sm_120", 128),
            specs: vec![StateSpec::Paged {
                name: "kv".to_owned(),
                bytes_per_token: 128,
                tokens_per_page: 8,
            }],
        }
    }

    fn write_sample_baseline(path: &Path) -> String {
        let baseline = LogitsBaseline {
            meta: LogitsBaselineMeta {
                manifest_sha256: std::iter::repeat_n('a', 64).collect(),
                corpus_tier: CorpusTier::Smoke,
                corpus_sha256: std::iter::repeat_n('b', 64).collect(),
                top_k: 2,
                vocab_size: 8,
                sampling: RecordSampling {
                    temperature: 0.0,
                    seed: 42,
                    record_batch_size: 1,
                    noise_batch_size: 1,
                },
            },
            rows: vec![LogitsConversationRow {
                source: "conv-0".to_owned(),
                prompt: vec![1, 2, 3],
                output: vec![4, 5],
                top_ids: vec![vec![4, 5], vec![5, 6]],
                top_logprobs: vec![vec![-0.1, -2.0], vec![-0.2, -1.9]],
                noise: Some(vec![0.0, 0.0]),
            }],
        };
        write_baseline_parquet(path, &baseline).unwrap()
    }

    fn build_candidate(mod_name: &str, mod_sha: String, target_sm: &str) -> Candidate {
        Candidate {
            target: CandidateTarget::Op("step_op".to_owned()),
            provenance: CandidateProvenance {
                kind: ProvenanceKind::Authored,
                target_sm: target_sm.to_owned(),
                repro_cmd: format!("nvcc -arch={target_sm} -cubin alt.cu"),
            },
            modules: BTreeMap::from([(
                mod_name.to_owned(),
                ModuleDecl {
                    sha256: mod_sha,
                    source: format!("{mod_name}.cubin"),
                    kind: ModuleKind::Cubin,
                    target_sm: target_sm.to_owned(),
                },
            )]),
            implementation: OpImpl {
                scratch: BTreeMap::new(),
                launches: vec![LaunchDecl {
                    target: LaunchTarget::Kernel {
                        module: mod_name.to_owned(),
                        entry: "step_run_alt".to_owned(),
                    },
                    grid: [
                        ScalarExpr::var("n_tok"),
                        ScalarExpr::constant(1),
                        ScalarExpr::constant(1),
                    ],
                    block: [32, 1, 1],
                    shared_mem: ScalarExpr::constant(0),
                    cluster: None,
                    pdl: false,
                    when: None,
                    args: vec![
                        LaunchArg::Param {
                            name: "ids".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                        LaunchArg::Param {
                            name: "pt".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                        LaunchArg::Param {
                            name: "kv".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                        LaunchArg::Param {
                            name: "out".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                    ],
                }],
            },
        }
    }

    #[test]
    fn parse_csv_and_cli_subcommands_work_deterministically() {
        assert_eq!(parse_u32_csv("1, 2, 3,4").unwrap(), vec![1, 2, 3, 4]);
        assert!(parse_u32_csv("  ").is_err());
        assert_eq!(parse_usize_csv("0, 14, 28").unwrap(), vec![0, 14, 28]);

        assert_eq!(
            <CliArgs as clap::CommandFactory>::command().get_name(),
            "makos"
        );
        assert_eq!(try_parse_cli_from(["makos", "--help"]).unwrap_err(), 0);
        assert_eq!(
            try_parse_cli_from(["makos", "--unknown-flag"]).unwrap_err(),
            2
        );

        let ver = try_parse_cli_from([
            "makos",
            "verify",
            "--profile",
            "profiles/optimized.toml",
            "--check-artifacts",
            "--check-baselines",
        ])
        .unwrap();
        match ver.command {
            CliCommand::Verify(v) => {
                assert_eq!(v.profile, Some(PathBuf::from("profiles/optimized.toml")));
                assert!(v.check_artifacts);
                assert!(v.check_baselines);
            }
            _ => panic!("expected Verify subcommand"),
        }

        let parsed = CliArgs::try_parse_from([
            "makos",
            "--json",
            "--eager",
            "test",
            "--baseline",
            "ref.parquet",
            "--batch-size",
            "2",
            "--batch-invariant",
        ])
        .unwrap();
        assert!(parsed.json);
        assert!(parsed.eager);
        match parsed.command {
            CliCommand::Test(t) => {
                assert_eq!(t.baseline, Some(PathBuf::from("ref.parquet")));
                assert_eq!(t.batch_size, 2);
                assert!(t.batch_invariant);
            }
            _ => panic!("expected Test subcommand"),
        }

        let rec = CliArgs::try_parse_from(["makos", "record", "--out", "out.parquet"]).unwrap();
        match rec.command {
            CliCommand::Record(r) => {
                assert_eq!(r.out, Some(PathBuf::from("out.parquet")));
                assert_eq!(r.batch_size, 4);
                assert_eq!(r.noise_batch_size, 1);
                assert_eq!(r.top_k, 20);
            }
            _ => panic!("expected Record subcommand"),
        }

        let empty_diff = DiffArgs {
            profile_a: None,
            graph_a: None,
            profile_b: None,
            graph_b: None,
            candidate: None,
            tier: None,
            program: None,
            prompt_tokens: None,
            baseline: None,
            source: None,
            step_index: 0,
            atol: 1e-4,
            rtol: 1e-3,
            export_dir: None,
        };
        assert!(resolve_diff_step_input(&empty_diff, None, None).is_err());

        let token_diff = DiffArgs {
            prompt_tokens: Some("10, 20, 30".to_owned()),
            ..empty_diff
        };
        assert_eq!(
            resolve_diff_step_input(&token_diff, None, None).unwrap(),
            (vec![10, 20, 30], Vec::new())
        );
    }

    #[test]
    fn verify_checks_profiles_states_artifacts_baselines_and_conflicts() {
        let dir = TempDir::new("verify");
        let cubin_bytes = b"\x7fELFfake-cubin-bytes";
        let cubin_sha = sha256_hex(cubin_bytes);
        dir.write("artifacts/m0.cubin", cubin_bytes);

        let pkg = stub_pkg(cubin_sha.clone());
        let smoke_path = dir.path.join("baselines/smoke.parquet");
        let smoke_sha = write_sample_baseline(&smoke_path);

        let ref_path = dir.write(
            "profiles/reference.toml",
            format!(
                r#"
[profile]
name = "reference"
kind = "reference"
package = "stub-model-pkg"
target_sm = "sm_120"

[baselines.smoke]
path = "../baselines/smoke.parquet"
sha256 = "{smoke_sha}"
"#
            ),
        );
        let opt_path = dir.write(
            "profiles/optimized.toml",
            r#"
[profile]
name = "optimized"
kind = "optimized"
inherits = "reference.toml"
"#,
        );

        let artifact_roots = vec![dir.path.join("artifacts")];

        // 1. Full PASS with --check-artifacts and --check-baselines.
        let ok_rep = exec_verify(
            &pkg,
            "reference",
            &artifact_roots,
            &VerifyArgs {
                profile: Some(opt_path.clone()),
                graph: None,
                candidate: None,
                check_artifacts: true,
                check_baselines: true,
            },
            Instant::now(),
        )
        .unwrap();
        assert_eq!(ok_rep.verdict, Verdict::Pass);
        assert!(
            ok_rep
                .facts
                .iter()
                .any(|f| f.section == "artifacts" && f.fields["checked"] == "true")
        );
        assert!(
            ok_rep
                .facts
                .iter()
                .any(|f| f.section == "baselines" && f.fields["checked"] == "true")
        );

        // 2. Missing cubin with --check-artifacts returns FAIL (exit 1) attributed to KernelArtifact.
        let missing_art_rep = exec_verify(
            &pkg,
            "reference",
            &[dir.path.join("empty_artifacts")],
            &VerifyArgs {
                profile: Some(opt_path.clone()),
                graph: None,
                candidate: None,
                check_artifacts: true,
                check_baselines: false,
            },
            Instant::now(),
        )
        .unwrap();
        assert_eq!(missing_art_rep.verdict, Verdict::Fail);
        assert_eq!(missing_art_rep.verdict.exit_code(), 1);
        assert!(
            missing_art_rep
                .facts
                .iter()
                .any(|f| f.section == "error" && f.fields["category"] == "KernelArtifact")
        );

        // 3. Without --check-artifacts, missing cubin still returns PASS with checked=false.
        let unchecked_rep = exec_verify(
            &pkg,
            "reference",
            &[dir.path.join("empty_artifacts")],
            &VerifyArgs {
                profile: Some(opt_path.clone()),
                graph: None,
                candidate: None,
                check_artifacts: false,
                check_baselines: false,
            },
            Instant::now(),
        )
        .unwrap();
        assert_eq!(unchecked_rep.verdict, Verdict::Pass);
        assert!(
            unchecked_rep
                .facts
                .iter()
                .any(|f| f.section == "artifacts" && f.fields["checked"] == "false")
        );

        // 4. External graph tampering StateDecl bytes_per_token fails StateSpec consistency check.
        let tampered_state_graph = build_stub_graph(cubin_sha.clone(), "sm_120", 256);
        let tampered_graph_path = dir.write(
            "graphs/bad_state.json",
            serde_json::to_string_pretty(&tampered_state_graph).unwrap(),
        );
        let state_fail = exec_verify(
            &pkg,
            "reference",
            &artifact_roots,
            &VerifyArgs {
                profile: None,
                graph: Some(tampered_graph_path),
                candidate: None,
                check_artifacts: false,
                check_baselines: false,
            },
            Instant::now(),
        )
        .unwrap();
        assert_eq!(state_fail.verdict, Verdict::Fail);
        assert!(
            state_fail
                .facts
                .iter()
                .any(|f| f.section == "error" && f.fields["subject"] == "states.kv")
        );

        // 5. Tampered baseline Parquet fails --check-baselines with FAIL (exit 1).
        fs::write(&smoke_path, b"corrupted").unwrap();
        let bl_fail = exec_verify(
            &pkg,
            "reference",
            &artifact_roots,
            &VerifyArgs {
                profile: Some(ref_path.clone()),
                graph: None,
                candidate: None,
                check_artifacts: false,
                check_baselines: true,
            },
            Instant::now(),
        )
        .unwrap();
        assert_eq!(bl_fail.verdict, Verdict::Fail);
        assert!(
            bl_fail
                .facts
                .iter()
                .any(|f| f.section == "error" && f.fields["subject"] == "baselines.smoke.sha256")
        );

        // 6. Conflict errors return Err (CallerApi -> INCONCLUSIVE exit 2).
        let err_both = exec_verify(
            &pkg,
            "reference",
            &artifact_roots,
            &VerifyArgs {
                profile: Some(ref_path),
                graph: Some(dir.path.join("any.json")),
                candidate: None,
                check_artifacts: false,
                check_baselines: false,
            },
            Instant::now(),
        )
        .unwrap_err();
        assert_eq!(err_both.category, ErrorCategory::CallerApi);

        let err_bl_no_prof = exec_verify(
            &pkg,
            "reference",
            &artifact_roots,
            &VerifyArgs {
                profile: None,
                graph: None,
                candidate: None,
                check_artifacts: false,
                check_baselines: true,
            },
            Instant::now(),
        )
        .unwrap_err();
        assert_eq!(err_bl_no_prof.category, ErrorCategory::CallerApi);
    }

    #[test]
    fn profile_and_candidate_stacking_plus_record_test_diff_plans() {
        let dir = TempDir::new("plans");
        let mod_sha: String = std::iter::repeat_n('c', 64).collect();
        let pkg = stub_pkg(mod_sha.clone());

        let smoke_path = dir.path.join("baselines/smoke.parquet");
        let smoke_sha = write_sample_baseline(&smoke_path);

        let ref_unfrozen = dir.write(
            "profiles/ref_unfrozen.toml",
            r#"
[profile]
name = "reference"
kind = "reference"
package = "stub-model-pkg"
target_sm = "sm_120"
"#,
        );
        let ref_frozen = dir.write(
            "profiles/ref_frozen.toml",
            format!(
                r#"
[profile]
name = "reference"
kind = "reference"
package = "stub-model-pkg"
target_sm = "sm_120"

[baselines.smoke]
path = "../baselines/smoke.parquet"
sha256 = "{smoke_sha}"
"#
            ),
        );
        let opt_fp8 = dir.write(
            "profiles/opt_fp8.toml",
            r#"
[profile]
name = "opt_fp8"
kind = "optimized"
inherits = "ref_frozen.toml"

[gates]
kl_budget = 0.002
"#,
        );
        let bi_profile = dir.write(
            "profiles/bi.toml",
            r#"
[profile]
name = "bi"
kind = "batch_invariant"
inherits = "ref_frozen.toml"
"#,
        );

        let graph_file = dir.write(
            "graphs/base.json",
            serde_json::to_string_pretty(&pkg.graph).unwrap(),
        );
        let ok_cand = build_candidate("m_alt", std::iter::repeat_n('d', 64).collect(), "sm_120");
        let ok_cand_path = dir.write(
            "cands/ok.json",
            serde_json::to_string_pretty(&ok_cand).unwrap(),
        );
        let bad_sm_cand =
            build_candidate("m_bad", std::iter::repeat_n('e', 64).collect(), "sm_100a");
        let bad_sm_cand_path = dir.write(
            "cands/bad_sm.json",
            serde_json::to_string_pretty(&bad_sm_cand).unwrap(),
        );

        // --graph + --candidate and --profile + --candidate both work; bad SM candidate rejected on --profile.
        let (spliced_from_graph, _) = resolve_command_graph(
            &pkg,
            "reference",
            None,
            Some(&graph_file),
            Some(&ok_cand_path),
        )
        .unwrap();
        assert!(spliced_from_graph.graph().modules.contains_key("m_alt"));

        let (spliced_from_prof, _) =
            resolve_command_graph(&pkg, "reference", Some(&opt_fp8), None, Some(&ok_cand_path))
                .unwrap();
        assert!(spliced_from_prof.graph().modules.contains_key("m_alt"));

        assert!(
            resolve_command_graph(
                &pkg,
                "reference",
                Some(&opt_fp8),
                None,
                Some(&bad_sm_cand_path),
            )
            .is_err()
        );

        // Record plan: rejects non-reference, rejects already-frozen tier, requires --out, allows unfrozen reference.
        let base_rec = RecordArgs {
            corpus: "smoke".to_owned(),
            extra_corpus: vec![],
            out: Some(dir.path.join("out.parquet")),
            top_k: 20,
            batch_size: 4,
            noise_batch_size: 1,
            temperature: 0.0,
            seed: 42,
            max_tokens: None,
            profile: None,
            graph: None,
        };
        let err_non_ref = resolve_record_plan(
            &pkg,
            "reference",
            &RecordArgs {
                profile: Some(opt_fp8.clone()),
                ..base_rec.clone()
            },
        )
        .err()
        .unwrap();
        assert_eq!(err_non_ref.category, ErrorCategory::Verify);

        let err_frozen = resolve_record_plan(
            &pkg,
            "reference",
            &RecordArgs {
                profile: Some(ref_frozen.clone()),
                ..base_rec.clone()
            },
        )
        .err()
        .unwrap();
        assert_eq!(err_frozen.category, ErrorCategory::CallerApi);

        let err_missing_out = resolve_record_plan(
            &pkg,
            "reference",
            &RecordArgs {
                profile: Some(ref_unfrozen.clone()),
                out: None,
                ..base_rec.clone()
            },
        )
        .err()
        .unwrap();
        assert_eq!(err_missing_out.category, ErrorCategory::CallerApi);

        assert!(
            resolve_record_plan(
                &pkg,
                "reference",
                &RecordArgs {
                    profile: Some(ref_unfrozen.clone()),
                    ..base_rec
                },
            )
            .is_ok()
        );

        // Test plan: inherits baseline, sha256, kl_budget, batch_invariant; rejects conflicts & missing tier.
        let base_test = TestArgs {
            profile: None,
            tier: None,
            baseline: None,
            baseline_sha256: None,
            graph: None,
            candidate: None,
            batch_size: 4,
            kl: None,
            batch_invariant: false,
        };
        let tp_fp8 = resolve_test_plan(
            &pkg,
            "reference",
            &TestArgs {
                profile: Some(opt_fp8.clone()),
                ..base_test.clone()
            },
        )
        .unwrap();
        assert_eq!(tp_fp8.baseline_sha256.as_deref(), Some(smoke_sha.as_str()));
        assert_eq!(tp_fp8.effective_kl, Some(0.002));
        assert!(!tp_fp8.effective_batch_invariant);

        let tp_bi = resolve_test_plan(
            &pkg,
            "reference",
            &TestArgs {
                profile: Some(bi_profile.clone()),
                kl: Some(0.01),
                ..base_test.clone()
            },
        )
        .unwrap();
        assert!(tp_bi.effective_batch_invariant);
        assert_eq!(tp_bi.effective_kl, Some(0.01));

        // Missing standard tier fails.
        assert!(
            resolve_test_plan(
                &pkg,
                "reference",
                &TestArgs {
                    profile: Some(opt_fp8.clone()),
                    tier: Some("standard".to_owned()),
                    ..base_test.clone()
                },
            )
            .is_err()
        );
        // --baseline + --tier fails.
        assert!(
            resolve_test_plan(
                &pkg,
                "reference",
                &TestArgs {
                    baseline: Some(smoke_path.clone()),
                    tier: Some("smoke".to_owned()),
                    ..base_test.clone()
                },
            )
            .is_err()
        );
        // Conflicting --baseline-sha256 fails.
        assert!(
            resolve_test_plan(
                &pkg,
                "reference",
                &TestArgs {
                    profile: Some(opt_fp8.clone()),
                    baseline_sha256: Some(std::iter::repeat_n('0', 64).collect()),
                    ..base_test.clone()
                },
            )
            .is_err()
        );
        // Missing both --baseline and --profile fails.
        assert!(resolve_test_plan(&pkg, "reference", &base_test).is_err());

        // Diff plan: 3-way B choice, profile_a + graph_a conflict, and profile baseline fallback.
        let base_diff = DiffArgs {
            profile_a: None,
            graph_a: None,
            profile_b: None,
            graph_b: None,
            candidate: None,
            tier: None,
            program: None,
            prompt_tokens: None,
            baseline: None,
            source: None,
            step_index: 1,
            atol: 1e-4,
            rtol: 1e-3,
            export_dir: None,
        };
        let (_, pa, _, pb) = resolve_diff_graphs(
            &pkg,
            "reference",
            &DiffArgs {
                profile_a: Some(ref_frozen.clone()),
                profile_b: Some(opt_fp8.clone()),
                ..base_diff.clone()
            },
        )
        .unwrap();
        let (prompt, prefix) =
            resolve_diff_step_input(&base_diff, pa.as_ref(), pb.as_ref()).unwrap();
        assert_eq!(prompt, vec![1, 2, 3]);
        assert_eq!(prefix, vec![4]);

        // Two B choices rejected.
        assert!(
            resolve_diff_graphs(
                &pkg,
                "reference",
                &DiffArgs {
                    profile_b: Some(opt_fp8),
                    candidate: Some(ok_cand_path),
                    ..base_diff.clone()
                },
            )
            .is_err()
        );
        // Zero B choices rejected.
        assert!(resolve_diff_graphs(&pkg, "reference", &base_diff).is_err());
    }
}
