//! Frontend-free CLI subcommands (`run`, `record`, `test`, `diff`) implementing the
//! unified machine-friendly output contract (`stderr` progress, `stdout` facts + final
//! `PASS` / `FAIL` / `INCONCLUSIVE` verdict token and `--json` / `--out` support).

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Args, Parser, Subcommand};
use makos_step::{Candidate, StepGraph, VerifiedStepGraph, splice_and_verify, verify};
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
    /// Run single-turn or multi-turn generation, optional tensor dumps, or VeriCache DRAM/NVMe turns.
    Run(RunArgs),
    /// Record a frozen `e2e-logits` Parquet baseline with self-calibrated batch-size noise.
    Record(RecordArgs),
    /// Verify a candidate profile/graph against a frozen `e2e-logits` Parquet baseline.
    Test(TestArgs),
    /// Localize the first diverging call between two StepGraphs via 64B write-set Span replay.
    Diff(DiffArgs),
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

    /// Optional serialized `StepGraph` JSON overriding the default reference graph.
    #[arg(long)]
    pub graph: Option<PathBuf>,

    /// Optional serialized `Candidate` JSON spliced onto the reference graph.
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
    pub out: PathBuf,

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

    /// Optional serialized `StepGraph` JSON overriding the default reference graph.
    #[arg(long)]
    pub graph: Option<PathBuf>,
}

/// Arguments for `makos test`.
#[derive(Clone, Debug, Args)]
pub struct TestArgs {
    /// Path to frozen reference `e2e-logits` Parquet baseline.
    #[arg(long)]
    pub baseline: PathBuf,

    /// Optional pinned lowercase 64-hex SHA-256 of the baseline Parquet file.
    #[arg(long)]
    pub baseline_sha256: Option<String>,

    /// Optional serialized `StepGraph` JSON to evaluate instead of the default graph.
    #[arg(long)]
    pub graph: Option<PathBuf>,

    /// Optional serialized `Candidate` JSON spliced onto the reference graph.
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
    /// Optional serialized reference `StepGraph` A JSON (defaults to model package reference graph).
    #[arg(long)]
    pub graph_a: Option<PathBuf>,

    /// Optional serialized candidate `StepGraph` B JSON.
    #[arg(long)]
    pub graph_b: Option<PathBuf>,

    /// Optional serialized `Candidate` JSON spliced onto graph A to form graph B.
    #[arg(long)]
    pub candidate: Option<PathBuf>,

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

/// Parses OS command-line arguments and executes the selected subcommand against `bundle`,
/// printing the unified report to `stdout` and returning the contract exit code (`0`/`1`/`2`).
pub fn run_cli_with_bundle(bundle: &ModelRuntimeBundle) -> i32 {
    let args = CliArgs::parse();
    run_cli_args(bundle, &args)
}

/// Executes pre-parsed [`CliArgs`] against `bundle`, emits the formatted report to `stdout`
/// (plus optional `--report-out`), and returns exit code `0` (`PASS`), `1` (`FAIL`), or `2` (`INCONCLUSIVE`).
pub fn run_cli_args(bundle: &ModelRuntimeBundle, args: &CliArgs) -> i32 {
    let start = Instant::now();
    let cmd_name = match &args.command {
        CliCommand::Run(_) => "run",
        CliCommand::Record(_) => "record",
        CliCommand::Test(_) => "test",
        CliCommand::Diff(_) => "diff",
    };

    let report = match execute_command(bundle, args, start) {
        Ok(rep) => rep,
        Err(err) => {
            let elapsed = start.elapsed().as_millis() as u64;
            CommandReport {
                command: cmd_name.to_owned(),
                verdict: Verdict::Inconclusive,
                summary: err.to_string(),
                facts: vec![
                    FactLine::new("error", Some(elapsed))
                        .field("category", err.category)
                        .field("subject", &err.subject)
                        .field("expected", &err.expected)
                        .field("actual", &err.actual),
                ],
                total_duration_ms: Some(elapsed),
                details: serde_json::json!({
                    "category": err.category.to_string(),
                    "subject": err.subject,
                    "expected": err.expected,
                    "actual": err.actual,
                    "message": err.message,
                }),
            }
        }
    };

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
        CliCommand::Run(run_args) => exec_run(bundle, run_args, args.eager, start),
        CliCommand::Record(rec_args) => exec_record(bundle, rec_args, args.eager, start),
        CliCommand::Test(test_args) => exec_test(bundle, test_args, args.eager, start),
        CliCommand::Diff(diff_args) => exec_diff(bundle, diff_args, start),
    }
}

fn exec_run(
    bundle: &ModelRuntimeBundle,
    args: &RunArgs,
    eager: bool,
    start: Instant,
) -> Result<CommandReport, VerifyError> {
    let verified =
        resolve_graph_override(bundle, args.graph.as_deref(), args.candidate.as_deref())?;

    if let Some(ref export_path) = args.export_graph {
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
            return Ok(CommandReport {
                command: "run".to_owned(),
                verdict: Verdict::Pass,
                summary: format!("exported verified StepGraph to {}", export_path.display()),
                facts: vec![
                    FactLine::new("export_graph", Some(ms))
                        .field("path", export_path.display())
                        .field("programs", verified.graph().programs.len()),
                ],
                total_duration_ms: Some(ms),
                details: serde_json::json!({ "export_graph": export_path }),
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

        let mut facts = vec![
            FactLine::new("load", Some(load_ms)).field("eager", eager),
            FactLine::new("vericache", Some(run_ms))
                .field("frame_bytes", vc_rep.frame_size_bytes)
                .field("dram_frames", vc_rep.dram_frames)
                .field("nvme_frames", vc_rep.nvme_frames)
                .field("dram_hits", vc_rep.total_dram_hits)
                .field("nvme_hits", vc_rep.total_nvme_hits)
                .field("published", vc_rep.total_published_chunks),
        ];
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

    let mut facts = vec![
        FactLine::new("load", Some(load_ms)).field("eager", eager),
        FactLine::new("generate", Some(run_ms))
            .field("prompt_len", turn_out.prompt_len)
            .field("output_len", turn_out.output_tokens.len())
            .field(
                "top1",
                turn_out.first_step_top5_ids.first().copied().unwrap_or(0),
            ),
    ];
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

fn exec_record(
    bundle: &ModelRuntimeBundle,
    args: &RecordArgs,
    eager: bool,
    start: Instant,
) -> Result<CommandReport, VerifyError> {
    let tier = CorpusTier::parse(&args.corpus)?;
    let extra_refs: Vec<&Path> = args.extra_corpus.iter().map(PathBuf::as_path).collect();
    let base_tier = if tier == CorpusTier::Custom {
        None
    } else {
        Some(tier)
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
        args.out.display()
    );

    let verified = resolve_graph_override(bundle, args.graph.as_deref(), None)?;
    let load_t0 = Instant::now();
    let mut side = GpuModelSide::load(bundle, Some(verified), eager)?;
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
    let file_sha = write_baseline_parquet(&args.out, &outcome.baseline)?;
    let io_ms = io_t0.elapsed().as_millis() as u64;
    let total_ms = start.elapsed().as_millis() as u64;

    let zero_noise_warning = outcome.noise_mean == 0.0 && args.batch_size != args.noise_batch_size;
    if zero_noise_warning {
        eprintln!(
            "[makos] warning: self-calibrated noise_mean is 0.0 across batch_size={} vs noise_batch_size={}; non-batch-invariant candidates will have a zero KL threshold",
            args.batch_size, args.noise_batch_size
        );
    }

    let mut facts = vec![
        FactLine::new("load", Some(load_ms)).field("eager", eager),
        FactLine::new("record", Some(rec_ms))
            .field("tier", corpus.tier.as_str())
            .field("conversations", outcome.baseline.rows.len())
            .field("steps", outcome.total_steps)
            .field("noise_mean", format!("{:.6e}", outcome.noise_mean))
            .field("noise_se", format!("{:.6e}", outcome.noise_se))
            .field("noise_max", format!("{:.6e}", outcome.noise_max)),
        FactLine::new("parquet", Some(io_ms))
            .field("path", args.out.display())
            .field("baseline_sha256", &file_sha),
    ];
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
            "path": args.out,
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

fn exec_test(
    bundle: &ModelRuntimeBundle,
    args: &TestArgs,
    eager: bool,
    start: Instant,
) -> Result<CommandReport, VerifyError> {
    let (baseline, baseline_sha) =
        read_baseline_parquet(&args.baseline, args.baseline_sha256.as_deref())?;
    let verified =
        resolve_graph_override(bundle, args.graph.as_deref(), args.candidate.as_deref())?;

    eprintln!(
        "[makos] testing candidate against {} ({} conversations, eager={eager})...",
        args.baseline.display(),
        baseline.rows.len()
    );

    let mut side = GpuModelSide::load(bundle, Some(verified), eager)?;
    let eval_report = evaluate_e2e_logits(
        &mut side,
        &baseline,
        &E2eEvalConfig {
            batch_size: args.batch_size,
            kl_budget: args.kl,
        },
    )?;

    let mut cmd_rep = eval_report.into_command_report(None);
    cmd_rep.facts.insert(
        0,
        FactLine::new("baseline_file", None)
            .field("path", args.baseline.display())
            .field("sha256", &baseline_sha[..16]),
    );

    if args.batch_invariant {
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

fn exec_diff(
    bundle: &ModelRuntimeBundle,
    args: &DiffArgs,
    start: Instant,
) -> Result<CommandReport, VerifyError> {
    let graph_a = resolve_graph_override(bundle, args.graph_a.as_deref(), None)?;
    let graph_b = match (&args.graph_b, &args.candidate) {
        (Some(path_b), None) => load_verified_graph_file(path_b)?,
        (None, Some(cand_path)) => {
            let cand = load_candidate_file(cand_path)?;
            splice_and_verify(graph_a.graph(), &cand).map_err(|errs| {
                VerifyError::verify(
                    cand_path.display().to_string(),
                    "valid spliceable Candidate",
                    format!("{} errors", errs.len()),
                    errs.to_string(),
                )
            })?
        }
        (Some(_), Some(_)) => {
            return Err(VerifyError::caller_api(
                "diff",
                "exactly one of --graph-b or --candidate",
                "both provided",
                "specify either --graph-b or --candidate, not both",
            ));
        }
        (None, None) => {
            return Err(VerifyError::caller_api(
                "diff",
                "--graph-b or --candidate",
                "neither provided",
                "diff requires --graph-b or --candidate to specify graph B",
            ));
        }
    };

    let (prompt_tokens, output_prefix) = resolve_diff_step_input(args)?;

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

fn resolve_graph_override(
    bundle: &ModelRuntimeBundle,
    graph_path: Option<&Path>,
    candidate_path: Option<&Path>,
) -> Result<VerifiedStepGraph, VerifyError> {
    if graph_path.is_some() && candidate_path.is_some() {
        return Err(VerifyError::caller_api(
            "graph_override",
            "at most one of --graph or --candidate",
            "both provided",
            "cannot combine --graph and --candidate simultaneously",
        ));
    }
    if let Some(gp) = graph_path {
        return load_verified_graph_file(gp);
    }
    let mut graphs = bundle.package.build_reference_graphs();
    let base = graphs.remove(&bundle.default_graph_name).ok_or_else(|| {
        VerifyError::verify(
            format!("graphs.{}", bundle.default_graph_name),
            "declared reference graph",
            &bundle.default_graph_name,
            "default reference graph missing",
        )
    })?;
    if let Some(cp) = candidate_path {
        let cand = load_candidate_file(cp)?;
        return splice_and_verify(&base, &cand).map_err(|errs| {
            VerifyError::verify(
                cp.display().to_string(),
                "valid spliceable Candidate",
                format!("{} errors", errs.len()),
                errs.to_string(),
            )
        });
    }
    verify(base).map_err(|errs| {
        VerifyError::verify(
            "StepGraph",
            "0 verification errors",
            format!("{} errors", errs.len()),
            errs.to_string(),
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

fn resolve_diff_step_input(args: &DiffArgs) -> Result<(Vec<u32>, Vec<u32>), VerifyError> {
    if let Some(ref csv) = args.prompt_tokens {
        return Ok((parse_u32_csv(csv)?, Vec::new()));
    }
    if let Some(ref base_path) = args.baseline {
        let (baseline, _) = read_baseline_parquet(base_path, None)?;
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
            None => &baseline.rows[0],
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
        "--prompt-tokens or --baseline",
        "neither provided",
        "diff requires --prompt-tokens or --baseline to define the target step",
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
    use super::*;

    #[test]
    fn parse_csv_and_cli_subcommands_work_deterministically() {
        assert_eq!(parse_u32_csv("1, 2, 3,4").unwrap(), vec![1, 2, 3, 4]);
        assert!(parse_u32_csv("  ").is_err());
        assert_eq!(parse_usize_csv("0, 14, 28").unwrap(), vec![0, 14, 28]);

        assert_eq!(
            <CliArgs as clap::CommandFactory>::command().get_name(),
            "makos"
        );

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
                assert_eq!(t.batch_size, 2);
                assert!(t.batch_invariant);
            }
            _ => panic!("expected Test subcommand"),
        }

        let rec = CliArgs::try_parse_from(["makos", "record", "--out", "out.parquet"]).unwrap();
        match rec.command {
            CliCommand::Record(r) => {
                assert_eq!(r.batch_size, 4);
                assert_eq!(r.noise_batch_size, 1);
                assert_eq!(r.top_k, 20);
            }
            _ => panic!("expected Record subcommand"),
        }

        let empty_diff = DiffArgs {
            graph_a: None,
            graph_b: None,
            candidate: None,
            program: None,
            prompt_tokens: None,
            baseline: None,
            source: None,
            step_index: 0,
            atol: 1e-4,
            rtol: 1e-3,
            export_dir: None,
        };
        assert!(resolve_diff_step_input(&empty_diff).is_err());

        let token_diff = DiffArgs {
            prompt_tokens: Some("10, 20, 30".to_owned()),
            ..empty_diff
        };
        assert_eq!(
            resolve_diff_step_input(&token_diff).unwrap(),
            (vec![10, 20, 30], Vec::new())
        );
    }
}
