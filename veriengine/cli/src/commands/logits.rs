//! `veriengine logits` subcommands (`logits record` and `logits check`) for `.logits` baseline
//! recording, KL / flip-regret evaluation, and strict `batch_invariant` verification.

use std::path::{Path, PathBuf};
use std::time::Instant;

use veriengine_contract::ModelPackage;
use veriengine_opt::{BaselineTier, ProfileKind, ResolvedProfile};
use veriengine_runtime::{ClusterRunner, ModelRuntimeBundle, load_gpu_model_runner_on_device};
use veriengine_step::{Diagnostic, VerifiedStepGraph};
use veriengine_verify::{
    BatchInvariantConfig, CommandReport, CorpusTier, FactLine, LogitsEvalConfig, LogitsRunner,
    RecordConfig, RecordSampling, Verdict, evaluate_batch_invariant, evaluate_logits,
    load_corpus_with_extra, logits_eval_command_report, read_logits_baseline, record_baseline,
    write_logits_baseline,
};

use crate::ModelTokenizer;
use crate::logits_runner::{ClusterLogitsRunner, GpuLogitsRunner};

use super::resolve::{
    corpus_tier_to_baseline_tier, profile_fact_line, resolve_command_graph, resolve_target_graph,
};
use super::{LogitsCheckArgs, LogitsRecordArgs, effective_single_device, resolve_cli_topology};

pub(super) struct ResolvedRecordPlan {
    tier: CorpusTier,
    verified: VerifiedStepGraph,
    profile: Option<ResolvedProfile>,
    out_path: PathBuf,
}

pub(super) fn resolve_record_plan(
    package: &dyn ModelPackage,
    args: &LogitsRecordArgs,
) -> Result<ResolvedRecordPlan, Diagnostic> {
    let tier = CorpusTier::parse(&args.corpus)?;
    let (verified, profile) = resolve_command_graph(
        package,
        args.profile.as_deref(),
        args.graph.as_deref(),
        None,
    )?;

    if let Some(ref prof) = profile {
        if prof.kind != ProfileKind::Reference {
            return Err(Diagnostic::verify(
                "logits.record.profile",
                "profile with kind = \"reference\"",
                prof.kind.as_str(),
                "baselines may only be recorded from a `reference` profile",
            ));
        }
        let baseline_tier = corpus_tier_to_baseline_tier(tier);
        if let Some(existing) = prof.baselines.get(&baseline_tier) {
            return Err(Diagnostic::caller_api(
                format!("logits.record.baselines.{baseline_tier}"),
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
        Diagnostic::caller_api(
            "logits.record.out",
            "--out <path.logits>",
            "missing",
            "logits record requires --out to specify the destination .logits path",
        )
    })?;

    Ok(ResolvedRecordPlan {
        tier,
        verified,
        profile,
        out_path,
    })
}

pub(super) fn exec_logits_record(
    bundle: &ModelRuntimeBundle,
    tokenizer: &dyn ModelTokenizer,
    args: &LogitsRecordArgs,
    eager: bool,
    devices: &[i32],
    groups: &[String],
    start: Instant,
) -> Result<CommandReport, Diagnostic> {
    let plan = resolve_record_plan(bundle.package.as_ref(), args)?;
    let effective_topo = resolve_cli_topology(bundle, plan.verified.graph(), devices, groups)?;
    let extra_refs: Vec<&Path> = args.extra_corpus.iter().map(PathBuf::as_path).collect();
    let base_tier = if plan.tier == CorpusTier::Custom {
        None
    } else {
        Some(plan.tier)
    };
    let corpus = load_corpus_with_extra(base_tier, &extra_refs)?;

    let mut prompts = Vec::with_capacity(corpus.entries.len());
    for entry in &corpus.entries {
        prompts.push(tokenizer.encode_conversation(&entry.messages)?);
    }

    eprintln!(
        "[veriengine] recording logits baseline: tier={} entries={} out={}",
        corpus.tier.as_str(),
        corpus.entries.len(),
        plan.out_path.display()
    );

    let rec_cfg = RecordConfig {
        top_k: args.top_k,
        sampling: RecordSampling {
            temperature: args.temperature,
            seed: args.seed,
            record_batch_size: args.batch_size,
            noise_batch_size: args.noise_batch_size,
        },
        max_output_tokens_override: args.max_tokens,
    };
    let (load_ms, rec_ms, outcome) = if let Some(topo) = effective_topo {
        let load_t0 = Instant::now();
        let mut cluster =
            ClusterRunner::load_with_topology(bundle, Some(topo), Some(plan.verified), eager)?;
        let load_ms = load_t0.elapsed().as_millis() as u64;
        let rec_t0 = Instant::now();
        let mut logits_runner = ClusterLogitsRunner::new(&mut cluster);
        let outcome = record_baseline(&mut logits_runner, &corpus, &prompts, &rec_cfg)?;
        (load_ms, rec_t0.elapsed().as_millis() as u64, outcome)
    } else {
        let load_t0 = Instant::now();
        let device = effective_single_device(bundle, devices);
        let mut side = load_gpu_model_runner_on_device(bundle, Some(plan.verified), eager, device)?;
        let load_ms = load_t0.elapsed().as_millis() as u64;
        let rec_t0 = Instant::now();
        let mut logits_runner = GpuLogitsRunner::new(&mut side);
        let outcome = record_baseline(&mut logits_runner, &corpus, &prompts, &rec_cfg)?;
        (load_ms, rec_t0.elapsed().as_millis() as u64, outcome)
    };

    let io_t0 = Instant::now();
    let file_sha = write_logits_baseline(&plan.out_path, &outcome.baseline)?;
    let io_ms = io_t0.elapsed().as_millis() as u64;
    let total_ms = start.elapsed().as_millis() as u64;

    let zero_noise_warning = outcome.noise_mean == 0.0 && args.batch_size != args.noise_batch_size;
    if zero_noise_warning {
        eprintln!(
            "[veriengine] warning: self-calibrated noise_mean is 0.0 across batch_size={} vs noise_batch_size={}; non-batch-invariant candidates will have a zero KL threshold",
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
        FactLine::new("baseline_file", Some(io_ms))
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
        command: "logits record".to_owned(),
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

pub(super) struct ResolvedCheckPlan {
    pub(super) verified: VerifiedStepGraph,
    pub(super) profile: Option<ResolvedProfile>,
    pub(super) baseline_path: PathBuf,
    pub(super) baseline_sha256: Option<String>,
    pub(super) effective_kl: Option<f64>,
    pub(super) effective_batch_invariant: bool,
}

pub(super) fn resolve_check_plan(
    package: &dyn ModelPackage,
    args: &LogitsCheckArgs,
) -> Result<ResolvedCheckPlan, Diagnostic> {
    let (verified, profile) = resolve_target_graph(package, &args.target)?;

    let (baseline_path, baseline_sha256) = if let Some(ref explicit_path) = args.baseline {
        if args.tier.is_some() {
            return Err(Diagnostic::caller_api(
                "logits.check",
                "at most one of --baseline or --tier",
                "both provided",
                "cannot combine --baseline and --tier simultaneously",
            ));
        }
        (explicit_path.clone(), args.baseline_sha256.clone())
    } else if let Some(ref prof) = profile {
        let tier_str = args.tier.as_deref().unwrap_or("smoke");
        let tier = BaselineTier::parse(tier_str)?;
        let locked = prof.baselines.get(&tier).ok_or_else(|| {
            Diagnostic::verify(
                format!("profile.baselines.{tier}"),
                format!("frozen baseline entry for tier `{tier}` locked in reference profile"),
                "missing",
                "profile has no frozen baseline locked for the requested tier",
            )
        })?;
        if let Some(ref cli_sha) = args.baseline_sha256 {
            let normalized = cli_sha.trim().to_ascii_lowercase();
            if normalized != locked.sha256 {
                return Err(Diagnostic::caller_api(
                    "logits.check.baseline_sha256",
                    &locked.sha256,
                    normalized,
                    "--baseline-sha256 conflicts with the frozen baseline SHA-256 locked in the profile",
                ));
            }
        }
        (locked.path.clone(), Some(locked.sha256.clone()))
    } else {
        return Err(Diagnostic::caller_api(
            "logits.check",
            "--baseline <path.logits> or --profile <path.toml>",
            "neither provided",
            "logits check requires --baseline or --profile to select a frozen reference baseline",
        ));
    };

    let effective_batch_invariant =
        args.batch_invariant || profile.as_ref().is_some_and(|p| p.batch_invariant);
    let effective_kl = args
        .kl
        .or_else(|| profile.as_ref().and_then(|p| p.kl_budget));

    Ok(ResolvedCheckPlan {
        verified,
        profile,
        baseline_path,
        baseline_sha256,
        effective_kl,
        effective_batch_invariant,
    })
}

pub(super) fn exec_logits_check(
    bundle: &ModelRuntimeBundle,
    args: &LogitsCheckArgs,
    eager: bool,
    devices: &[i32],
    groups: &[String],
    start: Instant,
) -> Result<CommandReport, Diagnostic> {
    let plan = resolve_check_plan(bundle.package.as_ref(), args)?;
    let effective_topo = resolve_cli_topology(bundle, plan.verified.graph(), devices, groups)?;
    let (baseline, baseline_sha) =
        read_logits_baseline(&plan.baseline_path, plan.baseline_sha256.as_deref())?;

    eprintln!(
        "[veriengine] checking logits against {} ({} conversations, eager={eager})...",
        plan.baseline_path.display(),
        baseline.rows.len()
    );

    let eval_cfg = LogitsEvalConfig {
        batch_size: args.batch_size,
        kl_budget: plan.effective_kl,
    };
    let (eval_report, bi_rep_opt) = if let Some(topo) = effective_topo {
        let mut cluster =
            ClusterRunner::load_with_topology(bundle, Some(topo), Some(plan.verified), eager)?;
        let mut logits_runner = ClusterLogitsRunner::new(&mut cluster);
        run_logits_check_with_runner(
            &mut logits_runner,
            &baseline,
            &eval_cfg,
            plan.effective_batch_invariant,
        )?
    } else {
        let device = effective_single_device(bundle, devices);
        let mut side = load_gpu_model_runner_on_device(bundle, Some(plan.verified), eager, device)?;
        let mut logits_runner = GpuLogitsRunner::new(&mut side);
        run_logits_check_with_runner(
            &mut logits_runner,
            &baseline,
            &eval_cfg,
            plan.effective_batch_invariant,
        )?
    };

    let mut cmd_rep = logits_eval_command_report(eval_report, None);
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

    if let Some(bi_rep) = bi_rep_opt {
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

fn run_logits_check_with_runner<R: LogitsRunner>(
    logits_runner: &mut R,
    baseline: &veriengine_verify::LogitsBaseline,
    eval_cfg: &LogitsEvalConfig,
    check_batch_invariant: bool,
) -> Result<
    (
        veriengine_verify::LogitsEvalReport,
        Option<veriengine_verify::BatchInvariantReport>,
    ),
    Diagnostic,
> {
    let eval_report = evaluate_logits(logits_runner, baseline, eval_cfg)?;
    let bi_rep = if check_batch_invariant {
        let prompt_refs: Vec<&[u32]> = baseline.rows.iter().map(|r| r.prompt.as_slice()).collect();
        Some(evaluate_batch_invariant(
            logits_runner,
            &prompt_refs,
            &BatchInvariantConfig::default(),
        )?)
    } else {
        None
    };
    Ok((eval_report, bi_rep))
}
