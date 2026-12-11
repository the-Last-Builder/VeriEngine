//! `makos test` subcommand implementation: e2e-logits and batch-invariance evaluation.

use std::path::PathBuf;
use std::time::Instant;

use makos_contract::ModelPackage;
use makos_opt::{BaselineTier, ResolvedProfile};
use makos_runtime::{GpuModelRunner, ModelRuntimeBundle};
use makos_step::VerifiedStepGraph;
use makos_verify::{
    BatchInvariantConfig, CommandReport, E2eEvalConfig, FactLine, Verdict, VerifyError,
    evaluate_batch_invariant, evaluate_e2e_logits, read_baseline_parquet,
};

use crate::logits_runner::GpuLogitsRunner;

use super::TestArgs;
use super::resolve::{profile_fact_line, resolve_command_graph};

pub(super) struct ResolvedTestPlan {
    pub(super) verified: VerifiedStepGraph,
    pub(super) profile: Option<ResolvedProfile>,
    pub(super) baseline_path: PathBuf,
    pub(super) baseline_sha256: Option<String>,
    pub(super) effective_kl: Option<f64>,
    pub(super) effective_batch_invariant: bool,
}

pub(super) fn resolve_test_plan(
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
        let tier = BaselineTier::parse(tier_str)?;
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

pub(super) fn exec_test(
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

    let mut side = GpuModelRunner::load(bundle, Some(plan.verified), eager)?;
    let mut logits_runner = GpuLogitsRunner::new(&mut side);
    let eval_report = evaluate_e2e_logits(
        &mut logits_runner,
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
        let bi_rep = evaluate_batch_invariant(
            &mut logits_runner,
            &prompt_refs,
            &BatchInvariantConfig::default(),
        )?;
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
