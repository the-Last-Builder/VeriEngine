//! `makos record` subcommand implementation: Parquet e2e-logits baseline recording.

use std::path::{Path, PathBuf};
use std::time::Instant;

use makos_contract::ModelPackage;
use makos_opt::{ProfileKind, ResolvedProfile};
use makos_runtime::{GpuModelRunner, ModelRuntimeBundle};
use makos_step::VerifiedStepGraph;
use makos_verify::{
    CommandReport, CorpusTier, FactLine, RecordConfig, RecordSampling, Verdict, VerifyError,
    load_corpus_with_extra, record_baseline, write_baseline_parquet,
};

use crate::ModelTokenizer;
use crate::logits_runner::GpuLogitsRunner;

use super::RecordArgs;
use super::resolve::{corpus_tier_to_baseline_tier, profile_fact_line, resolve_command_graph};

pub(super) struct ResolvedRecordPlan {
    tier: CorpusTier,
    verified: VerifiedStepGraph,
    profile: Option<ResolvedProfile>,
    out_path: PathBuf,
}

pub(super) fn resolve_record_plan(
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

pub(super) fn exec_record(
    bundle: &ModelRuntimeBundle,
    tokenizer: &dyn ModelTokenizer,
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
        prompts.push(tokenizer.encode_conversation(&entry.messages)?);
    }

    eprintln!(
        "[makos] recording baseline: tier={} entries={} out={}",
        corpus.tier.as_str(),
        corpus.entries.len(),
        plan.out_path.display()
    );

    let load_t0 = Instant::now();
    let mut side = GpuModelRunner::load(bundle, Some(plan.verified), eager)?;
    let load_ms = load_t0.elapsed().as_millis() as u64;

    let rec_t0 = Instant::now();
    let mut logits_runner = GpuLogitsRunner::new(&mut side);
    let outcome = record_baseline(
        &mut logits_runner,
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
