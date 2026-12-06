//! Self-calibrated reference `e2e-logits` Parquet baseline recording.

use crate::corpus::Corpus;
use crate::error::VerifyError;
use crate::runner::{LogitsRunner, RecordSampling, TeacherForceItem};

use super::{
    LogitsBaseline, LogitsBaselineMeta, LogitsConversationRow, compute_step_kl_and_regret,
    mean_f64, ratio_cluster_se,
};

/// Configuration for [`record_baseline`].
#[derive(Clone, Debug, PartialEq)]
pub struct RecordConfig {
    pub top_k: usize,
    pub sampling: RecordSampling,
    /// Optional cap overriding each corpus entry's `max_output_tokens`.
    pub max_output_tokens_override: Option<usize>,
}

impl Default for RecordConfig {
    fn default() -> Self {
        Self {
            top_k: 20,
            sampling: RecordSampling::default(),
            max_output_tokens_override: None,
        }
    }
}

/// Result of recording a self-calibrated reference baseline.
#[derive(Clone, Debug, PartialEq)]
pub struct RecordOutcome {
    pub baseline: LogitsBaseline,
    pub total_steps: usize,
    pub noise_mean: f64,
    pub noise_se: f64,
    pub noise_max: f64,
}

/// Records a frozen reference `e2e-logits` baseline on `side` over pre-tokenized `prompts`
/// matching `corpus.entries`, then replays the exact recorded `(prompt, output)` tokens at
/// `noise_batch_size` to measure per-step self-calibrated rounding `noise`.
pub fn record_baseline(
    side: &mut dyn LogitsRunner,
    corpus: &Corpus,
    prompts: &[Vec<u32>],
    config: &RecordConfig,
) -> Result<RecordOutcome, VerifyError> {
    if corpus.entries.len() != prompts.len() {
        return Err(VerifyError::caller_api(
            "record_baseline.prompts",
            format!("{} tokenized prompts matching corpus", corpus.entries.len()),
            prompts.len().to_string(),
            "tokenized prompt count does not match corpus entry count",
        ));
    }
    if prompts.is_empty() {
        return Err(VerifyError::caller_api(
            "record_baseline.prompts",
            "at least 1 prompt",
            "0 prompts",
            "cannot record baseline from empty corpus",
        ));
    }
    if config.top_k == 0 {
        return Err(VerifyError::caller_api(
            "record_baseline.top_k",
            "top_k >= 1",
            "0",
            "top_k must be positive",
        ));
    }

    let vocab_size = side.vocab_size();
    let effective_k = config.top_k.min(vocab_size);
    let record_bs = config.sampling.record_batch_size.max(1).min(prompts.len());
    let noise_bs =
        choose_noise_batch_size(record_bs, config.sampling.noise_batch_size, prompts.len());

    let mut effective_sampling = config.sampling.clone();
    effective_sampling.record_batch_size = record_bs;
    effective_sampling.noise_batch_size = noise_bs;

    let prompt_slices: Vec<&[u32]> = prompts.iter().map(Vec::as_slice).collect();
    let max_outputs: Vec<usize> = corpus
        .entries
        .iter()
        .map(|entry| {
            config
                .max_output_tokens_override
                .unwrap_or(entry.max_output_tokens)
                .max(1)
        })
        .collect();

    // Primary pass: generate baseline trajectories at `record_bs`.
    let trajectories = side.generate_batch(
        &prompt_slices,
        &max_outputs,
        &effective_sampling,
        record_bs,
        effective_k,
    )?;
    if trajectories.len() != prompts.len() {
        return Err(VerifyError::cuda_driver(
            "LogitsRunner::generate_batch",
            format!("{} trajectories", prompts.len()),
            trajectories.len().to_string(),
            "side returned wrong trajectory count during record",
        ));
    }

    let mut raw_top_ids: Vec<Vec<Vec<u32>>> = Vec::with_capacity(trajectories.len());
    let mut raw_top_lps: Vec<Vec<Vec<f32>>> = Vec::with_capacity(trajectories.len());
    for (idx, traj) in trajectories.iter().enumerate() {
        if traj.output_tokens.is_empty() || traj.output_tokens.len() != traj.steps.len() {
            return Err(VerifyError::cuda_driver(
                format!("record_baseline.trajectory[{idx}]"),
                "non-empty trajectory with steps.len() == output_tokens.len()",
                format!(
                    "outputs={}, steps={}",
                    traj.output_tokens.len(),
                    traj.steps.len()
                ),
                "invalid trajectory returned by LogitsRunner::generate_batch",
            ));
        }
        let mut ids = Vec::with_capacity(traj.steps.len());
        let mut lps = Vec::with_capacity(traj.steps.len());
        for (s, step) in traj.steps.iter().enumerate() {
            if step.non_finite_count > 0 {
                return Err(VerifyError::cuda_driver(
                    format!("record_baseline.trajectory[{idx}].step[{s}]"),
                    "0 non-finite logits",
                    format!("{} non-finite logits", step.non_finite_count),
                    "reference model produced NaN/Inf logits during baseline recording",
                ));
            }
            ids.push(step.top_ids.clone());
            lps.push(step.top_logprobs.clone());
        }
        raw_top_ids.push(ids);
        raw_top_lps.push(lps);
    }

    // Self-calibration pass: teacher-force exact baseline tokens at `noise_bs`.
    let tf_items: Vec<TeacherForceItem<'_>> = (0..prompts.len())
        .map(|i| TeacherForceItem {
            prompt: &prompts[i],
            output: &trajectories[i].output_tokens,
            reference_top_ids: &raw_top_ids[i],
        })
        .collect();

    let noise_results = side.teacher_force_batch(&tf_items, noise_bs, effective_k)?;
    if noise_results.len() != prompts.len() {
        return Err(VerifyError::cuda_driver(
            "LogitsRunner::teacher_force_batch",
            format!("{} teacher-force results", prompts.len()),
            noise_results.len().to_string(),
            "side returned wrong result count during self-calibrated noise replay",
        ));
    }

    let mut rows = Vec::with_capacity(prompts.len());
    let mut all_step_noise: Vec<f64> = Vec::new();
    let mut conv_noise_clusters: Vec<(f64, usize)> = Vec::with_capacity(prompts.len());

    for idx in 0..prompts.len() {
        let traj = &trajectories[idx];
        let noise_res = &noise_results[idx];
        if noise_res.steps.len() != traj.steps.len() {
            return Err(VerifyError::cuda_driver(
                format!("record_baseline.noise_replay[{idx}]"),
                format!("{} steps", traj.steps.len()),
                noise_res.steps.len().to_string(),
                "noise replay step count mismatch",
            ));
        }

        let mut row_noise = Vec::with_capacity(traj.steps.len());
        let mut row_sum = 0.0f64;
        for s in 0..traj.steps.len() {
            let nstep = &noise_res.steps[s];
            if nstep.non_finite_count > 0 {
                return Err(VerifyError::cuda_driver(
                    format!("record_baseline.noise_replay[{idx}].step[{s}]"),
                    "0 non-finite logits",
                    format!("{} non-finite logits", nstep.non_finite_count),
                    "reference model produced NaN/Inf logits during noise self-calibration",
                ));
            }
            let (kl, _) = compute_step_kl_and_regret(&traj.steps[s], nstep)?;
            if !kl.is_finite() {
                return Err(VerifyError::cuda_driver(
                    format!("record_baseline.noise_replay[{idx}].step[{s}]"),
                    "finite KL divergence",
                    format!("{kl}"),
                    "reference model produced non-finite logprobs during noise self-calibration",
                ));
            }
            row_noise.push(kl as f32);
            all_step_noise.push(kl);
            row_sum += kl;
        }
        conv_noise_clusters.push((row_sum, traj.steps.len()));

        rows.push(LogitsConversationRow {
            source: corpus.entries[idx].id.clone(),
            prompt: prompts[idx].clone(),
            output: traj.output_tokens.clone(),
            top_ids: raw_top_ids[idx].clone(),
            top_logprobs: raw_top_lps[idx].clone(),
            noise: Some(row_noise),
        });
    }

    let total_steps = all_step_noise.len();
    let noise_mean = mean_f64(&all_step_noise);
    let noise_se = ratio_cluster_se(&conv_noise_clusters, &all_step_noise);
    let noise_max = all_step_noise.iter().copied().fold(0.0f64, f64::max);

    let baseline = LogitsBaseline {
        meta: LogitsBaselineMeta {
            manifest_sha256: side.manifest_sha256().to_owned(),
            corpus_tier: corpus.tier,
            corpus_sha256: corpus.sha256.clone(),
            top_k: effective_k,
            vocab_size,
            sampling: effective_sampling,
        },
        rows,
    };
    baseline.validate()?;

    Ok(RecordOutcome {
        baseline,
        total_steps,
        noise_mean,
        noise_se,
        noise_max,
    })
}

fn choose_noise_batch_size(
    record_bs: usize,
    requested_noise_bs: usize,
    total_items: usize,
) -> usize {
    let clamped = requested_noise_bs.max(1).min(total_items.max(1));
    if clamped != record_bs || total_items < 2 {
        return clamped;
    }
    if record_bs > 1 {
        (record_bs / 2).max(1)
    } else {
        2.min(total_items)
    }
}
