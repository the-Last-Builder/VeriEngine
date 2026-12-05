//! Self-calibrated `e2e-logits` recording, KL / SE / flip-regret scoring, and
//! strict bit-identical `batch_invariant` verification.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::corpus::{Corpus, CorpusTier};
use crate::error::VerifyError;
use crate::report::{CommandReport, FactLine, Verdict};
use crate::side::{LogitsSide, RecordSampling, TeacherForceItem, TeacherForceStep, TopKStep};

const TAIL_MASS_EPS: f64 = 1e-6;
const CAND_TAIL_FLOOR: f64 = 1e-30;
const TOP_WORST_FLIPS_LIMIT: usize = 10;

/// Metadata embedded in every frozen `e2e-logits` Parquet baseline.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LogitsBaselineMeta {
    pub manifest_sha256: String,
    pub corpus_tier: CorpusTier,
    pub corpus_sha256: String,
    pub top_k: usize,
    pub vocab_size: usize,
    pub sampling: RecordSampling,
}

/// One recorded conversation row inside a frozen `e2e-logits` Parquet baseline.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LogitsConversationRow {
    pub source: String,
    pub prompt: Vec<u32>,
    pub output: Vec<u32>,
    pub top_ids: Vec<Vec<u32>>,
    pub top_logprobs: Vec<Vec<f32>>,
    pub noise: Option<Vec<f32>>,
}

/// Complete frozen `e2e-logits` baseline across a corpus.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LogitsBaseline {
    pub meta: LogitsBaselineMeta,
    pub rows: Vec<LogitsConversationRow>,
}

impl LogitsBaseline {
    /// Validates all structural and numerical invariants of this baseline in a single pass,
    /// collecting all violations rather than stopping at the first error.
    pub fn validate(&self) -> Result<(), VerifyError> {
        let mut errors: Vec<String> = Vec::new();
        if self.meta.top_k == 0 {
            errors.push("baseline.meta.top_k: expected >= 1, got 0".to_owned());
        }
        if self.meta.vocab_size == 0 {
            errors.push("baseline.meta.vocab_size: expected >= 1, got 0".to_owned());
        }
        if self.rows.is_empty() {
            errors.push("baseline.rows: expected >= 1 conversation row, got 0".to_owned());
        }
        let expected_k = self.meta.top_k.min(self.meta.vocab_size);
        for (idx, row) in self.rows.iter().enumerate() {
            if row.source.trim().is_empty() {
                errors.push(format!("baseline.rows[{idx}].source: must not be empty"));
            }
            if row.prompt.is_empty() {
                errors.push(format!("baseline.rows[{idx}].prompt: must not be empty"));
            }
            if row.output.is_empty() {
                errors.push(format!("baseline.rows[{idx}].output: must not be empty"));
            }
            let steps = row.output.len();
            if row.top_ids.len() != steps || row.top_logprobs.len() != steps {
                errors.push(format!(
                    "baseline.rows[{idx}]: expected top_ids/top_logprobs len == output.len() ({steps}), got ids={}, logprobs={}",
                    row.top_ids.len(),
                    row.top_logprobs.len()
                ));
            }
            if let Some(ref noise) = row.noise {
                if noise.len() != steps {
                    errors.push(format!(
                        "baseline.rows[{idx}].noise: expected len == {steps}, got {}",
                        noise.len()
                    ));
                }
                for (s, &n) in noise.iter().enumerate() {
                    if !n.is_finite() || n < 0.0 {
                        errors.push(format!(
                            "baseline.rows[{idx}].noise[{s}]: expected finite >= 0, got {n}"
                        ));
                    }
                }
            }
            let check_steps = steps.min(row.top_ids.len()).min(row.top_logprobs.len());
            for s in 0..check_steps {
                if row.top_ids[s].len() != expected_k || row.top_logprobs[s].len() != expected_k {
                    errors.push(format!(
                        "baseline.rows[{idx}].step[{s}]: expected {expected_k} top-k entries, got ids={}, logprobs={}",
                        row.top_ids[s].len(),
                        row.top_logprobs[s].len()
                    ));
                }
                let mut seen_ids = BTreeSet::new();
                let mut prev_lp: Option<f32> = None;
                for (&id, &lp) in row.top_ids[s].iter().zip(row.top_logprobs[s].iter()) {
                    if self.meta.vocab_size > 0 && (id as usize) >= self.meta.vocab_size {
                        errors.push(format!(
                            "baseline.rows[{idx}].top_ids[{s}]: token id {id} >= vocab_size ({})",
                            self.meta.vocab_size
                        ));
                    }
                    if !seen_ids.insert(id) {
                        errors.push(format!(
                            "baseline.rows[{idx}].top_ids[{s}]: duplicate token id {id}"
                        ));
                    }
                    if !lp.is_finite() || lp > 1e-3 {
                        errors.push(format!(
                            "baseline.rows[{idx}].top_logprobs[{s}]: invalid logprob {lp}"
                        ));
                    } else if let Some(prev) = prev_lp
                        && lp > prev + 1e-5
                    {
                        errors.push(format!(
                            "baseline.rows[{idx}].top_logprobs[{s}]: logprobs not sorted descending ({prev} followed by {lp})"
                        ));
                    }
                    if lp.is_finite() {
                        prev_lp = Some(lp);
                    }
                }
            }
        }
        if !errors.is_empty() {
            let count = errors.len();
            let preview = errors.into_iter().take(16).collect::<Vec<_>>().join("; ");
            return Err(VerifyError::verify(
                "baseline",
                "0 validation errors",
                format!("{count} validation errors"),
                preview,
            ));
        }
        Ok(())
    }
}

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
    side: &mut dyn LogitsSide,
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
            "LogitsSide::generate_batch",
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
                "invalid trajectory returned by LogitsSide::generate_batch",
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
            "LogitsSide::teacher_force_batch",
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

/// Configuration for [`evaluate_e2e_logits`].
#[derive(Clone, Debug, PartialEq)]
pub struct E2eEvalConfig {
    /// Batch size for candidate teacher-forcing replay.
    pub batch_size: usize,
    /// Optional explicit KL divergence budget (nats) for cross-precision trade-offs.
    /// When `None`, enforces the self-calibrated same-precision gate `mean_kl <= noise + 3 * SE`.
    pub kl_budget: Option<f64>,
}

impl Default for E2eEvalConfig {
    fn default() -> Self {
        Self {
            batch_size: 4,
            kl_budget: None,
        }
    }
}

/// Aggregated statistics for one context-depth or generation-step bucket.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BucketStats {
    pub label: String,
    pub steps: usize,
    pub mean_kl: f64,
    pub p95_kl: f64,
    pub max_kl: f64,
    pub flips: usize,
    pub flip_rate: f64,
}

/// Detailed record of one top-1 prediction flip ranked by flip regret (nats).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FlipRecord {
    pub source: String,
    pub step_index: usize,
    pub context_len: usize,
    pub baseline_top1: u32,
    pub candidate_top1: u32,
    pub baseline_top1_logprob: f32,
    pub candidate_top1_logprob: f32,
    pub regret_nats: f64,
    pub outside_baseline_topk: bool,
}

/// Summary of top-1 prediction flips and their severity in nats.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FlipRegretSummary {
    pub total_steps: usize,
    pub total_flips: usize,
    pub flip_rate: f64,
    pub mean_regret_nats: f64,
    pub p95_regret_nats: f64,
    pub max_regret_nats: f64,
    pub worst_flips: Vec<FlipRecord>,
}

/// Complete numerical evaluation report returned by [`evaluate_e2e_logits`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct E2eEvalReport {
    pub verdict: Verdict,
    pub candidate_manifest_sha256: String,
    pub baseline_manifest_sha256: String,
    pub corpus_tier: CorpusTier,
    pub corpus_sha256: String,
    pub conversations: usize,
    pub total_steps: usize,
    pub non_finite_steps: usize,
    pub mean_kl: f64,
    pub candidate_se: f64,
    pub p95_kl: f64,
    pub max_kl: f64,
    pub baseline_noise_mean: Option<f64>,
    pub baseline_noise_se: Option<f64>,
    pub combined_se: f64,
    pub threshold_kl: f64,
    pub explicit_kl_budget: Option<f64>,
    pub by_context_depth: Vec<BucketStats>,
    pub by_step_index: Vec<BucketStats>,
    pub flip_regret: FlipRegretSummary,
}

impl E2eEvalReport {
    /// Formats this evaluation report into the unified CLI [`CommandReport`].
    pub fn into_command_report(self, total_duration_ms: Option<u64>) -> CommandReport {
        let mode = if self.explicit_kl_budget.is_some() {
            "explicit_budget"
        } else {
            "self_calibrated"
        };
        let mut facts = vec![
            FactLine::new("baseline", None)
                .field("tier", self.corpus_tier.as_str())
                .field("conversations", self.conversations)
                .field("steps", self.total_steps)
                .field(
                    "corpus_sha",
                    &self.corpus_sha256[..12.min(self.corpus_sha256.len())],
                ),
            FactLine::new("e2e_kl", None)
                .field("mode", mode)
                .field("mean_kl", format!("{:.6e}", self.mean_kl))
                .field("se", format!("{:.6e}", self.combined_se))
                .field("threshold", format!("{:.6e}", self.threshold_kl))
                .field("p95_kl", format!("{:.6e}", self.p95_kl))
                .field("max_kl", format!("{:.6e}", self.max_kl))
                .field("non_finite", self.non_finite_steps),
            FactLine::new("flip_regret", None)
                .field("flips", self.flip_regret.total_flips)
                .field("flip_rate", format!("{:.4}", self.flip_regret.flip_rate))
                .field(
                    "mean_nats",
                    format!("{:.6e}", self.flip_regret.mean_regret_nats),
                )
                .field(
                    "p95_nats",
                    format!("{:.6e}", self.flip_regret.p95_regret_nats),
                )
                .field(
                    "max_nats",
                    format!("{:.6e}", self.flip_regret.max_regret_nats),
                ),
        ];

        for b in &self.by_context_depth {
            facts.push(
                FactLine::new("context_bucket", None)
                    .field("range", &b.label)
                    .field("steps", b.steps)
                    .field("mean_kl", format!("{:.6e}", b.mean_kl))
                    .field("p95_kl", format!("{:.6e}", b.p95_kl))
                    .field("flips", b.flips),
            );
        }
        for b in &self.by_step_index {
            facts.push(
                FactLine::new("step_bucket", None)
                    .field("range", &b.label)
                    .field("steps", b.steps)
                    .field("mean_kl", format!("{:.6e}", b.mean_kl))
                    .field("p95_kl", format!("{:.6e}", b.p95_kl))
                    .field("flips", b.flips),
            );
        }

        let summary = if self.non_finite_steps > 0 {
            format!(
                "non_finite_steps={} (NaN/Inf detected)",
                self.non_finite_steps
            )
        } else if self.verdict == Verdict::Pass {
            format!(
                "mean_kl={:.6e} <= threshold={:.6e} (flips={}/{}, max_regret={:.4} nats)",
                self.mean_kl,
                self.threshold_kl,
                self.flip_regret.total_flips,
                self.total_steps,
                self.flip_regret.max_regret_nats
            )
        } else {
            format!(
                "mean_kl={:.6e} > threshold={:.6e} (flips={}/{}, max_regret={:.4} nats)",
                self.mean_kl,
                self.threshold_kl,
                self.flip_regret.total_flips,
                self.total_steps,
                self.flip_regret.max_regret_nats
            )
        };

        let verdict = self.verdict;
        let details = serde_json::to_value(&self).unwrap_or(serde_json::Value::Null);
        CommandReport {
            command: "test".to_owned(),
            verdict,
            summary,
            facts,
            total_duration_ms,
            details,
        }
    }
}

/// Evaluates candidate `side` via teacher-forcing against frozen `baseline`.
pub fn evaluate_e2e_logits(
    side: &mut dyn LogitsSide,
    baseline: &LogitsBaseline,
    config: &E2eEvalConfig,
) -> Result<E2eEvalReport, VerifyError> {
    baseline.validate()?;
    if side.vocab_size() != baseline.meta.vocab_size {
        return Err(VerifyError::verify(
            "e2e_logits.vocab_size",
            baseline.meta.vocab_size.to_string(),
            side.vocab_size().to_string(),
            "candidate vocab_size does not match frozen baseline",
        ));
    }
    if let Some(budget) = config.kl_budget
        && (!budget.is_finite() || budget < 0.0)
    {
        return Err(VerifyError::caller_api(
            "e2e_logits.kl_budget",
            "finite non-negative KL budget",
            budget.to_string(),
            "invalid explicit --kl budget",
        ));
    }

    // Validate noise availability when running in same-precision self-calibrated mode.
    let mut all_noise: Vec<f64> = Vec::new();
    let mut conv_noise_clusters: Vec<(f64, usize)> = Vec::new();
    let mut has_all_noise = true;
    for row in &baseline.rows {
        if let Some(ref noise) = row.noise {
            let mut sum = 0.0f64;
            for &n in noise {
                let v = f64::from(n);
                all_noise.push(v);
                sum += v;
            }
            conv_noise_clusters.push((sum, noise.len()));
        } else {
            has_all_noise = false;
        }
    }
    if config.kl_budget.is_none() && !has_all_noise {
        return Err(VerifyError::verify(
            "baseline.noise",
            "self-calibrated noise column on every row (or explicit --kl budget)",
            "missing noise values",
            "cannot run self-calibrated same-precision gate without baseline noise",
        ));
    }

    let tf_items: Vec<TeacherForceItem<'_>> = baseline
        .rows
        .iter()
        .map(|row| TeacherForceItem {
            prompt: &row.prompt,
            output: &row.output,
            reference_top_ids: &row.top_ids,
        })
        .collect();

    let eval_bs = config.batch_size.max(1).min(tf_items.len());
    let results = side.teacher_force_batch(&tf_items, eval_bs, baseline.meta.top_k)?;
    if results.len() != baseline.rows.len() {
        return Err(VerifyError::cuda_driver(
            "LogitsSide::teacher_force_batch",
            format!("{} results", baseline.rows.len()),
            results.len().to_string(),
            "candidate returned unexpected conversation count during teacher-forcing",
        ));
    }

    let mut all_kls: Vec<f64> = Vec::new();
    let mut conv_kl_clusters: Vec<(f64, usize)> = Vec::with_capacity(baseline.rows.len());
    let mut non_finite_steps = 0usize;
    let mut flips: Vec<FlipRecord> = Vec::new();

    let mut ctx_buckets: BTreeMap<usize, (&'static str, Vec<f64>, usize)> = BTreeMap::new();
    let mut step_buckets: BTreeMap<usize, (&'static str, Vec<f64>, usize)> = BTreeMap::new();

    for (row_idx, (row, cand_res)) in baseline.rows.iter().zip(results.iter()).enumerate() {
        if cand_res.steps.len() != row.output.len() {
            return Err(VerifyError::cuda_driver(
                format!("evaluate_e2e_logits.row[{row_idx}]"),
                format!("{} steps", row.output.len()),
                cand_res.steps.len().to_string(),
                "candidate teacher-forcing step count does not match baseline",
            ));
        }
        let mut row_kl_sum = 0.0f64;
        let mut row_finite_steps = 0usize;

        for step_idx in 0..row.output.len() {
            let context_len = row.prompt.len() + step_idx;
            let base_step = TopKStep {
                top_ids: row.top_ids[step_idx].clone(),
                top_logprobs: row.top_logprobs[step_idx].clone(),
                non_finite_count: 0,
            };
            let cand_step = &cand_res.steps[step_idx];
            if cand_step.non_finite_count > 0 {
                non_finite_steps += 1;
                continue;
            }
            let (kl, flip_opt) = compute_step_kl_and_regret(&base_step, cand_step)?;
            if !kl.is_finite() {
                non_finite_steps += 1;
                continue;
            }
            all_kls.push(kl);
            row_kl_sum += kl;
            row_finite_steps += 1;

            let flipped = flip_opt.is_some();
            if let Some((regret_nats, outside_baseline_topk)) = flip_opt {
                flips.push(FlipRecord {
                    source: row.source.clone(),
                    step_index: step_idx,
                    context_len,
                    baseline_top1: base_step.top_ids[0],
                    candidate_top1: cand_step.top_ids[0],
                    baseline_top1_logprob: base_step.top_logprobs[0],
                    candidate_top1_logprob: cand_step.top_logprobs[0],
                    regret_nats,
                    outside_baseline_topk,
                });
            }

            let (ckey, clabel) = context_depth_bucket(context_len);
            let centry = ctx_buckets
                .entry(ckey)
                .or_insert_with(|| (clabel, Vec::new(), 0));
            centry.1.push(kl);
            if flipped {
                centry.2 += 1;
            }

            let (skey, slabel) = generation_step_bucket(step_idx);
            let sentry = step_buckets
                .entry(skey)
                .or_insert_with(|| (slabel, Vec::new(), 0));
            sentry.1.push(kl);
            if flipped {
                sentry.2 += 1;
            }
        }

        if row_finite_steps > 0 {
            conv_kl_clusters.push((row_kl_sum, row_finite_steps));
        }
    }

    let total_steps = all_kls.len() + non_finite_steps;
    let mean_kl = if all_kls.is_empty() {
        f64::NAN
    } else {
        mean_f64(&all_kls)
    };
    let candidate_se = ratio_cluster_se(&conv_kl_clusters, &all_kls);
    let p95_kl = percentile_f64(&all_kls, 0.95);
    let max_kl = all_kls.iter().copied().fold(0.0f64, f64::max);

    let (baseline_noise_mean, baseline_noise_se) = if has_all_noise {
        (
            Some(mean_f64(&all_noise)),
            Some(ratio_cluster_se(&conv_noise_clusters, &all_noise)),
        )
    } else {
        (None, None)
    };

    // Under H0 (equivalent same-precision candidate), candidate SE is at most baseline noise SE.
    // Clamping candidate SE at `noise_se_val` prevents a candidate with localized high-KL
    // regressions from inflating its own pass threshold.
    let noise_se_val = baseline_noise_se.unwrap_or(0.0);
    let capped_cand_se = candidate_se.min(noise_se_val);
    let combined_se = (capped_cand_se * capped_cand_se + noise_se_val * noise_se_val).sqrt();
    let threshold_kl = match config.kl_budget {
        Some(budget) => budget,
        None => baseline_noise_mean.unwrap_or(0.0) + 3.0 * combined_se,
    };

    let verdict = if non_finite_steps > 0 || !mean_kl.is_finite() {
        Verdict::Fail
    } else if mean_kl <= threshold_kl {
        Verdict::Pass
    } else {
        Verdict::Fail
    };

    let by_context_depth = ctx_buckets
        .into_values()
        .map(|(label, kls, flip_count)| build_bucket_stats(label, &kls, flip_count))
        .collect();
    let by_step_index = step_buckets
        .into_values()
        .map(|(label, kls, flip_count)| build_bucket_stats(label, &kls, flip_count))
        .collect();

    flips.sort_by(|a, b| {
        b.regret_nats
            .total_cmp(&a.regret_nats)
            .then_with(|| a.source.cmp(&b.source))
            .then_with(|| a.step_index.cmp(&b.step_index))
    });
    let regrets: Vec<f64> = flips.iter().map(|f| f.regret_nats).collect();
    let flip_regret = FlipRegretSummary {
        total_steps,
        total_flips: flips.len(),
        flip_rate: if total_steps == 0 {
            0.0
        } else {
            (flips.len() as f64) / (total_steps as f64)
        },
        mean_regret_nats: mean_f64(&regrets),
        p95_regret_nats: percentile_f64(&regrets, 0.95),
        max_regret_nats: regrets.iter().copied().fold(0.0f64, f64::max),
        worst_flips: flips.into_iter().take(TOP_WORST_FLIPS_LIMIT).collect(),
    };

    Ok(E2eEvalReport {
        verdict,
        candidate_manifest_sha256: side.manifest_sha256().to_owned(),
        baseline_manifest_sha256: baseline.meta.manifest_sha256.clone(),
        corpus_tier: baseline.meta.corpus_tier,
        corpus_sha256: baseline.meta.corpus_sha256.clone(),
        conversations: baseline.rows.len(),
        total_steps,
        non_finite_steps,
        mean_kl,
        candidate_se,
        p95_kl,
        max_kl,
        baseline_noise_mean,
        baseline_noise_se,
        combined_se,
        threshold_kl,
        explicit_kl_budget: config.kl_budget,
        by_context_depth,
        by_step_index,
        flip_regret,
    })
}

/// Configuration for the strict bit-identical `batch_invariant` verification gate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchInvariantConfig {
    /// Maximum number of prompts checked across `bs=1`, batched, and reversed-batch replays.
    pub max_prompts: usize,
    /// Multi-sequence batch size tested against `bs=1`.
    pub mixed_batch_size: usize,
}

impl Default for BatchInvariantConfig {
    fn default() -> Self {
        Self {
            max_prompts: 8,
            mixed_batch_size: 4,
        }
    }
}

/// Report produced by [`evaluate_batch_invariant`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BatchInvariantReport {
    pub verdict: Verdict,
    pub prompts_checked: usize,
    pub mixed_batch_size: usize,
    pub mismatch_elements_mixed: usize,
    pub mismatch_elements_reversed: usize,
    pub max_abs_diff_mixed: f32,
    pub max_abs_diff_reversed: f32,
    pub step_mismatch_elements_mixed: usize,
    pub step_mismatch_elements_reversed: usize,
    pub step_max_abs_diff_mixed: f32,
    pub step_max_abs_diff_reversed: f32,
}

/// Verifies that raw `f32` logits are strictly bit-identical (`to_bits()` equality, `noise == 0`)
/// across `bs = 1`, `bs = mixed_batch_size`, and reversed-order `bs = mixed_batch_size` on both
/// multi-token prompt ingestion and single-token autoregressive step paths.
pub fn evaluate_batch_invariant(
    side: &mut dyn LogitsSide,
    prompts: &[&[u32]],
    config: &BatchInvariantConfig,
) -> Result<BatchInvariantReport, VerifyError> {
    if prompts.len() < 2 {
        return Err(VerifyError::caller_api(
            "evaluate_batch_invariant.prompts",
            "at least 2 prompts to test batch invariance",
            prompts.len().to_string(),
            "batch_invariant gate requires at least two prompts",
        ));
    }
    let count = prompts.len().min(config.max_prompts.max(2));
    // Stratify selection across prompt lengths (shortest through longest) and interleave short
    // and long prompts so every `mixed_batch_size` window exercises variable-length mixing.
    let mut by_len: Vec<usize> = (0..prompts.len()).collect();
    by_len.sort_by_key(|&i| (prompts[i].len(), i));
    let sampled: Vec<&[u32]> = if count == prompts.len() {
        by_len.iter().map(|&i| prompts[i]).collect()
    } else {
        (0..count)
            .map(|k| {
                let pos = k * (by_len.len() - 1) / (count - 1);
                prompts[by_len[pos]]
            })
            .collect()
    };
    let mut selected: Vec<&[u32]> = Vec::with_capacity(count);
    let mut lo = 0usize;
    let mut hi = sampled.len();
    while lo < hi {
        selected.push(sampled[lo]);
        lo += 1;
        if lo < hi {
            hi -= 1;
            selected.push(sampled[hi]);
        }
    }
    let slice = selected.as_slice();
    let mixed_bs = config.mixed_batch_size.max(2).min(count);

    let bs1_logits = side.eval_raw_logits_batch(slice, 1)?;
    let mixed_logits = side.eval_raw_logits_batch(slice, mixed_bs)?;
    let reversed_prompts: Vec<&[u32]> = slice.iter().copied().rev().collect();
    let mut rev_logits = side.eval_raw_logits_batch(&reversed_prompts, mixed_bs)?;
    rev_logits.reverse();

    if bs1_logits.len() != count || mixed_logits.len() != count || rev_logits.len() != count {
        return Err(VerifyError::cuda_driver(
            "LogitsSide::eval_raw_logits_batch",
            format!("{count} logits rows"),
            format!(
                "bs1={}, mixed={}, rev={}",
                bs1_logits.len(),
                mixed_logits.len(),
                rev_logits.len()
            ),
            "batch_invariant replay returned unexpected row count",
        ));
    }

    let (mismatch_elements_mixed, max_abs_diff_mixed) =
        compare_raw_logits_exact(&bs1_logits, &mixed_logits)?;
    let (mismatch_elements_reversed, max_abs_diff_reversed) =
        compare_raw_logits_exact(&bs1_logits, &rev_logits)?;

    let step_items: Vec<(&[u32], u32)> = slice
        .iter()
        .zip(bs1_logits.iter())
        .map(|(&p, logits)| (p, argmax_token_id(logits)))
        .collect();
    let step_bs1_logits = side.eval_step_raw_logits_batch(&step_items, 1)?;
    let step_mixed_logits = side.eval_step_raw_logits_batch(&step_items, mixed_bs)?;
    let step_rev_items: Vec<(&[u32], u32)> = step_items.iter().copied().rev().collect();
    let mut step_rev_logits = side.eval_step_raw_logits_batch(&step_rev_items, mixed_bs)?;
    step_rev_logits.reverse();

    if step_bs1_logits.len() != count
        || step_mixed_logits.len() != count
        || step_rev_logits.len() != count
    {
        return Err(VerifyError::cuda_driver(
            "LogitsSide::eval_step_raw_logits_batch",
            format!("{count} logits rows"),
            format!(
                "bs1={}, mixed={}, rev={}",
                step_bs1_logits.len(),
                step_mixed_logits.len(),
                step_rev_logits.len()
            ),
            "batch_invariant single-token step replay returned unexpected row count",
        ));
    }

    let (step_mismatch_elements_mixed, step_max_abs_diff_mixed) =
        compare_raw_logits_exact(&step_bs1_logits, &step_mixed_logits)?;
    let (step_mismatch_elements_reversed, step_max_abs_diff_reversed) =
        compare_raw_logits_exact(&step_bs1_logits, &step_rev_logits)?;

    let verdict = if mismatch_elements_mixed == 0
        && mismatch_elements_reversed == 0
        && step_mismatch_elements_mixed == 0
        && step_mismatch_elements_reversed == 0
    {
        Verdict::Pass
    } else {
        Verdict::Fail
    };

    Ok(BatchInvariantReport {
        verdict,
        prompts_checked: count,
        mixed_batch_size: mixed_bs,
        mismatch_elements_mixed,
        mismatch_elements_reversed,
        max_abs_diff_mixed,
        max_abs_diff_reversed,
        step_mismatch_elements_mixed,
        step_mismatch_elements_reversed,
        step_max_abs_diff_mixed,
        step_max_abs_diff_reversed,
    })
}

fn argmax_token_id(logits: &[f32]) -> u32 {
    let mut best_id = 0u32;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if v.is_finite() && v > best_val {
            best_val = v;
            best_id = idx as u32;
        }
    }
    best_id
}

/// Computes exact `(K + 1)`-bucket KL divergence `KL(baseline || candidate)` in `f64` and
/// optional flip regret `(regret_nats, outside_baseline_topk)` when top-1 predictions differ.
pub fn compute_step_kl_and_regret(
    baseline: &TopKStep,
    candidate: &TeacherForceStep,
) -> Result<(f64, Option<(f64, bool)>), VerifyError> {
    if baseline.top_ids.is_empty()
        || baseline.top_ids.len() != baseline.top_logprobs.len()
        || candidate.aligned_logprobs.len() != baseline.top_ids.len()
        || candidate.top_ids.is_empty()
    {
        return Err(VerifyError::verify(
            "compute_step_kl_and_regret",
            "aligned non-empty top-k vectors",
            format!(
                "base_ids={}, base_lps={}, cand_aligned={}, cand_ids={}",
                baseline.top_ids.len(),
                baseline.top_logprobs.len(),
                candidate.aligned_logprobs.len(),
                candidate.top_ids.len()
            ),
            "mismatched top-k vectors when computing KL divergence",
        ));
    }

    let mut all_equal = true;
    let mut base_mass = 0.0f64;
    let mut cand_mass_f32 = 0.0f64;
    let mut kl = 0.0f64;
    for (&base_lp_f32, &cand_lp_f32) in baseline
        .top_logprobs
        .iter()
        .zip(candidate.aligned_logprobs.iter())
    {
        let base_lp = f64::from(base_lp_f32);
        let cand_lp = f64::from(cand_lp_f32);
        if !base_lp.is_finite() || !cand_lp.is_finite() {
            return Ok((f64::NAN, None));
        }
        if base_lp_f32.to_bits() != cand_lp_f32.to_bits() {
            all_equal = false;
        }
        let p = base_lp.exp();
        let q = cand_lp.exp();
        base_mass += p;
        cand_mass_f32 += q;
        kl += p * (base_lp - cand_lp);
    }

    let base_tail = (1.0 - base_mass).max(0.0);
    if all_equal {
        kl = 0.0;
    } else if base_tail > TAIL_MASS_EPS {
        let cand_mass = if candidate.aligned_mass.is_finite() && candidate.aligned_mass > 0.0 {
            candidate.aligned_mass
        } else {
            cand_mass_f32
        };
        let cand_tail = (1.0 - cand_mass).max(CAND_TAIL_FLOOR);
        kl += base_tail * (base_tail.ln() - cand_tail.ln());
    }
    if kl < 0.0 {
        kl = 0.0;
    }

    let base_top1 = baseline.top_ids[0];
    let cand_top1 = candidate.top_ids[0];
    let flip = if base_top1 == cand_top1 {
        None
    } else {
        let base_best_lp = f64::from(baseline.top_logprobs[0]);
        if let Some(pos) = baseline.top_ids.iter().position(|&id| id == cand_top1) {
            let regret = (base_best_lp - f64::from(baseline.top_logprobs[pos])).max(0.0);
            Some((regret, false))
        } else {
            let kth_lp = baseline
                .top_logprobs
                .last()
                .map(|&v| f64::from(v))
                .unwrap_or(base_best_lp);
            let tail_lp = if base_tail > CAND_TAIL_FLOOR {
                base_tail.ln()
            } else {
                CAND_TAIL_FLOOR.ln()
            };
            let upper_bound_lp = kth_lp.min(tail_lp);
            let regret = (base_best_lp - upper_bound_lp).max(0.0);
            Some((regret, true))
        }
    };

    Ok((kl, flip))
}

fn compare_raw_logits_exact(
    lhs: &[Vec<f32>],
    rhs: &[Vec<f32>],
) -> Result<(usize, f32), VerifyError> {
    let mut mismatches = 0usize;
    let mut max_abs = 0.0f32;
    for (row_idx, (a, b)) in lhs.iter().zip(rhs.iter()).enumerate() {
        if a.len() != b.len() {
            return Err(VerifyError::verify(
                format!("batch_invariant.row[{row_idx}]"),
                format!("len == {}", a.len()),
                b.len().to_string(),
                "raw logits row length mismatch across batch sizes",
            ));
        }
        for (&x, &y) in a.iter().zip(b.iter()) {
            if x.to_bits() != y.to_bits() {
                mismatches += 1;
                let diff = if x.is_finite() && y.is_finite() {
                    (x - y).abs()
                } else {
                    f32::INFINITY
                };
                if diff > max_abs || diff.is_nan() {
                    max_abs = diff;
                }
            }
        }
    }
    Ok((mismatches, max_abs))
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

fn context_depth_bucket(context_len: usize) -> (usize, &'static str) {
    if context_len < 256 {
        (0, "0..256")
    } else if context_len < 1024 {
        (1, "256..1024")
    } else if context_len < 4096 {
        (2, "1024..4096")
    } else {
        (3, "4096+")
    }
}

fn generation_step_bucket(step_idx: usize) -> (usize, &'static str) {
    if step_idx == 0 {
        (0, "0")
    } else if step_idx < 8 {
        (1, "1..8")
    } else if step_idx < 32 {
        (2, "8..32")
    } else if step_idx < 128 {
        (3, "32..128")
    } else {
        (4, "128+")
    }
}

fn build_bucket_stats(label: &str, kls: &[f64], flips: usize) -> BucketStats {
    let steps = kls.len();
    BucketStats {
        label: label.to_owned(),
        steps,
        mean_kl: mean_f64(kls),
        p95_kl: percentile_f64(kls, 0.95),
        max_kl: kls.iter().copied().fold(0.0f64, f64::max),
        flips,
        flip_rate: if steps == 0 {
            0.0
        } else {
            (flips as f64) / (steps as f64)
        },
    }
}

fn mean_f64(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.iter().sum::<f64>() / (vals.len() as f64)
}

fn sample_se(vals: &[f64]) -> f64 {
    if vals.len() < 2 {
        return 0.0;
    }
    let m = mean_f64(vals);
    let var = vals.iter().map(|&v| (v - m) * (v - m)).sum::<f64>() / ((vals.len() - 1) as f64);
    (var / (vals.len() as f64)).sqrt()
}

/// Ratio-estimator cluster standard error for the step-weighted mean `sum(S_c) / sum(L_c)`
/// across conversations `c = 1..C`.
fn ratio_cluster_se(conv_clusters: &[(f64, usize)], step_vals: &[f64]) -> f64 {
    let c = conv_clusters.len();
    if c < 2 {
        return sample_se(step_vals);
    }
    let total_len: f64 = conv_clusters.iter().map(|&(_, l)| l as f64).sum();
    if total_len <= 0.0 {
        return 0.0;
    }
    let grand_mean: f64 = conv_clusters.iter().map(|&(s, _)| s).sum::<f64>() / total_len;
    let sum_sq: f64 = conv_clusters
        .iter()
        .map(|&(s, l)| {
            let resid = s - grand_mean * (l as f64);
            resid * resid
        })
        .sum();
    let cf = c as f64;
    ((cf / (cf - 1.0)) * sum_sq / (total_len * total_len)).sqrt()
}

fn percentile_f64(vals: &[f64], q: f64) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut sorted = vals.to_vec();
    sorted.sort_by(f64::total_cmp);
    let idx = ((sorted.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[cfg(test)]
mod tests {
    use std::fs;

    use crate::corpus::{CorpusTier, load_builtin_corpus};
    use crate::parquet_io::{read_baseline_parquet, write_baseline_parquet};
    use crate::side::{
        GeneratedTrajectory, TeacherForceResult, log_softmax_teacher_force, log_softmax_top_k,
        sample_from_logits,
    };

    use super::*;

    struct FakeLogitsSide {
        manifest: String,
        vocab_size: usize,
        eos: Vec<u32>,
        /// Perturbation added proportional to `batch_size` (simulates natural BF16 reduction jitter).
        batch_jitter: f32,
        /// Systematic candidate bug magnitude added to logits.
        bug_bias: f32,
        /// Inject NaN on a specific token if true.
        inject_nan: bool,
    }

    impl FakeLogitsSide {
        fn logits_for(&self, seq: &[u32], batch_size: usize) -> Vec<f32> {
            let mut h = 0x517cc1b727220a95u64;
            for &tok in seq {
                h = h.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ u64::from(tok);
            }
            let mut out = Vec::with_capacity(self.vocab_size);
            for v in 0..self.vocab_size {
                let x = h.wrapping_add((v as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9));
                let mixed = (x ^ (x >> 31)).wrapping_mul(0x94d0_49bb_1331_11eb);
                let base = (((mixed >> 40) as f32) / ((1u32 << 24) as f32)) * 8.0 - 4.0;
                let jitter = if batch_size > 1 {
                    self.batch_jitter * ((((v % 7) as f32) - 3.0) / 3.0)
                } else {
                    0.0
                };
                let bug = if v == ((h as usize + 3) % self.vocab_size) {
                    self.bug_bias
                } else {
                    0.0
                };
                out.push(base + jitter + bug);
            }
            if self.inject_nan {
                out[0] = f32::NAN;
            }
            out
        }
    }

    impl LogitsSide for FakeLogitsSide {
        fn manifest_sha256(&self) -> &str {
            &self.manifest
        }

        fn vocab_size(&self) -> usize {
            self.vocab_size
        }

        fn eos_token_ids(&self) -> &[u32] {
            &self.eos
        }

        fn generate_batch(
            &mut self,
            prompts: &[&[u32]],
            max_output_tokens: &[usize],
            sampling: &RecordSampling,
            batch_size: usize,
            top_k: usize,
        ) -> Result<Vec<GeneratedTrajectory>, VerifyError> {
            let mut out = Vec::with_capacity(prompts.len());
            for (idx, (&prompt, &max_out)) in
                prompts.iter().zip(max_output_tokens.iter()).enumerate()
            {
                let mut seq = prompt.to_vec();
                let mut output_tokens = Vec::with_capacity(max_out);
                let mut steps = Vec::with_capacity(max_out);
                for s in 0..max_out {
                    let logits = self.logits_for(&seq, batch_size);
                    let top = log_softmax_top_k(&logits, top_k)?;
                    let tok = sample_from_logits(
                        &logits,
                        sampling.temperature,
                        sampling.seed,
                        ((idx as u64) << 32) | (s as u64),
                    )?;
                    steps.push(top);
                    output_tokens.push(tok);
                    seq.push(tok);
                    if self.eos.contains(&tok) {
                        break;
                    }
                }
                out.push(GeneratedTrajectory {
                    output_tokens,
                    steps,
                });
            }
            Ok(out)
        }

        fn teacher_force_batch(
            &mut self,
            items: &[TeacherForceItem<'_>],
            batch_size: usize,
            top_k: usize,
        ) -> Result<Vec<TeacherForceResult>, VerifyError> {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let mut seq = item.prompt.to_vec();
                let mut steps = Vec::with_capacity(item.output.len());
                for (s, &tok) in item.output.iter().enumerate() {
                    let logits = self.logits_for(&seq, batch_size);
                    steps.push(log_softmax_teacher_force(
                        &logits,
                        &item.reference_top_ids[s],
                        top_k,
                    )?);
                    seq.push(tok);
                }
                out.push(TeacherForceResult { steps });
            }
            Ok(out)
        }

        fn eval_raw_logits_batch(
            &mut self,
            prompts: &[&[u32]],
            batch_size: usize,
        ) -> Result<Vec<Vec<f32>>, VerifyError> {
            Ok(prompts
                .iter()
                .map(|p| self.logits_for(p, batch_size))
                .collect())
        }

        fn eval_step_raw_logits_batch(
            &mut self,
            items: &[(&[u32], u32)],
            batch_size: usize,
        ) -> Result<Vec<Vec<f32>>, VerifyError> {
            Ok(items
                .iter()
                .map(|&(prefix, tok)| {
                    let mut seq = prefix.to_vec();
                    seq.push(tok);
                    self.logits_for(&seq, batch_size)
                })
                .collect())
        }
    }

    #[test]
    fn record_parquet_roundtrip_and_self_calibrated_pass_fail_and_batch_invariant() {
        let corpus = load_builtin_corpus(CorpusTier::Smoke).unwrap();
        let prompts: Vec<Vec<u32>> = corpus
            .entries
            .iter()
            .enumerate()
            .map(|(i, e)| {
                let len = 8 + (i * 19) % 300;
                (0..len)
                    .map(|j| ((i * 31 + j * 13 + e.id.len()) % 64) as u32)
                    .collect()
            })
            .collect();

        let mut ref_side = FakeLogitsSide {
            manifest: std::iter::repeat_n('a', 64).collect(),
            vocab_size: 64,
            eos: vec![63],
            batch_jitter: 0.02,
            bug_bias: 0.0,
            inject_nan: false,
        };

        let rec = record_baseline(
            &mut ref_side,
            &corpus,
            &prompts,
            &RecordConfig {
                top_k: 20,
                sampling: RecordSampling {
                    temperature: 0.0,
                    seed: 7,
                    record_batch_size: 4,
                    noise_batch_size: 1,
                },
                max_output_tokens_override: Some(12),
            },
        )
        .unwrap();
        assert!(
            rec.noise_mean > 0.0,
            "self-calibrated noise must be non-zero"
        );

        // Parquet roundtrip + pinned SHA-256 verification.
        let tmp = std::env::temp_dir().join(format!("makos-verify-e2e-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let pq_path = tmp.join("ref.parquet");
        let file_sha = write_baseline_parquet(&pq_path, &rec.baseline).unwrap();
        let (loaded, loaded_sha) = read_baseline_parquet(&pq_path, Some(&file_sha)).unwrap();
        assert_eq!(loaded_sha, file_sha);
        assert_eq!(loaded.rows.len(), 16);
        assert_eq!(loaded.meta.corpus_sha256, corpus.sha256);

        // Corrupted expected sha must fail cleanly.
        let bad_sha = format!(
            "{}{}",
            if file_sha.starts_with('a') { "b" } else { "a" },
            &file_sha[1..]
        );
        assert!(read_baseline_parquet(&pq_path, Some(&bad_sha)).is_err());

        // 1. Equivalent candidate (same rounding jitter band) -> PASS!
        let mut good_cand = FakeLogitsSide {
            manifest: std::iter::repeat_n('b', 64).collect(),
            vocab_size: 64,
            eos: vec![63],
            batch_jitter: 0.015,
            bug_bias: 0.0,
            inject_nan: false,
        };
        let pass_rep = evaluate_e2e_logits(
            &mut good_cand,
            &loaded,
            &E2eEvalConfig {
                batch_size: 1,
                kl_budget: None,
            },
        )
        .unwrap();
        assert_eq!(pass_rep.verdict, Verdict::Pass);
        assert!(!pass_rep.by_context_depth.is_empty());
        assert!(!pass_rep.by_step_index.is_empty());

        // 2. Tampered candidate (injected bias) -> FAIL with non-zero flip regret!
        let mut bad_cand = FakeLogitsSide {
            manifest: std::iter::repeat_n('c', 64).collect(),
            vocab_size: 64,
            eos: vec![63],
            batch_jitter: 0.02,
            bug_bias: 6.0,
            inject_nan: false,
        };
        let fail_rep =
            evaluate_e2e_logits(&mut bad_cand, &loaded, &E2eEvalConfig::default()).unwrap();
        assert_eq!(fail_rep.verdict, Verdict::Fail);
        assert!(fail_rep.mean_kl > fail_rep.threshold_kl);
        assert!(fail_rep.flip_regret.total_flips > 0);
        assert!(fail_rep.flip_regret.max_regret_nats > 0.5);

        // 3. Explicit cross-precision --kl budget passes when mean_kl <= budget.
        let budgeted = evaluate_e2e_logits(
            &mut bad_cand,
            &loaded,
            &E2eEvalConfig {
                batch_size: 4,
                kl_budget: Some(fail_rep.mean_kl + 0.1),
            },
        )
        .unwrap();
        assert_eq!(budgeted.verdict, Verdict::Pass);

        // 4. NaN candidate -> immediate FAIL.
        let mut nan_cand = FakeLogitsSide {
            manifest: std::iter::repeat_n('d', 64).collect(),
            vocab_size: 64,
            eos: vec![63],
            batch_jitter: 0.0,
            bug_bias: 0.0,
            inject_nan: true,
        };
        let nan_rep =
            evaluate_e2e_logits(&mut nan_cand, &loaded, &E2eEvalConfig::default()).unwrap();
        assert_eq!(nan_rep.verdict, Verdict::Fail);
        assert!(nan_rep.non_finite_steps > 0);

        // 5. Strict batch_invariant gate fails on jittered side, passes on zero-jitter side.
        let prompt_refs: Vec<&[u32]> = prompts.iter().map(Vec::as_slice).collect();
        let bi_fail = evaluate_batch_invariant(
            &mut ref_side,
            &prompt_refs,
            &BatchInvariantConfig::default(),
        )
        .unwrap();
        assert_eq!(bi_fail.verdict, Verdict::Fail);
        assert!(bi_fail.mismatch_elements_mixed > 0);

        let mut det_side = FakeLogitsSide {
            manifest: std::iter::repeat_n('e', 64).collect(),
            vocab_size: 64,
            eos: vec![63],
            batch_jitter: 0.0,
            bug_bias: 0.0,
            inject_nan: false,
        };
        let bi_pass = evaluate_batch_invariant(
            &mut det_side,
            &prompt_refs,
            &BatchInvariantConfig::default(),
        )
        .unwrap();
        assert_eq!(bi_pass.verdict, Verdict::Pass);
        assert_eq!(bi_pass.mismatch_elements_mixed, 0);
        assert_eq!(bi_pass.mismatch_elements_reversed, 0);
        assert_eq!(bi_pass.step_mismatch_elements_mixed, 0);
        assert_eq!(bi_pass.step_mismatch_elements_reversed, 0);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn identical_logits_yield_exact_zero_kl_and_localized_outlier_always_fails() {
        // 1. Identical top-k logits must yield exact 0.0 KL even when top_k == vocab_size
        //    or when tail mass is present.
        let logits: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.37).sin() * 4.0).collect();
        for &k in &[10usize, 20, 64] {
            let base = log_softmax_top_k(&logits, k).unwrap();
            let cand = log_softmax_teacher_force(&logits, &base.top_ids, k).unwrap();
            let (kl, flip) = compute_step_kl_and_regret(&base, &cand).unwrap();
            assert_eq!(kl, 0.0, "identical logits must yield exact 0.0 KL (k={k})");
            assert!(flip.is_none());
        }

        // 2. Adversarial localized corruption: corrupt 1 of 16 conversations (and 6 of 16)
        //    with massive KL -> must NEVER inflate threshold to pass!
        let corpus = load_builtin_corpus(CorpusTier::Smoke).unwrap();
        let prompts: Vec<Vec<u32>> = corpus
            .entries
            .iter()
            .enumerate()
            .map(|(i, _)| vec![(i % 32) as u32, ((i * 7 + 3) % 32) as u32])
            .collect();
        let mut ref_side = FakeLogitsSide {
            manifest: std::iter::repeat_n('a', 64).collect(),
            vocab_size: 64,
            eos: vec![63],
            batch_jitter: 0.01,
            bug_bias: 0.0,
            inject_nan: false,
        };
        let rec = record_baseline(
            &mut ref_side,
            &corpus,
            &prompts,
            &RecordConfig {
                top_k: 20,
                sampling: RecordSampling {
                    temperature: 0.0,
                    seed: 1,
                    record_batch_size: 4,
                    noise_batch_size: 1,
                },
                max_output_tokens_override: Some(8),
            },
        )
        .unwrap();

        struct LocalizedBugSide {
            inner: FakeLogitsSide,
            corrupt_first_n: usize,
        }
        impl LogitsSide for LocalizedBugSide {
            fn manifest_sha256(&self) -> &str {
                self.inner.manifest_sha256()
            }
            fn vocab_size(&self) -> usize {
                self.inner.vocab_size()
            }
            fn eos_token_ids(&self) -> &[u32] {
                self.inner.eos_token_ids()
            }
            fn generate_batch(
                &mut self,
                prompts: &[&[u32]],
                max_output_tokens: &[usize],
                sampling: &RecordSampling,
                batch_size: usize,
                top_k: usize,
            ) -> Result<Vec<GeneratedTrajectory>, VerifyError> {
                self.inner
                    .generate_batch(prompts, max_output_tokens, sampling, batch_size, top_k)
            }
            fn teacher_force_batch(
                &mut self,
                items: &[TeacherForceItem<'_>],
                batch_size: usize,
                top_k: usize,
            ) -> Result<Vec<TeacherForceResult>, VerifyError> {
                let mut out = Vec::with_capacity(items.len());
                for (idx, item) in items.iter().enumerate() {
                    let mut seq = item.prompt.to_vec();
                    let mut steps = Vec::with_capacity(item.output.len());
                    for (s, &tok) in item.output.iter().enumerate() {
                        let mut logits = self.inner.logits_for(&seq, batch_size);
                        if idx < self.corrupt_first_n {
                            logits.reverse();
                            logits[0] += 12.0;
                        }
                        steps.push(log_softmax_teacher_force(
                            &logits,
                            &item.reference_top_ids[s],
                            top_k,
                        )?);
                        seq.push(tok);
                    }
                    out.push(TeacherForceResult { steps });
                }
                Ok(out)
            }
            fn eval_raw_logits_batch(
                &mut self,
                prompts: &[&[u32]],
                batch_size: usize,
            ) -> Result<Vec<Vec<f32>>, VerifyError> {
                self.inner.eval_raw_logits_batch(prompts, batch_size)
            }
            fn eval_step_raw_logits_batch(
                &mut self,
                items: &[(&[u32], u32)],
                batch_size: usize,
            ) -> Result<Vec<Vec<f32>>, VerifyError> {
                self.inner.eval_step_raw_logits_batch(items, batch_size)
            }
        }

        for &corrupt_n in &[1usize, 6] {
            let mut buggy = LocalizedBugSide {
                inner: FakeLogitsSide {
                    manifest: std::iter::repeat_n('f', 64).collect(),
                    vocab_size: 64,
                    eos: vec![63],
                    batch_jitter: 0.0,
                    bug_bias: 0.0,
                    inject_nan: false,
                },
                corrupt_first_n: corrupt_n,
            };
            let rep =
                evaluate_e2e_logits(&mut buggy, &rec.baseline, &E2eEvalConfig::default()).unwrap();
            assert_eq!(
                rep.verdict,
                Verdict::Fail,
                "corrupting {corrupt_n}/16 conversations must FAIL (mean_kl={}, threshold={})",
                rep.mean_kl,
                rep.threshold_kl
            );
            assert!(rep.candidate_se > rep.combined_se);
        }

        // 3. Baseline::validate collects all errors in one pass (including duplicate ids & order).
        let mut bad = rec.baseline.clone();
        bad.rows[0].top_ids[0][1] = bad.rows[0].top_ids[0][0]; // duplicate id
        bad.rows[0].top_logprobs[0][1] = bad.rows[0].top_logprobs[0][0] + 0.5; // non-descending
        bad.rows[1].source.clear(); // empty source
        let err = bad.validate().unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("duplicate token id"), "{msg}");
        assert!(msg.contains("not sorted descending"), "{msg}");
        assert!(msg.contains("must not be empty"), "{msg}");

        // 4. Non-finite aligned_logprobs with non_finite_count == 0 must still fail cleanly.
        struct SilentNanSide(FakeLogitsSide);
        impl LogitsSide for SilentNanSide {
            fn manifest_sha256(&self) -> &str {
                self.0.manifest_sha256()
            }
            fn vocab_size(&self) -> usize {
                self.0.vocab_size()
            }
            fn eos_token_ids(&self) -> &[u32] {
                self.0.eos_token_ids()
            }
            fn generate_batch(
                &mut self,
                prompts: &[&[u32]],
                max_output_tokens: &[usize],
                sampling: &RecordSampling,
                batch_size: usize,
                top_k: usize,
            ) -> Result<Vec<GeneratedTrajectory>, VerifyError> {
                self.0
                    .generate_batch(prompts, max_output_tokens, sampling, batch_size, top_k)
            }
            fn teacher_force_batch(
                &mut self,
                items: &[TeacherForceItem<'_>],
                batch_size: usize,
                top_k: usize,
            ) -> Result<Vec<TeacherForceResult>, VerifyError> {
                let mut res = self.0.teacher_force_batch(items, batch_size, top_k)?;
                res[0].steps[0].aligned_logprobs[0] = f32::NAN;
                Ok(res)
            }
            fn eval_raw_logits_batch(
                &mut self,
                prompts: &[&[u32]],
                batch_size: usize,
            ) -> Result<Vec<Vec<f32>>, VerifyError> {
                self.0.eval_raw_logits_batch(prompts, batch_size)
            }
            fn eval_step_raw_logits_batch(
                &mut self,
                items: &[(&[u32], u32)],
                batch_size: usize,
            ) -> Result<Vec<Vec<f32>>, VerifyError> {
                self.0.eval_step_raw_logits_batch(items, batch_size)
            }
        }
        let mut silent_nan = SilentNanSide(FakeLogitsSide {
            manifest: std::iter::repeat_n('9', 64).collect(),
            vocab_size: 64,
            eos: vec![63],
            batch_jitter: 0.0,
            bug_bias: 0.0,
            inject_nan: false,
        });
        let nan_eval =
            evaluate_e2e_logits(&mut silent_nan, &rec.baseline, &E2eEvalConfig::default()).unwrap();
        assert_eq!(nan_eval.verdict, Verdict::Fail);
        assert_eq!(nan_eval.non_finite_steps, 1);

        // 5. evaluate_batch_invariant interleaves short+long prompts and catches single-token step drift.
        struct StepDriftAndOrderSide {
            inner: FakeLogitsSide,
            seen_mixed_lens: Vec<usize>,
        }
        impl LogitsSide for StepDriftAndOrderSide {
            fn manifest_sha256(&self) -> &str {
                self.inner.manifest_sha256()
            }
            fn vocab_size(&self) -> usize {
                self.inner.vocab_size()
            }
            fn eos_token_ids(&self) -> &[u32] {
                self.inner.eos_token_ids()
            }
            fn generate_batch(
                &mut self,
                prompts: &[&[u32]],
                max_output_tokens: &[usize],
                sampling: &RecordSampling,
                batch_size: usize,
                top_k: usize,
            ) -> Result<Vec<GeneratedTrajectory>, VerifyError> {
                self.inner
                    .generate_batch(prompts, max_output_tokens, sampling, batch_size, top_k)
            }
            fn teacher_force_batch(
                &mut self,
                items: &[TeacherForceItem<'_>],
                batch_size: usize,
                top_k: usize,
            ) -> Result<Vec<TeacherForceResult>, VerifyError> {
                self.inner.teacher_force_batch(items, batch_size, top_k)
            }
            fn eval_raw_logits_batch(
                &mut self,
                prompts: &[&[u32]],
                batch_size: usize,
            ) -> Result<Vec<Vec<f32>>, VerifyError> {
                if batch_size > 1 && self.seen_mixed_lens.is_empty() {
                    self.seen_mixed_lens = prompts.iter().map(|p| p.len()).collect();
                }
                self.inner.eval_raw_logits_batch(prompts, 1)
            }
            fn eval_step_raw_logits_batch(
                &mut self,
                items: &[(&[u32], u32)],
                batch_size: usize,
            ) -> Result<Vec<Vec<f32>>, VerifyError> {
                let mut rows = self.inner.eval_step_raw_logits_batch(items, 1)?;
                if batch_size > 1 {
                    rows[0][0] += 0.25;
                }
                Ok(rows)
            }
        }
        let varied: Vec<Vec<u32>> = [2usize, 4, 8, 12, 20, 40, 80, 160]
            .iter()
            .map(|&n| (0..n as u32).map(|x| x % 32).collect())
            .collect();
        let varied_refs: Vec<&[u32]> = varied.iter().map(Vec::as_slice).collect();
        let mut step_drift = StepDriftAndOrderSide {
            inner: FakeLogitsSide {
                manifest: std::iter::repeat_n('8', 64).collect(),
                vocab_size: 64,
                eos: vec![63],
                batch_jitter: 0.0,
                bug_bias: 0.0,
                inject_nan: false,
            },
            seen_mixed_lens: Vec::new(),
        };
        let step_rep = evaluate_batch_invariant(
            &mut step_drift,
            &varied_refs,
            &BatchInvariantConfig {
                max_prompts: 8,
                mixed_batch_size: 4,
            },
        )
        .unwrap();
        // First mixed batch window [0..4] must contain both shortest (2) and longest (160).
        assert_eq!(step_drift.seen_mixed_lens[0], 2);
        assert_eq!(step_drift.seen_mixed_lens[1], 160);
        // Prompt step passed, but single-token step drift caused overall FAIL!
        assert_eq!(step_rep.mismatch_elements_mixed, 0);
        assert_eq!(step_rep.mismatch_elements_reversed, 0);
        assert!(step_rep.step_mismatch_elements_mixed > 0);
        assert_eq!(step_rep.verdict, Verdict::Fail);
    }
}
