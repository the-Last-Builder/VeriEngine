//! Candidate teacher-forcing `e2e-logits` evaluation (KL, SE, bucket stats, flip regret).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::corpus::CorpusTier;
use crate::error::VerifyError;
use crate::report::{CommandReport, FactLine, Verdict};
use crate::runner::{LogitsRunner, TeacherForceItem, TopKStep};

use super::{
    LogitsBaseline, compute_step_kl_and_regret, mean_f64, percentile_f64, ratio_cluster_se,
};

const TOP_WORST_FLIPS_LIMIT: usize = 10;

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
    side: &mut dyn LogitsRunner,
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
            "LogitsRunner::teacher_force_batch",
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
