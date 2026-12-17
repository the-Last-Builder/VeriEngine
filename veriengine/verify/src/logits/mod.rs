//! Self-calibrated logits baseline recording, compact `.logits` binary persistence,
//! KL / SE / flip-regret evaluation, and strict bit-identical `batch_invariant` verification.

mod eval;
mod invariance;
mod io;
mod record;
#[cfg(test)]
mod tests;

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use veriengine_step::Diagnostic;

use crate::corpus::CorpusTier;
use crate::runner::{RecordSampling, TeacherForceStep, TopKStep};

pub use eval::{
    BucketStats, FlipRecord, FlipRegretSummary, LogitsEvalConfig, LogitsEvalReport,
    evaluate_logits, logits_eval_command_report,
};
pub use invariance::{BatchInvariantConfig, BatchInvariantReport, evaluate_batch_invariant};
pub use io::{read_logits_baseline, verify_file_sha256, write_logits_baseline};
pub use record::{RecordConfig, RecordOutcome, record_baseline};

const TAIL_MASS_EPS: f64 = 1e-6;
const CAND_TAIL_FLOOR: f64 = 1e-30;

/// Metadata embedded in every frozen `.logits` baseline file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LogitsBaselineMeta {
    pub manifest_sha256: String,
    pub corpus_tier: CorpusTier,
    pub corpus_sha256: String,
    pub top_k: usize,
    pub vocab_size: usize,
    pub sampling: RecordSampling,
}

/// One recorded conversation row inside a frozen `.logits` baseline.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LogitsConversationRow {
    pub source: String,
    pub prompt: Vec<u32>,
    pub output: Vec<u32>,
    pub top_ids: Vec<Vec<u32>>,
    pub top_logprobs: Vec<Vec<f32>>,
    pub noise: Option<Vec<f32>>,
}

/// Complete frozen reference logits baseline across a corpus.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LogitsBaseline {
    pub meta: LogitsBaselineMeta,
    pub rows: Vec<LogitsConversationRow>,
}

impl LogitsBaseline {
    /// Validates all structural and numerical invariants of this baseline in a single pass,
    /// collecting all violations rather than stopping at the first error.
    pub fn validate(&self) -> Result<(), Diagnostic> {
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
            return Err(Diagnostic::verify(
                "baseline",
                "0 validation errors",
                format!("{count} validation errors"),
                preview,
            ));
        }
        Ok(())
    }
}

/// Computes exact `(K + 1)`-bucket KL divergence `KL(baseline || candidate)` in `f64` and
/// optional flip regret `(regret_nats, outside_baseline_topk)` when top-1 predictions differ.
pub fn compute_step_kl_and_regret(
    baseline: &TopKStep,
    candidate: &TeacherForceStep,
) -> Result<(f64, Option<(f64, bool)>), Diagnostic> {
    if baseline.top_ids.is_empty()
        || baseline.top_ids.len() != baseline.top_logprobs.len()
        || candidate.aligned_logprobs.len() != baseline.top_ids.len()
        || candidate.top_ids.is_empty()
    {
        return Err(Diagnostic::verify(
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

pub(super) fn mean_f64(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.iter().sum::<f64>() / (vals.len() as f64)
}

pub(super) fn sample_se(vals: &[f64]) -> f64 {
    if vals.len() < 2 {
        return 0.0;
    }
    let m = mean_f64(vals);
    let var = vals.iter().map(|&v| (v - m) * (v - m)).sum::<f64>() / ((vals.len() - 1) as f64);
    (var / (vals.len() as f64)).sqrt()
}

/// Ratio-estimator cluster standard error for the step-weighted mean `sum(S_c) / sum(L_c)`
/// across conversations `c = 1..C`.
pub(super) fn ratio_cluster_se(conv_clusters: &[(f64, usize)], step_vals: &[f64]) -> f64 {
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

pub(super) fn percentile_f64(vals: &[f64], q: f64) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut sorted = vals.to_vec();
    sorted.sort_by(f64::total_cmp);
    let idx = ((sorted.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}
