//! Strict bit-identical `batch_invariant` verification across batch sizes and orderings.

use serde::{Deserialize, Serialize};

use crate::error::VerifyError;
use crate::report::Verdict;
use crate::runner::LogitsRunner;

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
    side: &mut dyn LogitsRunner,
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
            "LogitsRunner::eval_raw_logits_batch",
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
            "LogitsRunner::eval_step_raw_logits_batch",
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
