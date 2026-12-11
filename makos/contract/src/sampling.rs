//! Deterministic CPU token sampling primitives shared across online runtimes and offline
//! verification harnesses.

use makos_step::Diagnostic;
use serde::{Deserialize, Serialize};

use crate::types::SamplingParams;

/// Top-K pre-temperature log-probability distribution captured for one generation step.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TopKStep {
    pub top_ids: Vec<u32>,
    pub top_logprobs: Vec<f32>,
    pub non_finite_count: usize,
}

/// Computes exact `f64` log-softmax over `logits` and extracts the top `k` `(token_id, logprob)`
/// pairs ordered by descending logprob (ties broken deterministically by ascending `token_id`).
pub fn log_softmax_top_k(logits: &[f32], top_k: usize) -> Result<TopKStep, Diagnostic> {
    if logits.is_empty() {
        return Err(Diagnostic::caller_api(
            "log_softmax_top_k",
            "non-empty logits slice",
            "0 elements",
            "logits slice must not be empty",
        ));
    }
    if top_k == 0 {
        return Err(Diagnostic::caller_api(
            "log_softmax_top_k",
            "top_k >= 1",
            "0",
            "top_k must be positive",
        ));
    }
    let k = top_k.min(logits.len());

    let mut non_finite_count = 0usize;
    let mut max_val = f64::NEG_INFINITY;
    for &x in logits {
        let v = f64::from(x);
        if !v.is_finite() {
            non_finite_count += 1;
        } else if v > max_val {
            max_val = v;
        }
    }

    if non_finite_count > 0 || !max_val.is_finite() {
        return Ok(TopKStep {
            top_ids: (0..k as u32).collect(),
            top_logprobs: vec![f32::NAN; k],
            non_finite_count: non_finite_count.max(1),
        });
    }

    let mut sum_exp = 0.0f64;
    for &x in logits {
        sum_exp += (f64::from(x) - max_val).exp();
    }
    let lse = max_val + sum_exp.ln();

    // Maintain a small sorted top-k buffer in O(V * k) with zero heap churn for small k (e.g. 20).
    let mut best: Vec<(u32, f64)> = Vec::with_capacity(k + 1);
    for (idx, &x) in logits.iter().enumerate() {
        let lp = f64::from(x) - lse;
        let id = idx as u32;
        if best.len() < k || better_pair((id, lp), best[best.len() - 1]) {
            let pos = best.partition_point(|&entry| better_pair(entry, (id, lp)));
            best.insert(pos, (id, lp));
            if best.len() > k {
                best.pop();
            }
        }
    }

    let mut top_ids = Vec::with_capacity(best.len());
    let mut top_logprobs = Vec::with_capacity(best.len());
    for (id, lp) in best {
        top_ids.push(id);
        top_logprobs.push(lp as f32);
    }

    Ok(TopKStep {
        top_ids,
        top_logprobs,
        non_finite_count: 0,
    })
}

fn better_pair(lhs: (u32, f64), rhs: (u32, f64)) -> bool {
    match lhs.1.total_cmp(&rhs.1) {
        std::cmp::Ordering::Greater => true,
        std::cmp::Ordering::Less => false,
        std::cmp::Ordering::Equal => lhs.0 < rhs.0,
    }
}

/// Deterministic token sampler from raw `f32` logits:
/// - `temperature <= 0.0`: exact greedy argmax (ties broken by lowest token ID);
/// - `temperature > 0.0`: deterministic SplitMix64 inverse-CDF sampling over exact softmax.
pub fn sample_from_logits(
    logits: &[f32],
    temperature: f32,
    seed: u64,
    step_nonce: u64,
) -> Result<u32, Diagnostic> {
    if logits.is_empty() {
        return Err(Diagnostic::caller_api(
            "sample_from_logits",
            "non-empty logits slice",
            "0 elements",
            "cannot sample from empty logits",
        ));
    }
    if !temperature.is_finite() {
        return Err(Diagnostic::caller_api(
            "sample_from_logits.temperature",
            "finite temperature value",
            temperature.to_string(),
            "invalid non-finite temperature parameter",
        ));
    }
    if temperature <= 0.0 {
        let mut best_id = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        for (idx, &v) in logits.iter().enumerate() {
            if !v.is_finite() {
                return Err(Diagnostic::cuda_driver(
                    "sample_from_logits",
                    "finite logit value",
                    format!("{v} at token {idx}"),
                    "non-finite logit encountered during sampling",
                ));
            }
            if v > best_val {
                best_val = v;
                best_id = idx as u32;
            }
        }
        return Ok(best_id);
    }

    let inv_temp = 1.0f64 / f64::from(temperature);
    let mut max_val = f64::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            return Err(Diagnostic::cuda_driver(
                "sample_from_logits",
                "finite logit value",
                format!("{v} at token {idx}"),
                "non-finite logit encountered during temperature sampling",
            ));
        }
        let scaled = f64::from(v) * inv_temp;
        if scaled > max_val {
            max_val = scaled;
        }
    }
    let mut sum_exp = 0.0f64;
    for &v in logits {
        sum_exp += (f64::from(v) * inv_temp - max_val).exp();
    }
    let u = splitmix64_unit_f64(seed ^ step_nonce.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    let target = u * sum_exp;
    let mut acc = 0.0f64;
    for (idx, &v) in logits.iter().enumerate() {
        acc += (f64::from(v) * inv_temp - max_val).exp();
        if acc >= target {
            return Ok(idx as u32);
        }
    }
    Ok((logits.len() - 1) as u32)
}

/// Deterministic token sampler driven directly by [`SamplingParams`] (`temperature`, `top_k`
/// where `0` = disabled, nucleus `top_p` where `1.0` = disabled, and `seed`).
///
/// When `params.temperature <= 0.0`, or when `params.top_k == 0 && params.top_p >= 1.0`,
/// delegates directly to [`sample_from_logits`].
pub fn sample_from_logits_with_params(
    logits: &[f32],
    params: &SamplingParams,
    step_nonce: u64,
) -> Result<u32, Diagnostic> {
    if !params.temperature.is_finite() {
        return Err(Diagnostic::caller_api(
            "sample_from_logits_with_params.temperature",
            "finite temperature value",
            params.temperature.to_string(),
            "invalid non-finite temperature parameter",
        ));
    }
    if params.temperature <= 0.0 {
        return sample_from_logits(logits, params.temperature, params.seed, step_nonce);
    }
    if !params.top_p.is_finite() || params.top_p <= 0.0 || params.top_p > 1.0 {
        return Err(Diagnostic::caller_api(
            "sample_from_logits_with_params.top_p",
            "finite value in (0.0, 1.0]",
            params.top_p.to_string(),
            "invalid top_p parameter",
        ));
    }
    if params.top_k == 0 && params.top_p == 1.0 {
        return sample_from_logits(logits, params.temperature, params.seed, step_nonce);
    }
    if logits.is_empty() {
        return Err(Diagnostic::caller_api(
            "sample_from_logits_with_params",
            "non-empty logits slice",
            "0 elements",
            "cannot sample from empty logits",
        ));
    }

    let inv_temp = 1.0f64 / f64::from(params.temperature);
    let mut max_val = f64::NEG_INFINITY;
    let mut candidates: Vec<(u32, f64)> = Vec::with_capacity(logits.len());
    for (idx, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            return Err(Diagnostic::cuda_driver(
                "sample_from_logits_with_params",
                "finite logit value",
                format!("{v} at token {idx}"),
                "non-finite logit encountered during sampling",
            ));
        }
        let scaled = f64::from(v) * inv_temp;
        if scaled > max_val {
            max_val = scaled;
        }
        candidates.push((idx as u32, scaled));
    }

    // Sort descending by scaled logit (ties broken deterministically by lowest token ID).
    let keep_k = if params.top_k > 0 {
        (params.top_k as usize).min(candidates.len())
    } else {
        candidates.len()
    };
    if keep_k < candidates.len() {
        candidates.select_nth_unstable_by(keep_k - 1, |a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });
        candidates.truncate(keep_k);
    }
    candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    // Convert scaled logits to unnormalized softmax weights in place to avoid allocating a
    // second `vocab_size`-length vector on every sampled token.
    let mut total_w = 0.0f64;
    for (_, val) in &mut candidates {
        let w = (*val - max_val).exp();
        *val = w;
        total_w += w;
    }

    // Apply nucleus top-p cutoff while always retaining at least the top-1 token.
    let mut filtered_total = total_w;
    if params.top_p < 1.0 && total_w > 0.0 {
        let threshold = f64::from(params.top_p) * total_w;
        let mut cum = 0.0f64;
        let mut keep = candidates.len();
        for (idx, &(_, w)) in candidates.iter().enumerate() {
            cum += w;
            if cum >= threshold {
                keep = idx + 1;
                break;
            }
        }
        candidates.truncate(keep.max(1));
        filtered_total = candidates.iter().map(|&(_, w)| w).sum();
    }

    let u = splitmix64_unit_f64(params.seed ^ step_nonce.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    let target = u * filtered_total;
    let mut acc = 0.0f64;
    for &(id, w) in &candidates {
        acc += w;
        if acc >= target {
            return Ok(id);
        }
    }
    Ok(candidates.last().map(|&(id, _)| id).unwrap_or(0))
}

fn splitmix64_unit_f64(mut x: u64) -> f64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    // Map top 53 bits to [0, 1).
    ((x >> 11) as f64) * (1.0f64 / ((1u64 << 53) as f64))
}

#[cfg(test)]
mod tests {
    use makos_step::ErrorCategory;

    use super::*;

    #[test]
    fn greedy_and_temperature_sampling_are_exact_and_deterministic() {
        let logits = [1000.0f32, 1002.0, 999.0, 1002.0];
        // Greedy tie between idx 1 and idx 3 breaks by lowest token ID.
        assert_eq!(sample_from_logits(&logits, 0.0, 7, 0).unwrap(), 1);
        assert_eq!(
            sample_from_logits_with_params(&logits, &SamplingParams::greedy(), 0).unwrap(),
            1
        );

        let s1 = sample_from_logits(&logits, 0.8, 123, 5).unwrap();
        let s2 = sample_from_logits(&logits, 0.8, 123, 5).unwrap();
        assert_eq!(s1, s2);

        let top_k_params = SamplingParams {
            temperature: 0.9,
            top_p: 0.95,
            top_k: 2,
            seed: 42,
        };
        for nonce in 0..32 {
            let tok = sample_from_logits_with_params(&logits, &top_k_params, nonce).unwrap();
            assert!(
                tok == 1 || tok == 3,
                "top_k=2 must restrict draws to {{1, 3}}, got {tok}"
            );
        }
    }

    #[test]
    fn sampling_rejects_empty_non_finite_and_invalid_params() {
        assert_eq!(
            sample_from_logits(&[], 0.0, 0, 0).unwrap_err().category,
            ErrorCategory::CallerApi
        );
        assert_eq!(
            sample_from_logits(&[1.0, f32::NAN], 0.0, 0, 0)
                .unwrap_err()
                .category,
            ErrorCategory::CudaDriver
        );
        assert_eq!(
            sample_from_logits(&[1.0, 2.0], f32::NAN, 0, 0)
                .unwrap_err()
                .category,
            ErrorCategory::CallerApi
        );
        for bad_top_p in [0.0f32, -0.5, 1.5, f32::INFINITY, f32::NAN] {
            let params = SamplingParams {
                temperature: 1.0,
                top_p: bad_top_p,
                top_k: 0,
                seed: 0,
            };
            assert_eq!(
                sample_from_logits_with_params(&[1.0, 2.0], &params, 0)
                    .unwrap_err()
                    .category,
                ErrorCategory::CallerApi,
                "expected CallerApi error for top_p={bad_top_p}"
            );
        }
    }
}
