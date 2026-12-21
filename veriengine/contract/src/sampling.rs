//! Deterministic CPU token sampling primitives shared across online runtimes and offline
//! verification harnesses.

use serde::{Deserialize, Serialize};
use veriengine_step::Diagnostic;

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

/// Outcome of verifying `K` speculative draft tokens against `K + 1` target logits rows.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeculativeVerifyResult {
    /// Number of accepted draft tokens in `0..=draft_tokens.len()`.
    pub accepted_drafts: usize,
    /// Accepted bonus token (sampled from row `K` when `accepted_drafts == K`) or exact
    /// residual-resampled replacement token (sampled from `max(0, p_a - q_a)` when `a < K`).
    pub bonus_token: u32,
}

fn validate_sampling_params_for_logits(params: &SamplingParams) -> Result<(), Diagnostic> {
    if !params.temperature.is_finite() || params.temperature < 0.0 {
        return Err(Diagnostic::caller_api(
            "verify_speculative_tokens.temperature",
            "finite temperature >= 0.0",
            params.temperature.to_string(),
            "invalid temperature parameter",
        ));
    }
    if params.temperature > 0.0
        && (!params.top_p.is_finite() || params.top_p <= 0.0 || params.top_p > 1.0)
    {
        return Err(Diagnostic::caller_api(
            "verify_speculative_tokens.top_p",
            "finite value in (0.0, 1.0]",
            params.top_p.to_string(),
            "invalid top_p parameter",
        ));
    }
    Ok(())
}

fn greedy_argmax_checked(logits: &[f32], subject: &str) -> Result<u32, Diagnostic> {
    let mut best_id = 0u32;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            return Err(Diagnostic::cuda_driver(
                subject,
                "finite logit value",
                format!("{v} at token {idx}"),
                "non-finite logit encountered during speculative verification",
            ));
        }
        if v > best_val {
            best_val = v;
            best_id = u32::try_from(idx).unwrap_or(u32::MAX);
        }
    }
    Ok(best_id)
}

fn normalized_probs_for_params(
    logits: &[f32],
    params: &SamplingParams,
    subject: &str,
) -> Result<Vec<f64>, Diagnostic> {
    let inv_temp = 1.0f64 / f64::from(params.temperature);
    let mut max_val = f64::NEG_INFINITY;
    let mut candidates: Vec<(usize, f64)> = Vec::with_capacity(logits.len());
    for (idx, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            return Err(Diagnostic::cuda_driver(
                subject,
                "finite logit value",
                format!("{v} at token {idx}"),
                "non-finite logit encountered during speculative verification",
            ));
        }
        let scaled = f64::from(v) * inv_temp;
        if scaled > max_val {
            max_val = scaled;
        }
        candidates.push((idx, scaled));
    }

    let mut probs = vec![0.0f64; logits.len()];
    if params.top_k == 0 && params.top_p == 1.0 {
        let mut sum_w = 0.0f64;
        for (idx, scaled) in candidates {
            let w = (scaled - max_val).exp();
            probs[idx] = w;
            sum_w += w;
        }
        if sum_w > 0.0 {
            let inv_sum = 1.0 / sum_w;
            for p in &mut probs {
                *p *= inv_sum;
            }
        }
        return Ok(probs);
    }

    let keep_k = if params.top_k > 0 {
        usize::try_from(params.top_k)
            .unwrap_or(usize::MAX)
            .min(candidates.len())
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

    let mut total_w = 0.0f64;
    for (_, val) in &mut candidates {
        let w = (*val - max_val).exp();
        *val = w;
        total_w += w;
    }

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
    }

    let filtered_total: f64 = candidates.iter().map(|&(_, w)| w).sum();
    if filtered_total > 0.0 {
        let inv_sum = 1.0 / filtered_total;
        for (idx, w) in candidates {
            probs[idx] = w * inv_sum;
        }
    }
    Ok(probs)
}

fn sample_from_probs(probs: &[f64], u: f64) -> u32 {
    let total: f64 = probs.iter().sum();
    if total <= 0.0 {
        return 0;
    }
    let target = u * total;
    let mut acc = 0.0f64;
    let mut last_nonzero = 0usize;
    for (idx, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            last_nonzero = idx;
            acc += p;
            if acc >= target {
                return u32::try_from(idx).unwrap_or(u32::MAX);
            }
        }
    }
    u32::try_from(last_nonzero).unwrap_or(u32::MAX)
}

/// Exact-distribution speculative rejection and residual sampler (Leviathan / Chen).
///
/// Verifies `K = draft_tokens.len()` candidate draft tokens against `K + 1` target logits rows:
/// - When `draft_tokens.is_empty()` (`K == 0`), delegates directly to
///   [`sample_from_logits_with_params`] for bit-identical non-speculative parity.
/// - When `params.temperature <= 0.0`, performs exact greedy verification with lowest-ID tie
///   breaking (100% bit-identical to autoregressive greedy decoding).
/// - When `params.temperature > 0.0`, accepts each draft token `d_j` with probability
///   `min(1, p_j(d_j) / q_j(d_j))` (supporting both deterministic point-mass drafts when
///   `draft_logits_rows` is `None` and stochastic draft distributions when `Some`) and on the
///   first rejection samples the replacement token from the normalized residual
///   `max(0, p_a - q_a)`, guaranteeing an exact target marginal distribution at every position.
pub fn verify_speculative_tokens(
    draft_tokens: &[u32],
    target_logits_rows: &[&[f32]],
    draft_logits_rows: Option<&[&[f32]]>,
    params: &SamplingParams,
    base_step_nonce: u64,
) -> Result<SpeculativeVerifyResult, Diagnostic> {
    validate_sampling_params_for_logits(params)?;
    let k = draft_tokens.len();
    if target_logits_rows.len() != k + 1 {
        return Err(Diagnostic::caller_api(
            "verify_speculative_tokens.target_logits_rows",
            format!("{} rows (draft_tokens.len() + 1)", k + 1),
            target_logits_rows.len().to_string(),
            "target_logits_rows length must equal draft_tokens.len() + 1",
        ));
    }
    let vocab_size = target_logits_rows[0].len();
    if vocab_size == 0 {
        return Err(Diagnostic::caller_api(
            "verify_speculative_tokens",
            "non-empty logits rows",
            "0 elements",
            "target logits rows must not be empty",
        ));
    }
    for (idx, row) in target_logits_rows.iter().enumerate() {
        if row.len() != vocab_size {
            return Err(Diagnostic::caller_api(
                format!("verify_speculative_tokens.target_logits_rows[{idx}]"),
                format!("vocab_size ({vocab_size})"),
                row.len().to_string(),
                "mismatched vocab_size across target logits rows",
            ));
        }
    }
    if let Some(d_rows) = draft_logits_rows {
        if d_rows.len() != k {
            return Err(Diagnostic::caller_api(
                "verify_speculative_tokens.draft_logits_rows",
                format!("{k} rows matching draft_tokens.len()"),
                d_rows.len().to_string(),
                "draft_logits_rows length must equal draft_tokens.len()",
            ));
        }
        for (idx, row) in d_rows.iter().enumerate() {
            if row.len() != vocab_size {
                return Err(Diagnostic::caller_api(
                    format!("verify_speculative_tokens.draft_logits_rows[{idx}]"),
                    format!("vocab_size ({vocab_size})"),
                    row.len().to_string(),
                    "mismatched vocab_size in draft logits row",
                ));
            }
        }
    }
    for (idx, &tok) in draft_tokens.iter().enumerate() {
        if usize::try_from(tok).unwrap_or(usize::MAX) >= vocab_size {
            return Err(Diagnostic::caller_api(
                format!("verify_speculative_tokens.draft_tokens[{idx}]"),
                format!("< vocab_size ({vocab_size})"),
                tok.to_string(),
                "draft token ID out of vocabulary range",
            ));
        }
    }

    if k == 0 {
        let tok = sample_from_logits_with_params(target_logits_rows[0], params, base_step_nonce)?;
        return Ok(SpeculativeVerifyResult {
            accepted_drafts: 0,
            bonus_token: tok,
        });
    }

    if params.temperature <= 0.0 {
        for (j, &draft_tok) in draft_tokens.iter().enumerate() {
            let target_tok =
                greedy_argmax_checked(target_logits_rows[j], "verify_speculative_tokens")?;
            if target_tok != draft_tok {
                return Ok(SpeculativeVerifyResult {
                    accepted_drafts: j,
                    bonus_token: target_tok,
                });
            }
        }
        let bonus = greedy_argmax_checked(target_logits_rows[k], "verify_speculative_tokens")?;
        return Ok(SpeculativeVerifyResult {
            accepted_drafts: k,
            bonus_token: bonus,
        });
    }

    const ACCEPT_STREAM_SALT: u64 = 0xa076_1d64_78bd_642f;
    const RESAMPLE_STREAM_SALT: u64 = 0xe703_7ed1_a0b4_28db;

    for (j, &draft_tok) in draft_tokens.iter().enumerate() {
        let p = normalized_probs_for_params(
            target_logits_rows[j],
            params,
            "verify_speculative_tokens",
        )?;
        let d_idx = usize::try_from(draft_tok).unwrap_or(0);
        let p_d = p[d_idx];
        let q_vec = match draft_logits_rows {
            Some(rows) => Some(normalized_probs_for_params(
                rows[j],
                params,
                "verify_speculative_tokens.draft",
            )?),
            None => None,
        };
        let q_d = match q_vec.as_ref() {
            Some(q) => q[d_idx],
            None => 1.0f64,
        };

        let accept_prob = if q_d <= 0.0 {
            0.0
        } else {
            (p_d / q_d).min(1.0)
        };
        let nonce = base_step_nonce.wrapping_add(u64::try_from(j).unwrap_or(0));
        let u_accept = splitmix64_unit_f64(
            params.seed ^ nonce.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ ACCEPT_STREAM_SALT,
        );
        if u_accept < accept_prob {
            continue;
        }

        // Unified residual distribution: `norm(max(0, p_a(x) - q_a(x)))`, falling back cleanly
        // to `p_a` if f64 cancellation leaves residual_sum <= 0.0.
        let mut residual = vec![0.0f64; vocab_size];
        let mut residual_sum = 0.0f64;
        for (idx, &p_x) in p.iter().enumerate() {
            let q_x = match q_vec.as_ref() {
                Some(q) => q[idx],
                None => {
                    if idx == d_idx {
                        1.0
                    } else {
                        0.0
                    }
                }
            };
            let diff = (p_x - q_x).max(0.0);
            residual[idx] = diff;
            residual_sum += diff;
        }
        let u_resample = splitmix64_unit_f64(
            params.seed ^ nonce.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ RESAMPLE_STREAM_SALT,
        );
        let bonus_token = if residual_sum > 0.0 {
            sample_from_probs(&residual, u_resample)
        } else {
            sample_from_probs(&p, u_resample)
        };
        return Ok(SpeculativeVerifyResult {
            accepted_drafts: j,
            bonus_token,
        });
    }

    let bonus_nonce = base_step_nonce.wrapping_add(u64::try_from(k).unwrap_or(0));
    let bonus_token = sample_from_logits_with_params(target_logits_rows[k], params, bonus_nonce)?;
    Ok(SpeculativeVerifyResult {
        accepted_drafts: k,
        bonus_token,
    })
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
    use veriengine_step::ErrorCategory;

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

    #[test]
    fn speculative_verify_greedy_and_k0_match_single_step_sampler() {
        let r0 = [0.1f32, 3.5, 1.2, 3.5]; // argmax = 1 (lowest-ID tie-break)
        let r1 = [2.0f32, -1.0, 5.0, 0.0]; // argmax = 2
        let r2 = [4.0f32, 1.0, 0.5, 0.2]; // argmax = 0
        let r3 = [0.0f32, 0.1, 0.2, 7.0]; // argmax = 3
        let greedy = SamplingParams::greedy();

        // K = 0 exact parity with sample_from_logits_with_params (both greedy and stochastic).
        let stoch = SamplingParams {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 3,
            seed: 999,
        };
        for nonce in 0..16 {
            let expected = sample_from_logits_with_params(&r0, &stoch, nonce).unwrap();
            let got = verify_speculative_tokens(&[], &[&r0], None, &stoch, nonce).unwrap();
            assert_eq!(got.accepted_drafts, 0);
            assert_eq!(got.bonus_token, expected);
        }

        // All 3 drafts match greedy target -> accepted_drafts = 3, bonus = argmax(r3) = 3.
        let all_ok =
            verify_speculative_tokens(&[1, 2, 0], &[&r0, &r1, &r2, &r3], None, &greedy, 0).unwrap();
        assert_eq!(
            all_ok,
            SpeculativeVerifyResult {
                accepted_drafts: 3,
                bonus_token: 3
            }
        );

        // Partial acceptance: draft[0]=1 matches r0, draft[1]=0 mismatches argmax(r1)=2.
        let partial =
            verify_speculative_tokens(&[1, 0, 0], &[&r0, &r1, &r2, &r3], None, &greedy, 0).unwrap();
        assert_eq!(
            partial,
            SpeculativeVerifyResult {
                accepted_drafts: 1,
                bonus_token: 2
            }
        );

        // Zero acceptance: draft[0]=3 mismatches lowest-ID tie-break argmax(r0)=1.
        let none_ok =
            verify_speculative_tokens(&[3, 2, 0], &[&r0, &r1, &r2, &r3], None, &greedy, 0).unwrap();
        assert_eq!(
            none_ok,
            SpeculativeVerifyResult {
                accepted_drafts: 0,
                bonus_token: 1
            }
        );

        // Validation guards: OOB draft token & mismatched lengths fail cleanly with CallerApi.
        assert_eq!(
            verify_speculative_tokens(&[4], &[&r0, &r1], None, &greedy, 0)
                .unwrap_err()
                .category,
            ErrorCategory::CallerApi
        );
        assert_eq!(
            verify_speculative_tokens(&[1], &[&r0], None, &greedy, 0)
                .unwrap_err()
                .category,
            ErrorCategory::CallerApi
        );
    }

    #[test]
    fn speculative_verify_stochastic_preserves_exact_target_distribution_and_edge_cases() {
        let target_logits = [0.2f32, 1.4, -0.5, 0.9];
        let bonus_logits = [1.0f32, 0.0, 0.0, 0.0];
        let draft_logits_skewed = [3.0f32, -2.0, 2.5, -1.0];
        let params = SamplingParams {
            temperature: 0.85,
            top_p: 0.95,
            top_k: 4,
            seed: 42,
        };
        let exact_p = normalized_probs_for_params(&target_logits, &params, "test").unwrap();

        // 1. Point-mass drafts (`draft_logits_rows = None`) with fixed adversarial draft token 2:
        //    emitted token 0 (draft if accepted, else bonus_token) must follow exact_p!
        let trials = 40_000usize;
        let mut counts_pm = [0usize; 4];
        for t in 0..trials {
            let res = verify_speculative_tokens(
                &[2],
                &[&target_logits, &bonus_logits],
                None,
                &params,
                t as u64,
            )
            .unwrap();
            let first_tok = if res.accepted_drafts == 1 {
                2usize
            } else {
                res.bonus_token as usize
            };
            counts_pm[first_tok] += 1;
        }
        for i in 0..4 {
            let emp = (counts_pm[i] as f64) / (trials as f64);
            assert!(
                (emp - exact_p[i]).abs() < 0.015,
                "point-mass marginal mismatch at token {i}: emp={emp:.4}, exact={:.4}",
                exact_p[i]
            );
        }

        // 2. Stochastic draft distribution (`draft_logits_rows = Some(...)`):
        let draft_q = normalized_probs_for_params(&draft_logits_skewed, &params, "test").unwrap();
        let mut counts_st = [0usize; 4];
        for t in 0..trials {
            let u_draft =
                splitmix64_unit_f64(0x1234_5678u64 ^ (t as u64).wrapping_mul(0x517c_c1b7));
            let d = sample_from_probs(&draft_q, u_draft);
            let res = verify_speculative_tokens(
                &[d],
                &[&target_logits, &bonus_logits],
                Some(&[&draft_logits_skewed]),
                &params,
                (t as u64).wrapping_add(1_000_000),
            )
            .unwrap();
            let first_tok = if res.accepted_drafts == 1 {
                d as usize
            } else {
                res.bonus_token as usize
            };
            counts_st[first_tok] += 1;
        }
        for i in 0..4 {
            let emp = (counts_st[i] as f64) / (trials as f64);
            assert!(
                (emp - exact_p[i]).abs() < 0.015,
                "stochastic draft marginal mismatch at token {i}: emp={emp:.4}, exact={:.4}",
                exact_p[i]
            );
        }

        // 3. Edge cases: q_d == 0.0 (top_k=1 masks out draft token 2) and p == q (residual_sum == 0).
        let top1_params = SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 1,
            seed: 7,
        };
        let zero_q_res = verify_speculative_tokens(
            &[2],
            &[&target_logits, &bonus_logits],
            Some(&[&draft_logits_skewed]),
            &top1_params,
            0,
        )
        .unwrap();
        assert_eq!(zero_q_res.accepted_drafts, 0);
        assert_eq!(zero_q_res.bonus_token, 1);

        let eq_res = verify_speculative_tokens(
            &[1],
            &[&target_logits, &bonus_logits],
            Some(&[&target_logits]),
            &params,
            5,
        )
        .unwrap();
        assert_eq!(eq_res.accepted_drafts, 1);
    }
}
