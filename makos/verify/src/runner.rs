//! Pure-CPU execution traits ([`LogitsRunner`], [`SpanDiffRunner`]) and exact numerical helpers
//! (`log_softmax_top_k`, `log_softmax_teacher_force`, deterministic sampling, BF16/F16 conversion).

use std::ops::Range;

use makos_step::VerifiedStepGraph;
use serde::{Deserialize, Serialize};

use crate::error::VerifyError;

/// Sampling and batching parameters recorded in a frozen `e2e-logits` Parquet baseline.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RecordSampling {
    /// Sampling temperature (`0.0` = deterministic greedy argmax).
    pub temperature: f32,
    /// Deterministic PRNG seed used when `temperature > 0.0`.
    pub seed: u64,
    /// Primary concurrency batch size used when recording baseline trajectories.
    pub record_batch_size: usize,
    /// Alternate batch size used during self-calibrated noise replay (`!= record_batch_size` when possible).
    pub noise_batch_size: usize,
}

impl Default for RecordSampling {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            seed: 42,
            record_batch_size: 4,
            noise_batch_size: 1,
        }
    }
}

/// Top-K pre-temperature log-probability distribution captured for one generation step.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TopKStep {
    pub top_ids: Vec<u32>,
    pub top_logprobs: Vec<f32>,
    pub non_finite_count: usize,
}

/// Complete trajectory recorded for one conversation during `record`.
#[derive(Clone, Debug, PartialEq)]
pub struct GeneratedTrajectory {
    pub output_tokens: Vec<u32>,
    pub steps: Vec<TopKStep>,
}

/// Input specification for teacher-forcing one conversation against baseline tokens.
#[derive(Clone, Copy, Debug)]
pub struct TeacherForceItem<'a> {
    pub prompt: &'a [u32],
    pub output: &'a [u32],
    /// Baseline `top_ids[step]` for each step `0..output.len()`, used to evaluate candidate
    /// exact log-probabilities on the baseline's top-K support.
    pub reference_top_ids: &'a [Vec<u32>],
}

/// Per-step candidate teacher-forcing output evaluated against baseline top-K support.
#[derive(Clone, Debug, PartialEq)]
pub struct TeacherForceStep {
    pub top_ids: Vec<u32>,
    pub top_logprobs: Vec<f32>,
    /// Candidate exact log-probabilities aligned 1:1 with `reference_top_ids[step]`.
    pub aligned_logprobs: Vec<f32>,
    /// Sum of candidate probabilities `sum_i exp(aligned_logprobs[i])` over `reference_top_ids[step]`.
    pub aligned_mass: f64,
    pub non_finite_count: usize,
}

/// Per-conversation result of teacher-forcing replay.
#[derive(Clone, Debug, PartialEq)]
pub struct TeacherForceResult {
    pub steps: Vec<TeacherForceStep>,
}

/// Pure-CPU execution backend abstraction for `e2e-logits` recording, evaluation, and
/// `batch_invariant` verification.
///
/// Real GPU commands wrap `ModelPackage` + `Engine` + `Pool`; pure-CPU unit tests plug in a
/// lightweight deterministic fake implementation.
pub trait LogitsRunner {
    /// Content digest (64-hex SHA-256) identifying the active execution graph / profile manifest.
    fn manifest_sha256(&self) -> &str;

    /// Vocabulary size of the model's logits output.
    fn vocab_size(&self) -> usize;

    /// End-of-sequence token IDs that stop autoregressive generation during `record`.
    fn eos_token_ids(&self) -> &[u32];

    /// Generates continuations for `prompts` (capped at `max_output_tokens[i]`) at concurrency
    /// `batch_size`, capturing pre-temperature `top_k` log-probabilities at every emitted step.
    fn generate_batch(
        &mut self,
        prompts: &[&[u32]],
        max_output_tokens: &[usize],
        sampling: &RecordSampling,
        batch_size: usize,
        top_k: usize,
    ) -> Result<Vec<GeneratedTrajectory>, VerifyError>;

    /// Replays each `(prompt, output)` pair via teacher-forcing through the real prompt and
    /// autoregressive step paths at concurrency `batch_size`, returning candidate `top_k`
    /// distributions and exact log-probabilities at each baseline `reference_top_ids`.
    fn teacher_force_batch(
        &mut self,
        items: &[TeacherForceItem<'_>],
        batch_size: usize,
        top_k: usize,
    ) -> Result<Vec<TeacherForceResult>, VerifyError>;

    /// Evaluates the next-token raw `f32` logits vector for each prompt at concurrency
    /// `batch_size` (used by the strict bit-identical `batch_invariant` verification gate).
    fn eval_raw_logits_batch(
        &mut self,
        prompts: &[&[u32]],
        batch_size: usize,
    ) -> Result<Vec<Vec<f32>>, VerifyError>;

    /// Evaluates the next-token raw `f32` logits vector for each `(prefix, next_token)` single-token
    /// autoregressive step pair at concurrency `batch_size` (ingests `prefix`, then runs a
    /// single-token step feeding `next_token` at `pos = prefix.len()`).
    fn eval_step_raw_logits_batch(
        &mut self,
        items: &[(&[u32], u32)],
        batch_size: usize,
    ) -> Result<Vec<Vec<f32>>, VerifyError>;
}

/// Identifier of one mutable GPU/host resource tracked by 64-byte write-set snapshots.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ResourceId {
    Buffer(String),
    State(String),
}

impl ResourceId {
    /// Human-readable dotted resource label (`buffers.<name>` or `states.<name>`).
    pub fn label(&self) -> String {
        match self {
            ResourceId::Buffer(name) => format!("buffers.{name}"),
            ResourceId::State(name) => format!("states.{name}"),
        }
    }
}

/// Pure-CPU execution backend abstraction for A/B 64-byte write-set Span differential replay.
///
/// Enforces single-resident-weight memory usage: the driver runs reference graph A, captures
/// compact 64B write-set deltas, invokes [`SpanDiffRunner::switch_to_candidate`] (which performs
/// `Engine::swap_graph` with zero double weight VRAM), and replays narrowed call spans on B.
pub trait SpanDiffRunner {
    /// Reference verified graph A.
    fn graph_a(&self) -> &VerifiedStepGraph;

    /// Candidate verified graph B.
    fn graph_b(&self) -> &VerifiedStepGraph;

    /// Resets all mutable buffers and touched state pages/slots back to the exact initial state
    /// at the start of the target step (before call 0 executes).
    fn reset_to_step_start(&mut self) -> Result<(), VerifyError>;

    /// Executes calls `call_range` (`start..end`) of `program` on the currently loaded graph
    /// (graph A before [`SpanDiffRunner::switch_to_candidate`], graph B after) in eager mode and
    /// synchronizes before returning.
    fn run_call_range(
        &mut self,
        program: &str,
        call_range: Range<usize>,
    ) -> Result<(), VerifyError>;

    /// Reads the active byte view of mutable resource `res` for the target step.
    fn read_resource(&self, res: &ResourceId) -> Result<Vec<u8>, VerifyError>;

    /// Writes `bytes` at `byte_offset` into the active byte view of mutable resource `res`.
    fn write_resource_slice(
        &mut self,
        res: &ResourceId,
        byte_offset: u64,
        bytes: &[u8],
    ) -> Result<(), VerifyError>;

    /// Unloads graph A's execution profile and loads graph B via `swap_graph` (reusing resident
    /// weights at identical addresses with zero disk reads).
    fn switch_to_candidate(&mut self) -> Result<(), VerifyError>;
}

// ============================================================================
// Exact f64 Log-Softmax, Top-K Selection, Deterministic Sampling & Float Codecs
// ============================================================================

/// Computes exact `f64` log-softmax over `logits` and extracts the top `k` `(token_id, logprob)`
/// pairs ordered by descending logprob (ties broken deterministically by ascending `token_id`).
pub fn log_softmax_top_k(logits: &[f32], top_k: usize) -> Result<TopKStep, VerifyError> {
    if logits.is_empty() {
        return Err(VerifyError::caller_api(
            "log_softmax_top_k",
            "non-empty logits slice",
            "0 elements",
            "logits slice must not be empty",
        ));
    }
    if top_k == 0 {
        return Err(VerifyError::caller_api(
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

/// Computes exact `f64` log-softmax over candidate `logits`, returning both candidate's own
/// `top_k` distribution AND candidate's exact log-probabilities at every token in `reference_top_ids`.
pub fn log_softmax_teacher_force(
    logits: &[f32],
    reference_top_ids: &[u32],
    top_k: usize,
) -> Result<TeacherForceStep, VerifyError> {
    let top = log_softmax_top_k(logits, top_k)?;
    if top.non_finite_count > 0 {
        return Ok(TeacherForceStep {
            top_ids: top.top_ids,
            top_logprobs: top.top_logprobs,
            aligned_logprobs: vec![f32::NAN; reference_top_ids.len()],
            aligned_mass: f64::NAN,
            non_finite_count: top.non_finite_count,
        });
    }

    let mut max_val = f64::NEG_INFINITY;
    for &x in logits {
        let v = f64::from(x);
        if v > max_val {
            max_val = v;
        }
    }
    let mut sum_exp = 0.0f64;
    for &x in logits {
        sum_exp += (f64::from(x) - max_val).exp();
    }
    let lse = max_val + sum_exp.ln();

    let mut aligned_logprobs = Vec::with_capacity(reference_top_ids.len());
    let mut aligned_mass = 0.0f64;
    for &tok_id in reference_top_ids {
        let idx = tok_id as usize;
        let Some(&raw_logit) = logits.get(idx) else {
            return Err(VerifyError::verify(
                "teacher_force.reference_top_id",
                format!("token id < vocab_size ({})", logits.len()),
                tok_id.to_string(),
                "baseline top_id exceeds candidate vocabulary size",
            ));
        };
        let lp = f64::from(raw_logit) - lse;
        aligned_logprobs.push(lp as f32);
        aligned_mass += lp.exp();
    }

    Ok(TeacherForceStep {
        top_ids: top.top_ids,
        top_logprobs: top.top_logprobs,
        aligned_logprobs,
        aligned_mass,
        non_finite_count: 0,
    })
}

/// Deterministic token sampler from raw `f32` logits:
/// - `temperature <= 0.0`: exact greedy argmax (ties broken by lowest token ID);
/// - `temperature > 0.0`: deterministic SplitMix64 inverse-CDF sampling over exact softmax.
pub fn sample_from_logits(
    logits: &[f32],
    temperature: f32,
    seed: u64,
    step_nonce: u64,
) -> Result<u32, VerifyError> {
    if logits.is_empty() {
        return Err(VerifyError::caller_api(
            "sample_from_logits",
            "non-empty logits slice",
            "0 elements",
            "cannot sample from empty logits",
        ));
    }
    if temperature <= 0.0 {
        let mut best_id = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        for (idx, &v) in logits.iter().enumerate() {
            if !v.is_finite() {
                return Err(VerifyError::cuda_driver(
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
            return Err(VerifyError::cuda_driver(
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

/// Deterministic token sampler supporting temperature, `top_k` (`0` = disabled), and nucleus
/// `top_p` (`1.0` = disabled).
///
/// When `temperature <= 0.0`, delegates directly to exact greedy argmax in [`sample_from_logits`].
/// When `top_k == 0` and `top_p >= 1.0`, delegates directly to [`sample_from_logits`].
pub fn sample_from_logits_with_params(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    top_k: u32,
    seed: u64,
    step_nonce: u64,
) -> Result<u32, VerifyError> {
    if temperature <= 0.0 || (top_k == 0 && top_p >= 1.0) {
        return sample_from_logits(logits, temperature, seed, step_nonce);
    }
    if logits.is_empty() {
        return Err(VerifyError::caller_api(
            "sample_from_logits_with_params",
            "non-empty logits slice",
            "0 elements",
            "cannot sample from empty logits",
        ));
    }
    if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
        return Err(VerifyError::caller_api(
            "sample_from_logits_with_params.top_p",
            "finite value in (0.0, 1.0]",
            top_p.to_string(),
            "invalid top_p parameter",
        ));
    }

    let inv_temp = 1.0f64 / f64::from(temperature);
    let mut max_val = f64::NEG_INFINITY;
    let mut candidates: Vec<(u32, f64)> = Vec::with_capacity(logits.len());
    for (idx, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            return Err(VerifyError::cuda_driver(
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
    let keep_k = if top_k > 0 {
        (top_k as usize).min(candidates.len())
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

    let mut weights: Vec<(u32, f64)> = Vec::with_capacity(candidates.len());
    let mut total_w = 0.0f64;
    for (id, scaled) in candidates {
        let w = (scaled - max_val).exp();
        total_w += w;
        weights.push((id, w));
    }

    // Apply nucleus top-p cutoff while always retaining at least the top-1 token.
    let mut filtered_total = total_w;
    if top_p < 1.0 && total_w > 0.0 {
        let threshold = f64::from(top_p) * total_w;
        let mut cum = 0.0f64;
        let mut keep = weights.len();
        for (idx, &(_, w)) in weights.iter().enumerate() {
            cum += w;
            if cum >= threshold {
                keep = idx + 1;
                break;
            }
        }
        weights.truncate(keep.max(1));
        filtered_total = weights.iter().map(|&(_, w)| w).sum();
    }

    let u = splitmix64_unit_f64(seed ^ step_nonce.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    let target = u * filtered_total;
    let mut acc = 0.0f64;
    for &(id, w) in &weights {
        acc += w;
        if acc >= target {
            return Ok(id);
        }
    }
    Ok(weights.last().map(|&(id, _)| id).unwrap_or(0))
}

fn better_pair(lhs: (u32, f64), rhs: (u32, f64)) -> bool {
    match lhs.1.total_cmp(&rhs.1) {
        std::cmp::Ordering::Greater => true,
        std::cmp::Ordering::Less => false,
        std::cmp::Ordering::Equal => lhs.0 < rhs.0,
    }
}

fn splitmix64_unit_f64(mut x: u64) -> f64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    // Map top 53 bits to [0, 1).
    ((x >> 11) as f64) * (1.0f64 / ((1u64 << 53) as f64))
}

/// Converts IEEE-754 `bfloat16` bits to `f32`.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Converts `f32` to IEEE-754 `bfloat16` bits using round-to-nearest-even.
#[inline]
pub fn f32_to_bf16(val: f32) -> u16 {
    let bits = val.to_bits();
    let exp = bits & 0x7f80_0000;
    let mant = bits & 0x007f_ffff;
    if exp == 0x7f80_0000 && mant != 0 {
        // Canonical quiet NaN.
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fffu32 + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Converts IEEE-754 `float16` bits to `f32`.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal half-precision value.
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        let f32_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f32_exp | (m << 13));
    }
    if exp == 31 {
        let f32_mant = if mant == 0 {
            0
        } else {
            (mant << 13) | 0x0040_0000
        };
        return f32::from_bits(sign | 0x7f80_0000 | f32_mant);
    }
    let f32_exp = (exp + (127 - 15)) << 23;
    f32::from_bits(sign | f32_exp | (mant << 13))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_softmax_and_sampling_are_exact_and_deterministic() {
        let logits = [1000.0f32, 1002.0, 999.0, 1002.0];
        let top = log_softmax_top_k(&logits, 3).unwrap();
        assert_eq!(top.non_finite_count, 0);
        // Tie between idx 1 and idx 3 must break by ascending token ID.
        assert_eq!(top.top_ids, vec![1, 3, 0]);
        assert!((top.top_logprobs[0] - top.top_logprobs[1]).abs() < 1e-6);

        let tf = log_softmax_teacher_force(&logits, &[3, 2, 1], 2).unwrap();
        assert_eq!(tf.top_ids, vec![1, 3]);
        assert!((tf.aligned_logprobs[0] - top.top_logprobs[1]).abs() < 1e-6);
        assert!((tf.aligned_mass - (1.0 - f64::from(top.top_logprobs[2]).exp())).abs() < 1e-5);

        assert_eq!(sample_from_logits(&logits, 0.0, 7, 0).unwrap(), 1);
        let s1 = sample_from_logits(&logits, 0.8, 123, 5).unwrap();
        let s2 = sample_from_logits(&logits, 0.8, 123, 5).unwrap();
        assert_eq!(s1, s2);
    }

    #[test]
    fn bf16_and_f16_conversions_handle_special_values() {
        for v in [0.0f32, -0.0, 1.0, -3.5, 65504.0, 1e-4] {
            let b = f32_to_bf16(v);
            let round = bf16_to_f32(b);
            assert!((round - v).abs() <= v.abs() * 0.01 + 1e-6);
        }
        assert!(bf16_to_f32(f32_to_bf16(f32::NAN)).is_nan());
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert!(f16_to_f32(0x7e00).is_nan());
        assert!(f16_to_f32(0x7c00).is_infinite());
    }
}
