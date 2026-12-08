//! Pure-CPU execution traits ([`LogitsRunner`], [`SpanDiffRunner`]) and exact numerical helpers
//! (`log_softmax_top_k`, `log_softmax_teacher_force`, deterministic sampling, BF16/F16 conversion).

use std::ops::Range;

pub use makos_contract::{
    TopKStep, log_softmax_top_k, sample_from_logits, sample_from_logits_with_params,
};
pub use makos_step::{VerifiedStepGraph, bf16_to_f32, f16_to_f32, f32_to_bf16};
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
}
