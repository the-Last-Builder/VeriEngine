//! Pure-CPU `workload.toml` synthesis from recorded step traces with built-in `fidelity`
//! self-checking.
//!
//! Aggregates raw online [`StepTraceRow`] observations into compact weighted traffic buckets
//! `(program, is_single_token_step, batch_seqs, query_tokens, context_tokens)` and validates that
//! bucket-median timing accurately reproduces total observed trace GPU seconds before executing
//! hardware benchmarks.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::corpus::sha256_hex_bytes;
use crate::error::VerifyError;
use crate::step_trace::StepTraceRow;

/// Default maximum allowed relative total-time error (`5%`) for `workload.toml` fidelity checks.
pub const DEFAULT_MAX_FIDELITY_REL_ERROR: f64 = 0.05;

/// Configuration controlling trace-to-workload bucketing granularity and fidelity threshold.
#[derive(Clone, Debug, PartialEq)]
pub struct WorkloadSynthConfig {
    /// Maximum tolerated relative difference between bucket-predicted total time and observed
    /// trace total time (`|T_pred - T_actual| / T_actual`).
    pub max_fidelity_rel_error: f64,
    /// Optional explicit quantization bin edges for sequence counts (defaults to power-of-two + half-steps).
    pub seq_bins: Vec<usize>,
    /// Optional explicit quantization bin edges for total query tokens per step.
    pub query_bins: Vec<usize>,
    /// Optional explicit quantization bin edges for per-sequence context length.
    pub context_bins: Vec<usize>,
}

impl Default for WorkloadSynthConfig {
    fn default() -> Self {
        Self {
            max_fidelity_rel_error: DEFAULT_MAX_FIDELITY_REL_ERROR,
            seq_bins: vec![1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 256],
            query_bins: vec![
                1, 2, 4, 8, 16, 32, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 4096,
                8192,
            ],
            context_bins: vec![
                16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16_384, 32_768, 65_536, 131_072,
                262_144,
            ],
        }
    }
}

/// Top-level `[workload]` header inside `workload.toml`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkloadHeader {
    pub source_trace_sha256: String,
    pub total_steps: u64,
    pub total_observed_us: u64,
    pub fidelity_available: bool,
    pub fidelity_relative_error: f64,
    pub fidelity_wape: f64,
    pub fidelity_threshold: f64,
    pub fidelity_passed: bool,
}

/// One weighted execution scenario bucket inside `workload.toml` (`[[bucket]]`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkloadBucket {
    pub id: String,
    pub program: String,
    pub is_single_token_step: bool,
    pub batch_seqs: usize,
    pub query_tokens: usize,
    pub context_tokens: usize,
    pub weight: u64,
    pub observed_median_us: f64,
    pub observed_mean_us: f64,
}

/// Complete serializable `workload.toml` document pricing real traffic in weighted GPU seconds.
#[must_use]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkloadSpec {
    pub workload: WorkloadHeader,
    #[serde(rename = "bucket")]
    pub buckets: Vec<WorkloadBucket>,
}

impl WorkloadSpec {
    /// Total weighted step count across all buckets.
    #[must_use]
    pub fn total_weight(&self) -> u64 {
        self.buckets
            .iter()
            .fold(0u64, |acc, b| acc.saturating_add(b.weight))
    }

    /// Maximum single-sequence context length required across all buckets.
    #[must_use]
    pub fn max_context_tokens(&self) -> usize {
        self.buckets
            .iter()
            .map(|b| b.context_tokens)
            .max()
            .unwrap_or(1)
    }

    /// Maximum sequence batch size across all buckets.
    #[must_use]
    pub fn max_batch_seqs(&self) -> usize {
        self.buckets.iter().map(|b| b.batch_seqs).max().unwrap_or(1)
    }

    /// Synthesizes a compact representative default workload directly from model bounds when no
    /// online serving trace Parquet has been captured yet.
    pub fn default_synthetic(
        program: &str,
        max_batch_seqs: usize,
        max_batch_tokens: usize,
        max_context_tokens: usize,
    ) -> Self {
        let mut buckets = Vec::new();
        let max_s = max_batch_seqs.max(1);
        let max_t = max_batch_tokens.max(1);
        let ctx_short = (max_context_tokens / 4).clamp(4, max_context_tokens.max(4));
        let ctx_mid = (max_context_tokens / 2).clamp(ctx_short, max_context_tokens.max(4));

        // Representative single-token autoregressive steps across batch sizes up to max_s.
        let mut seq_points = vec![1usize];
        let mut s = 2usize;
        while s < max_s && s <= max_t {
            seq_points.push(s);
            s *= 2;
        }
        if max_s > 1 && max_s <= max_t && *seq_points.last().unwrap_or(&1) != max_s {
            seq_points.push(max_s);
        }
        for bs in seq_points {
            buckets.push(WorkloadBucket {
                id: format!("{program}_s1_b{bs}_c{ctx_mid}"),
                program: program.to_owned(),
                is_single_token_step: true,
                batch_seqs: bs,
                query_tokens: bs,
                context_tokens: ctx_mid,
                weight: (100u64 / (bs as u64)).max(10),
                observed_median_us: 0.0,
                observed_mean_us: 0.0,
            });
        }

        // Representative multi-token prompt chunk steps.
        let mut chunk_points = Vec::new();
        let mut q = 8usize.min(max_t).max(2);
        while q < max_t {
            if !chunk_points.contains(&q) {
                chunk_points.push(q);
            }
            q *= 2;
        }
        if max_t >= 2 && !chunk_points.contains(&max_t) {
            chunk_points.push(max_t);
        }
        for q_len in chunk_points {
            let ctx = q_len.max(ctx_short).min(max_context_tokens.max(q_len));
            buckets.push(WorkloadBucket {
                id: format!("{program}_chunk_q{q_len}_c{ctx}"),
                program: program.to_owned(),
                is_single_token_step: false,
                batch_seqs: 1,
                query_tokens: q_len,
                context_tokens: ctx,
                weight: 20,
                observed_median_us: 0.0,
                observed_mean_us: 0.0,
            });
        }

        let total_steps = buckets.iter().map(|b| b.weight).sum();
        Self {
            workload: WorkloadHeader {
                source_trace_sha256: std::iter::repeat_n('0', 64).collect(),
                total_steps,
                total_observed_us: 0,
                fidelity_available: false,
                fidelity_relative_error: 0.0,
                fidelity_wape: 0.0,
                fidelity_threshold: DEFAULT_MAX_FIDELITY_REL_ERROR,
                fidelity_passed: true,
            },
            buckets,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct BucketKey {
    program: String,
    is_single_token_step: bool,
    seq_bin: usize,
    query_bin: usize,
    ctx_bin: usize,
}

struct BucketAccum {
    seq_vals: Vec<usize>,
    query_vals: Vec<usize>,
    ctx_vals: Vec<usize>,
    step_us_vals: Vec<u64>,
}

/// Synthesizes a weighted [`WorkloadSpec`] from recorded [`StepTraceRow`] observations and
/// computes its `fidelity` self-check directly from the trace's observed `step_us`.
pub fn synthesize_workload(
    rows: &[StepTraceRow],
    source_trace_bytes: Option<&[u8]>,
    config: &WorkloadSynthConfig,
) -> Result<WorkloadSpec, VerifyError> {
    if rows.is_empty() {
        return Err(VerifyError::verify(
            "workload.trace",
            "at least 1 recorded StepTraceRow",
            "0 rows",
            "cannot synthesize workload.toml from an empty step trace",
        ));
    }
    if !config.max_fidelity_rel_error.is_finite() || config.max_fidelity_rel_error <= 0.0 {
        return Err(VerifyError::caller_api(
            "workload.max_fidelity_rel_error",
            "finite positive f64",
            config.max_fidelity_rel_error.to_string(),
            "fidelity threshold must be finite and positive",
        ));
    }

    let source_trace_sha256 = match source_trace_bytes {
        Some(bytes) => sha256_hex_bytes(bytes),
        None => {
            let mut canonical = Vec::new();
            for r in rows {
                canonical.extend_from_slice(&r.step.to_le_bytes());
                canonical.extend_from_slice(r.program.as_bytes());
                canonical.push(0);
                for &q in &r.q_lens {
                    canonical.extend_from_slice(&q.to_le_bytes());
                }
                for &s in &r.seq_lens {
                    canonical.extend_from_slice(&s.to_le_bytes());
                }
                canonical.extend_from_slice(&r.step_us.to_le_bytes());
            }
            sha256_hex_bytes(&canonical)
        }
    };

    let mut groups: BTreeMap<BucketKey, BucketAccum> = BTreeMap::new();
    let mut total_observed_us = 0u64;

    for row in rows {
        if row.q_lens.is_empty() || row.q_lens.len() != row.seq_lens.len() {
            continue;
        }
        let batch_seqs = row.q_lens.len();
        let query_tokens: usize = row.q_lens.iter().map(|&q| q as usize).sum();
        if query_tokens == 0 {
            continue;
        }
        let is_single_token_step = row.q_lens.iter().all(|&q| q == 1);
        let mean_ctx = row
            .seq_lens
            .iter()
            .map(|&s| s as usize)
            .sum::<usize>()
            .div_ceil(batch_seqs)
            .max(1);

        let key = BucketKey {
            program: if row.program.is_empty() {
                "default".to_owned()
            } else {
                row.program.clone()
            },
            is_single_token_step,
            seq_bin: quantize(batch_seqs, &config.seq_bins),
            query_bin: quantize(query_tokens, &config.query_bins),
            ctx_bin: quantize(mean_ctx, &config.context_bins),
        };
        let acc = groups.entry(key).or_insert_with(|| BucketAccum {
            seq_vals: Vec::new(),
            query_vals: Vec::new(),
            ctx_vals: Vec::new(),
            step_us_vals: Vec::new(),
        });
        acc.seq_vals.push(batch_seqs);
        acc.query_vals.push(query_tokens);
        acc.ctx_vals.push(mean_ctx);
        acc.step_us_vals.push(row.step_us);
        total_observed_us = total_observed_us.saturating_add(row.step_us);
    }

    if groups.is_empty() {
        return Err(VerifyError::verify(
            "workload.trace",
            "at least 1 non-empty scheduled step row",
            "0 valid rows",
            "all step trace rows were empty or malformed",
        ));
    }

    let mut buckets = Vec::with_capacity(groups.len());
    let mut total_steps = 0u64;
    let mut predicted_total_us = 0.0f64;
    let mut abs_step_err_sum = 0.0f64;

    for (idx, (key, mut acc)) in groups.into_iter().enumerate() {
        let weight = acc.step_us_vals.len() as u64;
        total_steps = total_steps.saturating_add(weight);
        let rep_seqs = median_usize(&mut acc.seq_vals).max(1);
        let mut rep_query = median_usize(&mut acc.query_vals).max(1);
        if key.is_single_token_step {
            rep_query = rep_seqs;
        }
        let rep_ctx = median_usize(&mut acc.ctx_vals).max(rep_query.div_ceil(rep_seqs));
        let med_us = median_u64_f64(&mut acc.step_us_vals);
        let mean_us = acc.step_us_vals.iter().map(|&v| v as f64).sum::<f64>() / (weight as f64);

        predicted_total_us += (weight as f64) * med_us;
        for &obs in &acc.step_us_vals {
            abs_step_err_sum += (obs as f64 - med_us).abs();
        }

        let mode_tag = if key.is_single_token_step {
            "s1"
        } else {
            "chunk"
        };
        buckets.push(WorkloadBucket {
            id: format!(
                "{}_{mode_tag}_b{}_q{}_c{}_{idx}",
                key.program, rep_seqs, rep_query, rep_ctx
            ),
            program: key.program,
            is_single_token_step: key.is_single_token_step,
            batch_seqs: rep_seqs,
            query_tokens: rep_query,
            context_tokens: rep_ctx,
            weight,
            observed_median_us: med_us,
            observed_mean_us: mean_us,
        });
    }

    let (fidelity_available, fidelity_relative_error, fidelity_wape, fidelity_passed) =
        if total_observed_us > 0 {
            let actual = total_observed_us as f64;
            let rel_err = (predicted_total_us - actual).abs() / actual;
            let wape = abs_step_err_sum / actual;
            (
                true,
                rel_err,
                wape,
                rel_err <= config.max_fidelity_rel_error,
            )
        } else {
            (false, 0.0, 0.0, true)
        };

    Ok(WorkloadSpec {
        workload: WorkloadHeader {
            source_trace_sha256,
            total_steps,
            total_observed_us,
            fidelity_available,
            fidelity_relative_error,
            fidelity_wape,
            fidelity_threshold: config.max_fidelity_rel_error,
            fidelity_passed,
        },
        buckets,
    })
}

/// Parses a `workload.toml` string strictly.
pub fn parse_workload_toml(raw: &str, subject: &str) -> Result<WorkloadSpec, VerifyError> {
    let spec: WorkloadSpec = toml::from_str(raw).map_err(|err| {
        VerifyError::verify(
            subject,
            "valid workload.toml document",
            err.to_string(),
            "failed to parse workload.toml",
        )
    })?;
    if spec.buckets.is_empty() {
        return Err(VerifyError::verify(
            format!("{subject}.bucket"),
            "at least 1 workload bucket",
            "0 buckets",
            "workload.toml must contain at least one [[bucket]] entry",
        ));
    }
    for (idx, b) in spec.buckets.iter().enumerate() {
        if b.batch_seqs == 0 || b.query_tokens == 0 || b.context_tokens == 0 || b.weight == 0 {
            return Err(VerifyError::verify(
                format!("{subject}.bucket[{idx}]"),
                "positive batch_seqs, query_tokens, context_tokens, and weight",
                format!(
                    "batch_seqs={}, query_tokens={}, context_tokens={}, weight={}",
                    b.batch_seqs, b.query_tokens, b.context_tokens, b.weight
                ),
                "invalid zero dimension or weight in workload.toml bucket",
            ));
        }
    }
    Ok(spec)
}

/// Serializes a [`WorkloadSpec`] to deterministic TOML text.
pub fn format_workload_toml(spec: &WorkloadSpec) -> Result<String, VerifyError> {
    toml::to_string_pretty(spec).map_err(|err| {
        VerifyError::verify(
            "workload.toml",
            "serializable WorkloadSpec",
            err.to_string(),
            "failed to serialize workload.toml",
        )
    })
}

fn quantize(val: usize, bins: &[usize]) -> usize {
    for &edge in bins {
        if val <= edge {
            return edge;
        }
    }
    val.next_power_of_two()
}

fn median_usize(vals: &mut [usize]) -> usize {
    vals.sort_unstable();
    vals[vals.len() / 2]
}

fn median_u64_f64(vals: &mut [u64]) -> f64 {
    vals.sort_unstable();
    let n = vals.len();
    if n.is_multiple_of(2) {
        ((vals[n / 2 - 1] as f64) + (vals[n / 2] as f64)) * 0.5
    } else {
        vals[n / 2] as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workload_synthesis_buckets_trace_checks_fidelity_and_roundtrips_toml() {
        let mut rows = Vec::new();
        for s in 0..40u64 {
            rows.push(StepTraceRow {
                step: s + 1,
                program: "forward".to_owned(),
                q_lens: vec![1, 1, 1, 1],
                seq_lens: vec![120, 124, 128, 122],
                step_us: 200 + (s % 5) * 2,
            });
        }
        for s in 0..10u64 {
            rows.push(StepTraceRow {
                step: 41 + s,
                program: "forward".to_owned(),
                q_lens: vec![64],
                seq_lens: vec![64],
                step_us: 900 + (s % 3) * 10,
            });
        }
        let spec =
            synthesize_workload(&rows, None, &WorkloadSynthConfig::default()).expect("synthesize");
        assert_eq!(spec.workload.total_steps, 50);
        assert!(spec.workload.fidelity_available);
        assert!(spec.workload.fidelity_passed);
        assert!(spec.workload.fidelity_relative_error < 0.02);
        assert_eq!(spec.buckets.len(), 2);

        let toml_text = format_workload_toml(&spec).expect("format");
        let parsed = parse_workload_toml(&toml_text, "workload.toml").expect("parse");
        assert_eq!(parsed, spec);
    }

    #[test]
    fn workload_fidelity_flags_skewed_bucket_outlier() {
        // Put wildly different latencies into the same bin so median diverges from mean/sum!
        let rows = vec![
            StepTraceRow {
                step: 1,
                program: "p".to_owned(),
                q_lens: vec![1],
                seq_lens: vec![16],
                step_us: 100,
            },
            StepTraceRow {
                step: 2,
                program: "p".to_owned(),
                q_lens: vec![1],
                seq_lens: vec![16],
                step_us: 100,
            },
            StepTraceRow {
                step: 3,
                program: "p".to_owned(),
                q_lens: vec![1],
                seq_lens: vec![16],
                step_us: 1000,
            },
        ];
        let spec =
            synthesize_workload(&rows, None, &WorkloadSynthConfig::default()).expect("synthesize");
        assert!(spec.workload.fidelity_available);
        assert!(!spec.workload.fidelity_passed);
        assert!(spec.workload.fidelity_relative_error > 0.5);
    }
}
