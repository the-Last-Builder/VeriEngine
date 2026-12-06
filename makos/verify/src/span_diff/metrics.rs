//! Dtype-aware numerical difference metrics (max/mean abs diff, RMSE, cosine similarity, NaN).

use makos_step::DType;
use serde::{Deserialize, Serialize};

use crate::error::VerifyError;
use crate::runner::{ResourceId, bf16_to_f32, f16_to_f32};

/// Dtype-aware numerical difference metrics comparing two byte slices of one resource.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResourceDiffMetrics {
    pub resource: String,
    pub dtype: String,
    pub total_bytes: usize,
    pub mismatch_bytes: usize,
    pub first_mismatch_offset: Option<usize>,
    pub nan_count_a: usize,
    pub nan_count_b: usize,
    pub max_abs_diff: f64,
    pub mean_abs_diff: f64,
    pub rmse: f64,
    pub cosine_sim: f64,
    pub exceeds_tolerance: bool,
}

/// Computes dtype-aware numerical metrics comparing raw little-endian bytes `a` vs `b`.
pub fn dtype_diff_metrics(
    resource: &ResourceId,
    dtype: Option<DType>,
    a: &[u8],
    b: &[u8],
    atol: f64,
    rtol: f64,
) -> Result<ResourceDiffMetrics, VerifyError> {
    if a.len() != b.len() {
        return Err(VerifyError::verify(
            format!("diff.{}", resource.label()),
            format!("{} bytes matching reference", a.len()),
            format!("{} bytes", b.len()),
            "resource byte length mismatch between graph A and graph B",
        ));
    }

    let mut mismatch_bytes = 0usize;
    let mut first_mismatch_offset = None;
    for (idx, (&ba, &bb)) in a.iter().zip(b.iter()).enumerate() {
        if ba != bb {
            mismatch_bytes += 1;
            if first_mismatch_offset.is_none() {
                first_mismatch_offset = Some(idx);
            }
        }
    }

    let dtype_label = match dtype {
        Some(dt) => format!("{dt:?}"),
        None => "OpaqueBytes".to_owned(),
    };

    match dtype {
        Some(DType::F32) if a.len().is_multiple_of(4) => {
            let va: Vec<f64> = a
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f64::from(f32::from_le_bytes(c)))
                .collect();
            let vb: Vec<f64> = b
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f64::from(f32::from_le_bytes(c)))
                .collect();
            Ok(float_vec_metrics(
                resource.label(),
                dtype_label,
                a.len(),
                mismatch_bytes,
                first_mismatch_offset,
                &va,
                &vb,
                atol,
                rtol,
            ))
        }
        Some(DType::BF16) if a.len().is_multiple_of(2) => {
            let va: Vec<f64> = a
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f64::from(bf16_to_f32(u16::from_le_bytes(c))))
                .collect();
            let vb: Vec<f64> = b
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f64::from(bf16_to_f32(u16::from_le_bytes(c))))
                .collect();
            Ok(float_vec_metrics(
                resource.label(),
                dtype_label,
                a.len(),
                mismatch_bytes,
                first_mismatch_offset,
                &va,
                &vb,
                atol,
                rtol,
            ))
        }
        Some(DType::F16) if a.len().is_multiple_of(2) => {
            let va: Vec<f64> = a
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f64::from(f16_to_f32(u16::from_le_bytes(c))))
                .collect();
            let vb: Vec<f64> = b
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f64::from(f16_to_f32(u16::from_le_bytes(c))))
                .collect();
            Ok(float_vec_metrics(
                resource.label(),
                dtype_label,
                a.len(),
                mismatch_bytes,
                first_mismatch_offset,
                &va,
                &vb,
                atol,
                rtol,
            ))
        }
        _ => {
            // Exact byte/integer comparison (also applies to opaque State pools unless BF16/F32).
            let max_abs = if mismatch_bytes > 0 {
                a.iter()
                    .zip(b.iter())
                    .map(|(&x, &y)| f64::from((x as i16 - y as i16).abs()))
                    .fold(0.0f64, f64::max)
            } else {
                0.0
            };
            Ok(ResourceDiffMetrics {
                resource: resource.label(),
                dtype: dtype_label,
                total_bytes: a.len(),
                mismatch_bytes,
                first_mismatch_offset,
                nan_count_a: 0,
                nan_count_b: 0,
                max_abs_diff: max_abs,
                mean_abs_diff: if a.is_empty() {
                    0.0
                } else {
                    (mismatch_bytes as f64) / (a.len() as f64)
                },
                rmse: max_abs,
                cosine_sim: if mismatch_bytes == 0 { 1.0 } else { 0.0 },
                exceeds_tolerance: mismatch_bytes > 0,
            })
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn float_vec_metrics(
    resource: String,
    dtype: String,
    total_bytes: usize,
    mismatch_bytes: usize,
    first_mismatch_offset: Option<usize>,
    va: &[f64],
    vb: &[f64],
    atol: f64,
    rtol: f64,
) -> ResourceDiffMetrics {
    let mut nan_count_a = 0usize;
    let mut nan_count_b = 0usize;
    let mut max_abs = 0.0f64;
    let mut sum_abs = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    let mut exceeds = false;
    let mut finite_pairs = 0usize;

    for (&x, &y) in va.iter().zip(vb.iter()) {
        if !x.is_finite() {
            nan_count_a += 1;
        }
        if !y.is_finite() {
            nan_count_b += 1;
        }
        if !x.is_finite() || !y.is_finite() {
            if x.is_nan() != y.is_nan() || x != y {
                exceeds = true;
            }
            continue;
        }
        let d = (x - y).abs();
        if d > atol + rtol * x.abs().max(y.abs()) {
            exceeds = true;
        }
        if d > max_abs {
            max_abs = d;
        }
        sum_abs += d;
        sum_sq += d * d;
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
        finite_pairs += 1;
    }

    let mean_abs = if finite_pairs == 0 {
        0.0
    } else {
        sum_abs / (finite_pairs as f64)
    };
    let rmse = if finite_pairs == 0 {
        0.0
    } else {
        (sum_sq / (finite_pairs as f64)).sqrt()
    };
    let denom = norm_a.sqrt() * norm_b.sqrt();
    let cosine_sim = if denom > 0.0 {
        (dot / denom).clamp(-1.0, 1.0)
    } else if max_abs == 0.0 {
        1.0
    } else {
        0.0
    };

    ResourceDiffMetrics {
        resource,
        dtype,
        total_bytes,
        mismatch_bytes,
        first_mismatch_offset,
        nan_count_a,
        nan_count_b,
        max_abs_diff: max_abs,
        mean_abs_diff: mean_abs,
        rmse,
        cosine_sim,
        exceeds_tolerance: exceeds || nan_count_a > 0 || nan_count_b > 0,
    }
}
