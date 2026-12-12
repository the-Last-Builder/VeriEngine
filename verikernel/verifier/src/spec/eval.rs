//! Pure mathematical N-D reference evaluator and byte-exact encoder for `OpSpec` compositional
//! pure-tensor DAGs.

use super::{
    BlockQuantFormat, BufferAccess, BufferElemInvariant, OpSpec, ParamSpec, PointwiseOp,
    ReduceKind, ScatterMode, ShapeDimExpr, SpecDType, TensorNode,
};
use crate::hw_numerics::{
    bf16_to_f32, cvt_f32x2_to_e2m1x2_rn_satfinite, e2m1_to_f32, e4m3_to_f32, f16_to_f32,
    f32_to_bf16_rn, f32_to_e2m1_rn_satfinite, f32_to_e4m3_rn_satfinite, f32_to_f16_rn,
    f32_to_ue8m0_rp_satfinite, ue4m3_to_f32, ue8m0_to_f32,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Concrete input tensors and scalars for evaluating `OpSpec` mathematically.
#[derive(Clone, Debug, Default)]
pub struct ConcreteInputs {
    pub dims: BTreeMap<String, usize>,
    pub raw_buffers: BTreeMap<String, Vec<u8>>,
    pub scalars_f64: BTreeMap<String, f64>,
    pub scalars_u64: BTreeMap<String, u64>,
}

/// Error during pure mathematical `OpSpec` evaluation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvalError {
    pub message: String,
}

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "spec eval error: {}", self.message)
    }
}

/// Exact `f64` mathematical output values paired with cancellation-free term magnitudes.
#[derive(Clone, Debug, PartialEq)]
pub struct EvalOutputWithMagnitude {
    pub exact: Vec<f64>,
    pub magnitude: Vec<f64>,
}

#[derive(Clone, Debug)]
struct EvalTensor {
    dims: Vec<usize>,
    data: Vec<f64>,
    mag: Vec<f64>,
    from_legacy_reduce_1d: bool,
}

fn abs_vec(data: &[f64]) -> Vec<f64> {
    data.iter().map(|v| v.abs()).collect()
}

#[derive(Clone, Debug)]
struct RawTensor {
    dtype: SpecDType,
    bytes: Vec<u8>,
}

struct EvalOutputs {
    tensors: BTreeMap<String, EvalTensor>,
    quantized_raw: BTreeMap<String, RawTensor>,
    param_dtypes: BTreeMap<String, SpecDType>,
    param_storage_elems: BTreeMap<String, usize>,
}

fn resolve_dim(expr: &str, dims: &BTreeMap<String, usize>) -> Result<usize, EvalError> {
    let parsed = ShapeDimExpr::parse(expr).map_err(|message| EvalError { message })?;
    parsed.eval(dims).map_err(|message| EvalError { message })
}

fn normalize_axis(axis: isize, rank: usize) -> Result<usize, EvalError> {
    super::normalize_axis(axis, rank).map_err(|message| EvalError { message })
}

fn row_major_strides(dims: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; dims.len()];
    for i in (0..dims.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1].saturating_mul(dims[i + 1]);
    }
    strides
}

fn get_f64(slice: &[f64], idx: usize, ctx: &str) -> Result<f64, EvalError> {
    slice.get(idx).copied().ok_or_else(|| EvalError {
        message: format!("index {idx} out of bounds (len {}) in {ctx}", slice.len()),
    })
}

fn get_u8(slice: &[u8], idx: usize, ctx: &str) -> Result<u8, EvalError> {
    slice.get(idx).copied().ok_or_else(|| EvalError {
        message: format!(
            "byte index {idx} out of bounds (len {}) in {ctx}",
            slice.len()
        ),
    })
}

fn read_le_u16(bytes: &[u8], elem_idx: usize) -> Result<u16, EvalError> {
    let off = elem_idx.checked_mul(2).ok_or_else(|| EvalError {
        message: "u16 byte offset overflow".to_string(),
    })?;
    let slice = bytes.get(off..off + 2).ok_or_else(|| EvalError {
        message: "16-bit buffer too short".to_string(),
    })?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_le_u32(bytes: &[u8], elem_idx: usize) -> Result<u32, EvalError> {
    let off = elem_idx.checked_mul(4).ok_or_else(|| EvalError {
        message: "u32 byte offset overflow".to_string(),
    })?;
    let slice = bytes.get(off..off + 4).ok_or_else(|| EvalError {
        message: "32-bit buffer too short".to_string(),
    })?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_le_u64(bytes: &[u8], elem_idx: usize) -> Result<u64, EvalError> {
    let off = elem_idx.checked_mul(8).ok_or_else(|| EvalError {
        message: "u64 byte offset overflow".to_string(),
    })?;
    let slice = bytes.get(off..off + 8).ok_or_else(|| EvalError {
        message: "64-bit buffer too short".to_string(),
    })?;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn f32_to_ue4m3_rn_sat(v: f32) -> u8 {
    if v.is_nan() {
        return 0x7f;
    }
    if v <= 0.0 {
        return 0x00;
    }
    f32_to_e4m3_rn_satfinite(v) & 0x7f
}

/// High-precision pure-std error function `erf(x)` accurate to `< 1e-15` across `(-inf, +inf)`.
fn erf_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let sign = if x.is_sign_negative() { -1.0 } else { 1.0 };
    let ax = x.abs();
    if ax == 0.0 {
        return x;
    }
    if ax >= 6.0 {
        return sign;
    }
    if ax < 3.5 {
        // Positive-term confluent hypergeometric expansion (zero subtractive cancellation):
        // erf(ax) = (2 / sqrt(pi)) * exp(-ax^2) * sum_{n=0..} (2^n * ax^(2n+1)) / (2n+1)!!
        let x2 = ax * ax;
        let two_x2 = 2.0 * x2;
        let mut term = ax;
        let mut sum = ax;
        let mut denom = 1.0;
        for _ in 0..160 {
            denom += 2.0;
            term *= two_x2 / denom;
            let next = sum + term;
            if next == sum {
                break;
            }
            sum = next;
        }
        sign * (std::f64::consts::FRAC_2_SQRT_PI * (-x2).exp() * sum).min(1.0)
    } else {
        // Laplace continued fraction for erfc(ax):
        // erfc(ax) = (1 / sqrt(pi)) * exp(-ax^2) / (ax + (1/2)/(ax + (2/2)/(ax + ...)))
        let mut cf = 0.0f64;
        for n in (1..=48).rev() {
            cf = (0.5 * (n as f64)) / (ax + cf);
        }
        let inv_sqrt_pi = 0.5 * std::f64::consts::FRAC_2_SQRT_PI;
        let erfc = inv_sqrt_pi * (-(ax * ax)).exp() / (ax + cf);
        sign * (1.0 - erfc)
    }
}

fn decode_buffer_f64(bytes: &[u8], dtype: SpecDType, elems: usize) -> Result<Vec<f64>, EvalError> {
    let mut out = Vec::with_capacity(elems);
    match dtype {
        SpecDType::F32 => {
            for i in 0..elems {
                out.push(f64::from(f32::from_bits(read_le_u32(bytes, i)?)));
            }
        }
        SpecDType::Bf16 => {
            for i in 0..elems {
                out.push(f64::from(bf16_to_f32(read_le_u16(bytes, i)?)));
            }
        }
        SpecDType::F16 => {
            for i in 0..elems {
                out.push(f64::from(f16_to_f32(read_le_u16(bytes, i)?)));
            }
        }
        SpecDType::U32 => {
            for i in 0..elems {
                out.push(f64::from(read_le_u32(bytes, i)?));
            }
        }
        SpecDType::I32 => {
            for i in 0..elems {
                out.push(f64::from(read_le_u32(bytes, i)? as i32));
            }
        }
        SpecDType::U16 => {
            for i in 0..elems {
                out.push(f64::from(read_le_u16(bytes, i)?));
            }
        }
        SpecDType::U64 => {
            for i in 0..elems {
                out.push(read_le_u64(bytes, i)? as f64);
            }
        }
        SpecDType::U8 => {
            for i in 0..elems {
                out.push(f64::from(get_u8(bytes, i, "u8 buffer")?));
            }
        }
        SpecDType::E4m3 => {
            for i in 0..elems {
                out.push(f64::from(e4m3_to_f32(get_u8(bytes, i, "e4m3 buffer")?)));
            }
        }
        SpecDType::Ue4m3 => {
            for i in 0..elems {
                out.push(f64::from(ue4m3_to_f32(get_u8(bytes, i, "ue4m3 buffer")?)));
            }
        }
        SpecDType::Ue8m0 => {
            for i in 0..elems {
                out.push(f64::from(ue8m0_to_f32(get_u8(bytes, i, "ue8m0 buffer")?)));
            }
        }
        SpecDType::E2m1x2 => {
            // Packed NVFP4 storage: 2 `e2m1` nibbles per byte -> `elems` bytes yield `2 * elems` floats.
            out.reserve(elems);
            for i in 0..elems {
                let packed = get_u8(bytes, i, "e2m1x2 buffer")?;
                out.push(f64::from(e2m1_to_f32(packed & 0x0f)));
                out.push(f64::from(e2m1_to_f32((packed >> 4) & 0x0f)));
            }
        }
    }
    Ok(out)
}

fn encode_buffer_f64(
    name: &str,
    data: &[f64],
    dtype: SpecDType,
    storage_elems: usize,
) -> Result<Vec<u8>, EvalError> {
    if dtype == SpecDType::E2m1x2 {
        let expected_vals = storage_elems.checked_mul(2).ok_or_else(|| EvalError {
            message: format!("buffer `{name}` e2m1x2 element count overflow"),
        })?;
        if data.len() != expected_vals {
            return Err(EvalError {
                message: format!(
                    "buffer `{name}` e2m1x2 output has {} values, expected {expected_vals} ({storage_elems} packed bytes)",
                    data.len()
                ),
            });
        }
        let mut bytes = Vec::with_capacity(storage_elems);
        for i in 0..storage_elems {
            let lo = data[2 * i] as f32;
            let hi = data[2 * i + 1] as f32;
            bytes.push(cvt_f32x2_to_e2m1x2_rn_satfinite(hi, lo));
        }
        return Ok(bytes);
    }

    if data.len() != storage_elems {
        return Err(EvalError {
            message: format!(
                "buffer `{name}` output has {} elements, expected {storage_elems}",
                data.len()
            ),
        });
    }

    let cap = storage_elems
        .checked_mul(dtype.elem_bytes() as usize)
        .ok_or_else(|| EvalError {
            message: format!("buffer `{name}` encoded byte length overflow"),
        })?;
    let mut bytes = Vec::with_capacity(cap);
    match dtype {
        SpecDType::F32 => {
            for &v in data {
                bytes.extend_from_slice(&(v as f32).to_le_bytes());
            }
        }
        SpecDType::Bf16 => {
            for &v in data {
                bytes.extend_from_slice(&f32_to_bf16_rn(v as f32).to_le_bytes());
            }
        }
        SpecDType::F16 => {
            for &v in data {
                bytes.extend_from_slice(&f32_to_f16_rn(v as f32).to_le_bytes());
            }
        }
        SpecDType::U8 => {
            for &v in data {
                bytes.push(v.round().clamp(0.0, f64::from(u8::MAX)) as u8);
            }
        }
        SpecDType::U16 => {
            for &v in data {
                let u = v.round().clamp(0.0, f64::from(u16::MAX)) as u16;
                bytes.extend_from_slice(&u.to_le_bytes());
            }
        }
        SpecDType::U32 => {
            for &v in data {
                let u = v.round().clamp(0.0, f64::from(u32::MAX)) as u32;
                bytes.extend_from_slice(&u.to_le_bytes());
            }
        }
        SpecDType::I32 => {
            for &v in data {
                let iv = v.round().clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;
                bytes.extend_from_slice(&iv.to_le_bytes());
            }
        }
        SpecDType::U64 => {
            for &v in data {
                let u = if v <= 0.0 { 0u64 } else { v.round() as u64 };
                bytes.extend_from_slice(&u.to_le_bytes());
            }
        }
        SpecDType::E4m3 => {
            for &v in data {
                bytes.push(f32_to_e4m3_rn_satfinite(v as f32));
            }
        }
        SpecDType::Ue4m3 => {
            for &v in data {
                bytes.push(f32_to_ue4m3_rn_sat(v as f32));
            }
        }
        SpecDType::Ue8m0 => {
            for &v in data {
                bytes.push(f32_to_ue8m0_rp_satfinite(v as f32));
            }
        }
        SpecDType::E2m1x2 => {}
    }
    Ok(bytes)
}

struct BroadcastPlan {
    out_dims: Vec<usize>,
    in_strides: Vec<Vec<usize>>,
    from_legacy_reduce_1d: bool,
}

fn compute_broadcast(tensors: &[&EvalTensor]) -> Result<BroadcastPlan, EvalError> {
    let max_rank = tensors.iter().map(|t| t.dims.len()).max().unwrap_or(0);
    if max_rank == 0 {
        return Err(EvalError {
            message: "cannot broadcast empty shapes".to_string(),
        });
    }
    let mut aligned_dims = Vec::with_capacity(tensors.len());
    let mut aligned_strides = Vec::with_capacity(tensors.len());
    for t in tensors {
        let raw_s = row_major_strides(&t.dims);
        if max_rank == 2 && t.dims.len() == 1 && t.from_legacy_reduce_1d {
            aligned_dims.push(vec![t.dims[0], 1]);
            aligned_strides.push(vec![raw_s[0], 0]);
        } else {
            let pad = max_rank - t.dims.len();
            let mut d = vec![1usize; pad];
            d.extend_from_slice(&t.dims);
            let mut s = vec![0usize; pad];
            s.extend_from_slice(&raw_s);
            aligned_dims.push(d);
            aligned_strides.push(s);
        }
    }

    let mut out_dims = vec![1usize; max_rank];
    for ax in 0..max_rank {
        let mut target = 1usize;
        for d in &aligned_dims {
            let v = d[ax];
            if v == 1 {
                continue;
            }
            if target == 1 {
                target = v;
            } else if target != v {
                return Err(EvalError {
                    message: format!("incompatible broadcast shape on axis {ax}: {target} vs {v}"),
                });
            }
        }
        out_dims[ax] = target;
        for (i, d) in aligned_dims.iter().enumerate() {
            if d[ax] == 1 {
                aligned_strides[i][ax] = 0;
            }
        }
    }

    let from_legacy_reduce_1d = if tensors.len() == 1 {
        tensors[0].from_legacy_reduce_1d
    } else {
        max_rank == 1 && tensors.iter().any(|t| t.from_legacy_reduce_1d)
    };

    Ok(BroadcastPlan {
        out_dims,
        in_strides: aligned_strides,
        from_legacy_reduce_1d,
    })
}

fn compute_right_aligned_strides(
    src_dims: &[usize],
    target_dims: &[usize],
    ctx: &str,
) -> Result<Vec<usize>, EvalError> {
    if src_dims.len() > target_dims.len() {
        return Err(EvalError {
            message: format!(
                "{ctx} rank ({}) exceeds target rank ({})",
                src_dims.len(),
                target_dims.len()
            ),
        });
    }
    let raw_s = row_major_strides(src_dims);
    let pad = target_dims.len() - src_dims.len();
    let mut out_s = vec![0usize; target_dims.len()];
    for (i, &sd) in src_dims.iter().enumerate() {
        let td = target_dims[pad + i];
        if sd == 1 {
            out_s[pad + i] = 0;
        } else if sd == td {
            out_s[pad + i] = raw_s[i];
        } else {
            return Err(EvalError {
                message: format!(
                    "{ctx} dim {sd} incompatible with target dim {td} on axis {}",
                    pad + i
                ),
            });
        }
    }
    Ok(out_s)
}

fn compute_dequant_tensor_scale_strides(
    ts_dims: &[usize],
    out_dims: &[usize],
) -> Result<Vec<usize>, EvalError> {
    if ts_dims.len() == 1 {
        if ts_dims[0] == 1 {
            return Ok(vec![0usize; out_dims.len()]);
        }
        if ts_dims[0] == out_dims[0] {
            let mut s = vec![0usize; out_dims.len()];
            s[0] = 1;
            return Ok(s);
        }
        return Err(EvalError {
            message: format!(
                "Dequant 1D tensor_scale len {} must be 1 or match outer dim {}",
                ts_dims[0], out_dims[0]
            ),
        });
    }
    compute_right_aligned_strides(ts_dims, out_dims, "Dequant tensor_scale")
}

fn eval_pointwise_binary(func: PointwiseOp, a: f64, b: f64, mag_a: f64, mag_b: f64) -> (f64, f64) {
    match func {
        PointwiseOp::Add => (a + b, mag_a + mag_b),
        PointwiseOp::Sub => (a - b, mag_a + mag_b),
        PointwiseOp::Mul => (a * b, mag_a * mag_b),
        PointwiseOp::Div => (a / b, mag_a / b.abs()),
        PointwiseOp::Max => (a.max(b), mag_a.max(mag_b)),
        PointwiseOp::Min => (a.min(b), mag_a.max(mag_b)),
        PointwiseOp::FloorDiv => {
            let v = (a / b).floor();
            (v, v.abs())
        }
        PointwiseOp::Mod => {
            let v = if b == 0.0 {
                f64::NAN
            } else {
                a - b * (a / b).floor()
            };
            (v, v.abs())
        }
        PointwiseOp::CmpEq => {
            let v = if a == b { 1.0 } else { 0.0 };
            (v, v.abs())
        }
        PointwiseOp::CmpLt => {
            let v = if a < b { 1.0 } else { 0.0 };
            (v, v.abs())
        }
        PointwiseOp::CmpLe => {
            let v = if a <= b { 1.0 } else { 0.0 };
            (v, v.abs())
        }
        _ => (a, mag_a),
    }
}

fn eval_pointwise_unary(
    func: PointwiseOp,
    x: f64,
    mag_x: f64,
    const_f64: Option<f64>,
) -> (f64, f64) {
    match func {
        PointwiseOp::Scale => {
            let s = const_f64.unwrap_or(1.0);
            (x * s, mag_x * s.abs())
        }
        PointwiseOp::Neg => (-x, mag_x),
        PointwiseOp::Abs => (x.abs(), mag_x),
        PointwiseOp::Sqrt => (x.sqrt(), mag_x.sqrt()),
        PointwiseOp::Rsqrt => {
            let v = 1.0 / x.sqrt();
            (v, v.abs())
        }
        PointwiseOp::Exp => {
            let v = x.exp();
            (v, v.abs())
        }
        PointwiseOp::Tanh => {
            let v = x.tanh();
            (v, v.abs())
        }
        PointwiseOp::Silu => {
            let v = x / (1.0 + (-x).exp());
            (v, v.abs())
        }
        PointwiseOp::CastBf16 => {
            let v = f64::from(bf16_to_f32(f32_to_bf16_rn(x as f32)));
            (v, mag_x.max(v.abs()))
        }
        PointwiseOp::CastF16 => {
            let v = f64::from(f16_to_f32(f32_to_f16_rn(x as f32)));
            (v, mag_x.max(v.abs()))
        }
        PointwiseOp::CastF32 => {
            let v = f64::from(x as f32);
            (v, mag_x.max(v.abs()))
        }
        PointwiseOp::Softcap => {
            let cap = const_f64.unwrap_or(30.0);
            let v = (x / cap).tanh() * cap;
            (v, v.abs())
        }
        PointwiseOp::Log => {
            let v = x.ln();
            (v, v.abs())
        }
        PointwiseOp::Sin => {
            let v = x.sin();
            (v, v.abs())
        }
        PointwiseOp::Cos => {
            let v = x.cos();
            (v, v.abs())
        }
        PointwiseOp::Sigmoid => {
            let v = 1.0 / (1.0 + (-x).exp());
            (v, v.abs())
        }
        PointwiseOp::Gelu => {
            let v = 0.5 * x * (1.0 + erf_f64(x * std::f64::consts::FRAC_1_SQRT_2));
            (v, v.abs())
        }
        _ => (x, mag_x),
    }
}

fn validate_buffer_elem_invariant(
    name: &str,
    bytes: &[u8],
    dtype: SpecDType,
    elems: usize,
    inv: BufferElemInvariant,
) -> Result<(), EvalError> {
    let eb = dtype.elem_bytes() as usize;
    let need = elems.checked_mul(eb).ok_or_else(|| EvalError {
        message: format!("buffer `{name}` byte length overflow"),
    })?;
    if bytes.len() < need {
        return Err(EvalError {
            message: format!(
                "buffer `{name}` too small for invariant check: have {} bytes, need {need}",
                bytes.len()
            ),
        });
    }
    let mut seen: BTreeSet<i128> = BTreeSet::new();
    for idx in 0..elems {
        let base = idx * eb;
        let val: i128 = match dtype {
            SpecDType::U8 => i128::from(bytes[base]),
            SpecDType::U16 => i128::from(u16::from_le_bytes([bytes[base], bytes[base + 1]])),
            SpecDType::U32 => i128::from(u32::from_le_bytes([
                bytes[base],
                bytes[base + 1],
                bytes[base + 2],
                bytes[base + 3],
            ])),
            SpecDType::I32 => i128::from(i32::from_le_bytes([
                bytes[base],
                bytes[base + 1],
                bytes[base + 2],
                bytes[base + 3],
            ])),
            SpecDType::U64 => i128::from(u64::from_le_bytes([
                bytes[base],
                bytes[base + 1],
                bytes[base + 2],
                bytes[base + 3],
                bytes[base + 4],
                bytes[base + 5],
                bytes[base + 6],
                bytes[base + 7],
            ])),
            other => {
                return Err(EvalError {
                    message: format!(
                        "buffer `{name}` with elem_invariant has non-integer dtype `{other:?}`"
                    ),
                });
            }
        };
        match inv {
            BufferElemInvariant::Unique => {
                if !seen.insert(val) {
                    return Err(EvalError {
                        message: format!(
                            "buffer `{name}` violates `unique` elem_invariant: duplicate value {val} at index {idx}"
                        ),
                    });
                }
            }
            BufferElemInvariant::UniqueExcept { value } => {
                if val != i128::from(value) && !seen.insert(val) {
                    return Err(EvalError {
                        message: format!(
                            "buffer `{name}` violates `unique_except(value={value})` elem_invariant: duplicate active value {val} at index {idx}"
                        ),
                    });
                }
            }
        }
    }
    Ok(())
}

fn eval_softmax_row(
    scores: &[f64],
    v_bases: &[usize],
    vt: &EvalTensor,
    v_name: &str,
    sink: Option<f64>,
    out_slice: &mut [f64],
    out_mag_slice: &mut [f64],
) -> Result<f64, EvalError> {
    let d_v = out_slice.len();
    if scores.is_empty() && sink.is_none() {
        for slot in out_slice.iter_mut().take(d_v) {
            *slot = 0.0;
        }
        for slot in out_mag_slice.iter_mut().take(d_v) {
            *slot = 0.0;
        }
        return Ok(f64::NEG_INFINITY);
    }
    let mut m = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if let Some(sv) = sink {
        m = m.max(sv);
    }
    let exps: Vec<f64> = scores.iter().map(|&s| (s - m).exp()).collect();
    let mut l: f64 = exps.iter().copied().sum();
    if let Some(sv) = sink {
        l += (sv - m).exp();
    }
    for dd in 0..d_v {
        let mut acc = 0.0f64;
        let mut mag_acc = 0.0f64;
        for (&v_base, &w) in v_bases.iter().zip(exps.iter()) {
            let p = w / l;
            acc += p * get_f64(&vt.data, v_base + dd, v_name)?;
            mag_acc += p * get_f64(&vt.mag, v_base + dd, v_name)?;
        }
        if let Some(slot) = out_slice.get_mut(dd) {
            *slot = acc;
        }
        if let Some(slot) = out_mag_slice.get_mut(dd) {
            *slot = mag_acc;
        }
    }
    Ok(m + l.ln())
}

fn eval_op_spec_internal(spec: &OpSpec, inputs: &ConcreteInputs) -> Result<EvalOutputs, EvalError> {
    spec.validate()
        .map_err(|e| EvalError { message: e.message })?;

    let mut env: BTreeMap<String, EvalTensor> = BTreeMap::new();
    let mut raw_env: BTreeMap<String, RawTensor> = BTreeMap::new();
    let mut quantized_raw: BTreeMap<String, RawTensor> = BTreeMap::new();
    let mut param_dtypes: BTreeMap<String, SpecDType> = BTreeMap::new();
    let mut param_storage_elems: BTreeMap<String, usize> = BTreeMap::new();

    for p in &spec.params {
        match p {
            ParamSpec::Buffer {
                name,
                dtype,
                shape,
                access,
                value_range,
                ..
            } => {
                let mut dims_vec = Vec::with_capacity(shape.len());
                for d in shape {
                    dims_vec.push(resolve_dim(d, &inputs.dims)?);
                }
                let elems: usize = dims_vec.iter().copied().try_fold(1usize, |acc, d| {
                    acc.checked_mul(d).ok_or_else(|| EvalError {
                        message: format!("buffer `{name}` element count overflow"),
                    })
                })?;
                param_dtypes.insert(name.clone(), *dtype);
                param_storage_elems.insert(name.clone(), elems);
                if matches!(access, BufferAccess::In | BufferAccess::InOut) {
                    let bytes = inputs.raw_buffers.get(name).ok_or_else(|| EvalError {
                        message: format!("missing input buffer `{name}`"),
                    })?;
                    if let Some(inv) = spec.effective_elem_invariant(name) {
                        validate_buffer_elem_invariant(name, bytes, *dtype, elems, inv)?;
                    }
                    let data = decode_buffer_f64(bytes, *dtype, elems)?;
                    if let Some(range) = value_range
                        && let Some((idx, &v)) = data
                            .iter()
                            .enumerate()
                            .find(|(_, v)| !v.is_finite() || **v < range.min || **v > range.max)
                    {
                        return Err(EvalError {
                            message: format!(
                                "buffer `{name}`[{idx}] value {v} violates value_range [{}, {}]",
                                range.min, range.max
                            ),
                        });
                    }
                    let mut val_dims = dims_vec.clone();
                    if *dtype == SpecDType::E2m1x2
                        && let Some(last) = val_dims.last_mut()
                    {
                        *last *= 2;
                    }
                    let mag = abs_vec(&data);
                    raw_env.insert(
                        name.clone(),
                        RawTensor {
                            dtype: *dtype,
                            bytes: bytes.clone(),
                        },
                    );
                    env.insert(
                        name.clone(),
                        EvalTensor {
                            dims: val_dims,
                            data,
                            mag,
                            from_legacy_reduce_1d: false,
                        },
                    );
                }
            }
            ParamSpec::Scalar {
                name, value_range, ..
            } => {
                let v = if let Some(&f) = inputs.scalars_f64.get(name) {
                    f
                } else if let Some(&u) = inputs.scalars_u64.get(name) {
                    u as f64
                } else {
                    0.0
                };
                if let Some(range) = value_range
                    && (!v.is_finite() || v < range.min || v > range.max)
                {
                    return Err(EvalError {
                        message: format!(
                            "scalar `{name}` value {v} violates value_range [{}, {}]",
                            range.min, range.max
                        ),
                    });
                }
                env.insert(
                    name.clone(),
                    EvalTensor {
                        dims: vec![1],
                        data: vec![v],
                        mag: vec![v.abs()],
                        from_legacy_reduce_1d: false,
                    },
                );
            }
        }
    }

    for node in &spec.math {
        match node {
            TensorNode::Pointwise {
                out,
                func,
                inputs: in_names,
                const_f64,
            } => {
                let mut operands = Vec::with_capacity(in_names.len());
                for n in in_names {
                    let t = env.get(n).ok_or_else(|| EvalError {
                        message: format!("unknown tensor `{n}`"),
                    })?;
                    operands.push(t);
                }
                if operands.is_empty() {
                    return Err(EvalError {
                        message: format!("pointwise `{out}` requires at least one input"),
                    });
                }
                let plan = compute_broadcast(&operands)?;
                let total: usize = plan.out_dims.iter().copied().product();
                let rank = plan.out_dims.len();
                let n_in = operands.len();
                let mut result = vec![0.0f64; total];
                let mut result_mag = vec![0.0f64; total];
                let mut coords = vec![0usize; rank];
                let mut offsets = vec![0usize; n_in];

                for (slot, mag_slot) in result.iter_mut().zip(result_mag.iter_mut()) {
                    let (val, mag) = match func {
                        PointwiseOp::Add
                        | PointwiseOp::Sub
                        | PointwiseOp::Mul
                        | PointwiseOp::Div
                        | PointwiseOp::Max
                        | PointwiseOp::Min
                        | PointwiseOp::FloorDiv
                        | PointwiseOp::Mod
                        | PointwiseOp::CmpEq
                        | PointwiseOp::CmpLt
                        | PointwiseOp::CmpLe => {
                            let a = get_f64(&operands[0].data, offsets[0], &in_names[0])?;
                            let mag_a = get_f64(&operands[0].mag, offsets[0], &in_names[0])?;
                            let (b, mag_b) = if n_in >= 2 {
                                (
                                    get_f64(&operands[1].data, offsets[1], &in_names[1])?,
                                    get_f64(&operands[1].mag, offsets[1], &in_names[1])?,
                                )
                            } else {
                                let c = const_f64.ok_or_else(|| EvalError {
                                    message: format!(
                                        "binary pointwise `{out}` ({func:?}) requires 2 inputs or const_f64"
                                    ),
                                })?;
                                (c, c.abs())
                            };
                            eval_pointwise_binary(*func, a, b, mag_a, mag_b)
                        }
                        PointwiseOp::Where => {
                            let cond = get_f64(&operands[0].data, offsets[0], &in_names[0])?;
                            let (x_true, mag_true) = if n_in >= 2 {
                                (
                                    get_f64(&operands[1].data, offsets[1], &in_names[1])?,
                                    get_f64(&operands[1].mag, offsets[1], &in_names[1])?,
                                )
                            } else {
                                return Err(EvalError {
                                    message: format!("Where `{out}` requires at least 2 inputs"),
                                });
                            };
                            let (x_false, mag_false) = if n_in >= 3 {
                                (
                                    get_f64(&operands[2].data, offsets[2], &in_names[2])?,
                                    get_f64(&operands[2].mag, offsets[2], &in_names[2])?,
                                )
                            } else {
                                let c = const_f64.ok_or_else(|| EvalError {
                                    message: format!(
                                        "Where `{out}` requires 3 inputs or 2 inputs with const_f64"
                                    ),
                                })?;
                                (c, c.abs())
                            };
                            if cond != 0.0 {
                                (x_true, mag_true)
                            } else {
                                (x_false, mag_false)
                            }
                        }
                        _ => {
                            let x = get_f64(&operands[0].data, offsets[0], &in_names[0])?;
                            let mag_x = get_f64(&operands[0].mag, offsets[0], &in_names[0])?;
                            eval_pointwise_unary(*func, x, mag_x, *const_f64)
                        }
                    };
                    *slot = val;
                    *mag_slot = mag;
                    for ax in (0..rank).rev() {
                        coords[ax] += 1;
                        for (off, strides) in offsets.iter_mut().zip(plan.in_strides.iter()) {
                            *off += strides[ax];
                        }
                        if coords[ax] < plan.out_dims[ax] {
                            break;
                        }
                        for (off, strides) in offsets.iter_mut().zip(plan.in_strides.iter()) {
                            *off -= coords[ax] * strides[ax];
                        }
                        coords[ax] = 0;
                    }
                }
                env.insert(
                    out.clone(),
                    EvalTensor {
                        dims: plan.out_dims,
                        data: result,
                        mag: result_mag,
                        from_legacy_reduce_1d: plan.from_legacy_reduce_1d,
                    },
                );
            }
            TensorNode::Reduce {
                out,
                input,
                kind,
                eps,
                axis,
                keepdims,
            } => {
                let inp = env.get(input).ok_or_else(|| EvalError {
                    message: format!("unknown tensor `{input}`"),
                })?;
                let ax = normalize_axis(axis.unwrap_or(-1), inp.dims.len())?;
                let reduce_len = inp.dims[ax];
                if reduce_len == 0 {
                    return Err(EvalError {
                        message: format!("Reduce `{out}` cannot reduce axis of length 0"),
                    });
                }
                let outer: usize = inp.dims[..ax].iter().copied().product();
                let inner: usize = inp.dims[ax + 1..].iter().copied().product();
                let mut res = vec![0.0f64; outer * inner];
                let mut res_mag = vec![0.0f64; outer * inner];
                for o in 0..outer {
                    for i in 0..inner {
                        let (val, mag) = match kind {
                            ReduceKind::Sum => {
                                let mut acc = 0.0f64;
                                let mut mag_acc = 0.0f64;
                                for r in 0..reduce_len {
                                    let idx = (o * reduce_len + r) * inner + i;
                                    acc += get_f64(&inp.data, idx, input)?;
                                    mag_acc += get_f64(&inp.mag, idx, input)?;
                                }
                                (acc, mag_acc)
                            }
                            ReduceKind::Max => {
                                let mut acc = f64::NEG_INFINITY;
                                let mut mag_acc = 0.0f64;
                                for r in 0..reduce_len {
                                    let idx = (o * reduce_len + r) * inner + i;
                                    let v = get_f64(&inp.data, idx, input)?;
                                    let m = get_f64(&inp.mag, idx, input)?;
                                    acc = acc.max(v);
                                    mag_acc = mag_acc.max(m);
                                }
                                (acc, mag_acc)
                            }
                            ReduceKind::Min => {
                                let mut acc = f64::INFINITY;
                                let mut mag_acc = 0.0f64;
                                for r in 0..reduce_len {
                                    let idx = (o * reduce_len + r) * inner + i;
                                    let v = get_f64(&inp.data, idx, input)?;
                                    let m = get_f64(&inp.mag, idx, input)?;
                                    acc = acc.min(v);
                                    mag_acc = mag_acc.max(m);
                                }
                                (acc, mag_acc)
                            }
                            ReduceKind::AbsMax => {
                                let mut acc = 0.0f64;
                                let mut mag_acc = 0.0f64;
                                for r in 0..reduce_len {
                                    let idx = (o * reduce_len + r) * inner + i;
                                    let v = get_f64(&inp.data, idx, input)?;
                                    let m = get_f64(&inp.mag, idx, input)?;
                                    acc = acc.max(v.abs());
                                    mag_acc = mag_acc.max(m);
                                }
                                (acc, mag_acc)
                            }
                            ReduceKind::MeanSq => {
                                let mut ss = 0.0f64;
                                let mut mag_ss = 0.0f64;
                                for r in 0..reduce_len {
                                    let idx = (o * reduce_len + r) * inner + i;
                                    let v = get_f64(&inp.data, idx, input)?;
                                    let m = get_f64(&inp.mag, idx, input)?;
                                    ss += v * v;
                                    mag_ss += m * m;
                                }
                                (
                                    ss / (reduce_len as f64) + eps.unwrap_or(0.0),
                                    mag_ss / (reduce_len as f64) + eps.unwrap_or(0.0).abs(),
                                )
                            }
                        };
                        res[o * inner + i] = val;
                        res_mag[o * inner + i] = mag;
                    }
                }
                let (out_dims, from_legacy_reduce_1d) = if *keepdims {
                    let mut d = inp.dims.clone();
                    d[ax] = 1;
                    (d, false)
                } else {
                    let mut d = inp.dims.clone();
                    d.remove(ax);
                    if d.is_empty() {
                        (vec![1], false)
                    } else {
                        (d, axis.is_none() && inp.dims.len() == 2)
                    }
                };
                env.insert(
                    out.clone(),
                    EvalTensor {
                        dims: out_dims,
                        data: res,
                        mag: res_mag,
                        from_legacy_reduce_1d,
                    },
                );
            }
            TensorNode::Dequant {
                out,
                codes,
                scales,
                format,
                tensor_scale,
            } => {
                let code_tensor = env.get(codes).ok_or_else(|| EvalError {
                    message: format!("unknown codes tensor `{codes}`"),
                })?;
                let scale_tensor = env.get(scales).ok_or_else(|| EvalError {
                    message: format!("unknown scales tensor `{scales}`"),
                })?;
                if code_tensor.dims.len() < 2 {
                    return Err(EvalError {
                        message: format!("Dequant `{out}` codes `{codes}` must have rank >= 2"),
                    });
                }
                let out_dims = code_tensor.dims.clone();
                let k = *out_dims.last().unwrap_or(&1);
                let total_rows = code_tensor.data.len() / k.max(1);
                let block_size = match format {
                    BlockQuantFormat::Nvfp4Ue4m3B16 => 16usize,
                    BlockQuantFormat::Mxfp8Ue8m0B32 => 32usize,
                };
                let scale_cols = k.div_ceil(block_size);
                let expected_scale_elems = total_rows * scale_cols;
                if scale_tensor.data.len() != expected_scale_elems {
                    return Err(EvalError {
                        message: format!(
                            "Dequant `{out}` scales `{scales}` has {} elements, expected {expected_scale_elems}",
                            scale_tensor.data.len()
                        ),
                    });
                }

                let ts_info = if let Some(ts_name) = tensor_scale {
                    let ts_t = env.get(ts_name).ok_or_else(|| EvalError {
                        message: format!("unknown tensor_scale `{ts_name}`"),
                    })?;
                    let strides = compute_dequant_tensor_scale_strides(&ts_t.dims, &out_dims)?;
                    Some((ts_t, strides))
                } else {
                    None
                };

                let raw_codes = raw_env.get(codes);
                let raw_scales = raw_env.get(scales);
                let packed_row = k.div_ceil(2);
                let total_elems = total_rows * k;
                let mut out_data = vec![0.0f64; total_elems];
                let mut out_mag = vec![0.0f64; total_elems];
                let rank = out_dims.len();
                let mut coords = vec![0usize; rank];
                let mut ts_offset = 0usize;

                for (flat, (slot, mag_slot)) in
                    out_data.iter_mut().zip(out_mag.iter_mut()).enumerate()
                {
                    let r = flat / k;
                    let kk = flat % k;
                    let (c_val, c_mag) = if let Some(rc) = raw_codes {
                        match format {
                            BlockQuantFormat::Nvfp4Ue4m3B16 => {
                                if rc.dtype == SpecDType::E2m1x2 {
                                    let byte =
                                        get_u8(&rc.bytes, r * packed_row + kk / 2, "nvfp4 codes")?;
                                    let nib = if kk % 2 == 0 {
                                        byte & 0x0f
                                    } else {
                                        (byte >> 4) & 0x0f
                                    };
                                    let v = f64::from(e2m1_to_f32(nib));
                                    (v, v.abs())
                                } else {
                                    (
                                        get_f64(&code_tensor.data, flat, codes)?,
                                        get_f64(&code_tensor.mag, flat, codes)?,
                                    )
                                }
                            }
                            BlockQuantFormat::Mxfp8Ue8m0B32 => {
                                if rc.dtype == SpecDType::E4m3 {
                                    let byte = get_u8(&rc.bytes, flat, "mxfp8 codes")?;
                                    let v = f64::from(e4m3_to_f32(byte));
                                    (v, v.abs())
                                } else {
                                    (
                                        get_f64(&code_tensor.data, flat, codes)?,
                                        get_f64(&code_tensor.mag, flat, codes)?,
                                    )
                                }
                            }
                        }
                    } else {
                        (
                            get_f64(&code_tensor.data, flat, codes)?,
                            get_f64(&code_tensor.mag, flat, codes)?,
                        )
                    };

                    let s_idx = r * scale_cols + kk / block_size;
                    let (s_val, s_mag) = if let Some(rs) = raw_scales {
                        match (format, rs.dtype) {
                            (BlockQuantFormat::Nvfp4Ue4m3B16, SpecDType::Ue4m3) => {
                                let v = f64::from(ue4m3_to_f32(get_u8(
                                    &rs.bytes,
                                    s_idx,
                                    "nvfp4 scales",
                                )?));
                                (v, v.abs())
                            }
                            (BlockQuantFormat::Mxfp8Ue8m0B32, SpecDType::Ue8m0) => {
                                let v = f64::from(ue8m0_to_f32(get_u8(
                                    &rs.bytes,
                                    s_idx,
                                    "mxfp8 scales",
                                )?));
                                (v, v.abs())
                            }
                            _ => (
                                get_f64(&scale_tensor.data, s_idx, scales)?,
                                get_f64(&scale_tensor.mag, s_idx, scales)?,
                            ),
                        }
                    } else {
                        (
                            get_f64(&scale_tensor.data, s_idx, scales)?,
                            get_f64(&scale_tensor.mag, s_idx, scales)?,
                        )
                    };

                    let (t_val, t_mag) = if let Some((ts_t, _)) = &ts_info {
                        (
                            get_f64(&ts_t.data, ts_offset, "tensor_scale")?,
                            get_f64(&ts_t.mag, ts_offset, "tensor_scale")?,
                        )
                    } else {
                        (1.0, 1.0)
                    };
                    *slot = c_val * s_val * t_val;
                    *mag_slot = c_mag * s_mag * t_mag;

                    if let Some((_, ts_strides)) = &ts_info {
                        for ax in (0..rank).rev() {
                            coords[ax] += 1;
                            ts_offset += ts_strides[ax];
                            if coords[ax] < out_dims[ax] {
                                break;
                            }
                            ts_offset -= coords[ax] * ts_strides[ax];
                            coords[ax] = 0;
                        }
                    }
                }

                env.insert(
                    out.clone(),
                    EvalTensor {
                        dims: out_dims,
                        data: out_data,
                        mag: out_mag,
                        from_legacy_reduce_1d: false,
                    },
                );
            }
            TensorNode::Contract {
                out,
                lhs,
                rhs,
                transpose_rhs,
                lhs_index,
                rhs_index,
            } => {
                let lhs_t = env.get(lhs).ok_or_else(|| EvalError {
                    message: format!("unknown lhs `{lhs}`"),
                })?;
                let rhs_t = env.get(rhs).ok_or_else(|| EvalError {
                    message: format!("unknown rhs `{rhs}`"),
                })?;

                if lhs_index.is_some() || rhs_index.is_some() {
                    // Grouped / indexed contraction in O(1) extra memory.
                    let li_t = match lhs_index {
                        Some(name) => Some(env.get(name).ok_or_else(|| EvalError {
                            message: format!("unknown lhs_index `{name}`"),
                        })?),
                        None => None,
                    };
                    let ri_t = match rhs_index {
                        Some(name) => Some(env.get(name).ok_or_else(|| EvalError {
                            message: format!("unknown rhs_index `{name}`"),
                        })?),
                        None => None,
                    };
                    let (prefix_dims, lhs_rows, k) = if let Some(li) = li_t {
                        if lhs_t.dims.len() != 2 {
                            return Err(EvalError {
                                message: format!(
                                    "indexed Contract `{out}` lhs `{lhs}` must be 2D when lhs_index is set"
                                ),
                            });
                        }
                        (li.dims.clone(), lhs_t.dims[0], lhs_t.dims[1])
                    } else {
                        if lhs_t.dims.len() < 2 {
                            return Err(EvalError {
                                message: format!(
                                    "indexed Contract `{out}` lhs `{lhs}` must have rank >= 2"
                                ),
                            });
                        }
                        let p = lhs_t.dims[..lhs_t.dims.len() - 1].to_vec();
                        let p_count: usize = p.iter().copied().product();
                        (p, p_count, lhs_t.dims[lhs_t.dims.len() - 1])
                    };

                    let (groups, rhs_k, n) = if let Some(ri) = ri_t {
                        if ri.dims != prefix_dims {
                            return Err(EvalError {
                                message: format!(
                                    "indexed Contract `{out}` rhs_index shape {:?} disagrees with prefix shape {:?}",
                                    ri.dims, prefix_dims
                                ),
                            });
                        }
                        if rhs_t.dims.len() != 3 {
                            return Err(EvalError {
                                message: format!(
                                    "indexed Contract `{out}` rhs `{rhs}` must be 3D when rhs_index is set"
                                ),
                            });
                        }
                        if *transpose_rhs {
                            (rhs_t.dims[0], rhs_t.dims[2], rhs_t.dims[1])
                        } else {
                            (rhs_t.dims[0], rhs_t.dims[1], rhs_t.dims[2])
                        }
                    } else {
                        if rhs_t.dims.len() != 2 {
                            return Err(EvalError {
                                message: format!(
                                    "indexed Contract `{out}` rhs `{rhs}` must be 2D when rhs_index is unset"
                                ),
                            });
                        }
                        if *transpose_rhs {
                            (1, rhs_t.dims[1], rhs_t.dims[0])
                        } else {
                            (1, rhs_t.dims[0], rhs_t.dims[1])
                        }
                    };

                    if rhs_k != k {
                        return Err(EvalError {
                            message: format!(
                                "indexed Contract `{out}` inner dim mismatch: lhs K={k}, rhs K={rhs_k}"
                            ),
                        });
                    }
                    let total_p: usize = prefix_dims.iter().copied().product();
                    let mut out_data = vec![0.0f64; total_p * n];
                    let mut out_mag = vec![0.0f64; total_p * n];
                    for p in 0..total_p {
                        let l_row = if let Some(li) = li_t {
                            let raw = get_f64(&li.data, p, "lhs_index")?;
                            if !raw.is_finite() || raw < 0.0 || (raw as usize) >= lhs_rows {
                                return Err(EvalError {
                                    message: format!(
                                        "indexed Contract `{out}` lhs_index[{p}]={raw} OOB (rows={lhs_rows})"
                                    ),
                                });
                            }
                            raw as usize
                        } else {
                            p
                        };
                        let r_grp = if let Some(ri) = ri_t {
                            let raw = get_f64(&ri.data, p, "rhs_index")?;
                            if !raw.is_finite() || raw < 0.0 || (raw as usize) >= groups {
                                return Err(EvalError {
                                    message: format!(
                                        "indexed Contract `{out}` rhs_index[{p}]={raw} OOB (groups={groups})"
                                    ),
                                });
                            }
                            raw as usize
                        } else {
                            0
                        };
                        let l_base = l_row * k;
                        let r_base = r_grp * n * k;
                        for c in 0..n {
                            let mut acc = 0.0f64;
                            let mut mag_acc = 0.0f64;
                            for kk in 0..k {
                                let l_idx = l_base + kk;
                                let r_idx = if *transpose_rhs {
                                    r_base + c * k + kk
                                } else {
                                    r_base + kk * n + c
                                };
                                let lv = get_f64(&lhs_t.data, l_idx, lhs)?;
                                let lm = get_f64(&lhs_t.mag, l_idx, lhs)?;
                                let rv = get_f64(&rhs_t.data, r_idx, rhs)?;
                                let rm = get_f64(&rhs_t.mag, r_idx, rhs)?;
                                acc += lv * rv;
                                mag_acc += lm * rm;
                            }
                            out_data[p * n + c] = acc;
                            out_mag[p * n + c] = mag_acc;
                        }
                    }
                    let mut out_dims = prefix_dims;
                    out_dims.push(n);
                    env.insert(
                        out.clone(),
                        EvalTensor {
                            dims: out_dims,
                            data: out_data,
                            mag: out_mag,
                            from_legacy_reduce_1d: false,
                        },
                    );
                } else {
                    // Standard 1D/2D or N-D batched contraction.
                    let (l_batch, m, k) = match lhs_t.dims.as_slice() {
                        [k] => (&[][..], 1usize, *k),
                        [rest @ .., m, k] => (rest, *m, *k),
                        _ => {
                            return Err(EvalError {
                                message: format!("Contract lhs `{lhs}` has empty shape"),
                            });
                        }
                    };
                    if rhs_t.dims.len() < 2 {
                        return Err(EvalError {
                            message: format!("Contract rhs `{rhs}` must have rank >= 2"),
                        });
                    }
                    let r_rank = rhs_t.dims.len();
                    let r_batch = &rhs_t.dims[..r_rank - 2];
                    let (n, rhs_k) = if *transpose_rhs {
                        (rhs_t.dims[r_rank - 2], rhs_t.dims[r_rank - 1])
                    } else {
                        (rhs_t.dims[r_rank - 1], rhs_t.dims[r_rank - 2])
                    };
                    if rhs_k != k {
                        return Err(EvalError {
                            message: format!(
                                "Contract inner dim mismatch: lhs K={k}, rhs K={rhs_k}"
                            ),
                        });
                    }
                    let batch_dims: Vec<usize>;
                    let l_b_strides: Vec<usize>;
                    let r_b_strides: Vec<usize>;
                    if l_batch.is_empty() && r_batch.is_empty() {
                        batch_dims = Vec::new();
                        l_b_strides = Vec::new();
                        r_b_strides = Vec::new();
                    } else {
                        let lb_t = EvalTensor {
                            dims: if l_batch.is_empty() {
                                vec![1]
                            } else {
                                l_batch.to_vec()
                            },
                            data: Vec::new(),
                            mag: Vec::new(),
                            from_legacy_reduce_1d: false,
                        };
                        let rb_t = EvalTensor {
                            dims: if r_batch.is_empty() {
                                vec![1]
                            } else {
                                r_batch.to_vec()
                            },
                            data: Vec::new(),
                            mag: Vec::new(),
                            from_legacy_reduce_1d: false,
                        };
                        let bplan = compute_broadcast(&[&lb_t, &rb_t])?;
                        batch_dims = bplan.out_dims;
                        l_b_strides = bplan.in_strides[0].clone();
                        r_b_strides = bplan.in_strides[1].clone();
                    }

                    let batch_total: usize = batch_dims.iter().copied().product();
                    let mut out_data = vec![0.0f64; batch_total * m * n];
                    let mut out_mag = vec![0.0f64; batch_total * m * n];
                    let b_rank = batch_dims.len();
                    let mut b_coords = vec![0usize; b_rank];
                    let mut l_b_idx = 0usize;
                    let mut r_b_idx = 0usize;

                    for b in 0..batch_total {
                        let l_base = l_b_idx * m * k;
                        let r_base = r_b_idx * n * k;
                        let o_base = b * m * n;
                        for r in 0..m {
                            for c in 0..n {
                                let mut acc = 0.0f64;
                                let mut mag_acc = 0.0f64;
                                for kk in 0..k {
                                    let l_idx = l_base + r * k + kk;
                                    let r_idx = if *transpose_rhs {
                                        r_base + c * k + kk
                                    } else {
                                        r_base + kk * n + c
                                    };
                                    let lv = get_f64(&lhs_t.data, l_idx, lhs)?;
                                    let lm = get_f64(&lhs_t.mag, l_idx, lhs)?;
                                    let rv = get_f64(&rhs_t.data, r_idx, rhs)?;
                                    let rm = get_f64(&rhs_t.mag, r_idx, rhs)?;
                                    acc += lv * rv;
                                    mag_acc += lm * rm;
                                }
                                out_data[o_base + r * n + c] = acc;
                                out_mag[o_base + r * n + c] = mag_acc;
                            }
                        }
                        for ax in (0..b_rank).rev() {
                            b_coords[ax] += 1;
                            l_b_idx += l_b_strides[ax];
                            r_b_idx += r_b_strides[ax];
                            if b_coords[ax] < batch_dims[ax] {
                                break;
                            }
                            l_b_idx -= b_coords[ax] * l_b_strides[ax];
                            r_b_idx -= b_coords[ax] * r_b_strides[ax];
                            b_coords[ax] = 0;
                        }
                    }

                    let mut out_dims = batch_dims;
                    out_dims.push(m);
                    out_dims.push(n);
                    env.insert(
                        out.clone(),
                        EvalTensor {
                            dims: out_dims,
                            data: out_data,
                            mag: out_mag,
                            from_legacy_reduce_1d: false,
                        },
                    );
                }
            }
            TensorNode::Attention {
                out,
                q,
                k,
                v,
                scale,
                causal,
                swa_window,
                varlen_cu_seqlens,
                out_lse,
                page_table,
                kv_lens,
                score_softcap,
                score_bias,
                sinks,
            } => {
                let qt = env.get(q).ok_or_else(|| EvalError {
                    message: format!("unknown Q `{q}`"),
                })?;
                let kt = env.get(k).ok_or_else(|| EvalError {
                    message: format!("unknown K `{k}`"),
                })?;
                let vt = env.get(v).ok_or_else(|| EvalError {
                    message: format!("unknown V `{v}`"),
                })?;
                let sinks_t = match sinks {
                    Some(sn) => Some(env.get(sn).ok_or_else(|| EvalError {
                        message: format!("unknown sinks `{sn}`"),
                    })?),
                    None => None,
                };
                let bias_t = match score_bias {
                    Some(bn) => Some(env.get(bn).ok_or_else(|| EvalError {
                        message: format!("unknown score_bias `{bn}`"),
                    })?),
                    None => None,
                };
                let kv_lens_t = match kv_lens {
                    Some(kl) => Some(env.get(kl).ok_or_else(|| EvalError {
                        message: format!("unknown kv_lens `{kl}`"),
                    })?),
                    None => None,
                };

                let apply_logit_transforms = |mut s: f64, bias_val: Option<f64>| -> f64 {
                    if let Some(cap) = score_softcap {
                        s = cap * (s / cap).tanh();
                    }
                    if let Some(bv) = bias_val {
                        s += bv;
                    }
                    s
                };

                if let Some(pt_name) = page_table {
                    // Paged 3D or 4D GQA attention.
                    let pt = env.get(pt_name).ok_or_else(|| EvalError {
                        message: format!("unknown page_table `{pt_name}`"),
                    })?;
                    if pt.dims.len() != 2 || kt.dims.len() != 4 || vt.dims.len() != 4 {
                        return Err(EvalError {
                            message: format!(
                                "paged Attention `{out}` requires page_table [B, max_pages] and 4D k/v [num_pages, page_size, H_kv, D]"
                            ),
                        });
                    }
                    let b_count = pt.dims[0];
                    let max_pages = pt.dims[1];
                    let num_pages = kt.dims[0];
                    let page_size = kt.dims[1];
                    let h_kv = kt.dims[2];
                    let d = kt.dims[3];
                    let d_v = vt.dims[3];
                    let max_kv_cap = max_pages * page_size;

                    let (h_q, out_dims, lse_dims, q_is_4d, s_q_4d) = match qt.dims.as_slice() {
                        [t_q, hq, qd] if *qd == d => {
                            (*hq, vec![*t_q, *hq, d_v], vec![*t_q, *hq], false, 0usize)
                        }
                        [bq, hq, sq, qd] if *bq == b_count && *qd == d => (
                            *hq,
                            vec![*bq, *hq, *sq, d_v],
                            vec![*bq, *hq, *sq],
                            true,
                            *sq,
                        ),
                        _ => {
                            return Err(EvalError {
                                message: format!(
                                    "paged Attention `{out}` q shape {:?} incompatible with head dim {d}",
                                    qt.dims
                                ),
                            });
                        }
                    };
                    if h_kv == 0 || h_q < h_kv || h_q % h_kv != 0 {
                        return Err(EvalError {
                            message: format!(
                                "paged Attention `{out}` H_q={h_q} not a multiple of H_kv={h_kv}"
                            ),
                        });
                    }
                    let group = h_q / h_kv;

                    let segments: Vec<(usize, usize)> = if q_is_4d {
                        (0..b_count).map(|_| (0, s_q_4d)).collect()
                    } else if let Some(cu_name) = varlen_cu_seqlens {
                        let cu = env.get(cu_name).ok_or_else(|| EvalError {
                            message: format!("unknown cu_seqlens `{cu_name}`"),
                        })?;
                        if cu.data.len() != b_count + 1 {
                            return Err(EvalError {
                                message: format!(
                                    "paged Attention `{out}` cu_seqlens len {} != B+1 ({})",
                                    cu.data.len(),
                                    b_count + 1
                                ),
                            });
                        }
                        cu.data
                            .windows(2)
                            .map(|w| (w[0] as usize, (w[1] as usize).min(qt.dims[0])))
                            .collect()
                    } else {
                        if qt.dims[0] != b_count {
                            return Err(EvalError {
                                message: format!(
                                    "paged Attention `{out}` 3D q dim0 ({}) != page_table B ({b_count})",
                                    qt.dims[0]
                                ),
                            });
                        }
                        (0..b_count).map(|b| (b, b + 1)).collect()
                    };

                    let max_q_seg = segments
                        .iter()
                        .map(|&(s, e)| e.saturating_sub(s))
                        .max()
                        .unwrap_or(1);
                    let bias_strides = if let Some(bt) = bias_t {
                        Some(compute_right_aligned_strides(
                            &bt.dims,
                            &[b_count, h_q, max_q_seg, max_kv_cap],
                            "Attention score_bias",
                        )?)
                    } else {
                        None
                    };

                    let out_total: usize = out_dims.iter().copied().product();
                    let lse_total: usize = lse_dims.iter().copied().product();
                    let mut out_data = vec![0.0f64; out_total];
                    let mut out_mag = vec![0.0f64; out_total];
                    let mut lse_data = vec![0.0f64; lse_total];

                    for (b, &(q_start, q_end)) in segments.iter().enumerate() {
                        let q_seg_len = q_end.saturating_sub(q_start);
                        let kv_len = if let Some(kl) = kv_lens_t {
                            let raw = get_f64(&kl.data, b, "kv_lens")?;
                            if !raw.is_finite() || raw < 0.0 || (raw as usize) > max_kv_cap {
                                return Err(EvalError {
                                    message: format!(
                                        "paged Attention `{out}` kv_lens[{b}]={raw} exceeds capacity {max_kv_cap}"
                                    ),
                                });
                            }
                            raw as usize
                        } else {
                            max_kv_cap
                        };
                        let past_offset = kv_len.saturating_sub(q_seg_len);

                        for hq in 0..h_q {
                            let hkv = hq / group;
                            let sink_val = match sinks_t {
                                Some(st) => Some(get_f64(&st.data, hq, "sinks")?),
                                None => None,
                            };
                            for qi_local in 0..q_seg_len {
                                let q_pos = qi_local + past_offset;
                                let q_base = if q_is_4d {
                                    (((b * h_q + hq) * s_q_4d) + qi_local) * d
                                } else {
                                    ((q_start + qi_local) * h_q + hq) * d
                                };
                                let mut scores = Vec::new();
                                let mut v_bases = Vec::new();
                                for k_pos in 0..kv_len {
                                    if *causal && k_pos > q_pos {
                                        continue;
                                    }
                                    if let Some(win) = swa_window
                                        && q_pos >= (*win as usize)
                                        && k_pos + (*win as usize) <= q_pos
                                    {
                                        continue;
                                    }
                                    let log_page = k_pos / page_size;
                                    let page_off = k_pos % page_size;
                                    let phys_raw =
                                        get_f64(&pt.data, b * max_pages + log_page, pt_name)?;
                                    if !phys_raw.is_finite()
                                        || phys_raw < 0.0
                                        || (phys_raw as usize) >= num_pages
                                    {
                                        return Err(EvalError {
                                            message: format!(
                                                "paged Attention `{out}` page_table[{b}, {log_page}]={phys_raw} OOB (num_pages={num_pages})"
                                            ),
                                        });
                                    }
                                    let phys_page = phys_raw as usize;
                                    let k_base =
                                        (((phys_page * page_size + page_off) * h_kv) + hkv) * d;
                                    let v_base =
                                        (((phys_page * page_size + page_off) * h_kv) + hkv) * d_v;
                                    let mut dot = 0.0f64;
                                    for dd in 0..d {
                                        dot += get_f64(&qt.data, q_base + dd, q)?
                                            * get_f64(&kt.data, k_base + dd, k)?;
                                    }
                                    let bias_val =
                                        if let (Some(bt), Some(bs)) = (bias_t, &bias_strides) {
                                            let off = b * bs[0]
                                                + hq * bs[1]
                                                + qi_local * bs[2]
                                                + k_pos * bs[3];
                                            Some(get_f64(&bt.data, off, "score_bias")?)
                                        } else {
                                            None
                                        };
                                    scores.push(apply_logit_transforms(dot * *scale, bias_val));
                                    v_bases.push(v_base);
                                }
                                let (out_base, lse_idx) = if q_is_4d {
                                    let li = (b * h_q + hq) * s_q_4d + qi_local;
                                    (li * d_v, li)
                                } else {
                                    let li = (q_start + qi_local) * h_q + hq;
                                    (li * d_v, li)
                                };
                                let lse = eval_softmax_row(
                                    &scores,
                                    &v_bases,
                                    vt,
                                    v,
                                    sink_val,
                                    &mut out_data[out_base..out_base + d_v],
                                    &mut out_mag[out_base..out_base + d_v],
                                )?;
                                lse_data[lse_idx] = lse;
                            }
                        }
                    }

                    env.insert(
                        out.clone(),
                        EvalTensor {
                            dims: out_dims,
                            data: out_data,
                            mag: out_mag,
                            from_legacy_reduce_1d: false,
                        },
                    );
                    if let Some(lse_name) = out_lse {
                        let lse_mag = abs_vec(&lse_data);
                        env.insert(
                            lse_name.clone(),
                            EvalTensor {
                                dims: lse_dims,
                                data: lse_data,
                                mag: lse_mag,
                                from_legacy_reduce_1d: false,
                            },
                        );
                    }
                } else {
                    match qt.dims.len() {
                        2 => {
                            let d = qt.dims[1];
                            let d_v = vt.dims[1];
                            let q_len = qt.dims[0];
                            let kv_len_total = kt.dims[0];
                            let segments: Vec<(usize, usize, usize, usize)> =
                                if let Some(cu_name) = varlen_cu_seqlens {
                                    let cu = env.get(cu_name).ok_or_else(|| EvalError {
                                        message: format!("unknown cu_seqlens `{cu_name}`"),
                                    })?;
                                    let mut segs = Vec::new();
                                    for w in cu.data.windows(2) {
                                        let s = w[0] as usize;
                                        let e = w[1] as usize;
                                        segs.push((s, e.min(q_len), s, e.min(kv_len_total)));
                                    }
                                    segs
                                } else {
                                    vec![(0, q_len, 0, kv_len_total)]
                                };
                            let bias_strides = if let Some(bt) = bias_t {
                                Some(compute_right_aligned_strides(
                                    &bt.dims,
                                    &[q_len, kv_len_total],
                                    "Attention score_bias",
                                )?)
                            } else {
                                None
                            };
                            let sink_val = match sinks_t {
                                Some(st) => Some(get_f64(&st.data, 0, "sinks")?),
                                None => None,
                            };
                            let mut out_data = vec![0.0f64; q_len * d_v];
                            let mut out_mag = vec![0.0f64; q_len * d_v];
                            let mut lse_data = vec![0.0f64; q_len];

                            for (q_start, q_end, k_start, k_end) in segments {
                                let q_seg_len = q_end.saturating_sub(q_start);
                                let k_seg_len = k_end.saturating_sub(k_start);
                                let past_offset = k_seg_len.saturating_sub(q_seg_len);
                                for qi in q_start..q_end {
                                    let q_pos = (qi - q_start) + past_offset;
                                    let mut scores = Vec::new();
                                    let mut v_bases = Vec::new();
                                    for ki in k_start..k_end {
                                        let k_pos = ki - k_start;
                                        if *causal && k_pos > q_pos {
                                            continue;
                                        }
                                        if let Some(win) = swa_window
                                            && q_pos >= (*win as usize)
                                            && k_pos + (*win as usize) <= q_pos
                                        {
                                            continue;
                                        }
                                        let mut dot = 0.0f64;
                                        for dd in 0..d {
                                            dot += get_f64(&qt.data, qi * d + dd, q)?
                                                * get_f64(&kt.data, ki * d + dd, k)?;
                                        }
                                        let bias_val =
                                            if let (Some(bt), Some(bs)) = (bias_t, &bias_strides) {
                                                let off = qi * bs[0] + ki * bs[1];
                                                Some(get_f64(&bt.data, off, "score_bias")?)
                                            } else {
                                                None
                                            };
                                        scores.push(apply_logit_transforms(dot * *scale, bias_val));
                                        v_bases.push(ki * d_v);
                                    }
                                    let lse = eval_softmax_row(
                                        &scores,
                                        &v_bases,
                                        vt,
                                        v,
                                        sink_val,
                                        &mut out_data[qi * d_v..(qi + 1) * d_v],
                                        &mut out_mag[qi * d_v..(qi + 1) * d_v],
                                    )?;
                                    lse_data[qi] = lse;
                                }
                            }
                            env.insert(
                                out.clone(),
                                EvalTensor {
                                    dims: vec![q_len, d_v],
                                    data: out_data,
                                    mag: out_mag,
                                    from_legacy_reduce_1d: false,
                                },
                            );
                            if let Some(lse_name) = out_lse {
                                let lse_mag = abs_vec(&lse_data);
                                env.insert(
                                    lse_name.clone(),
                                    EvalTensor {
                                        dims: vec![q_len],
                                        data: lse_data,
                                        mag: lse_mag,
                                        from_legacy_reduce_1d: false,
                                    },
                                );
                            }
                        }
                        3 => {
                            let t_q = qt.dims[0];
                            let h_q = qt.dims[1];
                            let d = qt.dims[2];
                            let t_kv = kt.dims[0];
                            let h_kv = kt.dims[1];
                            let d_v = vt.dims[2];
                            if h_kv == 0 || h_q < h_kv || h_q % h_kv != 0 {
                                return Err(EvalError {
                                    message: format!(
                                        "3D Attention `{out}` H_q={h_q} not a multiple of H_kv={h_kv}"
                                    ),
                                });
                            }
                            let group = h_q / h_kv;
                            let segments: Vec<(usize, usize, usize, usize)> =
                                if let Some(cu_name) = varlen_cu_seqlens {
                                    let cu = env.get(cu_name).ok_or_else(|| EvalError {
                                        message: format!("unknown cu_seqlens `{cu_name}`"),
                                    })?;
                                    cu.data
                                        .windows(2)
                                        .map(|w| {
                                            let s = w[0] as usize;
                                            let e = w[1] as usize;
                                            (s, e.min(t_q), s, e.min(t_kv))
                                        })
                                        .collect()
                                } else {
                                    vec![(0, t_q, 0, t_kv)]
                                };
                            let bias_strides = if let Some(bt) = bias_t {
                                Some(compute_right_aligned_strides(
                                    &bt.dims,
                                    &[segments.len(), h_q, t_q, t_kv],
                                    "Attention score_bias",
                                )?)
                            } else {
                                None
                            };

                            let mut out_data = vec![0.0f64; t_q * h_q * d_v];
                            let mut out_mag = vec![0.0f64; t_q * h_q * d_v];
                            let mut lse_data = vec![0.0f64; t_q * h_q];

                            for (seg_idx, &(q_start, q_end, k_start, k_end)) in
                                segments.iter().enumerate()
                            {
                                let q_seg_len = q_end.saturating_sub(q_start);
                                let k_seg_len = k_end.saturating_sub(k_start);
                                let past_offset = k_seg_len.saturating_sub(q_seg_len);
                                for hq in 0..h_q {
                                    let hkv = hq / group;
                                    let sink_val = match sinks_t {
                                        Some(st) => Some(get_f64(&st.data, hq, "sinks")?),
                                        None => None,
                                    };
                                    for qi in q_start..q_end {
                                        let qi_local = qi - q_start;
                                        let q_pos = qi_local + past_offset;
                                        let q_base = (qi * h_q + hq) * d;
                                        let mut scores = Vec::new();
                                        let mut v_bases = Vec::new();
                                        for ki in k_start..k_end {
                                            let k_pos = ki - k_start;
                                            if *causal && k_pos > q_pos {
                                                continue;
                                            }
                                            if let Some(win) = swa_window
                                                && q_pos >= (*win as usize)
                                                && k_pos + (*win as usize) <= q_pos
                                            {
                                                continue;
                                            }
                                            let k_base = (ki * h_kv + hkv) * d;
                                            let v_base = (ki * h_kv + hkv) * d_v;
                                            let mut dot = 0.0f64;
                                            for dd in 0..d {
                                                dot += get_f64(&qt.data, q_base + dd, q)?
                                                    * get_f64(&kt.data, k_base + dd, k)?;
                                            }
                                            let bias_val = if let (Some(bt), Some(bs)) =
                                                (bias_t, &bias_strides)
                                            {
                                                let off = seg_idx * bs[0]
                                                    + hq * bs[1]
                                                    + qi_local * bs[2]
                                                    + k_pos * bs[3];
                                                Some(get_f64(&bt.data, off, "score_bias")?)
                                            } else {
                                                None
                                            };
                                            scores.push(apply_logit_transforms(
                                                dot * *scale,
                                                bias_val,
                                            ));
                                            v_bases.push(v_base);
                                        }
                                        let lse_idx = qi * h_q + hq;
                                        let out_base = lse_idx * d_v;
                                        let lse = eval_softmax_row(
                                            &scores,
                                            &v_bases,
                                            vt,
                                            v,
                                            sink_val,
                                            &mut out_data[out_base..out_base + d_v],
                                            &mut out_mag[out_base..out_base + d_v],
                                        )?;
                                        lse_data[lse_idx] = lse;
                                    }
                                }
                            }
                            env.insert(
                                out.clone(),
                                EvalTensor {
                                    dims: vec![t_q, h_q, d_v],
                                    data: out_data,
                                    mag: out_mag,
                                    from_legacy_reduce_1d: false,
                                },
                            );
                            if let Some(lse_name) = out_lse {
                                let lse_mag = abs_vec(&lse_data);
                                env.insert(
                                    lse_name.clone(),
                                    EvalTensor {
                                        dims: vec![t_q, h_q],
                                        data: lse_data,
                                        mag: lse_mag,
                                        from_legacy_reduce_1d: false,
                                    },
                                );
                            }
                        }
                        4 => {
                            let b_count = qt.dims[0];
                            let h_q = qt.dims[1];
                            let s_q = qt.dims[2];
                            let d = qt.dims[3];
                            let h_kv = kt.dims[1];
                            let s_kv = kt.dims[2];
                            let d_v = vt.dims[3];
                            if h_kv == 0 || h_q < h_kv || h_q % h_kv != 0 {
                                return Err(EvalError {
                                    message: format!(
                                        "4D Attention `{out}` H_q={h_q} not a multiple of H_kv={h_kv}"
                                    ),
                                });
                            }
                            let group = h_q / h_kv;
                            let bias_strides = if let Some(bt) = bias_t {
                                Some(compute_right_aligned_strides(
                                    &bt.dims,
                                    &[b_count, h_q, s_q, s_kv],
                                    "Attention score_bias",
                                )?)
                            } else {
                                None
                            };
                            let mut out_data = vec![0.0f64; b_count * h_q * s_q * d_v];
                            let mut out_mag = vec![0.0f64; b_count * h_q * s_q * d_v];
                            let mut lse_data = vec![0.0f64; b_count * h_q * s_q];

                            for b in 0..b_count {
                                let kv_len = if let Some(kl) = kv_lens_t {
                                    let raw = get_f64(&kl.data, b, "kv_lens")?;
                                    if !raw.is_finite() || raw < 0.0 || (raw as usize) > s_kv {
                                        return Err(EvalError {
                                            message: format!(
                                                "4D Attention `{out}` kv_lens[{b}]={raw} exceeds S_kv={s_kv}"
                                            ),
                                        });
                                    }
                                    raw as usize
                                } else {
                                    s_kv
                                };
                                let past_offset = kv_len.saturating_sub(s_q);
                                for hq in 0..h_q {
                                    let hkv = hq / group;
                                    let sink_val = match sinks_t {
                                        Some(st) => Some(get_f64(&st.data, hq, "sinks")?),
                                        None => None,
                                    };
                                    for qi in 0..s_q {
                                        let q_pos = qi + past_offset;
                                        let q_base = (((b * h_q + hq) * s_q) + qi) * d;
                                        let mut scores = Vec::new();
                                        let mut v_bases = Vec::new();
                                        for ki in 0..kv_len {
                                            if *causal && ki > q_pos {
                                                continue;
                                            }
                                            if let Some(win) = swa_window
                                                && q_pos >= (*win as usize)
                                                && ki + (*win as usize) <= q_pos
                                            {
                                                continue;
                                            }
                                            let k_base = (((b * h_kv + hkv) * s_kv) + ki) * d;
                                            let v_base = (((b * h_kv + hkv) * s_kv) + ki) * d_v;
                                            let mut dot = 0.0f64;
                                            for dd in 0..d {
                                                dot += get_f64(&qt.data, q_base + dd, q)?
                                                    * get_f64(&kt.data, k_base + dd, k)?;
                                            }
                                            let bias_val = if let (Some(bt), Some(bs)) =
                                                (bias_t, &bias_strides)
                                            {
                                                let off = b * bs[0]
                                                    + hq * bs[1]
                                                    + qi * bs[2]
                                                    + ki * bs[3];
                                                Some(get_f64(&bt.data, off, "score_bias")?)
                                            } else {
                                                None
                                            };
                                            scores.push(apply_logit_transforms(
                                                dot * *scale,
                                                bias_val,
                                            ));
                                            v_bases.push(v_base);
                                        }
                                        let lse_idx = (b * h_q + hq) * s_q + qi;
                                        let out_base = lse_idx * d_v;
                                        let lse = eval_softmax_row(
                                            &scores,
                                            &v_bases,
                                            vt,
                                            v,
                                            sink_val,
                                            &mut out_data[out_base..out_base + d_v],
                                            &mut out_mag[out_base..out_base + d_v],
                                        )?;
                                        lse_data[lse_idx] = lse;
                                    }
                                }
                            }
                            env.insert(
                                out.clone(),
                                EvalTensor {
                                    dims: vec![b_count, h_q, s_q, d_v],
                                    data: out_data,
                                    mag: out_mag,
                                    from_legacy_reduce_1d: false,
                                },
                            );
                            if let Some(lse_name) = out_lse {
                                let lse_mag = abs_vec(&lse_data);
                                env.insert(
                                    lse_name.clone(),
                                    EvalTensor {
                                        dims: vec![b_count, h_q, s_q],
                                        data: lse_data,
                                        mag: lse_mag,
                                        from_legacy_reduce_1d: false,
                                    },
                                );
                            }
                        }
                        other => {
                            return Err(EvalError {
                                message: format!(
                                    "Attention `{out}` unsupported Q rank {other} (expected 2, 3, or 4)"
                                ),
                            });
                        }
                    }
                }
            }
            TensorNode::CausalConv1d {
                out,
                state_inout,
                input,
                weight,
                slot_ids,
                positions,
                window,
                scale,
                null_slot_id,
            } => {
                let x = env
                    .get(input)
                    .ok_or_else(|| EvalError {
                        message: format!("unknown input `{input}`"),
                    })?
                    .clone();
                let w = env
                    .get(weight)
                    .ok_or_else(|| EvalError {
                        message: format!("unknown weight `{weight}`"),
                    })?
                    .clone();
                let mut state = env
                    .get(state_inout)
                    .ok_or_else(|| EvalError {
                        message: format!("unknown state `{state_inout}`"),
                    })?
                    .clone();
                let slots = env
                    .get(slot_ids)
                    .ok_or_else(|| EvalError {
                        message: format!("unknown slots `{slot_ids}`"),
                    })?
                    .clone();
                let pos = env
                    .get(positions)
                    .ok_or_else(|| EvalError {
                        message: format!("unknown positions `{positions}`"),
                    })?
                    .clone();

                let h = (*x.dims.last().unwrap_or(&1)).max(1);
                let tokens = x.data.len() / h;
                let n_slots = *state.dims.first().ok_or_else(|| EvalError {
                    message: format!("state buffer `{state_inout}` must have non-empty shape"),
                })?;
                let win = (*window as usize).max(1);
                let hist = win.saturating_sub(1);
                let mut out_data = vec![0.0f64; tokens * h];
                let mut out_mag = vec![0.0f64; tokens * h];
                let scale_abs = scale.abs();

                for t in 0..tokens {
                    let slot = get_f64(&slots.data, t, slot_ids)? as u32;
                    let p = get_f64(&pos.data, t, positions)? as usize;
                    for c in 0..h {
                        let cur_x = get_f64(&x.data, t * h + c, input)?;
                        let cur_x_mag = get_f64(&x.mag, t * h + c, input)?;
                        let w_cur_idx = c * win + hist;
                        let mut acc = get_f64(&w.data, w_cur_idx, weight)? * cur_x;
                        let mut mag_acc = get_f64(&w.mag, w_cur_idx, weight)? * cur_x_mag;
                        if slot != *null_slot_id && (slot as usize) < n_slots {
                            let s_base = (slot as usize) * hist * h;
                            for k in 0..hist {
                                let valid_hist = p >= (hist - k);
                                let (tap, tap_mag) = if valid_hist {
                                    (
                                        get_f64(&state.data, s_base + k * h + c, state_inout)?,
                                        get_f64(&state.mag, s_base + k * h + c, state_inout)?,
                                    )
                                } else {
                                    (0.0, 0.0)
                                };
                                let w_idx = c * win + k;
                                acc += get_f64(&w.data, w_idx, weight)? * tap;
                                mag_acc += get_f64(&w.mag, w_idx, weight)? * tap_mag;
                            }
                            if hist > 0 {
                                for k in 0..(hist - 1) {
                                    let nxt = get_f64(
                                        &state.data,
                                        s_base + (k + 1) * h + c,
                                        state_inout,
                                    )?;
                                    let nxt_mag =
                                        get_f64(&state.mag, s_base + (k + 1) * h + c, state_inout)?;
                                    if let Some(dst) = state.data.get_mut(s_base + k * h + c) {
                                        *dst = nxt;
                                    }
                                    if let Some(dst) = state.mag.get_mut(s_base + k * h + c) {
                                        *dst = nxt_mag;
                                    }
                                }
                                if let Some(dst) = state.data.get_mut(s_base + (hist - 1) * h + c) {
                                    *dst = cur_x;
                                }
                                if let Some(dst) = state.mag.get_mut(s_base + (hist - 1) * h + c) {
                                    *dst = cur_x_mag;
                                }
                            }
                        }
                        if let Some(dst) = out_data.get_mut(t * h + c) {
                            *dst = acc * *scale;
                        }
                        if let Some(dst) = out_mag.get_mut(t * h + c) {
                            *dst = mag_acc * scale_abs;
                        }
                    }
                }
                env.insert(state_inout.clone(), state);
                env.insert(
                    out.clone(),
                    EvalTensor {
                        dims: vec![tokens, h],
                        data: out_data,
                        mag: out_mag,
                        from_legacy_reduce_1d: false,
                    },
                );
            }
            TensorNode::Gather {
                out,
                table,
                indices,
                axis,
                batch_dims,
            } => {
                let tbl = env.get(table).ok_or_else(|| EvalError {
                    message: format!("unknown table `{table}`"),
                })?;
                let idx = env.get(indices).ok_or_else(|| EvalError {
                    message: format!("unknown indices `{indices}`"),
                })?;
                let ax = normalize_axis(axis.unwrap_or(0), tbl.dims.len())?;
                if *batch_dims > ax || *batch_dims > idx.dims.len() {
                    return Err(EvalError {
                        message: format!(
                            "Gather `{out}` batch_dims ({batch_dims}) exceeds axis ({ax}) or indices rank ({})",
                            idx.dims.len()
                        ),
                    });
                }
                if tbl.dims[..*batch_dims] != idx.dims[..*batch_dims] {
                    return Err(EvalError {
                        message: format!(
                            "Gather `{out}` batch dims mismatch: {:?} vs {:?}",
                            &tbl.dims[..*batch_dims],
                            &idx.dims[..*batch_dims]
                        ),
                    });
                }
                let batch_sz: usize = tbl.dims[..*batch_dims].iter().copied().product();
                let mid_sz: usize = tbl.dims[*batch_dims..ax].iter().copied().product();
                let axis_len = tbl.dims[ax];
                let inner_sz: usize = tbl.dims[ax + 1..].iter().copied().product();
                let idx_slice_sz: usize = idx.dims[*batch_dims..].iter().copied().product();

                let mut out_dims = Vec::new();
                out_dims.extend_from_slice(&tbl.dims[..ax]);
                out_dims.extend_from_slice(&idx.dims[*batch_dims..]);
                out_dims.extend_from_slice(&tbl.dims[ax + 1..]);

                let mut out_data = vec![0.0f64; batch_sz * mid_sz * idx_slice_sz * inner_sz];
                let mut out_mag = vec![0.0f64; batch_sz * mid_sz * idx_slice_sz * inner_sz];
                for b in 0..batch_sz {
                    for m in 0..mid_sz {
                        for j in 0..idx_slice_sz {
                            let raw_i = get_f64(&idx.data, b * idx_slice_sz + j, indices)?;
                            if !raw_i.is_finite() || raw_i < 0.0 || (raw_i as usize) >= axis_len {
                                return Err(EvalError {
                                    message: format!(
                                        "Gather `{out}` index {raw_i} OOB (axis_len={axis_len})"
                                    ),
                                });
                            }
                            let row = raw_i as usize;
                            let src_base = ((b * mid_sz + m) * axis_len + row) * inner_sz;
                            let dst_base = ((b * mid_sz + m) * idx_slice_sz + j) * inner_sz;
                            let src_slice = tbl
                                .data
                                .get(src_base..src_base + inner_sz)
                                .ok_or_else(|| EvalError {
                                    message: format!("Gather `{out}` source slice OOB"),
                                })?;
                            let src_mag_slice = tbl
                                .mag
                                .get(src_base..src_base + inner_sz)
                                .ok_or_else(|| EvalError {
                                    message: format!("Gather `{out}` source mag slice OOB"),
                                })?;
                            out_data[dst_base..dst_base + inner_sz].copy_from_slice(src_slice);
                            out_mag[dst_base..dst_base + inner_sz].copy_from_slice(src_mag_slice);
                        }
                    }
                }
                env.insert(
                    out.clone(),
                    EvalTensor {
                        dims: out_dims,
                        data: out_data,
                        mag: out_mag,
                        from_legacy_reduce_1d: false,
                    },
                );
            }
            TensorNode::Reshape { out, input, shape } => {
                let inp = env.get(input).ok_or_else(|| EvalError {
                    message: format!("unknown input `{input}`"),
                })?;
                let mut new_dims = Vec::with_capacity(shape.len());
                for tok in shape {
                    new_dims.push(resolve_dim(tok, &inputs.dims)?);
                }
                let new_elems: usize = new_dims.iter().copied().try_fold(1usize, |acc, d| {
                    acc.checked_mul(d).ok_or_else(|| EvalError {
                        message: format!("Reshape `{out}` element count overflow"),
                    })
                })?;
                if new_elems != inp.data.len() {
                    return Err(EvalError {
                        message: format!(
                            "Reshape `{out}` element count {new_elems} disagrees with input `{input}` count {}",
                            inp.data.len()
                        ),
                    });
                }
                env.insert(
                    out.clone(),
                    EvalTensor {
                        dims: new_dims,
                        data: inp.data.clone(),
                        mag: inp.mag.clone(),
                        from_legacy_reduce_1d: false,
                    },
                );
            }
            TensorNode::Transpose { out, input, perm } => {
                let inp = env.get(input).ok_or_else(|| EvalError {
                    message: format!("unknown input `{input}`"),
                })?;
                let rank = inp.dims.len();
                if perm.len() != rank {
                    return Err(EvalError {
                        message: format!(
                            "Transpose `{out}` perm len {} != input rank {rank}",
                            perm.len()
                        ),
                    });
                }
                let in_strides = row_major_strides(&inp.dims);
                let out_dims: Vec<usize> = perm.iter().map(|&p| inp.dims[p]).collect();
                let perm_in_strides: Vec<usize> = perm.iter().map(|&p| in_strides[p]).collect();
                let total = inp.data.len();
                let mut out_data = vec![0.0f64; total];
                let mut out_mag = vec![0.0f64; total];
                let mut coords = vec![0usize; rank];
                let mut in_off = 0usize;
                for (slot, mag_slot) in out_data.iter_mut().zip(out_mag.iter_mut()) {
                    *slot = get_f64(&inp.data, in_off, input)?;
                    *mag_slot = get_f64(&inp.mag, in_off, input)?;
                    for ax in (0..rank).rev() {
                        coords[ax] += 1;
                        in_off += perm_in_strides[ax];
                        if coords[ax] < out_dims[ax] {
                            break;
                        }
                        in_off -= coords[ax] * perm_in_strides[ax];
                        coords[ax] = 0;
                    }
                }
                env.insert(
                    out.clone(),
                    EvalTensor {
                        dims: out_dims,
                        data: out_data,
                        mag: out_mag,
                        from_legacy_reduce_1d: false,
                    },
                );
            }
            TensorNode::Slice {
                out,
                input,
                axis,
                start,
                end,
            } => {
                let inp = env.get(input).ok_or_else(|| EvalError {
                    message: format!("unknown input `{input}`"),
                })?;
                let ax = normalize_axis(*axis, inp.dims.len())?;
                let s = resolve_dim(start, &inputs.dims)?;
                let e = resolve_dim(end, &inputs.dims)?;
                let dim = inp.dims[ax];
                if s >= e || e > dim {
                    return Err(EvalError {
                        message: format!(
                            "Slice `{out}` range [{s}, {e}) invalid for axis {ax} of length {dim}"
                        ),
                    });
                }
                let len = e - s;
                let outer: usize = inp.dims[..ax].iter().copied().product();
                let inner: usize = inp.dims[ax + 1..].iter().copied().product();
                let mut out_data = Vec::with_capacity(outer * len * inner);
                let mut out_mag = Vec::with_capacity(outer * len * inner);
                for o in 0..outer {
                    let src_start = (o * dim + s) * inner;
                    let src_end = (o * dim + e) * inner;
                    let slice = inp.data.get(src_start..src_end).ok_or_else(|| EvalError {
                        message: format!("Slice `{out}` range OOB"),
                    })?;
                    let mag_slice = inp.mag.get(src_start..src_end).ok_or_else(|| EvalError {
                        message: format!("Slice `{out}` mag range OOB"),
                    })?;
                    out_data.extend_from_slice(slice);
                    out_mag.extend_from_slice(mag_slice);
                }
                let mut out_dims = inp.dims.clone();
                out_dims[ax] = len;
                env.insert(
                    out.clone(),
                    EvalTensor {
                        dims: out_dims,
                        data: out_data,
                        mag: out_mag,
                        from_legacy_reduce_1d: false,
                    },
                );
            }
            TensorNode::Concat {
                out,
                inputs: in_names,
                axis,
            } => {
                if in_names.is_empty() {
                    return Err(EvalError {
                        message: format!("Concat `{out}` requires at least one input"),
                    });
                }
                let mut tensors = Vec::with_capacity(in_names.len());
                for n in in_names {
                    tensors.push(env.get(n).ok_or_else(|| EvalError {
                        message: format!("unknown tensor `{n}`"),
                    })?);
                }
                let rank = tensors[0].dims.len();
                let ax = normalize_axis(*axis, rank)?;
                let mut out_ax = 0usize;
                for (i, t) in tensors.iter().enumerate() {
                    if t.dims.len() != rank {
                        return Err(EvalError {
                            message: format!(
                                "Concat `{out}` input[{i}] rank {} != {rank}",
                                t.dims.len()
                            ),
                        });
                    }
                    for d in 0..rank {
                        if d != ax && t.dims[d] != tensors[0].dims[d] {
                            return Err(EvalError {
                                message: format!(
                                    "Concat `{out}` non-concat axis {d} mismatch: {} vs {}",
                                    tensors[0].dims[d], t.dims[d]
                                ),
                            });
                        }
                    }
                    out_ax += t.dims[ax];
                }
                let outer: usize = tensors[0].dims[..ax].iter().copied().product();
                let inner: usize = tensors[0].dims[ax + 1..].iter().copied().product();
                let mut out_data = Vec::with_capacity(outer * out_ax * inner);
                let mut out_mag = Vec::with_capacity(outer * out_ax * inner);
                for o in 0..outer {
                    for t in &tensors {
                        let chunk = t.dims[ax] * inner;
                        let start = o * chunk;
                        let slice = t.data.get(start..start + chunk).ok_or_else(|| EvalError {
                            message: format!("Concat `{out}` source slice OOB"),
                        })?;
                        let mag_slice =
                            t.mag.get(start..start + chunk).ok_or_else(|| EvalError {
                                message: format!("Concat `{out}` source mag slice OOB"),
                            })?;
                        out_data.extend_from_slice(slice);
                        out_mag.extend_from_slice(mag_slice);
                    }
                }
                let mut out_dims = tensors[0].dims.clone();
                out_dims[ax] = out_ax;
                env.insert(
                    out.clone(),
                    EvalTensor {
                        dims: out_dims,
                        data: out_data,
                        mag: out_mag,
                        from_legacy_reduce_1d: false,
                    },
                );
            }
            TensorNode::Scatter {
                out,
                base,
                indices,
                values,
                axis,
                batch_dims,
                mode,
                null_index,
            } => {
                let base_t = env.get(base).ok_or_else(|| EvalError {
                    message: format!("unknown base `{base}`"),
                })?;
                let idx_t = env.get(indices).ok_or_else(|| EvalError {
                    message: format!("unknown indices `{indices}`"),
                })?;
                let val_t = env.get(values).ok_or_else(|| EvalError {
                    message: format!("unknown values `{values}`"),
                })?;
                let ax = normalize_axis(*axis, base_t.dims.len())?;
                if *batch_dims > ax || *batch_dims > idx_t.dims.len() {
                    return Err(EvalError {
                        message: format!(
                            "Scatter `{out}` batch_dims ({batch_dims}) exceeds axis ({ax}) or indices rank ({})",
                            idx_t.dims.len()
                        ),
                    });
                }
                if base_t.dims[..*batch_dims] != idx_t.dims[..*batch_dims] {
                    return Err(EvalError {
                        message: format!(
                            "Scatter `{out}` batch dims mismatch: {:?} vs {:?}",
                            &base_t.dims[..*batch_dims],
                            &idx_t.dims[..*batch_dims]
                        ),
                    });
                }
                let mut expected_val_dims = Vec::new();
                expected_val_dims.extend_from_slice(&base_t.dims[..ax]);
                expected_val_dims.extend_from_slice(&idx_t.dims[*batch_dims..]);
                expected_val_dims.extend_from_slice(&base_t.dims[ax + 1..]);
                if val_t.dims != expected_val_dims {
                    return Err(EvalError {
                        message: format!(
                            "Scatter `{out}` values shape {:?} != expected {:?}",
                            val_t.dims, expected_val_dims
                        ),
                    });
                }

                let batch_sz: usize = base_t.dims[..*batch_dims].iter().copied().product();
                let mid_sz: usize = base_t.dims[*batch_dims..ax].iter().copied().product();
                let axis_len = base_t.dims[ax];
                let inner_sz: usize = base_t.dims[ax + 1..].iter().copied().product();
                let idx_slice_sz: usize = idx_t.dims[*batch_dims..].iter().copied().product();

                let mut out_data = base_t.data.clone();
                let mut out_mag = base_t.mag.clone();
                let out_dims = base_t.dims.clone();

                for b in 0..batch_sz {
                    for m in 0..mid_sz {
                        for j in 0..idx_slice_sz {
                            let raw_i = get_f64(&idx_t.data, b * idx_slice_sz + j, indices)?;
                            if !raw_i.is_finite() {
                                return Err(EvalError {
                                    message: format!(
                                        "Scatter `{out}` index is non-finite ({raw_i})"
                                    ),
                                });
                            }
                            let idx_i64 = raw_i.round() as i64;
                            let oob = idx_i64 < 0 || (idx_i64 as usize) >= axis_len;
                            if let Some(null_id) = null_index {
                                if idx_i64 == *null_id || oob {
                                    continue;
                                }
                            } else if oob {
                                return Err(EvalError {
                                    message: format!(
                                        "Scatter `{out}` index {idx_i64} OOB (axis_len={axis_len})"
                                    ),
                                });
                            }
                            let dst_row = idx_i64 as usize;
                            let dst_base = ((b * mid_sz + m) * axis_len + dst_row) * inner_sz;
                            let src_base = ((b * mid_sz + m) * idx_slice_sz + j) * inner_sz;
                            for ii in 0..inner_sz {
                                let v = get_f64(&val_t.data, src_base + ii, values)?;
                                let vm = get_f64(&val_t.mag, src_base + ii, values)?;
                                match mode {
                                    ScatterMode::Write => {
                                        out_data[dst_base + ii] = v;
                                        out_mag[dst_base + ii] = vm;
                                    }
                                    ScatterMode::Add => {
                                        out_data[dst_base + ii] += v;
                                        out_mag[dst_base + ii] += vm;
                                    }
                                }
                            }
                        }
                    }
                }
                env.insert(
                    out.clone(),
                    EvalTensor {
                        dims: out_dims,
                        data: out_data,
                        mag: out_mag,
                        from_legacy_reduce_1d: false,
                    },
                );
            }
            TensorNode::TopK {
                out_values,
                out_indices,
                input,
                k,
                axis,
                largest,
            } => {
                let inp = env.get(input).ok_or_else(|| EvalError {
                    message: format!("unknown input `{input}`"),
                })?;
                let ax = normalize_axis(*axis, inp.dims.len())?;
                let k_val = resolve_dim(k, &inputs.dims)?;
                let axis_len = inp.dims[ax];
                if k_val == 0 || k_val > axis_len {
                    return Err(EvalError {
                        message: format!("TopK k={k_val} out of range 1..={axis_len}"),
                    });
                }
                let outer: usize = inp.dims[..ax].iter().copied().product();
                let inner: usize = inp.dims[ax + 1..].iter().copied().product();
                let mut out_dims = inp.dims.clone();
                out_dims[ax] = k_val;
                let total_out = outer * k_val * inner;
                let mut vals_data = vec![0.0f64; total_out];
                let mut idxs_data = vec![0.0f64; total_out];
                let mut items: Vec<(usize, f64)> = Vec::with_capacity(axis_len);

                for o in 0..outer {
                    for i in 0..inner {
                        items.clear();
                        for idx_pos in 0..axis_len {
                            let v =
                                get_f64(&inp.data, (o * axis_len + idx_pos) * inner + i, input)?;
                            items.push((idx_pos, v));
                        }
                        // Strict lowest-index tie-breaking:
                        // largest: (a > b) || (a == b && idx_a < idx_b)
                        // smallest: (a < b) || (a == b && idx_a < idx_b)
                        items.sort_by(|&(ia, va), &(ib, vb)| {
                            let ord = if va.is_nan() && vb.is_nan() {
                                std::cmp::Ordering::Equal
                            } else if va.is_nan() {
                                std::cmp::Ordering::Greater
                            } else if vb.is_nan() {
                                std::cmp::Ordering::Less
                            } else if *largest {
                                vb.partial_cmp(&va).unwrap_or(std::cmp::Ordering::Equal)
                            } else {
                                va.partial_cmp(&vb).unwrap_or(std::cmp::Ordering::Equal)
                            };
                            ord.then_with(|| ia.cmp(&ib))
                        });
                        for (j, &(idx_pos, val)) in items.iter().take(k_val).enumerate() {
                            let dst = (o * k_val + j) * inner + i;
                            vals_data[dst] = val;
                            idxs_data[dst] = idx_pos as f64;
                        }
                    }
                }

                if let Some(v_name) = out_values {
                    let vals_mag = abs_vec(&vals_data);
                    env.insert(
                        v_name.clone(),
                        EvalTensor {
                            dims: out_dims.clone(),
                            data: vals_data,
                            mag: vals_mag,
                            from_legacy_reduce_1d: false,
                        },
                    );
                }
                if let Some(i_name) = out_indices {
                    let idxs_mag = abs_vec(&idxs_data);
                    env.insert(
                        i_name.clone(),
                        EvalTensor {
                            dims: out_dims,
                            data: idxs_data,
                            mag: idxs_mag,
                            from_legacy_reduce_1d: false,
                        },
                    );
                }
            }
            TensorNode::Quantize {
                out_codes,
                out_scales,
                out_tensor_scale,
                input,
                format,
            } => {
                let inp = env
                    .get(input)
                    .ok_or_else(|| EvalError {
                        message: format!("unknown input `{input}`"),
                    })?
                    .clone();
                if inp.dims.len() < 2 {
                    return Err(EvalError {
                        message: format!(
                            "Quantize `{out_codes}` input `{input}` must have rank >= 2"
                        ),
                    });
                }
                let k = *inp.dims.last().unwrap_or(&1);
                let total_rows = inp.data.len() / k.max(1);
                match format {
                    BlockQuantFormat::Mxfp8Ue8m0B32 => {
                        let scale_cols = k.div_ceil(32);
                        let mut code_bytes = Vec::with_capacity(total_rows * k);
                        let mut code_f64 = Vec::with_capacity(total_rows * k);
                        let mut scale_bytes = Vec::with_capacity(total_rows * scale_cols);
                        let mut scale_f64 = Vec::with_capacity(total_rows * scale_cols);
                        let ts_f64 = vec![1.0f64; total_rows];

                        for r in 0..total_rows {
                            let row = &inp.data[r * k..(r + 1) * k];
                            for b in 0..scale_cols {
                                let b_start = b * 32;
                                let b_end = (b_start + 32).min(k);
                                let amax = row[b_start..b_end]
                                    .iter()
                                    .fold(0.0f64, |acc, &v| acc.max(v.abs()));
                                let raw = if amax == 0.0 {
                                    0u8
                                } else {
                                    let exp = (amax / 448.0).log2().ceil() as i64;
                                    (exp + 127).clamp(0, 254) as u8
                                };
                                let s_f64 = f64::from(ue8m0_to_f32(raw));
                                scale_bytes.push(raw);
                                scale_f64.push(s_f64);
                                for &x in &row[b_start..b_end] {
                                    let q_byte = f32_to_e4m3_rn_satfinite((x / s_f64) as f32);
                                    code_bytes.push(q_byte);
                                    code_f64.push(f64::from(e4m3_to_f32(q_byte)));
                                }
                            }
                        }

                        let mut scale_dims = inp.dims.clone();
                        if let Some(last) = scale_dims.last_mut() {
                            *last = scale_cols;
                        }
                        let raw_c = RawTensor {
                            dtype: SpecDType::E4m3,
                            bytes: code_bytes,
                        };
                        let raw_s = RawTensor {
                            dtype: SpecDType::Ue8m0,
                            bytes: scale_bytes,
                        };
                        raw_env.insert(out_codes.clone(), raw_c.clone());
                        raw_env.insert(out_scales.clone(), raw_s.clone());
                        quantized_raw.insert(out_codes.clone(), raw_c);
                        quantized_raw.insert(out_scales.clone(), raw_s);
                        let code_mag = abs_vec(&code_f64);
                        let scale_mag = abs_vec(&scale_f64);
                        env.insert(
                            out_codes.clone(),
                            EvalTensor {
                                dims: inp.dims.clone(),
                                data: code_f64,
                                mag: code_mag,
                                from_legacy_reduce_1d: false,
                            },
                        );
                        env.insert(
                            out_scales.clone(),
                            EvalTensor {
                                dims: scale_dims,
                                data: scale_f64,
                                mag: scale_mag,
                                from_legacy_reduce_1d: false,
                            },
                        );
                        if let Some(ts_name) = out_tensor_scale {
                            let mut ts_dims = inp.dims.clone();
                            if let Some(last) = ts_dims.last_mut() {
                                *last = 1;
                            }
                            let ts_mag = abs_vec(&ts_f64);
                            env.insert(
                                ts_name.clone(),
                                EvalTensor {
                                    dims: ts_dims,
                                    data: ts_f64,
                                    mag: ts_mag,
                                    from_legacy_reduce_1d: false,
                                },
                            );
                        }
                    }
                    BlockQuantFormat::Nvfp4Ue4m3B16 => {
                        let scale_cols = k.div_ceil(16);
                        let packed_cols = k.div_ceil(2);
                        let mut code_bytes = Vec::with_capacity(total_rows * packed_cols);
                        let mut code_f64 = Vec::with_capacity(total_rows * k);
                        let mut scale_bytes = Vec::with_capacity(total_rows * scale_cols);
                        let mut scale_f64 = Vec::with_capacity(total_rows * scale_cols);
                        let mut ts_f64 = Vec::with_capacity(total_rows);
                        let mut row_nibs = Vec::with_capacity(k);

                        for r in 0..total_rows {
                            let row = &inp.data[r * k..(r + 1) * k];
                            let t_scale = if out_tensor_scale.is_some() {
                                let row_amax = row.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
                                if row_amax == 0.0 {
                                    1.0
                                } else {
                                    row_amax / (448.0 * 6.0)
                                }
                            } else {
                                1.0
                            };
                            ts_f64.push(t_scale);
                            row_nibs.clear();

                            for b in 0..scale_cols {
                                let b_start = b * 16;
                                let b_end = (b_start + 16).min(k);
                                let block_amax = row[b_start..b_end]
                                    .iter()
                                    .fold(0.0f64, |acc, &v| acc.max(v.abs()));
                                let s_raw = (block_amax / (6.0 * t_scale)) as f32;
                                let s_byte = f32_to_ue4m3_rn_sat(s_raw);
                                let s_f64 = f64::from(ue4m3_to_f32(s_byte));
                                scale_bytes.push(s_byte);
                                scale_f64.push(s_f64);
                                let denom = t_scale * s_f64;
                                for &x in &row[b_start..b_end] {
                                    let q = if denom == 0.0 {
                                        0.0f32
                                    } else {
                                        (x / denom) as f32
                                    };
                                    let nib = f32_to_e2m1_rn_satfinite(q) & 0x0f;
                                    row_nibs.push(nib);
                                    code_f64.push(f64::from(e2m1_to_f32(nib)));
                                }
                            }
                            for p in 0..packed_cols {
                                let lo = row_nibs[2 * p];
                                let hi = row_nibs.get(2 * p + 1).copied().unwrap_or(0);
                                code_bytes.push((lo & 0x0f) | ((hi & 0x0f) << 4));
                            }
                        }

                        let mut code_storage_dims = inp.dims.clone();
                        if let Some(last) = code_storage_dims.last_mut() {
                            *last = packed_cols;
                        }
                        let mut scale_dims = inp.dims.clone();
                        if let Some(last) = scale_dims.last_mut() {
                            *last = scale_cols;
                        }
                        let raw_c = RawTensor {
                            dtype: SpecDType::E2m1x2,
                            bytes: code_bytes,
                        };
                        let raw_s = RawTensor {
                            dtype: SpecDType::Ue4m3,
                            bytes: scale_bytes,
                        };
                        raw_env.insert(out_codes.clone(), raw_c.clone());
                        raw_env.insert(out_scales.clone(), raw_s.clone());
                        quantized_raw.insert(out_codes.clone(), raw_c);
                        quantized_raw.insert(out_scales.clone(), raw_s);
                        let code_mag = abs_vec(&code_f64);
                        let scale_mag = abs_vec(&scale_f64);
                        env.insert(
                            out_codes.clone(),
                            EvalTensor {
                                dims: inp.dims.clone(),
                                data: code_f64,
                                mag: code_mag,
                                from_legacy_reduce_1d: false,
                            },
                        );
                        env.insert(
                            out_scales.clone(),
                            EvalTensor {
                                dims: scale_dims,
                                data: scale_f64,
                                mag: scale_mag,
                                from_legacy_reduce_1d: false,
                            },
                        );
                        if let Some(ts_name) = out_tensor_scale {
                            let mut ts_dims = inp.dims.clone();
                            if let Some(last) = ts_dims.last_mut() {
                                *last = 1;
                            }
                            let ts_mag = abs_vec(&ts_f64);
                            env.insert(
                                ts_name.clone(),
                                EvalTensor {
                                    dims: ts_dims,
                                    data: ts_f64,
                                    mag: ts_mag,
                                    from_legacy_reduce_1d: false,
                                },
                            );
                        }
                    }
                }
            }
        }
    }

    let mut tensors = BTreeMap::new();
    for p in &spec.params {
        if let ParamSpec::Buffer {
            name,
            access: BufferAccess::Out | BufferAccess::InOut,
            ..
        } = p
            && let Some(val) = env.get(name)
        {
            if spec.numerics.require_finite
                && let Some((idx, v)) = val.data.iter().enumerate().find(|(_, v)| !v.is_finite())
            {
                return Err(EvalError {
                    message: format!(
                        "output `{name}`[{idx}] is non-finite ({v}) under require_finite policy"
                    ),
                });
            }
            tensors.insert(name.clone(), val.clone());
        }
    }

    Ok(EvalOutputs {
        tensors,
        quantized_raw,
        param_dtypes,
        param_storage_elems,
    })
}

/// Evaluates `OpSpec.math` in exact `f64` precision on concrete inputs, returning named output tensors.
pub fn eval_op_spec(
    spec: &OpSpec,
    inputs: &ConcreteInputs,
) -> Result<BTreeMap<String, Vec<f64>>, EvalError> {
    let out = eval_op_spec_internal(spec, inputs)?;
    Ok(out.tensors.into_iter().map(|(k, v)| (k, v.data)).collect())
}

/// Evaluates `OpSpec.math` in exact `f64` precision on concrete inputs, returning both exact
/// output values and cancellation-free term magnitudes (`|exact[i]| <= magnitude[i]` when finite).
pub fn eval_op_spec_with_magnitude(
    spec: &OpSpec,
    inputs: &ConcreteInputs,
) -> Result<BTreeMap<String, EvalOutputWithMagnitude>, EvalError> {
    let out = eval_op_spec_internal(spec, inputs)?;
    Ok(out
        .tensors
        .into_iter()
        .map(|(k, v)| {
            (
                k,
                EvalOutputWithMagnitude {
                    exact: v.data,
                    magnitude: v.mag,
                },
            )
        })
        .collect())
}

/// Evaluates `OpSpec.math` and encodes every `Out`/`InOut` buffer into its exact `SpecDType`
/// little-endian byte representation (including packed `e2m1x2`, `e4m3`, `ue4m3`, `ue8m0`,
/// `bf16`, `f16`, `f32`, `u32`, `i32`, `u16`, `u8`, `u64`).
pub fn eval_op_spec_encoded(
    spec: &OpSpec,
    inputs: &ConcreteInputs,
) -> Result<BTreeMap<String, Vec<u8>>, EvalError> {
    let out = eval_op_spec_internal(spec, inputs)?;
    let mut encoded = BTreeMap::new();
    for (name, tensor) in &out.tensors {
        let dtype = *out.param_dtypes.get(name).ok_or_else(|| EvalError {
            message: format!("missing dtype for output buffer `{name}`"),
        })?;
        let storage_elems = *out.param_storage_elems.get(name).ok_or_else(|| EvalError {
            message: format!("missing storage element count for output buffer `{name}`"),
        })?;
        if let Some(raw) = out.quantized_raw.get(name)
            && raw.dtype == dtype
            && raw.bytes.len() == storage_elems * (dtype.elem_bytes() as usize)
        {
            encoded.insert(name.clone(), raw.bytes.clone());
        } else {
            let bytes = encode_buffer_f64(name, &tensor.data, dtype, storage_elems)?;
            encoded.insert(name.clone(), bytes);
        }
    }
    Ok(encoded)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::{
        DimBound, ErrorTolerance, NumericsMode, NumericsPolicy, OutputPort, SpecDType,
        ToleranceScale, ValueRange,
    };
    use std::path::PathBuf;

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| f32_to_bf16_rn(v).to_le_bytes())
            .collect()
    }

    fn u32_bytes(vals: &[u32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn i32_bytes(vals: &[i32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn buf_param(name: &str, dtype: SpecDType, shape: &[&str], access: BufferAccess) -> ParamSpec {
        ParamSpec::Buffer {
            name: name.to_string(),
            dtype,
            shape: shape.iter().map(|s| (*s).to_string()).collect(),
            access,
            null_slot_protected: false,
            elem_invariant: None,
            value_range: None,
            tolerance: None,
        }
    }

    fn default_numerics() -> NumericsPolicy {
        NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        }
    }

    #[test]
    fn shape_dim_expr_parse_validate_and_eval() {
        let mut dims = BTreeMap::new();
        dims.insert(
            "M".into(),
            DimBound {
                min: Some(1),
                max: None,
                eq: None,
                multiple_of: None,
            },
        );
        dims.insert(
            "K".into(),
            DimBound {
                min: Some(32),
                max: None,
                eq: None,
                multiple_of: Some(32),
            },
        );
        dims.insert(
            "Q".into(),
            DimBound {
                eq: Some(128),
                ..Default::default()
            },
        );
        dims.insert(
            "KV".into(),
            DimBound {
                eq: Some(32),
                ..Default::default()
            },
        );

        let e_qkv = ShapeDimExpr::parse("Q + 2 * KV").expect("parse Q + 2 * KV");
        assert_eq!(
            e_qkv,
            ShapeDimExpr::Add(vec![
                ShapeDimExpr::Sym("Q".into()),
                ShapeDimExpr::Mul(
                    Box::new(ShapeDimExpr::Const(2)),
                    Box::new(ShapeDimExpr::Sym("KV".into())),
                ),
            ])
        );
        e_qkv.validate(&dims, false).expect("valid Q + 2 * KV");

        let e_cdiv = ShapeDimExpr::parse("cdiv(K + 15, 16)").expect("parse cdiv(K + 15, 16)");
        assert_eq!(
            e_cdiv,
            ShapeDimExpr::CeilDiv(
                Box::new(ShapeDimExpr::Add(vec![
                    ShapeDimExpr::Sym("K".into()),
                    ShapeDimExpr::Const(15),
                ])),
                16,
            )
        );
        e_cdiv.validate(&dims, false).expect("valid cdiv");

        let e_div = ShapeDimExpr::parse("K / 16").expect("parse K / 16");
        assert_eq!(
            e_div,
            ShapeDimExpr::DivConst {
                sym: "K".into(),
                divisor: 16
            }
        );
        e_div
            .validate(&dims, false)
            .expect("K multiple_of 32 is divisible by 16");

        // DivConst rejected when neither eq nor multiple_of is divisible by divisor.
        let bad_div = ShapeDimExpr::parse("K / 64").expect("parse K / 64");
        assert!(bad_div.validate(&dims, false).is_err());
        let bad_m_div = ShapeDimExpr::parse("M / 2").expect("parse M / 2");
        assert!(bad_m_div.validate(&dims, false).is_err());

        // Zero handling via allow_zero.
        let z = ShapeDimExpr::parse("0").expect("parse 0");
        assert!(z.validate(&dims, false).is_err());
        assert!(z.validate(&dims, true).is_ok());

        let mut syms = BTreeSet::new();
        e_qkv.referenced_syms(&mut syms);
        assert_eq!(
            syms.into_iter().collect::<Vec<_>>(),
            vec!["KV".to_string(), "Q".to_string()]
        );

        let mut concrete = BTreeMap::new();
        concrete.insert("M".into(), 130);
        concrete.insert("K".into(), 64);
        concrete.insert("Q".into(), 128);
        concrete.insert("KV".into(), 32);
        assert_eq!(e_qkv.eval(&concrete).expect("eval qkv"), 192);
        assert_eq!(e_cdiv.eval(&concrete).expect("eval cdiv"), 5);
        assert_eq!(e_div.eval(&concrete).expect("eval div"), 4);
        assert_eq!(
            ShapeDimExpr::parse("cdiv(M, 128)")
                .expect("parse cdiv(M, 128)")
                .eval(&concrete)
                .expect("eval cdiv(M, 128)"),
            2
        );
    }

    #[test]
    fn all_corpus_specs_validate_and_roundtrip() {
        let corpus_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("corpus");
        let mut spec_paths = Vec::new();
        for sub in ["flagship", "adversarial"] {
            let dir = corpus_root.join(sub);
            for entry in std::fs::read_dir(&dir).expect("read corpus subdir") {
                let path = entry.expect("dir entry").path().join("spec.json");
                if path.is_file() {
                    spec_paths.push(path);
                }
            }
        }
        spec_paths.sort();
        assert_eq!(
            spec_paths.len(),
            46,
            "expected all 46 corpus spec.json files (8 flagship + 38 adversarial)"
        );

        for path in &spec_paths {
            let raw = std::fs::read_to_string(path).expect("read spec.json");
            let spec = OpSpec::from_json_str(&raw)
                .unwrap_or_else(|e| panic!("failed to validate {}: {e}", path.display()));
            let serialized = serde_json::to_string_pretty(&spec).expect("serialize OpSpec");
            let reparsed = OpSpec::from_json_str(&serialized)
                .unwrap_or_else(|e| panic!("failed to round-trip {}: {e}", path.display()));
            assert_eq!(spec, reparsed, "round-trip mismatch for {}", path.display());
        }
    }

    #[test]
    fn legacy_residual_rmsnorm_broadcasts_rows_along_axis0_even_when_rows_eq_cols() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("corpus")
            .join("flagship")
            .join("residual_rmsnorm_bf16")
            .join("spec.json");
        let raw = std::fs::read_to_string(path).expect("read residual_rmsnorm_bf16 spec");
        let spec = OpSpec::from_json_str(&raw).expect("validate residual_rmsnorm_bf16");

        // Deliberately pick rows == 32 == cols to verify legacy Reduce 1D broadcasts along axis 0
        // (`[rows, 1]`), NOT axis 1 (`[1, 32]`), while `w` (`[32]`) broadcasts along axis 1.
        let rows = 32usize;
        let cols = 32usize;
        let mut x = vec![0.0f32; rows * cols];
        let r = vec![0.0f32; rows * cols];
        for row in 0..rows {
            let val = (row as f32) + 1.0;
            for col in 0..cols {
                x[row * cols + col] = val;
            }
        }
        let w: Vec<f32> = (0..cols).map(|c| (c as f32 + 1.0) * 0.25).collect();

        let mut dims = BTreeMap::new();
        dims.insert("rows".into(), rows);
        let mut raw_buffers = BTreeMap::new();
        raw_buffers.insert("x".into(), bf16_bytes(&x));
        raw_buffers.insert("r".into(), bf16_bytes(&r));
        raw_buffers.insert("w".into(), bf16_bytes(&w));

        let out = eval_op_spec(
            &spec,
            &ConcreteInputs {
                dims,
                raw_buffers,
                ..Default::default()
            },
        )
        .expect("eval residual_rmsnorm_bf16");

        let y = &out["y"];
        assert_eq!(y.len(), rows * cols);
        // Since x[row, :] is constant `(row + 1)`, h / rms(h) == 1.0 (modulo tiny eps=1e-6),
        // so y[row, col] ≈ w[col] for every row!
        for row in 0..rows {
            for col in 0..cols {
                let expected = f64::from(bf16_to_f32(f32_to_bf16_rn(w[col])));
                assert!(
                    (y[row * cols + col] - expected).abs() < 1e-2,
                    "mismatch at ({row}, {col}): got {}, expected {expected}",
                    y[row * cols + col]
                );
            }
        }
    }

    #[test]
    fn erf_and_gelu_precision_within_1e_15() {
        let refs: [(f64, f64); 10] = [
            (0.0, 0.0),
            (0.5, 0.5204998778130465),
            (1.0, 0.8427007929497149),
            (2.0, 0.9953222650189527),
            (3.0, 0.9999779095030014),
            (3.5, 0.9999992569016276),
            (3.6, 0.999999644137007),
            (4.0, 0.9999999845827421),
            (5.0, 0.9999999999984626),
            (-1.0, -0.8427007929497149),
        ];
        for (x, expected) in refs {
            let got = erf_f64(x);
            assert!(
                (got - expected).abs() < 1e-15,
                "erf({x}): got {got:.17}, expected {expected:.17}"
            );
        }
    }

    #[test]
    fn rope_composition_slice_pointwise_concat_validates_and_evaluates() {
        let mut dims = BTreeMap::new();
        dims.insert(
            "T".into(),
            DimBound {
                min: Some(1),
                max: None,
                eq: None,
                multiple_of: None,
            },
        );
        dims.insert(
            "H".into(),
            DimBound {
                min: Some(1),
                max: None,
                eq: None,
                multiple_of: None,
            },
        );
        dims.insert(
            "D".into(),
            DimBound {
                min: Some(2),
                max: None,
                eq: None,
                multiple_of: Some(2),
            },
        );

        let spec = OpSpec {
            op_name: "rotary_embedding".into(),
            dims,
            params: vec![
                buf_param("x", SpecDType::F32, &["T", "H", "D"], BufferAccess::In),
                buf_param(
                    "cos",
                    SpecDType::F32,
                    &["T", "1", "D / 2"],
                    BufferAccess::In,
                ),
                buf_param(
                    "sin",
                    SpecDType::F32,
                    &["T", "1", "D / 2"],
                    BufferAccess::In,
                ),
                buf_param("y", SpecDType::F32, &["T", "H", "D"], BufferAccess::Out),
            ],
            numerics: default_numerics(),
            math: vec![
                TensorNode::Slice {
                    out: "x0".into(),
                    input: "x".into(),
                    axis: -1,
                    start: "0".into(),
                    end: "D / 2".into(),
                },
                TensorNode::Slice {
                    out: "x1".into(),
                    input: "x".into(),
                    axis: -1,
                    start: "D / 2".into(),
                    end: "D".into(),
                },
                TensorNode::Pointwise {
                    out: "x0_cos".into(),
                    func: PointwiseOp::Mul,
                    inputs: vec!["x0".into(), "cos".into()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "x1_sin".into(),
                    func: PointwiseOp::Mul,
                    inputs: vec!["x1".into(), "sin".into()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "y0".into(),
                    func: PointwiseOp::Sub,
                    inputs: vec!["x0_cos".into(), "x1_sin".into()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "x0_sin".into(),
                    func: PointwiseOp::Mul,
                    inputs: vec!["x0".into(), "sin".into()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "x1_cos".into(),
                    func: PointwiseOp::Mul,
                    inputs: vec!["x1".into(), "cos".into()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "y1".into(),
                    func: PointwiseOp::Add,
                    inputs: vec!["x0_sin".into(), "x1_cos".into()],
                    const_f64: None,
                },
                TensorNode::Concat {
                    out: "y".into(),
                    inputs: vec!["y0".into(), "y1".into()],
                    axis: -1,
                },
            ],
        };
        spec.validate().expect("RoPE OpSpec must validate");

        // T=2, H=2, D=4
        let t = 2usize;
        let h = 2usize;
        let d = 4usize;
        let x_vals: Vec<f32> = (0..(t * h * d)).map(|i| (i as f32) + 1.0).collect();
        let angles: Vec<f32> = vec![0.0, 0.5, 1.0, 1.5]; // [T, 1, D/2]
        let cos_vals: Vec<f32> = angles.iter().map(|a| a.cos()).collect();
        let sin_vals: Vec<f32> = angles.iter().map(|a| a.sin()).collect();

        let mut in_dims = BTreeMap::new();
        in_dims.insert("T".into(), t);
        in_dims.insert("H".into(), h);
        in_dims.insert("D".into(), d);
        let mut raw_buffers = BTreeMap::new();
        raw_buffers.insert("x".into(), f32_bytes(&x_vals));
        raw_buffers.insert("cos".into(), f32_bytes(&cos_vals));
        raw_buffers.insert("sin".into(), f32_bytes(&sin_vals));

        let out = eval_op_spec(
            &spec,
            &ConcreteInputs {
                dims: in_dims,
                raw_buffers,
                ..Default::default()
            },
        )
        .expect("eval RoPE");
        let y = &out["y"];
        assert_eq!(y.len(), t * h * d);
        for ti in 0..t {
            for hi in 0..h {
                for di in 0..(d / 2) {
                    let x0 = f64::from(x_vals[(ti * h + hi) * d + di]);
                    let x1 = f64::from(x_vals[(ti * h + hi) * d + (d / 2) + di]);
                    let c = f64::from(cos_vals[ti * (d / 2) + di]);
                    let s = f64::from(sin_vals[ti * (d / 2) + di]);
                    let got0 = y[(ti * h + hi) * d + di];
                    let got1 = y[(ti * h + hi) * d + (d / 2) + di];
                    assert!((got0 - (x0 * c - x1 * s)).abs() < 1e-6);
                    assert!((got1 - (x0 * s + x1 * c)).abs() < 1e-6);
                }
            }
        }
    }

    #[test]
    fn moe_biased_selection_unbiased_weight_topk_indexed_contract_scatter_reduce() {
        let mut dims = BTreeMap::new();
        dims.insert(
            "T".into(),
            DimBound {
                min: Some(1),
                ..Default::default()
            },
        );
        dims.insert(
            "E".into(),
            DimBound {
                min: Some(2),
                ..Default::default()
            },
        );
        dims.insert(
            "K".into(),
            DimBound {
                min: Some(1),
                ..Default::default()
            },
        );
        dims.insert(
            "H".into(),
            DimBound {
                min: Some(1),
                ..Default::default()
            },
        );
        dims.insert(
            "N".into(),
            DimBound {
                min: Some(1),
                ..Default::default()
            },
        );

        let spec = OpSpec {
            op_name: "moe_routed_mlp".into(),
            dims,
            params: vec![
                buf_param("x", SpecDType::F32, &["T", "H"], BufferAccess::In),
                buf_param("logits", SpecDType::F32, &["T", "E"], BufferAccess::In),
                buf_param("router_bias", SpecDType::F32, &["E"], BufferAccess::In),
                buf_param(
                    "w_experts",
                    SpecDType::F32,
                    &["E", "N", "H"],
                    BufferAccess::In,
                ),
                buf_param("tok_idx", SpecDType::U32, &["T", "K"], BufferAccess::In),
                buf_param("zeros", SpecDType::F32, &["T", "N"], BufferAccess::In),
                buf_param("y_reduce", SpecDType::F32, &["T", "N"], BufferAccess::Out),
                buf_param("y_scatter", SpecDType::F32, &["T", "N"], BufferAccess::Out),
                buf_param(
                    "top_indices",
                    SpecDType::U32,
                    &["T", "K"],
                    BufferAccess::Out,
                ),
            ],
            numerics: default_numerics(),
            math: vec![
                // Unbiased probabilities via sigmoid.
                TensorNode::Pointwise {
                    out: "probs".into(),
                    func: PointwiseOp::Sigmoid,
                    inputs: vec!["logits".into()],
                    const_f64: None,
                },
                // Biased scores for expert selection.
                TensorNode::Pointwise {
                    out: "biased".into(),
                    func: PointwiseOp::Add,
                    inputs: vec!["probs".into(), "router_bias".into()],
                    const_f64: None,
                },
                TensorNode::TopK {
                    out_values: None,
                    out_indices: Some("top_indices".into()),
                    input: "biased".into(),
                    k: "K".into(),
                    axis: -1,
                    largest: true,
                },
                // Gather unbiased weights from `probs` using `top_indices`.
                TensorNode::Gather {
                    out: "raw_w".into(),
                    table: "probs".into(),
                    indices: "top_indices".into(),
                    axis: Some(1),
                    batch_dims: 1,
                },
                TensorNode::Reduce {
                    out: "w_sum".into(),
                    input: "raw_w".into(),
                    kind: ReduceKind::Sum,
                    eps: None,
                    axis: Some(-1),
                    keepdims: true,
                },
                TensorNode::Pointwise {
                    out: "norm_w".into(),
                    func: PointwiseOp::Div,
                    inputs: vec!["raw_w".into(), "w_sum".into()],
                    const_f64: None,
                },
                // Indexed Contraction: [T, K, N] from x[tok_idx[t, k], :] @ w_experts[top_indices[t, k], :, :]^T
                TensorNode::Contract {
                    out: "expert_out".into(),
                    lhs: "x".into(),
                    rhs: "w_experts".into(),
                    transpose_rhs: true,
                    lhs_index: Some("tok_idx".into()),
                    rhs_index: Some("top_indices".into()),
                },
                TensorNode::Reshape {
                    out: "norm_w_3d".into(),
                    input: "norm_w".into(),
                    shape: vec!["T".into(), "K".into(), "1".into()],
                },
                TensorNode::Pointwise {
                    out: "weighted".into(),
                    func: PointwiseOp::Mul,
                    inputs: vec!["expert_out".into(), "norm_w_3d".into()],
                    const_f64: None,
                },
                // Route 1: Reduce over top-K axis.
                TensorNode::Reduce {
                    out: "y_reduce".into(),
                    input: "weighted".into(),
                    kind: ReduceKind::Sum,
                    eps: None,
                    axis: Some(1),
                    keepdims: false,
                },
                // Route 2: Scatter-Add back into token slots.
                TensorNode::Scatter {
                    out: "y_scatter".into(),
                    base: "zeros".into(),
                    indices: "tok_idx".into(),
                    values: "weighted".into(),
                    axis: 0,
                    batch_dims: 0,
                    mode: ScatterMode::Add,
                    null_index: None,
                },
            ],
        };
        spec.validate().expect("MoE OpSpec must validate");

        // Verify TopK output_ports helper.
        assert_eq!(
            spec.math[2].output_ports(),
            vec![("top_indices", OutputPort::Indices)]
        );

        // T=2, E=4, K=2, H=2, N=2
        // Token 0: logits=[0,0,0,0] (all probs=0.5), bias=[0.0, 0.2, 0.2, -0.1] -> tie between E=1 & E=2;
        //          lowest-index tie-breaking selects [1, 2]!
        // Token 1: logits=[1, 0, -1, 2], bias=[0, 5, 0, 0] -> selects [1, 3] (biased!),
        //          but weights come from unbiased sigmoid([0, 2])!
        let mut in_dims = BTreeMap::new();
        in_dims.insert("T".into(), 2);
        in_dims.insert("E".into(), 4);
        in_dims.insert("K".into(), 2);
        in_dims.insert("H".into(), 2);
        in_dims.insert("N".into(), 2);

        let x = [1.0f32, 2.0, 3.0, 4.0];
        let logits = [0.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 2.0];
        let bias = [0.0f32, 0.2, 0.2, -0.1];
        // E=4, N=2, H=2: expert e scales x by (e + 1) on col 0 and -(e + 1) on col 1.
        let mut w_exp = Vec::new();
        for e in 0..4 {
            let s = (e + 1) as f32;
            w_exp.extend_from_slice(&[s, 0.0, 0.0, -s]);
        }
        let tok_idx = [0u32, 0, 1, 1];
        let zeros = [0.0f32; 4];

        let mut raw_buffers = BTreeMap::new();
        raw_buffers.insert("x".into(), f32_bytes(&x));
        raw_buffers.insert("logits".into(), f32_bytes(&logits));
        raw_buffers.insert("router_bias".into(), f32_bytes(&bias));
        raw_buffers.insert("w_experts".into(), f32_bytes(&w_exp));
        raw_buffers.insert("tok_idx".into(), u32_bytes(&tok_idx));
        raw_buffers.insert("zeros".into(), f32_bytes(&zeros));

        let out = eval_op_spec(
            &spec,
            &ConcreteInputs {
                dims: in_dims,
                raw_buffers,
                ..Default::default()
            },
        )
        .expect("eval MoE");

        // Token 0 selects experts [1, 2] (tie broken by lowest index); Token 1:
        // sigmoid([1, 0, -1, 2]) ≈ [0.731, 0.5, 0.269, 0.881], + bias [0, 0.2, 0.2, -0.1]
        // = [0.731, 0.7, 0.469, 0.781] -> selects [3, 0]!
        assert_eq!(out["top_indices"], vec![1.0, 2.0, 3.0, 0.0]);
        // Reduce and Scatter-Add routes must match identically!
        for (&r_val, &s_val) in out["y_reduce"].iter().zip(out["y_scatter"].iter()) {
            assert!((r_val - s_val).abs() < 1e-12);
        }
        // Token 0: experts 1 (scale 2) and 2 (scale 3) with equal unbiased weight 0.5 each -> avg scale 2.5
        assert!((out["y_reduce"][0] - 2.5).abs() < 1e-12);
        assert!((out["y_reduce"][1] - (-5.0)).abs() < 1e-12);

        // Token 1: experts 3 (scale 4) and 0 (scale 1) weighted by unbiased sigmoid(2) and sigmoid(1).
        let p3 = 1.0 / (1.0 + (-2.0f64).exp());
        let p0 = 1.0 / (1.0 + (-1.0f64).exp());
        let w3 = p3 / (p3 + p0);
        let w0 = p0 / (p3 + p0);
        let expected_t1_0 = w3 * (4.0 * 3.0) + w0 * 3.0;
        let expected_t1_1 = w3 * (-4.0 * 4.0) + w0 * (-4.0);
        assert!((out["y_reduce"][2] - expected_t1_0).abs() < 1e-12);
        assert!((out["y_reduce"][3] - expected_t1_1).abs() < 1e-12);
    }

    #[test]
    fn paged_kv_scatter_and_3d_gqa_paged_attention_with_lse_softcap_and_sinks() {
        let mut dims = BTreeMap::new();
        dims.insert(
            "B".into(),
            DimBound {
                eq: Some(2),
                ..Default::default()
            },
        );
        dims.insert(
            "H_q".into(),
            DimBound {
                eq: Some(4),
                ..Default::default()
            },
        );
        dims.insert(
            "H_kv".into(),
            DimBound {
                eq: Some(2),
                ..Default::default()
            },
        );
        dims.insert(
            "D".into(),
            DimBound {
                eq: Some(2),
                ..Default::default()
            },
        );
        dims.insert(
            "num_pages".into(),
            DimBound {
                eq: Some(4),
                ..Default::default()
            },
        );
        dims.insert(
            "page_size".into(),
            DimBound {
                eq: Some(2),
                ..Default::default()
            },
        );
        dims.insert(
            "max_pages".into(),
            DimBound {
                eq: Some(2),
                ..Default::default()
            },
        );

        let spec = OpSpec {
            op_name: "paged_kv_update_and_gqa_decode".into(),
            dims,
            params: vec![
                buf_param("q", SpecDType::F32, &["B", "H_q", "D"], BufferAccess::In),
                buf_param(
                    "new_k",
                    SpecDType::F32,
                    &["B", "H_kv", "D"],
                    BufferAccess::In,
                ),
                buf_param(
                    "new_v",
                    SpecDType::F32,
                    &["B", "H_kv", "D"],
                    BufferAccess::In,
                ),
                buf_param("write_slots", SpecDType::I32, &["B"], BufferAccess::In),
                buf_param(
                    "k_cache",
                    SpecDType::F32,
                    &["num_pages", "page_size", "H_kv", "D"],
                    BufferAccess::InOut,
                ),
                buf_param(
                    "v_cache",
                    SpecDType::F32,
                    &["num_pages", "page_size", "H_kv", "D"],
                    BufferAccess::InOut,
                ),
                buf_param(
                    "page_table",
                    SpecDType::U32,
                    &["B", "max_pages"],
                    BufferAccess::In,
                ),
                buf_param("kv_lens", SpecDType::U32, &["B"], BufferAccess::In),
                buf_param("sinks", SpecDType::F32, &["H_q"], BufferAccess::In),
                buf_param("out", SpecDType::F32, &["B", "H_q", "D"], BufferAccess::Out),
                buf_param("lse", SpecDType::F32, &["B", "H_q"], BufferAccess::Out),
            ],
            numerics: default_numerics(),
            math: vec![
                TensorNode::Reshape {
                    out: "k_flat".into(),
                    input: "k_cache".into(),
                    shape: vec!["num_pages * page_size".into(), "H_kv".into(), "D".into()],
                },
                TensorNode::Reshape {
                    out: "v_flat".into(),
                    input: "v_cache".into(),
                    shape: vec!["num_pages * page_size".into(), "H_kv".into(), "D".into()],
                },
                TensorNode::Scatter {
                    out: "k_updated_flat".into(),
                    base: "k_flat".into(),
                    indices: "write_slots".into(),
                    values: "new_k".into(),
                    axis: 0,
                    batch_dims: 0,
                    mode: ScatterMode::Write,
                    null_index: Some(-1),
                },
                TensorNode::Scatter {
                    out: "v_updated_flat".into(),
                    base: "v_flat".into(),
                    indices: "write_slots".into(),
                    values: "new_v".into(),
                    axis: 0,
                    batch_dims: 0,
                    mode: ScatterMode::Write,
                    null_index: Some(-1),
                },
                TensorNode::Reshape {
                    out: "k_cache".into(),
                    input: "k_updated_flat".into(),
                    shape: vec![
                        "num_pages".into(),
                        "page_size".into(),
                        "H_kv".into(),
                        "D".into(),
                    ],
                },
                TensorNode::Reshape {
                    out: "v_cache".into(),
                    input: "v_updated_flat".into(),
                    shape: vec![
                        "num_pages".into(),
                        "page_size".into(),
                        "H_kv".into(),
                        "D".into(),
                    ],
                },
                TensorNode::Attention {
                    out: "out".into(),
                    q: "q".into(),
                    k: "k_cache".into(),
                    v: "v_cache".into(),
                    scale: 0.5,
                    causal: true,
                    swa_window: None,
                    varlen_cu_seqlens: None,
                    out_lse: Some("lse".into()),
                    page_table: Some("page_table".into()),
                    kv_lens: Some("kv_lens".into()),
                    score_softcap: Some(10.0),
                    score_bias: None,
                    sinks: Some("sinks".into()),
                },
            ],
        };
        spec.validate()
            .expect("paged KV + GQA Attention must validate");

        let mut in_dims = BTreeMap::new();
        in_dims.insert("B".into(), 2);
        in_dims.insert("H_q".into(), 4);
        in_dims.insert("H_kv".into(), 2);
        in_dims.insert("D".into(), 2);
        in_dims.insert("num_pages".into(), 4);
        in_dims.insert("page_size".into(), 2);
        in_dims.insert("max_pages".into(), 2);

        // Pre-populate KV cache: 4 pages * 2 slots * 2 kv_heads * 2 D = 32 floats.
        let mut k_cache = vec![0.0f32; 32];
        let mut v_cache = vec![0.0f32; 32];
        // Put existing token at physical page 2, offset 0 (slot 4) for seq 0.
        // Slot 4, h_kv=0: k=[1, 0], v=[10, 20]; h_kv=1: k=[0, 1], v=[30, 40].
        k_cache[4 * 4..4 * 4 + 4].copy_from_slice(&[1.0, 0.0, 0.0, 1.0]);
        v_cache[4 * 4..4 * 4 + 4].copy_from_slice(&[10.0, 20.0, 30.0, 40.0]);
        // Put existing token at physical page 1, offset 0 (slot 2) for seq 1.
        k_cache[2 * 4..2 * 4 + 4].copy_from_slice(&[2.0, 0.0, 0.0, 2.0]);
        v_cache[2 * 4..2 * 4 + 4].copy_from_slice(&[5.0, 6.0, 7.0, 8.0]);

        // Seq 0 writes new token to slot 5 (page 2, off 1); seq 1 has null_index = -1 (suppressed!).
        let write_slots = [5i32, -1];
        let new_k = [
            // seq 0: h_kv=0 [0, 1], h_kv=1 [1, 0]
            0.0f32, 1.0, 1.0, 0.0, // seq 1 (suppressed)
            99.0, 99.0, 99.0, 99.0,
        ];
        let new_v = [100.0f32, 200.0, 300.0, 400.0, 99.0, 99.0, 99.0, 99.0];

        // Page table: seq 0 -> [page 2, page 0]; seq 1 -> [page 1, page 3].
        let page_table = [2u32, 0, 1, 3];
        // kv_lens: seq 0 has 2 tokens (page 2 slots 0 & 1); seq 1 has 1 token (page 1 slot 0).
        let kv_lens = [2u32, 1];
        // Query: all [2.0, 0.0] for simplicity across B=2, H_q=4, D=2.
        let q = [2.0f32, 0.0].repeat(8);
        // Sinks per query head: [0.0, 1.0, -1.0, 0.5].
        let sinks = [0.0f32, 1.0, -1.0, 0.5];

        let mut raw_buffers = BTreeMap::new();
        raw_buffers.insert("q".into(), f32_bytes(&q));
        raw_buffers.insert("new_k".into(), f32_bytes(&new_k));
        raw_buffers.insert("new_v".into(), f32_bytes(&new_v));
        raw_buffers.insert("write_slots".into(), i32_bytes(&write_slots));
        raw_buffers.insert("k_cache".into(), f32_bytes(&k_cache));
        raw_buffers.insert("v_cache".into(), f32_bytes(&v_cache));
        raw_buffers.insert("page_table".into(), u32_bytes(&page_table));
        raw_buffers.insert("kv_lens".into(), u32_bytes(&kv_lens));
        raw_buffers.insert("sinks".into(), f32_bytes(&sinks));

        let out = eval_op_spec(
            &spec,
            &ConcreteInputs {
                dims: in_dims,
                raw_buffers,
                ..Default::default()
            },
        )
        .expect("eval paged KV + GQA attention");

        // Verify Scatter updated slot 5 and left other slots untouched.
        assert_eq!(&out["k_cache"][5 * 4..5 * 4 + 4], &[0.0, 1.0, 1.0, 0.0]);
        assert_eq!(
            &out["v_cache"][5 * 4..5 * 4 + 4],
            &[100.0, 200.0, 300.0, 400.0]
        );
        assert_eq!(&out["k_cache"][0..4], &[0.0, 0.0, 0.0, 0.0]);

        // Verify Seq 0, h_q = 0 (maps to h_kv = 0, sink = 0.0):
        // k_pos=0: dot([2,0],[1,0])*0.5 = 1.0 -> softcap = 10*tanh(0.1)
        // k_pos=1: dot([2,0],[0,1])*0.5 = 0.0 -> softcap = 0.0
        let s0 = 10.0 * (1.0f64 / 10.0).tanh();
        let s1 = 0.0f64;
        let sink0 = 0.0f64;
        let denom = s0.exp() + s1.exp() + sink0.exp();
        let expected_lse = denom.ln();
        let expected_o0 = (s0.exp() / denom) * 10.0 + (s1.exp() / denom) * 100.0;
        let expected_o1 = (s0.exp() / denom) * 20.0 + (s1.exp() / denom) * 200.0;
        assert!((out["lse"][0] - expected_lse).abs() < 1e-12);
        assert!((out["out"][0] - expected_o0).abs() < 1e-12);
        assert!((out["out"][1] - expected_o1).abs() < 1e-12);

        // Verify Seq 0, h_q = 1 (also maps to h_kv = 0 due to GQA group=2, but sink = 1.0!):
        let denom1 = s0.exp() + s1.exp() + 1.0f64.exp();
        assert!((out["lse"][1] - denom1.ln()).abs() < 1e-12);

        // Verify Seq 1, h_q = 2 (maps to h_kv = 1, kv_len = 1 -> only k_pos=0: k=[0,2], v=[7,8], dot=0):
        let denom_s1_h2 = 0.0f64.exp() + (-1.0f64).exp();
        assert!((out["lse"][4 + 2] - denom_s1_h2.ln()).abs() < 1e-12);
        assert!((out["out"][(4 + 2) * 2] - (1.0 / denom_s1_h2) * 7.0).abs() < 1e-12);
    }

    #[test]
    fn quantize_dequant_roundtrip_and_encoded_bytes_mxfp8_and_nvfp4() {
        // 1. MXFP8 Quantize -> Dequant round-trip + eval_op_spec_encoded.
        let mut mx_dims = BTreeMap::new();
        mx_dims.insert(
            "M".into(),
            DimBound {
                min: Some(1),
                ..Default::default()
            },
        );
        mx_dims.insert(
            "K".into(),
            DimBound {
                min: Some(32),
                multiple_of: Some(32),
                ..Default::default()
            },
        );
        let mx_spec = OpSpec {
            op_name: "mxfp8_roundtrip".into(),
            dims: mx_dims,
            params: vec![
                buf_param("x", SpecDType::F32, &["M", "K"], BufferAccess::In),
                buf_param("codes", SpecDType::E4m3, &["M", "K"], BufferAccess::Out),
                buf_param(
                    "scales",
                    SpecDType::Ue8m0,
                    &["M", "K / 32"],
                    BufferAccess::Out,
                ),
                buf_param("x_dq", SpecDType::F32, &["M", "K"], BufferAccess::Out),
            ],
            numerics: default_numerics(),
            math: vec![
                TensorNode::Quantize {
                    out_codes: "codes".into(),
                    out_scales: "scales".into(),
                    out_tensor_scale: None,
                    input: "x".into(),
                    format: BlockQuantFormat::Mxfp8Ue8m0B32,
                },
                TensorNode::Dequant {
                    out: "x_dq".into(),
                    codes: "codes".into(),
                    scales: "scales".into(),
                    format: BlockQuantFormat::Mxfp8Ue8m0B32,
                    tensor_scale: None,
                },
            ],
        };
        mx_spec.validate().expect("mxfp8 roundtrip must validate");

        let mut x_mx = vec![0.0f32; 2 * 64];
        for (i, slot) in x_mx.iter_mut().enumerate().take(64) {
            *slot = ((i as f32) - 31.5) * 0.5;
        }
        // Row 1 block 0 all zeros; Row 1 block 1 large scale (~1000.0).
        for i in 32..64 {
            x_mx[64 + i] = ((i as f32) - 48.0) * 64.0;
        }

        let mut in_dims = BTreeMap::new();
        in_dims.insert("M".into(), 2);
        in_dims.insert("K".into(), 64);
        let mut raw_buffers = BTreeMap::new();
        raw_buffers.insert("x".into(), f32_bytes(&x_mx));
        let mx_inp = ConcreteInputs {
            dims: in_dims,
            raw_buffers,
            ..Default::default()
        };
        let mx_out = eval_op_spec(&mx_spec, &mx_inp).expect("eval mxfp8 roundtrip");
        let mx_enc = eval_op_spec_encoded(&mx_spec, &mx_inp).expect("encode mxfp8 roundtrip");
        assert_eq!(mx_enc["codes"].len(), 2 * 64);
        assert_eq!(mx_enc["scales"].len(), 2 * 2);
        assert_eq!(mx_enc["x_dq"].len(), 2 * 64 * 4);
        for (i, (&orig, &dq)) in x_mx.iter().zip(mx_out["x_dq"].iter()).enumerate() {
            let tol = (f64::from(orig.abs()) * 0.08).max(1e-6);
            assert!(
                (dq - f64::from(orig)).abs() <= tol,
                "mxfp8 roundtrip[{i}]: orig={orig}, dq={dq}"
            );
        }

        // 2. NVFP4 Quantize (with per-row out_tensor_scale) -> Dequant round-trip + packed e2m1x2 encoding.
        let mut nv_dims = BTreeMap::new();
        nv_dims.insert(
            "M".into(),
            DimBound {
                min: Some(1),
                ..Default::default()
            },
        );
        nv_dims.insert(
            "K".into(),
            DimBound {
                min: Some(16),
                multiple_of: Some(16),
                ..Default::default()
            },
        );
        let nv_spec = OpSpec {
            op_name: "nvfp4_roundtrip".into(),
            dims: nv_dims,
            params: vec![
                buf_param("x", SpecDType::F32, &["M", "K"], BufferAccess::In),
                buf_param(
                    "codes",
                    SpecDType::E2m1x2,
                    &["M", "K / 2"],
                    BufferAccess::Out,
                ),
                buf_param(
                    "scales",
                    SpecDType::Ue4m3,
                    &["M", "K / 16"],
                    BufferAccess::Out,
                ),
                buf_param("tscale", SpecDType::F32, &["M", "1"], BufferAccess::Out),
                buf_param("x_dq", SpecDType::F32, &["M", "K"], BufferAccess::Out),
            ],
            numerics: default_numerics(),
            math: vec![
                TensorNode::Quantize {
                    out_codes: "codes".into(),
                    out_scales: "scales".into(),
                    out_tensor_scale: Some("tscale".into()),
                    input: "x".into(),
                    format: BlockQuantFormat::Nvfp4Ue4m3B16,
                },
                TensorNode::Dequant {
                    out: "x_dq".into(),
                    codes: "codes".into(),
                    scales: "scales".into(),
                    format: BlockQuantFormat::Nvfp4Ue4m3B16,
                    tensor_scale: Some("tscale".into()),
                },
            ],
        };
        nv_spec.validate().expect("nvfp4 roundtrip must validate");

        // Exact e2m1 representable multiples on row 0, all zeros on row 1.
        let mut x_nv = vec![0.0f32; 2 * 32];
        let pat = [
            0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
            0.0,
        ];
        x_nv[0..16].copy_from_slice(&pat);
        for i in 0..16 {
            x_nv[16 + i] = pat[i] * 8.0;
        }
        let mut nv_in_dims = BTreeMap::new();
        nv_in_dims.insert("M".into(), 2);
        nv_in_dims.insert("K".into(), 32);
        let mut nv_raw = BTreeMap::new();
        nv_raw.insert("x".into(), f32_bytes(&x_nv));
        let nv_inp = ConcreteInputs {
            dims: nv_in_dims,
            raw_buffers: nv_raw,
            ..Default::default()
        };
        let nv_out = eval_op_spec(&nv_spec, &nv_inp).expect("eval nvfp4 roundtrip");
        let nv_enc = eval_op_spec_encoded(&nv_spec, &nv_inp).expect("encode nvfp4 roundtrip");
        assert_eq!(nv_enc["codes"].len(), 2 * 16);
        assert_eq!(nv_enc["scales"].len(), 2 * 2);
        assert_eq!(nv_enc["tscale"].len(), 2 * 4);
        // Row 1 (all zeros) must have tscale == 1.0 and dequant == 0.0.
        assert_eq!(nv_out["tscale"][1], 1.0);
        assert!(nv_out["x_dq"][32..64].iter().all(|&v| v == 0.0));
        // Row 0 values must reconstruct closely within NVFP4 quantization tolerance.
        for (i, (&orig, &dq)) in x_nv[0..32]
            .iter()
            .zip(nv_out["x_dq"][0..32].iter())
            .enumerate()
        {
            let tol = (f64::from(orig.abs()) * 0.2).max(0.5);
            assert!(
                (dq - f64::from(orig)).abs() <= tol,
                "nvfp4 roundtrip[{i}]: orig={orig}, dq={dq}"
            );
        }
        // Decoding packed `codes` from `eval_op_spec_encoded` must match `eval_op_spec["codes"]` bit-for-bit!
        let decoded_codes =
            decode_buffer_f64(&nv_enc["codes"], SpecDType::E2m1x2, 2 * 16).expect("decode e2m1x2");
        assert_eq!(decoded_codes, nv_out["codes"]);
    }

    #[test]
    fn causal_conv1d_suppresses_null_and_oob_slots_even_when_pos_positive() {
        let mut dims = BTreeMap::new();
        dims.insert(
            "tokens".into(),
            DimBound {
                eq: None,
                min: Some(1),
                max: Some(8),
                multiple_of: None,
            },
        );
        dims.insert(
            "slots".into(),
            DimBound {
                eq: None,
                min: Some(2),
                max: Some(8),
                multiple_of: None,
            },
        );
        let spec = OpSpec {
            op_name: "causal_conv1d_guard_test".into(),
            dims,
            params: vec![
                buf_param("x", SpecDType::F32, &["tokens", "2"], BufferAccess::In),
                buf_param("w", SpecDType::F32, &["2", "2"], BufferAccess::In),
                ParamSpec::Buffer {
                    name: "state".into(),
                    dtype: SpecDType::F32,
                    shape: vec!["slots".into(), "2".into()],
                    access: BufferAccess::InOut,
                    null_slot_protected: true,
                    elem_invariant: None,
                    value_range: None,
                    tolerance: None,
                },
                buf_param("slot_ids", SpecDType::U32, &["tokens"], BufferAccess::In),
                buf_param("positions", SpecDType::U32, &["tokens"], BufferAccess::In),
                buf_param("y", SpecDType::F32, &["tokens", "2"], BufferAccess::Out),
            ],
            math: vec![TensorNode::CausalConv1d {
                out: "y".into(),
                state_inout: "state".into(),
                input: "x".into(),
                weight: "w".into(),
                slot_ids: "slot_ids".into(),
                positions: "positions".into(),
                window: 2,
                null_slot_id: 0,
                scale: 1.0,
            }],
            numerics: default_numerics(),
        };

        let mut raw_buffers = BTreeMap::new();
        raw_buffers.insert("x".into(), f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
        raw_buffers.insert("w".into(), f32_bytes(&[10.0, 1.0, 20.0, 1.0]));
        raw_buffers.insert(
            "state".into(),
            f32_bytes(&[100.0, 200.0, 7.0, 8.0, 9.0, 10.0]),
        );
        raw_buffers.insert("slot_ids".into(), u32_bytes(&[0, 5, 2]));
        raw_buffers.insert("positions".into(), u32_bytes(&[2, 2, 1]));
        raw_buffers.insert("y".into(), vec![0u8; 3 * 2 * 4]);

        let mut in_dims = BTreeMap::new();
        in_dims.insert("tokens".into(), 3);
        in_dims.insert("slots".into(), 3);

        let out = eval_op_spec(
            &spec,
            &ConcreteInputs {
                dims: in_dims,
                raw_buffers,
                scalars_f64: BTreeMap::new(),
                scalars_u64: BTreeMap::new(),
            },
        )
        .expect("eval_op_spec must suppress OOB and null slots cleanly");

        let y = &out["y"];
        assert_eq!(
            y,
            &[1.0, 2.0, 3.0, 4.0, 5.0 + 10.0 * 9.0, 6.0 + 20.0 * 10.0]
        );
        let st = &out["state"];
        assert_eq!(st, &[100.0, 200.0, 7.0, 8.0, 5.0, 6.0]);
    }

    #[test]
    fn pointwise_new_ops_reduce_min_absmax_transpose_and_topk_tiebreak() {
        let mut dims = BTreeMap::new();
        dims.insert(
            "M".into(),
            DimBound {
                min: Some(1),
                ..Default::default()
            },
        );
        dims.insert(
            "N".into(),
            DimBound {
                min: Some(1),
                ..Default::default()
            },
        );
        let spec = OpSpec {
            op_name: "ops_coverage".into(),
            dims,
            params: vec![
                buf_param("a", SpecDType::F32, &["M", "N"], BufferAccess::In),
                buf_param("b", SpecDType::F32, &["M", "N"], BufferAccess::In),
                buf_param("gelu_out", SpecDType::F32, &["M", "N"], BufferAccess::Out),
                buf_param("where_out", SpecDType::F32, &["M", "N"], BufferAccess::Out),
                buf_param("mod_out", SpecDType::F32, &["M", "N"], BufferAccess::Out),
                buf_param("fdiv_out", SpecDType::F32, &["M", "N"], BufferAccess::Out),
                buf_param("cast16_out", SpecDType::F16, &["M", "N"], BufferAccess::Out),
                buf_param("min_out", SpecDType::F32, &["M", "1"], BufferAccess::Out),
                buf_param("absmax_out", SpecDType::F32, &["M", "1"], BufferAccess::Out),
                buf_param("tr_out", SpecDType::F32, &["N", "M"], BufferAccess::Out),
                buf_param("sm_vals", SpecDType::F32, &["M", "2"], BufferAccess::Out),
                buf_param("sm_idx", SpecDType::U32, &["M", "2"], BufferAccess::Out),
            ],
            numerics: default_numerics(),
            math: vec![
                TensorNode::Pointwise {
                    out: "gelu_out".into(),
                    func: PointwiseOp::Gelu,
                    inputs: vec!["a".into()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "lt_mask".into(),
                    func: PointwiseOp::CmpLt,
                    inputs: vec!["a".into(), "b".into()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "neg_a".into(),
                    func: PointwiseOp::Neg,
                    inputs: vec!["a".into()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "abs_a".into(),
                    func: PointwiseOp::Abs,
                    inputs: vec!["a".into()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "where_out".into(),
                    func: PointwiseOp::Where,
                    inputs: vec!["lt_mask".into(), "neg_a".into(), "abs_a".into()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "fdiv_out".into(),
                    func: PointwiseOp::FloorDiv,
                    inputs: vec!["a".into()],
                    const_f64: Some(2.0),
                },
                TensorNode::Pointwise {
                    out: "mod_out".into(),
                    func: PointwiseOp::Mod,
                    inputs: vec!["a".into()],
                    const_f64: Some(2.0),
                },
                TensorNode::Pointwise {
                    out: "cast16_out".into(),
                    func: PointwiseOp::CastF16,
                    inputs: vec!["a".into()],
                    const_f64: None,
                },
                TensorNode::Reduce {
                    out: "min_out".into(),
                    input: "a".into(),
                    kind: ReduceKind::Min,
                    eps: None,
                    axis: Some(-1),
                    keepdims: true,
                },
                TensorNode::Reduce {
                    out: "absmax_out".into(),
                    input: "a".into(),
                    kind: ReduceKind::AbsMax,
                    eps: None,
                    axis: Some(-1),
                    keepdims: true,
                },
                TensorNode::Transpose {
                    out: "tr_out".into(),
                    input: "a".into(),
                    perm: vec![1, 0],
                },
                TensorNode::TopK {
                    out_values: Some("sm_vals".into()),
                    out_indices: Some("sm_idx".into()),
                    input: "b".into(),
                    k: "2".into(),
                    axis: -1,
                    largest: false,
                },
            ],
        };
        spec.validate().expect("ops_coverage spec must validate");

        let mut in_dims = BTreeMap::new();
        in_dims.insert("M".into(), 2);
        in_dims.insert("N".into(), 3);
        let a = [-3.0f32, 1.0, 2.5, 0.0, -4.0, 2.0];
        let b = [1.0f32, -0.0, 0.0, 5.0, 5.0, 5.0];
        let mut raw_buffers = BTreeMap::new();
        raw_buffers.insert("a".into(), f32_bytes(&a));
        raw_buffers.insert("b".into(), f32_bytes(&b));
        let inp = ConcreteInputs {
            dims: in_dims,
            raw_buffers,
            ..Default::default()
        };
        let out = eval_op_spec(&spec, &inp).expect("eval ops_coverage");
        let enc = eval_op_spec_encoded(&spec, &inp).expect("encode ops_coverage");

        // Gelu(1.0) = 0.5 * (1 + erf(1/sqrt(2))) ≈ 0.8413447460685429
        assert!((out["gelu_out"][1] - 0.8413447460685429).abs() < 1e-12);
        // FloorDiv(-3.0, 2.0) = -2.0, Mod(-3.0, 2.0) = 1.0
        assert_eq!(out["fdiv_out"][0], -2.0);
        assert_eq!(out["mod_out"][0], 1.0);
        // Min / AbsMax
        assert_eq!(out["min_out"], vec![-3.0, -4.0]);
        assert_eq!(out["absmax_out"], vec![3.0, 4.0]);
        // Transpose [2, 3] -> [3, 2]
        assert_eq!(out["tr_out"], vec![-3.0, 0.0, 1.0, -4.0, 2.5, 2.0]);
        // TopK smallest with tie-breaking: row 0 has [1.0, -0.0, 0.0] -> lowest-index tie-break picks [1, 2];
        // row 1 has [5.0, 5.0, 5.0] -> picks [0, 1].
        assert_eq!(out["sm_idx"], vec![1.0, 2.0, 0.0, 1.0]);
        assert_eq!(enc["cast16_out"].len(), 6 * 2);
        assert_eq!(enc["sm_idx"], u32_bytes(&[1, 2, 0, 1]));
    }

    #[test]
    fn dequant_rank3_with_1d_expert_tensor_scale_and_batched_contract() {
        let mut dims = BTreeMap::new();
        dims.insert(
            "E".into(),
            DimBound {
                eq: Some(2),
                ..Default::default()
            },
        );
        dims.insert(
            "N".into(),
            DimBound {
                eq: Some(2),
                ..Default::default()
            },
        );
        dims.insert(
            "K".into(),
            DimBound {
                eq: Some(32),
                multiple_of: Some(32),
                ..Default::default()
            },
        );
        let spec = OpSpec {
            op_name: "rank3_dequant_batched_contract".into(),
            dims,
            params: vec![
                buf_param(
                    "w_codes",
                    SpecDType::E4m3,
                    &["E", "N", "K"],
                    BufferAccess::In,
                ),
                buf_param(
                    "w_scales",
                    SpecDType::Ue8m0,
                    &["E", "N", "K / 32"],
                    BufferAccess::In,
                ),
                buf_param("w_ts", SpecDType::F32, &["E"], BufferAccess::In),
                buf_param("x", SpecDType::F32, &["E", "1", "K"], BufferAccess::In),
                buf_param("y", SpecDType::F32, &["E", "1", "N"], BufferAccess::Out),
            ],
            numerics: default_numerics(),
            math: vec![
                TensorNode::Dequant {
                    out: "w_dq".into(),
                    codes: "w_codes".into(),
                    scales: "w_scales".into(),
                    format: BlockQuantFormat::Mxfp8Ue8m0B32,
                    tensor_scale: Some("w_ts".into()),
                },
                TensorNode::Contract {
                    out: "y".into(),
                    lhs: "x".into(),
                    rhs: "w_dq".into(),
                    transpose_rhs: true,
                    lhs_index: None,
                    rhs_index: None,
                },
            ],
        };
        spec.validate()
            .expect("rank3 dequant + batched contract must validate");

        let mut in_dims = BTreeMap::new();
        in_dims.insert("E".into(), 2);
        in_dims.insert("N".into(), 2);
        in_dims.insert("K".into(), 32);
        let mut raw_buffers = BTreeMap::new();
        // e4m3 0x38 = 1.0; ue8m0 127 = 1.0; w_ts = [2.0, 5.0]; x = all 1.0.
        raw_buffers.insert("w_codes".into(), vec![0x38u8; 2 * 2 * 32]);
        raw_buffers.insert("w_scales".into(), vec![127u8; 2 * 2]);
        raw_buffers.insert("w_ts".into(), f32_bytes(&[2.0, 5.0]));
        raw_buffers.insert("x".into(), f32_bytes(&[1.0f32; 2 * 32]));

        let out = eval_op_spec(
            &spec,
            &ConcreteInputs {
                dims: in_dims,
                raw_buffers,
                ..Default::default()
            },
        )
        .expect("eval rank3 dequant + batched contract");
        // Expert 0: 32 * 1.0 * 2.0 = 64.0; Expert 1: 32 * 1.0 * 5.0 = 160.0.
        assert_eq!(out["y"], vec![64.0, 64.0, 160.0, 160.0]);
    }

    #[test]
    fn validation_rejects_empty_topk_outputs_and_duplicate_multi_outputs() {
        let mut dims = BTreeMap::new();
        dims.insert(
            "N".into(),
            DimBound {
                eq: Some(4),
                ..Default::default()
            },
        );
        let bad_empty_topk = OpSpec {
            op_name: "bad_topk".into(),
            dims: dims.clone(),
            params: vec![buf_param("x", SpecDType::F32, &["N"], BufferAccess::In)],
            numerics: default_numerics(),
            math: vec![TensorNode::TopK {
                out_values: None,
                out_indices: None,
                input: "x".into(),
                k: "2".into(),
                axis: -1,
                largest: true,
            }],
        };
        assert!(bad_empty_topk.validate().is_err());

        let bad_dup_topk = OpSpec {
            op_name: "bad_dup_topk".into(),
            dims,
            params: vec![
                buf_param("x", SpecDType::F32, &["N"], BufferAccess::In),
                buf_param("dup", SpecDType::F32, &["2"], BufferAccess::Out),
            ],
            numerics: default_numerics(),
            math: vec![TensorNode::TopK {
                out_values: Some("dup".into()),
                out_indices: Some("dup".into()),
                input: "x".into(),
                k: "2".into(),
                axis: -1,
                largest: true,
            }],
        };
        assert!(bad_dup_topk.validate().is_err());
    }

    #[test]
    fn value_range_and_error_tolerance_json_roundtrip_and_corpus_compat() {
        let mut dims = BTreeMap::new();
        dims.insert(
            "N".into(),
            DimBound {
                eq: Some(4),
                ..Default::default()
            },
        );
        let spec = OpSpec {
            op_name: "bounded_scale".into(),
            dims,
            params: vec![
                ParamSpec::Buffer {
                    name: "x".into(),
                    dtype: SpecDType::Bf16,
                    shape: vec!["N".into()],
                    access: BufferAccess::In,
                    null_slot_protected: false,
                    elem_invariant: None,
                    value_range: Some(ValueRange {
                        min: -8.0,
                        max: 8.0,
                    }),
                    tolerance: None,
                },
                ParamSpec::Scalar {
                    name: "alpha".into(),
                    dtype: SpecDType::F32,
                    binds_dim: None,
                    positive: true,
                    value_range: Some(ValueRange {
                        min: 0.25,
                        max: 4.0,
                    }),
                },
                ParamSpec::Buffer {
                    name: "y".into(),
                    dtype: SpecDType::Bf16,
                    shape: vec!["N".into()],
                    access: BufferAccess::Out,
                    null_slot_protected: false,
                    elem_invariant: None,
                    value_range: None,
                    tolerance: Some(ErrorTolerance {
                        abs_tol: 1e-3,
                        rel_tol: 1e-2,
                        scale: ToleranceScale::Magnitude,
                    }),
                },
                ParamSpec::Buffer {
                    name: "z".into(),
                    dtype: SpecDType::F32,
                    shape: vec!["N".into()],
                    access: BufferAccess::Out,
                    null_slot_protected: false,
                    elem_invariant: None,
                    value_range: None,
                    tolerance: None,
                },
                ParamSpec::Buffer {
                    name: "idx".into(),
                    dtype: SpecDType::U32,
                    shape: vec!["N".into()],
                    access: BufferAccess::Out,
                    null_slot_protected: false,
                    elem_invariant: None,
                    value_range: None,
                    tolerance: None,
                },
            ],
            numerics: NumericsPolicy {
                mode: NumericsMode::ExactAlgebraic,
                min_acc_dtype: SpecDType::F32,
                require_finite: true,
                tolerance: Some(ErrorTolerance {
                    abs_tol: 1e-5,
                    rel_tol: 1e-4,
                    scale: ToleranceScale::Exact,
                }),
            },
            math: vec![
                TensorNode::Pointwise {
                    out: "y".into(),
                    func: PointwiseOp::Mul,
                    inputs: vec!["x".into(), "alpha".into()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "z".into(),
                    func: PointwiseOp::Scale,
                    inputs: vec!["y".into()],
                    const_f64: Some(2.0),
                },
                TensorNode::Pointwise {
                    out: "idx".into(),
                    func: PointwiseOp::Scale,
                    inputs: vec!["x".into()],
                    const_f64: Some(0.0),
                },
            ],
        };

        spec.validate().expect("bounded_scale spec must validate");
        assert!(spec.has_explicit_numerics_bounds());
        assert_eq!(
            spec.effective_tolerance("y"),
            Some(ErrorTolerance {
                abs_tol: 1e-3,
                rel_tol: 1e-2,
                scale: ToleranceScale::Magnitude,
            })
        );
        assert_eq!(
            spec.effective_tolerance("z"),
            Some(ErrorTolerance {
                abs_tol: 1e-5,
                rel_tol: 1e-4,
                scale: ToleranceScale::Exact,
            })
        );
        assert_eq!(spec.effective_tolerance("x"), None);
        assert_eq!(spec.effective_tolerance("idx"), None);
        assert_eq!(spec.effective_tolerance("alpha"), None);
        assert_eq!(spec.effective_tolerance("unknown"), None);

        let serialized = serde_json::to_string_pretty(&spec).expect("serialize OpSpec");
        assert!(
            serialized.contains("\"scale\": \"magnitude\""),
            "Magnitude scale must serialize explicitly"
        );
        assert!(
            !serialized.contains("\"scale\": \"exact\""),
            "Default Exact scale must be omitted during serialization"
        );
        let reparsed = OpSpec::from_json_str(&serialized).expect("reparse OpSpec");
        assert_eq!(spec, reparsed);

        // Verify omitted abs_tol / rel_tol / scale default cleanly on deserialization.
        let tol_default: ErrorTolerance =
            serde_json::from_str("{}").expect("deserialize default ErrorTolerance");
        assert_eq!(
            tol_default,
            ErrorTolerance {
                abs_tol: 0.0,
                rel_tol: 0.0,
                scale: ToleranceScale::Exact,
            }
        );

        // Verify exact finite bounds across all SpecDType variants.
        assert_eq!(SpecDType::E4m3.min_finite_f64(), Some(-448.0));
        assert_eq!(SpecDType::E4m3.max_finite_f64(), Some(448.0));
        assert_eq!(SpecDType::E2m1x2.min_finite_f64(), Some(-6.0));
        assert_eq!(SpecDType::E2m1x2.max_finite_f64(), Some(6.0));
        assert_eq!(SpecDType::Ue4m3.min_finite_f64(), Some(0.0));
        assert_eq!(SpecDType::Ue4m3.max_finite_f64(), Some(448.0));
        assert_eq!(
            SpecDType::Ue8m0.min_finite_f64(),
            Some(f64::from(ue8m0_to_f32(0)))
        );
        assert_eq!(
            SpecDType::Ue8m0.max_finite_f64(),
            Some(f64::from(ue8m0_to_f32(254)))
        );
        assert_eq!(SpecDType::F16.min_finite_f64(), Some(-65_504.0));
        assert_eq!(SpecDType::F16.max_finite_f64(), Some(65_504.0));
        assert_eq!(
            SpecDType::Bf16.max_finite_f64(),
            Some(f64::from(bf16_to_f32(0x7f7f)))
        );
        assert_eq!(SpecDType::F32.max_finite_f64(), Some(f64::from(f32::MAX)));
        assert_eq!(SpecDType::I32.min_finite_f64(), Some(f64::from(i32::MIN)));
        assert_eq!(SpecDType::I32.max_finite_f64(), Some(f64::from(i32::MAX)));
        assert_eq!(SpecDType::U32.min_finite_f64(), Some(0.0));
        assert_eq!(SpecDType::U32.max_finite_f64(), Some(f64::from(u32::MAX)));

        // Verify backward compatibility with all 38 corpus spec.json files (zero schema leakage).
        let corpus_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("corpus");
        let mut count = 0usize;
        for sub in ["flagship", "adversarial"] {
            let dir = corpus_root.join(sub);
            for entry in std::fs::read_dir(&dir).expect("read corpus subdir") {
                let path = entry.expect("dir entry").path().join("spec.json");
                if path.is_file() {
                    count += 1;
                    let raw = std::fs::read_to_string(&path).expect("read spec.json");
                    let parsed = OpSpec::from_json_str(&raw).expect("validate corpus spec");
                    let serialized = serde_json::to_string(&parsed).expect("serialize corpus spec");
                    if !raw.contains("value_range") {
                        assert!(
                            !serialized.contains("value_range"),
                            "{} unexpectedly serialized value_range",
                            path.display()
                        );
                    }
                    if !raw.contains("tolerance") {
                        assert!(
                            !serialized.contains("tolerance"),
                            "{} unexpectedly serialized tolerance",
                            path.display()
                        );
                    }
                }
            }
        }
        assert_eq!(count, 46, "expected all 46 corpus spec.json files");
    }

    #[test]
    fn validation_rejects_invalid_value_range_and_error_tolerance() {
        let base_spec = || -> OpSpec {
            let mut dims = BTreeMap::new();
            dims.insert(
                "N".into(),
                DimBound {
                    eq: Some(4),
                    ..Default::default()
                },
            );
            OpSpec {
                op_name: "range_tol_validation".into(),
                dims,
                params: vec![
                    buf_param("x", SpecDType::E4m3, &["N"], BufferAccess::In),
                    buf_param("y", SpecDType::F32, &["N"], BufferAccess::Out),
                    buf_param("idx", SpecDType::U32, &["N"], BufferAccess::Out),
                    ParamSpec::Scalar {
                        name: "scale".into(),
                        dtype: SpecDType::F32,
                        binds_dim: None,
                        positive: true,
                        value_range: None,
                    },
                ],
                numerics: default_numerics(),
                math: vec![
                    TensorNode::Pointwise {
                        out: "y".into(),
                        func: PointwiseOp::Mul,
                        inputs: vec!["x".into(), "scale".into()],
                        const_f64: None,
                    },
                    TensorNode::Pointwise {
                        out: "idx".into(),
                        func: PointwiseOp::Scale,
                        inputs: vec!["x".into()],
                        const_f64: Some(0.0),
                    },
                ],
            }
        };

        // 1. value_range on pure Out buffer is rejected.
        let mut s = base_spec();
        if let ParamSpec::Buffer { value_range, .. } = &mut s.params[1] {
            *value_range = Some(ValueRange {
                min: -1.0,
                max: 1.0,
            });
        }
        let err = s.validate().expect_err("value_range on Out must fail");
        assert!(err.message.contains("in` or `in_out"));

        // 2. Inverted value_range (min > max) is rejected.
        let mut s = base_spec();
        if let ParamSpec::Buffer { value_range, .. } = &mut s.params[0] {
            *value_range = Some(ValueRange {
                min: 2.0,
                max: -2.0,
            });
        }
        let err = s.validate().expect_err("inverted value_range must fail");
        assert!(err.message.contains("min (2) > max (-2)"));

        // 3. NaN / Inf value_range is rejected.
        let mut s = base_spec();
        if let ParamSpec::Buffer { value_range, .. } = &mut s.params[0] {
            *value_range = Some(ValueRange {
                min: f64::NAN,
                max: 1.0,
            });
        }
        assert!(s.validate().is_err());

        let mut s = base_spec();
        if let ParamSpec::Buffer { value_range, .. } = &mut s.params[0] {
            *value_range = Some(ValueRange {
                min: -1.0,
                max: f64::INFINITY,
            });
        }
        assert!(s.validate().is_err());

        // 4. Out-of-dtype value_range (e4m3 max is 448.0; ue8m0 min is 2^-127).
        let mut s = base_spec();
        if let ParamSpec::Buffer { value_range, .. } = &mut s.params[0] {
            *value_range = Some(ValueRange {
                min: -10.0,
                max: 500.0,
            });
        }
        let err = s.validate().expect_err("out-of-dtype e4m3 range must fail");
        assert!(err.message.contains("448"));

        let mut s = base_spec();
        if let ParamSpec::Buffer {
            dtype, value_range, ..
        } = &mut s.params[0]
        {
            *dtype = SpecDType::Ue8m0;
            *value_range = Some(ValueRange { min: 0.0, max: 1.0 });
        }
        let err = s
            .validate()
            .expect_err("ue8m0 min=0.0 below 2^-127 must fail");
        assert!(err.message.contains("Ue8m0"));

        // 5. Positive scalar with value_range permitting <= 0.0 is rejected.
        let mut s = base_spec();
        if let ParamSpec::Scalar { value_range, .. } = &mut s.params[3] {
            *value_range = Some(ValueRange { min: 0.0, max: 2.0 });
        }
        let err = s
            .validate()
            .expect_err("positive scalar with min=0 must fail");
        assert!(err.message.contains("positive scalar"));

        let mut s = base_spec();
        if let ParamSpec::Scalar { value_range, .. } = &mut s.params[3] {
            *value_range = Some(ValueRange {
                min: -3.0,
                max: -1.0,
            });
        }
        assert!(s.validate().is_err());

        // 6. tolerance on In buffer is rejected.
        let mut s = base_spec();
        if let ParamSpec::Buffer { tolerance, .. } = &mut s.params[0] {
            *tolerance = Some(ErrorTolerance {
                abs_tol: 1e-4,
                rel_tol: 0.0,
                scale: ToleranceScale::Exact,
            });
        }
        let err = s.validate().expect_err("tolerance on In must fail");
        assert!(err.message.contains("out` or `in_out"));

        // 7. tolerance on integer Out buffer is rejected.
        let mut s = base_spec();
        if let ParamSpec::Buffer { tolerance, .. } = &mut s.params[2] {
            *tolerance = Some(ErrorTolerance {
                abs_tol: 1e-4,
                rel_tol: 0.0,
                scale: ToleranceScale::Exact,
            });
        }
        let err = s
            .validate()
            .expect_err("tolerance on integer buffer must fail");
        assert!(err.message.contains("float or quantized dtype"));

        // 8. Negative / non-finite tolerance is rejected (both per-buffer and numerics).
        let mut s = base_spec();
        if let ParamSpec::Buffer { tolerance, .. } = &mut s.params[1] {
            *tolerance = Some(ErrorTolerance {
                abs_tol: -1e-6,
                rel_tol: 0.0,
                scale: ToleranceScale::Exact,
            });
        }
        assert!(s.validate().is_err());

        let mut s = base_spec();
        s.numerics.tolerance = Some(ErrorTolerance {
            abs_tol: 0.0,
            rel_tol: f64::NAN,
            scale: ToleranceScale::Exact,
        });
        assert!(s.validate().is_err());

        // 9. Non-zero tolerance under ExactBitwise is rejected, while zero tolerance is accepted.
        let mut s = base_spec();
        s.numerics.mode = NumericsMode::ExactBitwise;
        s.numerics.tolerance = Some(ErrorTolerance {
            abs_tol: 1e-7,
            rel_tol: 0.0,
            scale: ToleranceScale::Exact,
        });
        let err = s
            .validate()
            .expect_err("non-zero numerics tolerance under exact_bitwise must fail");
        assert!(err.message.contains("exact_bitwise"));

        let mut s = base_spec();
        s.numerics.mode = NumericsMode::ExactBitwise;
        if let ParamSpec::Buffer { tolerance, .. } = &mut s.params[1] {
            *tolerance = Some(ErrorTolerance {
                abs_tol: 0.0,
                rel_tol: 1e-7,
                scale: ToleranceScale::Exact,
            });
        }
        assert!(s.validate().is_err());

        let mut s = base_spec();
        s.numerics.mode = NumericsMode::ExactBitwise;
        s.numerics.tolerance = Some(ErrorTolerance {
            abs_tol: 0.0,
            rel_tol: 0.0,
            scale: ToleranceScale::Exact,
        });
        s.validate()
            .expect("zero tolerance under exact_bitwise must pass");
    }

    #[test]
    fn eval_op_spec_enforces_buffer_and_scalar_value_ranges() {
        let mut dims = BTreeMap::new();
        dims.insert(
            "N".into(),
            DimBound {
                eq: Some(4),
                ..Default::default()
            },
        );
        let spec = OpSpec {
            op_name: "range_checked_eval".into(),
            dims,
            params: vec![
                ParamSpec::Buffer {
                    name: "x".into(),
                    dtype: SpecDType::F32,
                    shape: vec!["N".into()],
                    access: BufferAccess::In,
                    null_slot_protected: false,
                    elem_invariant: None,
                    value_range: Some(ValueRange {
                        min: -2.0,
                        max: 2.0,
                    }),
                    tolerance: None,
                },
                ParamSpec::Scalar {
                    name: "alpha".into(),
                    dtype: SpecDType::F32,
                    binds_dim: None,
                    positive: true,
                    value_range: Some(ValueRange { min: 0.5, max: 3.0 }),
                },
                buf_param("y", SpecDType::F32, &["N"], BufferAccess::Out),
            ],
            numerics: default_numerics(),
            math: vec![TensorNode::Pointwise {
                out: "y".into(),
                func: PointwiseOp::Mul,
                inputs: vec!["x".into(), "alpha".into()],
                const_f64: None,
            }],
        };

        let make_inputs = |xs: &[f32], alpha: f64| -> ConcreteInputs {
            let mut in_dims = BTreeMap::new();
            in_dims.insert("N".into(), 4);
            let mut raw_buffers = BTreeMap::new();
            raw_buffers.insert("x".into(), f32_bytes(xs));
            let mut scalars_f64 = BTreeMap::new();
            scalars_f64.insert("alpha".into(), alpha);
            ConcreteInputs {
                dims: in_dims,
                raw_buffers,
                scalars_f64,
                scalars_u64: BTreeMap::new(),
            }
        };

        // Boundary values inside [min, max] succeed in both eval_op_spec and eval_op_spec_encoded.
        let valid_inp = make_inputs(&[-2.0, 0.0, 1.5, 2.0], 0.5);
        let out = eval_op_spec(&spec, &valid_inp).expect("in-range inputs must pass");
        assert_eq!(out["y"], vec![-1.0, 0.0, 0.75, 1.0]);
        let enc = eval_op_spec_encoded(&spec, &valid_inp).expect("encoded eval must pass");
        assert_eq!(enc["y"], f32_bytes(&[-1.0, 0.0, 0.75, 1.0]));

        // Out-of-range buffer element (> max) fails with buffer name, index, value, and range.
        let bad_hi = make_inputs(&[-1.0, 0.0, 2.5, 1.0], 1.0);
        let err = eval_op_spec(&spec, &bad_hi).expect_err("buffer element > max must fail");
        assert!(err.message.contains("`x`[2]"));
        assert!(err.message.contains("2.5"));
        assert!(err.message.contains("[-2, 2]"));
        assert!(eval_op_spec_encoded(&spec, &bad_hi).is_err());

        // Non-finite buffer element (NaN) fails value_range check.
        let bad_nan = make_inputs(&[0.0, f32::NAN, 0.0, 0.0], 1.0);
        let err = eval_op_spec(&spec, &bad_nan).expect_err("NaN buffer element must fail");
        assert!(err.message.contains("`x`[1]"));

        // Out-of-range scalar (< min) fails with scalar name, value, and range.
        let bad_scalar = make_inputs(&[0.0, 1.0, -1.0, 2.0], 0.25);
        let err = eval_op_spec(&spec, &bad_scalar).expect_err("scalar < min must fail");
        assert!(err.message.contains("`alpha`"));
        assert!(err.message.contains("0.25"));
        assert!(err.message.contains("[0.5, 3]"));
    }

    fn assert_magnitude_dominates(name: &str, out: &EvalOutputWithMagnitude) {
        assert_eq!(
            out.exact.len(),
            out.magnitude.len(),
            "output `{name}` exact/magnitude length mismatch"
        );
        for (i, (&ex, &mg)) in out.exact.iter().zip(out.magnitude.iter()).enumerate() {
            if ex.is_finite() {
                assert!(
                    mg >= 0.0 && ex.abs() <= mg + 1e-15,
                    "output `{name}`[{i}] violated 0 <= |exact| <= mag: exact={ex}, mag={mg}"
                );
            }
        }
    }

    #[test]
    fn eval_with_magnitude_pointwise_and_structural_ops() {
        let mut dims = BTreeMap::new();
        dims.insert(
            "R".into(),
            DimBound {
                eq: Some(2),
                ..Default::default()
            },
        );
        dims.insert(
            "C".into(),
            DimBound {
                eq: Some(2),
                ..Default::default()
            },
        );
        let spec = OpSpec {
            op_name: "mag_pointwise_structural".into(),
            dims,
            params: vec![
                buf_param("a", SpecDType::F32, &["R", "C"], BufferAccess::In),
                buf_param("b", SpecDType::F32, &["R", "C"], BufferAccess::In),
                buf_param("cond", SpecDType::F32, &["R", "C"], BufferAccess::In),
                buf_param("idx", SpecDType::U32, &["R"], BufferAccess::In),
                buf_param("out_div", SpecDType::F32, &["R", "C"], BufferAccess::Out),
                buf_param("out_where", SpecDType::F32, &["R", "C"], BufferAccess::Out),
                buf_param("out_sqrt", SpecDType::F32, &["R", "C"], BufferAccess::Out),
                buf_param("out_silu", SpecDType::F32, &["R", "C"], BufferAccess::Out),
                buf_param("out_cmp", SpecDType::F32, &["R", "C"], BufferAccess::Out),
                buf_param("out_cat", SpecDType::F32, &["R", "C"], BufferAccess::Out),
                buf_param(
                    "out_scatter",
                    SpecDType::F32,
                    &["R", "C"],
                    BufferAccess::Out,
                ),
                buf_param("out_topk", SpecDType::F32, &["R", "1"], BufferAccess::Out),
            ],
            numerics: default_numerics(),
            math: vec![
                // Cancel a - a => exact 0, mag = 2 * |a|.
                TensorNode::Pointwise {
                    out: "diff".into(),
                    func: PointwiseOp::Sub,
                    inputs: vec!["a".into(), "a".into()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "scaled".into(),
                    func: PointwiseOp::Scale,
                    inputs: vec!["diff".into()],
                    const_f64: Some(-2.5),
                },
                TensorNode::Pointwise {
                    out: "negated".into(),
                    func: PointwiseOp::Neg,
                    inputs: vec!["scaled".into()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "out_div".into(),
                    func: PointwiseOp::Div,
                    inputs: vec!["negated".into(), "b".into()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "out_where".into(),
                    func: PointwiseOp::Where,
                    inputs: vec!["cond".into(), "diff".into(), "b".into()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "abs_diff".into(),
                    func: PointwiseOp::Abs,
                    inputs: vec!["diff".into()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "out_sqrt".into(),
                    func: PointwiseOp::Sqrt,
                    inputs: vec!["abs_diff".into()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "sum_ab".into(),
                    func: PointwiseOp::Add,
                    inputs: vec!["a".into(), "b".into()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "out_silu".into(),
                    func: PointwiseOp::Silu,
                    inputs: vec!["sum_ab".into()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "out_cmp".into(),
                    func: PointwiseOp::CmpLt,
                    inputs: vec!["a".into(), "b".into()],
                    const_f64: None,
                },
                // Structural propagation: Transpose -> Slice -> Concat.
                TensorNode::Transpose {
                    out: "diff_t".into(),
                    input: "diff".into(),
                    perm: vec![1, 0],
                },
                TensorNode::Slice {
                    out: "s0".into(),
                    input: "diff_t".into(),
                    axis: 1,
                    start: "0".into(),
                    end: "1".into(),
                },
                TensorNode::Slice {
                    out: "s1".into(),
                    input: "diff_t".into(),
                    axis: 1,
                    start: "1".into(),
                    end: "2".into(),
                },
                TensorNode::Concat {
                    out: "out_cat".into(),
                    inputs: vec!["s1".into(), "s0".into()],
                    axis: 1,
                },
                // Gather -> Scatter(Add) propagates upstream cancellation magnitude.
                TensorNode::Gather {
                    out: "gathered".into(),
                    table: "diff".into(),
                    indices: "idx".into(),
                    axis: Some(0),
                    batch_dims: 0,
                },
                TensorNode::Scatter {
                    out: "out_scatter".into(),
                    base: "diff".into(),
                    indices: "idx".into(),
                    values: "gathered".into(),
                    axis: 0,
                    batch_dims: 0,
                    mode: ScatterMode::Add,
                    null_index: None,
                },
                TensorNode::TopK {
                    out_values: Some("out_topk".into()),
                    out_indices: None,
                    input: "sum_ab".into(),
                    k: "1".into(),
                    axis: -1,
                    largest: true,
                },
            ],
        };

        let mut in_dims = BTreeMap::new();
        in_dims.insert("R".into(), 2);
        in_dims.insert("C".into(), 2);
        let mut raw_buffers = BTreeMap::new();
        raw_buffers.insert("a".into(), f32_bytes(&[2.0, -3.0, 4.0, -1.0]));
        raw_buffers.insert("b".into(), f32_bytes(&[-2.0, 2.0, -4.0, 0.5]));
        raw_buffers.insert("cond".into(), f32_bytes(&[1.0, 0.0, 1.0, 0.0]));
        raw_buffers.insert("idx".into(), u32_bytes(&[1, 0]));
        let inputs = ConcreteInputs {
            dims: in_dims,
            raw_buffers,
            ..Default::default()
        };

        let plain = eval_op_spec(&spec, &inputs).expect("eval_op_spec");
        let with_mag =
            eval_op_spec_with_magnitude(&spec, &inputs).expect("eval_op_spec_with_magnitude");

        assert_eq!(plain.len(), with_mag.len());
        for (name, out) in &with_mag {
            assert_eq!(plain[name], out.exact, "exact mismatch for `{name}`");
            assert_magnitude_dominates(name, out);
        }

        // diff = [0, 0, 0, 0], diff.mag = [4, 6, 8, 2].
        // out_div = diff * (-2.5) * (-1) / b => exact 0, mag = (diff.mag * 2.5) / |b|
        // = [10/2, 15/2, 20/4, 5/0.5] = [5.0, 7.5, 5.0, 10.0].
        assert_eq!(with_mag["out_div"].exact, vec![0.0, 0.0, 0.0, 0.0]);
        assert_eq!(with_mag["out_div"].magnitude, vec![5.0, 7.5, 5.0, 10.0]);

        // out_where selects diff when cond != 0 else b.
        assert_eq!(with_mag["out_where"].exact, vec![0.0, 2.0, 0.0, 0.5]);
        assert_eq!(with_mag["out_where"].magnitude, vec![4.0, 2.0, 8.0, 0.5]);

        // out_sqrt = sqrt(|diff|) => exact 0, mag = sqrt(diff.mag).
        assert_eq!(with_mag["out_sqrt"].exact, vec![0.0, 0.0, 0.0, 0.0]);
        assert!((with_mag["out_sqrt"].magnitude[0] - 2.0).abs() < 1e-15);

        // out_silu and out_cmp and out_topk use |out_val|.
        for (&ex, &mg) in with_mag["out_silu"]
            .exact
            .iter()
            .zip(with_mag["out_silu"].magnitude.iter())
        {
            assert!((mg - ex.abs()).abs() < 1e-15);
        }
        assert_eq!(with_mag["out_cmp"].exact, vec![0.0, 1.0, 0.0, 1.0]);
        assert_eq!(with_mag["out_cmp"].magnitude, vec![0.0, 1.0, 0.0, 1.0]);
        for (&ex, &mg) in with_mag["out_topk"]
            .exact
            .iter()
            .zip(with_mag["out_topk"].magnitude.iter())
        {
            assert!((mg - ex.abs()).abs() < 1e-15);
        }

        // Transpose(diff.mag=[[4,6],[8,2]]) = [[4,8],[6,2]]; swap cols => [[8,4],[2,6]].
        assert_eq!(with_mag["out_cat"].exact, vec![0.0, 0.0, 0.0, 0.0]);
        assert_eq!(with_mag["out_cat"].magnitude, vec![8.0, 4.0, 2.0, 6.0]);

        // Scatter(Add) adds row 0 of gathered (= row 1 of diff, mag [8,2]) to row 1 (mag [8,2])
        // and row 1 of gathered (= row 0 of diff, mag [4,6]) to row 0 (mag [4,6]).
        assert_eq!(with_mag["out_scatter"].exact, vec![0.0, 0.0, 0.0, 0.0]);
        assert_eq!(
            with_mag["out_scatter"].magnitude,
            vec![8.0, 12.0, 16.0, 4.0]
        );
    }

    #[test]
    fn eval_with_magnitude_contract_orthogonal_cancellation_and_indexed() {
        let mut dims = BTreeMap::new();
        dims.insert(
            "M".into(),
            DimBound {
                eq: Some(2),
                ..Default::default()
            },
        );
        dims.insert(
            "N".into(),
            DimBound {
                eq: Some(2),
                ..Default::default()
            },
        );
        dims.insert(
            "K".into(),
            DimBound {
                eq: Some(4),
                ..Default::default()
            },
        );
        dims.insert(
            "G".into(),
            DimBound {
                eq: Some(2),
                ..Default::default()
            },
        );

        let spec = OpSpec {
            op_name: "mag_contract".into(),
            dims,
            params: vec![
                buf_param("a", SpecDType::F32, &["M", "K"], BufferAccess::In),
                buf_param("b", SpecDType::F32, &["N", "K"], BufferAccess::In),
                buf_param("bg", SpecDType::F32, &["G", "N", "K"], BufferAccess::In),
                buf_param("row_idx", SpecDType::U32, &["M"], BufferAccess::In),
                buf_param("grp_idx", SpecDType::U32, &["M"], BufferAccess::In),
                buf_param("c", SpecDType::F32, &["M", "N"], BufferAccess::Out),
                buf_param("cg", SpecDType::F32, &["M", "N"], BufferAccess::Out),
            ],
            numerics: default_numerics(),
            math: vec![
                TensorNode::Contract {
                    out: "c".into(),
                    lhs: "a".into(),
                    rhs: "b".into(),
                    transpose_rhs: true,
                    lhs_index: None,
                    rhs_index: None,
                },
                TensorNode::Contract {
                    out: "cg".into(),
                    lhs: "a".into(),
                    rhs: "bg".into(),
                    transpose_rhs: true,
                    lhs_index: Some("row_idx".into()),
                    rhs_index: Some("grp_idx".into()),
                },
            ],
        };

        let mut in_dims = BTreeMap::new();
        in_dims.insert("M".into(), 2);
        in_dims.insert("N".into(), 2);
        in_dims.insert("K".into(), 4);
        in_dims.insert("G".into(), 2);
        let mut raw_buffers = BTreeMap::new();
        // Row 0 of a = [1, -1, 2, -2] is orthogonal to Row 0 of b = [3, 3, 4, 4]:
        // exact = 3 - 3 + 8 - 8 = 0.0, mag = 3 + 3 + 8 + 8 = 22.0.
        raw_buffers.insert(
            "a".into(),
            f32_bytes(&[1.0, -1.0, 2.0, -2.0, 0.5, 1.5, -0.5, 2.0]),
        );
        raw_buffers.insert(
            "b".into(),
            f32_bytes(&[3.0, 3.0, 4.0, 4.0, 2.0, -1.0, 1.0, -0.5]),
        );
        // Group 0 repeats b; Group 1 negates b.
        raw_buffers.insert(
            "bg".into(),
            f32_bytes(&[
                3.0, 3.0, 4.0, 4.0, 2.0, -1.0, 1.0, -0.5, -3.0, -3.0, -4.0, -4.0, -2.0, 1.0, -1.0,
                0.5,
            ]),
        );
        raw_buffers.insert("row_idx".into(), u32_bytes(&[0, 1]));
        raw_buffers.insert("grp_idx".into(), u32_bytes(&[1, 0]));

        let out = eval_op_spec_with_magnitude(
            &spec,
            &ConcreteInputs {
                dims: in_dims,
                raw_buffers,
                ..Default::default()
            },
        )
        .expect("eval contract with magnitude");

        assert_magnitude_dominates("c", &out["c"]);
        assert_magnitude_dominates("cg", &out["cg"]);

        // Orthogonal cancellation entry (0, 0): exact == 0.0, magnitude == 22.0 > 0.0.
        assert_eq!(out["c"].exact[0], 0.0);
        assert_eq!(out["c"].magnitude[0], 22.0);
        // Entry (0, 1): 1*2 + (-1)*(-1) + 2*1 + (-2)*(-0.5) = 6.0; mag = 2 + 1 + 2 + 1 = 6.0.
        assert_eq!(out["c"].exact[1], 6.0);
        assert_eq!(out["c"].magnitude[1], 6.0);
        // Entry (1, 0): 1.5 + 4.5 - 2.0 + 8.0 = 12.0; mag = 1.5 + 4.5 + 2.0 + 8.0 = 16.0.
        assert_eq!(out["c"].exact[2], 12.0);
        assert_eq!(out["c"].magnitude[2], 16.0);

        // Indexed Contract row 0 uses group 1 (negated b): still exact 0.0, mag 22.0.
        assert_eq!(out["cg"].exact[0], 0.0);
        assert_eq!(out["cg"].magnitude[0], 22.0);
        assert_eq!(out["cg"].exact[1], -6.0);
        assert_eq!(out["cg"].magnitude[1], 6.0);

        // Epilogue CastBf16 preserves upstream cancellation-free magnitude while keeping mag >= |exact|.
        let mut cast_dims = BTreeMap::new();
        cast_dims.insert(
            "M".into(),
            DimBound {
                eq: Some(1),
                ..Default::default()
            },
        );
        cast_dims.insert(
            "K".into(),
            DimBound {
                eq: Some(4),
                ..Default::default()
            },
        );
        cast_dims.insert(
            "N".into(),
            DimBound {
                eq: Some(2),
                ..Default::default()
            },
        );
        let cast_spec = OpSpec {
            op_name: "mag_contract_cast_bf16".into(),
            dims: cast_dims,
            params: vec![
                buf_param("a", SpecDType::F32, &["M", "K"], BufferAccess::In),
                buf_param("b", SpecDType::F32, &["N", "K"], BufferAccess::In),
                buf_param("out", SpecDType::Bf16, &["M", "N"], BufferAccess::Out),
            ],
            numerics: default_numerics(),
            math: vec![
                TensorNode::Contract {
                    out: "acc".into(),
                    lhs: "a".into(),
                    rhs: "b".into(),
                    transpose_rhs: true,
                    lhs_index: None,
                    rhs_index: None,
                },
                TensorNode::Pointwise {
                    out: "out".into(),
                    func: PointwiseOp::CastBf16,
                    inputs: vec!["acc".into()],
                    const_f64: None,
                },
            ],
        };
        let mut c_dims = BTreeMap::new();
        c_dims.insert("M".into(), 1);
        c_dims.insert("K".into(), 4);
        c_dims.insert("N".into(), 2);
        let mut c_bufs = BTreeMap::new();
        // Row 0: orthogonal against col 0 (exact 0, mag 22); col 1 sums to 1.0 + 3/512 -> rounds up to 1.0 + 2^-7.
        c_bufs.insert("a".into(), f32_bytes(&[1.0, -1.0, 2.0, -2.0]));
        c_bufs.insert(
            "b".into(),
            f32_bytes(&[3.0, 3.0, 4.0, 4.0, 1.0, -(3.0 / 512.0), 0.0, 0.0]),
        );
        let cast_out = eval_op_spec_with_magnitude(
            &cast_spec,
            &ConcreteInputs {
                dims: c_dims,
                raw_buffers: c_bufs,
                ..Default::default()
            },
        )
        .expect("eval contract cast bf16");
        assert_magnitude_dominates("out", &cast_out["out"]);
        assert_eq!(cast_out["out"].exact[0], 0.0);
        assert_eq!(cast_out["out"].magnitude[0], 22.0);
        assert!(cast_out["out"].exact[1] > 1.0 + 3.0 / 512.0);
        assert!(cast_out["out"].magnitude[1] >= cast_out["out"].exact[1].abs());
    }

    #[test]
    fn eval_with_magnitude_reduce_sum_meansq_and_extrema() {
        let mut dims = BTreeMap::new();
        dims.insert(
            "R".into(),
            DimBound {
                eq: Some(2),
                ..Default::default()
            },
        );
        dims.insert(
            "C".into(),
            DimBound {
                eq: Some(4),
                ..Default::default()
            },
        );
        let spec = OpSpec {
            op_name: "mag_reduce".into(),
            dims,
            params: vec![
                buf_param("x", SpecDType::F32, &["R", "C"], BufferAccess::In),
                buf_param("sum_out", SpecDType::F32, &["R", "1"], BufferAccess::Out),
                buf_param("msq_out", SpecDType::F32, &["R", "1"], BufferAccess::Out),
                buf_param("max_out", SpecDType::F32, &["R", "1"], BufferAccess::Out),
                buf_param("min_out", SpecDType::F32, &["R", "1"], BufferAccess::Out),
                buf_param("amax_out", SpecDType::F32, &["R", "1"], BufferAccess::Out),
            ],
            numerics: default_numerics(),
            math: vec![
                TensorNode::Reduce {
                    out: "sum_out".into(),
                    input: "x".into(),
                    kind: ReduceKind::Sum,
                    eps: None,
                    axis: Some(-1),
                    keepdims: true,
                },
                // Cancel x - x first so MeanSq tests mag_x > |x| propagation + |eps|.
                TensorNode::Pointwise {
                    out: "cancelled".into(),
                    func: PointwiseOp::Sub,
                    inputs: vec!["x".into(), "x".into()],
                    const_f64: None,
                },
                TensorNode::Reduce {
                    out: "msq_out".into(),
                    input: "cancelled".into(),
                    kind: ReduceKind::MeanSq,
                    eps: Some(1e-5),
                    axis: Some(-1),
                    keepdims: true,
                },
                TensorNode::Reduce {
                    out: "max_out".into(),
                    input: "x".into(),
                    kind: ReduceKind::Max,
                    eps: None,
                    axis: Some(-1),
                    keepdims: true,
                },
                TensorNode::Reduce {
                    out: "min_out".into(),
                    input: "x".into(),
                    kind: ReduceKind::Min,
                    eps: None,
                    axis: Some(-1),
                    keepdims: true,
                },
                TensorNode::Reduce {
                    out: "amax_out".into(),
                    input: "x".into(),
                    kind: ReduceKind::AbsMax,
                    eps: None,
                    axis: Some(-1),
                    keepdims: true,
                },
            ],
        };

        let mut in_dims = BTreeMap::new();
        in_dims.insert("R".into(), 2);
        in_dims.insert("C".into(), 4);
        let mut raw_buffers = BTreeMap::new();
        raw_buffers.insert(
            "x".into(),
            f32_bytes(&[3.0, -3.0, 2.0, -2.0, -5.0, 1.0, 2.0, -1.0]),
        );

        let out = eval_op_spec_with_magnitude(
            &spec,
            &ConcreteInputs {
                dims: in_dims,
                raw_buffers,
                ..Default::default()
            },
        )
        .expect("eval reduce with magnitude");

        for (name, val) in &out {
            assert_magnitude_dominates(name, val);
        }

        // Row 0 sum cancels to 0.0 with magnitude 10.0; Row 1 sum = -3.0 with magnitude 9.0.
        assert_eq!(out["sum_out"].exact, vec![0.0, -3.0]);
        assert_eq!(out["sum_out"].magnitude, vec![10.0, 9.0]);

        // MeanSq on cancelled (mag = 2*|x|): exact = 1e-5, mag = mean(4 * x^2) + 1e-5.
        // Row 0: 4*(9+9+4+4)/4 + 1e-5 = 26.0 + 1e-5.
        // Row 1: 4*(25+1+4+1)/4 + 1e-5 = 31.0 + 1e-5.
        assert_eq!(out["msq_out"].exact, vec![1e-5, 1e-5]);
        assert!((out["msq_out"].magnitude[0] - (26.0 + 1e-5)).abs() < 1e-12);
        assert!((out["msq_out"].magnitude[1] - (31.0 + 1e-5)).abs() < 1e-12);

        // Extrema magnitudes equal max |x| per row: [3.0, 5.0].
        assert_eq!(out["max_out"].exact, vec![3.0, 2.0]);
        assert_eq!(out["max_out"].magnitude, vec![3.0, 5.0]);
        assert_eq!(out["min_out"].exact, vec![-3.0, -5.0]);
        assert_eq!(out["min_out"].magnitude, vec![3.0, 5.0]);
        assert_eq!(out["amax_out"].exact, vec![3.0, 5.0]);
        assert_eq!(out["amax_out"].magnitude, vec![3.0, 5.0]);
    }

    #[test]
    fn eval_with_magnitude_attention_causal_conv1d_and_dequant() {
        // 1. Attention (2D + out_lse) with V cancellation under uniform softmax weights.
        let mut attn_dims = BTreeMap::new();
        attn_dims.insert(
            "S".into(),
            DimBound {
                eq: Some(2),
                ..Default::default()
            },
        );
        attn_dims.insert(
            "D".into(),
            DimBound {
                eq: Some(2),
                ..Default::default()
            },
        );
        let attn_spec = OpSpec {
            op_name: "mag_attention".into(),
            dims: attn_dims,
            params: vec![
                buf_param("q", SpecDType::F32, &["S", "D"], BufferAccess::In),
                buf_param("k", SpecDType::F32, &["S", "D"], BufferAccess::In),
                buf_param("v", SpecDType::F32, &["S", "D"], BufferAccess::In),
                buf_param("o", SpecDType::F32, &["S", "D"], BufferAccess::Out),
                buf_param("lse", SpecDType::F32, &["S"], BufferAccess::Out),
            ],
            numerics: default_numerics(),
            math: vec![TensorNode::Attention {
                out: "o".into(),
                q: "q".into(),
                k: "k".into(),
                v: "v".into(),
                scale: 1.0,
                causal: false,
                swa_window: None,
                varlen_cu_seqlens: None,
                out_lse: Some("lse".into()),
                page_table: None,
                kv_lens: None,
                score_softcap: None,
                score_bias: None,
                sinks: None,
            }],
        };
        let mut a_in_dims = BTreeMap::new();
        a_in_dims.insert("S".into(), 2);
        a_in_dims.insert("D".into(), 2);
        let mut a_bufs = BTreeMap::new();
        a_bufs.insert("q".into(), f32_bytes(&[0.0, 0.0, 0.0, 0.0]));
        a_bufs.insert("k".into(), f32_bytes(&[0.0, 0.0, 0.0, 0.0]));
        a_bufs.insert("v".into(), f32_bytes(&[4.0, -2.0, -4.0, 2.0]));
        let a_out = eval_op_spec_with_magnitude(
            &attn_spec,
            &ConcreteInputs {
                dims: a_in_dims,
                raw_buffers: a_bufs,
                ..Default::default()
            },
        )
        .expect("eval attention with magnitude");
        assert_magnitude_dominates("o", &a_out["o"]);
        assert_magnitude_dominates("lse", &a_out["lse"]);
        // P = [0.5, 0.5] and V rows cancel: exact = 0, magnitude = 0.5*4 + 0.5*4 = 4.0 and 2.0.
        assert_eq!(a_out["o"].exact, vec![0.0, 0.0, 0.0, 0.0]);
        assert_eq!(a_out["o"].magnitude, vec![4.0, 2.0, 4.0, 2.0]);
        for (&ex, &mg) in a_out["lse"].exact.iter().zip(a_out["lse"].magnitude.iter()) {
            assert!((mg - ex.abs()).abs() < 1e-15);
        }

        // 2. CausalConv1d with cancelling taps, negative scale, and rolling state_inout.
        let mut conv_dims = BTreeMap::new();
        conv_dims.insert(
            "T".into(),
            DimBound {
                eq: Some(2),
                ..Default::default()
            },
        );
        conv_dims.insert(
            "H".into(),
            DimBound {
                eq: Some(2),
                ..Default::default()
            },
        );
        conv_dims.insert(
            "SLOTS".into(),
            DimBound {
                eq: Some(2),
                ..Default::default()
            },
        );
        let conv_spec = OpSpec {
            op_name: "mag_causal_conv1d".into(),
            dims: conv_dims,
            params: vec![
                buf_param("x", SpecDType::F32, &["T", "H"], BufferAccess::In),
                buf_param("w", SpecDType::F32, &["H", "3"], BufferAccess::In),
                buf_param(
                    "state",
                    SpecDType::F32,
                    &["SLOTS", "2", "H"],
                    BufferAccess::InOut,
                ),
                buf_param("slot_ids", SpecDType::U32, &["T"], BufferAccess::In),
                buf_param("positions", SpecDType::U32, &["T"], BufferAccess::In),
                buf_param("y", SpecDType::F32, &["T", "H"], BufferAccess::Out),
            ],
            numerics: default_numerics(),
            math: vec![TensorNode::CausalConv1d {
                out: "y".into(),
                state_inout: "state".into(),
                input: "x".into(),
                weight: "w".into(),
                slot_ids: "slot_ids".into(),
                positions: "positions".into(),
                window: 3,
                scale: -0.5,
                null_slot_id: 0,
            }],
        };
        let mut c_in_dims = BTreeMap::new();
        c_in_dims.insert("T".into(), 2);
        c_in_dims.insert("H".into(), 2);
        c_in_dims.insert("SLOTS".into(), 2);
        let mut c_bufs = BTreeMap::new();
        // Token 0 (slot 1, pos 2): x = [2.0, -3.0], state[slot 1] = [[1.0, 2.0], [-3.0, 1.0]].
        // w = [[1, 1, 1], [1, 1, 1]] -> ch0: 1*1 + 1*(-3) + 1*2 = 0.0 (mag 6.0 * 0.5 = 3.0).
        // ch1: 1*2 + 1*1 + 1*(-3) = 0.0 (mag 6.0 * 0.5 = 3.0).
        // Token 1 (slot 0 = null_slot_id, pos 0): x = [-4.0, 5.0], state untouched.
        c_bufs.insert("x".into(), f32_bytes(&[2.0, -3.0, -4.0, 5.0]));
        c_bufs.insert("w".into(), f32_bytes(&[1.0, 1.0, 1.0, 1.0, 1.0, 1.0]));
        c_bufs.insert(
            "state".into(),
            f32_bytes(&[
                9.0, -9.0, 8.0, -8.0, // slot 0 (null_slot_id)
                1.0, 2.0, -3.0, 1.0, // slot 1: hist 0 = [1, 2], hist 1 = [-3, 1]
            ]),
        );
        c_bufs.insert("slot_ids".into(), u32_bytes(&[1, 0]));
        c_bufs.insert("positions".into(), u32_bytes(&[2, 0]));
        let c_out = eval_op_spec_with_magnitude(
            &conv_spec,
            &ConcreteInputs {
                dims: c_in_dims,
                raw_buffers: c_bufs,
                ..Default::default()
            },
        )
        .expect("eval causal_conv1d with magnitude");
        assert_magnitude_dominates("y", &c_out["y"]);
        assert_magnitude_dominates("state", &c_out["state"]);
        assert_eq!(c_out["y"].exact, vec![0.0, 0.0, 2.0, -2.5]);
        assert_eq!(c_out["y"].magnitude, vec![3.0, 3.0, 2.0, 2.5]);
        // Slot 0 untouched; Slot 1 shifted to [[-3, 1], [2, -3]].
        assert_eq!(
            c_out["state"].exact,
            vec![9.0, -9.0, 8.0, -8.0, -3.0, 1.0, 2.0, -3.0]
        );
        assert_eq!(
            c_out["state"].magnitude,
            vec![9.0, 9.0, 8.0, 8.0, 3.0, 1.0, 2.0, 3.0]
        );

        // 3. Dequant (NVFP4 + tensor_scale) + Quantize round-trip.
        let mut dq_dims = BTreeMap::new();
        dq_dims.insert(
            "M".into(),
            DimBound {
                eq: Some(1),
                ..Default::default()
            },
        );
        dq_dims.insert(
            "K".into(),
            DimBound {
                eq: Some(16),
                ..Default::default()
            },
        );
        let dq_spec = OpSpec {
            op_name: "mag_dequant_quant".into(),
            dims: dq_dims,
            params: vec![
                buf_param(
                    "codes",
                    SpecDType::E2m1x2,
                    &["M", "K / 2"],
                    BufferAccess::In,
                ),
                buf_param(
                    "scales",
                    SpecDType::Ue4m3,
                    &["M", "K / 16"],
                    BufferAccess::In,
                ),
                buf_param("ts", SpecDType::F32, &["1"], BufferAccess::In),
                buf_param("deq", SpecDType::F32, &["M", "K"], BufferAccess::Out),
                buf_param("q_codes", SpecDType::E4m3, &["M", "K"], BufferAccess::Out),
                buf_param(
                    "q_scales",
                    SpecDType::Ue8m0,
                    &["M", "cdiv(K, 32)"],
                    BufferAccess::Out,
                ),
            ],
            numerics: default_numerics(),
            math: vec![
                TensorNode::Dequant {
                    out: "deq".into(),
                    codes: "codes".into(),
                    scales: "scales".into(),
                    format: BlockQuantFormat::Nvfp4Ue4m3B16,
                    tensor_scale: Some("ts".into()),
                },
                TensorNode::Quantize {
                    out_codes: "q_codes".into(),
                    out_scales: "q_scales".into(),
                    out_tensor_scale: None,
                    input: "deq".into(),
                    format: BlockQuantFormat::Mxfp8Ue8m0B32,
                },
            ],
        };
        let mut dq_in_dims = BTreeMap::new();
        dq_in_dims.insert("M".into(), 1);
        dq_in_dims.insert("K".into(), 16);
        // Each byte packs lo = +2.0 (nibble 0x4) and hi = -2.0 (nibble 0xc).
        let packed_byte =
            (f32_to_e2m1_rn_satfinite(2.0) & 0x0f) | ((f32_to_e2m1_rn_satfinite(-2.0) & 0x0f) << 4);
        let scale_byte = f32_to_ue4m3_rn_sat(1.5);
        let mut dq_bufs = BTreeMap::new();
        dq_bufs.insert("codes".into(), vec![packed_byte; 8]);
        dq_bufs.insert("scales".into(), vec![scale_byte; 1]);
        dq_bufs.insert("ts".into(), f32_bytes(&[-2.0]));
        let dq_out = eval_op_spec_with_magnitude(
            &dq_spec,
            &ConcreteInputs {
                dims: dq_in_dims,
                raw_buffers: dq_bufs,
                ..Default::default()
            },
        )
        .expect("eval dequant+quantize with magnitude");

        for (name, val) in &dq_out {
            assert_magnitude_dominates(name, val);
        }
        // code = ±2.0, scale = 1.5, ts = -2.0 => deq.exact alternates [-6.0, +6.0], mag = 6.0.
        for i in 0..16 {
            let expected = if i % 2 == 0 { -6.0 } else { 6.0 };
            assert_eq!(dq_out["deq"].exact[i], expected);
            assert_eq!(dq_out["deq"].magnitude[i], 6.0);
        }
        for (&ex, &mg) in dq_out["q_codes"]
            .exact
            .iter()
            .zip(dq_out["q_codes"].magnitude.iter())
        {
            assert!((mg - ex.abs()).abs() < 1e-15);
        }
        for (&ex, &mg) in dq_out["q_scales"]
            .exact
            .iter()
            .zip(dq_out["q_scales"].magnitude.iter())
        {
            assert!((mg - ex.abs()).abs() < 1e-15);
        }
    }
}
