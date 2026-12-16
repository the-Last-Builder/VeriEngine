//! Pure mathematical N-D reference evaluator and byte-exact encoder for `OpSpec` compositional
//! pure-tensor DAGs.

use super::{
    BlockQuantFormat, BufferAccess, BufferElemInvariant, OpSpec, ParamSpec, PointwiseOp,
    ReduceKind, ScatterMode, ShapeDimExpr, SpecDType, TensorNode,
};
use crate::hw_numerics::{
    bf16_to_f32, cvt_f32x2_to_e2m1x2_rn_satfinite, e2m1_to_f32, e4m3_to_f32, e5m2_to_f32, erf_f64,
    f16_to_f32, f32_to_bf16_rn, f32_to_e2m1_rn_satfinite, f32_to_e4m3_rn_satfinite,
    f32_to_e5m2_rn_satfinite, f32_to_f16_rn, f32_to_ue4m3_rn_sat, f32_to_ue8m0_rp_satfinite,
    ue4m3_to_f32, ue8m0_to_f32,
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
    axis0_broadcast_1d: bool,
}

impl EvalTensor {
    fn standard(dims: Vec<usize>, data: Vec<f64>, mag: Vec<f64>) -> Self {
        Self {
            dims,
            data,
            mag,
            axis0_broadcast_1d: false,
        }
    }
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
    all_env: BTreeMap<String, Vec<f64>>,
    quantized_raw: BTreeMap<String, RawTensor>,
    param_dtypes: BTreeMap<String, SpecDType>,
    param_storage_elems: BTreeMap<String, usize>,
}

/// Complete stage evaluation result used by differential fusion equivalence checking.
pub(crate) struct EvalStageResult {
    pub outputs: BTreeMap<String, Vec<f64>>,
    pub all_tensors: BTreeMap<String, Vec<f64>>,
    pub encoded: BTreeMap<String, Vec<u8>>,
}

pub(crate) fn resolve_dim(expr: &str, dims: &BTreeMap<String, usize>) -> Result<usize, EvalError> {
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

pub(crate) fn decode_buffer_f64(
    bytes: &[u8],
    dtype: SpecDType,
    elems: usize,
) -> Result<Vec<f64>, EvalError> {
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
        SpecDType::E5m2 => {
            for i in 0..elems {
                out.push(f64::from(e5m2_to_f32(get_u8(bytes, i, "e5m2 buffer")?)));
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

pub(crate) fn encode_buffer_f64(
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
        SpecDType::E5m2 => {
            for &v in data {
                bytes.push(f32_to_e5m2_rn_satfinite(v as f32));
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
    axis0_broadcast_1d: bool,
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
        if max_rank == 2 && t.dims.len() == 1 && t.axis0_broadcast_1d {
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

    let axis0_broadcast_1d = if tensors.len() == 1 {
        tensors[0].axis0_broadcast_1d
    } else {
        max_rank == 1 && tensors.iter().any(|t| t.axis0_broadcast_1d)
    };

    Ok(BroadcastPlan {
        out_dims,
        in_strides: aligned_strides,
        axis0_broadcast_1d,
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

fn eval_op_spec_internal(
    spec: &OpSpec,
    inputs: &ConcreteInputs,
    f64_overrides: Option<&BTreeMap<String, Vec<f64>>>,
    capture_all_env: bool,
) -> Result<EvalOutputs, EvalError> {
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
                    let mut val_dims = dims_vec.clone();
                    if *dtype == SpecDType::E2m1x2
                        && let Some(last) = val_dims.last_mut()
                    {
                        *last *= 2;
                    }
                    let logical_elems: usize =
                        val_dims.iter().copied().try_fold(1usize, |acc, d| {
                            acc.checked_mul(d).ok_or_else(|| EvalError {
                                message: format!("buffer `{name}` logical element count overflow"),
                            })
                        })?;
                    let data = if let Some(override_vals) = f64_overrides.and_then(|m| m.get(name))
                    {
                        if override_vals.len() != logical_elems {
                            return Err(EvalError {
                                message: format!(
                                    "f64 override for buffer `{name}` has length {}, expected {logical_elems}",
                                    override_vals.len()
                                ),
                            });
                        }
                        if let Some(bytes) = inputs.raw_buffers.get(name) {
                            raw_env.insert(
                                name.clone(),
                                RawTensor {
                                    dtype: *dtype,
                                    bytes: bytes.clone(),
                                },
                            );
                        }
                        override_vals.clone()
                    } else {
                        let bytes = inputs.raw_buffers.get(name).ok_or_else(|| EvalError {
                            message: format!("missing input buffer `{name}`"),
                        })?;
                        if let Some(inv) = spec.effective_elem_invariant(name) {
                            validate_buffer_elem_invariant(name, bytes, *dtype, elems, inv)?;
                        }
                        raw_env.insert(
                            name.clone(),
                            RawTensor {
                                dtype: *dtype,
                                bytes: bytes.clone(),
                            },
                        );
                        decode_buffer_f64(bytes, *dtype, elems)?
                    };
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
                    let mag = abs_vec(&data);
                    env.insert(name.clone(), EvalTensor::standard(val_dims, data, mag));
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
                    EvalTensor::standard(vec![1], vec![v], vec![v.abs()]),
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
                        axis0_broadcast_1d: plan.axis0_broadcast_1d,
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
                let (out_dims, axis0_broadcast_1d) = if *keepdims {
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
                        axis0_broadcast_1d,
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
                    EvalTensor::standard(out_dims, out_data, out_mag),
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
                        EvalTensor::standard(out_dims, out_data, out_mag),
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
                        let lb_t = EvalTensor::standard(
                            if l_batch.is_empty() {
                                vec![1]
                            } else {
                                l_batch.to_vec()
                            },
                            Vec::new(),
                            Vec::new(),
                        );
                        let rb_t = EvalTensor::standard(
                            if r_batch.is_empty() {
                                vec![1]
                            } else {
                                r_batch.to_vec()
                            },
                            Vec::new(),
                            Vec::new(),
                        );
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
                        EvalTensor::standard(out_dims, out_data, out_mag),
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
                        EvalTensor::standard(out_dims, out_data, out_mag),
                    );
                    if let Some(lse_name) = out_lse {
                        let lse_mag = abs_vec(&lse_data);
                        env.insert(
                            lse_name.clone(),
                            EvalTensor::standard(lse_dims, lse_data, lse_mag),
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
                                EvalTensor::standard(vec![q_len, d_v], out_data, out_mag),
                            );
                            if let Some(lse_name) = out_lse {
                                let lse_mag = abs_vec(&lse_data);
                                env.insert(
                                    lse_name.clone(),
                                    EvalTensor::standard(vec![q_len], lse_data, lse_mag),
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
                                EvalTensor::standard(vec![t_q, h_q, d_v], out_data, out_mag),
                            );
                            if let Some(lse_name) = out_lse {
                                let lse_mag = abs_vec(&lse_data);
                                env.insert(
                                    lse_name.clone(),
                                    EvalTensor::standard(vec![t_q, h_q], lse_data, lse_mag),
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
                                EvalTensor::standard(
                                    vec![b_count, h_q, s_q, d_v],
                                    out_data,
                                    out_mag,
                                ),
                            );
                            if let Some(lse_name) = out_lse {
                                let lse_mag = abs_vec(&lse_data);
                                env.insert(
                                    lse_name.clone(),
                                    EvalTensor::standard(
                                        vec![b_count, h_q, s_q],
                                        lse_data,
                                        lse_mag,
                                    ),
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
                    EvalTensor::standard(vec![tokens, h], out_data, out_mag),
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
                    EvalTensor::standard(out_dims, out_data, out_mag),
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
                    EvalTensor::standard(new_dims, inp.data.clone(), inp.mag.clone()),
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
                    EvalTensor::standard(out_dims, out_data, out_mag),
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
                    EvalTensor::standard(out_dims, out_data, out_mag),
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
                    EvalTensor::standard(out_dims, out_data, out_mag),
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
                let vals_broadcast_compat = val_t.dims.len() == expected_val_dims.len()
                    && val_t
                        .dims
                        .iter()
                        .zip(expected_val_dims.iter())
                        .all(|(&vd, &ed)| vd == ed || vd == 1);
                if !vals_broadcast_compat {
                    return Err(EvalError {
                        message: format!(
                            "Scatter `{out}` values shape {:?} incompatible with expected {:?}",
                            val_t.dims, expected_val_dims
                        ),
                    });
                }

                // Precompute broadcast-aware row-major strides for `val_t`.
                let mut val_strides = vec![0usize; val_t.dims.len()];
                let mut running = 1usize;
                for d in (0..val_t.dims.len()).rev() {
                    if val_t.dims[d] == 1 {
                        val_strides[d] = 0;
                    } else {
                        val_strides[d] = running;
                        running *= val_t.dims[d];
                    }
                }
                let mut exp_strides = vec![1usize; expected_val_dims.len()];
                let mut exp_run = 1usize;
                for d in (0..expected_val_dims.len()).rev() {
                    exp_strides[d] = exp_run;
                    exp_run *= expected_val_dims[d];
                }
                let map_val_idx = |logical_flat: usize| -> usize {
                    if val_t.dims == expected_val_dims {
                        return logical_flat;
                    }
                    let mut rem = logical_flat;
                    let mut phys = 0usize;
                    for d in 0..expected_val_dims.len() {
                        let c = rem / exp_strides[d];
                        rem %= exp_strides[d];
                        phys += c * val_strides[d];
                    }
                    phys
                };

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
                                let src_pos = map_val_idx(src_base + ii);
                                let v = get_f64(&val_t.data, src_pos, values)?;
                                let vm = get_f64(&val_t.mag, src_pos, values)?;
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
                    EvalTensor::standard(out_dims, out_data, out_mag),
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
                        EvalTensor::standard(out_dims.clone(), vals_data, vals_mag),
                    );
                }
                if let Some(i_name) = out_indices {
                    let idxs_mag = abs_vec(&idxs_data);
                    env.insert(
                        i_name.clone(),
                        EvalTensor::standard(out_dims, idxs_data, idxs_mag),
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
                            EvalTensor::standard(inp.dims.clone(), code_f64, code_mag),
                        );
                        env.insert(
                            out_scales.clone(),
                            EvalTensor::standard(scale_dims, scale_f64, scale_mag),
                        );
                        if let Some(ts_name) = out_tensor_scale {
                            let mut ts_dims = inp.dims.clone();
                            if let Some(last) = ts_dims.last_mut() {
                                *last = 1;
                            }
                            let ts_mag = abs_vec(&ts_f64);
                            env.insert(
                                ts_name.clone(),
                                EvalTensor::standard(ts_dims, ts_f64, ts_mag),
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
                            EvalTensor::standard(inp.dims.clone(), code_f64, code_mag),
                        );
                        env.insert(
                            out_scales.clone(),
                            EvalTensor::standard(scale_dims, scale_f64, scale_mag),
                        );
                        if let Some(ts_name) = out_tensor_scale {
                            let mut ts_dims = inp.dims.clone();
                            if let Some(last) = ts_dims.last_mut() {
                                *last = 1;
                            }
                            let ts_mag = abs_vec(&ts_f64);
                            env.insert(
                                ts_name.clone(),
                                EvalTensor::standard(ts_dims, ts_f64, ts_mag),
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
            shape,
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
            // Replicate leading size-1 broadcast axis `[1, d_1, ...]` to declared `[W, d_1, ...]`.
            let decl_dims: Vec<usize> = shape
                .iter()
                .map(|d| resolve_dim(d, &inputs.dims))
                .collect::<Result<_, _>>()?;
            let final_val = if val.dims.len() == decl_dims.len()
                && val.dims.len() >= 2
                && val.dims[0] == 1
                && decl_dims[0] > 1
                && val.dims[1..] == decl_dims[1..]
            {
                let reps = decl_dims[0];
                let mut b_data = Vec::with_capacity(val.data.len() * reps);
                let mut b_mag = Vec::with_capacity(val.mag.len() * reps);
                for _ in 0..reps {
                    b_data.extend_from_slice(&val.data);
                    b_mag.extend_from_slice(&val.mag);
                }
                EvalTensor::standard(decl_dims, b_data, b_mag)
            } else {
                val.clone()
            };
            tensors.insert(name.clone(), final_val);
        }
    }

    let all_env = if capture_all_env {
        env.into_iter().map(|(k, v)| (k, v.data)).collect()
    } else {
        BTreeMap::new()
    };

    Ok(EvalOutputs {
        tensors,
        all_env,
        quantized_raw,
        param_dtypes,
        param_storage_elems,
    })
}

fn encode_eval_outputs(out: &EvalOutputs) -> Result<BTreeMap<String, Vec<u8>>, EvalError> {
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

/// Evaluates one component stage with optional exact `f64` input overrides, returning output
/// tensors, all named intermediate tensors, and encoded output bytes.
pub(crate) fn eval_op_spec_stage(
    spec: &OpSpec,
    inputs: &ConcreteInputs,
    f64_overrides: &BTreeMap<String, Vec<f64>>,
) -> Result<EvalStageResult, EvalError> {
    let out = eval_op_spec_internal(spec, inputs, Some(f64_overrides), true)?;
    let encoded = encode_eval_outputs(&out)?;
    let outputs = out.tensors.into_iter().map(|(k, v)| (k, v.data)).collect();
    Ok(EvalStageResult {
        outputs,
        all_tensors: out.all_env,
        encoded,
    })
}

/// Evaluates `OpSpec.math` in exact `f64` precision on concrete inputs, returning named output tensors.
pub fn eval_op_spec(
    spec: &OpSpec,
    inputs: &ConcreteInputs,
) -> Result<BTreeMap<String, Vec<f64>>, EvalError> {
    let out = eval_op_spec_internal(spec, inputs, None, false)?;
    Ok(out.tensors.into_iter().map(|(k, v)| (k, v.data)).collect())
}

/// Evaluates `OpSpec.math` in exact `f64` precision on concrete inputs, returning both exact
/// output values and cancellation-free term magnitudes (`|exact[i]| <= magnitude[i]` when finite).
pub fn eval_op_spec_with_magnitude(
    spec: &OpSpec,
    inputs: &ConcreteInputs,
) -> Result<BTreeMap<String, EvalOutputWithMagnitude>, EvalError> {
    let out = eval_op_spec_internal(spec, inputs, None, false)?;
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
    let out = eval_op_spec_internal(spec, inputs, None, false)?;
    encode_eval_outputs(&out)
}
