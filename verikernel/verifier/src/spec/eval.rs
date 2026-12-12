//! Pure mathematical reference evaluator for `OpSpec` compositional pure-tensor DAGs.

use super::{
    BlockQuantFormat, BufferAccess, BufferElemInvariant, OpSpec, ParamSpec, PointwiseOp,
    ReduceKind, SpecDType, TensorNode,
};
use crate::sim::numerics::{
    bf16_to_f32, e2m1_to_f32, e4m3_to_f32, f16_to_f32, f32_to_bf16_rn, ue4m3_to_f32, ue8m0_to_f32,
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

#[derive(Clone, Debug)]
struct TensorVal {
    shape: Vec<usize>,
    data: Vec<f64>,
}

fn resolve_dim(expr: &str, dims: &BTreeMap<String, usize>) -> Result<usize, EvalError> {
    if let Ok(v) = expr.trim().parse::<usize>() {
        return Ok(v);
    }
    dims.get(expr.trim()).copied().ok_or_else(|| EvalError {
        message: format!("unresolved symbolic dim `{expr}`"),
    })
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

fn dequant_matrix(
    code_bytes: &[u8],
    scale_bytes: &[u8],
    rows: usize,
    k: usize,
    fmt: BlockQuantFormat,
    tensor_scale: f64,
) -> Result<Vec<f64>, EvalError> {
    let mut out = vec![0.0f64; rows * k];
    match fmt {
        BlockQuantFormat::Nvfp4Ue4m3B16 => {
            let packed_row = k.div_ceil(2);
            let scale_row = k.div_ceil(16);
            for r in 0..rows {
                for kk in 0..k {
                    let byte = get_u8(code_bytes, r * packed_row + kk / 2, "nvfp4 codes")?;
                    let nib = if kk % 2 == 0 {
                        byte & 0x0f
                    } else {
                        (byte >> 4) & 0x0f
                    };
                    let s_byte = get_u8(scale_bytes, r * scale_row + kk / 16, "nvfp4 scales")?;
                    out[r * k + kk] = f64::from(e2m1_to_f32(nib))
                        * f64::from(ue4m3_to_f32(s_byte))
                        * tensor_scale;
                }
            }
        }
        BlockQuantFormat::Mxfp8Ue8m0B32 => {
            let scale_row = k.div_ceil(32);
            for r in 0..rows {
                for kk in 0..k {
                    let byte = get_u8(code_bytes, r * k + kk, "mxfp8 codes")?;
                    let s_byte = get_u8(scale_bytes, r * scale_row + kk / 32, "mxfp8 scales")?;
                    out[r * k + kk] = f64::from(e4m3_to_f32(byte))
                        * f64::from(ue8m0_to_f32(s_byte))
                        * tensor_scale;
                }
            }
        }
    }
    Ok(out)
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

/// Evaluates `OpSpec.math` in exact `f64` precision on concrete inputs, returning named output tensors.
pub fn eval_op_spec(
    spec: &OpSpec,
    inputs: &ConcreteInputs,
) -> Result<BTreeMap<String, Vec<f64>>, EvalError> {
    spec.validate()
        .map_err(|e| EvalError { message: e.message })?;

    let mut env: BTreeMap<String, TensorVal> = BTreeMap::new();
    let mut param_shapes: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut param_dtypes: BTreeMap<String, SpecDType> = BTreeMap::new();

    for p in &spec.params {
        match p {
            ParamSpec::Buffer {
                name,
                dtype,
                shape,
                access,
                ..
            } => {
                let mut dims_vec = Vec::with_capacity(shape.len());
                for d in shape {
                    dims_vec.push(resolve_dim(d, &inputs.dims)?);
                }
                let elems: usize = dims_vec.iter().copied().product();
                param_shapes.insert(name.clone(), dims_vec.clone());
                param_dtypes.insert(name.clone(), *dtype);
                if matches!(access, BufferAccess::In | BufferAccess::InOut) {
                    let bytes = inputs.raw_buffers.get(name).ok_or_else(|| EvalError {
                        message: format!("missing input buffer `{name}`"),
                    })?;
                    if let Some(inv) = spec.effective_elem_invariant(name) {
                        validate_buffer_elem_invariant(name, bytes, *dtype, elems, inv)?;
                    }
                    let data = decode_buffer_f64(bytes, *dtype, elems)?;
                    let mut val_shape = dims_vec;
                    if *dtype == SpecDType::E2m1x2
                        && let Some(last) = val_shape.last_mut()
                    {
                        *last *= 2;
                    }
                    env.insert(
                        name.clone(),
                        TensorVal {
                            shape: val_shape,
                            data,
                        },
                    );
                }
            }
            ParamSpec::Scalar { name, .. } => {
                let v = if let Some(&f) = inputs.scalars_f64.get(name) {
                    f
                } else if let Some(&u) = inputs.scalars_u64.get(name) {
                    u as f64
                } else {
                    0.0
                };
                env.insert(
                    name.clone(),
                    TensorVal {
                        shape: vec![1],
                        data: vec![v],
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
                let first_name = in_names.first().ok_or_else(|| EvalError {
                    message: format!("pointwise `{out}` requires at least one input"),
                })?;
                let first = env
                    .get(first_name)
                    .ok_or_else(|| EvalError {
                        message: format!("unknown tensor `{first_name}`"),
                    })?
                    .clone();
                let mut result = vec![0.0f64; first.data.len()];
                match func {
                    PointwiseOp::Add
                    | PointwiseOp::Sub
                    | PointwiseOp::Mul
                    | PointwiseOp::Div
                    | PointwiseOp::Max
                    | PointwiseOp::Min => {
                        let second_name = in_names.get(1).ok_or_else(|| EvalError {
                            message: format!("binary pointwise `{out}` requires 2 inputs"),
                        })?;
                        let second = env.get(second_name).ok_or_else(|| EvalError {
                            message: format!("unknown tensor `{second_name}`"),
                        })?;
                        let n = first.data.len();
                        let m = second.data.len();
                        for (i, slot) in result.iter_mut().enumerate().take(n) {
                            let a = get_f64(&first.data, i, first_name)?;
                            let b = if m == n {
                                get_f64(&second.data, i, second_name)?
                            } else if m == 1 {
                                get_f64(&second.data, 0, second_name)?
                            } else if let Some(&last_dim) = first.shape.last()
                                && last_dim > 0
                            {
                                if m == last_dim {
                                    get_f64(&second.data, i % last_dim, second_name)?
                                } else {
                                    get_f64(&second.data, i / last_dim, second_name)?
                                }
                            } else {
                                return Err(EvalError {
                                    message: "incompatible broadcast shape".to_string(),
                                });
                            };
                            *slot = match func {
                                PointwiseOp::Add => a + b,
                                PointwiseOp::Sub => a - b,
                                PointwiseOp::Mul => a * b,
                                PointwiseOp::Div => a / b,
                                PointwiseOp::Max => a.max(b),
                                PointwiseOp::Min => a.min(b),
                                _ => a,
                            };
                        }
                    }
                    PointwiseOp::Rsqrt => {
                        for (dst, &x) in result.iter_mut().zip(&first.data) {
                            *dst = 1.0 / x.sqrt();
                        }
                    }
                    PointwiseOp::Exp => {
                        for (dst, &x) in result.iter_mut().zip(&first.data) {
                            *dst = x.exp();
                        }
                    }
                    PointwiseOp::Tanh => {
                        for (dst, &x) in result.iter_mut().zip(&first.data) {
                            *dst = x.tanh();
                        }
                    }
                    PointwiseOp::Silu => {
                        for (dst, &x) in result.iter_mut().zip(&first.data) {
                            *dst = x / (1.0 + (-x).exp());
                        }
                    }
                    PointwiseOp::CastBf16 => {
                        for (dst, &x) in result.iter_mut().zip(&first.data) {
                            *dst = f64::from(bf16_to_f32(f32_to_bf16_rn(x as f32)));
                        }
                    }
                    PointwiseOp::Softcap => {
                        let cap = const_f64.unwrap_or(30.0);
                        for (dst, &x) in result.iter_mut().zip(&first.data) {
                            *dst = (x / cap).tanh() * cap;
                        }
                    }
                    PointwiseOp::Scale => {
                        let s = const_f64.unwrap_or(1.0);
                        for (dst, &x) in result.iter_mut().zip(&first.data) {
                            *dst = x * s;
                        }
                    }
                }
                env.insert(
                    out.clone(),
                    TensorVal {
                        shape: first.shape,
                        data: result,
                    },
                );
            }
            TensorNode::Reduce {
                out,
                input,
                kind,
                eps,
            } => {
                let inp = env.get(input).ok_or_else(|| EvalError {
                    message: format!("unknown tensor `{input}`"),
                })?;
                let cols = (*inp.shape.last().unwrap_or(&1)).max(1);
                let rows = inp.data.len() / cols;
                let mut res = vec![0.0f64; rows];
                for (r, out_cell) in res.iter_mut().enumerate().take(rows) {
                    let row = inp
                        .data
                        .get(r * cols..(r + 1) * cols)
                        .ok_or_else(|| EvalError {
                            message: "reduce row slice OOB".to_string(),
                        })?;
                    *out_cell = match kind {
                        ReduceKind::Sum => row.iter().copied().sum(),
                        ReduceKind::Max => row.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                        ReduceKind::MeanSq => {
                            let ss: f64 = row.iter().map(|&v| v * v).sum();
                            ss / (cols as f64) + eps.unwrap_or(0.0)
                        }
                    };
                }
                env.insert(
                    out.clone(),
                    TensorVal {
                        shape: vec![rows],
                        data: res,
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
                let code_bytes = inputs.raw_buffers.get(codes).ok_or_else(|| EvalError {
                    message: format!("missing raw codes `{codes}`"),
                })?;
                let scale_bytes = inputs.raw_buffers.get(scales).ok_or_else(|| EvalError {
                    message: format!("missing raw scales `{scales}`"),
                })?;
                let sh = param_shapes.get(codes).ok_or_else(|| EvalError {
                    message: format!("missing shape for `{codes}`"),
                })?;
                let rows = sh.first().copied().unwrap_or(1);
                let raw_k = sh.get(1).copied().unwrap_or(1);
                let k = match format {
                    BlockQuantFormat::Nvfp4Ue4m3B16 => {
                        if param_dtypes.get(codes) == Some(&SpecDType::E2m1x2) {
                            raw_k * 2
                        } else {
                            raw_k
                        }
                    }
                    BlockQuantFormat::Mxfp8Ue8m0B32 => raw_k,
                };
                let t_scale = match tensor_scale {
                    Some(ts) => env
                        .get(ts)
                        .and_then(|t| t.data.first().copied())
                        .unwrap_or(1.0),
                    None => 1.0,
                };
                let data = dequant_matrix(code_bytes, scale_bytes, rows, k, *format, t_scale)?;
                env.insert(
                    out.clone(),
                    TensorVal {
                        shape: vec![rows, k],
                        data,
                    },
                );
            }
            TensorNode::Contract {
                out,
                lhs,
                rhs,
                transpose_rhs,
            } => {
                let lhs_t = env.get(lhs).ok_or_else(|| EvalError {
                    message: format!("unknown lhs `{lhs}`"),
                })?;
                let rhs_t = env.get(rhs).ok_or_else(|| EvalError {
                    message: format!("unknown rhs `{rhs}`"),
                })?;
                let (m, k) = match lhs_t.shape.as_slice() {
                    [m, k] => (*m, *k),
                    [k] => (1, *k),
                    _ => {
                        return Err(EvalError {
                            message: format!("Contract lhs `{lhs}` must be 1D or 2D"),
                        });
                    }
                };
                let (n, rhs_k) = match rhs_t.shape.as_slice() {
                    [r0, r1] if *transpose_rhs => (*r0, *r1),
                    [r0, r1] => (*r1, *r0),
                    _ => {
                        return Err(EvalError {
                            message: format!("Contract rhs `{rhs}` must be 2D"),
                        });
                    }
                };
                if rhs_k != k {
                    return Err(EvalError {
                        message: format!("Contract inner dim mismatch: lhs K={k}, rhs K={rhs_k}"),
                    });
                }
                let mut out_data = vec![0.0f64; m * n];
                for r in 0..m {
                    for c in 0..n {
                        let mut acc = 0.0f64;
                        for kk in 0..k {
                            let lv = get_f64(&lhs_t.data, r * k + kk, lhs)?;
                            let rv = if *transpose_rhs {
                                get_f64(&rhs_t.data, c * k + kk, rhs)?
                            } else {
                                get_f64(&rhs_t.data, kk * n + c, rhs)?
                            };
                            acc += lv * rv;
                        }
                        out_data[r * n + c] = acc;
                    }
                }
                env.insert(
                    out.clone(),
                    TensorVal {
                        shape: vec![m, n],
                        data: out_data,
                    },
                );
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
                let d = (*qt.shape.last().unwrap_or(&1)).max(1);
                let q_len = qt.data.len() / d;
                let kv_len = kt.data.len() / d;
                let segments: Vec<(usize, usize, usize, usize)> =
                    if let Some(cu_name) = varlen_cu_seqlens {
                        let cu = env.get(cu_name).ok_or_else(|| EvalError {
                            message: format!("unknown cu_seqlens `{cu_name}`"),
                        })?;
                        let mut segs = Vec::new();
                        for w in cu.data.windows(2) {
                            let s = w[0] as usize;
                            let e = w[1] as usize;
                            segs.push((s, e.min(q_len), s, e.min(kv_len)));
                        }
                        segs
                    } else {
                        vec![(0, q_len, 0, kv_len)]
                    };

                let mut out_data = vec![0.0f64; q_len * d];
                for (q_start, q_end, k_start, k_end) in segments {
                    let q_seg_len = q_end.saturating_sub(q_start);
                    let k_seg_len = k_end.saturating_sub(k_start);
                    let past_offset = k_seg_len.saturating_sub(q_seg_len);
                    for qi in q_start..q_end {
                        let q_pos = (qi - q_start) + past_offset;
                        let mut scores = Vec::new();
                        let mut k_indices = Vec::new();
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
                            scores.push(dot * *scale);
                            k_indices.push(ki);
                        }
                        if scores.is_empty() {
                            continue;
                        }
                        let m = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let exps: Vec<f64> = scores.iter().map(|&s| (s - m).exp()).collect();
                        let denom: f64 = exps.iter().copied().sum();
                        for dd in 0..d {
                            let mut acc = 0.0f64;
                            for (&ki, &w) in k_indices.iter().zip(exps.iter()) {
                                acc += (w / denom) * get_f64(&vt.data, ki * d + dd, v)?;
                            }
                            if let Some(slot) = out_data.get_mut(qi * d + dd) {
                                *slot = acc;
                            }
                        }
                    }
                }
                env.insert(
                    out.clone(),
                    TensorVal {
                        shape: qt.shape.clone(),
                        data: out_data,
                    },
                );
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

                let h = (*x.shape.last().unwrap_or(&1)).max(1);
                let tokens = x.data.len() / h;
                let n_slots = *state.shape.first().ok_or_else(|| EvalError {
                    message: format!("state buffer `{state_inout}` must have non-empty shape"),
                })?;
                let win = (*window as usize).max(1);
                let hist = win.saturating_sub(1);
                let mut out_data = vec![0.0f64; tokens * h];

                for t in 0..tokens {
                    let slot = get_f64(&slots.data, t, slot_ids)? as u32;
                    let p = get_f64(&pos.data, t, positions)? as usize;
                    for c in 0..h {
                        let cur_x = get_f64(&x.data, t * h + c, input)?;
                        let mut acc = get_f64(&w.data, c * win + hist, weight)? * cur_x;
                        if slot != *null_slot_id && (slot as usize) < n_slots {
                            let s_base = (slot as usize) * hist * h;
                            for k in 0..hist {
                                let valid_hist = p >= (hist - k);
                                let tap = if valid_hist {
                                    get_f64(&state.data, s_base + k * h + c, state_inout)?
                                } else {
                                    0.0
                                };
                                acc += get_f64(&w.data, c * win + k, weight)? * tap;
                            }
                            if hist > 0 {
                                for k in 0..(hist - 1) {
                                    let nxt = get_f64(
                                        &state.data,
                                        s_base + (k + 1) * h + c,
                                        state_inout,
                                    )?;
                                    if let Some(dst) = state.data.get_mut(s_base + k * h + c) {
                                        *dst = nxt;
                                    }
                                }
                                if let Some(dst) = state.data.get_mut(s_base + (hist - 1) * h + c) {
                                    *dst = cur_x;
                                }
                            }
                        }
                        if let Some(dst) = out_data.get_mut(t * h + c) {
                            *dst = acc * *scale;
                        }
                    }
                }
                env.insert(state_inout.clone(), state);
                env.insert(
                    out.clone(),
                    TensorVal {
                        shape: vec![tokens, h],
                        data: out_data,
                    },
                );
            }
            TensorNode::Gather {
                out,
                table,
                indices,
            } => {
                let tbl = env.get(table).ok_or_else(|| EvalError {
                    message: format!("unknown table `{table}`"),
                })?;
                let idx = env.get(indices).ok_or_else(|| EvalError {
                    message: format!("unknown indices `{indices}`"),
                })?;
                let row_w = (*tbl.shape.last().unwrap_or(&1)).max(1);
                let mut out_data = Vec::with_capacity(idx.data.len() * row_w);
                for &raw_i in &idx.data {
                    let row = raw_i as usize;
                    let slice = tbl
                        .data
                        .get(row * row_w..(row + 1) * row_w)
                        .ok_or_else(|| EvalError {
                            message: format!("Gather index {row} OOB"),
                        })?;
                    out_data.extend_from_slice(slice);
                }
                env.insert(
                    out.clone(),
                    TensorVal {
                        shape: vec![idx.data.len(), row_w],
                        data: out_data,
                    },
                );
            }
        }
    }

    let mut out_map = BTreeMap::new();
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
            out_map.insert(name.clone(), val.data.clone());
        }
    }
    Ok(out_map)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::{DimBound, NumericsMode, NumericsPolicy, SpecDType};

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
                ParamSpec::Buffer {
                    name: "x".into(),
                    dtype: SpecDType::F32,
                    shape: vec!["tokens".into(), "2".into()],
                    access: BufferAccess::In,
                    null_slot_protected: false,
                    elem_invariant: None,
                },
                ParamSpec::Buffer {
                    name: "w".into(),
                    dtype: SpecDType::F32,
                    shape: vec!["2".into(), "2".into()],
                    access: BufferAccess::In,
                    null_slot_protected: false,
                    elem_invariant: None,
                },
                ParamSpec::Buffer {
                    name: "state".into(),
                    dtype: SpecDType::F32,
                    shape: vec!["slots".into(), "2".into()],
                    access: BufferAccess::InOut,
                    null_slot_protected: true,
                    elem_invariant: None,
                },
                ParamSpec::Buffer {
                    name: "slot_ids".into(),
                    dtype: SpecDType::U32,
                    shape: vec!["tokens".into()],
                    access: BufferAccess::In,
                    null_slot_protected: false,
                    elem_invariant: None,
                },
                ParamSpec::Buffer {
                    name: "positions".into(),
                    dtype: SpecDType::U32,
                    shape: vec!["tokens".into()],
                    access: BufferAccess::In,
                    null_slot_protected: false,
                    elem_invariant: None,
                },
                ParamSpec::Buffer {
                    name: "y".into(),
                    dtype: SpecDType::F32,
                    shape: vec!["tokens".into(), "2".into()],
                    access: BufferAccess::Out,
                    null_slot_protected: false,
                    elem_invariant: None,
                },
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
            numerics: NumericsPolicy {
                mode: NumericsMode::ExactAlgebraic,
                min_acc_dtype: SpecDType::F32,
                require_finite: true,
            },
        };

        let f32_bytes =
            |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let u32_bytes =
            |vals: &[u32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };

        // tokens = 3:
        //  t=0: slot=0 (null), pos=2 -> ignores state[0] and preserves state[0]
        //  t=1: slot=5 (OOB >= slots=3), pos=2 -> ignores state and leaves all slots untouched
        //  t=2: slot=2 (active), pos=1 -> reads state[2] and updates state[2] = x[2]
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
        // Slot 0 and idle slot 1 untouched; slot 2 updated to x[2] = [5.0, 6.0].
        assert_eq!(st, &[100.0, 200.0, 7.0, 8.0, 5.0, 6.0]);
    }
}
