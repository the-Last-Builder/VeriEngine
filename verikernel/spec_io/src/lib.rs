//! Immutable compositional-DAG `OpSpec`, symbolic `ShapeDimExpr`, and optimizer-owned `LaunchBinding`.
//!
//! Directed dyadic conversions interpret an `f64` as its shortest round-trip decimal.
//! An `f64` cannot distinguish longer JSON spellings that round to the same value; checking
//! refinement against an arbitrary original literal requires retaining its source digits.

#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::todo,
        clippy::unimplemented,
        clippy::dbg_macro,
        clippy::print_stdout,
    )
)]

mod dyadic;
mod expr;
mod lower;
mod validate;

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use verikernel_spec_model::{SwizzleKind, TargetArch};

pub use dyadic::{
    dy_to_f64_directed, f64_to_dy_exact, f64_to_dy_round_down, f64_to_dy_round_neg_inf,
    f64_to_dy_round_up,
};
pub use expr::{ShapeDimExpr, normalize_axis};
pub use lower::{
    LaunchParam, LaunchParamKind, LaunchShared, LaunchSharedKind, LoweringTables,
    lower_launch_to_core, lower_op_spec_to_core,
};
pub use validate::SpecError;

/// Immutable mathematical and framing specification owned by the operator author.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpSpec {
    pub op_name: String,
    #[serde(default)]
    pub dims: BTreeMap<String, DimBound>,
    pub params: Vec<ParamSpec>,
    pub numerics: NumericsPolicy,
    /// Acyclic compositional DAG of pure tensor primitives defining the operator's mathematical semantics.
    pub math: Vec<MathOp>,
}

/// Symbolic dimension precondition on a named dimension (`min`, `max`, `eq`, `multiple_of`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DimBound {
    pub min: Option<u64>,
    pub max: Option<u64>,
    pub eq: Option<u64>,
    pub multiple_of: Option<u64>,
}

impl DimBound {
    /// First and last admissible values, including divisibility and equality.
    /// Interior values must still satisfy `multiple_of`.
    pub fn admissible_bounds(&self) -> Option<(u64, u64)> {
        let step = self.multiple_of.unwrap_or(1);
        if step == 0 {
            return None;
        }
        let min = self.min.unwrap_or(0).max(self.eq.unwrap_or(0));
        let max = self
            .max
            .unwrap_or(u64::MAX)
            .min(self.eq.unwrap_or(u64::MAX));
        let first = min.checked_next_multiple_of(step)?;
        let last = max - max % step;
        (first <= last).then_some((first, last))
    }
}

/// Element storage data type in `OpSpec`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpecDType {
    U8,
    U16,
    U32,
    I32,
    U64,
    F16,
    Bf16,
    F32,
    E4m3,
    E5m2,
    E2m1x2,
    Ue4m3,
    Ue8m0,
}

impl SpecDType {
    pub fn elem_bytes(self) -> u32 {
        match self {
            Self::U8 | Self::E4m3 | Self::E5m2 | Self::E2m1x2 | Self::Ue4m3 | Self::Ue8m0 => 1,
            Self::U16 | Self::F16 | Self::Bf16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 => 8,
        }
    }

    /// Returns `true` for floating-point and quantized storage dtypes (excluding integer types).
    pub fn is_float_or_quant(self) -> bool {
        matches!(
            self,
            Self::F16
                | Self::Bf16
                | Self::F32
                | Self::E4m3
                | Self::E5m2
                | Self::E2m1x2
                | Self::Ue4m3
                | Self::Ue8m0
        )
    }

    /// Exact finite upper limit representable by this storage dtype as `f64`.
    pub fn max_finite_f64(self) -> Option<f64> {
        match self {
            Self::F32 => Some(f64::from(f32::MAX)),
            Self::F16 => Some(65_504.0),
            Self::Bf16 => Some(f64::from(f32::from_bits(0x7f7f_0000))),
            Self::E4m3 | Self::Ue4m3 => Some(448.0),
            Self::E5m2 => Some(57_344.0),
            Self::E2m1x2 => Some(6.0),
            // `ue8m0` max finite encoding is 0xfe -> 2^(254 - 127) = 2^127.
            Self::Ue8m0 => Some(f64::from(f32::from_bits(0x7f00_0000))),
            Self::U8 => Some(f64::from(u8::MAX)),
            Self::U16 => Some(f64::from(u16::MAX)),
            Self::U32 => Some(f64::from(u32::MAX)),
            Self::I32 => Some(f64::from(i32::MAX)),
            Self::U64 => Some(u64::MAX as f64),
        }
    }

    /// Exact finite lower limit representable by this storage dtype as `f64`.
    pub fn min_finite_f64(self) -> Option<f64> {
        match self {
            Self::F32 => Some(-f64::from(f32::MAX)),
            Self::F16 => Some(-65_504.0),
            Self::Bf16 => Some(-f64::from(f32::from_bits(0x7f7f_0000))),
            Self::E4m3 => Some(-448.0),
            Self::E5m2 => Some(-57_344.0),
            Self::E2m1x2 => Some(-6.0),
            Self::Ue4m3 | Self::U8 | Self::U16 | Self::U32 | Self::U64 => Some(0.0),
            // `ue8m0` min finite encoding is 0x00 -> 2^-127 (f32 subnormal 0x0040_0000).
            Self::Ue8m0 => Some(f64::from(f32::from_bits(0x0040_0000))),
            Self::I32 => Some(f64::from(i32::MIN)),
        }
    }
}

/// Closed finite element/scalar value precondition `[min, max]` (`min <= x <= max`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ValueRange {
    pub min: f64,
    pub max: f64,
}

/// Reference magnitude multiplied by `rel_tol` in `|hw - exact| <= abs_tol + rel_tol * scale`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToleranceScale {
    /// Standard elementwise bound: `scale = |exact|`.
    #[default]
    Exact,
    /// Cancellation-safe magnitude bound: `scale` is the cancellation-free term magnitude.
    Magnitude,
}

impl ToleranceScale {
    fn is_default(&self) -> bool {
        matches!(self, Self::Exact)
    }
}

/// Quantitative floating-point output error contract (`|hw - exact| <= abs_tol + rel_tol * scale`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ErrorTolerance {
    #[serde(default)]
    pub abs_tol: f64,
    #[serde(default)]
    pub rel_tol: f64,
    #[serde(default, skip_serializing_if = "ToleranceScale::is_default")]
    pub scale: ToleranceScale,
}

/// Buffer access mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BufferAccess {
    In,
    Out,
    InOut,
}

/// Element-level uniqueness precondition on an immutable `in` integer index buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[serde(deny_unknown_fields)]
pub enum BufferElemInvariant {
    /// All elements are pairwise distinct (`i != j => buf[i] != buf[j]`).
    Unique,
    /// All elements not equal to `value` are pairwise distinct
    /// (`i != j && buf[i] != value && buf[j] != value => buf[i] != buf[j]`).
    UniqueExcept {
        #[serde(default)]
        value: i64,
    },
}

/// Operator parameter declaration (`buffer` or `scalar`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[serde(deny_unknown_fields)]
pub enum ParamSpec {
    Buffer {
        name: String,
        dtype: SpecDType,
        /// Symbolic shape expressions (e.g. `["tokens", "hidden"]`, `["M", "K / 2"]`).
        shape: Vec<String>,
        access: BufferAccess,
        /// When true, writes targeting `slot_id == 0` on the outermost dimension are forbidden.
        #[serde(default)]
        null_slot_protected: bool,
        /// Optional element uniqueness invariant on immutable `in` integer index buffers.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        elem_invariant: Option<BufferElemInvariant>,
        /// Optional closed finite input element value precondition `[min, max]`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        value_range: Option<ValueRange>,
        /// Optional per-buffer floating-point output error tolerance overriding `numerics.tolerance`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tolerance: Option<ErrorTolerance>,
    },
    Scalar {
        name: String,
        dtype: SpecDType,
        #[serde(default)]
        binds_dim: Option<String>,
        #[serde(default)]
        positive: bool,
        /// Optional closed finite scalar value precondition `[min, max]`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        value_range: Option<ValueRange>,
    },
}

impl ParamSpec {
    pub fn name(&self) -> &str {
        match self {
            Self::Buffer { name, .. } | Self::Scalar { name, .. } => name,
        }
    }
}

/// Numerical equivalence and safety policy for an operator.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NumericsPolicy {
    pub mode: NumericsMode,
    /// Minimum floating-point accumulator precision (`f16` or `f32`).
    pub min_acc_dtype: SpecDType,
    #[serde(default = "default_true")]
    pub require_finite: bool,
    /// Optional default floating-point output error tolerance for `out`/`in_out` float buffers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance: Option<ErrorTolerance>,
}

fn default_true() -> bool {
    true
}

fn default_last_axis() -> isize {
    -1
}

fn is_false(b: &bool) -> bool {
    !*b
}

fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}

fn is_zero_isize(v: &isize) -> bool {
    *v == 0
}

fn is_default_scatter_mode(m: &ScatterMode) -> bool {
    *m == ScatterMode::Write
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NumericsMode {
    ExactBitwise,
    ExactAlgebraic,
}

/// Elementwise algebraic operator inside `MathOp::Pointwise`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PointwiseOp {
    Add,
    Sub,
    Mul,
    Div,
    Rsqrt,
    Exp,
    Tanh,
    Silu,
    Max,
    Min,
    CastBf16,
    Softcap,
    Scale,
    Neg,
    Abs,
    Sqrt,
    Log,
    Sin,
    Cos,
    Sigmoid,
    Gelu,
    CastF16,
    CastF32,
    FloorDiv,
    Mod,
    Where,
    CmpEq,
    CmpLt,
    CmpLe,
}

/// Reduction kind inside `MathOp::Reduce`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReduceKind {
    Sum,
    Max,
    MeanSq,
    Min,
    AbsMax,
}

/// Update mode for `MathOp::Scatter`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScatterMode {
    #[default]
    Write,
    Add,
}

/// Named output port classification for multi-output `MathOp`s.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputPort {
    Primary,
    Indices,
    Scales,
    TensorScale,
    Lse,
}

/// Block-scaled quantization format for `MathOp::Dequant` and `MathOp::Quantize`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockQuantFormat {
    /// NVFP4 `e2m1` (2 elems/byte) with `ue4m3` scale per 16 elements + optional tensor scale.
    Nvfp4Ue4m3B16,
    /// MXFP8 `e4m3` (1 elem/byte) with `ue8m0` scale per 32 elements (`raw=0 -> 2^-127`).
    Mxfp8Ue8m0B32,
}

/// Compositional pure-tensor DAG primitives defining `OpSpec.math`.
/// Quantized matrix products compose `Dequant` -> `Contract` without duplicating dequantization.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
#[serde(deny_unknown_fields)]
pub enum MathOp {
    Pointwise {
        out: String,
        func: PointwiseOp,
        inputs: Vec<String>,
        #[serde(default)]
        const_f64: Option<f64>,
    },
    Reduce {
        out: String,
        input: String,
        kind: ReduceKind,
        #[serde(default)]
        eps: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        axis: Option<isize>,
        #[serde(default, skip_serializing_if = "is_false")]
        keepdims: bool,
    },
    /// N-D batched or grouped/indexed matrix contraction `out = lhs @ rhs` (or `lhs @ rhs^T` when
    /// `transpose_rhs == true`).
    Contract {
        out: String,
        lhs: String,
        rhs: String,
        #[serde(default)]
        transpose_rhs: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        lhs_index: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        rhs_index: Option<String>,
    },
    Dequant {
        out: String,
        codes: String,
        scales: String,
        format: BlockQuantFormat,
        #[serde(default)]
        tensor_scale: Option<String>,
    },
    /// Scaled dot-product attention supporting 2D, 3D GQA, 4D batched, paged KV, causal/SWA masks,
    /// softcap, additive bias, attention sinks, and optional log-sum-exp output.
    Attention {
        out: String,
        q: String,
        k: String,
        v: String,
        scale: f64,
        #[serde(default)]
        causal: bool,
        #[serde(default)]
        swa_window: Option<u32>,
        #[serde(default)]
        varlen_cu_seqlens: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        out_lse: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        page_table: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        kv_lens: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        score_softcap: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        score_bias: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sinks: Option<String>,
    },
    /// Chunked WY recurrence with a persistent state per sequence.
    ChunkedWy {
        out: String,
        state_inout: String,
        u: String,
        w: String,
        q: String,
        a: String,
        k_tail_t: String,
        p: String,
        decay: String,
        seq_starts: String,
        seq_counts: String,
    },
    /// Stateful 1D causal convolution over per-slot rolling history (`null_slot_id` state untouched).
    CausalConv1d {
        out: String,
        state_inout: String,
        input: String,
        weight: String,
        slot_ids: String,
        positions: String,
        window: u32,
        scale: f64,
        #[serde(default)]
        null_slot_id: u32,
    },
    Gather {
        out: String,
        table: String,
        indices: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        axis: Option<isize>,
        #[serde(default, skip_serializing_if = "is_zero_usize")]
        batch_dims: usize,
    },
    Reshape {
        out: String,
        input: String,
        shape: Vec<String>,
    },
    Transpose {
        out: String,
        input: String,
        perm: Vec<usize>,
    },
    Slice {
        out: String,
        input: String,
        #[serde(default, skip_serializing_if = "is_zero_isize")]
        axis: isize,
        start: String,
        end: String,
    },
    Concat {
        out: String,
        inputs: Vec<String>,
        #[serde(default, skip_serializing_if = "is_zero_isize")]
        axis: isize,
    },
    Scatter {
        out: String,
        base: String,
        indices: String,
        values: String,
        #[serde(default, skip_serializing_if = "is_zero_isize")]
        axis: isize,
        #[serde(default, skip_serializing_if = "is_zero_usize")]
        batch_dims: usize,
        #[serde(default, skip_serializing_if = "is_default_scatter_mode")]
        mode: ScatterMode,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        null_index: Option<i64>,
    },
    TopK {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        out_values: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        out_indices: Option<String>,
        input: String,
        k: String,
        #[serde(default = "default_last_axis")]
        axis: isize,
        #[serde(default = "default_true")]
        largest: bool,
    },
    Quantize {
        out_codes: String,
        out_scales: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        out_tensor_scale: Option<String>,
        input: String,
        format: BlockQuantFormat,
    },
}

impl MathOp {
    /// Returns every `(output_name, OutputPort)` produced by this node in deterministic order.
    pub fn output_ports(&self) -> Vec<(&str, OutputPort)> {
        match self {
            Self::Pointwise { out, .. }
            | Self::Reduce { out, .. }
            | Self::Contract { out, .. }
            | Self::Dequant { out, .. }
            | Self::ChunkedWy { out, .. }
            | Self::CausalConv1d { out, .. }
            | Self::Gather { out, .. }
            | Self::Reshape { out, .. }
            | Self::Transpose { out, .. }
            | Self::Slice { out, .. }
            | Self::Concat { out, .. }
            | Self::Scatter { out, .. } => vec![(out.as_str(), OutputPort::Primary)],
            Self::Attention { out, out_lse, .. } => {
                let mut ports = vec![(out.as_str(), OutputPort::Primary)];
                if let Some(lse) = out_lse {
                    ports.push((lse.as_str(), OutputPort::Lse));
                }
                ports
            }
            Self::TopK {
                out_values,
                out_indices,
                ..
            } => {
                let mut ports = Vec::new();
                if let Some(vals) = out_values {
                    ports.push((vals.as_str(), OutputPort::Primary));
                }
                if let Some(idxs) = out_indices {
                    ports.push((idxs.as_str(), OutputPort::Indices));
                }
                ports
            }
            Self::Quantize {
                out_codes,
                out_scales,
                out_tensor_scale,
                ..
            } => {
                let mut ports = vec![
                    (out_codes.as_str(), OutputPort::Primary),
                    (out_scales.as_str(), OutputPort::Scales),
                ];
                if let Some(ts) = out_tensor_scale {
                    ports.push((ts.as_str(), OutputPort::TensorScale));
                }
                ports
            }
        }
    }

    /// Returns every output tensor name produced by this node.
    pub fn output_names(&self) -> Vec<&str> {
        self.output_ports()
            .into_iter()
            .map(|(name, _)| name)
            .collect()
    }

    /// Returns every tensor name referenced as an input by this node (including `Scatter.base`).
    pub fn input_names(&self) -> Vec<&str> {
        match self {
            Self::Pointwise { inputs, .. } | Self::Concat { inputs, .. } => {
                inputs.iter().map(String::as_str).collect()
            }
            Self::Reduce { input, .. }
            | Self::Reshape { input, .. }
            | Self::Transpose { input, .. }
            | Self::Slice { input, .. }
            | Self::TopK { input, .. }
            | Self::Quantize { input, .. } => vec![input.as_str()],
            Self::Contract {
                lhs,
                rhs,
                lhs_index,
                rhs_index,
                ..
            } => {
                let mut v = vec![lhs.as_str(), rhs.as_str()];
                if let Some(li) = lhs_index {
                    v.push(li.as_str());
                }
                if let Some(ri) = rhs_index {
                    v.push(ri.as_str());
                }
                v
            }
            Self::Dequant {
                codes,
                scales,
                tensor_scale,
                ..
            } => {
                let mut v = vec![codes.as_str(), scales.as_str()];
                if let Some(ts) = tensor_scale {
                    v.push(ts.as_str());
                }
                v
            }
            Self::Attention {
                q,
                k,
                v,
                varlen_cu_seqlens,
                page_table,
                kv_lens,
                score_bias,
                sinks,
                ..
            } => {
                let mut ins = vec![q.as_str(), k.as_str(), v.as_str()];
                if let Some(cu) = varlen_cu_seqlens {
                    ins.push(cu.as_str());
                }
                if let Some(pt) = page_table {
                    ins.push(pt.as_str());
                }
                if let Some(kl) = kv_lens {
                    ins.push(kl.as_str());
                }
                if let Some(sb) = score_bias {
                    ins.push(sb.as_str());
                }
                if let Some(snk) = sinks {
                    ins.push(snk.as_str());
                }
                ins
            }
            Self::ChunkedWy {
                state_inout,
                u,
                w,
                q,
                a,
                k_tail_t,
                p,
                decay,
                seq_starts,
                seq_counts,
                ..
            } => vec![
                state_inout,
                u,
                w,
                q,
                a,
                k_tail_t,
                p,
                decay,
                seq_starts,
                seq_counts,
            ],
            Self::CausalConv1d {
                state_inout,
                input,
                weight,
                slot_ids,
                positions,
                ..
            } => vec![
                state_inout.as_str(),
                input.as_str(),
                weight.as_str(),
                slot_ids.as_str(),
                positions.as_str(),
            ],
            Self::Gather { table, indices, .. } => vec![table.as_str(), indices.as_str()],
            Self::Scatter {
                base,
                indices,
                values,
                ..
            } => vec![base.as_str(), indices.as_str(), values.as_str()],
        }
    }

    /// Returns every input tensor name that a PTX implementation is required to read from memory
    /// (omits `Scatter.base` when an in-place `Scatter` writes directly into `out == base`).
    pub fn read_input_names(&self) -> Vec<&str> {
        match self {
            Self::Scatter {
                out,
                base,
                indices,
                values,
                ..
            } => {
                let mut refs = vec![indices.as_str(), values.as_str()];
                if base != out {
                    refs.push(base.as_str());
                }
                refs
            }
            _ => self.input_names(),
        }
    }
}

/// TMA shared-memory swizzle mode declared in a `CUtensorMap` descriptor binding.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TensorMapSwizzle {
    #[default]
    None,
    B32,
    B64,
    B128,
}

/// Validated constant tile geometry for a tensor map.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TmaTileGeometry {
    pub rank: usize,
    pub elem_bytes: u32,
    pub box_dims: Vec<u32>,
    pub elem_strides: Vec<u32>,
    pub axis_counts: Vec<u32>,
    pub inner_bytes: u32,
    pub tile_bytes: u32,
    pub swizzle_align_bytes: u32,
}

impl TensorMapSwizzle {
    pub fn to_core_swizzle(self) -> SwizzleKind {
        match self {
            Self::None => SwizzleKind::Linear,
            Self::B32 => SwizzleKind::Xor32B,
            Self::B64 => SwizzleKind::Xor64B,
            Self::B128 => SwizzleKind::Xor128B,
        }
    }

    /// Required shared-memory base alignment in bytes (`16` for `None`, `32`/`64`/`128` for XOR swizzles).
    pub const fn align_bytes(self) -> u32 {
        match self {
            Self::None => 16,
            Self::B32 => 32,
            Self::B64 => 64,
            Self::B128 => 128,
        }
    }
}

/// TMA interleave mode declared in a `CUtensorMap` descriptor binding.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TensorMapInterleave {
    #[default]
    None,
    B16,
    B32,
}

/// TMA out-of-bounds fill policy declared in a `CUtensorMap` descriptor binding.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TensorMapOobFill {
    #[default]
    Zero,
    NanRequestZeroFma,
}

/// Host-encoded 128-byte `CUtensorMap` descriptor contract attached to a `LaunchBinding`.
///
/// Dimensions follow CUDA `cuTensorMapEncodeTiled` convention (innermost contiguous axis `0`
/// first, rank `1..=5`), expressed in the bound `OpSpec` buffer's `SpecDType` storage elements.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorMapBinding {
    /// Name of the `OpSpec` `ParamSpec::Buffer` backed by this tensor map.
    pub buffer: String,
    /// Tile box dimensions (innermost axis `0` first, rank `1..=5`, each in `1..=256`).
    pub box_dims: Vec<u32>,
    /// Element traversal strides (innermost first; empty defaults to all `1`s).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub elem_strides: Vec<u32>,
    #[serde(default)]
    pub swizzle: TensorMapSwizzle,
    #[serde(default)]
    pub interleave: TensorMapInterleave,
    #[serde(default)]
    pub oob_fill: TensorMapOobFill,
}

impl TensorMapBinding {
    /// Returns effective per-axis element strides (defaulting to all `1`s when omitted).
    pub fn effective_elem_strides(&self) -> Vec<u32> {
        if self.elem_strides.is_empty() {
            vec![1; self.box_dims.len()]
        } else {
            self.elem_strides.clone()
        }
    }

    /// Validates constant `cuTensorMapEncodeTiled` box/stride/swizzle geometry for a bound buffer
    /// of rank `rank` and element width `elem_bytes`, returning the derived `TmaTileGeometry`.
    pub fn validate_tile_geometry(
        &self,
        map_name: &str,
        rank: usize,
        elem_bytes: u32,
    ) -> Result<TmaTileGeometry, String> {
        if self.interleave != TensorMapInterleave::None {
            return Err(format!(
                "tensor map `{map_name}` interleave mode `{:?}` is unsupported (only `none` is modeled)",
                self.interleave
            ));
        }
        if rank == 0 || rank > 5 {
            return Err(format!(
                "tensor map `{map_name}` rank ({rank}) must be in 1..=5"
            ));
        }
        if elem_bytes == 0 {
            return Err(format!("tensor map `{map_name}` has zero element width"));
        }
        if self.box_dims.len() != rank {
            return Err(format!(
                "tensor map `{map_name}` box_dims rank ({}) disagrees with buffer shape rank ({rank})",
                self.box_dims.len()
            ));
        }
        let elem_strides = self.effective_elem_strides();
        if elem_strides.len() != rank {
            return Err(format!(
                "tensor map `{map_name}` elem_strides rank ({}) disagrees with rank ({rank})",
                elem_strides.len()
            ));
        }
        let mut axis_counts = Vec::with_capacity(rank);
        let mut tile_elems: u64 = 1;
        for (axis, (&bd, &es)) in self.box_dims.iter().zip(elem_strides.iter()).enumerate() {
            if bd == 0 || bd > 256 {
                return Err(format!(
                    "tensor map `{map_name}` box_dims[{axis}]={bd} must be in 1..=256"
                ));
            }
            if es == 0 || es > 8 {
                return Err(format!(
                    "tensor map `{map_name}` elem_strides[{axis}]={es} must be in 1..=8"
                ));
            }
            let cnt_u64 = u64::from(bd).div_ceil(u64::from(es));
            let cnt = u32::try_from(cnt_u64).map_err(|_| {
                format!("tensor map `{map_name}` axis[{axis}] element count overflow")
            })?;
            axis_counts.push(cnt);
            tile_elems = tile_elems
                .checked_mul(cnt_u64)
                .ok_or_else(|| format!("tensor map `{map_name}` tile element count overflow"))?;
        }
        let inner_bytes_u64 = u64::from(self.box_dims[0])
            .checked_mul(u64::from(elem_bytes))
            .ok_or_else(|| format!("tensor map `{map_name}` inner byte width overflow"))?;
        let inner_bytes = u32::try_from(inner_bytes_u64)
            .map_err(|_| format!("tensor map `{map_name}` inner byte width exceeds u32"))?;
        if inner_bytes == 0 || inner_bytes % 16 != 0 {
            return Err(format!(
                "tensor map `{map_name}` innermost box byte width ({inner_bytes}) must be a positive multiple of 16"
            ));
        }
        let swizzle_align_bytes = self.swizzle.align_bytes();
        if self.swizzle != TensorMapSwizzle::None && inner_bytes > swizzle_align_bytes {
            return Err(format!(
                "tensor map `{map_name}` innermost box byte width ({inner_bytes}) exceeds swizzle period ({swizzle_align_bytes})"
            ));
        }
        let tile_bytes_u64 = tile_elems
            .checked_mul(u64::from(elem_bytes))
            .ok_or_else(|| format!("tensor map `{map_name}` tile byte volume overflow"))?;
        let tile_bytes = u32::try_from(tile_bytes_u64)
            .map_err(|_| format!("tensor map `{map_name}` tile byte volume exceeds u32"))?;
        Ok(TmaTileGeometry {
            rank,
            elem_bytes,
            box_dims: self.box_dims.clone(),
            elem_strides,
            axis_counts,
            inner_bytes,
            tile_bytes,
            swizzle_align_bytes,
        })
    }
}

/// Symmetric addressing view binding a PTX `.entry` `.u64` parameter to a multi-GPU `[W, ...]`
/// (or flattened `[W * C, ...]`) `OpSpec` buffer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SymmetricBufferView {
    /// Local device pointer addressing this rank's own slice `[rank, ...]`.
    LocalSlice { buffer: String },
    /// Read-only `u64[W]` peer base-pointer table (`BufferKind::Peer`) where entry `p` points to `[p, ...]`.
    PeerTable { buffer: String },
    /// Hopper `sm_90a` NVSwitch `cuMulticast*` VA aliasing `[0..W, ...]` for `multimem.*`.
    Multicast { buffer: String },
}

impl SymmetricBufferView {
    pub fn buffer_name(&self) -> &str {
        match self {
            Self::LocalSlice { buffer }
            | Self::PeerTable { buffer }
            | Self::Multicast { buffer } => buffer.as_str(),
        }
    }
}

/// Cross-rank `.sys` barrier transport mechanism backing a [`SyncChannelDecl`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SyncChannelKind {
    /// Warp-parallel all-to-all `.sys` release-acquire mailbox (`u64[W]` peer table + local `u32[max_ctas * W]`).
    PeerMailbox {
        peer_table_param: String,
        local_buf_param: String,
    },
    /// Hopper `sm_90a` NVSwitch multicast counter (`cuMulticast*` `u32[max_ctas]` + local `u32[max_ctas]`).
    MulticastCounter {
        mc_param: String,
        local_buf_param: String,
    },
}

/// Self-contained persistent cross-rank synchronization channel and monotonic step-epoch counter.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SyncChannelDecl {
    /// Static CTA-channel capacity (`0 <= cta_coord < max_ctas`).
    pub max_ctas: u32,
    /// PTX `.entry` `.u64` parameter pointing to this rank's persistent `u32[max_ctas]` step epoch counter.
    pub epoch_param: String,
    #[serde(flatten)]
    pub kind: SyncChannelKind,
}

/// Multi-GPU SPMD topology, symmetric buffer views, and cross-rank `.sys` sync channel bindings.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MultiGpuBinding {
    /// Dimension name in `OpSpec.dims` giving SPMD world size `W >= 2`.
    pub world_dim: String,
    /// PTX `.entry` `.u32` scalar parameter receiving this device's rank `0 <= rank < W`.
    pub rank_param: String,
    /// Maps PTX `.entry` `.u64` pointer parameters to symmetric `OpSpec` buffers.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub buffer_views: BTreeMap<String, SymmetricBufferView>,
    /// Named cross-rank `.sys` barrier channels (excluded from pure `OpSpec.math`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub sync_channels: BTreeMap<String, SyncChannelDecl>,
}

/// Optimizer-owned launch and binding geometry (strictly separated from immutable `OpSpec`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LaunchBinding {
    pub entry: String,
    pub target_sm: String,
    #[serde(default)]
    pub cuda_minor_version: u32,
    pub block: [u32; 3],
    pub grid: [String; 3],
    #[serde(default)]
    pub static_smem_bytes: u32,
    #[serde(default)]
    pub dynamic_smem_bytes: u32,
    #[serde(default = "default_smem_limit")]
    pub max_smem_limit: u32,
    #[serde(default = "default_cluster")]
    pub cluster_ctas: u32,
    #[serde(default)]
    pub non_portable_cluster_optin: bool,
    #[serde(default)]
    pub pdl: bool,
    #[serde(default)]
    pub pdl_dependent: Vec<String>,
    /// Positional mapping from PTX `.param` indices to `OpSpec.params` names, `"zero"`, or
    /// `tensor_maps` keys.
    #[serde(default)]
    pub arg_map: Vec<String>,
    /// Host-encoded 128-byte `CUtensorMap` descriptors bound to `.param .align 64 .b8 [128]`
    /// kernel arguments.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub tensor_maps: BTreeMap<String, TensorMapBinding>,
    /// Optional multi-GPU SPMD topology, symmetric buffer view, and `.sys` sync channel bindings.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multi_gpu: Option<MultiGpuBinding>,
}

fn default_smem_limit() -> u32 {
    49_152
}

fn default_cluster() -> u32 {
    1
}

impl LaunchBinding {
    pub fn parsed_target_arch(&self) -> Option<TargetArch> {
        match self.target_sm.as_str() {
            "sm_90" => Some(TargetArch::Sm90),
            "sm_90a" => Some(TargetArch::Sm90a),
            "sm_120" => Some(TargetArch::Sm120),
            "sm_120a" => Some(TargetArch::Sm120a),
            _ => None,
        }
    }

    pub fn block_threads(&self) -> u32 {
        self.block[0]
            .saturating_mul(self.block[1])
            .saturating_mul(self.block[2])
    }

    pub fn from_json_str(s: &str) -> Result<Self, SpecError> {
        serde_json::from_str(s).map_err(|e| SpecError {
            message: e.to_string(),
        })
    }

    /// Validates multi-GPU topology, view consistency, and peer/multicast separation.
    pub fn validate_multi_gpu(&self, spec: &OpSpec) -> Result<(), SpecError> {
        let Some(mg) = &self.multi_gpu else {
            return Ok(());
        };
        let Some(wb) = spec.dims.get(&mg.world_dim) else {
            return Err(SpecError {
                message: format!(
                    "multi_gpu.world_dim `{}` is not declared in OpSpec.dims",
                    mg.world_dim
                ),
            });
        };
        let w_min = wb.eq.or(wb.min).unwrap_or(0);
        if w_min < 2 {
            return Err(SpecError {
                message: format!(
                    "multi_gpu.world_dim `{}` must have static lower bound >= 2, got {w_min}",
                    mg.world_dim
                ),
            });
        }
        if mg.rank_param.trim().is_empty() {
            return Err(SpecError {
                message: "multi_gpu.rank_param must not be empty".to_string(),
            });
        }
        for (axis, g_expr) in self.grid.iter().enumerate() {
            if let Ok(parsed) = ShapeDimExpr::parse(g_expr) {
                let mut referenced = std::collections::BTreeSet::new();
                parsed.referenced_syms(&mut referenced);
                if referenced.contains(&mg.rank_param) {
                    return Err(SpecError {
                        message: format!(
                            "LaunchBinding.grid[{axis}] (`{g_expr}`) must not reference rank_param `{}`",
                            mg.rank_param
                        ),
                    });
                }
            }
        }

        let mut has_peer = false;
        let mut has_multicast = false;
        let buf_map: BTreeMap<&str, &Vec<String>> = spec
            .params
            .iter()
            .filter_map(|p| match p {
                ParamSpec::Buffer { name, shape, .. } => Some((name.as_str(), shape)),
                ParamSpec::Scalar { .. } => None,
            })
            .collect();

        for (pname, view) in &mg.buffer_views {
            let bname = view.buffer_name();
            let Some(shape) = buf_map.get(bname) else {
                return Err(SpecError {
                    message: format!(
                        "multi_gpu.buffer_views[`{pname}`] references unknown OpSpec buffer `{bname}`"
                    ),
                });
            };
            if shape.is_empty() {
                return Err(SpecError {
                    message: format!("symmetric OpSpec buffer `{bname}` must have rank >= 1"),
                });
            }
            match view {
                SymmetricBufferView::LocalSlice { .. } => {}
                SymmetricBufferView::PeerTable { .. } => has_peer = true,
                SymmetricBufferView::Multicast { .. } => has_multicast = true,
            }
        }
        if mg.sync_channels.len() > 1 {
            return Err(SpecError {
                message: format!(
                    "multi_gpu.sync_channels allows at most 1 sync channel per kernel, got {}",
                    mg.sync_channels.len()
                ),
            });
        }
        for (cname, ch) in &mg.sync_channels {
            if ch.max_ctas == 0 {
                return Err(SpecError {
                    message: format!("multi_gpu.sync_channels[`{cname}`].max_ctas must be >= 1"),
                });
            }
            if ch.epoch_param.trim().is_empty() {
                return Err(SpecError {
                    message: format!(
                        "multi_gpu.sync_channels[`{cname}`].epoch_param must not be empty"
                    ),
                });
            }
            match &ch.kind {
                SyncChannelKind::PeerMailbox {
                    peer_table_param,
                    local_buf_param,
                } => {
                    has_peer = true;
                    if peer_table_param.trim().is_empty() || local_buf_param.trim().is_empty() {
                        return Err(SpecError {
                            message: format!(
                                "multi_gpu.sync_channels[`{cname}`] peer_table_param and local_buf_param must not be empty"
                            ),
                        });
                    }
                }
                SyncChannelKind::MulticastCounter {
                    mc_param,
                    local_buf_param,
                } => {
                    has_multicast = true;
                    if mc_param.trim().is_empty() || local_buf_param.trim().is_empty() {
                        return Err(SpecError {
                            message: format!(
                                "multi_gpu.sync_channels[`{cname}`] mc_param and local_buf_param must not be empty"
                            ),
                        });
                    }
                }
            }
        }
        if has_peer && has_multicast {
            return Err(SpecError {
                message: "multi_gpu cannot mix PeerTable/PeerMailbox and Multicast/MulticastCounter in the same kernel entry".to_string(),
            });
        }
        if has_multicast && self.parsed_target_arch() != Some(TargetArch::Sm90a) {
            return Err(SpecError {
                message: format!(
                    "multi_gpu Multicast/MulticastCounter views require target_sm `sm_90a`, got `{}`",
                    self.target_sm
                ),
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graph_bounds_and_user_tolerances_round_trip_without_moving_one_ulp() {
        let range = ValueRange {
            min: -f64::from(f32::MAX),
            max: f64::from(f32::MAX),
        };
        let tol = ErrorTolerance {
            abs_tol: 1.6818448741256439e-6,
            rel_tol: 8.434116966089385e-41,
            scale: ToleranceScale::Exact,
        };
        let bytes = serde_json::to_vec(&(range, tol)).unwrap();
        let decoded: (ValueRange, ErrorTolerance) = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(decoded, (range, tol));
    }

    #[test]
    fn parse_chunked_wy_spec() {
        let raw = include_str!("../tests/fixtures/vk_gdn_wy_chunked_mma.spec.json");
        let spec = OpSpec::from_json_str(raw).unwrap();
        let [op @ MathOp::ChunkedWy { .. }] = spec.math.as_slice() else {
            panic!("expected one chunked_wy operation");
        };
        assert_eq!(op.output_names(), ["out"]);
        assert_eq!(
            op.input_names(),
            [
                "state", "u", "w", "q", "a", "kt", "p", "decay", "starts", "counts"
            ]
        );
        assert_eq!(
            OpSpec::from_json_str(&serde_json::to_string(&spec).unwrap()).unwrap(),
            spec
        );
        assert!(
            lower_op_spec_to_core(&spec)
                .unwrap_err()
                .contains("chunked_wy")
        );
    }

    #[test]
    fn chunked_wy_requires_mutable_state_and_bound_inputs() {
        let raw = include_str!("../tests/fixtures/vk_gdn_wy_chunked_mma.spec.json");
        let mut spec = OpSpec::from_json_str(raw).unwrap();
        if let MathOp::ChunkedWy {
            state_inout,
            seq_starts,
            ..
        } = &mut spec.math[0]
        {
            *state_inout = "u".into();
            *seq_starts = "missing".into();
        }
        let error = spec.validate().unwrap_err().message;
        assert!(error.contains("in_out"));
        assert!(error.contains("missing"));
    }

    #[test]
    fn tensor_map_validate_tile_geometry_rejects_interleave_fail_closed() {
        for interleave in [TensorMapInterleave::B16, TensorMapInterleave::B32] {
            let binding = TensorMapBinding {
                buffer: "x".to_string(),
                box_dims: vec![16, 16],
                elem_strides: vec![1, 1],
                swizzle: TensorMapSwizzle::None,
                interleave,
                oob_fill: TensorMapOobFill::Zero,
            };
            let err = binding
                .validate_tile_geometry("tmap_x", 2, 2)
                .expect_err("non-None TMA interleave must fail closed");
            assert!(
                err.contains("interleave"),
                "expected interleave diagnostic, got: {err}"
            );
        }
    }
}
