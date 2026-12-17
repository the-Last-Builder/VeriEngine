//! Declarative OpSpec after name resolution. IDs index declarations, not PTX registers.
//! Scope, shapes, operator meanings and output guarantees are independent of any checker.
use crate::{CoreDimBound, CoreDy, CoreTolerance, CoreValueRange, DimExpr};
use vstd::prelude::*;

pub mod tensor;
pub mod algebra;
pub mod indexing;
pub mod value;

verus! {

/// Parameters use dense buffer and scalar ordinals in separate namespaces.
/// Intermediates have fresh tensor IDs above all buffer IDs. Equal bounds encode equality.
#[derive(Debug)]
pub struct OpSpec {
    pub dims: Vec<CoreDimBound>,
    pub buffers: Vec<Buffer>,
    pub scalars: Vec<Scalar>,
    pub numerics: Numerics,
    pub math: Vec<MathOp>,
}

#[derive(Debug)]
pub enum Extent {
    Axis(DimExpr),
    CeilDiv(Box<Extent>, u64),
    Product(Box<Extent>, Box<Extent>),
    Sum(Box<Extent>, Box<Extent>),
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Storage {
    U8, U16, U32, I32, U64, F16, Bf16, F32, E4m3, E5m2, E2m1x2, Ue4m3, Ue8m0,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Access { In, Out, InOut }

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Uniqueness { Unique, UniqueExcept(i64) }

#[derive(Debug)]
pub struct Buffer {
    pub dtype: Storage,
    pub shape: Vec<Extent>,
    pub access: Access,
    pub null_slot_protected: bool,
    pub elem_invariant: Option<Uniqueness>,
    pub value_range: Option<CoreValueRange>,
    pub tolerance: Option<CoreTolerance>,
}

#[derive(Debug)]
pub struct Scalar {
    pub dtype: Storage,
    pub binds_dim: Option<u32>,
    pub positive: bool,
    pub value_range: Option<CoreValueRange>,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Mode { ExactAlgebraic, ExactBitwise }

#[derive(Debug)]
pub struct Numerics {
    pub mode: Mode,
    pub min_acc_dtype: Storage,
    pub require_finite: bool,
    pub tolerance: Option<CoreTolerance>,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Pointwise {
    Add, Sub, Mul, Div, Rsqrt, Exp, Tanh, Silu, Max, Min, CastBf16, Softcap, Scale, Neg, Abs,
    Sqrt, Log, Sin, Cos, Sigmoid, Gelu, CastF16, CastF32, FloorDiv, Mod, Where, CmpEq, CmpLt, CmpLe,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Reduction { Sum, Max, MeanSq, Min, AbsMax }

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum ScatterMode { Write, Add }

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum BlockFormat { Nvfp4Ue4m3B16, Mxfp8Ue8m0B32 }

#[derive(Debug)]
pub enum MathOp {
    Pointwise { out: u32, func: Pointwise, inputs: Vec<u32>, constant: Option<CoreDy> },
    Reduce { out: u32, input: u32, kind: Reduction, eps: Option<CoreDy>, reduce_axis: Option<isize>, keepdims: bool },
    Contract { out: u32, lhs: u32, rhs: u32, transpose_rhs: bool, lhs_index: Option<u32>, rhs_index: Option<u32> },
    Dequant { out: u32, codes: u32, scales: u32, format: BlockFormat, tensor_scale: Option<u32> },
    Attention {
        out: u32, q: u32, k: u32, v: u32, scale: CoreDy, causal: bool, swa_window: Option<u32>,
        varlen_cu_seqlens: Option<u32>, out_lse: Option<u32>, page_table: Option<u32>,
        kv_lens: Option<u32>, score_softcap: Option<CoreDy>, score_bias: Option<u32>, sinks: Option<u32>,
    },
    ChunkedWy {
        out: u32, state_inout: u32, u: u32, w: u32, q: u32, a: u32, k_tail_t: u32,
        p: u32, decay: u32, seq_starts: u32, seq_counts: u32,
    },
    CausalConv1d {
        out: u32, state_inout: u32, input: u32, weight: u32, slot_ids: u32, positions: u32,
        window: u32, scale: CoreDy, null_slot_id: u32,
    },
    Gather { out: u32, table: u32, indices: u32, gather_axis: Option<isize>, batch_dims: usize },
    Reshape { out: u32, input: u32, shape: Vec<Extent> },
    Transpose { out: u32, input: u32, perm: Vec<usize> },
    Slice { out: u32, input: u32, axis: isize, start: Extent, end: Extent },
    Concat { out: u32, inputs: Vec<u32>, axis: isize },
    Scatter {
        out: u32, base: u32, indices: u32, values: u32, axis: isize, batch_dims: usize,
        mode: ScatterMode, null_index: Option<i64>,
    },
    TopK { out_values: Option<u32>, out_indices: Option<u32>, input: u32, count: Extent, axis: isize, largest: bool },
    Quantize { out_codes: u32, out_scales: u32, out_tensor_scale: Option<u32>, input: u32, format: BlockFormat },
}

} // verus!
