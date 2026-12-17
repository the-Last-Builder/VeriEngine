//! Human-audited operator specification, launch contract, and mathematical reference axioms.
use crate::number::*;
use vstd::prelude::*;

verus! {

/// Supported NVIDIA Hopper (`sm_90`/`sm_90a`) and Blackwell (`sm_120`/`sm_120a`) targets.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum TargetArch {
    Sm90,
    Sm90a,
    Sm120,
    Sm120a,
}

impl TargetArch {
    pub open spec fn spec_is_hopper(self) -> bool {
        matches!(self, TargetArch::Sm90 | TargetArch::Sm90a)
    }

    pub open spec fn spec_is_blackwell(self) -> bool {
        matches!(self, TargetArch::Sm120 | TargetArch::Sm120a)
    }

    pub open spec fn spec_supports_wgmma(self) -> bool {
        matches!(self, TargetArch::Sm90a)
    }

    pub open spec fn spec_supports_setmaxnreg(self) -> bool {
        matches!(self, TargetArch::Sm90a | TargetArch::Sm120a)
    }

    pub fn supports_wgmma(self) -> (res: bool)
        ensures
            res == self.spec_supports_wgmma(),
    {
        matches!(self, TargetArch::Sm90a)
    }

    pub fn supports_setmaxnreg(self) -> (res: bool)
        ensures
            res == self.spec_supports_setmaxnreg(),
    {
        matches!(self, TargetArch::Sm90a | TargetArch::Sm120a)
    }
}

/// Element and accumulator data types modeled by certified operators.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum DType {
    F16,
    BF16,
    F32,
}

/// Shared-memory tile swizzle layouts.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum SwizzleKind {
    Linear,
    Pad16B,
    Xor32B,
    Xor64B,
    Xor128B,
}

/// Unsigned/float comparison predicates.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

/// Element syntax kind for `.shared` declarations.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum SharedElemKind {
    B8,
    B64,
    F32,
    U32,
}

/// Symbolic dimension expression used in buffer shapes and launch grid dimensions.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum DimExpr {
    Const { val: u64 },
    Dim { dim_id: u32 },
    DivConst { dim_id: u32, divisor: u64 },
    CdivConst { dim_id: u32, divisor: u64 },
}

/// Domain precondition on a named symbolic dimension (`min <= d <= max`, `d % multiple_of == 0`).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct CoreDimBound {
    pub dim_id: u32,
    pub min: u64,
    pub max: u64,
    pub multiple_of: u64,
}

/// Closed dyadic input value range `[lo, hi]`.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct CoreValueRange {
    pub lo: CoreDy,
    pub hi: CoreDy,
}

/// Output numerical tolerance: `|hw - exact| <= abs_tol + rel_tol * scale`.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct CoreTolerance {
    pub abs_tol: CoreDy,
    pub rel_tol: CoreDy,
    pub scale_by_magnitude: bool,
}

/// Declarative buffer contract inside `CoreOpSpec`.
#[derive(PartialEq, Eq, Debug)]
pub struct CoreBufferSpec {
    pub buf_id: u32,
    pub dtype: DType,
    pub dims: Vec<DimExpr>,
    pub writable: bool,
    pub value_range: Option<CoreValueRange>,
    pub tolerance: Option<CoreTolerance>,
}

/// Mathematical operator specification family (human-audited source of truth).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum CoreOpKind {
    /// Matrix contraction `C[m, n] = sum_{k=0..K-1} A[m, k] * B[n, k]` (when `transpose_rhs`)
    /// or `A[m, k] * B[k, n]` (otherwise), with optional explicit mathematical output cast.
    Contract {
        lhs_buf: u32,
        rhs_buf: u32,
        out_buf: u32,
        m_dim: u32,
        n_dim: u32,
        k_dim: u32,
        transpose_rhs: bool,
        out_cast: Option<DType>,
    },
    /// 4D GQA FlashAttention `out[b, h_q, i, d]` over causal prefix `0 <= j <= i` (when `causal`).
    CausalGqaAttention {
        q_buf: u32,
        k_buf: u32,
        v_buf: u32,
        out_buf: u32,
        batch_dim: u32,
        h_q_dim: u32,
        gqa_group: u32,
        seq_dim: u32,
        head_dim: u32,
        scale: CoreDy,
        causal: bool,
        out_cast: Option<DType>,
    },
    /// 1D elementwise scaled unary or binary op: `out[i] = scale * a[i]` or `scale * (a[i] + b[i])`.
    ElementwiseScaleAdd {
        in_a_buf: u32,
        in_b_buf: Option<u32>,
        out_buf: u32,
        len_dim: u32,
        scale: CoreDy,
        out_cast: Option<DType>,
    },
}

/// Immutable caller-owned operator specification.
#[derive(PartialEq, Eq, Debug)]
pub struct CoreOpSpec {
    pub op: CoreOpKind,
    pub dims: Vec<CoreDimBound>,
    pub buffers: Vec<CoreBufferSpec>,
    pub min_acc_dtype: DType,
    pub require_finite: bool,
}

/// Kernel entry parameter ABI binding.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum CoreParamKind {
    Ptr { buf_id: u32 },
    ScalarDim { dim_id: u32 },
    TensorMap { map_id: u32 },
}

/// Declared entry parameter matching PTX `.param` signature order.
#[derive(PartialEq, Eq, Debug)]
pub struct CoreParamDecl {
    pub param_id: u32,
    pub name: Vec<u8>,
    pub kind: CoreParamKind,
}

/// Declared TMA tensor-map descriptor bound to a global buffer.
#[derive(PartialEq, Eq, Debug)]
pub struct CoreTensorMapDecl {
    pub map_id: u32,
    pub buf_id: u32,
    pub box_dims: Vec<u32>,
    pub elem_strides: Vec<u32>,
    pub swizzle: SwizzleKind,
    pub oob_zero: bool,
}

/// Declared static or dynamic `.extern .shared` memory region.
#[derive(PartialEq, Eq, Debug)]
pub struct CoreSharedDecl {
    pub region_id: u32,
    pub name: Vec<u8>,
    pub align_bytes: u32,
    pub elem_bytes: u32,
    pub count: u32,
    pub is_extern: bool,
    pub elem_kind: SharedElemKind,
}

/// Immutable launch contract paired with `CoreOpSpec`.
#[derive(PartialEq, Eq, Debug)]
pub struct CoreLaunch {
    pub entry_name: Vec<u8>,
    pub target_arch: TargetArch,
    pub block: [u32; 3],
    pub grid: [DimExpr; 3],
    pub static_smem_bytes: u32,
    pub dynamic_smem_bytes: u32,
    pub max_smem_limit: u32,
    pub maxnreg: Option<u32>,
    pub params: Vec<CoreParamDecl>,
    pub tensor_maps: Vec<CoreTensorMapDecl>,
    pub shared_regions: Vec<CoreSharedDecl>,
}

// ============================================================================
// Mathematical Specification Axioms (Human-Audited Truth)
// ============================================================================
pub open spec fn spec_dim_bound_valid(b: CoreDimBound) -> bool {
    b.multiple_of > 0 && b.min > 0 && b.min <= b.max && b.min % b.multiple_of == 0 && b.max
        % b.multiple_of == 0
}

pub open spec fn spec_eval_dim_expr(e: DimExpr, dim_env: spec_fn(u32) -> int) -> int {
    match e {
        DimExpr::Const { val } => val as int,
        DimExpr::Dim { dim_id } => dim_env(dim_id),
        DimExpr::DivConst { dim_id, divisor } => {
            if divisor == 0 {
                0
            } else {
                dim_env(dim_id) / (divisor as int)
            }
        },
        DimExpr::CdivConst { dim_id, divisor } => {
            if divisor == 0 {
                0
            } else {
                (dim_env(dim_id) + (divisor as int) - 1) / (divisor as int)
            }
        },
    }
}

pub open spec fn spec_dim_env_valid(s: CoreOpSpec, dim_env: spec_fn(u32) -> int) -> bool {
    forall|i: int|
        0 <= i < s.dims@.len() ==> {
            let b = #[trigger] s.dims@[i];
            b.min as int <= dim_env(b.dim_id) <= b.max as int && b.multiple_of > 0 && dim_env(
                b.dim_id,
            ) % (b.multiple_of as int) == 0
        }
}

pub open spec fn spec_output_buf_id(op: CoreOpKind) -> u32 {
    match op {
        CoreOpKind::Contract { out_buf, .. } => out_buf,
        CoreOpKind::CausalGqaAttention { out_buf, .. } => out_buf,
        CoreOpKind::ElementwiseScaleAdd { out_buf, .. } => out_buf,
    }
}

/// Exact rational matrix contraction `sum_{k=0..k_len} A[m, k] * B[n, k]` (or `B[k, n]`).
pub open spec fn spec_contract_term(
    lhs: spec_fn(int, int) -> SpecRat,
    rhs: spec_fn(int, int) -> SpecRat,
    transpose_rhs: bool,
    m: int,
    n: int,
    k: int,
) -> SpecRat {
    rat_mul(
        lhs(m, k),
        if transpose_rhs {
            rhs(n, k)
        } else {
            rhs(k, n)
        },
    )
}

pub open spec fn spec_ideal_contract_sum(
    lhs: spec_fn(int, int) -> SpecRat,
    rhs: spec_fn(int, int) -> SpecRat,
    transpose_rhs: bool,
    m: int,
    n: int,
    k_len: nat,
) -> SpecRat
    decreases k_len,
{
    if k_len == 0 {
        rat_zero()
    } else {
        let prev = (k_len - 1) as nat;
        rat_add(
            spec_ideal_contract_sum(lhs, rhs, transpose_rhs, m, n, prev),
            spec_contract_term(lhs, rhs, transpose_rhs, m, n, prev as int),
        )
    }
}

/// Exact rational cancellation-free magnitude `sum_{k=0..k_len} |A[m, k] * B[n, k]|`.
pub open spec fn spec_ideal_contract_mag(
    lhs: spec_fn(int, int) -> SpecRat,
    rhs: spec_fn(int, int) -> SpecRat,
    transpose_rhs: bool,
    m: int,
    n: int,
    k_len: nat,
) -> SpecRat
    decreases k_len,
{
    if k_len == 0 {
        rat_zero()
    } else {
        let prev = (k_len - 1) as nat;
        rat_add(
            spec_ideal_contract_mag(lhs, rhs, transpose_rhs, m, n, prev),
            rat_abs(spec_contract_term(lhs, rhs, transpose_rhs, m, n, prev as int)),
        )
    }
}

/// Exact rational weighted sum `sum_{j=0..count} weights(j) * vals(j)`.
pub open spec fn spec_ideal_weighted_sum(
    weights: spec_fn(int) -> SpecRat,
    vals: spec_fn(int) -> SpecRat,
    count: nat,
) -> SpecRat
    decreases count,
{
    if count == 0 {
        rat_zero()
    } else {
        let prev = (count - 1) as nat;
        rat_add(
            spec_ideal_weighted_sum(weights, vals, prev),
            rat_mul(weights(prev as int), vals(prev as int)),
        )
    }
}

/// Exact rational denominator `sum_{j=0..count} weights(j)`.
pub open spec fn spec_weight_sum(weights: spec_fn(int) -> SpecRat, count: nat) -> SpecRat
    decreases count,
{
    if count == 0 {
        rat_zero()
    } else {
        let prev = (count - 1) as nat;
        rat_add(spec_weight_sum(weights, prev), weights(prev as int))
    }
}

/// Exact rational causal attention output over active keys `0 <= j <= query_row`.
pub open spec fn spec_ideal_causal_attn_ratio(
    weights: spec_fn(int) -> SpecRat,
    vals: spec_fn(int) -> SpecRat,
    query_row: nat,
) -> SpecRat {
    let count = query_row + 1;
    rat_div(spec_ideal_weighted_sum(weights, vals, count), spec_weight_sum(weights, count))
}

/// Exact rational 1D elementwise scaled unary or binary op.
pub open spec fn spec_ideal_elementwise(
    a_val: SpecRat,
    b_val: Option<SpecRat>,
    scale: CoreDy,
) -> SpecRat {
    match b_val {
        Some(b) => rat_mul(dy_to_rat(scale), rat_add(a_val, b)),
        None => rat_mul(dy_to_rat(scale), a_val),
    }
}

/// Exact output error tolerance inequality `|hw - exact| <= abs_tol + rel_tol * scale`.
pub open spec fn spec_tolerance_satisfied(
    tol: CoreTolerance,
    hw: SpecRat,
    exact: SpecRat,
    mag: SpecRat,
) -> bool {
    let scale = if tol.scale_by_magnitude {
        mag
    } else {
        rat_abs(exact)
    };
    rat_le(
        rat_abs(rat_sub(hw, exact)),
        rat_add(dy_to_rat(tol.abs_tol), rat_mul(dy_to_rat(tol.rel_tol), scale)),
    )
}

} // verus!
