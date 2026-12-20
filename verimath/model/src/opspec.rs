//! Constructible, immutable operator specification data with independent pure Verus semantics.
//!
//! Four dimensions are represented explicitly:
//! * `Domain`: dimension bounds, scalar bindings, buffer shapes/storage/input invariants and
//!   explicit input constraints.
//! * `Math`: generic exact integer, boolean and ideal-real expressions over finite tensors,
//!   including indexing, conditionals, reductions, recurrences, quantization and casts.
//! * `Numerics`: algebraic or bit-exact comparison mode, minimum accumulator precision, finite
//!   outputs and per-output absolute/relative error budgets with exact or magnitude scale.
//! * `Effects`: read-only, write-only and read-write buffers, multiple outputs and protected
//!   write locations; physical write coverage is separate from mathematical result equality.
//!
//! `OpSpec` joins these tables by position, not by name. For buffer i, start with
//! `domain.buffers[i]`, read `effects.access[i]` and `effects.null_slot_protected[i]`,
//! then look for a definition whose `target` is i. Its position in `math.outputs`
//! need not be i. The policy override in `numerics.output_tolerance` uses i again.
//!
//! These Rust values can express inconsistent contracts. `semantics::well_formed`
//! checks their structure; `semantics::spec_valid` also asks whether there is a
//! legal input and whether the formulas are defined throughout the domain.
use crate::{CoreDy, CoreValueRange};
use vstd::prelude::*;

pub mod expr;
pub mod expr_inner_product;
pub mod expr_weighted;
pub mod expr_weighted_grouped;
pub mod semantics;
pub mod tensor;
pub mod value;
pub mod value_exponential;
pub mod value_quantity;

verus! {

// Storage describes codes, not expression types. `expr::scalar_sort` maps
// integer formats to Int and other formats to Real. `Storage::finite` in
// `value` excludes out-of-width codes and reserved patterns before decoding.
/// Element storage type. Finite quantized codes decode to exact ideal reals.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Storage {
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

/// Buffer access effect classification.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Access {
    In,
    Out,
    InOut,
}

/// Elements equal to the `UniqueExcept` sentinel are excluded from pairwise uniqueness.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Uniqueness {
    Unique,
    UniqueExcept(i64),
}

// A nonempty interval need not contain a legal dimension: [5, 7] with
// multiple_of 4 passes `dim_bound_well_formed` but admits no assignment.
/// Symbolic dimension precondition: `min <= d <= max`, `min <= max`, `multiple_of > 0`, and
/// `d % multiple_of == 0`.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct DimBound {
    pub min: u64,
    pub max: u64,
    pub multiple_of: u64,
}

/// Symbolic tensor/slice/concat extent expression. All arithmetic is exact integer arithmetic.
#[derive(Debug)]
pub enum Extent {
    Const { val: u64 },
    Dim { dim_id: u32 },
    Div { dim_id: u32, divisor: u64 },
    Cdiv { dim_id: u32, divisor: u64 },
    Add(Box<Extent>, Box<Extent>),
    Mul(Box<Extent>, Box<Extent>),
    CeilDiv(Box<Extent>, u64),
}

/// Scalar parameter declaration. `binds_dim` requires the scalar's exact integer value to equal
/// that symbolic dimension; `positive` requires a strictly positive input value.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct ScalarDecl {
    pub dtype: Storage,
    pub binds_dim: Option<u32>,
    pub positive: bool,
    pub value_range: Option<CoreValueRange>,
}

/// Buffer declaration. `value_range` constrains input/old-state elements of `In` and `InOut`
/// buffers; `elem_invariant` constrains integer `In` elements.
#[derive(Debug)]
pub struct BufferDecl {
    pub dtype: Storage,
    pub shape: Vec<Extent>,
    pub value_range: Option<CoreValueRange>,
    pub elem_invariant: Option<Uniqueness>,
}

// Dimension, scalar and buffer IDs index separate declaration tables. A
// scalar sharing a dimension's numeric ID need not equal it; `binds_dim`
// makes that equality explicit. Constraints have no output coordinates.
/// Domain dimension of an operator specification.
#[derive(Debug)]
pub struct Domain {
    pub dims: Vec<DimBound>,
    pub scalars: Vec<ScalarDecl>,
    pub buffers: Vec<BufferDecl>,
    /// Explicit boolean input constraints evaluated over dimensions, scalars and readable buffers.
    pub constraints: Vec<ValueId>,
}

/// Exact scalar value sort used for expression typing.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Sort {
    Bool,
    Int,
    Real,
}

/// Exact scalar unary operations. `ToInt` is only defined for integral real values; `Floor`
/// rounds toward negative infinity. Analytic operations use partial real definitions.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
    Abs,
    Not,
    ToReal,
    ToInt,
    Floor,
    Sqrt,
    Exp,
    Tanh,
    Silu,
    Sigmoid,
    Gelu,
    Sin,
    Cos,
    Log,
    Rsqrt,
}

/// Exact scalar binary operations. `Div` is real division with a nonzero divisor; `FloorDiv`
/// and `Mod` are integer floor division and remainder with a nonzero divisor.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    Mod,
    Min,
    Max,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

/// Finite reduction kind over the integer half-open range `[lo, hi)` with `lo < hi`.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum ReduceKind {
    Sum,
    Product,
    Min,
    Max,
    All,
    Any,
}

/// One result of a node in the enclosing mathematical definition. IDs are
/// table positions, not ABI slots, source names or addresses. Each current
/// primitive produces one result; any other projection is invalid.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct ValueId {
    pub node: u32,
    pub output: u32,
}

// `Coord` and `Local` have different scopes. A row coordinate stays axis 0
// through any number of nested reductions; the outer reduction index moves
// from depth 0 to depth 1 when an inner reduction binds its own index.
// `expr_sort` and `eval_expr` must extend their local environments in lockstep.
/// One node over exact integers, booleans and ideal reals with explicit tensor
/// indexing, conditionals, finite reductions, finite recurrences, storage casts and quantization.
/// Local binders use de Bruijn indices: local `0` is the innermost binder.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Expr {
    BoolLit { bool_val: bool },
    IntLit { int_val: i64 },
    RealLit { real_val: CoreDy },
    /// Exact symbolic dimension value.
    Dim { id: u32 },
    /// Decoded scalar parameter value.
    Scalar { id: u32 },
    /// Coordinate of the active tensor evaluation. `At` changes it for its producer.
    Coord { axis: u32 },
    /// Bound local variable; `depth` counts binders from innermost outwards.
    Local { depth: u32 },
    /// Row-major flat indexing into a declared readable (`In` or `InOut`) buffer's old tensor.
    Read { buf: u32, index: ValueId },
    /// Evaluate a rank-one producer at one index in `[0, extent)`, preserving lexical locals.
    /// An undefined or out-of-domain index is invalid even for a constant producer.
    At { value: ValueId, extent: u64, index: ValueId },
    /// Exact extent of a buffer shape axis.
    Length { buf: u32, axis: u32 },
    If { cond: ValueId, then_expr: ValueId, else_expr: ValueId },
    Unary { unary_op: UnaryOp, arg: ValueId },
    Binary { binary_op: BinaryOp, lhs: ValueId, rhs: ValueId },
    /// Explicit storage cast: nearest finite code, reject overflow to infinity for binary floats,
    /// require a defined unique nearest code for non-integer storage, and return the exact
    /// decoded real value.
    Cast { to: Storage, arg: ValueId },
    /// Explicit quantization: saturating nearest-even bit pattern for integer storage and a
    /// defined unique nearest finite code for non-integer storage.
    Quantize { to: Storage, arg: ValueId },
    /// Decode a finite storage bit pattern into its exact integer/ideal-real value.
    Decode { from: Storage, bits: ValueId },
    /// Finite reduction over `[lo, hi)`; body binds the exact integer index as local `0`.
    Reduce { kind: ReduceKind, lo: ValueId, hi: ValueId, body: ValueId },
    /// Finite recurrence over `[lo, hi)`; step binds index as local `0` and accumulator as `1`.
    Fold { init: ValueId, lo: ValueId, hi: ValueId, step: ValueId },
    /// Explicit pure let binding; body binds `value` as local `0`.
    Let { value: ValueId, body: ValueId },
}

// Each definition sees the same initial state. In particular, a read of an
// InOut buffer refers to its old contents, never another definition's result.
/// Definition of one output tensor. The body is evaluated for every coordinate of the
/// declared target shape with `Coord(axis)` bound to that coordinate and no local binders.
#[derive(Debug)]
pub struct OutputDef {
    pub target: u32,
    pub body: ValueId,
}

/// Mathematical definitions of every output tensor. At least one output definition is required;
/// every `Out`/`InOut` buffer must have exactly one output definition and `In` buffers must never
/// be targets.
#[derive(Debug)]
pub struct Math {
    /// One topological table shared by constraints and all output formulas.
    /// Each edge selects a result of a strictly earlier node.
    pub nodes: Vec<Expr>,
    pub outputs: Vec<OutputDef>,
}

/// Reference scale multiplied by `rel_tol` in the output error budget.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum ToleranceScale {
    /// `scale = |reference|`.
    Exact,
    /// `scale = cancellation-free magnitude` accumulated from term magnitudes.
    Magnitude,
}

/// Determined output comparison policy. There is no implicit unbounded policy.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum TolerancePolicy {
    /// `|decoded_observed - reference| <= abs_tol + rel_tol * scale`.
    Bounded { abs_tol: CoreDy, rel_tol: CoreDy, scale: ToleranceScale },
    /// Exact equality with the determined canonical storage bit encoding of the reference. The
    /// canonical encoding must be defined for the reference value.
    ExactBits,
}

// Mode constrains which policies may be used. ExactAlgebraic permits a
// bounded comparison for non-integer outputs; it can also use ExactBits.
// ExactBitwise requires ExactBits. The ideal PTX data-flow check for
// ExactAlgebraic lives in `ideal_outputs_match`, not in a tolerance test.
/// Numerical mode governing per-output policy selection.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Mode {
    ExactAlgebraic,
    ExactBitwise,
}

/// Numerical contract: comparison mode, minimum accumulator precision, finiteness and tolerances.
/// `default_tolerance` must be explicitly present; an output may override it by buffer id.
#[derive(Debug)]
pub struct Numerics {
    pub mode: Mode,
    pub min_acc_dtype: Storage,
    pub require_finite: bool,
    pub default_tolerance: Option<TolerancePolicy>,
    /// Indexed by buffer id; entries must be `None` for `In` buffers.
    pub output_tolerance: Vec<Option<TolerancePolicy>>,
}

/// Effect declarations indexed by buffer id.
#[derive(Debug)]
pub struct Effects {
    pub access: Vec<Access>,
    /// When true on an `InOut` buffer, writes to coordinates whose outermost axis index is `0`
    /// are forbidden; old state bits are preserved and the output formula remains checked at
    /// those coordinates. Protected `In`/`Out` declarations are rejected by well-formedness.
    pub null_slot_protected: Vec<bool>,
}

// The contract specifies answers and allowed observations, not how to
// compute them. No launch, execution order or hardware profile is an input
// to `semantics::spec_valid`.
/// Immutable operator specification.
#[derive(Debug)]
pub struct OpSpec {
    pub domain: Domain,
    pub math: Math,
    pub numerics: Numerics,
    pub effects: Effects,
}

} // verus!
