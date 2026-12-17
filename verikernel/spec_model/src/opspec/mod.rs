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
//! The data types are ordinary immutable Rust values. All evaluation, definedness, domain and
//! satisfaction decisions live in pure `spec fn` definitions over that data. No checker predicate
//! appears in the specification, and every accepted field participates in a precondition or
//! conclusion.
use crate::{CoreDy, CoreValueRange};
use vstd::prelude::*;

pub mod expr;
#[cfg(verus_only)]
pub mod proof_tests;
pub mod semantics;
pub mod tensor;
pub mod value;

verus! {

/// Element storage type. Quantized formats decode to finite exact ideal reals.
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

/// Domain dimension of an operator specification.
#[derive(Debug)]
pub struct Domain {
    pub dims: Vec<DimBound>,
    pub scalars: Vec<ScalarDecl>,
    pub buffers: Vec<BufferDecl>,
    /// Explicit boolean input constraints evaluated over dimensions, scalars and readable buffers.
    pub constraints: Vec<Expr>,
}

/// Exact scalar value sort used for expression typing.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Sort {
    Bool,
    Int,
    Real,
}

/// Exact scalar unary operations. `ToInt` is only defined for integral real values; `Floor`
/// explicitly truncates toward negative infinity. Analytic functions are exact real series.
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

/// Generic expression over exact integers, booleans and ideal reals with explicit tensor
/// indexing, conditionals, finite reductions, finite recurrences, storage casts and quantization.
/// Local binders use de Bruijn indices: local `0` is the innermost binder.
#[derive(Debug)]
pub enum Expr {
    BoolLit { bool_val: bool },
    IntLit { int_val: i64 },
    RealLit { real_val: CoreDy },
    /// Exact symbolic dimension value.
    Dim { id: u32 },
    /// Decoded scalar parameter value.
    Scalar { id: u32 },
    /// Output coordinate along `axis` of the tensor defined by the enclosing `OutputDef`.
    Coord { axis: u32 },
    /// Bound local variable; `depth` counts binders from innermost outwards.
    Local { depth: u32 },
    /// Row-major flat indexing into a declared readable (`In` or `InOut`) buffer's old tensor.
    Read { buf: u32, index: Box<Expr> },
    /// Exact extent of a buffer shape axis.
    Length { buf: u32, axis: u32 },
    If { cond: Box<Expr>, then_expr: Box<Expr>, else_expr: Box<Expr> },
    Unary { unary_op: UnaryOp, arg: Box<Expr> },
    Binary { binary_op: BinaryOp, lhs: Box<Expr>, rhs: Box<Expr> },
    /// Explicit storage cast: nearest finite code, reject overflow to infinity for binary floats,
    /// require a defined unique nearest code for non-integer storage, and return the exact
    /// decoded real value.
    Cast { to: Storage, arg: Box<Expr> },
    /// Explicit quantization: saturating nearest-even bit pattern for integer storage and a
    /// defined unique nearest finite code for non-integer storage.
    Quantize { to: Storage, arg: Box<Expr> },
    /// Decode a finite storage bit pattern into its exact integer/ideal-real value.
    Decode { from: Storage, bits: Box<Expr> },
    /// Finite reduction over `[lo, hi)`; body binds the exact integer index as local `0`.
    Reduce { kind: ReduceKind, lo: Box<Expr>, hi: Box<Expr>, body: Box<Expr> },
    /// Finite recurrence over `[lo, hi)`; step binds index as local `0` and accumulator as `1`.
    Fold { init: Box<Expr>, lo: Box<Expr>, hi: Box<Expr>, step: Box<Expr> },
    /// Explicit pure let binding; body binds `value` as local `0`.
    Let { value: Box<Expr>, body: Box<Expr> },
}

/// Definition of one output tensor. The body is evaluated for every coordinate of `target`'
/// declared shape with `Coord(axis)` bound to that coordinate and no local binders.
#[derive(Debug)]
pub struct OutputDef {
    pub target: u32,
    pub body: Expr,
}

/// Mathematical definitions of every output tensor. At least one output definition is required;
/// every `Out`/`InOut` buffer must have exactly one output definition and `In` buffers must never
/// be targets.
#[derive(Debug)]
pub struct Math {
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

/// Numerical mode and per-output policy.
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

/// Immutable operator specification.
#[derive(Debug)]
pub struct OpSpec {
    pub domain: Domain,
    pub math: Math,
    pub numerics: Numerics,
    pub effects: Effects,
}

} // verus!
