//! Minimal orthogonal single-step GPU command buffer IR (`StepGraph`) and error taxonomy.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::{Deserialize, Serialize};

// ============================================================================
// Structured Error Attribution
// ============================================================================

/// Explicit runtime blame categories across all `veriengine` crates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ErrorCategory {
    /// Static graph, configuration, or contract authoring mistake.
    Verify,
    /// Missing cubin/fatbin, SHA-256 mismatch, parameter ABI mismatch, or forbidden SASS.
    KernelArtifact,
    /// Checkpoint tensor shape/dtype mismatch against declared weight bindings.
    WeightArtifact,
    /// Out-of-bounds runtime input, missing call argument, or unbound peer table.
    CallerApi,
    /// Driver or hardware execution failure.
    CudaDriver,
}

impl fmt::Display for ErrorCategory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            ErrorCategory::Verify => "Verify",
            ErrorCategory::KernelArtifact => "KernelArtifact",
            ErrorCategory::WeightArtifact => "WeightArtifact",
            ErrorCategory::CallerApi => "CallerApi",
            ErrorCategory::CudaDriver => "CudaDriver",
        };
        f.write_str(label)
    }
}

/// Structured diagnostic naming the offending object along with expected vs actual values.
#[must_use]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Diagnostic {
    pub category: ErrorCategory,
    pub subject: String,
    pub expected: String,
    pub actual: String,
    pub message: String,
}

impl Diagnostic {
    /// Creates a structured diagnostic with explicit blame attribution.
    pub fn new(
        category: ErrorCategory,
        subject: impl Into<String>,
        expected: impl Into<String>,
        actual: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            category,
            subject: subject.into(),
            expected: expected.into(),
            actual: actual.into(),
            message: message.into(),
        }
    }

    /// Creates a `Verify`-category diagnostic.
    pub fn verify(
        subject: impl Into<String>,
        expected: impl Into<String>,
        actual: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self::new(ErrorCategory::Verify, subject, expected, actual, message)
    }

    /// Creates a `KernelArtifact`-category diagnostic.
    pub fn kernel_artifact(
        subject: impl Into<String>,
        expected: impl Into<String>,
        actual: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self::new(
            ErrorCategory::KernelArtifact,
            subject,
            expected,
            actual,
            message,
        )
    }

    /// Creates a `WeightArtifact`-category diagnostic.
    pub fn weight_artifact(
        subject: impl Into<String>,
        expected: impl Into<String>,
        actual: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self::new(
            ErrorCategory::WeightArtifact,
            subject,
            expected,
            actual,
            message,
        )
    }

    /// Creates a `CallerApi`-category diagnostic.
    pub fn caller_api(
        subject: impl Into<String>,
        expected: impl Into<String>,
        actual: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self::new(ErrorCategory::CallerApi, subject, expected, actual, message)
    }

    /// Creates a `CudaDriver`-category diagnostic.
    pub fn cuda_driver(
        subject: impl Into<String>,
        expected: impl Into<String>,
        actual: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self::new(
            ErrorCategory::CudaDriver,
            subject,
            expected,
            actual,
            message,
        )
    }
}

impl From<VerifyErrors> for Diagnostic {
    fn from(err: VerifyErrors) -> Self {
        Self::verify(
            "StepGraph",
            "verified StepGraph with 0 diagnostics",
            format!("{} verification error(s)", err.len()),
            err.to_string(),
        )
    }
}

impl From<Diagnostic> for VerifyErrors {
    fn from(diag: Diagnostic) -> Self {
        Self {
            diagnostics: vec![diag],
        }
    }
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[{}] {}: {} (expected {}, got {})",
            self.category, self.subject, self.message, self.expected, self.actual
        )
    }
}

impl std::error::Error for Diagnostic {}

/// Collection of all static diagnostics discovered in a single verification pass.
#[must_use]
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifyErrors {
    pub diagnostics: Vec<Diagnostic>,
}

impl VerifyErrors {
    /// Creates an empty diagnostic collection.
    pub fn new() -> Self {
        Self {
            diagnostics: Vec::new(),
        }
    }

    /// Appends one diagnostic.
    pub fn push(&mut self, diag: Diagnostic) {
        self.diagnostics.push(diag);
    }

    /// Returns `true` if no diagnostics were recorded.
    pub fn is_empty(&self) -> bool {
        self.diagnostics.is_empty()
    }

    /// Number of recorded diagnostics.
    pub fn len(&self) -> usize {
        self.diagnostics.len()
    }
}

impl fmt::Display for VerifyErrors {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "verification failed with {} error(s):",
            self.diagnostics.len()
        )?;
        for diag in &self.diagnostics {
            writeln!(f, "  - {diag}")?;
        }
        Ok(())
    }
}

impl std::error::Error for VerifyErrors {}

// ============================================================================
// Strongly Typed Arena Handle IDs
// ============================================================================

macro_rules! define_id {
    ($name:ident, $inner:ty, $doc:expr) => {
        #[doc = $doc]
        #[derive(
            Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
        )]
        #[serde(transparent)]
        pub struct $name(pub $inner);

        impl $name {
            /// Returns the dense zero-based index backing this handle.
            #[must_use]
            pub const fn index(self) -> usize {
                self.0 as usize
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}({})", stringify!($name), self.0)
            }
        }
    };
}

define_id!(
    VarId,
    u32,
    "Typed handle referencing a `VarDecl` in a [`StepGraph`]."
);
define_id!(
    GroupId,
    u32,
    "Typed handle referencing a `GroupDecl` in a [`StepGraph`]."
);
define_id!(
    BufId,
    u32,
    "Typed handle referencing a `BufferDecl` in a [`StepGraph`]."
);
define_id!(
    StateId,
    u32,
    "Typed handle referencing a `StateDecl` in a [`StepGraph`]."
);
define_id!(
    ModuleId,
    u32,
    "Typed handle referencing a `ModuleDecl` in a [`StepGraph`]."
);
define_id!(
    OpId,
    u32,
    "Typed handle referencing an `OpDecl` in a [`StepGraph`]."
);
define_id!(
    ProgramId,
    u32,
    "Typed handle referencing a `ProgramDecl` in a [`StepGraph`]."
);
define_id!(
    CallId,
    u32,
    "Stable typed handle identifying a `CallDecl` within a `ProgramDecl`."
);
define_id!(
    ParamIdx,
    u16,
    "Typed index referencing an `OpParam` inside an `OpDecl`."
);
define_id!(
    LocalIdx,
    u16,
    "Typed index referencing a `LocalTempDecl` inside an `OpDecl`."
);

// ============================================================================
// Element Data Types & Typed Kernel Constants
// ============================================================================

/// Strongly typed buffer, scalar, and TMA element data types.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum DType {
    F32,
    F16,
    BF16,
    FP8E4M3,
    FP8E5M2,
    FP8E8M0,
    FP4E2M1,
    I8,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
}

impl DType {
    /// Element width in bits (4 for packed FP4).
    pub const fn element_bits(self) -> u64 {
        match self {
            DType::FP4E2M1 => 4,
            DType::FP8E4M3 | DType::FP8E5M2 | DType::FP8E8M0 | DType::I8 | DType::U8 => 8,
            DType::F16 | DType::BF16 | DType::U16 => 16,
            DType::F32 | DType::I32 | DType::U32 => 32,
            DType::I64 | DType::U64 => 64,
        }
    }

    /// Exact byte width for byte-addressable scalar types (`None` for sub-byte FP4).
    pub const fn scalar_bytes(self) -> Option<u32> {
        match self {
            DType::FP4E2M1 => None,
            DType::FP8E4M3 | DType::FP8E5M2 | DType::FP8E8M0 | DType::I8 | DType::U8 => Some(1),
            DType::F16 | DType::BF16 | DType::U16 => Some(2),
            DType::F32 | DType::I32 | DType::U32 => Some(4),
            DType::I64 | DType::U64 => Some(8),
        }
    }

    /// Maximum unsigned value representable by an integer scalar dtype (`None` for floats / sub-byte).
    pub const fn max_int_value(self) -> Option<u64> {
        match self {
            DType::U8 => Some(0xFF),
            DType::U16 => Some(0xFFFF),
            DType::U32 => Some(0xFFFF_FFFF),
            DType::U64 => Some(u64::MAX),
            DType::I8 => Some(0x7F),
            DType::I32 => Some(0x7FFF_FFFF),
            DType::I64 => Some(0x7FFF_FFFF_FFFF_FFFF),
            DType::F32
            | DType::F16
            | DType::BF16
            | DType::FP8E4M3
            | DType::FP8E5M2
            | DType::FP8E8M0
            | DType::FP4E2M1 => None,
        }
    }

    /// Computes total byte size for `count` packed elements (rounding up for packed sub-byte types).
    pub fn bytes_for_elements(self, count: u64) -> Option<u64> {
        let total_bits = count.checked_mul(self.element_bits())?;
        Some(total_bits.div_ceil(8))
    }
}

/// Strongly typed scalar constant passed to a bare CUDA kernel or op `Const` parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ScalarConst {
    /// IEEE-754 `f32` stored as exact raw bits for deterministic equality and hashing.
    F32(u32),
    /// IEEE-754 `f16` stored as raw bits.
    F16(u16),
    /// `bf16` stored as raw bits.
    BF16(u16),
    I8(i8),
    I32(i32),
    I64(i64),
    U8(u8),
    U16(u16),
    U32(u32),
    U64(u64),
}

impl ScalarConst {
    /// Constructs a [`ScalarConst::F32`] from an `f32` value.
    #[must_use]
    pub fn f32(v: f32) -> Self {
        Self::F32(v.to_bits())
    }

    /// Returns the matching [`DType`].
    #[must_use]
    pub const fn dtype(self) -> DType {
        match self {
            ScalarConst::F32(_) => DType::F32,
            ScalarConst::F16(_) => DType::F16,
            ScalarConst::BF16(_) => DType::BF16,
            ScalarConst::I8(_) => DType::I8,
            ScalarConst::I32(_) => DType::I32,
            ScalarConst::I64(_) => DType::I64,
            ScalarConst::U8(_) => DType::U8,
            ScalarConst::U16(_) => DType::U16,
            ScalarConst::U32(_) => DType::U32,
            ScalarConst::U64(_) => DType::U64,
        }
    }

    /// Returns the exact little-endian ABI byte width.
    #[must_use]
    pub const fn byte_width(self) -> usize {
        match self {
            ScalarConst::I8(_) | ScalarConst::U8(_) => 1,
            ScalarConst::F16(_) | ScalarConst::BF16(_) | ScalarConst::U16(_) => 2,
            ScalarConst::F32(_) | ScalarConst::I32(_) | ScalarConst::U32(_) => 4,
            ScalarConst::I64(_) | ScalarConst::U64(_) => 8,
        }
    }
}

/// Encodes the raw little-endian bytes of `val` into `out` (returning bytes written).
pub fn encode_scalar_le_bytes(val: ScalarConst, out: &mut [u8; 8]) -> usize {
    match val {
        ScalarConst::I8(v) => {
            out[..1].copy_from_slice(&v.to_le_bytes());
            1
        }
        ScalarConst::U8(v) => {
            out[0] = v;
            1
        }
        ScalarConst::F16(v) | ScalarConst::BF16(v) | ScalarConst::U16(v) => {
            out[..2].copy_from_slice(&v.to_le_bytes());
            2
        }
        ScalarConst::F32(v) | ScalarConst::U32(v) => {
            out[..4].copy_from_slice(&v.to_le_bytes());
            4
        }
        ScalarConst::I32(v) => {
            out[..4].copy_from_slice(&v.to_le_bytes());
            4
        }
        ScalarConst::I64(v) => {
            out[..8].copy_from_slice(&v.to_le_bytes());
            8
        }
        ScalarConst::U64(v) => {
            out[..8].copy_from_slice(&v.to_le_bytes());
            8
        }
    }
}

// ============================================================================
// Closed Monotone Dimension Expressions (`DimExpr`)
// ============================================================================

/// Closed monotone unsigned arithmetic expression for buffer shapes, launch grids, shared memory,
/// byte offsets, and kernel integer dimensions.
///
/// Branches and loops are excluded by design so every expression admits exact static upper and
/// lower bounds at verification time.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DimExpr {
    Const(u64),
    /// References a graph-level runtime variable (valid in `StepGraph` buffers and `Program` calls).
    Var(VarId),
    /// References an op's own `ParamKind::Dim` parameter (valid only inside `OpDecl`).
    Param(ParamIdx),
    /// Load-time resolved 0-based SPMD rank index (`0..group.size`) within topology `GroupId`.
    Rank(GroupId),
    Add(Box<DimExpr>, Box<DimExpr>),
    Mul(Box<DimExpr>, Box<DimExpr>),
    CeilDiv(Box<DimExpr>, u64),
    Clamp {
        expr: Box<DimExpr>,
        start: u64,
        len: u64,
    },
}

/// Structured error returned when evaluating a [`DimExpr`] or computing its static bounds.
#[must_use]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DimExprError {
    /// Referenced variable ID was out of range.
    UnboundVar { id: VarId },
    /// Referenced op parameter index was out of range or not a `Dim` param.
    UnboundParam { idx: ParamIdx },
    /// Referenced topology group ID was out of range or had zero size.
    UnboundGroup { id: GroupId },
    /// `Var` appeared inside an `OpDecl` or `Param` appeared outside an `OpDecl`.
    IllegalScope { detail: String },
    /// `CeilDiv` divisor evaluated to zero.
    DivisionByZero,
    /// `Mul` overflowed `u64::MAX`.
    MulOverflow { lhs: u64, rhs: u64 },
    /// `Add` overflowed `u64::MAX`.
    AddOverflow { lhs: u64, rhs: u64 },
}

impl fmt::Display for DimExprError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DimExprError::UnboundVar { id } => write!(f, "unbound var `{id}`"),
            DimExprError::UnboundParam { idx } => write!(f, "unbound dim param `{idx}`"),
            DimExprError::UnboundGroup { id } => write!(f, "unbound or zero-size group `{id}`"),
            DimExprError::IllegalScope { detail } => f.write_str(detail),
            DimExprError::DivisionByZero => f.write_str("ceil_div divisor must be >= 1, got 0"),
            DimExprError::MulOverflow { lhs, rhs } => write!(f, "overflow in mul({lhs}, {rhs})"),
            DimExprError::AddOverflow { lhs, rhs } => write!(f, "overflow in add({lhs}, {rhs})"),
        }
    }
}

impl std::error::Error for DimExprError {}

impl DimExpr {
    /// Constant `u64` expression.
    #[must_use]
    pub const fn constant(v: u64) -> Self {
        Self::Const(v)
    }

    /// Reference to graph-level runtime variable `id`.
    #[must_use]
    pub const fn var(id: VarId) -> Self {
        Self::Var(id)
    }

    /// Reference to op-local `ParamKind::Dim` parameter `idx`.
    #[must_use]
    pub const fn param(idx: ParamIdx) -> Self {
        Self::Param(idx)
    }

    /// Reference to the 0-based SPMD rank index (`0..group.size`) within topology `group`.
    #[must_use]
    pub const fn rank(group: GroupId) -> Self {
        Self::Rank(group)
    }

    /// Computes `ceil_div(self, divisor)`.
    #[must_use]
    pub fn ceil_div(self, divisor: u64) -> Self {
        Self::CeilDiv(Box::new(self), divisor)
    }

    /// Computes `self * rhs` with constant-folding when both sides are constants.
    #[must_use]
    pub fn mul_expr(self, rhs: impl Into<DimExpr>) -> Self {
        let rhs = rhs.into();
        match (&self, &rhs) {
            (DimExpr::Const(1), _) => rhs,
            (_, DimExpr::Const(1)) => self,
            (DimExpr::Const(a), DimExpr::Const(b)) => match a.checked_mul(*b) {
                Some(prod) => DimExpr::Const(prod),
                None => DimExpr::Mul(Box::new(self), Box::new(rhs)),
            },
            _ => DimExpr::Mul(Box::new(self), Box::new(rhs)),
        }
    }

    /// Computes `self + rhs` with constant-folding when both sides are constants.
    #[must_use]
    pub fn add_expr(self, rhs: impl Into<DimExpr>) -> Self {
        let rhs = rhs.into();
        match (&self, &rhs) {
            (DimExpr::Const(0), _) => rhs,
            (_, DimExpr::Const(0)) => self,
            (DimExpr::Const(a), DimExpr::Const(b)) => match a.checked_add(*b) {
                Some(sum) => DimExpr::Const(sum),
                None => DimExpr::Add(Box::new(self), Box::new(rhs)),
            },
            _ => DimExpr::Add(Box::new(self), Box::new(rhs)),
        }
    }

    /// Computes `clamp(self, start, len)` mapping into `[0, len]`.
    #[must_use]
    pub fn clamp(self, start: u64, len: u64) -> Self {
        Self::Clamp {
            expr: Box::new(self),
            start,
            len,
        }
    }

    /// Builds the product of a list of shape dimensions (`1` when empty).
    #[must_use]
    pub fn product(dims: &[DimExpr]) -> Self {
        let mut acc = DimExpr::Const(1);
        for dim in dims {
            acc = acc.mul_expr(dim.clone());
        }
        acc
    }

    /// Returns `true` when this expression is a rank-invariant constant (no `Var`, `Param`, or `Rank`).
    #[must_use]
    pub fn is_const(&self) -> bool {
        match self {
            DimExpr::Const(_) => true,
            DimExpr::Var(_) | DimExpr::Param(_) | DimExpr::Rank(_) => false,
            DimExpr::Add(a, b) | DimExpr::Mul(a, b) => a.is_const() && b.is_const(),
            DimExpr::CeilDiv(inner, _) | DimExpr::Clamp { expr: inner, .. } => inner.is_const(),
        }
    }

    /// Returns `true` when this expression contains no runtime `Var` or `Param` references
    /// (allowing load-time-resolved `DimExpr::Rank`).
    #[must_use]
    pub fn has_no_runtime_vars(&self) -> bool {
        match self {
            DimExpr::Const(_) | DimExpr::Rank(_) => true,
            DimExpr::Var(_) | DimExpr::Param(_) => false,
            DimExpr::Add(a, b) | DimExpr::Mul(a, b) => {
                a.has_no_runtime_vars() && b.has_no_runtime_vars()
            }
            DimExpr::CeilDiv(inner, _) | DimExpr::Clamp { expr: inner, .. } => {
                inner.has_no_runtime_vars()
            }
        }
    }

    /// Returns `true` when this expression references any `DimExpr::Rank`.
    #[must_use]
    pub fn contains_rank(&self) -> bool {
        match self {
            DimExpr::Rank(_) => true,
            DimExpr::Const(_) | DimExpr::Var(_) | DimExpr::Param(_) => false,
            DimExpr::Add(a, b) | DimExpr::Mul(a, b) => a.contains_rank() || b.contains_rank(),
            DimExpr::CeilDiv(inner, _) | DimExpr::Clamp { expr: inner, .. } => {
                inner.contains_rank()
            }
        }
    }
}

/// Collects all graph-level [`VarId`] references in `expr`.
pub fn collect_dim_vars(expr: &DimExpr, out: &mut BTreeSet<VarId>) {
    match expr {
        DimExpr::Const(_) | DimExpr::Param(_) | DimExpr::Rank(_) => {}
        DimExpr::Var(id) => {
            out.insert(*id);
        }
        DimExpr::Add(a, b) | DimExpr::Mul(a, b) => {
            collect_dim_vars(a, out);
            collect_dim_vars(b, out);
        }
        DimExpr::CeilDiv(inner, _) | DimExpr::Clamp { expr: inner, .. } => {
            collect_dim_vars(inner, out);
        }
    }
}

/// Collects all topology [`GroupId`] references from `DimExpr::Rank` nodes in `expr`.
pub fn collect_dim_groups(expr: &DimExpr, out: &mut BTreeSet<GroupId>) {
    match expr {
        DimExpr::Const(_) | DimExpr::Var(_) | DimExpr::Param(_) => {}
        DimExpr::Rank(id) => {
            out.insert(*id);
        }
        DimExpr::Add(a, b) | DimExpr::Mul(a, b) => {
            collect_dim_groups(a, out);
            collect_dim_groups(b, out);
        }
        DimExpr::CeilDiv(inner, _) | DimExpr::Clamp { expr: inner, .. } => {
            collect_dim_groups(inner, out);
        }
    }
}

/// Collects all op-local [`ParamIdx`] references in `expr`.
pub(crate) fn collect_dim_params(expr: &DimExpr, out: &mut BTreeSet<ParamIdx>) {
    match expr {
        DimExpr::Const(_) | DimExpr::Var(_) | DimExpr::Rank(_) => {}
        DimExpr::Param(idx) => {
            out.insert(*idx);
        }
        DimExpr::Add(a, b) | DimExpr::Mul(a, b) => {
            collect_dim_params(a, out);
            collect_dim_params(b, out);
        }
        DimExpr::CeilDiv(inner, _) | DimExpr::Clamp { expr: inner, .. } => {
            collect_dim_params(inner, out);
        }
    }
}

/// Substitutes every `DimExpr::Param(idx)` in `expr` with its call-site [`DimExpr`].
pub fn substitute_dim_params(
    expr: &DimExpr,
    bindings: &[Option<&DimExpr>],
) -> Result<DimExpr, DimExprError> {
    match expr {
        DimExpr::Const(v) => Ok(DimExpr::Const(*v)),
        DimExpr::Rank(g) => Ok(DimExpr::Rank(*g)),
        DimExpr::Var(id) => Err(DimExprError::IllegalScope {
            detail: format!("op-scoped DimExpr must not reference graph var `{id}`"),
        }),
        DimExpr::Param(idx) => match bindings.get(idx.index()).and_then(|opt| *opt) {
            Some(bound) => Ok(bound.clone()),
            None => Err(DimExprError::UnboundParam { idx: *idx }),
        },
        DimExpr::Add(a, b) => {
            Ok(substitute_dim_params(a, bindings)?.add_expr(substitute_dim_params(b, bindings)?))
        }
        DimExpr::Mul(a, b) => {
            Ok(substitute_dim_params(a, bindings)?.mul_expr(substitute_dim_params(b, bindings)?))
        }
        DimExpr::CeilDiv(inner, d) => {
            if *d == 0 {
                return Err(DimExprError::DivisionByZero);
            }
            Ok(substitute_dim_params(inner, bindings)?.ceil_div(*d))
        }
        DimExpr::Clamp { expr, start, len } => {
            Ok(substitute_dim_params(expr, bindings)?.clamp(*start, *len))
        }
    }
}

fn eval_dim_with<FV, FP, FG>(
    expr: &DimExpr,
    resolve_var: &FV,
    resolve_param: &FP,
    resolve_rank: &FG,
) -> Result<u64, DimExprError>
where
    FV: Fn(VarId) -> Result<u64, DimExprError>,
    FP: Fn(ParamIdx) -> Result<u64, DimExprError>,
    FG: Fn(GroupId) -> Result<u64, DimExprError>,
{
    match expr {
        DimExpr::Const(v) => Ok(*v),
        DimExpr::Var(id) => resolve_var(*id),
        DimExpr::Param(idx) => resolve_param(*idx),
        DimExpr::Rank(id) => resolve_rank(*id),
        DimExpr::Add(a, b) => {
            let lhs = eval_dim_with(a, resolve_var, resolve_param, resolve_rank)?;
            let rhs = eval_dim_with(b, resolve_var, resolve_param, resolve_rank)?;
            lhs.checked_add(rhs)
                .ok_or(DimExprError::AddOverflow { lhs, rhs })
        }
        DimExpr::Mul(a, b) => {
            let lhs = eval_dim_with(a, resolve_var, resolve_param, resolve_rank)?;
            let rhs = eval_dim_with(b, resolve_var, resolve_param, resolve_rank)?;
            lhs.checked_mul(rhs)
                .ok_or(DimExprError::MulOverflow { lhs, rhs })
        }
        DimExpr::CeilDiv(inner, divisor) => {
            if *divisor == 0 {
                return Err(DimExprError::DivisionByZero);
            }
            let val = eval_dim_with(inner, resolve_var, resolve_param, resolve_rank)?;
            Ok(val.div_ceil(*divisor))
        }
        DimExpr::Clamp { expr, start, len } => {
            let val = eval_dim_with(expr, resolve_var, resolve_param, resolve_rank)?;
            Ok(val.saturating_sub(*start).min(*len))
        }
    }
}

/// Evaluates a rank-free graph-scoped [`DimExpr`] against dense runtime variable values indexed by [`VarId`].
pub fn eval_dim_vars(expr: &DimExpr, var_vals: &[u64]) -> Result<u64, DimExprError> {
    eval_dim_vars_with_ranks(expr, var_vals, &[])
}

/// Evaluates a graph-scoped [`DimExpr`] against dense runtime variable values indexed by [`VarId`]
/// and local group ranks indexed by [`GroupId`].
pub fn eval_dim_vars_with_ranks(
    expr: &DimExpr,
    var_vals: &[u64],
    group_ranks: &[u32],
) -> Result<u64, DimExprError> {
    eval_dim_with(
        expr,
        &|id| {
            var_vals
                .get(id.index())
                .copied()
                .ok_or(DimExprError::UnboundVar { id })
        },
        &|idx| {
            Err(DimExprError::IllegalScope {
                detail: format!("graph-scoped DimExpr must not reference op param `{idx}`"),
            })
        },
        &|id| {
            group_ranks
                .get(id.index())
                .map(|&r| u64::from(r))
                .ok_or(DimExprError::UnboundGroup { id })
        },
    )
}

/// Evaluates the exact static upper bound of a rank-free `expr` using each variable's declared `max`.
pub fn max_dim_bound(expr: &DimExpr, vars: &[VarDecl]) -> Result<u64, DimExprError> {
    max_dim_bound_with_groups(expr, vars, &[])
}

/// Evaluates the exact static upper bound of `expr` using each variable's declared `max` and
/// `group.size - 1` for each [`DimExpr::Rank`].
pub fn max_dim_bound_with_groups(
    expr: &DimExpr,
    vars: &[VarDecl],
    groups: &[GroupDecl],
) -> Result<u64, DimExprError> {
    eval_dim_with(
        expr,
        &|id| {
            vars.get(id.index())
                .map(|v| v.max)
                .ok_or(DimExprError::UnboundVar { id })
        },
        &|idx| {
            Err(DimExprError::IllegalScope {
                detail: format!("graph-scoped DimExpr must not reference op param `{idx}`"),
            })
        },
        &|id| {
            groups
                .get(id.index())
                .and_then(|g| g.size.checked_sub(1))
                .map(u64::from)
                .ok_or(DimExprError::UnboundGroup { id })
        },
    )
}

/// Evaluates the exact static lower bound of `expr` using each declared runtime variable's
/// `min` bound (optionally raised by `var_min_overrides`, e.g. from a `WhenRange` guard) and
/// `0` for every declared [`DimExpr::Rank`].
pub(crate) fn min_dim_bound_with_overrides(
    expr: &DimExpr,
    vars: &[VarDecl],
    groups: &[GroupDecl],
    var_min_overrides: &[(VarId, u64)],
) -> Result<u64, DimExprError> {
    eval_dim_with(
        expr,
        &|id| {
            vars.get(id.index())
                .map(|v| {
                    let mut lo = v.min;
                    for &(oid, omin) in var_min_overrides {
                        if oid == id {
                            lo = lo.max(omin);
                        }
                    }
                    lo
                })
                .ok_or(DimExprError::UnboundVar { id })
        },
        &|idx| {
            Err(DimExprError::IllegalScope {
                detail: format!("graph-scoped DimExpr must not reference op param `{idx}`"),
            })
        },
        &|id| {
            groups
                .get(id.index())
                .filter(|g| g.size > 0)
                .map(|_| 0u64)
                .ok_or(DimExprError::UnboundGroup { id })
        },
    )
}

/// Evaluates the exact static lower bound of `expr` using each declared runtime variable's `min`
/// bound and `0` for every declared [`DimExpr::Rank`].
pub(crate) fn min_dim_bound(
    expr: &DimExpr,
    vars: &[VarDecl],
    groups: &[GroupDecl],
) -> Result<u64, DimExprError> {
    min_dim_bound_with_overrides(expr, vars, groups, &[])
}

impl From<u64> for DimExpr {
    fn from(value: u64) -> Self {
        Self::Const(value)
    }
}

impl From<VarId> for DimExpr {
    fn from(id: VarId) -> Self {
        Self::Var(id)
    }
}

impl From<ParamIdx> for DimExpr {
    fn from(idx: ParamIdx) -> Self {
        Self::Param(idx)
    }
}

impl std::ops::Mul<u64> for DimExpr {
    type Output = Self;
    fn mul(self, rhs: u64) -> Self::Output {
        DimExpr::mul_expr(self, rhs)
    }
}

impl std::ops::Mul<DimExpr> for DimExpr {
    type Output = Self;
    fn mul(self, rhs: DimExpr) -> Self::Output {
        DimExpr::mul_expr(self, rhs)
    }
}

impl std::ops::Add<u64> for DimExpr {
    type Output = Self;
    fn add(self, rhs: u64) -> Self::Output {
        DimExpr::add_expr(self, rhs)
    }
}

impl std::ops::Add<DimExpr> for DimExpr {
    type Output = Self;
    fn add(self, rhs: DimExpr) -> Self::Output {
        DimExpr::add_expr(self, rhs)
    }
}

impl std::ops::Mul<u64> for VarId {
    type Output = DimExpr;
    fn mul(self, rhs: u64) -> Self::Output {
        DimExpr::Var(self).mul_expr(rhs)
    }
}

impl std::ops::Add<u64> for VarId {
    type Output = DimExpr;
    fn add(self, rhs: u64) -> Self::Output {
        DimExpr::Var(self).add_expr(rhs)
    }
}

impl std::ops::Mul<u64> for ParamIdx {
    type Output = DimExpr;
    fn mul(self, rhs: u64) -> Self::Output {
        DimExpr::Param(self).mul_expr(rhs)
    }
}

impl std::ops::Add<u64> for ParamIdx {
    type Output = DimExpr;
    fn add(self, rhs: u64) -> Self::Output {
        DimExpr::Param(self).add_expr(rhs)
    }
}

// ============================================================================
// Graph Resources: Vars, Topology Groups, Buffers, States, Modules
// ============================================================================

const fn default_var_min() -> u64 {
    1
}

/// Caller-supplied runtime scalar dimension with static bounds `min <= val <= max` (`max >= 1`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VarDecl {
    pub name: String,
    #[serde(default = "default_var_min")]
    pub min: u64,
    pub max: u64,
}

/// SPMD rank-group topology declaration shared across all ranks.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroupDecl {
    pub name: String,
    pub size: u32,
}

/// Access direction shared by `BufferKind::Io` and `OpParam`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Access {
    In,
    Out,
    InOut,
}

impl Access {
    /// Returns `true` when this access reads the resource.
    #[must_use]
    pub const fn is_read(self) -> bool {
        matches!(self, Access::In | Access::InOut)
    }

    /// Returns `true` when this access writes the resource.
    #[must_use]
    pub const fn is_write(self) -> bool {
        matches!(self, Access::Out | Access::InOut)
    }
}

/// Initialization origin of a resident `BufferKind::Weight` buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum WeightOrigin {
    /// Loaded into GPU device memory from an external checkpoint binding before `Init`/`Step`.
    External,
    /// Loaded into NUMA-bound, device-mapped (`UVA`) pinned host memory from an external
    /// checkpoint binding before `Init`/`Step` (zero HBM footprint; readable by GPU gather kernels).
    HostMapped,
    /// Produced on GPU by a `ProgramKind::Init` program.
    Derived,
}

/// Orthogonal lifecycle and ownership kind of a declared GPU/host buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum BufferKind {
    /// Caller-exchanged step I/O buffer (`In`, `Out`, or `InOut`).
    Io(Access),
    /// Resident read-only model weight (writable only in `ProgramKind::Init`).
    Weight { origin: WeightOrigin },
    /// Load-time temporary checkpoint buffer readable only in `ProgramKind::Init` and freed after last use.
    Staging,
    /// Step-local scratch buffer unwritten at step entry (eligible for shared workspace arena reuse).
    Workspace,
    /// Persistent fixed-size read-write buffer preserved across steps and graph swaps.
    Carry,
    /// Read-only multi-GPU base-address table (`u64[group.size]`) populated during peer connect
    /// from the exported unicast VMM backing of `target`.
    Peer { group: GroupId, target: BufId },
    /// Hardware NVSwitch multicast VA alias (`cuMulticast*`) mapped over `target`'s exported VMM backing.
    Multicast { group: GroupId, target: BufId },
}

/// Strongly typed buffer declaration with explicit element shape.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BufferDecl {
    pub name: String,
    pub kind: BufferKind,
    pub dtype: DType,
    /// Non-empty element shape dimensions; byte capacity is derived automatically via `dtype`.
    pub shape: Vec<DimExpr>,
    /// Whether this buffer is exported via VMM/Fabric for peer access.
    pub export: bool,
}

impl BufferDecl {
    /// Returns the total element count expression (`product(shape)`).
    #[must_use]
    pub fn element_count_expr(&self) -> DimExpr {
        DimExpr::product(&self.shape)
    }

    /// Evaluates the exact static maximum byte size of this buffer.
    pub fn max_bytes(&self, vars: &[VarDecl]) -> Result<u64, DimExprError> {
        let max_elems = max_dim_bound(&self.element_count_expr(), vars)?;
        self.dtype
            .bytes_for_elements(max_elems)
            .ok_or(DimExprError::MulOverflow {
                lhs: max_elems,
                rhs: self.dtype.element_bits(),
            })
    }

    /// Evaluates the runtime byte size of this buffer for concrete variable values.
    pub fn eval_bytes(&self, var_vals: &[u64]) -> Result<u64, DimExprError> {
        let elems = eval_dim_vars(&self.element_count_expr(), var_vals)?;
        self.dtype
            .bytes_for_elements(elems)
            .ok_or(DimExprError::MulOverflow {
                lhs: elems,
                rhs: self.dtype.element_bits(),
            })
    }
}

/// Plane byte alignment inside a merged persistent state frame (128 B).
pub const STATE_PLANE_ALIGNMENT_BYTES: u64 = 128;

/// Physical frame stride alignment for persistent state arenas (4096 B).
pub const STATE_FRAME_ALIGNMENT_BYTES: u64 = 4096;

/// Opaque dynamic persistent state pool layout managed by the runtime state pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum StateKind {
    Paged {
        bytes_per_token: u64,
        tokens_per_page: u32,
    },
    PerSeq {
        bytes_per_seq: u64,
    },
}

/// Distributed sharding mode referencing a topology group.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum StateShardDecl {
    ByPosition { group: GroupId },
    ByHeads { group: GroupId, segments: u32 },
}

/// Persistent fixed-address dynamic state pool declaration referenced by kernels.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateDecl {
    pub name: String,
    pub kind: StateKind,
    pub export: bool,
    pub shard: Option<StateShardDecl>,
}

/// Binary format of an offline-compiled device module artifact.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ModuleKind {
    /// Raw standalone `.cubin` binary.
    Cubin,
    /// Device code extracted from an ELF `.nv_fatbin` section inside a shared object.
    NvFatbin,
}

/// Content-addressed GPU kernel binary artifact declaration.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModuleDecl {
    pub name: String,
    /// Lowercase 64-character hex SHA-256 content digest.
    pub sha256: String,
    /// Relative path or fetch location for loading the artifact.
    pub source: String,
    pub kind: ModuleKind,
    /// Exact target NVIDIA SM architecture (e.g., `"sm_120"`, `"sm_90a"`, `"sm_86"`).
    pub target_sm: String,
}

// ============================================================================
// Self-Contained Ops & Typed Launch Actions
// ============================================================================

/// Type category of an op formal parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ParamKind {
    Buffer {
        dtype: DType,
    },
    State,
    /// Unsigned integer dimension bound to a [`DimExpr`] at the call site.
    Dim,
    /// Per-call typed scalar constant (e.g., `f32` scale) bound to a [`ScalarConst`].
    Const {
        dtype: DType,
    },
}

/// Formal parameter in an `OpDecl` interface.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpParam {
    pub name: String,
    pub kind: ParamKind,
    pub access: Access,
}

/// Op-local temporary buffer declaration unified into the shared workspace arena during planning.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalTempDecl {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<DimExpr>,
}

/// Resource handle inside an `OpDecl` (either a formal parameter or an op-local temporary).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum OpResource {
    Param(ParamIdx),
    Local(LocalIdx),
}

/// Byte-offset slice into an [`OpResource`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceSlice {
    pub resource: OpResource,
    pub byte_offset: DimExpr,
}

impl ResourceSlice {
    /// Zero-offset slice referencing formal parameter `idx`.
    #[must_use]
    pub const fn param(idx: ParamIdx) -> Self {
        Self {
            resource: OpResource::Param(idx),
            byte_offset: DimExpr::Const(0),
        }
    }

    /// Zero-offset slice referencing op-local temporary `idx`.
    #[must_use]
    pub const fn local(idx: LocalIdx) -> Self {
        Self {
            resource: OpResource::Local(idx),
            byte_offset: DimExpr::Const(0),
        }
    }

    /// Attaches a byte offset expression to this resource slice.
    #[must_use]
    pub fn at_byte_offset(mut self, byte_offset: impl Into<DimExpr>) -> Self {
        self.byte_offset = byte_offset.into();
        self
    }
}

/// TMA swizzle pattern for `cuTensorMapEncodeTiled`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum SwizzleMode {
    None,
    B32,
    B64,
    B128,
}

/// Declarative 128-byte TMA tensor map encoded via `cuTensorMapEncodeTiled` (at load time when
/// constant or per bucketed capture/launch when dynamic).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorMapDecl {
    pub base: OpResource,
    pub dtype: DType,
    /// Global tensor dimensions (innermost dimension first; rank 1..=5).
    pub dims: Vec<DimExpr>,
    /// Tile box dimensions (same rank as `dims`; each in `1..=256`).
    pub box_dims: Vec<u32>,
    /// Outer byte strides (`dims.len() - 1` entries, each 16-byte aligned).
    pub strides: Vec<DimExpr>,
    pub swizzle: SwizzleMode,
}

/// Field packed at a fixed byte offset inside a C-ABI kernel parameter struct.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackField {
    pub byte_offset: u32,
    pub width_bytes: u32,
    pub value: Box<KernelArg>,
}

/// Declarative byte-packed parameter struct for direct bare-kernel ABI binding.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackStruct {
    pub total_bytes: u32,
    pub fields: Vec<PackField>,
}

/// Strongly typed argument passed to a bare CUDA kernel launch.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum KernelArg {
    /// Device pointer to an op parameter or op-local temporary plus byte offset.
    Slice(ResourceSlice),
    /// Dynamic or constant integer scalar expression narrowed/encoded as `dtype`.
    Dim { expr: DimExpr, dtype: DType },
    /// Immediate typed scalar constant (e.g., `ScalarConst::f32(...)`).
    Const(ScalarConst),
    /// Reference to an op `ParamKind::Const` parameter.
    ParamConst(ParamIdx),
    /// Byte-packed C-ABI struct.
    Pack(PackStruct),
    /// Load-time encoded 128-byte TMA descriptor.
    TensorMap(TensorMapDecl),
}

impl KernelArg {
    /// Zero-offset device pointer argument referencing formal parameter `idx`.
    #[must_use]
    pub const fn param(idx: ParamIdx) -> Self {
        Self::Slice(ResourceSlice::param(idx))
    }

    /// Zero-offset device pointer argument referencing op-local temporary `idx`.
    #[must_use]
    pub const fn local(idx: LocalIdx) -> Self {
        Self::Slice(ResourceSlice::local(idx))
    }

    /// 32-bit unsigned integer dimension argument.
    #[must_use]
    pub fn dim_u32(expr: impl Into<DimExpr>) -> Self {
        Self::Dim {
            expr: expr.into(),
            dtype: DType::U32,
        }
    }

    /// 32-bit signed integer dimension argument.
    #[must_use]
    pub fn dim_i32(expr: impl Into<DimExpr>) -> Self {
        Self::Dim {
            expr: expr.into(),
            dtype: DType::I32,
        }
    }

    /// 64-bit unsigned integer dimension argument.
    #[must_use]
    pub fn dim_u64(expr: impl Into<DimExpr>) -> Self {
        Self::Dim {
            expr: expr.into(),
            dtype: DType::U64,
        }
    }

    /// Constant `f32` argument.
    #[must_use]
    pub fn const_f32(value: f32) -> Self {
        Self::Const(ScalarConst::f32(value))
    }
}

/// Built-in cross-GPU collective operation executed via NCCL on `lane == 0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum CollectiveOp {
    AllReduce,
    AllGather,
    ReduceScatter,
    AllToAll,
    /// Broadcast `count` elements from `root` to all ranks in `group`.
    Broadcast {
        root: u32,
    },
    /// Deadlock-free SPMD ring exchange: rank `r` sends `src` to `(r + delta) % W` and receives
    /// `dst` from `(r + W - delta) % W` inside one `ncclGroupStart..ncclGroupEnd`.
    RingSendRecv {
        delta: u32,
    },
}

/// Typed GPU execution action eliminating invalid field combinations at compile time.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LaunchAction {
    /// Bare CUDA kernel launch from a content-addressed `.cubin` / `.nv_fatbin` module.
    Kernel {
        module: ModuleId,
        entry: String,
        grid: [DimExpr; 3],
        block: [u32; 3],
        shared_mem: DimExpr,
        cluster: Option<[u32; 3]>,
        pdl: bool,
        args: Vec<KernelArg>,
    },
    /// Row-major cuBLASLt matrix multiply `D = op(A) @ op(B)` (+ `D` when `accumulate`).
    Gemm {
        a: ResourceSlice,
        b: ResourceSlice,
        d: ResourceSlice,
        m: DimExpr,
        n: DimExpr,
        k: DimExpr,
        trans_a: bool,
        trans_b: bool,
        accumulate: bool,
        /// Optional device `F32` scalar tensor scale for FP8 operand `A`.
        #[serde(default)]
        scale_a: Option<ResourceSlice>,
        /// Optional device `F32` scalar tensor scale for FP8 operand `B`.
        #[serde(default)]
        scale_b: Option<ResourceSlice>,
        /// Enables Hopper FP8 fast accumulation (`CUBLASLT_MATMUL_DESC_FAST_ACCUM`).
        #[serde(default)]
        fast_accum: bool,
    },
    /// Cross-GPU collective communication (statically restricted to `lane == 0`).
    Collective {
        op: CollectiveOp,
        group: GroupId,
        src: ResourceSlice,
        dst: ResourceSlice,
        count: DimExpr,
    },
    /// Point-to-point send to `peer` in `group` (statically restricted to `lane == 0`).
    Send {
        group: GroupId,
        peer: u32,
        src: ResourceSlice,
        count: DimExpr,
    },
    /// Point-to-point receive from `peer` in `group` (statically restricted to `lane == 0`).
    Recv {
        group: GroupId,
        peer: u32,
        dst: ResourceSlice,
        count: DimExpr,
    },
}

/// Inclusive runtime dimension interval selecting a launch specialization (`min <= param <= max`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WhenRange {
    /// References an op's own `ParamKind::Dim` parameter.
    pub param: ParamIdx,
    pub min: u64,
    pub max: u64,
}

/// One conditional or unconditional GPU action inside an `OpDecl`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LaunchSpec {
    pub when: Option<WhenRange>,
    pub action: LaunchAction,
}

/// Self-contained reusable op separating formal interface (`params`) from replaceable
/// implementation (`locals` + `launches`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpDecl {
    pub name: String,
    pub params: Vec<OpParam>,
    pub locals: Vec<LocalTempDecl>,
    pub launches: Vec<LaunchSpec>,
}

// ============================================================================
// Programs & StepGraph
// ============================================================================

/// Execution phase of a declared program.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProgramKind {
    /// Load-time one-shot initialization and weight derivation program (automatically stages and
    /// frees any referenced `BufferKind::Staging` buffers after their last use).
    Init,
    /// Repeated per-step GPU computation program.
    Step { graph_capture: bool },
}

/// Actual argument bound to an op formal parameter at a program call site.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CallArg {
    Buffer {
        buf: BufId,
        byte_offset: DimExpr,
    },
    State {
        state: StateId,
        byte_offset: DimExpr,
    },
    Dim(DimExpr),
    Const(ScalarConst),
}

impl CallArg {
    /// Zero-offset buffer argument.
    #[must_use]
    pub const fn buf(buf: BufId) -> Self {
        Self::Buffer {
            buf,
            byte_offset: DimExpr::Const(0),
        }
    }

    /// Zero-offset state argument.
    #[must_use]
    pub const fn state(state: StateId) -> Self {
        Self::State {
            state,
            byte_offset: DimExpr::Const(0),
        }
    }
}

/// Single op invocation within a program, with stable [`CallId`], concurrency `lane`, and `after` edges.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CallDecl {
    pub id: CallId,
    pub op: OpId,
    /// Actual arguments aligned 1:1 with `StepGraph::ops[op].params`.
    pub args: Vec<CallArg>,
    pub lane: u32,
    pub after: Vec<CallId>,
}

/// Ordered sequence of op calls with explicit concurrency lanes and typed `CallId` dependencies.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProgramDecl {
    pub name: String,
    pub kind: ProgramKind,
    pub calls: Vec<CallDecl>,
}

/// Raw single-step GPU command buffer AST arena tables.
///
/// All entity tables are dense deterministic `Vec` arenas indexed by typed handle IDs, so
/// serialization and canonical digest computation are strictly deterministic across processes.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepGraphIr {
    pub vars: Vec<VarDecl>,
    pub groups: Vec<GroupDecl>,
    pub buffers: Vec<BufferDecl>,
    pub states: Vec<StateDecl>,
    pub modules: Vec<ModuleDecl>,
    pub ops: Vec<OpDecl>,
    pub programs: Vec<ProgramDecl>,
}

/// Complete single-step GPU command buffer specification.
///
/// Constructed via `StepBuilder` or deserialized transparently from canonical 7-table JSON.
#[must_use]
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct StepGraph(pub(crate) StepGraphIr);

/// Borrows the raw [`StepGraphIr`] arena tables backing `graph`.
#[must_use]
pub fn graph_ir(graph: &StepGraph) -> &StepGraphIr {
    &graph.0
}

/// Mutably borrows the raw [`StepGraphIr`] arena tables backing `graph`.
#[must_use]
pub fn graph_ir_mut(graph: &mut StepGraph) -> &mut StepGraphIr {
    &mut graph.0
}

/// Consumes `graph` and returns its underlying [`StepGraphIr`] arena tables.
#[must_use]
pub fn into_graph_ir(graph: StepGraph) -> StepGraphIr {
    graph.0
}

/// Wraps raw [`StepGraphIr`] arena tables into an opaque [`StepGraph`].
pub fn from_graph_ir(ir: StepGraphIr) -> StepGraph {
    StepGraph(ir)
}

impl StepGraph {
    /// Looks up a variable ID by declared name.
    #[must_use]
    pub fn var_id(&self, name: &str) -> Option<VarId> {
        self.0.var_id(name)
    }

    /// Looks up a topology group ID by declared name.
    #[must_use]
    pub fn group_id(&self, name: &str) -> Option<GroupId> {
        self.0.group_id(name)
    }

    /// Looks up a buffer ID by declared name.
    #[must_use]
    pub fn buf_id(&self, name: &str) -> Option<BufId> {
        self.0.buf_id(name)
    }

    /// Looks up a state ID by declared name.
    #[must_use]
    pub fn state_id(&self, name: &str) -> Option<StateId> {
        self.0.state_id(name)
    }

    /// Looks up a module ID by declared name.
    #[must_use]
    pub fn module_id(&self, name: &str) -> Option<ModuleId> {
        self.0.module_id(name)
    }

    /// Looks up an op ID by declared name.
    #[must_use]
    pub fn op_id(&self, name: &str) -> Option<OpId> {
        self.0.op_id(name)
    }

    /// Looks up a program ID by declared name.
    #[must_use]
    pub fn program_id(&self, name: &str) -> Option<ProgramId> {
        self.0.program_id(name)
    }

    /// Computes the merged physical frame stride in bytes across all declared
    /// [`StateKind::Paged`] states (128 B plane alignment, 4096 B frame alignment), or `Ok(None)`
    /// when no paged state is declared.
    pub fn paged_frame_bytes(&self) -> Result<Option<u64>, Diagnostic> {
        self.0.paged_frame_bytes()
    }

    /// Computes the merged physical frame stride in bytes across all declared
    /// [`StateKind::PerSeq`] states (128 B plane alignment, 4096 B frame alignment), or `Ok(None)`
    /// when no per-sequence state is declared.
    pub fn per_seq_frame_bytes(&self) -> Result<Option<u64>, Diagnostic> {
        self.0.per_seq_frame_bytes()
    }
}

impl StepGraphIr {
    /// Looks up a variable ID by declared name.
    #[must_use]
    pub fn var_id(&self, name: &str) -> Option<VarId> {
        self.vars
            .iter()
            .position(|v| v.name == name)
            .and_then(|i| u32::try_from(i).ok())
            .map(VarId)
    }

    /// Looks up a topology group ID by declared name.
    #[must_use]
    pub fn group_id(&self, name: &str) -> Option<GroupId> {
        self.groups
            .iter()
            .position(|g| g.name == name)
            .and_then(|i| u32::try_from(i).ok())
            .map(GroupId)
    }

    /// Looks up a buffer ID by declared name.
    #[must_use]
    pub fn buf_id(&self, name: &str) -> Option<BufId> {
        self.buffers
            .iter()
            .position(|b| b.name == name)
            .and_then(|i| u32::try_from(i).ok())
            .map(BufId)
    }

    /// Looks up a state ID by declared name.
    #[must_use]
    pub fn state_id(&self, name: &str) -> Option<StateId> {
        self.states
            .iter()
            .position(|s| s.name == name)
            .and_then(|i| u32::try_from(i).ok())
            .map(StateId)
    }

    /// Looks up a module ID by declared name.
    #[must_use]
    pub fn module_id(&self, name: &str) -> Option<ModuleId> {
        self.modules
            .iter()
            .position(|m| m.name == name)
            .and_then(|i| u32::try_from(i).ok())
            .map(ModuleId)
    }

    /// Looks up an op ID by declared name.
    #[must_use]
    pub fn op_id(&self, name: &str) -> Option<OpId> {
        self.ops
            .iter()
            .position(|o| o.name == name)
            .and_then(|i| u32::try_from(i).ok())
            .map(OpId)
    }

    /// Looks up a program ID by declared name.
    #[must_use]
    pub fn program_id(&self, name: &str) -> Option<ProgramId> {
        self.programs
            .iter()
            .position(|p| p.name == name)
            .and_then(|i| u32::try_from(i).ok())
            .map(ProgramId)
    }

    /// Borrows a [`VarDecl`] by [`VarId`].
    #[must_use]
    pub fn var(&self, id: VarId) -> Option<&VarDecl> {
        self.vars.get(id.index())
    }

    /// Borrows a [`GroupDecl`] by [`GroupId`].
    #[must_use]
    pub fn group(&self, id: GroupId) -> Option<&GroupDecl> {
        self.groups.get(id.index())
    }

    /// Borrows a [`BufferDecl`] by [`BufId`].
    #[must_use]
    pub fn buf(&self, id: BufId) -> Option<&BufferDecl> {
        self.buffers.get(id.index())
    }

    /// Borrows a [`StateDecl`] by [`StateId`].
    #[must_use]
    pub fn state(&self, id: StateId) -> Option<&StateDecl> {
        self.states.get(id.index())
    }

    /// Borrows a [`ModuleDecl`] by [`ModuleId`].
    #[must_use]
    pub fn module(&self, id: ModuleId) -> Option<&ModuleDecl> {
        self.modules.get(id.index())
    }

    /// Borrows an [`OpDecl`] by [`OpId`].
    #[must_use]
    pub fn op(&self, id: OpId) -> Option<&OpDecl> {
        self.ops.get(id.index())
    }

    /// Borrows a [`ProgramDecl`] by [`ProgramId`].
    #[must_use]
    pub fn program(&self, id: ProgramId) -> Option<&ProgramDecl> {
        self.programs.get(id.index())
    }

    /// Computes the merged physical frame stride in bytes across all declared
    /// [`StateKind::Paged`] states (128 B plane alignment, 4096 B frame alignment), or `Ok(None)`
    /// when no paged state is declared.
    pub fn paged_frame_bytes(&self) -> Result<Option<u64>, Diagnostic> {
        let mut seen = BTreeSet::new();
        let mut paged_planes: BTreeMap<&str, u64> = BTreeMap::new();
        let mut tokens_per_page: Option<u32> = None;

        for decl in &self.states {
            if decl.name.is_empty() {
                return Err(Diagnostic::verify(
                    "states",
                    "non-empty state name",
                    "empty string",
                    "state name must not be empty",
                ));
            }
            if !seen.insert(decl.name.as_str()) {
                return Err(Diagnostic::verify(
                    format!("states.{}", decl.name),
                    "unique state name",
                    &decl.name,
                    "duplicate state name",
                ));
            }
            if let StateKind::Paged {
                bytes_per_token,
                tokens_per_page: tpp,
            } = decl.kind
            {
                if bytes_per_token == 0 || tpp == 0 {
                    return Err(Diagnostic::verify(
                        format!("states.{}", decl.name),
                        "bytes_per_token >= 1 and tokens_per_page >= 1",
                        format!("bytes_per_token={bytes_per_token}, tokens_per_page={tpp}"),
                        "paged state dimensions must be non-zero",
                    ));
                }
                if let Some(existing) = tokens_per_page {
                    if existing != tpp {
                        return Err(Diagnostic::verify(
                            format!("states.{}", decl.name),
                            format!("uniform tokens_per_page={existing}"),
                            tpp.to_string(),
                            "all Paged states in a graph must share identical tokens_per_page",
                        ));
                    }
                } else {
                    tokens_per_page = Some(tpp);
                }
                let page_bytes = bytes_per_token.checked_mul(u64::from(tpp)).ok_or_else(|| {
                    Diagnostic::verify(
                        format!("states.{}", decl.name),
                        "non-overflowing u64 page byte size",
                        format!("{bytes_per_token} * {tpp}"),
                        "paged state bytes_per_page overflow",
                    )
                })?;
                paged_planes.insert(decl.name.as_str(), page_bytes);
            }
        }

        if paged_planes.is_empty() {
            return Ok(None);
        }

        align_merged_frame_bytes(&paged_planes, "paged").map(Some)
    }

    /// Computes the merged physical frame stride in bytes across all declared
    /// [`StateKind::PerSeq`] states (128 B plane alignment, 4096 B frame alignment), or `Ok(None)`
    /// when no per-sequence state is declared.
    pub fn per_seq_frame_bytes(&self) -> Result<Option<u64>, Diagnostic> {
        let mut seen = BTreeSet::new();
        let mut per_seq_planes: BTreeMap<&str, u64> = BTreeMap::new();

        for decl in &self.states {
            if decl.name.is_empty() {
                return Err(Diagnostic::verify(
                    "states",
                    "non-empty state name",
                    "empty string",
                    "state name must not be empty",
                ));
            }
            if !seen.insert(decl.name.as_str()) {
                return Err(Diagnostic::verify(
                    format!("states.{}", decl.name),
                    "unique state name",
                    &decl.name,
                    "duplicate state name",
                ));
            }
            if let StateKind::PerSeq { bytes_per_seq } = decl.kind {
                if bytes_per_seq == 0 {
                    return Err(Diagnostic::verify(
                        format!("states.{}", decl.name),
                        "bytes_per_seq >= 1",
                        "0",
                        "per-sequence state bytes_per_seq must be non-zero",
                    ));
                }
                per_seq_planes.insert(decl.name.as_str(), bytes_per_seq);
            }
        }

        if per_seq_planes.is_empty() {
            return Ok(None);
        }

        align_merged_frame_bytes(&per_seq_planes, "per_seq").map(Some)
    }
}

fn align_up_u64(value: u64, align: u64) -> Option<u64> {
    value.checked_add(align - 1).map(|v| (v / align) * align)
}

fn align_merged_frame_bytes(
    planes: &BTreeMap<&str, u64>,
    kind_label: &str,
) -> Result<u64, Diagnostic> {
    let mut cursor: u64 = 0;
    for (&name, &logical_bytes) in planes {
        let offset = align_up_u64(cursor, STATE_PLANE_ALIGNMENT_BYTES).ok_or_else(|| {
            Diagnostic::verify(
                format!("states.{name}"),
                "non-overflowing plane offset",
                cursor.to_string(),
                format!("merged {kind_label} frame offset overflow"),
            )
        })?;
        let end = offset.checked_add(logical_bytes).ok_or_else(|| {
            Diagnostic::verify(
                format!("states.{name}"),
                "non-overflowing plane byte span",
                format!("{offset} + {logical_bytes}"),
                format!("merged {kind_label} frame byte length overflow"),
            )
        })?;
        cursor = align_up_u64(end, STATE_PLANE_ALIGNMENT_BYTES).ok_or_else(|| {
            Diagnostic::verify(
                format!("states.{name}"),
                "non-overflowing aligned plane end",
                end.to_string(),
                format!("merged {kind_label} frame aligned size overflow"),
            )
        })?;
    }
    align_up_u64(cursor, STATE_FRAME_ALIGNMENT_BYTES).ok_or_else(|| {
        Diagnostic::verify(
            format!("states.{kind_label}"),
            "non-overflowing aligned frame stride",
            cursor.to_string(),
            format!("merged {kind_label} frame stride alignment overflow"),
        )
    })
}
