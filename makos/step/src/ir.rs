//! Five-layer single-step GPU command buffer IR (`StepGraph`) and error taxonomy.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::{Deserialize, Serialize};

/// Explicit runtime blame categories across all `makos` crates.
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

    /// Creates a `KernelArtifact`-category diagnostic (missing binary, digest mismatch, ABI mismatch, forbidden SASS).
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

    /// Creates a `CudaDriver`-category diagnostic (driver, runtime library, or device failure).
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
        let bits = self.element_bits();
        if bits.is_multiple_of(8) {
            Some((bits / 8) as u32)
        } else {
            None
        }
    }

    /// Maximum unsigned value representable by an integer scalar dtype (`None` for floats / sub-byte).
    pub const fn max_int_value(self) -> Option<u64> {
        match self {
            DType::U8 => Some(u8::MAX as u64),
            DType::U16 => Some(u16::MAX as u64),
            DType::U32 => Some(u32::MAX as u64),
            DType::U64 => Some(u64::MAX),
            DType::I8 => Some(i8::MAX as u64),
            DType::I32 => Some(i32::MAX as u64),
            DType::I64 => Some(i64::MAX as u64),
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

/// Closed arithmetic expression language for launch grids, shared memory, offsets, and sizes.
///
/// Branches and loops are intentionally excluded; host control flow computes dynamic values
/// and passes them as `vars` or `input` buffers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ScalarExpr {
    Const(u64),
    Var(String),
    CeilDiv(Box<ScalarExpr>, u64),
    Mul(Box<ScalarExpr>, u64),
    Add(Box<ScalarExpr>, u64),
    Clamp {
        expr: Box<ScalarExpr>,
        start: u64,
        len: u64,
    },
}

impl ScalarExpr {
    /// Convenience constructor for `ScalarExpr::Const`.
    pub fn constant(v: u64) -> Self {
        Self::Const(v)
    }

    /// Convenience constructor for `ScalarExpr::Var`.
    pub fn var(name: impl Into<String>) -> Self {
        Self::Var(name.into())
    }

    /// Convenience constructor for `ceil_div(self, divisor)`.
    pub fn ceil_div(self, divisor: u64) -> Self {
        Self::CeilDiv(Box::new(self), divisor)
    }

    /// Convenience constructor for `mul(self, factor)`.
    pub fn mul_const(self, factor: u64) -> Self {
        Self::Mul(Box::new(self), factor)
    }

    /// Convenience constructor for `add(self, offset)`.
    pub fn add_const(self, offset: u64) -> Self {
        Self::Add(Box::new(self), offset)
    }

    /// Convenience constructor for `clamp(self, start, len)` mapping into `[0, len]`.
    pub fn clamp(self, start: u64, len: u64) -> Self {
        Self::Clamp {
            expr: Box::new(self),
            start,
            len,
        }
    }

    /// Returns `true` when this expression contains no dynamic `var` references.
    pub fn is_const(&self) -> bool {
        match self {
            ScalarExpr::Const(_) => true,
            ScalarExpr::Var(_) => false,
            ScalarExpr::CeilDiv(inner, _)
            | ScalarExpr::Mul(inner, _)
            | ScalarExpr::Add(inner, _)
            | ScalarExpr::Clamp { expr: inner, .. } => inner.is_const(),
        }
    }

    /// Collects all dynamic `var` names referenced by this expression.
    pub fn collect_vars(&self, out: &mut BTreeSet<String>) {
        match self {
            ScalarExpr::Const(_) => {}
            ScalarExpr::Var(name) => {
                out.insert(name.clone());
            }
            ScalarExpr::CeilDiv(inner, _)
            | ScalarExpr::Mul(inner, _)
            | ScalarExpr::Add(inner, _)
            | ScalarExpr::Clamp { expr: inner, .. } => inner.collect_vars(out),
        }
    }

    /// Evaluates this expression against concrete runtime variable bindings.
    pub fn eval(&self, vars: &BTreeMap<String, u64>) -> Result<u64, String> {
        match self {
            ScalarExpr::Const(v) => Ok(*v),
            ScalarExpr::Var(name) => vars
                .get(name)
                .copied()
                .ok_or_else(|| format!("unbound var `{name}`")),
            ScalarExpr::CeilDiv(inner, divisor) => {
                if *divisor == 0 {
                    return Err("ceil_div divisor must be >= 1, got 0".to_owned());
                }
                let val = inner.eval(vars)?;
                Ok(val.div_ceil(*divisor))
            }
            ScalarExpr::Mul(inner, factor) => {
                let val = inner.eval(vars)?;
                val.checked_mul(*factor)
                    .ok_or_else(|| format!("overflow in mul({val}, {factor})"))
            }
            ScalarExpr::Add(inner, offset) => {
                let val = inner.eval(vars)?;
                val.checked_add(*offset)
                    .ok_or_else(|| format!("overflow in add({val}, {offset})"))
            }
            ScalarExpr::Clamp { expr, start, len } => {
                let val = expr.eval(vars)?;
                Ok(val.saturating_sub(*start).min(*len))
            }
        }
    }

    /// Evaluates the tight static upper bound using each declared variable's `max`.
    pub fn max_bound(&self, var_decls: &BTreeMap<String, VarDecl>) -> Result<u64, String> {
        match self {
            ScalarExpr::Const(v) => Ok(*v),
            ScalarExpr::Var(name) => var_decls
                .get(name)
                .map(|decl| decl.max)
                .ok_or_else(|| format!("undeclared var `{name}`")),
            ScalarExpr::CeilDiv(inner, divisor) => {
                if *divisor == 0 {
                    return Err("ceil_div divisor must be >= 1, got 0".to_owned());
                }
                let val = inner.max_bound(var_decls)?;
                Ok(val.div_ceil(*divisor))
            }
            ScalarExpr::Mul(inner, factor) => {
                let val = inner.max_bound(var_decls)?;
                val.checked_mul(*factor)
                    .ok_or_else(|| format!("static upper bound overflow in mul({val}, {factor})"))
            }
            ScalarExpr::Add(inner, offset) => {
                let val = inner.max_bound(var_decls)?;
                val.checked_add(*offset)
                    .ok_or_else(|| format!("static upper bound overflow in add({val}, {offset})"))
            }
            ScalarExpr::Clamp { expr, start, len } => {
                let val = expr.max_bound(var_decls)?;
                Ok(val.saturating_sub(*start).min(*len))
            }
        }
    }

    /// Evaluates the tight static lower bound using per-var lower bounds (defaulting to `1`
    /// for every declared runtime var unless overridden in `var_mins`, e.g., from `when.min`).
    pub fn min_bound(
        &self,
        var_decls: &BTreeMap<String, VarDecl>,
        var_mins: &BTreeMap<String, u64>,
    ) -> Result<u64, String> {
        match self {
            ScalarExpr::Const(v) => Ok(*v),
            ScalarExpr::Var(name) => {
                if !var_decls.contains_key(name) {
                    return Err(format!("undeclared var `{name}`"));
                }
                Ok(var_mins.get(name).copied().unwrap_or(1))
            }
            ScalarExpr::CeilDiv(inner, divisor) => {
                if *divisor == 0 {
                    return Err("ceil_div divisor must be >= 1, got 0".to_owned());
                }
                let val = inner.min_bound(var_decls, var_mins)?;
                Ok(val.div_ceil(*divisor))
            }
            ScalarExpr::Mul(inner, factor) => {
                let val = inner.min_bound(var_decls, var_mins)?;
                val.checked_mul(*factor)
                    .ok_or_else(|| format!("static lower bound overflow in mul({val}, {factor})"))
            }
            ScalarExpr::Add(inner, offset) => {
                let val = inner.min_bound(var_decls, var_mins)?;
                val.checked_add(*offset)
                    .ok_or_else(|| format!("static lower bound overflow in add({val}, {offset})"))
            }
            ScalarExpr::Clamp { expr, start, len } => {
                let val = expr.min_bound(var_decls, var_mins)?;
                Ok(val.saturating_sub(*start).min(*len))
            }
        }
    }
}

impl std::ops::Mul<u64> for ScalarExpr {
    type Output = Self;

    fn mul(self, rhs: u64) -> Self::Output {
        self.mul_const(rhs)
    }
}

impl std::ops::Add<u64> for ScalarExpr {
    type Output = Self;

    fn add(self, rhs: u64) -> Self::Output {
        self.add_const(rhs)
    }
}

/// Declaration of a caller-supplied runtime scalar dimension with a static upper bound.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VarDecl {
    pub max: u64,
}

/// SPMD rank-group topology declaration shared across all ranks.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TopologyDecl {
    /// Named rank groups and their sizes (for example, tensor-parallel or expert-parallel groups).
    pub groups: BTreeMap<String, u32>,
}

/// Sharding axis for a bound weight tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ShardAxis {
    Row,
    Col,
}

/// Group-sharded slice rule attached to a bound weight tensor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightShard {
    pub group: String,
    pub axis: ShardAxis,
}

/// Declarative checkpoint weight binding syntax supporting both single-GPU and multi-GPU loaders.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WeightBind {
    /// Direct binding of one checkpoint tensor with optional row/column group sharding.
    Tensor {
        source_name: String,
        shard: Option<WeightShard>,
    },
    /// Concatenate multiple tensors along `axis`.
    Concat { sources: Vec<WeightBind>, axis: u32 },
    /// Interleave multiple tensors in fixed `group_size` blocks.
    Interleave {
        sources: Vec<WeightBind>,
        group_size: u32,
    },
    /// Select a distinct tensor binding for each rank in topology `group`.
    ByGroup {
        group: String,
        per_rank: Vec<WeightBind>,
    },
}

impl WeightBind {
    /// Direct unsharded binding of a single checkpoint tensor.
    pub fn tensor(source_name: impl Into<String>) -> Self {
        Self::Tensor {
            source_name: source_name.into(),
            shard: None,
        }
    }

    /// Direct binding of a single checkpoint tensor sharded across topology `group`.
    pub fn tensor_sharded(
        source_name: impl Into<String>,
        group: impl Into<String>,
        axis: ShardAxis,
    ) -> Self {
        Self::Tensor {
            source_name: source_name.into(),
            shard: Some(WeightShard {
                group: group.into(),
                axis,
            }),
        }
    }

    /// Concatenates multiple checkpoint tensor bindings along `axis`.
    pub fn concat(axis: u32, sources: Vec<WeightBind>) -> Self {
        Self::Concat { sources, axis }
    }
}

/// Semantic input buffer role projected by the model-agnostic serving/CLI driver.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum InputRole {
    TokenIds,
    Positions,
    PageTable { state: String },
    SlotIds { state: String },
    SeqLens,
    QueryLens,
    SamplingSeeds,
    SamplingTemps,
    LogitMask,
    Custom(String),
}

/// Semantic output buffer role projected by the model-agnostic serving/CLI driver.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum OutputRole {
    Logits,
    SampledTokens,
    Logprobs,
    Custom(String),
}

/// Lifecycle and ownership kind of a declared GPU/host buffer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BufferKind {
    /// Step input populated by the caller before step enqueue.
    Input { fill: Option<InputRole> },
    /// Step output read by the caller after step synchronize.
    Output { role: Option<OutputRole> },
    /// Caller-owned buffer both read and written during a step.
    InOut,
    /// Resident model weight bound from checkpoint tensors or derived at load time
    /// (writable only in `Derive`/`Once`; `bind: None` must be initialized by `Derive`/`Once`).
    Weight { bind: Option<WeightBind> },
    /// Load-time temporary checkpoint buffer readable only in `Derive` and freed immediately after.
    Source { bind: WeightBind },
    /// Step-local scratch buffer unwritten at step entry.
    Workspace,
    /// Persistent scratch buffer preserved across steps.
    Carry,
    /// Read-only multi-GPU base-address table (`u64[group_size]`) populated during peer connect.
    Peer { group: String },
}

/// Strongly typed buffer declaration.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BufferDecl {
    pub kind: BufferKind,
    pub dtype: DType,
    pub size_bytes: ScalarExpr,
    /// Whether this buffer is exported via VMM/Fabric for peer access.
    pub export: bool,
}

/// Opaque byte-level persistent state layout kind declared in a `StepGraph`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum StateKind {
    Paged {
        bytes_per_token: u64,
        tokens_per_page: u32,
    },
    PerSeq {
        bytes_per_seq: u64,
    },
    Fixed {
        bytes: u64,
    },
}

/// Distributed sharding mode referencing a topology group.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum StateShardDecl {
    ByPosition { group: String },
    ByHeads { group: String, segments: u32 },
}

/// Persistent fixed-address state pool declaration referenced by kernels.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateDecl {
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
    /// Lowercase 64-character hex SHA-256 content digest.
    pub sha256: String,
    /// Relative path or fetch location for loading the artifact.
    pub source: String,
    pub kind: ModuleKind,
    /// Exact target NVIDIA SM architecture (e.g., `"sm_120"`, `"sm_90a"`, `"sm_86"`).
    pub target_sm: String,
}

/// Access direction of an op parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ParamAccess {
    In,
    Out,
    InOut,
}

impl ParamAccess {
    /// Returns `true` if this parameter writes to its bound resource.
    pub const fn is_write(self) -> bool {
        matches!(self, ParamAccess::Out | ParamAccess::InOut)
    }

    /// Returns `true` if this parameter reads from its bound resource.
    pub const fn is_read(self) -> bool {
        matches!(self, ParamAccess::In | ParamAccess::InOut)
    }
}

/// Type category of an op formal parameter.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ParamKind {
    Buffer { dtype: DType },
    State,
    Scalar { dtype: DType },
}

/// Formal parameter in an `OpDecl` interface.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpParam {
    pub name: String,
    pub kind: ParamKind,
    pub access: ParamAccess,
}

/// Op-private temporary scratch buffer shared across launches inside one op invocation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScratchDecl {
    pub dtype: DType,
    pub size_bytes: ScalarExpr,
}

/// Built-in external library operations with no stable bare-cubin ABI.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExternOp {
    /// Row-major matrix multiply `D = op(A) @ op(B)` (plus `D` when `accumulate` is `true`).
    ///
    /// Launch arguments must follow the exact 6-argument contract `[A, B, D, m, n, k]`:
    /// - `A`: `[m, k]` when `!trans_a` else `[k, m]` (`F32`/`F16`/`BF16`)
    /// - `B`: `[k, n]` when `!trans_b` else `[n, k]` (same dtype as `A`)
    /// - `D`: `[m, n]` (same dtype as `A` or `F32`; `InOut` required when `accumulate`)
    /// - `m`, `n`, `k`: positive integer dimensions
    CublasLtGemm {
        trans_a: bool,
        trans_b: bool,
        accumulate: bool,
    },
    NcclAllReduce {
        group: String,
    },
    NcclAllGather {
        group: String,
    },
    NcclReduceScatter {
        group: String,
    },
    NcclAllToAll {
        group: String,
    },
}

impl ExternOp {
    /// Returns the topology group name if this external op is a cross-GPU collective.
    pub fn collective_group(&self) -> Option<&str> {
        match self {
            ExternOp::CublasLtGemm { .. } => None,
            ExternOp::NcclAllReduce { group }
            | ExternOp::NcclAllGather { group }
            | ExternOp::NcclReduceScatter { group }
            | ExternOp::NcclAllToAll { group } => Some(group.as_str()),
        }
    }
}

/// Target executable of a single GPU launch.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LaunchTarget {
    Kernel { module: String, entry: String },
    Extern(ExternOp),
}

/// Inclusive runtime shape interval selecting a launch specialization (`min <= var <= max`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WhenRange {
    pub var: String,
    pub min: u64,
    pub max: u64,
}

/// Field packed at a fixed byte offset inside a C-ABI kernel parameter struct.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackField {
    pub byte_offset: u32,
    pub width_bytes: u32,
    pub value: Box<LaunchArg>,
}

/// Declarative byte-packed parameter struct for direct bare-kernel ABI binding.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackStruct {
    pub total_bytes: u32,
    pub fields: Vec<PackField>,
}

/// TMA swizzle pattern for `cuTensorMapEncodeTiled`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum SwizzleMode {
    None,
    B32,
    B64,
    B128,
}

/// Underlying memory base for a TMA `CUtensorMap` descriptor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TensorMapBase {
    Param(String),
    Scratch(String),
}

/// Declarative 128-byte TMA tensor map encoded at load time via `cuTensorMapEncodeTiled`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorMapDecl {
    pub base: TensorMapBase,
    pub dtype: DType,
    /// Global tensor dimensions (innermost dimension first; rank 1..=5).
    pub dims: Vec<u64>,
    /// Tile box dimensions (same rank as `dims`; each in `1..=256`).
    pub box_dims: Vec<u32>,
    /// Outer byte strides (`dims.len() - 1` entries, each 16-byte aligned).
    pub strides: Vec<u64>,
    pub swizzle: SwizzleMode,
}

/// Argument passed to a single GPU kernel launch.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LaunchArg {
    Param {
        name: String,
        byte_offset: ScalarExpr,
    },
    Scratch {
        name: String,
        byte_offset: ScalarExpr,
    },
    Scalar {
        expr: ScalarExpr,
        dtype: DType,
    },
    Pack(PackStruct),
    TensorMap(TensorMapDecl),
}

impl LaunchArg {
    /// Convenience constructor for a 32-bit unsigned scalar launch argument.
    pub fn scalar_u32(expr: ScalarExpr) -> Self {
        Self::Scalar {
            expr,
            dtype: DType::U32,
        }
    }

    /// Convenience constructor for a 32-bit signed scalar launch argument.
    pub fn scalar_i32(expr: ScalarExpr) -> Self {
        Self::Scalar {
            expr,
            dtype: DType::I32,
        }
    }

    /// Convenience constructor for a 64-bit unsigned scalar launch argument.
    pub fn scalar_u64(expr: ScalarExpr) -> Self {
        Self::Scalar {
            expr,
            dtype: DType::U64,
        }
    }

    /// Convenience constructor for a constant IEEE-754 `f32` scalar launch argument.
    pub fn const_f32(value: f32) -> Self {
        Self::Scalar {
            expr: ScalarExpr::Const(u64::from(value.to_bits())),
            dtype: DType::F32,
        }
    }
}

/// Single GPU launch inside an `OpImpl`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LaunchDecl {
    pub target: LaunchTarget,
    pub grid: [ScalarExpr; 3],
    pub block: [u32; 3],
    pub shared_mem: ScalarExpr,
    pub cluster: Option<[u32; 3]>,
    pub pdl: bool,
    pub when: Option<WhenRange>,
    pub args: Vec<LaunchArg>,
}

/// Concrete implementation body of an op (replaceable without modifying call sites).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpImpl {
    pub scratch: BTreeMap<String, ScratchDecl>,
    pub launches: Vec<LaunchDecl>,
}

/// Op declaration separating formal interface from replaceable implementation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpDecl {
    pub params: Vec<OpParam>,
    pub implementation: OpImpl,
}

/// Batch role metadata attached to a `Step` program for model-agnostic driver projection.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchRole {
    /// Dynamic `var` representing total active tokens in the step.
    pub tokens_var: String,
    /// Optional dynamic `var` representing active sequence count in the step.
    pub seqs_var: Option<String>,
}

impl BatchRole {
    /// Declares a batch role tracked solely by a token-count variable.
    pub fn tokens(tokens_var: impl Into<String>) -> Self {
        Self {
            tokens_var: tokens_var.into(),
            seqs_var: None,
        }
    }

    /// Declares a batch role tracked by both token-count and sequence-count variables.
    pub fn tokens_and_seqs(tokens_var: impl Into<String>, seqs_var: impl Into<String>) -> Self {
        Self {
            tokens_var: tokens_var.into(),
            seqs_var: Some(seqs_var.into()),
        }
    }
}

/// Execution phase of a declared program.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProgramKind {
    /// Repeated per-step GPU computation program.
    Step {
        graph_capture: bool,
        batch_role: Option<BatchRole>,
    },
    /// Load-time weight derivation program consuming `Source` buffers into `Weight` buffers.
    Derive,
    /// Load-time one-shot initialization program (for example, constant table generation).
    Once,
}

/// Actual argument bound to an op parameter at a program call site.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CallArg {
    Buffer {
        name: String,
        byte_offset: ScalarExpr,
    },
    State {
        name: String,
        byte_offset: ScalarExpr,
    },
    Scalar(ScalarExpr),
}

/// Single op invocation within a program, with optional concurrency `lane` and `after` edges.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CallDecl {
    pub op: String,
    pub args: BTreeMap<String, CallArg>,
    pub lane: u32,
    pub after: Vec<usize>,
}

/// Ordered sequence of op calls with explicit concurrency lanes and dependencies.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProgramDecl {
    pub kind: ProgramKind,
    pub calls: Vec<CallDecl>,
}

/// Complete single-step GPU command buffer specification.
///
/// Every map is a [`BTreeMap`] so serialization and canonical digest computation are
/// strictly deterministic across processes and platforms.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepGraph {
    pub vars: BTreeMap<String, VarDecl>,
    pub topology: TopologyDecl,
    pub buffers: BTreeMap<String, BufferDecl>,
    pub states: BTreeMap<String, StateDecl>,
    pub modules: BTreeMap<String, ModuleDecl>,
    pub ops: BTreeMap<String, OpDecl>,
    pub programs: BTreeMap<String, ProgramDecl>,
}
