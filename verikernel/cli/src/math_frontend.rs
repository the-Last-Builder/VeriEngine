//! Thin Rust-source math frontend that freezes a canonical `OpSpec`.
//!
//! `syn` parses ordinary Rust functions. The frontend accepts only an explicit pure subset:
//! immutable bindings without shadowing, closures used only by whitelisted combinators,
//! rank-one F32 input slices indexed by unsuffixed integer literals, rank-two matrix
//! indexing/shape queries, `Matrix::from_fn`, finite half-open `sum`, `fold`
//! and `scan` recurrences over exact scalar expressions, `if` with a required `else`,
//! whitelisted unary/binary math calls, explicit storage casts/quantization/bit-pattern reads,
//! and acyclic direct helper calls. It never executes source text and never uses a custom
//! lexer or expression grammar. Unsupported or ambiguous syntax is rejected with diagnostics.
//!
//! The manifest supplies the remaining operator-data declarations (`Domain`, `Numerics` and
//! `Effects`). Numeric manifest bounds use directed dyadic conversion: range minima round
//! toward negative infinity, range maxima toward positive infinity, and nonnegative
//! tolerances round down. Rust `f64` math literals map to the exact binary64 value in ideal
//! real arithmetic. Integer `/` and `%` are rejected because Rust truncates them while the
//! canonical integer operations are explicit floor operations available as `floor_div` and
//! `floor_mod`.
//!
//! To audit a formula, start at `freeze_op_spec`. `prepare_manifest` fixes IDs and
//! policies before any body is read. `freeze_parsed` collects signatures, then follows
//! constraint and output functions through `Translator` into one table of scalar `Expr` nodes.
//! Compare the result with `expr_sort` and `eval_expr` in `verimath/model/src/opspec/expr.rs`:
//! `syn` supplies syntax, not Rust name resolution, type inference or execution semantics.
//! In particular, `i64` and `f64` in signatures denote mathematical integers and reals;
//! they do not insert machine overflow or rounding after each operation.
//!
//! The frozen result contains the canonical immutable `OpSpec` data and a deterministic JSON
//! rendering for author inspection. This conversion is an unverified frontend boundary:
//! it discharges no proof obligations and cannot authorize assembly or issue a verdict.

use crate::dyadic::{
    f64_to_dy_exact, f64_to_dy_round_down, f64_to_dy_round_neg_inf, f64_to_dy_round_up,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use verimath_model::CoreDy;
use verimath_model::CoreValueRange;
use verimath_model::opspec::{
    Access, BinaryOp, BufferDecl, DimBound, Domain, Effects, Expr, Extent, Math, Mode, Numerics,
    OpSpec, OutputDef, ReduceKind, ScalarDecl, Storage, TolerancePolicy, ToleranceScale, UnaryOp,
    Uniqueness, ValueId,
};

/// One fail-closed frontend diagnostic at a named function and construct site.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrontendError {
    pub function: Option<String>,
    pub site: String,
    pub message: String,
}

impl fmt::Display for FrontendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.function {
            Some(function) => write!(f, "fn {function}: {}: {}", self.site, self.message),
            None => write!(f, "{}: {}", self.site, self.message),
        }
    }
}

impl std::error::Error for FrontendError {}

/// Declarative non-math dimensions and output bindings for the Rust math frontend.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub dims: Vec<DimSpec>,
    pub scalars: Vec<ScalarSpec>,
    pub buffers: Vec<BufferSpec>,
    // These names select functions, not expressions to parse inside the JSON.
    // Constraints restrict inputs; outputs define values on the resulting domain.
    #[serde(default)]
    pub constraints: Vec<String>,
    pub outputs: Vec<OutputSpec>,
    pub numerics: NumericsSpec,
}

/// Symbolic dimension bound. All fields are explicit; no implicit unbounded maximum exists.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DimSpec {
    pub name: String,
    pub min: u64,
    pub max: u64,
    pub multiple_of: u64,
}

/// Scalar parameter declaration bound to a Rust function parameter by name.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScalarSpec {
    pub name: String,
    pub dtype: StorageSpec,
    // `scalar_input_ok` requires the decoded integer to equal the named dimension.
    // This does not replace the scalar with a dimension in the source expression.
    #[serde(default)]
    pub binds_dim: Option<String>,
    #[serde(default)]
    pub positive: bool,
    #[serde(default)]
    pub value_range: Option<RangeSpec>,
}

/// Buffer declaration bound to a Rust `Matrix`, `&Matrix` or `&[f64]` parameter by name.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BufferSpec {
    pub name: String,
    pub dtype: StorageSpec,
    // Axes count logical elements, not bytes. Even for packed E2m1x2 each lane
    // has its own coordinate; a matrix lists rows first, then columns.
    pub shape: Vec<ExtentSpec>,
    pub access: AccessSpec,
    #[serde(default)]
    pub value_range: Option<RangeSpec>,
    #[serde(default)]
    pub elem_invariant: Option<UniquenessSpec>,
    // Protect the entire slice at outer index zero, not just flat element zero.
    // Its old bits must survive without a write and still meet the output formula.
    #[serde(default)]
    pub null_slot_protected: bool,
}

/// Mapping from one writable manifest buffer to its Rust output function.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutputSpec {
    pub target: String,
    pub function: String,
}

/// Canonical storage type spelling accepted in the manifest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StorageSpec {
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

impl StorageSpec {
    fn storage(self) -> Storage {
        match self {
            Self::U8 => Storage::U8,
            Self::U16 => Storage::U16,
            Self::U32 => Storage::U32,
            Self::I32 => Storage::I32,
            Self::U64 => Storage::U64,
            Self::F16 => Storage::F16,
            Self::Bf16 => Storage::Bf16,
            Self::F32 => Storage::F32,
            Self::E4m3 => Storage::E4m3,
            Self::E5m2 => Storage::E5m2,
            Self::E2m1x2 => Storage::E2m1x2,
            Self::Ue4m3 => Storage::Ue4m3,
            Self::Ue8m0 => Storage::Ue8m0,
        }
    }
}

/// Closed finite value range spelling in the manifest.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RangeSpec {
    pub min: f64,
    pub max: f64,
}

/// Buffer access effect spelling in the manifest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AccessSpec {
    In,
    Out,
    InOut,
}

impl AccessSpec {
    fn access(self) -> Access {
        match self {
            Self::In => Access::In,
            Self::Out => Access::Out,
            Self::InOut => Access::InOut,
        }
    }
}

/// Integer element uniqueness invariant spelling in the manifest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum UniquenessSpec {
    // Empty structs enforce deny_unknown_fields; internally tagged unit variants do not.
    Unique {},
    UniqueExcept { value: i64 },
}

impl UniquenessSpec {
    fn uniqueness(self) -> Uniqueness {
        match self {
            Self::Unique {} => Uniqueness::Unique,
            Self::UniqueExcept { value } => Uniqueness::UniqueExcept(value),
        }
    }
}

/// Symbolic tensor shape extent spelling in the manifest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ExtentSpec {
    Const {
        value: u64,
    },
    Dim {
        dim: String,
    },
    Div {
        dim: String,
        divisor: u64,
    },
    Cdiv {
        dim: String,
        divisor: u64,
    },
    Add {
        lhs: Box<ExtentSpec>,
        rhs: Box<ExtentSpec>,
    },
    Mul {
        lhs: Box<ExtentSpec>,
        rhs: Box<ExtentSpec>,
    },
    CeilDiv {
        expr: Box<ExtentSpec>,
        divisor: u64,
    },
}

/// Numerical comparison mode spelling in the manifest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModeSpec {
    ExactAlgebraic,
    ExactBitwise,
}

impl ModeSpec {
    fn mode(self) -> Mode {
        match self {
            Self::ExactAlgebraic => Mode::ExactAlgebraic,
            Self::ExactBitwise => Mode::ExactBitwise,
        }
    }
}

/// Reference scale spelling in the manifest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScaleSpec {
    // In abs_tol + rel_tol * scale, Exact uses the absolute reference value.
    // Magnitude tracks contributions before cancellation, so even a zero result
    // can have a nonzero relative error allowance.
    Exact,
    Magnitude,
}

impl ScaleSpec {
    fn scale(self) -> ToleranceScale {
        match self {
            Self::Exact => ToleranceScale::Exact,
            Self::Magnitude => ToleranceScale::Magnitude,
        }
    }
}

/// Output tolerance policy spelling in the manifest.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ToleranceSpec {
    Bounded {
        abs_tol: f64,
        rel_tol: f64,
        scale: ScaleSpec,
    },
    ExactBits {},
}

/// Per-output tolerance override bound to a writable buffer name.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutputToleranceSpec {
    pub buffer: String,
    pub policy: ToleranceSpec,
}

/// Numerical contract spelling in the manifest.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NumericsSpec {
    pub mode: ModeSpec,
    // An obligation on execution precision, not the type of intermediate Expr nodes.
    pub min_acc_dtype: StorageSpec,
    pub require_finite: bool,
    pub default_tolerance: ToleranceSpec,
    #[serde(default)]
    pub output_tolerance: Vec<OutputToleranceSpec>,
}

/// Source types distinguish buffer bindings even when their element sorts agree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ValueSort {
    Bool,
    Int,
    Real,
    Matrix,
    MatrixRef,
    SliceRef,
}

impl ValueSort {
    fn is_buffer(self) -> bool {
        matches!(self, Self::Matrix | Self::MatrixRef | Self::SliceRef)
    }

    fn name(self) -> &'static str {
        match self {
            Self::Bool => "boolean (`bool`)",
            Self::Int => "integer (`i64`)",
            Self::Real => "real (`f64`)",
            Self::Matrix => "matrix (`Matrix`)",
            Self::MatrixRef => "borrowed matrix (`&Matrix`)",
            Self::SliceRef => "borrowed slice (`&[f64]`)",
        }
    }
}

fn storage_name(storage: Storage) -> &'static str {
    match storage {
        Storage::U8 => "u8",
        Storage::U16 => "u16",
        Storage::U32 => "u32",
        Storage::I32 => "i32",
        Storage::U64 => "u64",
        Storage::F16 => "f16",
        Storage::Bf16 => "bf16",
        Storage::F32 => "f32",
        Storage::E4m3 => "e4m3",
        Storage::E5m2 => "e5m2",
        Storage::E2m1x2 => "e2m1x2",
        Storage::Ue4m3 => "ue4m3",
        Storage::Ue8m0 => "ue8m0",
    }
}

fn storage_sort(storage: Storage) -> ValueSort {
    match storage {
        Storage::U8 | Storage::U16 | Storage::U32 | Storage::I32 | Storage::U64 => ValueSort::Int,
        Storage::F16
        | Storage::Bf16
        | Storage::F32
        | Storage::E4m3
        | Storage::E5m2
        | Storage::E2m1x2
        | Storage::Ue4m3
        | Storage::Ue8m0 => ValueSort::Real,
    }
}

fn storage_is_integer(storage: Storage) -> bool {
    storage_sort(storage) == ValueSort::Int
}

fn storage_is_acc_float(storage: Storage) -> bool {
    matches!(storage, Storage::F16 | Storage::Bf16 | Storage::F32)
}

fn int_representable(storage: Storage, value: i64) -> bool {
    match storage {
        Storage::U8 => (0..256).contains(&value),
        Storage::U16 => (0..65_536).contains(&value),
        Storage::U32 => (0..4_294_967_296).contains(&value),
        Storage::U64 => value >= 0,
        Storage::I32 => (-2_147_483_648..2_147_483_648).contains(&value),
        _ => false,
    }
}

fn storage_from_name(name: &str) -> Option<Storage> {
    match name {
        "u8" => Some(Storage::U8),
        "u16" => Some(Storage::U16),
        "u32" => Some(Storage::U32),
        "i32" => Some(Storage::I32),
        "u64" => Some(Storage::U64),
        "f16" => Some(Storage::F16),
        "bf16" => Some(Storage::Bf16),
        "f32" => Some(Storage::F32),
        "e4m3" => Some(Storage::E4m3),
        "e5m2" => Some(Storage::E5m2),
        "e2m1x2" => Some(Storage::E2m1x2),
        "ue4m3" => Some(Storage::Ue4m3),
        "ue8m0" => Some(Storage::Ue8m0),
        _ => None,
    }
}

fn access_name(access: Access) -> &'static str {
    match access {
        Access::In => "in",
        Access::Out => "out",
        Access::InOut => "in_out",
    }
}

fn mode_name(mode: Mode) -> &'static str {
    match mode {
        Mode::ExactAlgebraic => "exact_algebraic",
        Mode::ExactBitwise => "exact_bitwise",
    }
}

fn scale_name(scale: ToleranceScale) -> &'static str {
    match scale {
        ToleranceScale::Exact => "exact",
        ToleranceScale::Magnitude => "magnitude",
    }
}

fn unary_name(op: UnaryOp) -> &'static str {
    match op {
        UnaryOp::Neg => "neg",
        UnaryOp::Abs => "abs",
        UnaryOp::Not => "not",
        UnaryOp::ToReal => "to_real",
        UnaryOp::ToInt => "to_int",
        UnaryOp::Floor => "floor",
        UnaryOp::Sqrt => "sqrt",
        UnaryOp::Exp => "exp",
        UnaryOp::Tanh => "tanh",
        UnaryOp::Silu => "silu",
        UnaryOp::Sigmoid => "sigmoid",
        UnaryOp::Gelu => "gelu",
        UnaryOp::Sin => "sin",
        UnaryOp::Cos => "cos",
        UnaryOp::Log => "log",
        UnaryOp::Rsqrt => "rsqrt",
    }
}

fn binary_name(op: BinaryOp) -> &'static str {
    match op {
        BinaryOp::Add => "add",
        BinaryOp::Sub => "sub",
        BinaryOp::Mul => "mul",
        BinaryOp::Div => "div",
        BinaryOp::FloorDiv => "floor_div",
        BinaryOp::Mod => "mod",
        BinaryOp::Min => "min",
        BinaryOp::Max => "max",
        BinaryOp::Eq => "eq",
        BinaryOp::Ne => "ne",
        BinaryOp::Lt => "lt",
        BinaryOp::Le => "le",
        BinaryOp::Gt => "gt",
        BinaryOp::Ge => "ge",
        BinaryOp::And => "and",
        BinaryOp::Or => "or",
    }
}

fn reduce_name(kind: ReduceKind) -> &'static str {
    match kind {
        ReduceKind::Sum => "sum",
        ReduceKind::Product => "product",
        ReduceKind::Min => "min",
        ReduceKind::Max => "max",
        ReduceKind::All => "all",
        ReduceKind::Any => "any",
    }
}

// CoreDy means m * 2^e. Stringify the signed mantissa here and in RealLit so
// a reader need not round it through a JSON number backed by binary64.
fn dy_json(d: CoreDy) -> Value {
    json!({"m": d.m.to_string(), "e": d.e})
}

fn range_json(range: &CoreValueRange) -> Value {
    json!({"lo": dy_json(range.lo), "hi": dy_json(range.hi)})
}

fn extent_json(extent: &Extent) -> Value {
    match extent {
        Extent::Const { val } => json!({"kind": "const", "value": val}),
        Extent::Dim { dim_id } => json!({"kind": "dim", "dim_id": dim_id}),
        Extent::Div { dim_id, divisor } => {
            json!({"kind": "div", "dim_id": dim_id, "divisor": divisor})
        }
        Extent::Cdiv { dim_id, divisor } => {
            json!({"kind": "cdiv", "dim_id": dim_id, "divisor": divisor})
        }
        Extent::Add(lhs, rhs) => {
            json!({"kind": "add", "lhs": extent_json(lhs), "rhs": extent_json(rhs)})
        }
        Extent::Mul(lhs, rhs) => {
            json!({"kind": "mul", "lhs": extent_json(lhs), "rhs": extent_json(rhs)})
        }
        Extent::CeilDiv(expr, divisor) => {
            json!({"kind": "ceil_div", "expr": extent_json(expr), "divisor": divisor})
        }
    }
}

// Expand shared edges only for the inspection projection. FrozenOpSpec owns
// the table and all roots; only Translator creates IDs, always for output 0.
fn expr_json(nodes: &[Expr], id: &ValueId) -> Value {
    let child = |edge: &ValueId| expr_json(nodes, edge);
    match &nodes[id.node as usize] {
        Expr::BoolLit { bool_val } => json!({"kind": "bool", "value": bool_val}),
        Expr::IntLit { int_val } => json!({"kind": "int", "value": int_val}),
        Expr::RealLit { real_val } => {
            json!({"kind": "real", "m": real_val.m.to_string(), "e": real_val.e})
        }
        Expr::Dim { id } => json!({"kind": "dim", "id": id}),
        Expr::Scalar { id } => json!({"kind": "scalar", "id": id}),
        Expr::Coord { axis } => json!({"kind": "coord", "axis": axis}),
        Expr::Local { depth } => json!({"kind": "local", "depth": depth}),
        Expr::Read { buf, index } => json!({"kind": "read", "buf": buf, "index": child(index)}),
        Expr::Length { buf, axis } => json!({"kind": "length", "buf": buf, "axis": axis}),
        Expr::If {
            cond,
            then_expr,
            else_expr,
        } => json!({
            "kind": "if",
            "cond": child(cond),
            "then": child(then_expr),
            "else": child(else_expr),
        }),
        Expr::Unary { unary_op, arg } => {
            json!({"kind": "unary", "op": unary_name(*unary_op), "arg": child(arg)})
        }
        Expr::Binary {
            binary_op,
            lhs,
            rhs,
        } => json!({
            "kind": "binary",
            "op": binary_name(*binary_op),
            "lhs": child(lhs),
            "rhs": child(rhs),
        }),
        Expr::Cast { to, arg } => {
            json!({"kind": "cast", "to": storage_name(*to), "arg": child(arg)})
        }
        Expr::Quantize { to, arg } => {
            json!({"kind": "quantize", "to": storage_name(*to), "arg": child(arg)})
        }
        Expr::Decode { from, bits } => json!({
            "kind": "from_bits",
            "from": storage_name(*from),
            "bits": child(bits),
        }),
        Expr::Reduce { kind, lo, hi, body } => json!({
            "kind": "reduce",
            "reduce": reduce_name(*kind),
            "lo": child(lo),
            "hi": child(hi),
            "body": child(body),
        }),
        Expr::Fold { init, lo, hi, step } => json!({
            "kind": "fold",
            "init": child(init),
            "lo": child(lo),
            "hi": child(hi),
            "step": child(step),
        }),
        Expr::At {
            value,
            extent,
            index,
        } => json!({
            "kind": "at",
            "value": child(value),
            "extent": extent,
            "index": child(index),
        }),
        Expr::Let { value, body } => {
            json!({"kind": "let", "value": child(value), "body": child(body)})
        }
    }
}

fn policy_json(policy: &TolerancePolicy) -> Value {
    match policy {
        TolerancePolicy::Bounded {
            abs_tol,
            rel_tol,
            scale,
        } => json!({
            "kind": "bounded",
            "abs_tol": dy_json(*abs_tol),
            "rel_tol": dy_json(*rel_tol),
            "scale": scale_name(*scale),
        }),
        TolerancePolicy::ExactBits => json!({"kind": "exact_bits"}),
    }
}

fn uniqueness_json(uniqueness: &Uniqueness) -> Value {
    match uniqueness {
        Uniqueness::Unique => json!({"kind": "unique"}),
        Uniqueness::UniqueExcept(value) => json!({"kind": "unique_except", "value": value}),
    }
}

/// Immutable canonical specification plus stable declaration names for inspection.
pub struct FrozenOpSpec {
    dim_names: Vec<String>,
    scalar_names: Vec<String>,
    buffer_names: Vec<String>,
    spec: OpSpec,
}

impl FrozenOpSpec {
    /// Inspect the canonical frozen `OpSpec` data.
    pub fn spec(&self) -> &OpSpec {
        &self.spec
    }

    /// Dimension names in declaration order (index equals canonical dimension ID).
    pub fn dim_names(&self) -> &[String] {
        &self.dim_names
    }

    /// Scalar names in declaration order (index equals canonical scalar ID).
    pub fn scalar_names(&self) -> &[String] {
        &self.scalar_names
    }

    /// Buffer names in declaration order (index equals canonical buffer ID).
    pub fn buffer_names(&self) -> &[String] {
        &self.buffer_names
    }

    /// Deterministic JSON projection of all four `OpSpec` dimensions and declaration names.
    /// This is an inspection projection, not a manifest to parse back or a proof input.
    pub fn to_json_value(&self) -> Value {
        let dims: Vec<Value> = self
            .spec
            .domain
            .dims
            .iter()
            .zip(&self.dim_names)
            .enumerate()
            .map(|(id, (bound, name))| {
                json!({
                    "id": id,
                    "name": name,
                    "min": bound.min,
                    "max": bound.max,
                    "multiple_of": bound.multiple_of,
                })
            })
            .collect();
        let scalars: Vec<Value> = self
            .spec
            .domain
            .scalars
            .iter()
            .zip(&self.scalar_names)
            .enumerate()
            .map(|(id, (scalar, name))| {
                json!({
                    "id": id,
                    "name": name,
                    "dtype": storage_name(scalar.dtype),
                    "binds_dim": scalar.binds_dim,
                    "positive": scalar.positive,
                    "value_range": scalar.value_range.as_ref().map(range_json),
                })
            })
            .collect();
        let buffers: Vec<Value> = self
            .spec
            .domain
            .buffers
            .iter()
            .zip(&self.buffer_names)
            .enumerate()
            .map(|(id, (buffer, name))| {
                json!({
                    "id": id,
                    "name": name,
                    "dtype": storage_name(buffer.dtype),
                    "shape": buffer.shape.iter().map(extent_json).collect::<Vec<_>>(),
                    "value_range": buffer.value_range.as_ref().map(range_json),
                    "elem_invariant": buffer.elem_invariant.as_ref().map(uniqueness_json),
                })
            })
            .collect();
        let nodes = &self.spec.math.nodes;
        let constraints: Vec<Value> = self
            .spec
            .domain
            .constraints
            .iter()
            .map(|id| expr_json(nodes, id))
            .collect();
        let outputs: Vec<Value> = self
            .spec
            .math
            .outputs
            .iter()
            .map(|output| {
                let target_name = self
                    .buffer_names
                    .get(output.target as usize)
                    .map(String::as_str)
                    .unwrap_or("");
                json!({
                    "target": output.target,
                    "target_name": target_name,
                    "body": expr_json(nodes, &output.body),
                })
            })
            .collect();
        // Keep null entries: tolerances and effects share buffer IDs, not output
        // positions. If buffer 0 is an input, the first output can have ID 1.
        let output_tolerance: Vec<Value> = self
            .spec
            .numerics
            .output_tolerance
            .iter()
            .map(|policy| policy.as_ref().map(policy_json).unwrap_or(Value::Null))
            .collect();
        let access: Vec<Value> = self
            .spec
            .effects
            .access
            .iter()
            .map(|access| json!(access_name(*access)))
            .collect();
        json!({
            "format": "verikernel.opspec.frozen.v1",
            "dim_names": self.dim_names,
            "scalar_names": self.scalar_names,
            "buffer_names": self.buffer_names,
            "domain": {
                "dims": dims,
                "scalars": scalars,
                "buffers": buffers,
                "constraints": constraints,
            },
            "math": { "outputs": outputs },
            "numerics": {
                "mode": mode_name(self.spec.numerics.mode),
                "min_acc_dtype": storage_name(self.spec.numerics.min_acc_dtype),
                "require_finite": self.spec.numerics.require_finite,
                "default_tolerance": self.spec.numerics.default_tolerance.as_ref().map(policy_json),
                "output_tolerance": output_tolerance,
            },
            "effects": {
                "access": access,
                "null_slot_protected": self.spec.effects.null_slot_protected,
            },
        })
    }

    /// Pretty-printed deterministic JSON projection.
    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(&self.to_json_value())
    }
}

/// Parse a manifest from JSON and freeze the manifest/Rust-source combination into an `OpSpec`.
pub fn freeze_op_spec_json(
    source: &str,
    manifest_json: &str,
) -> Result<FrozenOpSpec, Vec<FrontendError>> {
    // Decode directly into the schema so duplicate fields cannot disappear
    // into an intermediate map. Only explicitly optional or defaulted fields
    // may be absent; in particular the default tolerance itself is required.
    let manifest: Manifest = serde_json::from_str(manifest_json).map_err(|error| {
        vec![FrontendError {
            function: None,
            site: "manifest".to_owned(),
            message: format!("invalid manifest JSON: {error}"),
        }]
    })?;
    freeze_op_spec(source, &manifest)
}

/// Parse and check Rust math source, validate the manifest and return the frozen `OpSpec`.
pub fn freeze_op_spec(
    source: &str,
    manifest: &Manifest,
) -> Result<FrozenOpSpec, Vec<FrontendError>> {
    // Diagnostics accumulate within a phase. An invalid manifest stops before
    // Rust parsing, and a syntax error stops before any subset checks.
    let prepared = prepare_manifest(manifest)?;
    let file = syn::parse_file(source).map_err(|error| {
        vec![FrontendError {
            function: None,
            site: "source".to_owned(),
            message: format!("Rust syntax error: {error}"),
        }]
    })?;
    freeze_parsed(&file, prepared)
}

/// Cloneable structural extent used for shape queries and `Matrix::from_fn` equality checks.
#[derive(Clone, Debug, PartialEq, Eq)]
enum ExtentIr {
    Const(u64),
    Dim(u32),
    Div { dim_id: u32, divisor: u64 },
    Cdiv { dim_id: u32, divisor: u64 },
    Add(Box<ExtentIr>, Box<ExtentIr>),
    Mul(Box<ExtentIr>, Box<ExtentIr>),
    CeilDiv(Box<ExtentIr>, u64),
}

impl ExtentIr {
    fn to_extent(&self) -> Extent {
        match self {
            Self::Const(val) => Extent::Const { val: *val },
            Self::Dim(dim_id) => Extent::Dim { dim_id: *dim_id },
            Self::Div { dim_id, divisor } => Extent::Div {
                dim_id: *dim_id,
                divisor: *divisor,
            },
            Self::Cdiv { dim_id, divisor } => Extent::Cdiv {
                dim_id: *dim_id,
                divisor: *divisor,
            },
            Self::Add(lhs, rhs) => {
                Extent::Add(Box::new(lhs.to_extent()), Box::new(rhs.to_extent()))
            }
            Self::Mul(lhs, rhs) => {
                Extent::Mul(Box::new(lhs.to_extent()), Box::new(rhs.to_extent()))
            }
            Self::CeilDiv(expr, divisor) => Extent::CeilDiv(Box::new(expr.to_extent()), *divisor),
        }
    }
}

// Dimensions, scalars and buffers have separate zero-based ID spaces. The
// maps resolve names; declaration order, not key order, assigns IDs. For
// buffer b, all buffer_* vectors and both Effects vectors agree on slot b.
struct PreparedManifest {
    dim_names: Vec<String>,
    dim_bounds: Vec<DimBound>,
    scalar_names: Vec<String>,
    scalars_by_name: BTreeMap<String, u32>,
    scalar_decls: Vec<ScalarDecl>,
    buffer_names: Vec<String>,
    buffers_by_name: BTreeMap<String, u32>,
    buffer_dtypes: Vec<Storage>,
    buffer_ranges: Vec<Option<CoreValueRange>>,
    buffer_invariants: Vec<Option<Uniqueness>>,
    buffer_shapes: Vec<Vec<ExtentIr>>,
    buffer_access: Vec<Access>,
    constraints: Vec<String>,
    outputs: Vec<(u32, String)>,
    numerics: Numerics,
    effects: Effects,
}

fn validate_identifier(name: &str, context: &str, errors: &mut Vec<FrontendError>) {
    if name.starts_with("r#") {
        errors.push(FrontendError {
            function: None,
            site: context.to_owned(),
            message: format!("raw identifier `{name}` is unsupported"),
        });
        return;
    }
    if !name.is_ascii() {
        errors.push(FrontendError {
            function: None,
            site: context.to_owned(),
            message: format!("non-ASCII identifier `{name}` is unsupported"),
        });
        return;
    }
    if name == "_" {
        errors.push(FrontendError {
            function: None,
            site: context.to_owned(),
            message: "wildcard identifier `_` is not a value binding".to_owned(),
        });
        return;
    }
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        errors.push(FrontendError {
            function: None,
            site: context.to_owned(),
            message: "empty identifier is unsupported".to_owned(),
        });
        return;
    };
    if !(first == '_' || first.is_ascii_lowercase()) {
        errors.push(FrontendError {
            function: None,
            site: context.to_owned(),
            message: format!("identifier `{name}` must start with a lowercase ASCII letter or `_`"),
        });
        return;
    }
    if !chars.all(|c| c == '_' || c.is_ascii_lowercase() || c.is_ascii_digit()) {
        errors.push(FrontendError {
            function: None,
            site: context.to_owned(),
            message: format!(
                "identifier `{name}` must be ASCII snake_case (lowercase letters, digits, `_`)"
            ),
        });
    }
}

fn validate_lower_identifier(name: &str) -> Result<(), String> {
    if name.starts_with("r#") {
        return Err(format!("raw identifier `{name}` is unsupported"));
    }
    if !name.is_ascii() {
        return Err(format!("non-ASCII identifier `{name}` is unsupported"));
    }
    if name == "_" {
        return Err("wildcard identifier `_` is not a value binding".to_owned());
    }
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return Err("empty identifier is unsupported".to_owned());
    };
    if !(first == '_' || first.is_ascii_lowercase()) {
        return Err(format!(
            "identifier `{name}` must start with a lowercase ASCII letter or `_`"
        ));
    }
    if !chars.all(|c| c == '_' || c.is_ascii_lowercase() || c.is_ascii_digit()) {
        return Err(format!(
            "identifier `{name}` must be ASCII snake_case (lowercase letters, digits, `_`)"
        ));
    }
    Ok(())
}

// Div must be exact for every allowed dimension, not just for one sample.
// A fixed value or a sufficiently strong multiple_of supplies that guarantee.
// For example, [8, 16] with multiple_of 4 admits 12, so division by 8 fails
// despite both endpoints being divisible. Cdiv and CeilDiv round up instead.
fn dim_divisible_by(bound: &DimBound, divisor: u64) -> bool {
    divisor > 0
        && ((bound.min == bound.max && bound.min.is_multiple_of(divisor))
            || bound.multiple_of.is_multiple_of(divisor))
}

fn resolve_extent(
    spec: &ExtentSpec,
    dims_by_name: &BTreeMap<String, u32>,
    dim_bounds: &[DimBound],
    errors: &mut Vec<FrontendError>,
    site: &str,
) -> Option<ExtentIr> {
    match spec {
        ExtentSpec::Const { value } => Some(ExtentIr::Const(*value)),
        ExtentSpec::Dim { dim } => match dims_by_name.get(dim) {
            Some(dim_id) => Some(ExtentIr::Dim(*dim_id)),
            None => {
                errors.push(FrontendError {
                    function: None,
                    site: site.to_owned(),
                    message: format!("unknown dimension `{dim}` in extent"),
                });
                None
            }
        },
        ExtentSpec::Div { dim, divisor } => {
            let Some(&dim_id) = dims_by_name.get(dim) else {
                errors.push(FrontendError {
                    function: None,
                    site: site.to_owned(),
                    message: format!("unknown dimension `{dim}` in extent"),
                });
                return None;
            };
            if *divisor == 0 {
                errors.push(FrontendError {
                    function: None,
                    site: site.to_owned(),
                    message: "extent divisor must be positive".to_owned(),
                });
                return None;
            }
            if !dim_divisible_by(&dim_bounds[dim_id as usize], *divisor) {
                errors.push(FrontendError {
                    function: None,
                    site: site.to_owned(),
                    message: format!(
                        "exact division by {divisor} is not guaranteed by dimension `{dim}` bounds"
                    ),
                });
                return None;
            }
            Some(ExtentIr::Div {
                dim_id,
                divisor: *divisor,
            })
        }
        ExtentSpec::Cdiv { dim, divisor } => {
            let Some(&dim_id) = dims_by_name.get(dim) else {
                errors.push(FrontendError {
                    function: None,
                    site: site.to_owned(),
                    message: format!("unknown dimension `{dim}` in extent"),
                });
                return None;
            };
            if *divisor == 0 {
                errors.push(FrontendError {
                    function: None,
                    site: site.to_owned(),
                    message: "extent divisor must be positive".to_owned(),
                });
                return None;
            }
            Some(ExtentIr::Cdiv {
                dim_id,
                divisor: *divisor,
            })
        }
        ExtentSpec::Add { lhs, rhs } => {
            let left = resolve_extent(lhs, dims_by_name, dim_bounds, errors, site);
            let right = resolve_extent(rhs, dims_by_name, dim_bounds, errors, site);
            Some(ExtentIr::Add(Box::new(left?), Box::new(right?)))
        }
        ExtentSpec::Mul { lhs, rhs } => {
            let left = resolve_extent(lhs, dims_by_name, dim_bounds, errors, site);
            let right = resolve_extent(rhs, dims_by_name, dim_bounds, errors, site);
            Some(ExtentIr::Mul(Box::new(left?), Box::new(right?)))
        }
        ExtentSpec::CeilDiv { expr, divisor } => {
            if *divisor == 0 {
                errors.push(FrontendError {
                    function: None,
                    site: site.to_owned(),
                    message: "extent divisor must be positive".to_owned(),
                });
                return None;
            }
            let inner = resolve_extent(expr, dims_by_name, dim_bounds, errors, site);
            Some(ExtentIr::CeilDiv(Box::new(inner?), *divisor))
        }
    }
}

fn resolve_range(
    spec: &RangeSpec,
    errors: &mut Vec<FrontendError>,
    site: &str,
) -> Option<CoreValueRange> {
    if !spec.min.is_finite() || !spec.max.is_finite() {
        errors.push(FrontendError {
            function: None,
            site: site.to_owned(),
            message: "value range endpoints must be finite".to_owned(),
        });
        return None;
    }
    if spec.min > spec.max {
        errors.push(FrontendError {
            function: None,
            site: site.to_owned(),
            message: format!(
                "value range minimum {} exceeds maximum {}",
                spec.min, spec.max
            ),
        });
        return None;
    }
    // Bound the shortest round-trip decimal of each binary64 endpoint, not the
    // original JSON token. Keep exact matches and move other endpoints outward.
    let lo = f64_to_dy_round_neg_inf(spec.min);
    let hi = f64_to_dy_round_up(spec.max);
    match (lo, hi) {
        (Some(lo), Some(hi)) => Some(CoreValueRange { lo, hi }),
        _ => {
            errors.push(FrontendError {
                function: None,
                site: site.to_owned(),
                message: "value range endpoints cannot be converted to dyadics".to_owned(),
            });
            None
        }
    }
}

fn resolve_policy(
    spec: &ToleranceSpec,
    errors: &mut Vec<FrontendError>,
    site: &str,
) -> Option<TolerancePolicy> {
    match spec {
        ToleranceSpec::ExactBits {} => Some(TolerancePolicy::ExactBits),
        ToleranceSpec::Bounded {
            abs_tol,
            rel_tol,
            scale,
        } => {
            for (name, value) in [("abs_tol", *abs_tol), ("rel_tol", *rel_tol)] {
                if !value.is_finite() || value < 0.0 {
                    errors.push(FrontendError {
                        function: None,
                        site: site.to_owned(),
                        message: format!("`{name}` must be finite and nonnegative"),
                    });
                }
            }
            // Keep each tolerance at or below its shortest round-trip decimal;
            // rounding up could relax the error budget.
            let abs_dy = f64_to_dy_round_down(*abs_tol);
            let rel_dy = f64_to_dy_round_down(*rel_tol);
            match (abs_dy, rel_dy) {
                (Some(abs_tol), Some(rel_tol)) => Some(TolerancePolicy::Bounded {
                    abs_tol,
                    rel_tol,
                    scale: scale.scale(),
                }),
                _ => {
                    errors.push(FrontendError {
                        function: None,
                        site: site.to_owned(),
                        message: "tolerance cannot be converted to a dyadic".to_owned(),
                    });
                    None
                }
            }
        }
    }
}

fn policy_allowed_for_mode(mode: Mode, policy: &TolerancePolicy) -> bool {
    match mode {
        Mode::ExactBitwise => matches!(policy, TolerancePolicy::ExactBits),
        Mode::ExactAlgebraic => true,
    }
}

fn policy_allowed_for_output(mode: Mode, dtype: Storage, policy: &TolerancePolicy) -> bool {
    policy_allowed_for_mode(mode, policy)
        && match policy {
            TolerancePolicy::ExactBits => true,
            TolerancePolicy::Bounded { .. } => !storage_is_integer(dtype),
        }
}

fn check_declaration_capacity(
    dims: usize,
    scalars: usize,
    buffers: usize,
) -> Result<(), Vec<FrontendError>> {
    let mut errors = Vec::new();
    for (table, len) in [("dims", dims), ("scalars", scalars), ("buffers", buffers)] {
        if u32::try_from(len.saturating_sub(1)).is_err() {
            errors.push(FrontendError {
                function: None,
                site: format!("manifest {table}"),
                message: format!("{len} declarations exceed the u32 ID capacity"),
            });
        }
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

fn prepare_manifest(manifest: &Manifest) -> Result<PreparedManifest, Vec<FrontendError>> {
    // Check the last ID before narrowing any index: 2^32 entries fit because
    // IDs start at zero. One more would alias the first declaration.
    check_declaration_capacity(
        manifest.dims.len(),
        manifest.scalars.len(),
        manifest.buffers.len(),
    )?;
    let mut errors = Vec::new();
    let mut dim_names = Vec::new();
    let mut dims_by_name = BTreeMap::new();
    let mut dim_bounds = Vec::new();
    for (index, dim) in manifest.dims.iter().enumerate() {
        let site = format!("dimension {index}");
        validate_identifier(&dim.name, &site, &mut errors);
        if is_builtin_name(&dim.name) {
            errors.push(FrontendError {
                function: None,
                site: site.clone(),
                message: format!(
                    "dimension name `{}` collides with a whitelisted primitive",
                    dim.name
                ),
            });
        }
        if dims_by_name.contains_key(&dim.name) {
            errors.push(FrontendError {
                function: None,
                site: site.clone(),
                message: format!("duplicate dimension name `{}`", dim.name),
            });
        }
        // These are structural checks, not a witness. Bounds [3, 3] and
        // multiple_of 2 pass these two tests but admit no dimension value.
        if dim.multiple_of == 0 {
            errors.push(FrontendError {
                function: None,
                site: site.clone(),
                message: format!("dimension `{}` requires positive `multiple_of`", dim.name),
            });
        }
        if dim.min > dim.max {
            errors.push(FrontendError {
                function: None,
                site: site.clone(),
                message: format!(
                    "dimension `{}` minimum {} exceeds maximum {}",
                    dim.name, dim.min, dim.max
                ),
            });
        }
        let id = index as u32;
        dims_by_name.entry(dim.name.clone()).or_insert(id);
        dim_names.push(dim.name.clone());
        dim_bounds.push(DimBound {
            min: dim.min,
            max: dim.max,
            multiple_of: dim.multiple_of,
        });
    }

    let mut scalar_names = Vec::new();
    let mut scalars_by_name = BTreeMap::new();
    let mut scalar_decls = Vec::new();
    for (index, scalar) in manifest.scalars.iter().enumerate() {
        let site = format!("scalar `{}`", scalar.name);
        validate_identifier(&scalar.name, &site, &mut errors);
        if is_builtin_name(&scalar.name) {
            errors.push(FrontendError {
                function: None,
                site: site.clone(),
                message: format!(
                    "scalar name `{}` collides with a whitelisted primitive",
                    scalar.name
                ),
            });
        }
        if scalar_names.contains(&scalar.name) {
            errors.push(FrontendError {
                function: None,
                site: site.clone(),
                message: format!("duplicate scalar name `{}`", scalar.name),
            });
        }
        let dtype = scalar.dtype.storage();
        let binds_dim = match &scalar.binds_dim {
            Some(dim_name) => match dims_by_name.get(dim_name) {
                Some(&dim_id) => {
                    if !storage_is_integer(dtype) {
                        errors.push(FrontendError {
                            function: None,
                            site: site.clone(),
                            message: format!(
                                "scalar `{}` binds dimension `{dim_name}` but has non-integer dtype `{}`",
                                scalar.name,
                                storage_name(dtype)
                            ),
                        });
                    }
                    Some(dim_id)
                }
                None => {
                    errors.push(FrontendError {
                        function: None,
                        site: site.clone(),
                        message: format!(
                            "scalar `{}` binds unknown dimension `{dim_name}`",
                            scalar.name
                        ),
                    });
                    None
                }
            },
            None => None,
        };
        let value_range = scalar
            .value_range
            .as_ref()
            .and_then(|range| resolve_range(range, &mut errors, &site));
        let id = index as u32;
        scalars_by_name.entry(scalar.name.clone()).or_insert(id);
        scalar_names.push(scalar.name.clone());
        scalar_decls.push(ScalarDecl {
            dtype,
            binds_dim,
            positive: scalar.positive,
            value_range,
        });
    }

    let mut buffer_names: Vec<String> = Vec::new();
    let mut buffers_by_name = BTreeMap::new();
    let mut buffer_dtypes = Vec::new();
    let mut buffer_ranges = Vec::new();
    let mut buffer_invariants = Vec::new();
    let mut buffer_shapes = Vec::new();
    let mut buffer_access = Vec::new();
    for (index, buffer) in manifest.buffers.iter().enumerate() {
        let site = format!("buffer `{}`", buffer.name);
        validate_identifier(&buffer.name, &site, &mut errors);
        if is_builtin_name(&buffer.name) {
            errors.push(FrontendError {
                function: None,
                site: site.clone(),
                message: format!(
                    "buffer name `{}` collides with a whitelisted primitive",
                    buffer.name
                ),
            });
        }
        // Buffers and scalars share the entry parameter namespace. Dimension
        // names resolve separately in extents and binds_dim, not as bare values.
        if buffer_names.contains(&buffer.name) || scalar_names.contains(&buffer.name) {
            errors.push(FrontendError {
                function: None,
                site: site.clone(),
                message: format!(
                    "duplicate name `{}` in buffer/scalar namespace",
                    buffer.name
                ),
            });
        }
        let dtype = buffer.dtype.storage();
        let access = buffer.access.access();
        let mut shape = Vec::new();
        if buffer.shape.is_empty() {
            errors.push(FrontendError {
                function: None,
                site: site.clone(),
                message: format!("buffer `{}` shape must have at least one axis", buffer.name),
            });
        }
        for (axis, extent) in buffer.shape.iter().enumerate() {
            let axis_site = format!("{site} shape[{axis}]");
            // On failure keep later axes at their original positions while
            // collecting errors. The final error check discards the entire shape.
            match resolve_extent(extent, &dims_by_name, &dim_bounds, &mut errors, &axis_site) {
                Some(extent) => shape.push(extent),
                None => shape.push(ExtentIr::Const(1)),
            }
        }
        let value_range = buffer
            .value_range
            .as_ref()
            .and_then(|range| resolve_range(range, &mut errors, &site));
        if buffer.value_range.is_some() && !matches!(access, Access::In | Access::InOut) {
            errors.push(FrontendError {
                function: None,
                site: site.clone(),
                message: format!(
                    "buffer `{}` value_range is allowed only on input or in-out buffers",
                    buffer.name
                ),
            });
        }
        // UniqueExcept permits repeated copies of one decoded integer. Check
        // that it can actually occur: -1 is not a U8 sentinel for the word 255.
        let elem_invariant = match &buffer.elem_invariant {
            Some(invariant) => {
                if !matches!(access, Access::In) || !storage_is_integer(dtype) {
                    errors.push(FrontendError {
                        function: None,
                        site: site.clone(),
                        message: format!(
                            "buffer `{}` elem_invariant requires a read-only integer buffer",
                            buffer.name
                        ),
                    });
                }
                if let UniquenessSpec::UniqueExcept { value } = invariant
                    && !int_representable(dtype, *value)
                {
                    errors.push(FrontendError {
                        function: None,
                        site: site.clone(),
                        message: format!(
                            "buffer `{}` uniqueness sentinel {value} is not representable in `{}`",
                            buffer.name,
                            storage_name(dtype)
                        ),
                    });
                }
                Some(invariant.uniqueness())
            }
            None => None,
        };
        if buffer.null_slot_protected && !matches!(access, Access::InOut) {
            errors.push(FrontendError {
                function: None,
                site: site.clone(),
                message: format!(
                    "buffer `{}` null_slot_protected is allowed only on in-out buffers",
                    buffer.name
                ),
            });
        }
        let id = index as u32;
        buffers_by_name.entry(buffer.name.clone()).or_insert(id);
        buffer_names.push(buffer.name.clone());
        buffer_dtypes.push(dtype);
        buffer_ranges.push(value_range);
        buffer_invariants.push(elem_invariant);
        buffer_shapes.push(shape);
        buffer_access.push(access);
    }

    let mut constraints = Vec::new();
    for (index, function) in manifest.constraints.iter().enumerate() {
        let site = format!("constraint {index}");
        if let Err(message) = validate_lower_identifier(function) {
            errors.push(FrontendError {
                function: None,
                site,
                message: format!("invalid constraint function name `{function}`: {message}"),
            });
        }
        constraints.push(function.clone());
    }

    let mut outputs = Vec::new();
    // Check both directions: every definition targets a distinct writable
    // buffer, and every writable buffer has a definition. Key coverage by
    // target ID, since one function can supply multiple outputs.
    let mut covered = BTreeSet::new();
    if manifest.outputs.is_empty() {
        errors.push(FrontendError {
            function: None,
            site: "manifest outputs".to_owned(),
            message: "at least one output definition is required".to_owned(),
        });
    }
    for (index, output) in manifest.outputs.iter().enumerate() {
        let site = format!("output {index} (`{}`)", output.target);
        let target = buffers_by_name.get(&output.target).copied();
        match target {
            Some(buffer_id) => {
                if !matches!(
                    buffer_access[buffer_id as usize],
                    Access::Out | Access::InOut
                ) {
                    errors.push(FrontendError {
                        function: None,
                        site: site.clone(),
                        message: format!(
                            "output target `{}` must be an out or in-out buffer",
                            output.target
                        ),
                    });
                }
                if !covered.insert(buffer_id) {
                    errors.push(FrontendError {
                        function: None,
                        site: site.clone(),
                        message: format!(
                            "duplicate output definition for buffer `{}`",
                            output.target
                        ),
                    });
                }
            }
            None => errors.push(FrontendError {
                function: None,
                site: site.clone(),
                message: format!("unknown output buffer `{}`", output.target),
            }),
        }
        if let Err(message) = validate_lower_identifier(&output.function) {
            errors.push(FrontendError {
                function: None,
                site: site.clone(),
                message: format!(
                    "invalid output function name `{}`: {message}",
                    output.function
                ),
            });
        }
        if let Some(buffer_id) = target {
            outputs.push((buffer_id, output.function.clone()));
        }
    }
    for (buffer_id, name) in buffer_names.iter().enumerate() {
        if matches!(buffer_access[buffer_id], Access::Out | Access::InOut)
            && !covered.contains(&(buffer_id as u32))
        {
            errors.push(FrontendError {
                function: None,
                site: "manifest outputs".to_owned(),
                message: format!("writable buffer `{name}` has no output definition"),
            });
        }
    }

    let mode = manifest.numerics.mode.mode();
    let min_acc_dtype = manifest.numerics.min_acc_dtype.storage();
    if !storage_is_acc_float(min_acc_dtype) {
        errors.push(FrontendError {
            function: None,
            site: "manifest numerics".to_owned(),
            message: format!(
                "`min_acc_dtype` must be F16, Bf16, or F32, found `{}`",
                storage_name(min_acc_dtype)
            ),
        });
    }
    let default_tolerance = resolve_policy(
        &manifest.numerics.default_tolerance,
        &mut errors,
        "default_tolerance",
    );
    if let Some(policy) = &default_tolerance
        && !policy_allowed_for_mode(mode, policy)
    {
        errors.push(FrontendError {
            function: None,
            site: "default_tolerance".to_owned(),
            message: format!(
                "default tolerance is incompatible with mode `{}`",
                mode_name(mode)
            ),
        });
    }
    let mut overrides: BTreeMap<u32, TolerancePolicy> = BTreeMap::new();
    for (index, entry) in manifest.numerics.output_tolerance.iter().enumerate() {
        let site = format!("output_tolerance {index} (`{}`)", entry.buffer);
        let Some(&buffer_id) = buffers_by_name.get(&entry.buffer) else {
            errors.push(FrontendError {
                function: None,
                site,
                message: format!("unknown output tolerance buffer `{}`", entry.buffer),
            });
            continue;
        };
        if !matches!(
            buffer_access[buffer_id as usize],
            Access::Out | Access::InOut
        ) {
            errors.push(FrontendError {
                function: None,
                site,
                message: format!(
                    "output tolerance override `{}` must target an out or in-out buffer",
                    entry.buffer
                ),
            });
            continue;
        }
        let Some(policy) = resolve_policy(&entry.policy, &mut errors, &site) else {
            continue;
        };
        let dtype = buffer_dtypes[buffer_id as usize];
        if !policy_allowed_for_output(mode, dtype, &policy) {
            errors.push(FrontendError {
                function: None,
                site,
                message: format!(
                    "output tolerance policy for buffer `{}` is incompatible with mode `{}` and dtype `{}`",
                    entry.buffer,
                    mode_name(mode),
                    storage_name(dtype)
                ),
            });
        }
        if overrides.insert(buffer_id, policy).is_some() {
            errors.push(FrontendError {
                function: None,
                site: "output_tolerance".to_owned(),
                message: format!(
                    "duplicate output tolerance override for buffer `{}`",
                    entry.buffer
                ),
            });
        }
    }
    // Store only overrides but check the effective policy for every output.
    // Under ExactAlgebraic a bounded default can cover float outputs while
    // an integer output needs its own ExactBits override. None for a writable
    // buffer means inherit the default, never skip comparison.
    let mut output_tolerance = Vec::new();
    for (buffer_id, &dtype) in buffer_dtypes.iter().enumerate() {
        match buffer_access[buffer_id] {
            Access::In => output_tolerance.push(None),
            Access::Out | Access::InOut => {
                if let Some(policy) = overrides.get(&(buffer_id as u32)) {
                    output_tolerance.push(Some(*policy));
                } else {
                    match default_tolerance {
                        Some(policy) => {
                            if !policy_allowed_for_output(mode, dtype, &policy) {
                                errors.push(FrontendError {
                                    function: None,
                                    site: "manifest numerics".to_owned(),
                                    message: format!(
                                        "output buffer `{}` dtype `{}` requires a compatible explicit tolerance under mode `{}`",
                                        buffer_names[buffer_id],
                                        storage_name(dtype),
                                        mode_name(mode)
                                    ),
                                });
                            }
                            output_tolerance.push(None);
                        }
                        None => output_tolerance.push(None),
                    }
                }
            }
        }
    }

    if !errors.is_empty() {
        return Err(errors);
    }
    Ok(PreparedManifest {
        dim_names,
        dim_bounds,
        scalar_names,
        scalars_by_name,
        scalar_decls,
        buffer_names,
        buffers_by_name,
        buffer_dtypes,
        buffer_ranges,
        buffer_invariants,
        buffer_shapes,
        buffer_access: buffer_access.clone(),
        constraints,
        outputs,
        numerics: Numerics {
            mode,
            min_acc_dtype,
            require_finite: manifest.numerics.require_finite,
            default_tolerance,
            output_tolerance,
        },
        effects: Effects {
            access: buffer_access,
            null_slot_protected: manifest
                .buffers
                .iter()
                .map(|buffer| buffer.null_slot_protected)
                .collect(),
        },
    })
}

#[derive(Clone, Debug)]
struct ParamInfo {
    name: String,
    sort: ValueSort,
}

#[derive(Clone, Debug)]
struct FunctionInfo {
    params: Vec<ParamInfo>,
    return_sort: ValueSort,
}

// Diagnostic spelling only: this drops generic arguments. Recognition uses
// the actual segments in single_path_ident or the dedicated call checks, so
// neither a qualified name nor a generic call is accepted by its final name.
fn path_text(path: &syn::Path) -> String {
    let mut text = String::new();
    if path.leading_colon.is_some() {
        text.push_str("::");
    }
    for (index, segment) in path.segments.iter().enumerate() {
        if index > 0 {
            text.push_str("::");
        }
        text.push_str(&segment.ident.to_string());
    }
    text
}

fn single_path_ident(path: &syn::Path) -> Option<String> {
    if path.leading_colon.is_some() || path.segments.len() != 1 {
        return None;
    }
    let segment = path.segments.iter().next()?;
    if !matches!(segment.arguments, syn::PathArguments::None) {
        return None;
    }
    Some(segment.ident.to_string())
}

fn is_decimal_int_token(int: &syn::LitInt) -> bool {
    let token = int.token().to_string();
    let digits = token.strip_prefix('-').unwrap_or(&token);
    !matches!(
        digits.get(..2),
        Some("0x" | "0X" | "0o" | "0O" | "0b" | "0B")
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FreeCall {
    Abs,
    Floor,
    ToReal,
    ToInt,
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
    Min,
    Max,
    FloorDiv,
    FloorMod,
    Cast(Storage),
    Quantize(Storage),
    FromBits(Storage),
}

impl FreeCall {
    fn arity(self) -> usize {
        match self {
            Self::Min | Self::Max | Self::FloorDiv | Self::FloorMod => 2,
            Self::Abs
            | Self::Floor
            | Self::ToReal
            | Self::ToInt
            | Self::Sqrt
            | Self::Exp
            | Self::Tanh
            | Self::Silu
            | Self::Sigmoid
            | Self::Gelu
            | Self::Sin
            | Self::Cos
            | Self::Log
            | Self::Rsqrt
            | Self::Cast(_)
            | Self::Quantize(_)
            | Self::FromBits(_) => 1,
        }
    }
}

// Use the same exact spellings for reserving names and dispatching calls.
// A prefix alone does not identify a conversion; the suffix selects a known
// storage format. translate_free_call checks the operand and result sorts.
fn parse_free_call(name: &str) -> Option<FreeCall> {
    let call = match name {
        "abs" => FreeCall::Abs,
        "floor" => FreeCall::Floor,
        "to_real" => FreeCall::ToReal,
        "to_int" => FreeCall::ToInt,
        "sqrt" => FreeCall::Sqrt,
        "exp" => FreeCall::Exp,
        "tanh" => FreeCall::Tanh,
        "silu" => FreeCall::Silu,
        "sigmoid" => FreeCall::Sigmoid,
        "gelu" => FreeCall::Gelu,
        "sin" => FreeCall::Sin,
        "cos" => FreeCall::Cos,
        "log" => FreeCall::Log,
        "rsqrt" => FreeCall::Rsqrt,
        "min" => FreeCall::Min,
        "max" => FreeCall::Max,
        "floor_div" => FreeCall::FloorDiv,
        "floor_mod" => FreeCall::FloorMod,
        _ => {
            if let Some(rest) = name.strip_prefix("cast_") {
                FreeCall::Cast(storage_from_name(rest)?)
            } else if let Some(rest) = name.strip_prefix("quantize_") {
                FreeCall::Quantize(storage_from_name(rest)?)
            } else {
                let rest = name.strip_prefix("from_bits_")?;
                FreeCall::FromBits(storage_from_name(rest)?)
            }
        }
    };
    Some(call)
}

fn is_builtin_name(name: &str) -> bool {
    matches!(
        name,
        "Matrix" | "from_fn" | "sum" | "fold" | "scan" | "bool" | "i64" | "f64" | "true" | "false"
    ) || parse_free_call(name).is_some()
}

fn describe_item(item: &syn::Item) -> &'static str {
    match item {
        syn::Item::Const(_) => "`const` item",
        syn::Item::Enum(_) => "`enum` item",
        syn::Item::ExternCrate(_) => "`extern crate` item",
        syn::Item::Fn(_) => "function item",
        syn::Item::ForeignMod(_) => "`extern` block",
        syn::Item::Impl(_) => "`impl` item",
        syn::Item::Macro(_) => "macro item",
        syn::Item::Mod(_) => "`mod` item",
        syn::Item::Static(_) => "`static` item",
        syn::Item::Struct(_) => "`struct` item",
        syn::Item::Trait(_) => "`trait` item",
        syn::Item::TraitAlias(_) => "`trait alias` item",
        syn::Item::Type(_) => "`type` alias",
        syn::Item::Union(_) => "`union` item",
        syn::Item::Use(_) => "`use` item",
        syn::Item::Verbatim(_) => "verbatim item",
        _ => "unsupported item",
    }
}

fn describe_type(ty: &syn::Type) -> &'static str {
    match ty {
        syn::Type::Array(_) => "array type",
        syn::Type::FnPtr(_) => "function pointer type",
        syn::Type::Group(_) => "grouped type",
        syn::Type::ImplTrait(_) => "`impl Trait` type",
        syn::Type::Infer(_) => "inferred `_` type",
        syn::Type::Macro(_) => "macro type",
        syn::Type::Never(_) => "never type",
        syn::Type::Path(_) => "type path",
        syn::Type::Ptr(_) => "raw pointer type",
        syn::Type::Reference(_) => "reference type",
        syn::Type::Slice(_) => "slice type",
        syn::Type::TraitObject(_) => "trait object type",
        syn::Type::Tuple(_) => "tuple type",
        syn::Type::Verbatim(_) => "verbatim type",
        _ => "unsupported type",
    }
}

fn describe_pat(pat: &syn::Pat) -> &'static str {
    match pat {
        syn::Pat::Const(_) => "`const` pattern",
        syn::Pat::Guard(_) => "guarded pattern",
        syn::Pat::Ident(_) => "identifier pattern",
        syn::Pat::Lit(_) => "literal pattern",
        syn::Pat::Macro(_) => "macro pattern",
        syn::Pat::Or(_) => "or-pattern",
        syn::Pat::Paren(_) => "parenthesized pattern",
        syn::Pat::Path(_) => "path pattern",
        syn::Pat::Range(_) => "range pattern",
        syn::Pat::Reference(_) => "reference pattern",
        syn::Pat::Rest(_) => "rest pattern",
        syn::Pat::Slice(_) => "slice pattern",
        syn::Pat::Struct(_) => "struct pattern",
        syn::Pat::Tuple(_) => "tuple pattern",
        syn::Pat::TupleStruct(_) => "tuple-struct pattern",
        syn::Pat::Type(_) => "type-annotated pattern",
        syn::Pat::Verbatim(_) => "verbatim pattern",
        syn::Pat::Wild(_) => "wildcard `_` pattern",
        _ => "unsupported pattern",
    }
}

fn describe_lit(lit: &syn::Lit) -> &'static str {
    match lit {
        syn::Lit::Str(_) => "string literal",
        syn::Lit::ByteStr(_) => "byte string literal",
        syn::Lit::CStr(_) => "C string literal",
        syn::Lit::Byte(_) => "byte literal",
        syn::Lit::Char(_) => "character literal",
        syn::Lit::Int(_) => "integer literal",
        syn::Lit::Float(_) => "float literal",
        syn::Lit::Bool(_) => "boolean literal",
        syn::Lit::Verbatim(_) => "verbatim literal",
        _ => "unsupported literal",
    }
}

fn describe_expr(expr: &syn::Expr) -> &'static str {
    match expr {
        syn::Expr::Array(_) => "array literal",
        syn::Expr::Assign(_) => "assignment",
        syn::Expr::Async(_) => "`async` block",
        syn::Expr::Await(_) => "`.await` expression",
        syn::Expr::Binary(_) => "binary expression",
        syn::Expr::Block(_) => "block expression",
        syn::Expr::Break(_) => "`break` expression",
        syn::Expr::Call(_) => "function call",
        syn::Expr::Cast(_) => "`as` cast",
        syn::Expr::Closure(_) => "closure",
        syn::Expr::Const(_) => "`const` block",
        syn::Expr::Continue(_) => "`continue` expression",
        syn::Expr::Field(_) => "field access",
        syn::Expr::ForLoop(_) => "`for` loop",
        syn::Expr::Group(_) => "grouped expression",
        syn::Expr::If(_) => "`if` expression",
        syn::Expr::Index(_) => "index expression",
        syn::Expr::Infer(_) => "inferred `_` expression",
        syn::Expr::Let(_) => "`let` expression",
        syn::Expr::Lit(_) => "literal",
        syn::Expr::Loop(_) => "`loop` expression",
        syn::Expr::Macro(_) => "macro invocation",
        syn::Expr::Match(_) => "`match` expression",
        syn::Expr::MethodCall(_) => "method call",
        syn::Expr::Paren(_) => "parenthesized expression",
        syn::Expr::Path(_) => "path expression",
        syn::Expr::Range(_) => "range expression",
        syn::Expr::RawAddr(_) => "raw address-of expression",
        syn::Expr::Reference(_) => "reference expression",
        syn::Expr::Repeat(_) => "array repeat literal",
        syn::Expr::Return(_) => "`return` expression",
        syn::Expr::Struct(_) => "struct literal",
        syn::Expr::Try(_) => "`?` try expression",
        syn::Expr::TryBlock(_) => "`try` block",
        syn::Expr::Tuple(_) => "tuple expression",
        syn::Expr::Unary(_) => "unary expression",
        syn::Expr::Unsafe(_) => "`unsafe` block",
        syn::Expr::Verbatim(_) => "verbatim expression",
        syn::Expr::While(_) => "`while` loop",
        syn::Expr::Yield(_) => "`yield` expression",
        _ => "unsupported expression",
    }
}

fn parse_type(
    ty: &syn::Type,
    allow_buffer_ref: bool,
    expectation: &str,
    function: &str,
    site: &str,
    errors: &mut Vec<FrontendError>,
) -> Option<ValueSort> {
    let error = |errors: &mut Vec<FrontendError>, message: String| {
        errors.push(FrontendError {
            function: Some(function.to_owned()),
            site: site.to_owned(),
            message,
        });
    };
    match ty {
        syn::Type::Path(type_path) => {
            if !type_path.attrs.is_empty() {
                error(errors, "attributes on types are unsupported".to_owned());
            }
            if type_path.qself.is_some() {
                error(
                    errors,
                    format!("qualified type paths are unsupported (expected {expectation})"),
                );
                return None;
            }
            let Some(name) = single_path_ident(&type_path.path) else {
                error(
                    errors,
                    format!(
                        "unsupported type path `{}` (expected {expectation})",
                        path_text(&type_path.path)
                    ),
                );
                return None;
            };
            match name.as_str() {
                "Matrix" => Some(ValueSort::Matrix),
                "bool" => Some(ValueSort::Bool),
                "i64" => Some(ValueSort::Int),
                "f64" => Some(ValueSort::Real),
                _ => {
                    error(
                        errors,
                        format!("unsupported type `{name}` (expected {expectation})"),
                    );
                    None
                }
            }
        }
        syn::Type::Reference(reference) => {
            if !reference.attrs.is_empty() {
                error(
                    errors,
                    "attributes on reference types are unsupported".to_owned(),
                );
            }
            if reference.lifetime.is_some() {
                error(
                    errors,
                    "explicit lifetimes on reference types are unsupported".to_owned(),
                );
            }
            if reference.mutability.is_some() {
                error(errors, "mutable reference types are unsupported".to_owned());
            }
            if !allow_buffer_ref {
                error(
                    errors,
                    format!("reference types are unsupported here (expected {expectation})"),
                );
                return None;
            }
            if let syn::Type::Path(type_path) = reference.elem.as_ref()
                && type_path.attrs.is_empty()
                && type_path.qself.is_none()
                && single_path_ident(&type_path.path).as_deref() == Some("Matrix")
            {
                Some(ValueSort::MatrixRef)
            } else if let syn::Type::Slice(slice) = reference.elem.as_ref()
                && slice.attrs.is_empty()
                && let syn::Type::Path(element) = slice.elem.as_ref()
                && element.attrs.is_empty()
                && element.qself.is_none()
                && single_path_ident(&element.path).as_deref() == Some("f64")
            {
                Some(ValueSort::SliceRef)
            } else {
                error(
                    errors,
                    "only `&Matrix` and `&[f64]` are allowed as reference types".to_owned(),
                );
                None
            }
        }
        other => {
            error(
                errors,
                format!(
                    "unsupported type {} (expected {expectation})",
                    describe_type(other)
                ),
            );
            None
        }
    }
}

struct BindingIdent {
    name: String,
    annotation: Option<ValueSort>,
}

fn parse_binding_pat(
    pat: &syn::Pat,
    function: &str,
    site: &str,
    errors: &mut Vec<FrontendError>,
) -> Option<BindingIdent> {
    let error = |errors: &mut Vec<FrontendError>, message: String| {
        errors.push(FrontendError {
            function: Some(function.to_owned()),
            site: site.to_owned(),
            message,
        });
    };
    let check_ident = |pat_ident: &syn::PatIdent, errors: &mut Vec<FrontendError>| {
        if !pat_ident.attrs.is_empty() {
            error(
                errors,
                "attributes on binding patterns are unsupported".to_owned(),
            );
        }
        if pat_ident.by_ref.is_some() {
            error(errors, "`ref` binding patterns are unsupported".to_owned());
        }
        if pat_ident.mutability.is_some() {
            error(
                errors,
                "mutable bindings (`mut`) are unsupported; all bindings must be immutable"
                    .to_owned(),
            );
        }
        if pat_ident.subpat.is_some() {
            error(errors, "`@` subpatterns are unsupported".to_owned());
        }
        pat_ident.ident.to_string()
    };
    match pat {
        syn::Pat::Ident(pat_ident) => Some(BindingIdent {
            name: check_ident(pat_ident, errors),
            annotation: None,
        }),
        syn::Pat::Type(pat_type) => {
            if !pat_type.attrs.is_empty() {
                error(
                    errors,
                    "attributes on type-annotated binding patterns are unsupported".to_owned(),
                );
            }
            let annotation = parse_type(
                &pat_type.ty,
                false,
                "`bool`, `i64`, `f64`, or `Matrix`",
                function,
                site,
                errors,
            );
            match &*pat_type.pat {
                syn::Pat::Ident(pat_ident) => Some(BindingIdent {
                    name: check_ident(pat_ident, errors),
                    annotation,
                }),
                other => {
                    error(
                        errors,
                        format!(
                            "typed binding pattern must be a simple identifier, found {}",
                            describe_pat(other)
                        ),
                    );
                    None
                }
            }
        }
        other => {
            error(
                errors,
                format!(
                    "pattern must be a simple immutable identifier, found {}",
                    describe_pat(other)
                ),
            );
            None
        }
    }
}

// Collect all function names before checking parameters, then all signatures
// before translating bodies. Forward calls and collisions with later definitions
// are therefore handled alike regardless of source order. Keep the syntax trees
// alongside the signatures to translate each helper in its call site's context.
fn parse_signatures<'a>(
    file: &'a syn::File,
    manifest: &PreparedManifest,
    errors: &mut Vec<FrontendError>,
) -> (
    BTreeMap<String, FunctionInfo>,
    BTreeMap<String, &'a syn::ItemFn>,
) {
    if file.shebang.is_some() {
        errors.push(FrontendError {
            function: None,
            site: "source".to_owned(),
            message: "shebang lines are unsupported".to_owned(),
        });
    }
    if !file.attrs.is_empty() {
        errors.push(FrontendError {
            function: None,
            site: "source".to_owned(),
            message: "inner attributes are unsupported".to_owned(),
        });
    }
    let mut raw_functions: Vec<(String, &syn::ItemFn)> = Vec::new();
    for item in &file.items {
        match item {
            syn::Item::Fn(item_fn) => {
                raw_functions.push((item_fn.sig.ident.to_string(), item_fn));
            }
            other => errors.push(FrontendError {
                function: None,
                site: "top-level item".to_owned(),
                message: format!(
                    "unsupported top-level item {} (expected only pure `fn` definitions)",
                    describe_item(other)
                ),
            }),
        }
    }
    if raw_functions.is_empty() {
        errors.push(FrontendError {
            function: None,
            site: "source".to_owned(),
            message: "source contains no pure `fn` definitions".to_owned(),
        });
    }
    let mut names: BTreeSet<String> = BTreeSet::new();
    for (name, _) in &raw_functions {
        if let Err(message) = validate_lower_identifier(name) {
            errors.push(FrontendError {
                function: Some(name.clone()),
                site: "function name".to_owned(),
                message,
            });
        }
        if is_builtin_name(name) {
            errors.push(FrontendError {
                function: Some(name.clone()),
                site: "function name".to_owned(),
                message: format!("function name `{name}` collides with a whitelisted primitive"),
            });
        }
        if manifest.buffers_by_name.contains_key(name)
            || manifest.scalars_by_name.contains_key(name)
        {
            errors.push(FrontendError {
                function: Some(name.clone()),
                site: "function name".to_owned(),
                message: format!(
                    "function name `{name}` collides with a manifest buffer or scalar name"
                ),
            });
        }
        if !names.insert(name.clone()) {
            errors.push(FrontendError {
                function: Some(name.clone()),
                site: "function name".to_owned(),
                message: format!("duplicate function name `{name}`"),
            });
        }
    }
    let mut functions = BTreeMap::new();
    let mut items = BTreeMap::new();
    let mut seen = BTreeSet::new();
    for (name, item_fn) in &raw_functions {
        if !seen.insert(name.clone()) {
            continue;
        }
        let function_site = |message: &str| FrontendError {
            function: Some(name.clone()),
            site: "function".to_owned(),
            message: message.to_owned(),
        };
        if !item_fn.attrs.is_empty() {
            errors.push(function_site("attributes on functions are unsupported"));
        }
        if !matches!(item_fn.vis, syn::Visibility::Inherited) {
            errors.push(function_site(
                "visibility modifiers are unsupported (expected an unqualified `fn`)",
            ));
        }
        if let Err(err) = item_fn.modifiers.require_empty() {
            errors.push(function_site(&format!(
                "unsupported function modifier: {err}"
            )));
        }
        if item_fn.sig.constness.is_some() {
            errors.push(function_site("`const fn` is unsupported"));
        }
        if item_fn.sig.asyncness.is_some() {
            errors.push(function_site("`async fn` is unsupported"));
        }
        if item_fn.sig.abi.is_some() {
            errors.push(function_site(
                "extern/ABI function qualifiers are unsupported",
            ));
        }
        if !matches!(item_fn.sig.safety, syn::Safety::Default) {
            errors.push(function_site(
                "`unsafe`/`safe` function qualifiers are unsupported",
            ));
        }
        if item_fn.sig.variadic.is_some() {
            errors.push(function_site("variadic functions are unsupported"));
        }
        if !item_fn.sig.generics.params.is_empty() || item_fn.sig.generics.where_clause.is_some() {
            errors.push(function_site(
                "generic parameters and where clauses are unsupported",
            ));
        }
        let return_sort = match &item_fn.sig.output {
            syn::ReturnType::Default => {
                errors.push(function_site(
                    "function must declare a return type (`Matrix`, `bool`, `i64`, or `f64`)",
                ));
                ValueSort::Int
            }
            syn::ReturnType::Type(_, ty) => parse_type(
                ty,
                false,
                "`Matrix`, `bool`, `i64`, or `f64`",
                name,
                "return type",
                errors,
            )
            .unwrap_or(ValueSort::Int),
        };
        let mut params = Vec::new();
        let mut param_names = BTreeSet::new();
        for (index, argument) in item_fn.sig.inputs.iter().enumerate() {
            let label = format!("parameter {}", index + 1);
            match argument {
                syn::FnArg::Receiver(_) => errors.push(FrontendError {
                    function: Some(name.clone()),
                    site: label,
                    message: "receiver/`self` parameters are unsupported".to_owned(),
                }),
                syn::FnArg::Typed(pat_type) => {
                    if !pat_type.attrs.is_empty() {
                        errors.push(FrontendError {
                            function: Some(name.clone()),
                            site: label.clone(),
                            message: "attributes on parameters are unsupported".to_owned(),
                        });
                    }
                    let sort = parse_type(
                        &pat_type.ty,
                        true,
                        "`Matrix`, `&Matrix`, `&[f64]`, `bool`, `i64`, or `f64`",
                        name,
                        &label,
                        errors,
                    );
                    if let Some(binding) = parse_binding_pat(&pat_type.pat, name, &label, errors) {
                        if let Err(message) = validate_lower_identifier(&binding.name) {
                            errors.push(FrontendError {
                                function: Some(name.clone()),
                                site: label.clone(),
                                message,
                            });
                        }
                        if is_builtin_name(&binding.name) {
                            errors.push(FrontendError {
                                function: Some(name.clone()),
                                site: label.clone(),
                                message: format!(
                                    "binding `{}` shadows a whitelisted primitive name",
                                    binding.name
                                ),
                            });
                        }
                        if names.contains(&binding.name) {
                            errors.push(FrontendError {
                                function: Some(name.clone()),
                                site: label.clone(),
                                message: format!(
                                    "binding `{}` shadows function `{}`",
                                    binding.name, binding.name
                                ),
                            });
                        }
                        if !param_names.insert(binding.name.clone()) {
                            errors.push(FrontendError {
                                function: Some(name.clone()),
                                site: label.clone(),
                                message: format!(
                                    "duplicate binding `{}` in parameter list (shadowing is forbidden)",
                                    binding.name
                                ),
                            });
                        }
                        if let Some(sort) = sort {
                            params.push(ParamInfo {
                                name: binding.name,
                                sort,
                            });
                        }
                    }
                }
            }
        }
        functions.insert(
            name.clone(),
            FunctionInfo {
                params,
                return_sort,
            },
        );
        items.insert(name.clone(), *item_fn);
    }
    // Only an output binding supplies a target shape for a Matrix result.
    // Constraints have no output coordinates and must yield a single boolean.
    let mut output_functions = BTreeSet::new();
    for (_, function) in &manifest.outputs {
        output_functions.insert(function.clone());
    }
    for constraint in &manifest.constraints {
        match functions.get(constraint) {
            Some(info) => {
                if info.return_sort != ValueSort::Bool {
                    errors.push(FrontendError {
                        function: None,
                        site: format!("manifest constraint `{constraint}`"),
                        message: format!(
                            "constraint function `{constraint}` must return `bool`, found {}",
                            info.return_sort.name()
                        ),
                    });
                }
            }
            None => errors.push(FrontendError {
                function: None,
                site: format!("manifest constraint `{constraint}`"),
                message: format!("unknown function `{constraint}`"),
            }),
        }
    }
    for (target, function) in &manifest.outputs {
        if !functions.contains_key(function) {
            let target_name = manifest
                .buffer_names
                .get(*target as usize)
                .map(String::as_str)
                .unwrap_or("");
            errors.push(FrontendError {
                function: None,
                site: format!("manifest output `{target_name}`"),
                message: format!("unknown function `{function}`"),
            });
        }
    }
    for (name, info) in &functions {
        if info.return_sort == ValueSort::Matrix && !output_functions.contains(name) {
            errors.push(FrontendError {
                function: Some(name.clone()),
                site: "function".to_owned(),
                message:
                    "Matrix-returning function must be bound to an output target in the manifest"
                        .to_owned(),
            });
        }
    }
    (functions, items)
}

// A buffer parameter names a declaration; it is not itself an Expr value.
// param_sort controls how the handle can be passed or indexed, whereas
// element_sort describes the decoded result of one Read.
#[derive(Clone)]
struct BufferBinding {
    id: u32,
    access: Access,
    element_sort: ValueSort,
    param_sort: ValueSort,
    shape: Vec<ExtentIr>,
}

#[derive(Clone)]
enum GlobalBinding {
    Scalar { id: u32, sort: ValueSort },
    Buffer(BufferBinding),
}

struct Frame {
    name: Option<String>,
    sort: ValueSort,
    // Optional structural shape alias, independent of the scalar's value.
    // Not every integer expression can stand for a declared output extent.
    extent: Option<ExtentIr>,
}

#[derive(Default)]
struct Env {
    // Only frames contribute to de Bruijn depth: Local(0) means the innermost
    // binder, not the first declaration. Coord refers to an output axis and
    // globals to manifest IDs; neither shifts when entering a Let or reduction.
    frames: Vec<Frame>,
    coord_scopes: Vec<BTreeMap<String, u32>>,
    globals: BTreeMap<String, GlobalBinding>,
}

impl Env {
    fn push_frame(&mut self, name: Option<String>, sort: ValueSort, extent: Option<ExtentIr>) {
        self.frames.push(Frame { name, sort, extent });
    }

    // Generated Lets occupy slots even where the source has no names for
    // them. Their sorts are never looked up: Env::local counts past unnamed frames
    // but cannot match one. See tuple columns and later helper arguments.
    fn push_dummy(&mut self, count: usize) {
        for _ in 0..count {
            self.push_frame(None, ValueSort::Int, None);
        }
    }

    fn truncate_frames(&mut self, len: usize) {
        self.frames.truncate(len);
    }

    fn push_coord_scope(&mut self, entries: &[(String, u32)]) {
        let mut scope = BTreeMap::new();
        for (name, axis) in entries {
            scope.insert(name.clone(), *axis);
        }
        self.coord_scopes.push(scope);
    }

    // We append binders; expr_sort and eval_expr prepend them to their locals
    // sequences. Reverse enumeration turns stack distance into the model index.
    fn local(&self, name: &str) -> Option<(u32, ValueSort, Option<ExtentIr>)> {
        for (rev_index, frame) in self.frames.iter().rev().enumerate() {
            if frame.name.as_deref() == Some(name) {
                return Some((
                    u32::try_from(rev_index).ok()?,
                    frame.sort,
                    frame.extent.clone(),
                ));
            }
        }
        None
    }

    fn coord(&self, name: &str) -> Option<u32> {
        for scope in self.coord_scopes.iter().rev() {
            if let Some(axis) = scope.get(name) {
                return Some(*axis);
            }
        }
        None
    }

    fn is_visible(&self, name: &str) -> bool {
        self.frames
            .iter()
            .any(|frame| frame.name.as_deref() == Some(name))
            || self
                .coord_scopes
                .iter()
                .any(|scope| scope.contains_key(name))
            || self.globals.contains_key(name)
    }
}

enum ResolvedValue {
    Local { depth: u32, sort: ValueSort },
    Coord { axis: u32 },
    Scalar { id: u32, sort: ValueSort },
    Buffer(BufferBinding),
}

struct CallbackContract<'a> {
    label: &'a str,
    expected_sorts: &'a [ValueSort],
    coord: bool,
    expected_body: Option<ValueSort>,
}

struct Translator<'a> {
    manifest: &'a PreparedManifest,
    functions: &'a BTreeMap<String, FunctionInfo>,
    items: &'a BTreeMap<String, &'a syn::ItemFn>,
    nodes: Vec<Expr>,
    errors: Vec<FrontendError>,
    // The stack detects cycles on this expansion path. The set remembers all
    // visits for the unused-function check, not for memoizing helper bodies.
    active_calls: Vec<String>,
    reached: BTreeSet<String>,
}

impl<'a> Translator<'a> {
    // Operands come only from earlier pushes into this same table. Check
    // the index before appending so a full table can never wrap to node 0.
    fn push(&mut self, expr: Expr) -> Option<ValueId> {
        let Ok(node) = u32::try_from(self.nodes.len()) else {
            self.error(
                None,
                "math nodes",
                "expression exceeds the u32 node ID capacity",
            );
            return None;
        };
        self.nodes.push(expr);
        Some(ValueId { node, output: 0 })
    }

    fn emit(&mut self, sort: ValueSort, expr: Expr) -> Option<(ValueSort, ValueId)> {
        Some((sort, self.push(expr)?))
    }

    // Wrap from the inside out. Each initializer is evaluated strictly,
    // under all earlier bindings, even if the body never uses its value.
    fn bind(&mut self, values: &[ValueId], mut body: ValueId) -> Option<ValueId> {
        for &value in values.iter().rev() {
            body = self.push(Expr::Let { value, body })?;
        }
        Some(body)
    }

    fn error(&mut self, function: Option<&str>, site: &str, message: impl Into<String>) {
        self.errors.push(FrontendError {
            function: function.map(str::to_owned),
            site: site.to_owned(),
            message: message.into(),
        });
    }

    fn reject_attrs(
        &mut self,
        attrs: &[syn::Attribute],
        function: &str,
        site: &str,
        construct: &str,
    ) {
        if !attrs.is_empty() {
            self.error(
                Some(function),
                site,
                format!(
                    "attributes on {construct} are unsupported (found {} attribute(s))",
                    attrs.len()
                ),
            );
        }
    }

    // A callback's parameters are checked together before entering its body.
    // env catches shadowing of an outer name; extra catches repeats like |i, i|.
    fn check_binding_name(
        &mut self,
        name: &str,
        env: &Env,
        extra: &BTreeSet<String>,
        function: &str,
        site: &str,
    ) -> bool {
        let mut ok = true;
        if let Err(message) = validate_lower_identifier(name) {
            self.error(Some(function), site, message);
            ok = false;
        }
        if is_builtin_name(name) {
            self.error(
                Some(function),
                site,
                format!("binding `{name}` shadows a whitelisted primitive name"),
            );
            ok = false;
        }
        if self.functions.contains_key(name) {
            self.error(
                Some(function),
                site,
                format!("binding `{name}` shadows function `{name}`"),
            );
            ok = false;
        }
        if env.is_visible(name) {
            self.error(
                Some(function),
                site,
                format!("binding `{name}` shadows a visible binding (shadowing is forbidden)"),
            );
            ok = false;
        }
        if extra.contains(name) {
            self.error(
                Some(function),
                site,
                format!("duplicate binding `{name}` in the same scope (shadowing is forbidden)"),
            );
            ok = false;
        }
        ok
    }

    fn resolve_single_path(
        &mut self,
        expr_path: &syn::ExprPath,
        env: &Env,
        function: &str,
        site: &str,
    ) -> Option<ResolvedValue> {
        if expr_path.qself.is_some() {
            self.error(
                Some(function),
                site,
                "qualified path expressions are unsupported (expected a single bound variable)",
            );
            return None;
        }
        let Some(name) = single_path_ident(&expr_path.path) else {
            self.error(
                Some(function),
                site,
                format!(
                    "unsupported path expression `{}` (expected a single bound variable; calls use direct function names)",
                    path_text(&expr_path.path)
                ),
            );
            return None;
        };
        if let Err(message) = validate_lower_identifier(&name) {
            self.error(Some(function), site, message);
            return None;
        }
        if let Some((depth, sort, _)) = env.local(&name) {
            return Some(ResolvedValue::Local { depth, sort });
        }
        if let Some(axis) = env.coord(&name) {
            return Some(ResolvedValue::Coord { axis });
        }
        if let Some(global) = env.globals.get(&name) {
            return Some(match global {
                GlobalBinding::Scalar { id, sort } => ResolvedValue::Scalar {
                    id: *id,
                    sort: *sort,
                },
                GlobalBinding::Buffer(binding) => ResolvedValue::Buffer(binding.clone()),
            });
        }
        if is_builtin_name(&name) || self.functions.contains_key(&name) {
            self.error(
                Some(function),
                site,
                format!(
                    "`{name}` is a function/builtin name, not a bound value; functions cannot be used as values"
                ),
            );
        } else {
            self.error(
                Some(function),
                site,
                format!(
                    "unbound identifier `{name}` (expected a parameter, closure parameter, or earlier immutable local binding)"
                ),
            );
        }
        None
    }

    // No contextual promotion: 1 is an integer even where a real is expected.
    // For 0.1 we freeze the exact parsed binary64, 3602879701896397 * 2^-55,
    // not 1/10 or an outward bound. Only the literal goes through binary64.
    fn translate_literal(
        &mut self,
        lit: &syn::Lit,
        function: &str,
        site: &str,
    ) -> Option<(ValueSort, ValueId)> {
        match lit {
            syn::Lit::Bool(value) => self.emit(
                ValueSort::Bool,
                Expr::BoolLit {
                    bool_val: value.value,
                },
            ),
            syn::Lit::Int(int) => {
                let suffix = int.suffix();
                if suffix.is_empty() || suffix == "i64" {
                    match int.base10_parse::<i64>() {
                        Ok(value) => self.emit(ValueSort::Int, Expr::IntLit { int_val: value }),
                        Err(_) => {
                            self.error(
                                Some(function),
                                site,
                                "integer literal is outside the supported `i64` range",
                            );
                            None
                        }
                    }
                } else if suffix == "f64" && is_decimal_int_token(int) {
                    // syn can present 1f64 as an integer token. Check its radix
                    // before using normalized base-ten digits, which erase that detail.
                    match int.base10_digits().parse::<f64>() {
                        Ok(value) if value.is_finite() => match f64_to_dy_exact(value) {
                            Some(real_val) => {
                                self.emit(ValueSort::Real, Expr::RealLit { real_val })
                            }
                            None => {
                                self.error(
                                    Some(function),
                                    site,
                                    "float literal must convert to a finite dyadic",
                                );
                                None
                            }
                        },
                        _ => {
                            self.error(Some(function), site, "float literal must be finite");
                            None
                        }
                    }
                } else if suffix == "f64" {
                    self.error(
                        Some(function),
                        site,
                        "nondecimal integer literal cannot use the `f64` suffix",
                    );
                    None
                } else {
                    self.error(
                        Some(function),
                        site,
                        format!(
                            "unsupported integer literal suffix `{suffix}` (expected no suffix, `i64`, or `f64` on a decimal literal)"
                        ),
                    );
                    None
                }
            }
            syn::Lit::Float(float) => {
                let suffix = float.suffix();
                if !suffix.is_empty() && suffix != "f64" {
                    self.error(
                        Some(function),
                        site,
                        format!(
                            "unsupported float literal suffix `{suffix}` (expected no suffix or `f64`)"
                        ),
                    );
                    return None;
                }
                match float.base10_parse::<f64>() {
                    Ok(value) if value.is_finite() => match f64_to_dy_exact(value) {
                        Some(real_val) => self.emit(ValueSort::Real, Expr::RealLit { real_val }),
                        None => {
                            self.error(
                                Some(function),
                                site,
                                "float literal must convert to a finite dyadic",
                            );
                            None
                        }
                    },
                    _ => {
                        self.error(Some(function), site, "float literal must be finite");
                        None
                    }
                }
            }
            other => {
                self.error(
                    Some(function),
                    site,
                    format!(
                        "unsupported literal {} (expected a boolean, integer, or float literal)",
                        describe_lit(other)
                    ),
                );
                None
            }
        }
    }

    // This is the scalar subset, not a generic traversal of Rust children.
    // Constructs such as tuples and closures acquire meaning only when the
    // enclosing primitive consumes them directly (translate_index, translate_callback).
    fn translate_scalar_expr(
        &mut self,
        expr: &syn::Expr,
        env: &mut Env,
        function: &str,
        site: &str,
    ) -> Option<(ValueSort, ValueId)> {
        match expr {
            syn::Expr::Lit(expr_lit) => {
                self.reject_attrs(&expr_lit.attrs, function, site, "literal");
                self.translate_literal(&expr_lit.lit, function, site)
            }
            syn::Expr::Path(expr_path) => {
                self.reject_attrs(&expr_path.attrs, function, site, "path expression");
                match self.resolve_single_path(expr_path, env, function, site)? {
                    ResolvedValue::Local { depth, sort } => self.emit(sort, Expr::Local { depth }),
                    ResolvedValue::Coord { axis } => {
                        self.emit(ValueSort::Int, Expr::Coord { axis })
                    }
                    ResolvedValue::Scalar { id, sort } => self.emit(sort, Expr::Scalar { id }),
                    ResolvedValue::Buffer(_) => {
                        self.error(
                            Some(function),
                            site,
                            "buffer value is not a scalar; index it to read an element",
                        );
                        None
                    }
                }
            }
            syn::Expr::Paren(expr_paren) => {
                self.reject_attrs(
                    &expr_paren.attrs,
                    function,
                    site,
                    "parenthesized expression",
                );
                self.translate_scalar_expr(&expr_paren.expr, env, function, site)
            }
            syn::Expr::Group(expr_group) => {
                self.reject_attrs(&expr_group.attrs, function, site, "grouped expression");
                self.translate_scalar_expr(&expr_group.expr, env, function, site)
            }
            syn::Expr::Block(expr_block) => {
                self.reject_attrs(&expr_block.attrs, function, site, "block expression");
                if expr_block.label.is_some() {
                    self.error(Some(function), site, "labeled blocks are unsupported");
                }
                self.translate_scalar_block(&expr_block.block, env, function, site)
            }
            syn::Expr::If(expr_if) => self.translate_if(expr_if, env, function, site),
            syn::Expr::Binary(expr_binary) => {
                self.translate_binary(expr_binary, env, function, site)
            }
            syn::Expr::Unary(expr_unary) => self.translate_unary(expr_unary, env, function, site),
            syn::Expr::Index(expr_index) => self.translate_index(expr_index, env, function, site),
            syn::Expr::MethodCall(expr_method) => {
                self.translate_method_call(expr_method, env, function, site)
            }
            syn::Expr::Call(expr_call) => self.translate_call(expr_call, env, function, site),
            syn::Expr::Closure(_) => {
                self.error(
                    Some(function),
                    site,
                    "closure expressions are only allowed as callbacks to `Matrix::from_fn`, `sum`, `fold`, or `scan`",
                );
                None
            }
            syn::Expr::Range(_) => {
                self.error(
                    Some(function),
                    site,
                    "range expressions are only allowed as the range argument of `sum`, `fold`, or `scan`",
                );
                None
            }
            syn::Expr::Array(_) => {
                self.error(
                    Some(function),
                    site,
                    "array literals are only allowed as the `[rows, cols]` dimension argument of `Matrix::from_fn`",
                );
                None
            }
            syn::Expr::Tuple(_) => {
                self.error(
                    Some(function),
                    site,
                    "tuple expressions are only allowed as a matrix index `a[(i, j)]`",
                );
                None
            }
            syn::Expr::Cast(_) => {
                self.error(
                    Some(function),
                    site,
                    "`as` casts are unsupported; use an explicit whitelisted `cast_*`, `quantize_*`, or `from_bits_*` call",
                );
                None
            }
            other => {
                self.error(
                    Some(function),
                    site,
                    format!("unsupported expression: {}", describe_expr(other)),
                );
                None
            }
        }
    }

    fn translate_unary(
        &mut self,
        expr_unary: &syn::ExprUnary,
        env: &mut Env,
        function: &str,
        site: &str,
    ) -> Option<(ValueSort, ValueId)> {
        self.reject_attrs(&expr_unary.attrs, function, site, "unary expression");
        let inner = self.translate_scalar_expr(&expr_unary.expr, env, function, site);
        match &expr_unary.op {
            syn::UnOp::Neg(_) => match inner {
                Some((sort @ (ValueSort::Int | ValueSort::Real), arg)) => self.emit(
                    sort,
                    Expr::Unary {
                        unary_op: UnaryOp::Neg,
                        arg,
                    },
                ),
                Some((sort, _)) => {
                    self.error(
                        Some(function),
                        site,
                        format!(
                            "unary operator `-` requires an integer or real operand, found {}",
                            sort.name()
                        ),
                    );
                    None
                }
                None => None,
            },
            syn::UnOp::Not(_) => match inner {
                Some((ValueSort::Bool, arg)) => self.emit(
                    ValueSort::Bool,
                    Expr::Unary {
                        unary_op: UnaryOp::Not,
                        arg,
                    },
                ),
                Some((sort, _)) => {
                    self.error(
                        Some(function),
                        site,
                        format!(
                            "unary operator `!` requires a boolean operand, found {}",
                            sort.name()
                        ),
                    );
                    None
                }
                None => None,
            },
            syn::UnOp::Deref(_) => {
                self.error(
                    Some(function),
                    site,
                    "dereference operator `*` is unsupported in pure value expressions",
                );
                None
            }
            _ => {
                self.error(Some(function), site, "unsupported unary operator");
                None
            }
        }
    }

    fn translate_binary(
        &mut self,
        expr_binary: &syn::ExprBinary,
        env: &mut Env,
        function: &str,
        site: &str,
    ) -> Option<(ValueSort, ValueId)> {
        self.reject_attrs(&expr_binary.attrs, function, site, "binary expression");
        // Translate and type-check both operands even for && and ||. Keep
        // their order: eval_expr can skip the right operand when the left
        // decides the result, which matters if the right side is undefined.
        let left = self.translate_scalar_expr(&expr_binary.left, env, function, site);
        let right = self.translate_scalar_expr(&expr_binary.right, env, function, site);
        let op_name = bin_op_text(&expr_binary.op);
        let (op, result_sort) = match &expr_binary.op {
            syn::BinOp::Add(_) => (BinaryOp::Add, None),
            syn::BinOp::Sub(_) => (BinaryOp::Sub, None),
            syn::BinOp::Mul(_) => (BinaryOp::Mul, None),
            syn::BinOp::Div(_) => (BinaryOp::Div, Some("real_division")),
            syn::BinOp::Rem(_) => {
                self.error(
                    Some(function),
                    site,
                    "binary operator `%` is unsupported; use `floor_mod(a, b)` on integers",
                );
                return None;
            }
            syn::BinOp::Eq(_) => (BinaryOp::Eq, Some("comparison")),
            syn::BinOp::Ne(_) => (BinaryOp::Ne, Some("comparison")),
            syn::BinOp::Lt(_) => (BinaryOp::Lt, Some("ordering")),
            syn::BinOp::Le(_) => (BinaryOp::Le, Some("ordering")),
            syn::BinOp::Gt(_) => (BinaryOp::Gt, Some("ordering")),
            syn::BinOp::Ge(_) => (BinaryOp::Ge, Some("ordering")),
            syn::BinOp::And(_) => (BinaryOp::And, Some("logical")),
            syn::BinOp::Or(_) => (BinaryOp::Or, Some("logical")),
            other => {
                self.error(
                    Some(function),
                    site,
                    format!(
                        "binary operator `{}` is unsupported (only pure arithmetic, comparisons, and `&&`/`||` are allowed)",
                        bin_op_text(other)
                    ),
                );
                return None;
            }
        };
        let (Some((left_sort, left_expr)), Some((right_sort, right_expr))) = (left, right) else {
            return None;
        };
        let (sort, allowed) = match &expr_binary.op {
            syn::BinOp::Add(_) | syn::BinOp::Sub(_) | syn::BinOp::Mul(_) => {
                if left_sort == ValueSort::Int && right_sort == ValueSort::Int {
                    (ValueSort::Int, true)
                } else if left_sort == ValueSort::Real && right_sort == ValueSort::Real {
                    (ValueSort::Real, true)
                } else {
                    (ValueSort::Int, false)
                }
            }
            syn::BinOp::Div(_) => {
                if left_sort == ValueSort::Real && right_sort == ValueSort::Real {
                    (ValueSort::Real, true)
                } else if left_sort == ValueSort::Int && right_sort == ValueSort::Int {
                    // Rust gives -3 / 2 = -1 and -3 % 2 = -1. The model's
                    // floor_div and floor_mod give -2 and 1 respectively.
                    self.error(
                        Some(function),
                        site,
                        "integer `/` is ambiguous with mathematical floor division; use `floor_div(a, b)` or convert with `to_real`",
                    );
                    return None;
                } else {
                    (ValueSort::Real, false)
                }
            }
            syn::BinOp::Eq(_) | syn::BinOp::Ne(_) => (
                ValueSort::Bool,
                left_sort == right_sort && !left_sort.is_buffer(),
            ),
            syn::BinOp::Lt(_) | syn::BinOp::Le(_) | syn::BinOp::Gt(_) | syn::BinOp::Ge(_) => (
                ValueSort::Bool,
                left_sort == right_sort && matches!(left_sort, ValueSort::Int | ValueSort::Real),
            ),
            syn::BinOp::And(_) | syn::BinOp::Or(_) => (
                ValueSort::Bool,
                left_sort == ValueSort::Bool && right_sort == ValueSort::Bool,
            ),
            _ => return None,
        };
        if !allowed {
            let kind = result_sort.unwrap_or("binary");
            self.error(
                Some(function),
                site,
                format!(
                    "{kind} operator `{op_name}` does not accept {} and {} operands",
                    left_sort.name(),
                    right_sort.name()
                ),
            );
            return None;
        }
        self.emit(
            sort,
            Expr::Binary {
                binary_op: op,
                lhs: left_expr,
                rhs: right_expr,
            },
        )
    }

    fn translate_if(
        &mut self,
        expr_if: &syn::ExprIf,
        env: &mut Env,
        function: &str,
        site: &str,
    ) -> Option<(ValueSort, ValueId)> {
        self.reject_attrs(&expr_if.attrs, function, site, "`if` expression");
        let cond = if matches!(expr_if.cond.as_ref(), syn::Expr::Let(_)) {
            self.error(
                Some(function),
                site,
                "`if let` pattern conditions are unsupported",
            );
            None
        } else {
            match self.translate_scalar_expr(&expr_if.cond, env, function, site) {
                Some((ValueSort::Bool, expr)) => Some(expr),
                Some((sort, _)) => {
                    self.error(
                        Some(function),
                        site,
                        format!(
                            "`if` condition expects boolean (`bool`), found {}",
                            sort.name()
                        ),
                    );
                    None
                }
                None => None,
            }
        };
        // Both branches must supply the same sort, but only the selected
        // expression must yield a value on this input. An explicit If can
        // guard a division by zero; matching branch types alone cannot.
        let then_result = self.translate_scalar_block(&expr_if.then_branch, env, function, site);
        let else_result = match &expr_if.else_branch {
            None => {
                self.error(
                    Some(function),
                    site,
                    "`if` expression must have an `else` branch so both values are total",
                );
                None
            }
            Some((_, else_expr)) => match else_expr.as_ref() {
                syn::Expr::If(_) | syn::Expr::Block(_) => {
                    self.translate_scalar_expr(else_expr, env, function, site)
                }
                other => {
                    self.error(
                        Some(function),
                        site,
                        format!(
                            "`else` branch must be a block or `else if`, found {}",
                            describe_expr(other)
                        ),
                    );
                    None
                }
            },
        };
        let cond = cond?;
        let (then_sort, then_expr) = then_result?;
        let (else_sort, else_expr) = else_result?;
        if then_sort != else_sort {
            self.error(
                Some(function),
                site,
                format!(
                    "`if` branches must have the same sort, found {} and {}",
                    then_sort.name(),
                    else_sort.name()
                ),
            );
            return None;
        }
        self.emit(
            then_sort,
            Expr::If {
                cond,
                then_expr,
                else_expr,
            },
        )
    }

    fn resolve_buffer_receiver(
        &mut self,
        expr: &syn::Expr,
        env: &Env,
        function: &str,
        site: &str,
        context: &str,
    ) -> Option<BufferBinding> {
        match expr {
            syn::Expr::Path(path) => {
                self.reject_attrs(&path.attrs, function, site, context);
                match self.resolve_single_path(path, env, function, site)? {
                    ResolvedValue::Buffer(binding) => Some(binding),
                    ResolvedValue::Local { sort, .. } | ResolvedValue::Scalar { sort, .. } => {
                        self.error(
                            Some(function),
                            site,
                            format!(
                                "{context} requires a buffer parameter, found {}",
                                sort.name()
                            ),
                        );
                        None
                    }
                    ResolvedValue::Coord { .. } => {
                        self.error(
                            Some(function),
                            site,
                            format!("{context} requires a buffer parameter, found integer (`i64`)"),
                        );
                        None
                    }
                }
            }
            syn::Expr::Paren(paren) => {
                self.reject_attrs(&paren.attrs, function, site, context);
                self.resolve_buffer_receiver(&paren.expr, env, function, site, context)
            }
            syn::Expr::Group(group) => {
                self.reject_attrs(&group.attrs, function, site, context);
                self.resolve_buffer_receiver(&group.expr, env, function, site, context)
            }
            other => {
                self.error(
                    Some(function),
                    site,
                    format!(
                        "{context} requires a buffer parameter, found {}",
                        describe_expr(other)
                    ),
                );
                None
            }
        }
    }

    // Read always addresses the original input tensor, including for InOut.
    // A single integer is already a flat logical index. A pair carries two
    // independent bounds, so it must go through matrix_index before the Read.
    fn translate_index(
        &mut self,
        expr_index: &syn::ExprIndex,
        env: &mut Env,
        function: &str,
        site: &str,
    ) -> Option<(ValueSort, ValueId)> {
        self.reject_attrs(&expr_index.attrs, function, site, "index expression");
        let binding =
            self.resolve_buffer_receiver(&expr_index.expr, env, function, site, "indexing")?;
        if !matches!(binding.access, Access::In | Access::InOut) {
            let name = self
                .manifest
                .buffer_names
                .get(binding.id as usize)
                .map(String::as_str)
                .unwrap_or("");
            self.error(
                Some(function),
                site,
                format!("buffer `{name}` is write-only and cannot be read"),
            );
        }
        let index_expr = strip_parens(&expr_index.index);
        // Rust slice indices are usize; a typed i64 expression cannot be coerced to one.
        if binding.param_sort == ValueSort::SliceRef
            && !matches!(
                index_expr,
                syn::Expr::Lit(syn::ExprLit { lit: syn::Lit::Int(int), .. }) if int.suffix().is_empty()
            )
        {
            self.error(
                Some(function),
                site,
                "slice indexing requires an unsuffixed integer literal",
            );
            return None;
        }
        let mut index_part = |element: &syn::Expr, env: &mut Env| {
            let (sort, expr) = self.translate_scalar_expr(element, env, function, site)?;
            if sort == ValueSort::Int {
                Some(expr)
            } else {
                self.error(
                    Some(function),
                    site,
                    format!(
                        "matrix index expects an integer index scalar, found {}",
                        sort.name()
                    ),
                );
                None
            }
        };
        let flat = if let syn::Expr::Tuple(tuple) = index_expr {
            let mut parts = tuple.elems.iter();
            let row = parts.next().and_then(|part| index_part(part, env));
            // The column is evaluated inside the row Let, shifting all enclosing locals.
            // For a[(k + 1, k)] in a sum, the first k is Local(0), the second
            // Local(1). Using zero twice would also select column k + 1.
            let base = env.frames.len();
            env.push_dummy(1);
            let col = parts.next().and_then(|part| index_part(part, env));
            env.truncate_frames(base);
            for extra in parts {
                let _ = index_part(extra, env);
            }
            self.reject_attrs(&tuple.attrs, function, site, "index tuple");
            let count = tuple.elems.len();
            if count != 2 {
                self.error(
                    Some(function),
                    site,
                    format!(
                        "matrix index tuple must contain exactly two index expressions, got {count}"
                    ),
                );
                return None;
            }
            self.matrix_index(binding.id, row?, col?)?
        } else {
            index_part(&expr_index.index, env)?
        };
        if !matches!(binding.access, Access::In | Access::InOut) {
            return None;
        }
        self.emit(
            binding.element_sort,
            Expr::Read {
                buf: binding.id,
                index: flat,
            },
        )
    }

    // A flat Read alone would alias (0, width) to (1, 0). Guard each axis
    // in the expression, not the input domain, and use -1 for an invalid tuple.
    fn matrix_index(&mut self, buf: u32, row: ValueId, col: ValueId) -> Option<ValueId> {
        // Share both locals between the bounds and offset only inside the
        // two generated Lets. The column initializer sees a different scope.
        let i = self.push(Expr::Local { depth: 1 })?;
        let j = self.push(Expr::Local { depth: 0 })?;
        let rows = self.push(Expr::Length { buf, axis: 0 })?;
        let cols = self.push(Expr::Length { buf, axis: 1 })?;
        let zero = self.push(Expr::IntLit { int_val: 0 })?;
        let mut binary = |binary_op, lhs, rhs| {
            self.push(Expr::Binary {
                binary_op,
                lhs,
                rhs,
            })
        };
        let mut in_bounds = |index, length| {
            let lower = binary(BinaryOp::Le, zero, index)?;
            let upper = binary(BinaryOp::Lt, index, length)?;
            binary(BinaryOp::And, lower, upper)
        };
        let row_ok = in_bounds(i, rows)?;
        let col_ok = in_bounds(j, cols)?;
        let cond = binary(BinaryOp::And, row_ok, col_ok)?;
        let offset = binary(BinaryOp::Mul, i, cols)?;
        let then_expr = binary(BinaryOp::Add, offset, j)?;
        let else_expr = self.push(Expr::IntLit { int_val: -1 })?;
        let index = self.push(Expr::If {
            cond,
            then_expr,
            else_expr,
        })?;
        self.bind(&[row, col], index)
    }

    // Length queries use the declared shape, not a tensor element. Even a
    // write-only matrix has extents; querying one does not grant read access.
    fn translate_method_call(
        &mut self,
        call: &syn::ExprMethodCall,
        env: &mut Env,
        function: &str,
        site: &str,
    ) -> Option<(ValueSort, ValueId)> {
        self.reject_attrs(&call.attrs, function, site, "method call");
        let method = call.method.to_string();
        if call.turbofish.is_some() {
            self.error(
                Some(function),
                site,
                format!("generic method call `.{method}()` is unsupported"),
            );
        }
        let known = matches!(method.as_str(), "rows" | "cols");
        if !known {
            self.error(
                Some(function),
                site,
                format!(
                    "method call `.{method}()` is not in the whitelist (only `.rows()` and `.cols()` are allowed)"
                ),
            );
        }
        if !call.args.is_empty() {
            self.error(
                Some(function),
                site,
                format!(
                    "method call `.{method}()` expects zero arguments, got {}",
                    call.args.len()
                ),
            );
            for argument in &call.args {
                let _ = self.translate_scalar_expr(argument, env, function, site);
            }
        }
        let binding =
            self.resolve_buffer_receiver(&call.receiver, env, function, site, "shape query");
        if !known {
            return None;
        }
        let binding = binding?;
        if !call.args.is_empty() || call.turbofish.is_some() {
            return None;
        }
        let axis = if method == "rows" { 0 } else { 1 };
        if binding.shape.len() != 2 {
            self.error(
                Some(function),
                site,
                format!("`.{method}()` requires a matrix with at least two axes"),
            );
            return None;
        }
        self.emit(
            ValueSort::Int,
            Expr::Length {
                buf: binding.id,
                axis,
            },
        )
    }

    // For shape matching, replace each query with its declared extent tree.
    // Two buffers can therefore agree on rows without sharing a buffer ID.
    // No algebraic simplification: rows + 0 differs from rows, and an integer
    // scalar bound to a dimension is not itself a shape alias.
    fn try_shape_extent(&self, expr: &syn::Expr, env: &Env) -> Option<ExtentIr> {
        match expr {
            syn::Expr::Paren(paren) if paren.attrs.is_empty() => {
                self.try_shape_extent(&paren.expr, env)
            }
            syn::Expr::Group(group) if group.attrs.is_empty() => {
                self.try_shape_extent(&group.expr, env)
            }
            syn::Expr::Lit(expr_lit) if expr_lit.attrs.is_empty() => match &expr_lit.lit {
                syn::Lit::Int(int) if int.suffix().is_empty() || int.suffix() == "i64" => {
                    let value = int.base10_parse::<i64>().ok()?;
                    Some(ExtentIr::Const(u64::try_from(value).ok()?))
                }
                _ => None,
            },
            syn::Expr::Path(path) => {
                if path.qself.is_some() || !path.attrs.is_empty() {
                    return None;
                }
                let name = single_path_ident(&path.path)?;
                let (_, _, extent) = env.local(&name)?;
                extent
            }
            syn::Expr::MethodCall(call) => {
                if call.turbofish.is_some() || !call.args.is_empty() || !call.attrs.is_empty() {
                    return None;
                }
                let method = call.method.to_string();
                let axis = match method.as_str() {
                    "rows" => 0,
                    "cols" => 1,
                    _ => return None,
                };
                let binding = match call.receiver.as_ref() {
                    syn::Expr::Path(path) => {
                        if path.qself.is_some() || !path.attrs.is_empty() {
                            return None;
                        }
                        let name = single_path_ident(&path.path)?;
                        match env.globals.get(&name) {
                            Some(GlobalBinding::Buffer(binding)) => binding.clone(),
                            _ => return None,
                        }
                    }
                    syn::Expr::Paren(paren) => {
                        let syn::Expr::Path(path) = paren.expr.as_ref() else {
                            return None;
                        };
                        if path.qself.is_some() || !path.attrs.is_empty() || !paren.attrs.is_empty()
                        {
                            return None;
                        }
                        let name = single_path_ident(&path.path)?;
                        match env.globals.get(&name) {
                            Some(GlobalBinding::Buffer(binding)) => binding.clone(),
                            _ => return None,
                        }
                    }
                    _ => return None,
                };
                if binding.shape.len() != 2 {
                    return None;
                }
                binding.shape.get(axis).cloned()
            }
            syn::Expr::Binary(binary) => match binary.op {
                syn::BinOp::Add(_) => {
                    if !binary.attrs.is_empty() {
                        return None;
                    }
                    let lhs = self.try_shape_extent(&binary.left, env)?;
                    let rhs = self.try_shape_extent(&binary.right, env)?;
                    Some(ExtentIr::Add(Box::new(lhs), Box::new(rhs)))
                }
                syn::BinOp::Mul(_) => {
                    if !binary.attrs.is_empty() {
                        return None;
                    }
                    let lhs = self.try_shape_extent(&binary.left, env)?;
                    let rhs = self.try_shape_extent(&binary.right, env)?;
                    Some(ExtentIr::Mul(Box::new(lhs), Box::new(rhs)))
                }
                _ => None,
            },
            _ => None,
        }
    }

    fn translate_local(
        &mut self,
        local: &syn::Local,
        env: &mut Env,
        function: &str,
        site: &str,
    ) -> Option<ValueId> {
        self.reject_attrs(&local.attrs, function, "local binding", "`let` binding");
        if let Err(err) = local.modifiers.require_empty() {
            self.error(
                Some(function),
                "local binding",
                format!("unsupported `let` modifier: {err}"),
            );
        }
        let binding = parse_binding_pat(&local.pat, function, "local binding", &mut self.errors);
        let (init_expr, init_sort, extent) = match &local.init {
            Some(init) => {
                if init.diverge.is_some() {
                    self.error(
                        Some(function),
                        "local binding",
                        "`let ... else` is unsupported",
                    );
                }
                // Both views see only earlier bindings. Failure to recognize a
                // shape is harmless here unless a Matrix tail later needs it.
                let extent = self.try_shape_extent(&init.expr, env);
                let translated = self.translate_scalar_expr(&init.expr, env, function, site);
                match translated {
                    Some((sort, expr)) => (Some(expr), Some(sort), extent),
                    None => (None, None, extent),
                }
            }
            None => {
                self.error(
                    Some(function),
                    "local binding",
                    "local binding must have an initializer",
                );
                (None, None, None)
            }
        };
        let mut chosen_sort = init_sort.unwrap_or(ValueSort::Int);
        if let Some(binding) = &binding {
            if let Some(annotation) = binding.annotation {
                if annotation == ValueSort::Matrix {
                    self.error(
                        Some(function),
                        "local binding",
                        format!(
                            "binding a Matrix value (`{}`) is unsupported; index or query buffer parameters directly",
                            binding.name
                        ),
                    );
                } else if let Some(actual) = init_sort {
                    if actual != annotation {
                        self.error(
                            Some(function),
                            "local binding",
                            format!(
                                "local binding `{}` expects {}, found {}",
                                binding.name,
                                annotation.name(),
                                actual.name()
                            ),
                        );
                    }
                    chosen_sort = annotation;
                } else {
                    chosen_sort = annotation;
                }
            }
            if init_sort == Some(ValueSort::Matrix) {
                self.error(
                    Some(function),
                    "local binding",
                    format!(
                        "binding a Matrix value (`{}`) is unsupported; index or query buffer parameters directly",
                        binding.name
                    ),
                );
            }
            let extra = BTreeSet::new();
            let _ = self.check_binding_name(&binding.name, env, &extra, function, "local binding");
            env.push_frame(Some(binding.name.clone()), chosen_sort, extent);
            init_expr
        } else {
            None
        }
    }

    fn translate_scalar_block(
        &mut self,
        block: &syn::Block,
        env: &mut Env,
        function: &str,
        site: &str,
    ) -> Option<(ValueSort, ValueId)> {
        let start_frames = env.frames.len();
        let start_errors = self.errors.len();
        let Some((tail, statements)) = block.stmts.split_last() else {
            self.error(
                Some(function),
                site,
                "block must end with a value expression; empty blocks are unsupported",
            );
            return None;
        };
        let mut let_values = Vec::new();
        for statement in statements {
            match statement {
                syn::Stmt::Local(local) => {
                    if let Some(value) = self.translate_local(local, env, function, site) {
                        let_values.push(value);
                    }
                }
                syn::Stmt::Expr(_, _) => self.error(
                    Some(function),
                    site,
                    "expression statements are unsupported; blocks may contain only immutable `let` bindings before the final value expression",
                ),
                syn::Stmt::Item(_) => {
                    self.error(Some(function), site, "item statements are unsupported");
                }
                syn::Stmt::Macro(_) => {
                    self.error(Some(function), site, "macro statements are unsupported");
                }
            }
        }
        let tail_result = match tail {
            syn::Stmt::Expr(expr, None) => self.translate_scalar_expr(expr, env, function, site),
            syn::Stmt::Expr(_, Some(_)) => {
                self.error(
                    Some(function),
                    site,
                    "block must end with a value expression, not a semicolon-terminated statement",
                );
                None
            }
            syn::Stmt::Local(_) => {
                self.error(
                    Some(function),
                    site,
                    "block must end with a value expression, not a `let` statement",
                );
                None
            }
            syn::Stmt::Item(_) => {
                self.error(Some(function), site, "item statements are unsupported");
                None
            }
            syn::Stmt::Macro(_) => {
                self.error(Some(function), site, "macro statements are unsupported");
                None
            }
        };
        env.truncate_frames(start_frames);
        if self.errors.len() > start_errors {
            return None;
        }
        let (sort, expr) = tail_result?;
        Some((sort, self.bind(&let_values, expr)?))
    }

    // Both endpoints live outside the callback. Check integer sorts here,
    // not whether lo <= hi on every input. In eval_expr reversed ranges are
    // invalid for both Reduce and Fold. Equal bounds return Fold's initial
    // value but leave Reduce without a first term, even for Sum.
    fn translate_range(
        &mut self,
        expr: &syn::Expr,
        env: &mut Env,
        function: &str,
        site: &str,
        primitive: &str,
    ) -> Option<(ValueId, ValueId)> {
        let syn::Expr::Range(range) = expr else {
            self.error(
                Some(function),
                site,
                format!(
                    "`{primitive}` first argument must be a half-open range `start..end`, found {}",
                    describe_expr(expr)
                ),
            );
            return None;
        };
        self.reject_attrs(&range.attrs, function, site, "range expression");
        if !matches!(range.limits, syn::RangeLimits::HalfOpen(_)) {
            self.error(
                Some(function),
                site,
                format!(
                    "`{primitive}` range must be half-open `start..end`; inclusive `..=` ranges are unsupported"
                ),
            );
        }
        let (Some(start), Some(end)) = (&range.start, &range.end) else {
            self.error(
                Some(function),
                site,
                format!(
                    "`{primitive}` range must specify both bounds as `start..end`; open ranges are unsupported"
                ),
            );
            if let Some(bound) = range.start.as_ref().or(range.end.as_ref()) {
                let _ = self.translate_scalar_expr(bound, env, function, site);
            }
            return None;
        };
        let lo = self.translate_scalar_expr(start, env, function, site);
        let hi = self.translate_scalar_expr(end, env, function, site);
        let lo = match lo {
            Some((ValueSort::Int, expr)) => Some(expr),
            Some((sort, _)) => {
                self.error(
                    Some(function),
                    site,
                    format!(
                        "`{primitive}` range bounds expect integer index scalars, found {}",
                        sort.name()
                    ),
                );
                None
            }
            None => None,
        };
        let hi = match hi {
            Some((ValueSort::Int, expr)) => Some(expr),
            Some((sort, _)) => {
                self.error(
                    Some(function),
                    site,
                    format!(
                        "`{primitive}` range bounds expect integer index scalars, found {}",
                        sort.name()
                    ),
                );
                None
            }
            None => None,
        };
        Some((lo?, hi?))
    }

    fn translate_callback(
        &mut self,
        expr: &syn::Expr,
        contract: CallbackContract<'_>,
        env: &mut Env,
        function: &str,
        site: &str,
    ) -> Option<(ValueSort, ValueId)> {
        let CallbackContract {
            label,
            expected_sorts,
            coord,
            expected_body,
        } = contract;
        let start_errors = self.errors.len();
        let start_frames = env.frames.len();
        let start_coords = env.coord_scopes.len();
        let syn::Expr::Closure(closure) = expr else {
            self.error(
                Some(function),
                site,
                format!(
                    "{label} callback must be a closure, found {}",
                    describe_expr(expr)
                ),
            );
            return None;
        };
        self.reject_attrs(&closure.attrs, function, site, "closure");
        if closure.lifetimes.is_some() {
            self.error(
                Some(function),
                site,
                "explicit closure lifetimes (`for<...>`) are unsupported",
            );
        }
        if let Err(err) = closure.modifiers.require_empty() {
            self.error(
                Some(function),
                site,
                format!("unsupported closure modifier: {err}"),
            );
        }
        if closure.constness.is_some() {
            self.error(Some(function), site, "`const` closures are unsupported");
        }
        if closure.asyncness.is_some() {
            self.error(Some(function), site, "`async` closures are unsupported");
        }
        if closure.capture.is_some() {
            self.error(Some(function), site, "`move` closures are unsupported");
        }
        if !matches!(closure.output, syn::ReturnType::Default) {
            self.error(
                Some(function),
                site,
                "closure return type annotations are unsupported",
            );
        }
        let actual_count = closure.inputs.len();
        if actual_count != expected_sorts.len() {
            self.error(
                Some(function),
                site,
                format!(
                    "{label} callback expects {} parameter(s), got {actual_count}",
                    expected_sorts.len()
                ),
            );
        }
        let mut seen = BTreeSet::new();
        let mut bindings: Vec<(String, ValueSort)> = Vec::new();
        for (index, input) in closure.inputs.iter().enumerate() {
            let parameter_site = format!("{label} callback parameter {}", index + 1);
            let expected = expected_sorts.get(index).copied().unwrap_or(ValueSort::Int);
            if let Some(binding) =
                parse_binding_pat(input, function, &parameter_site, &mut self.errors)
            {
                let bound_sort = match binding.annotation {
                    Some(annotation) => {
                        if annotation != expected {
                            self.error(
                                Some(function),
                                &parameter_site,
                                format!(
                                    "callback parameter expects {}, found {}",
                                    expected.name(),
                                    annotation.name()
                                ),
                            );
                        }
                        annotation
                    }
                    None => expected,
                };
                let _ =
                    self.check_binding_name(&binding.name, env, &seen, function, &parameter_site);
                seen.insert(binding.name.clone());
                bindings.push((binding.name, bound_sort));
            }
        }
        // A Matrix callback names axes 0 and 1; it introduces no local slots.
        // A sum pushes k. A fold pushes acc then k, so its step sees Local(0)
        // for k and Local(1) for acc, matching eval_fold_steps. A sum nested
        // in that step shifts them to 1 and 2 but leaves both axes unchanged.
        let mut coord_entries = Vec::new();
        if coord {
            let mut coord_count = 0;
            for (name, _) in &bindings {
                if coord_count < 2 && coord_count < expected_sorts.len() {
                    coord_entries.push((name.clone(), coord_count as u32));
                    coord_count += 1;
                }
            }
            env.push_coord_scope(&coord_entries);
            for (offset, (name, sort)) in bindings.iter().enumerate().skip(coord_entries.len()) {
                env.push_frame(Some(name.clone()), *sort, None);
                let _ = offset;
            }
        } else {
            for (name, sort) in &bindings {
                env.push_frame(Some(name.clone()), *sort, None);
            }
        }
        let body = self.translate_scalar_expr(&closure.body, env, function, site);
        env.truncate_frames(start_frames);
        env.coord_scopes.truncate(start_coords);
        if self.errors.len() > start_errors {
            return None;
        }
        let (sort, body_expr) = body?;
        if let Some(expected) = expected_body
            && sort != expected
        {
            self.error(
                Some(function),
                site,
                format!(
                    "{label} callback body expects {}, found {}",
                    expected.name(),
                    sort.name()
                ),
            );
            return None;
        }
        Some((sort, body_expr))
    }

    fn translate_sum(
        &mut self,
        call: &syn::ExprCall,
        env: &mut Env,
        function: &str,
        site: &str,
    ) -> Option<(ValueSort, ValueId)> {
        let start_errors = self.errors.len();
        let args: Vec<&syn::Expr> = call.args.iter().collect();
        if args.len() != 2 {
            self.error(
                Some(function),
                site,
                format!(
                    "`sum` expects 2 arguments (range, |k| body), got {}",
                    args.len()
                ),
            );
        }
        let range = args
            .first()
            .map(|arg| self.translate_range(arg, env, function, site, "sum"));
        let callback = args.get(1).map(|arg| {
            let result = self.translate_callback(
                arg,
                CallbackContract {
                    label: "`sum`",
                    expected_sorts: &[ValueSort::Int],
                    coord: false,
                    expected_body: None,
                },
                env,
                function,
                site,
            );
            match result {
                Some((ValueSort::Int, expr)) => Some((ValueSort::Int, expr)),
                Some((ValueSort::Real, expr)) => Some((ValueSort::Real, expr)),
                Some((sort, _)) => {
                    self.error(
                        Some(function),
                        site,
                        format!(
                            "`sum` callback body expects integer or real, found {}",
                            sort.name()
                        ),
                    );
                    None
                }
                None => None,
            }
        });
        for extra in args.iter().skip(2) {
            let _ = self.translate_scalar_expr(extra, env, function, site);
        }
        if self.errors.len() > start_errors {
            return None;
        }
        let ((lo, hi), (sort, body)) = (range??, callback??);
        self.emit(
            sort,
            Expr::Reduce {
                kind: ReduceKind::Sum,
                lo,
                hi,
                body,
            },
        )
    }

    // Both names denote the final scalar accumulator, not a sequence of
    // prefixes. The initial value fixes the sort each step must return so
    // the next step can consume it under the same callback contract.
    fn translate_fold_or_scan(
        &mut self,
        call: &syn::ExprCall,
        primitive: &str,
        env: &mut Env,
        function: &str,
        site: &str,
    ) -> Option<(ValueSort, ValueId)> {
        let start_errors = self.errors.len();
        let args: Vec<&syn::Expr> = call.args.iter().collect();
        if args.len() != 3 {
            self.error(
                Some(function),
                site,
                format!(
                    "`{primitive}` expects 3 arguments (range, initial value, |acc, k| body), got {}",
                    args.len()
                ),
            );
        }
        let range = args
            .first()
            .map(|arg| self.translate_range(arg, env, function, site, primitive));
        let init = args.get(1).map(|arg| {
            let result = self.translate_scalar_expr(arg, env, function, site);
            match result {
                Some((ValueSort::Int, expr)) => Some((ValueSort::Int, expr)),
                Some((ValueSort::Real, expr)) => Some((ValueSort::Real, expr)),
                Some((sort, _)) => {
                    self.error(
                        Some(function),
                        site,
                        format!(
                            "`{primitive}` initial value expects an integer or real scalar, found {}",
                            sort.name()
                        ),
                    );
                    None
                }
                None => None,
            }
        });
        let acc_sort = init
            .as_ref()
            .and_then(|value| value.as_ref().map(|(sort, _)| *sort));
        let callback = args.get(2).map(|arg| {
            let label = format!("`{primitive}`");
            let expected = [acc_sort.unwrap_or(ValueSort::Int), ValueSort::Int];
            self.translate_callback(
                arg,
                CallbackContract {
                    label: &label,
                    expected_sorts: &expected,
                    coord: false,
                    expected_body: acc_sort,
                },
                env,
                function,
                site,
            )
        });
        for extra in args.iter().skip(3) {
            let _ = self.translate_scalar_expr(extra, env, function, site);
        }
        if self.errors.len() > start_errors {
            return None;
        }
        let ((lo, hi), (init_sort, init_expr), (body_sort, body_expr)) =
            (range??, init??, callback??);
        if body_sort != init_sort {
            self.error(
                Some(function),
                site,
                format!(
                    "`{primitive}` callback body expects {}, found {}",
                    init_sort.name(),
                    body_sort.name()
                ),
            );
            return None;
        }
        self.emit(
            init_sort,
            Expr::Fold {
                init: init_expr,
                lo,
                hi,
                step: body_expr,
            },
        )
    }

    fn translate_free_call(
        &mut self,
        call: &syn::ExprCall,
        free: FreeCall,
        name: &str,
        env: &mut Env,
        function: &str,
        site: &str,
    ) -> Option<(ValueSort, ValueId)> {
        let start_errors = self.errors.len();
        let arity = free.arity();
        if call.args.len() != arity {
            self.error(
                Some(function),
                site,
                format!(
                    "`{name}` expects {arity} argument(s), got {}",
                    call.args.len()
                ),
            );
        }
        // Builtins are unary or binary. Still visit every supplied argument
        // in source order so bad arity doesn't hide independent diagnostics.
        let mut args = call.args.iter();
        let first = args
            .next()
            .and_then(|arg| self.translate_scalar_expr(arg, env, function, site));
        let second = args
            .next()
            .and_then(|arg| self.translate_scalar_expr(arg, env, function, site));
        for extra in args {
            let _ = self.translate_scalar_expr(extra, env, function, site);
        }
        if self.errors.len() > start_errors {
            return None;
        }
        let expect_same_numeric = |this: &mut Self, sort: ValueSort, expected: &str| {
            if matches!(sort, ValueSort::Int | ValueSort::Real) {
                true
            } else {
                this.error(
                    Some(function),
                    site,
                    format!(
                        "{expected} expects an integer or real scalar, found {}",
                        sort.name()
                    ),
                );
                false
            }
        };
        match free {
            FreeCall::Abs => {
                let (sort, expr) = first?;
                if !expect_same_numeric(self, sort, "`abs`") {
                    return None;
                }
                self.emit(
                    sort,
                    Expr::Unary {
                        unary_op: UnaryOp::Abs,
                        arg: expr,
                    },
                )
            }
            FreeCall::Floor => {
                let (sort, expr) = first?;
                if sort != ValueSort::Real {
                    self.error(
                        Some(function),
                        site,
                        format!(
                            "`floor` expects a real scalar (`f64`), found {}",
                            sort.name()
                        ),
                    );
                    return None;
                }
                self.emit(
                    ValueSort::Int,
                    Expr::Unary {
                        unary_op: UnaryOp::Floor,
                        arg: expr,
                    },
                )
            }
            FreeCall::ToReal => {
                let (sort, expr) = first?;
                if sort != ValueSort::Int {
                    self.error(
                        Some(function),
                        site,
                        format!(
                            "`to_real` expects an integer scalar (`i64`), found {}",
                            sort.name()
                        ),
                    );
                    return None;
                }
                self.emit(
                    ValueSort::Real,
                    Expr::Unary {
                        unary_op: UnaryOp::ToReal,
                        arg: expr,
                    },
                )
            }
            FreeCall::ToInt => {
                // Like floor, this maps Real to Int. Unlike floor, eval_unary
                // requires an integral value: to_int(1.5) is undefined, not 1.
                let (sort, expr) = first?;
                if sort != ValueSort::Real {
                    self.error(
                        Some(function),
                        site,
                        format!(
                            "`to_int` expects a real scalar (`f64`), found {}",
                            sort.name()
                        ),
                    );
                    return None;
                }
                self.emit(
                    ValueSort::Int,
                    Expr::Unary {
                        unary_op: UnaryOp::ToInt,
                        arg: expr,
                    },
                )
            }
            // Emit a mathematical operation, not a call to a host math library.
            // A real operand suffices for translation, not for definedness:
            // log still needs a positive argument wherever it is evaluated.
            FreeCall::Sqrt
            | FreeCall::Exp
            | FreeCall::Tanh
            | FreeCall::Silu
            | FreeCall::Sigmoid
            | FreeCall::Gelu
            | FreeCall::Sin
            | FreeCall::Cos
            | FreeCall::Log
            | FreeCall::Rsqrt => {
                let (sort, expr) = first?;
                if sort != ValueSort::Real {
                    self.error(
                        Some(function),
                        site,
                        format!(
                            "`{name}` expects a real scalar (`f64`), found {}",
                            sort.name()
                        ),
                    );
                    return None;
                }
                let op = match free {
                    FreeCall::Sqrt => UnaryOp::Sqrt,
                    FreeCall::Exp => UnaryOp::Exp,
                    FreeCall::Tanh => UnaryOp::Tanh,
                    FreeCall::Silu => UnaryOp::Silu,
                    FreeCall::Sigmoid => UnaryOp::Sigmoid,
                    FreeCall::Gelu => UnaryOp::Gelu,
                    FreeCall::Sin => UnaryOp::Sin,
                    FreeCall::Cos => UnaryOp::Cos,
                    FreeCall::Log => UnaryOp::Log,
                    FreeCall::Rsqrt => UnaryOp::Rsqrt,
                    _ => return None,
                };
                self.emit(
                    ValueSort::Real,
                    Expr::Unary {
                        unary_op: op,
                        arg: expr,
                    },
                )
            }
            FreeCall::Min | FreeCall::Max => {
                let (left_sort, lhs) = first?;
                let (right_sort, rhs) = second?;
                if !expect_same_numeric(self, left_sort, &format!("`{name}`"))
                    || !expect_same_numeric(self, right_sort, &format!("`{name}`"))
                {
                    return None;
                }
                if left_sort != right_sort {
                    self.error(
                        Some(function),
                        site,
                        format!(
                            "`{name}` operands must have the same sort, found {} and {}",
                            left_sort.name(),
                            right_sort.name()
                        ),
                    );
                    return None;
                }
                let op = if free == FreeCall::Min {
                    BinaryOp::Min
                } else {
                    BinaryOp::Max
                };
                self.emit(
                    left_sort,
                    Expr::Binary {
                        binary_op: op,
                        lhs,
                        rhs,
                    },
                )
            }
            FreeCall::FloorDiv | FreeCall::FloorMod => {
                let (left_sort, lhs) = first?;
                let (right_sort, rhs) = second?;
                if left_sort != ValueSort::Int || right_sort != ValueSort::Int {
                    self.error(
                        Some(function),
                        site,
                        format!(
                            "`{name}` expects two integer scalars (`i64`), found {} and {}",
                            left_sort.name(),
                            right_sort.name()
                        ),
                    );
                    return None;
                }
                let op = if free == FreeCall::FloorDiv {
                    BinaryOp::FloorDiv
                } else {
                    BinaryOp::Mod
                };
                self.emit(
                    ValueSort::Int,
                    Expr::Binary {
                        binary_op: op,
                        lhs,
                        rhs,
                    },
                )
            }
            // Keep three questions separate: Cast returns a rounded real value
            // even for integer storage; Quantize returns the integer code;
            // FreeCall::FromBits lowers to Expr::Decode with the storage's element
            // sort. Checking the argument sort does not establish a valid encoding.
            FreeCall::Cast(storage) => {
                let (sort, expr) = first?;
                if !expect_same_numeric(self, sort, &format!("`{name}`")) {
                    return None;
                }
                self.emit(
                    ValueSort::Real,
                    Expr::Cast {
                        to: storage,
                        arg: expr,
                    },
                )
            }
            FreeCall::Quantize(storage) => {
                let (sort, expr) = first?;
                if !expect_same_numeric(self, sort, &format!("`{name}`")) {
                    return None;
                }
                self.emit(
                    ValueSort::Int,
                    Expr::Quantize {
                        to: storage,
                        arg: expr,
                    },
                )
            }
            FreeCall::FromBits(storage) => {
                let (sort, expr) = first?;
                if sort != ValueSort::Int {
                    self.error(
                        Some(function),
                        site,
                        format!(
                            "`{name}` expects an integer bit word (`i64`), found {}",
                            sort.name()
                        ),
                    );
                    return None;
                }
                self.emit(
                    storage_sort(storage),
                    Expr::Decode {
                        from: storage,
                        bits: expr,
                    },
                )
            }
        }
    }

    fn translate_user_call(
        &mut self,
        call: &syn::ExprCall,
        name: &str,
        env: &mut Env,
        function: &str,
        site: &str,
    ) -> Option<(ValueSort, ValueId)> {
        self.reached.insert(name.to_owned());
        if self.active_calls.iter().any(|active| active == name) {
            self.error(
                Some(function),
                site,
                format!(
                    "recursive call cycle involving `{name}` is unsupported; pure functions must form an acyclic call graph"
                ),
            );
            return None;
        }
        let Some(signature) = self.functions.get(name).cloned() else {
            self.error(
                Some(function),
                site,
                format!("unknown call target `{name}` (expected a defined pure `fn` or a whitelisted primitive)"),
            );
            return None;
        };
        if signature.return_sort == ValueSort::Matrix {
            self.error(
                Some(function),
                site,
                format!(
                    "call to Matrix-returning function `{name}` is unsupported; only scalar/bool helpers may be called"
                ),
            );
            return None;
        }
        let item = self.items.get(name).copied()?;
        let start_errors = self.errors.len();
        let args: Vec<&syn::Expr> = call.args.iter().collect();
        if args.len() != signature.params.len() {
            self.error(
                Some(function),
                site,
                format!(
                    "function `{name}` expects {} argument(s), got {}",
                    signature.params.len(),
                    args.len()
                ),
            );
        }
        // Inline by binding, not textual replacement. A buffer parameter
        // aliases its argument's declaration (same ID, access and shape) and
        // consumes no Local slot. Each scalar argument gets one generated Let.
        let mut buffer_args: BTreeMap<String, BufferBinding> = BTreeMap::new();
        let mut scalar_args = Vec::new();
        let mut scalar_index = 0usize;
        for (index, param) in signature.params.iter().enumerate() {
            let label = format!("argument {} of `{name}`", index + 1);
            let Some(argument) = args.get(index) else {
                continue;
            };
            if param.sort.is_buffer() {
                if let Some(binding) =
                    self.resolve_buffer_receiver(argument, env, function, site, &label)
                {
                    if binding.param_sort != param.sort {
                        self.error(
                            Some(function),
                            site,
                            format!(
                                "{label} expects {}, found {}",
                                param.sort.name(),
                                binding.param_sort.name()
                            ),
                        );
                    } else {
                        buffer_args.insert(param.name.clone(), binding);
                    }
                }
            } else {
                let base_frames = env.frames.len();
                // Translate in caller scope but underneath all preceding
                // scalar Lets. In h(k + 1, a, k) inside a sum, buffer a adds
                // no slot: the first k has depth 0 and the second 1.
                // Unnamed frames shift references without exposing formals.
                env.push_dummy(scalar_index);
                let translated = self.translate_scalar_expr(argument, env, function, site);
                env.truncate_frames(base_frames);
                if let Some((sort, expr)) = translated {
                    if sort != param.sort {
                        self.error(
                            Some(function),
                            site,
                            format!(
                                "{label} expects {}, found {}",
                                param.sort.name(),
                                sort.name()
                            ),
                        );
                    } else {
                        scalar_args.push(expr);
                    }
                }
                scalar_index += 1;
            }
        }
        for extra in args.iter().skip(signature.params.len()) {
            let _ = self.translate_scalar_expr(extra, env, function, site);
        }
        if self.errors.len() > start_errors
            || args.len() != signature.params.len()
            || scalar_args.len() + buffer_args.len() != signature.params.len()
        {
            return None;
        }
        // The helper body can see only its parameters, not the caller's
        // locals or coordinates by name. Push scalar formals in order so
        // the last one denotes the innermost Let assembled below.
        let mut callee_env = Env::default();
        for param in &signature.params {
            if param.sort.is_buffer() {
                let binding = buffer_args.get(&param.name)?;
                callee_env
                    .globals
                    .insert(param.name.clone(), GlobalBinding::Buffer(binding.clone()));
            } else {
                callee_env.push_frame(Some(param.name.clone()), param.sort, None);
            }
        }
        self.active_calls.push(name.to_owned());
        let body = self.translate_scalar_block(&item.block, &mut callee_env, name, "function body");
        self.active_calls.pop();
        if self.errors.len() > start_errors {
            return None;
        }
        let (body_sort, expr) = body?;
        if body_sort != signature.return_sort {
            self.error(
                Some(name),
                "function body",
                format!(
                    "function `{name}` body expects {}, found {}",
                    signature.return_sort.name(),
                    body_sort.name()
                ),
            );
            return None;
        }
        // Bind the first scalar outermost. This preserves call-by-value
        // definedness: even if a helper ignores a scalar parameter, an invalid
        // Read passed for it must still invalidate the call when evaluated.
        Some((signature.return_sort, self.bind(&scalar_args, expr)?))
    }

    fn translate_call(
        &mut self,
        call: &syn::ExprCall,
        env: &mut Env,
        function: &str,
        site: &str,
    ) -> Option<(ValueSort, ValueId)> {
        self.reject_attrs(&call.attrs, function, site, "function call");
        let syn::Expr::Path(expr_path) = call.func.as_ref() else {
            self.error(
                Some(function),
                site,
                "call target must be a direct function path (expected `Matrix::from_fn`, `sum`, `fold`, `scan`, a whitelisted math call, or a defined pure `fn`)",
            );
            return None;
        };
        self.reject_attrs(&expr_path.attrs, function, site, "call target path");
        if expr_path.qself.is_some() || expr_path.path.leading_colon.is_some() {
            self.error(
                Some(function),
                site,
                format!(
                    "unsupported call target `{}` (expected an unqualified direct call path)",
                    path_text(&expr_path.path)
                ),
            );
            return None;
        }
        let segments: Vec<&syn::PathSegment> = expr_path.path.segments.iter().collect();
        if segments
            .iter()
            .any(|segment| !matches!(segment.arguments, syn::PathArguments::None))
        {
            self.error(
                Some(function),
                site,
                format!(
                    "generic call target `{}` is unsupported",
                    path_text(&expr_path.path)
                ),
            );
            return None;
        }
        let mut names = Vec::new();
        for segment in &segments {
            let segment_name = segment.ident.to_string();
            if segment_name.starts_with("r#") {
                self.error(
                    Some(function),
                    site,
                    format!("raw identifier `{segment_name}` is unsupported in call targets"),
                );
                return None;
            }
            if !segment_name.is_ascii() {
                self.error(
                    Some(function),
                    site,
                    format!("non-ASCII identifier `{segment_name}` is unsupported in call targets"),
                );
                return None;
            }
            names.push(segment_name);
        }
        match names.as_slice() {
            [name] => match name.as_str() {
                "Matrix" => {
                    self.error(
                        Some(function),
                        site,
                        "`Matrix` is a type, not a callable function; use `Matrix::from_fn`",
                    );
                    None
                }
                "from_fn" => {
                    self.error(
                        Some(function),
                        site,
                        "unqualified `from_fn` is unsupported; use `Matrix::from_fn`",
                    );
                    None
                }
                "sum" => self.translate_sum(call, env, function, site),
                "fold" => self.translate_fold_or_scan(call, "fold", env, function, site),
                "scan" => self.translate_fold_or_scan(call, "scan", env, function, site),
                _ => {
                    if let Some(free) = parse_free_call(name) {
                        self.translate_free_call(call, free, name, env, function, site)
                    } else if self.functions.contains_key(name) {
                        self.translate_user_call(call, name, env, function, site)
                    } else if env.is_visible(name) {
                        self.error(
                            Some(function),
                            site,
                            format!(
                                "`{name}` is a binding, not a function; indirect closure calls are unsupported"
                            ),
                        );
                        None
                    } else {
                        self.error(
                            Some(function),
                            site,
                            format!(
                                "unknown call target `{name}` (expected a defined pure `fn` or a whitelisted primitive)"
                            ),
                        );
                        None
                    }
                }
            },
            [module, function_name]
                if module.as_str() == "Matrix" && function_name.as_str() == "from_fn" =>
            {
                self.error(
                    Some(function),
                    site,
                    "`Matrix::from_fn` produces a Matrix and is only allowed as the tail of a Matrix-returning output function",
                );
                None
            }
            _ => {
                self.error(
                    Some(function),
                    site,
                    format!(
                        "unsupported qualified call target `{}` (only `Matrix::from_fn` is whitelisted)",
                        path_text(&expr_path.path)
                    ),
                );
                None
            }
        }
    }

    // Matrix::from_fn is output notation, not an allocation in the model.
    // Check dimensions in axis order (2 by 3 and 3 by 2 have the same size
    // but different shapes), then keep only the per-coordinate body.
    fn translate_matrix_tail_expr(
        &mut self,
        expr: &syn::Expr,
        env: &mut Env,
        target_shape: &[ExtentIr],
        output_sort: ValueSort,
        function: &str,
        site: &str,
    ) -> Option<ValueId> {
        match expr {
            syn::Expr::Paren(paren) => {
                self.reject_attrs(&paren.attrs, function, site, "parenthesized expression");
                self.translate_matrix_tail_expr(
                    &paren.expr,
                    env,
                    target_shape,
                    output_sort,
                    function,
                    site,
                )
            }
            syn::Expr::Group(group) => {
                self.reject_attrs(&group.attrs, function, site, "grouped expression");
                self.translate_matrix_tail_expr(
                    &group.expr,
                    env,
                    target_shape,
                    output_sort,
                    function,
                    site,
                )
            }
            syn::Expr::Block(block) => {
                self.reject_attrs(&block.attrs, function, site, "block expression");
                if block.label.is_some() {
                    self.error(Some(function), site, "labeled blocks are unsupported");
                }
                self.translate_matrix_tail_block(
                    &block.block,
                    env,
                    target_shape,
                    output_sort,
                    function,
                    site,
                )
            }
            syn::Expr::Call(call) => {
                let start_errors = self.errors.len();
                self.reject_attrs(&call.attrs, function, site, "function call");
                let syn::Expr::Path(expr_path) = call.func.as_ref() else {
                    self.error(
                        Some(function),
                        site,
                        "Matrix output tail must call `Matrix::from_fn([rows, cols], |i, j| body)`",
                    );
                    return None;
                };
                self.reject_attrs(&expr_path.attrs, function, site, "call target path");
                let names: Vec<String> = expr_path
                    .path
                    .segments
                    .iter()
                    .map(|segment| segment.ident.to_string())
                    .collect();
                let is_from_fn = expr_path.path.leading_colon.is_none()
                    && expr_path.qself.is_none()
                    && names.len() == 2
                    && names[0] == "Matrix"
                    && names[1] == "from_fn"
                    && expr_path
                        .path
                        .segments
                        .iter()
                        .all(|segment| matches!(segment.arguments, syn::PathArguments::None));
                if !is_from_fn {
                    if names.as_slice() == ["from_fn"] && expr_path.path.leading_colon.is_none() {
                        self.error(
                            Some(function),
                            site,
                            "unqualified `from_fn` is unsupported; use `Matrix::from_fn`",
                        );
                    } else {
                        self.error(
                            Some(function),
                            site,
                            format!(
                                "Matrix output tail must call `Matrix::from_fn([rows, cols], |i, j| body)`, found `{}`",
                                path_text(&expr_path.path)
                            ),
                        );
                    }
                    return None;
                }
                let args: Vec<&syn::Expr> = call.args.iter().collect();
                if args.len() != 2 {
                    self.error(
                        Some(function),
                        site,
                        format!(
                            "`Matrix::from_fn` expects 2 arguments ([rows, cols], |i, j| body), got {}",
                            args.len()
                        ),
                    );
                }
                if let Some(dimensions) = args.first() {
                    match dimensions {
                        syn::Expr::Array(array) => {
                            self.reject_attrs(
                                &array.attrs,
                                function,
                                site,
                                "`Matrix::from_fn` dimension array",
                            );
                            let count = array.elems.len();
                            if count != 2 {
                                self.error(
                                    Some(function),
                                    site,
                                    format!(
                                        "`Matrix::from_fn` dimensions must be a two-element array `[rows, cols]`, got {count} element(s)"
                                    ),
                                );
                            }
                            for (axis, element) in array.elems.iter().enumerate() {
                                match self.try_shape_extent(element, env) {
                                    Some(extent) => {
                                        if let Some(expected) = target_shape.get(axis)
                                            && &extent != expected
                                        {
                                            self.error(
                                                Some(function),
                                                site,
                                                format!(
                                                    "`Matrix::from_fn` dimension {axis} (found {extent:?}) does not match the declared output buffer shape (expected {expected:?})"
                                                ),
                                            );
                                        }
                                    }
                                    None => {
                                        self.error(
                                            Some(function),
                                            site,
                                            "`Matrix::from_fn` dimension expression must be an integer constant, `.rows()`/`.cols()` query, local shape alias, or `+`/`*` of these",
                                        );
                                    }
                                }
                            }
                        }
                        other => {
                            self.error(
                                Some(function),
                                site,
                                format!(
                                    "`Matrix::from_fn` first argument must be a two-element array `[rows, cols]`, found {}",
                                    describe_expr(other)
                                ),
                            );
                        }
                    }
                }
                let callback = args.get(1).map(|callback| {
                    self.translate_callback(
                        callback,
                        CallbackContract {
                            label: "`Matrix::from_fn`",
                            expected_sorts: &[ValueSort::Int, ValueSort::Int],
                            coord: true,
                            expected_body: Some(output_sort),
                        },
                        env,
                        function,
                        site,
                    )
                });
                for extra in args.iter().skip(2) {
                    let _ = self.translate_scalar_expr(extra, env, function, site);
                }
                if self.errors.len() > start_errors || args.len() != 2 {
                    return None;
                }
                callback?.map(|(_, expr)| expr)
            }
            other => {
                self.error(
                    Some(function),
                    site,
                    format!(
                        "Matrix-returning output function must end with `Matrix::from_fn([rows, cols], |i, j| body)`, found {}",
                        describe_expr(other)
                    ),
                );
                None
            }
        }
    }

    fn translate_matrix_tail_block(
        &mut self,
        block: &syn::Block,
        env: &mut Env,
        target_shape: &[ExtentIr],
        output_sort: ValueSort,
        function: &str,
        site: &str,
    ) -> Option<ValueId> {
        let start_frames = env.frames.len();
        let start_errors = self.errors.len();
        let Some((tail, statements)) = block.stmts.split_last() else {
            self.error(
                Some(function),
                site,
                "block must end with a value expression; empty blocks are unsupported",
            );
            return None;
        };
        let mut let_values = Vec::new();
        for statement in statements {
            match statement {
                syn::Stmt::Local(local) => {
                    if let Some(value) = self.translate_local(local, env, function, site) {
                        let_values.push(value);
                    }
                }
                syn::Stmt::Expr(_, _) => self.error(
                    Some(function),
                    site,
                    "expression statements are unsupported; blocks may contain only immutable `let` bindings before the final value expression",
                ),
                syn::Stmt::Item(_) => {
                    self.error(Some(function), site, "item statements are unsupported");
                }
                syn::Stmt::Macro(_) => {
                    self.error(Some(function), site, "macro statements are unsupported");
                }
            }
        }
        let tail_expr = match tail {
            syn::Stmt::Expr(expr, None) => Some(expr),
            syn::Stmt::Expr(_, Some(_)) => {
                self.error(
                    Some(function),
                    site,
                    "block must end with a value expression, not a semicolon-terminated statement",
                );
                None
            }
            syn::Stmt::Local(_) => {
                self.error(
                    Some(function),
                    site,
                    "block must end with a value expression, not a `let` statement",
                );
                None
            }
            syn::Stmt::Item(_) => {
                self.error(Some(function), site, "item statements are unsupported");
                None
            }
            syn::Stmt::Macro(_) => {
                self.error(Some(function), site, "macro statements are unsupported");
                None
            }
        };
        let tail_result = tail_expr.and_then(|expr| {
            self.translate_matrix_tail_expr(expr, env, target_shape, output_sort, function, site)
        });
        env.truncate_frames(start_frames);
        if self.errors.len() > start_errors {
            return None;
        }
        self.bind(&let_values, tail_result?)
    }

    // Manifest roots bind parameters by name, not by argument position as
    // helpers do. Only listed parameters become visible. In particular the
    // f64 in &[f64] denotes real math over a rank-one F32 input, not an
    // eight-byte memory layout inferred from Rust.
    fn build_entry_env(&mut self, function_name: &str, info: &FunctionInfo) -> Option<Env> {
        let start_errors = self.errors.len();
        let mut env = Env::default();
        for param in &info.params {
            match param.sort {
                ValueSort::Matrix | ValueSort::MatrixRef | ValueSort::SliceRef => {
                    let Some(&buffer_id) = self.manifest.buffers_by_name.get(&param.name) else {
                        self.error(
                            Some(function_name),
                            "parameter",
                            format!("parameter `{}` is not declared as a manifest buffer", param.name),
                        );
                        continue;
                    };
                    let shape = self.manifest.buffer_shapes[buffer_id as usize].clone();
                    let access = self.manifest.buffer_access[buffer_id as usize];
                    let dtype = self.manifest.buffer_dtypes[buffer_id as usize];
                    if param.sort == ValueSort::SliceRef {
                        if shape.len() != 1 || dtype != Storage::F32 || access != Access::In {
                            self.error(
                                Some(function_name),
                                "parameter",
                                format!(
                                    "buffer `{}` must be a read-only rank-one F32 input to bind `&[f64]`",
                                    param.name
                                ),
                            );
                            continue;
                        }
                    } else if shape.len() != 2 {
                        self.error(
                            Some(function_name),
                            "parameter",
                            format!(
                                "buffer `{}` must have exactly two axes to bind a Matrix parameter",
                                param.name
                            ),
                        );
                        continue;
                    }
                    env.globals.insert(
                        param.name.clone(),
                        GlobalBinding::Buffer(BufferBinding {
                            id: buffer_id,
                            access,
                            element_sort: storage_sort(dtype),
                            param_sort: param.sort,
                            shape,
                        }),
                    );
                }
                ValueSort::Int => match self.manifest.scalars_by_name.get(&param.name) {
                    Some(&scalar_id) => {
                        let dtype = self.manifest.scalar_decls[scalar_id as usize].dtype;
                        if storage_sort(dtype) != ValueSort::Int {
                            self.error(
                                Some(function_name),
                                "parameter",
                                format!(
                                    "scalar `{}` has non-integer dtype `{}`; an `i64` parameter requires integer storage",
                                    param.name,
                                    storage_name(dtype)
                                ),
                            );
                        } else {
                            env.globals.insert(
                                param.name.clone(),
                                GlobalBinding::Scalar {
                                    id: scalar_id,
                                    sort: ValueSort::Int,
                                },
                            );
                        }
                    }
                    None => self.error(
                        Some(function_name),
                        "parameter",
                        format!(
                            "parameter `{}` is not declared as a manifest scalar",
                            param.name
                        ),
                    ),
                },
                ValueSort::Real => match self.manifest.scalars_by_name.get(&param.name) {
                    Some(&scalar_id) => {
                        let dtype = self.manifest.scalar_decls[scalar_id as usize].dtype;
                        if storage_sort(dtype) != ValueSort::Real {
                            self.error(
                                Some(function_name),
                                "parameter",
                                format!(
                                    "scalar `{}` has integer dtype `{}`; an `f64` parameter requires non-integer storage",
                                    param.name,
                                    storage_name(dtype)
                                ),
                            );
                        } else {
                            env.globals.insert(
                                param.name.clone(),
                                GlobalBinding::Scalar {
                                    id: scalar_id,
                                    sort: ValueSort::Real,
                                },
                            );
                        }
                    }
                    None => self.error(
                        Some(function_name),
                        "parameter",
                        format!(
                            "parameter `{}` is not declared as a manifest scalar",
                            param.name
                        ),
                    ),
                },
                ValueSort::Bool => self.error(
                    Some(function_name),
                    "parameter",
                    format!(
                        "boolean parameter `{}` cannot bind a manifest scalar because OpSpec has no boolean storage; pass a boolean expression to a helper instead",
                        param.name
                    ),
                ),
            }
        }
        if self.errors.len() > start_errors {
            None
        } else {
            Some(env)
        }
    }

    fn translate_entry_constraint(&mut self, function_name: &str) -> Option<ValueId> {
        self.reached.insert(function_name.to_owned());
        let info = self.functions.get(function_name).cloned()?;
        let item = self.items.get(function_name).copied()?;
        if info.return_sort != ValueSort::Bool {
            self.error(
                Some(function_name),
                "function",
                format!(
                    "constraint function `{function_name}` must return `bool`, found {}",
                    info.return_sort.name()
                ),
            );
            return None;
        }
        let start_errors = self.errors.len();
        let mut env = self.build_entry_env(function_name, &info)?;
        self.active_calls.push(function_name.to_owned());
        let body =
            self.translate_scalar_block(&item.block, &mut env, function_name, "function body");
        self.active_calls.pop();
        if self.errors.len() > start_errors {
            return None;
        }
        let (sort, expr) = body?;
        if sort != ValueSort::Bool {
            self.error(
                Some(function_name),
                "function body",
                format!(
                    "constraint function `{function_name}` body expects boolean (`bool`), found {}",
                    sort.name()
                ),
            );
            return None;
        }
        Some(expr)
    }

    fn translate_entry_output(&mut self, buffer_id: u32, function_name: &str) -> Option<OutputDef> {
        self.reached.insert(function_name.to_owned());
        let info = self.functions.get(function_name).cloned()?;
        let item = self.items.get(function_name).copied()?;
        let start_errors = self.errors.len();
        let mut env = self.build_entry_env(function_name, &info)?;
        let target_dtype = self.manifest.buffer_dtypes[buffer_id as usize];
        let output_sort = storage_sort(target_dtype);
        // Both forms produce one scalar root. The matrix callback can refer
        // to Coord; a scalar root has no coordinates in scope, so applying its
        // body at every target coordinate broadcasts the same value.
        let body = if info.return_sort == ValueSort::Matrix {
            let target_shape = &self.manifest.buffer_shapes[buffer_id as usize];
            if target_shape.len() != 2 {
                let name = self
                    .manifest
                    .buffer_names
                    .get(buffer_id as usize)
                    .map(String::as_str)
                    .unwrap_or("");
                self.error(
                    Some(function_name),
                    "function",
                    format!(
                        "output buffer `{name}` must have exactly two axes to bind a Matrix-returning function"
                    ),
                );
                return None;
            }
            self.active_calls.push(function_name.to_owned());
            let body = self.translate_matrix_tail_block(
                &item.block,
                &mut env,
                target_shape,
                output_sort,
                function_name,
                "function body",
            );
            self.active_calls.pop();
            body?
        } else {
            self.active_calls.push(function_name.to_owned());
            let body =
                self.translate_scalar_block(&item.block, &mut env, function_name, "function body");
            self.active_calls.pop();
            if self.errors.len() > start_errors {
                return None;
            }
            let (sort, body) = body?;
            if sort != info.return_sort {
                self.error(
                    Some(function_name),
                    "function body",
                    format!(
                        "function `{function_name}` body expects {}, found {}",
                        info.return_sort.name(),
                        sort.name()
                    ),
                );
                return None;
            }
            if sort != output_sort {
                let name = self
                    .manifest
                    .buffer_names
                    .get(buffer_id as usize)
                    .map(String::as_str)
                    .unwrap_or("");
                self.error(
                    Some(function_name),
                    "function body",
                    format!(
                        "output function `{function_name}` returns {}, but output buffer `{name}` storage `{}` requires {}",
                        sort.name(),
                        storage_name(target_dtype),
                        output_sort.name()
                    ),
                );
                return None;
            }
            body
        };
        if self.errors.len() > start_errors {
            return None;
        }
        Some(OutputDef {
            target: buffer_id,
            body,
        })
    }
}

fn strip_parens(expr: &syn::Expr) -> &syn::Expr {
    match expr {
        syn::Expr::Paren(paren) if paren.attrs.is_empty() => strip_parens(&paren.expr),
        syn::Expr::Group(group) if group.attrs.is_empty() => strip_parens(&group.expr),
        other => other,
    }
}

fn bin_op_text(op: &syn::BinOp) -> &'static str {
    match op {
        syn::BinOp::Add(_) => "+",
        syn::BinOp::Sub(_) => "-",
        syn::BinOp::Mul(_) => "*",
        syn::BinOp::Div(_) => "/",
        syn::BinOp::Rem(_) => "%",
        syn::BinOp::And(_) => "&&",
        syn::BinOp::Or(_) => "||",
        syn::BinOp::BitXor(_) => "^",
        syn::BinOp::BitAnd(_) => "&",
        syn::BinOp::BitOr(_) => "|",
        syn::BinOp::Shl(_) => "<<",
        syn::BinOp::Shr(_) => ">>",
        syn::BinOp::Eq(_) => "==",
        syn::BinOp::Lt(_) => "<",
        syn::BinOp::Le(_) => "<=",
        syn::BinOp::Ne(_) => "!=",
        syn::BinOp::Ge(_) => ">=",
        syn::BinOp::Gt(_) => ">",
        syn::BinOp::AddAssign(_) => "+=",
        syn::BinOp::SubAssign(_) => "-=",
        syn::BinOp::MulAssign(_) => "*=",
        syn::BinOp::DivAssign(_) => "/=",
        syn::BinOp::RemAssign(_) => "%=",
        syn::BinOp::BitXorAssign(_) => "^=",
        syn::BinOp::BitAndAssign(_) => "&=",
        syn::BinOp::BitOrAssign(_) => "|=",
        syn::BinOp::ShlAssign(_) => "<<=",
        syn::BinOp::ShrAssign(_) => ">>=",
        _ => "?",
    }
}

// A helper can be expanded from several roots. Keep the first occurrence
// of each diagnostic in traversal order, not the sorted order of the set.
fn deduplicate_errors(errors: Vec<FrontendError>) -> Vec<FrontendError> {
    let mut seen: BTreeSet<(Option<String>, String, String)> = BTreeSet::new();
    let mut unique = Vec::new();
    for error in errors {
        if seen.insert((
            error.function.clone(),
            error.site.clone(),
            error.message.clone(),
        )) {
            unique.push(error);
        }
    }
    unique
}

fn freeze_parsed(
    file: &syn::File,
    manifest: PreparedManifest,
) -> Result<FrozenOpSpec, Vec<FrontendError>> {
    let mut errors = Vec::new();
    let (functions, items) = parse_signatures(file, &manifest, &mut errors);
    if !errors.is_empty() {
        return Err(deduplicate_errors(errors));
    }
    let (constraints, nodes, outputs, errors) = {
        let mut translator = Translator {
            manifest: &manifest,
            functions: &functions,
            items: &items,
            nodes: Vec::new(),
            errors: Vec::new(),
            active_calls: Vec::new(),
            reached: BTreeSet::new(),
        };
        let mut constraints = Vec::new();
        for constraint in &manifest.constraints {
            if let Some(expr) = translator.translate_entry_constraint(constraint) {
                constraints.push(expr);
            }
        }
        let mut outputs = Vec::new();
        for &(target, ref function) in &manifest.outputs {
            if let Some(output) = translator.translate_entry_output(target, function.as_str()) {
                outputs.push(output);
            }
        }
        // Bodies are visited via direct calls from manifest roots. Reject
        // leftover definitions rather than silently accepting unexamined math.
        for name in functions.keys() {
            if !translator.reached.contains(name) {
                translator.errors.push(FrontendError {
                    function: Some(name.clone()),
                    site: "function".to_owned(),
                    message: format!(
                        "function `{name}` is not reachable from any manifest output or constraint"
                    ),
                });
            }
        }
        (constraints, translator.nodes, outputs, translator.errors)
    };
    if !errors.is_empty() {
        return Err(deduplicate_errors(errors));
    }
    let buffers = manifest
        .buffer_shapes
        .iter()
        .enumerate()
        .map(|(index, shape)| BufferDecl {
            dtype: manifest.buffer_dtypes[index],
            shape: shape.iter().map(ExtentIr::to_extent).collect(),
            value_range: manifest.buffer_ranges[index],
            elem_invariant: manifest.buffer_invariants[index],
        })
        .collect();
    // This constructs data, not a proof of spec_valid. In opspec/semantics.rs,
    // input_domain_nonempty needs at least one legal input. Separately,
    // formula_defined requires defined constraints on all inputs satisfying
    // domain_assumptions, even those later excluded by a constraint, and a
    // defined reference at every output coordinate of every legal input.
    let spec = OpSpec {
        domain: Domain {
            dims: manifest.dim_bounds,
            scalars: manifest.scalar_decls,
            buffers,
            constraints,
        },
        math: Math { nodes, outputs },
        numerics: manifest.numerics,
        effects: manifest.effects,
    };
    Ok(FrozenOpSpec {
        dim_names: manifest.dim_names,
        scalar_names: manifest.scalar_names,
        buffer_names: manifest.buffer_names,
        spec,
    })
}

#[cfg(test)]
#[cfg(target_pointer_width = "64")]
mod tests {
    use super::*;

    #[test]
    fn declaration_capacity_allows_the_last_u32_id_but_not_an_alias() {
        // Exercise the index boundary with lengths alone, without allocating
        // the tables. The extra entry must fail independently for all three.
        let capacity = u32::MAX as usize + 1;
        assert!(check_declaration_capacity(0, 0, 0).is_ok());
        assert!(check_declaration_capacity(capacity, capacity, capacity).is_ok());
        let too_many = capacity + 1;
        let errors = check_declaration_capacity(too_many, too_many, too_many).unwrap_err();
        assert_eq!(
            errors.iter().map(|e| e.site.as_str()).collect::<Vec<_>>(),
            ["manifest dims", "manifest scalars", "manifest buffers"]
        );
    }
}
