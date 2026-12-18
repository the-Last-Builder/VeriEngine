#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

//! Integration tests for the untrusted Rust math and manifest frontend (`math_frontend.rs`).
//!
//! Reading path: helpers `manifest_from_json`, `freeze_ok`, `errors` and `assert_rejected` below
//! call `freeze_op_spec`/`freeze_op_spec_json` and compare deterministic `to_json_value()`
//! projections; `mod copy` provides the shared slice-copy fixture. Positive tests pin exact
//! canonical lowering: declaration IDs/names, all four `OpSpec` dimensions, de Bruijn `Local`
//! depths in nested `Let`/`Expr` binders, explicit cast/quantize/from_bits nodes, and directed
//! dyadic conversion of manifest bounds/tolerances versus exact binary64 source literals.
//! `rustc_accepts` and `RUSTC_SUPPORT` demonstrate that accepted fixtures are also ordinary Rust
//! and that whitelist-rejected examples still compile; they do not verify frontend semantics or
//! compare frontend output with rustc execution. Large negative groups pin fail-closed rejection
//! for ambiguous or unsupported Rust syntax, manifest JSON and declaration violations, and
//! unsupported storage calls, including the distinction between malformed Rust syntax, malformed
//! manifest JSON and semantic errors. Tests assert diagnostics and data conversion only; this
//! frontend is not Verus-verified and issues no verdict.

mod copy;

use copy::{COPY_MANIFEST, COPY_SOURCE};
use serde_json::{Value, json};
use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use verikernel_cli::math_frontend::{
    AccessSpec, ExtentSpec, FrozenOpSpec, Manifest, ModeSpec, ScaleSpec, StorageSpec,
    ToleranceSpec, UniquenessSpec, freeze_op_spec, freeze_op_spec_json,
};
use verimath_model::CoreDy;
use verimath_model::opspec::{
    Access, Expr, Extent, Mode, OutputDef, Storage, TolerancePolicy, ToleranceScale, ValueId,
};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

// Minimal slice-copy fixture: `&[f64]` binds rank-one F32 input buffer 0 (`x`), literal `x[0]`
// lowers to a `Read` of buffer 0 using the earlier `IntLit(0)`, and the manifest produces one `OutputDef`
// targeting buffer 1 (`y`) with zero bounded tolerance, exact-algebraic mode and default effects.
#[test]
fn copy_freezes_one_f32_read_with_zero_bounded_tolerance() -> TestResult {
    rustc_accepts("slice copy", COPY_SOURCE)?;
    let frozen =
        freeze_op_spec_json(COPY_SOURCE, COPY_MANIFEST).map_err(|errors| format!("{errors:#?}"))?;
    assert_eq!(frozen.buffer_names(), ["x", "y"]);
    let spec = frozen.spec();
    assert!(spec.domain.dims.is_empty());
    assert!(spec.domain.scalars.is_empty());
    assert!(spec.domain.constraints.is_empty());
    assert_eq!(spec.domain.buffers.len(), 2);
    for buffer in &spec.domain.buffers {
        assert_eq!(buffer.dtype, Storage::F32);
        assert!(matches!(
            buffer.shape.as_slice(),
            [Extent::Const { val: 1 }]
        ));
        assert_eq!(buffer.value_range, None);
        assert_eq!(buffer.elem_invariant, None);
    }
    assert!(matches!(
        spec.math.outputs.as_slice(),
        [OutputDef {
            target: 1,
            body: ValueId { node: 1, output: 0 }
        }]
    ));
    assert_eq!(
        spec.math.nodes,
        [
            Expr::IntLit { int_val: 0 },
            Expr::Read {
                buf: 0,
                index: ValueId { node: 0, output: 0 }
            },
        ]
    );
    assert_eq!(spec.numerics.mode, Mode::ExactAlgebraic);
    assert_eq!(spec.numerics.min_acc_dtype, Storage::F32);
    assert!(spec.numerics.require_finite);
    assert_eq!(
        spec.numerics.default_tolerance,
        Some(TolerancePolicy::Bounded {
            abs_tol: CoreDy { m: 0, e: 0 },
            rel_tol: CoreDy { m: 0, e: 0 },
            scale: ToleranceScale::Exact,
        })
    );
    assert_eq!(spec.numerics.output_tolerance, [None, None]);
    assert_eq!(spec.effects.access, [Access::In, Access::Out]);
    assert_eq!(spec.effects.null_slot_protected, [false, false]);
    Ok(())
}

// Finite `sum(0..a.cols(), |k| ...)` fixture: exercises `Expr::Reduce(Sum)` over dimension-derived
// extents, guarded tuple reads and a matrix output. `abs_tol: 1e-5` is parsed as nearest binary64
// and rounded inward for tolerance; `gemm_example_freezes_exact_structure` pins that resulting
// dyadic value and the nested `reduce` body.
const GEMM_EXAMPLE: &str = r#"
fn gemm(a: &Matrix, b: &Matrix) -> Matrix {
    Matrix::from_fn([a.rows(), b.rows()], |i, j| {
        sum(0..a.cols(), |k| a[(i, k)] * b[(j, k)])
    })
}
"#;

const GEMM_MANIFEST: &str = r#"
{
  "dims": [
    {"name": "m", "min": 1, "max": 4096, "multiple_of": 1},
    {"name": "n", "min": 1, "max": 4096, "multiple_of": 1},
    {"name": "k", "min": 1, "max": 4096, "multiple_of": 1}
  ],
  "scalars": [],
  "buffers": [
    {"name": "a", "dtype": "f32", "shape": [{"kind": "dim", "dim": "m"}, {"kind": "dim", "dim": "k"}], "access": "in"},
    {"name": "b", "dtype": "f32", "shape": [{"kind": "dim", "dim": "n"}, {"kind": "dim", "dim": "k"}], "access": "in"},
    {"name": "c", "dtype": "f32", "shape": [{"kind": "dim", "dim": "m"}, {"kind": "dim", "dim": "n"}], "access": "out"}
  ],
  "constraints": [],
  "outputs": [{"target": "c", "function": "gemm"}],
  "numerics": {
    "mode": "exact_algebraic",
    "min_acc_dtype": "f32",
    "require_finite": true,
    "default_tolerance": {"kind": "bounded", "abs_tol": 1e-5, "rel_tol": 0.0, "scale": "magnitude"}
  }
}
"#;

// JSON projection of `CoreDy` in `FrozenOpSpec::to_json_value()`: the i128 mantissa is rendered
// as a decimal string (JSON numbers cannot represent i128 portably) and the exponent as a JSON
// number. Expected values are written as exact integer pairs so tests pin conversion independently
// of the frontend's own dyadic helpers.
fn dy(m: i128, e: i64) -> Value {
    json!({"m": m.to_string(), "e": e})
}

// Deserialize a manifest fixture directly into `Manifest`; this keeps Serde's shape/field
// validation separate from the semantic checks performed by `freeze_op_spec`/`prepare_manifest`.
fn manifest_from_json(raw: &str) -> TestResult<Manifest> {
    Ok(serde_json::from_str(raw)?)
}

// Render all returned diagnostics if a fixture expected to freeze successfully fails.
fn freeze_ok(source: &str, manifest: &Manifest) -> TestResult<FrozenOpSpec> {
    freeze_op_spec(source, manifest).map_err(|errors| format!("{errors:#?}").into())
}

// Diagnostics can accumulate within a phase. Manifest errors stop Rust parsing, and
// signature errors stop body translation; collect what the failing phase returned.
fn errors(source: &str, manifest: &Manifest) -> Vec<String> {
    match freeze_op_spec(source, manifest) {
        Ok(_) => Vec::new(),
        Err(errors) => errors.iter().map(ToString::to_string).collect(),
    }
}

// Assert rejection and require at least one deterministic diagnostic to contain `needle`, so a
// negative case cannot pass by failing for an unrelated reason.
fn assert_rejected(source: &str, manifest: &Manifest, needle: &str) {
    let found = errors(source, manifest);
    assert!(
        !found.is_empty(),
        "expected rejection for source:\n{source}"
    );
    assert!(
        found.iter().any(|error| error.contains(needle)),
        "expected an error containing `{needle}`, got:\n{found:#?}\nfor source:\n{source}"
    );
}

// Expected lowered JSON for a rank-two tuple index `a[(row, col)]`: bind row then col in nested
// `Let`s so col is Local(0) and row is Local(1) inside the guarded index expression. The index is
// `if 0 <= row && row < rows && 0 <= col && col < cols { row * cols + col } else { -1 }`; the
// out-of-range branch yields -1 (undefined read index) instead of constraining the input domain.
// Per-axis guards catch tuples such as `(0, 2)` or `(1, -1)` whose flat offset would be in range
// for a 2x2 buffer while the row or column coordinate itself is invalid.
fn tuple_read(buf: u32, row: Value, col: Value) -> Value {
    let row_local = json!({"kind": "local", "depth": 1});
    let col_local = json!({"kind": "local", "depth": 0});
    let length = |axis| json!({"kind": "length", "buf": buf, "axis": axis});
    let bounds = |index: &Value, axis| {
        json!({
            "kind": "binary", "op": "and",
            "lhs": {"kind": "binary", "op": "le", "lhs": {"kind": "int", "value": 0}, "rhs": index},
            "rhs": {"kind": "binary", "op": "lt", "lhs": index, "rhs": length(axis)}
        })
    };
    let checked = json!({
        "kind": "if",
        "cond": {"kind": "binary", "op": "and", "lhs": bounds(&row_local, 0), "rhs": bounds(&col_local, 1)},
        "then": {
            "kind": "binary", "op": "add",
            "lhs": {"kind": "binary", "op": "mul", "lhs": row_local, "rhs": length(1)},
            "rhs": col_local
        },
        "else": {"kind": "int", "value": -1}
    });
    json!({"kind": "read", "buf": buf, "index": {
        "kind": "let", "value": row, "body": {"kind": "let", "value": col, "body": checked}
    }})
}

// The manifest shape is narrowed to 2x2. Both test tuples have in-range flat offsets (2 and 1)
// without per-axis checks, proving the lowered guard rejects invalid row/column coordinates rather
// than silently reinterpreting the flat index; `domain.constraints` stays empty because the guard
// lives in the index expression, not in an added assumption.
#[test]
fn tuple_index_guards_each_axis_without_restricting_the_input_domain() -> TestResult {
    let mut manifest = manifest_from_json(MATRIX_MANIFEST)?;
    manifest.buffers[0].shape = vec![ExtentSpec::Const { value: 2 }; 2];
    // Both flat offsets would be in range without per-axis checks.
    for (indices, row, col) in [
        ("0, 2", 0, json!({"kind": "int", "value": 2})),
        (
            "1, -1",
            1,
            json!({"kind": "unary", "op": "neg", "arg": {"kind": "int", "value": 1}}),
        ),
    ] {
        let source = format!("fn f(a: &Matrix) -> f64 {{ a[({indices})] }}");
        let frozen = freeze_ok(&source, &manifest)?;
        assert!(frozen.spec().domain.constraints.is_empty());
        assert_eq!(
            frozen.to_json_value()["math"]["outputs"][0]["body"],
            tuple_read(0, json!({"kind": "int", "value": row}), col)
        );
    }
    Ok(())
}

// Check selected GEMM fields: format, dimension and buffer names in order, the first output
// and default `abs_tol`. The sum runs to `Length(buf 0, axis 1)`; each guarded tuple read
// uses an output coordinate and the reduction index at `Local` depth 1.
#[test]
fn gemm_example_freezes_exact_structure() -> TestResult {
    let frozen = freeze_op_spec_json(GEMM_EXAMPLE, GEMM_MANIFEST)
        .map_err(|errors| format!("{errors:#?}"))?;
    let value = frozen.to_json_value();
    assert_eq!(value["format"], "verikernel.opspec.frozen.v1");
    assert_eq!(value["dim_names"], json!(["m", "n", "k"]));
    assert_eq!(value["buffer_names"], json!(["a", "b", "c"]));
    assert_eq!(
        value["math"]["outputs"][0],
        json!({
            "target": 2,
            "target_name": "c",
            "body": {
                "kind": "reduce",
                "reduce": "sum",
                "lo": {"kind": "int", "value": 0},
                "hi": {"kind": "length", "buf": 0, "axis": 1},
                "body": {
                    "kind": "binary",
                    "op": "mul",
                    "lhs": tuple_read(0, json!({"kind": "coord", "axis": 0}), json!({"kind": "local", "depth": 1})),
                    "rhs": tuple_read(1, json!({"kind": "coord", "axis": 1}), json!({"kind": "local", "depth": 1}))
                }
            }
        })
    );
    assert_eq!(
        value["numerics"]["default_tolerance"]["abs_tol"],
        dy(368_934_881_474_191, -65)
    );
    Ok(())
}

// Broad positive fixture covering all four `OpSpec` dimensions: dims with min/max/multiple_of;
// scalars (one F32 bounded/positive, one I32 binding a dim and range); seven buffers spanning
// In/Out/InOut, multiple storage dtypes, shape expressions (`div`, `cdiv`, `add`, `mul`,
// `ceil_div`), value ranges, uniqueness with sentinel and protected null slot. The Rust source
// uses matrix callbacks, helpers, `sum`/`fold`/`scan`, tuple and flat reads, boolean constraints,
// analytic calls, casts, quantization and bit-pattern reads; outputs exercise bounded and
// exact-bit overrides and a scalar-returning output broadcast over target coordinates (`summary`).
const FEATURE_SOURCE: &str = r#"
fn combine(a: &Matrix, b: &Matrix, alpha: f64, index: i64) -> Matrix {
    let rows = a.rows();
    let cols = b.rows();
    Matrix::from_fn([rows, cols], |i, j| {
        let base = dot_row(a, b, i, j);
        let weighted = fold(0..a.cols(), base, |acc, k| acc + alpha * a[(i, k)]);
        let prefix = scan(0..a.cols(), weighted, |acc, k| {
            if k >= index { acc + b[(j, k)] } else { acc }
        });
        let mixed = if prefix > 0.0 && rows > 0 {
            sqrt(abs(prefix)) + cast_f16(prefix) + to_real(quantize_u8(prefix))
        } else {
            -prefix / 2.0
        };
        mixed + from_bits_f16(quantize_f16(mixed))
    })
}

fn dot_row(a: &Matrix, b: &Matrix, i: i64, j: i64) -> f64 {
    let cols = a.cols();
    sum(0..cols, |k| a[(i, k)] * b[(j, k)])
}

fn update_state(state: &Matrix) -> Matrix {
    Matrix::from_fn([state.rows(), state.cols()], |i, j| {
        state[(i, j)] * 0.5 + 1.0
    })
}

fn reduce_all(a: &Matrix, ids: &Matrix, alpha: f64) -> f64 {
    sum(0..a.rows(), |i| alpha * a[(i, 0)] + to_real(ids[(i, 0)]))
}

fn valid_inputs(a: &Matrix, b: &Matrix, index: i64) -> bool {
    a.rows() > 0 && a.cols() == b.cols() && index >= 1 && index <= a.cols()
}
"#;

const FEATURE_MANIFEST: &str = r#"
{
  "dims": [
    {"name": "m", "min": 2, "max": 4, "multiple_of": 2},
    {"name": "n", "min": 2, "max": 4, "multiple_of": 2},
    {"name": "k", "min": 3, "max": 9, "multiple_of": 3},
    {"name": "p", "min": 1, "max": 4, "multiple_of": 1}
  ],
  "scalars": [
    {"name": "alpha", "dtype": "f32", "positive": true, "value_range": {"min": 0.25, "max": 2.5}},
    {"name": "index", "dtype": "i32", "binds_dim": "p", "positive": true, "value_range": {"min": 1.0, "max": 4.0}}
  ],
  "buffers": [
    {"name": "a", "dtype": "f32", "shape": [{"kind": "dim", "dim": "m"}, {"kind": "dim", "dim": "k"}], "access": "in", "value_range": {"min": -2.5, "max": 2.5}},
    {"name": "b", "dtype": "f32", "shape": [{"kind": "dim", "dim": "n"}, {"kind": "dim", "dim": "k"}], "access": "in"},
    {"name": "aux", "dtype": "u16", "shape": [
      {"kind": "dim", "dim": "m"},
      {"kind": "div", "dim": "n", "divisor": 2},
      {"kind": "cdiv", "dim": "k", "divisor": 3},
      {"kind": "add", "lhs": {"kind": "dim", "dim": "p"}, "rhs": {"kind": "const", "value": 1}},
      {"kind": "mul", "lhs": {"kind": "const", "value": 2}, "rhs": {"kind": "dim", "dim": "n"}},
      {"kind": "ceil_div", "expr": {"kind": "dim", "dim": "k"}, "divisor": 3}
    ], "access": "in", "value_range": {"min": 0.0, "max": 255.0}, "elem_invariant": {"kind": "unique_except", "value": 0}},
    {"name": "ids", "dtype": "i32", "shape": [{"kind": "dim", "dim": "m"}, {"kind": "dim", "dim": "n"}], "access": "in", "value_range": {"min": -4.0, "max": 4.0}, "elem_invariant": {"kind": "unique_except", "value": -1}},
    {"name": "c", "dtype": "f32", "shape": [{"kind": "dim", "dim": "m"}, {"kind": "dim", "dim": "n"}], "access": "out"},
    {"name": "state", "dtype": "f32", "shape": [{"kind": "dim", "dim": "m"}, {"kind": "dim", "dim": "n"}], "access": "in_out", "null_slot_protected": true},
    {"name": "summary", "dtype": "f32", "shape": [{"kind": "const", "value": 1}, {"kind": "const", "value": 1}], "access": "out"}
  ],
  "constraints": ["valid_inputs"],
  "outputs": [
    {"target": "c", "function": "combine"},
    {"target": "state", "function": "update_state"},
    {"target": "summary", "function": "reduce_all"}
  ],
  "numerics": {
    "mode": "exact_algebraic",
    "min_acc_dtype": "f32",
    "require_finite": true,
    "default_tolerance": {"kind": "bounded", "abs_tol": 0.1, "rel_tol": 0.01, "scale": "magnitude"},
    "output_tolerance": [
      {"buffer": "c", "policy": {"kind": "exact_bits"}},
      {"buffer": "state", "policy": {"kind": "bounded", "abs_tol": 0.25, "rel_tol": 0.0, "scale": "exact"}}
    ]
  }
}
"#;

// Minimal stand-in definitions so `rustc` can type-check the accepted examples and the
// rejected-but-valid Rust fixture. This is a syntax/type plausibility check only, not a semantic
// oracle or a proof that rustc and the frontend agree on execution.
const RUSTC_SUPPORT: &str = r#"
#![allow(dead_code, unused_variables)]

struct Matrix {
    rows: i64,
    cols: i64,
}

impl Matrix {
    fn from_fn(_dims: [i64; 2], _f: impl Fn(i64, i64) -> f64) -> Self {
        Matrix { rows: 0, cols: 0 }
    }

    fn rows(&self) -> i64 {
        self.rows
    }

    fn cols(&self) -> i64 {
        self.cols
    }
}

impl std::ops::Index<(i64, i64)> for Matrix {
    type Output = f64;

    fn index(&self, _index: (i64, i64)) -> &f64 {
        &0.0
    }
}

impl std::ops::Index<i64> for Matrix {
    type Output = f64;

    fn index(&self, _index: i64) -> &f64 {
        &0.0
    }
}

fn sum(_range: std::ops::Range<i64>, _f: impl Fn(i64) -> f64) -> f64 { 0.0 }
fn fold(_range: std::ops::Range<i64>, init: f64, _f: impl Fn(f64, i64) -> f64) -> f64 { init }
fn scan(_range: std::ops::Range<i64>, init: f64, _f: impl Fn(f64, i64) -> f64) -> f64 { init }
fn sqrt(_x: f64) -> f64 { 0.0 }
fn abs(_x: f64) -> f64 { 0.0 }
fn cast_f16(_x: f64) -> f64 { 0.0 }
fn quantize_u8(_x: f64) -> i64 { 0 }
fn quantize_f16(_x: f64) -> i64 { 0 }
fn from_bits_f16(_bits: i64) -> f64 { 0.0 }
trait ToRealArg { fn into_real(self) -> f64; }
impl ToRealArg for i64 { fn into_real(self) -> f64 { self as f64 } }
impl ToRealArg for f64 { fn into_real(self) -> f64 { self } }
fn to_real<T: ToRealArg>(x: T) -> f64 { x.into_real() }
"#;

// Per-test temporary directory for `rustc_accepts`; a process ID plus atomic counter makes names
// unique under parallel tests, and `Drop` removes the directory on both success and failure.
struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new() -> TestResult<Self> {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = env::temp_dir().join(format!(
            "vk-math-frontend-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path)?;
        Ok(Self { path })
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

// Ask the pinned toolchain's `rustc` (edition 2024, metadata-only library compile) to check that
// a fixture is ordinary valid Rust. Used to show frontend acceptance mirrors compilable source and
// that whitelist exclusions reject valid Rust rather than only syntax errors.
fn rustc_accepts(label: &str, fixture: &str) -> TestResult {
    let dir = TempDir::new()?;
    fs::write(dir.path.join("fixture.rs"), fixture)?;
    let output = Command::new("rustc")
        .current_dir(&dir.path)
        .args([
            "--edition",
            "2024",
            "--crate-type",
            "lib",
            "--emit=metadata",
        ])
        .arg("--out-dir")
        .arg(&dir.path)
        .arg("fixture.rs")
        .output()?;
    if !output.status.success() {
        return Err(format!(
            "rustc rejected {label}:\n{}",
            String::from_utf8_lossy(&output.stderr)
        )
        .into());
    }
    Ok(())
}

// Walk the JSON projection of `FEATURE_SOURCE`/`FEATURE_MANIFEST` field by field: declaration
// names, dim bounds, scalar dim binding and directed ranges, nested shape extents, uniqueness,
// constraint expression, three output targets, numerics overrides, effects and pretty rendering.
// The projection is deterministic inspection output, not a proof wire format.
#[test]
fn feature_example_freezes_all_four_dimensions() -> TestResult {
    let manifest = manifest_from_json(FEATURE_MANIFEST)?;
    let frozen = freeze_ok(FEATURE_SOURCE, &manifest)?;
    // Projection alone cannot detect a nonzero result slot, forward edge,
    // or a lost shared operand in a generated tuple guard.
    let spec = frozen.spec();
    let nodes = &spec.math.nodes;
    let mut uses = vec![0usize; nodes.len()];
    let mut record = |id: ValueId, limit: usize| {
        assert_eq!(id.output, 0);
        assert!((id.node as usize) < limit);
        uses[id.node as usize] += 1;
    };
    for (position, node) in nodes.iter().enumerate() {
        let mut edge = |id| record(id, position);
        match *node {
            Expr::Read { index, .. } => edge(index),
            Expr::At { value, index, .. } => [value, index].into_iter().for_each(edge),
            Expr::Unary { arg, .. } | Expr::Cast { arg, .. } | Expr::Quantize { arg, .. } => {
                edge(arg)
            }
            Expr::Decode { bits, .. } => edge(bits),
            Expr::Binary { lhs, rhs, .. } => [lhs, rhs].into_iter().for_each(edge),
            Expr::If {
                cond,
                then_expr,
                else_expr,
            } => [cond, then_expr, else_expr].into_iter().for_each(edge),
            Expr::Reduce { lo, hi, body, .. } => [lo, hi, body].into_iter().for_each(edge),
            Expr::Fold { init, lo, hi, step } => [init, lo, hi, step].into_iter().for_each(edge),
            Expr::Let { value, body } => [value, body].into_iter().for_each(edge),
            Expr::BoolLit { .. }
            | Expr::IntLit { .. }
            | Expr::RealLit { .. }
            | Expr::Dim { .. }
            | Expr::Scalar { .. }
            | Expr::Coord { .. }
            | Expr::Local { .. }
            | Expr::Length { .. } => (),
        }
    }
    for &root in &spec.domain.constraints {
        record(root, nodes.len());
    }
    for output in &spec.math.outputs {
        record(output.body, nodes.len());
    }
    assert!(uses.iter().all(|&count| count > 0));
    assert!(
        nodes
            .iter()
            .zip(uses)
            .any(|(expr, count)| matches!(expr, Expr::Local { depth: 1 }) && count >= 3)
    );
    let value = frozen.to_json_value();

    assert_eq!(value["dim_names"], json!(["m", "n", "k", "p"]));
    assert_eq!(value["scalar_names"], json!(["alpha", "index"]));
    assert_eq!(
        value["buffer_names"],
        json!(["a", "b", "aux", "ids", "c", "state", "summary"])
    );

    let dims = value["domain"]["dims"].as_array().ok_or("dims array")?;
    assert_eq!(dims.len(), 4);
    assert_eq!(
        dims[0],
        json!({"id": 0, "name": "m", "min": 2, "max": 4, "multiple_of": 2})
    );
    assert_eq!(
        dims[2],
        json!({"id": 2, "name": "k", "min": 3, "max": 9, "multiple_of": 3})
    );

    let scalars = value["domain"]["scalars"]
        .as_array()
        .ok_or("scalars array")?;
    assert_eq!(scalars[0]["dtype"], "f32");
    assert_eq!(scalars[0]["binds_dim"], Value::Null);
    assert_eq!(scalars[0]["positive"], true);
    assert_eq!(scalars[0]["value_range"]["lo"], dy(1, -2));
    assert_eq!(scalars[1]["dtype"], "i32");
    assert_eq!(scalars[1]["binds_dim"], 3);

    let buffers = value["domain"]["buffers"]
        .as_array()
        .ok_or("buffers array")?;
    assert_eq!(buffers[0]["dtype"], "f32");
    assert_eq!(
        buffers[0]["shape"],
        json!([
            {"kind": "dim", "dim_id": 0},
            {"kind": "dim", "dim_id": 2}
        ])
    );
    assert_eq!(buffers[0]["value_range"]["lo"], dy(-5, -1));
    assert_eq!(
        buffers[2]["elem_invariant"],
        json!({"kind": "unique_except", "value": 0})
    );
    assert_eq!(
        buffers[2]["shape"],
        json!([
            {"kind": "dim", "dim_id": 0},
            {"kind": "div", "dim_id": 1, "divisor": 2},
            {"kind": "cdiv", "dim_id": 2, "divisor": 3},
            {"kind": "add", "lhs": {"kind": "dim", "dim_id": 3}, "rhs": {"kind": "const", "value": 1}},
            {"kind": "mul", "lhs": {"kind": "const", "value": 2}, "rhs": {"kind": "dim", "dim_id": 1}},
            {"kind": "ceil_div", "expr": {"kind": "dim", "dim_id": 2}, "divisor": 3}
        ])
    );
    assert_eq!(
        buffers[3]["elem_invariant"],
        json!({"kind": "unique_except", "value": -1})
    );

    let constraints = value["domain"]["constraints"]
        .as_array()
        .ok_or("constraints array")?;
    assert_eq!(constraints.len(), 1);
    assert_eq!(constraints[0]["kind"], "binary");
    assert_eq!(constraints[0]["op"], "and");

    let outputs = value["math"]["outputs"].as_array().ok_or("outputs array")?;
    assert_eq!(outputs.len(), 3);
    assert_eq!(outputs[0]["target"], 4);
    assert_eq!(outputs[0]["target_name"], "c");
    assert_eq!(outputs[1]["target"], 5);
    assert_eq!(outputs[1]["target_name"], "state");
    assert_eq!(outputs[2]["target"], 6);
    assert_eq!(outputs[2]["target_name"], "summary");

    assert_eq!(value["numerics"]["mode"], "exact_algebraic");
    assert_eq!(value["numerics"]["min_acc_dtype"], "f32");
    assert_eq!(value["numerics"]["require_finite"], true);
    assert_eq!(value["numerics"]["default_tolerance"]["kind"], "bounded");
    assert_eq!(value["numerics"]["default_tolerance"]["scale"], "magnitude");
    assert_eq!(
        value["numerics"]["default_tolerance"]["abs_tol"],
        dy(7_205_759_403_792_793, -56)
    );
    assert_eq!(
        value["numerics"]["default_tolerance"]["rel_tol"],
        dy(2_882_303_761_517_117, -58)
    );
    assert_eq!(
        value["numerics"]["output_tolerance"],
        json!([
            null,
            null,
            null,
            null,
            {"kind": "exact_bits"},
            {"kind": "bounded", "abs_tol": dy(1, -2), "rel_tol": dy(0, 0), "scale": "exact"},
            null
        ])
    );

    assert_eq!(
        value["effects"]["access"],
        json!(["in", "in", "in", "in", "out", "in_out", "out"])
    );
    assert_eq!(
        value["effects"]["null_slot_protected"],
        json!([false, false, false, false, false, true, false])
    );
    let pretty = frozen.to_json_pretty()?;
    assert!(pretty.contains("\"exact_bits\""));
    Ok(())
}

// The broad feature fixture and GEMM fixture are also checked as ordinary Rust under
// `RUSTC_SUPPORT`; this verifies the accepted subset is syntactically and type valid for rustc
// (for these fixtures only, not as a general refinement theorem).
#[test]
fn accepted_examples_compile_with_rustc() -> TestResult {
    let manifest = manifest_from_json(FEATURE_MANIFEST)?;
    let _ = freeze_ok(FEATURE_SOURCE, &manifest)?;
    let fixture = format!("{RUSTC_SUPPORT}\n{FEATURE_SOURCE}\n{GEMM_EXAMPLE}");
    rustc_accepts("feature and gemm examples", &fixture)
}

// Focused manifests: `SCALAR_MANIFEST` has one F32 output for real scalar expressions;
// `INTEGER_MANIFEST` has one I32 output with exact-bitwise mode (integer storage cannot use a
// bounded tolerance); `MATRIX_MANIFEST` has rank-two F32 in/out buffers with zero bounded
// tolerance for matrix indexing, reduction and helper tests.
const SCALAR_MANIFEST: &str = r#"
{
  "dims": [],
  "scalars": [
    {"name": "x", "dtype": "f32"},
    {"name": "y", "dtype": "f32"}
  ],
  "buffers": [
    {"name": "out", "dtype": "f32", "shape": [{"kind": "const", "value": 1}, {"kind": "const", "value": 1}], "access": "out"}
  ],
  "constraints": [],
  "outputs": [{"target": "out", "function": "f"}],
  "numerics": {
    "mode": "exact_algebraic",
    "min_acc_dtype": "f32",
    "require_finite": true,
    "default_tolerance": {"kind": "bounded", "abs_tol": 0.0, "rel_tol": 0.0, "scale": "exact"}
  }
}
"#;

const INTEGER_MANIFEST: &str = r#"
{
  "dims": [],
  "scalars": [
    {"name": "x", "dtype": "i32"},
    {"name": "y", "dtype": "i32"}
  ],
  "buffers": [
    {"name": "out", "dtype": "i32", "shape": [{"kind": "const", "value": 1}, {"kind": "const", "value": 1}], "access": "out"}
  ],
  "constraints": [],
  "outputs": [{"target": "out", "function": "f"}],
  "numerics": {
    "mode": "exact_bitwise",
    "min_acc_dtype": "f32",
    "require_finite": true,
    "default_tolerance": {"kind": "exact_bits"}
  }
}
"#;

const MATRIX_MANIFEST: &str = r#"
{
  "dims": [
    {"name": "m", "min": 1, "max": 64, "multiple_of": 1},
    {"name": "n", "min": 1, "max": 64, "multiple_of": 1},
    {"name": "k", "min": 1, "max": 64, "multiple_of": 1}
  ],
  "scalars": [],
  "buffers": [
    {"name": "a", "dtype": "f32", "shape": [{"kind": "dim", "dim": "m"}, {"kind": "dim", "dim": "k"}], "access": "in"},
    {"name": "b", "dtype": "f32", "shape": [{"kind": "dim", "dim": "n"}, {"kind": "dim", "dim": "k"}], "access": "in"},
    {"name": "c", "dtype": "f32", "shape": [{"kind": "dim", "dim": "m"}, {"kind": "dim", "dim": "n"}], "access": "out"}
  ],
  "constraints": [],
  "outputs": [{"target": "c", "function": "f"}],
  "numerics": {
    "mode": "exact_algebraic",
    "min_acc_dtype": "f32",
    "require_finite": true,
    "default_tolerance": {"kind": "bounded", "abs_tol": 0.0, "rel_tol": 0.0, "scale": "exact"}
  }
}
"#;

// De Bruijn `Local(depth)` convention: depth 0 is the innermost binder. `fold` and `scan` both
// lower to the same `Expr::Fold` node here, so the test asserts their projected bodies are equal.
// Outer lets bind `n` then `base`; `init` is evaluated before callback binders, `hi` references `n`
// at depth 1, and inside the step `k` is depth 0 while evaluating `let term = a[k]`. After binding
// `term`, the condition sees `term` at depth 0, `k` at 1, `acc` at 2, `base` at 3 and `n` at 4.
// Every depth and operation order is pinned exactly in the JSON assertions.
#[test]
fn fold_scan_and_let_binder_depths_are_exact() -> TestResult {
    let manifest = manifest_from_json(
        r#"
        {
          "dims": [{"name": "k", "min": 1, "max": 16, "multiple_of": 1}],
          "scalars": [],
          "buffers": [
            {"name": "a", "dtype": "f32", "shape": [{"kind": "const", "value": 1}, {"kind": "dim", "dim": "k"}], "access": "in"},
            {"name": "out_fold", "dtype": "f32", "shape": [{"kind": "const", "value": 1}, {"kind": "const", "value": 1}], "access": "out"},
            {"name": "out_scan", "dtype": "f32", "shape": [{"kind": "const", "value": 1}, {"kind": "const", "value": 1}], "access": "out"}
          ],
          "constraints": [],
          "outputs": [
            {"target": "out_fold", "function": "f_fold"},
            {"target": "out_scan", "function": "f_scan"}
          ],
          "numerics": {
            "mode": "exact_algebraic",
            "min_acc_dtype": "f32",
            "require_finite": true,
            "default_tolerance": {"kind": "bounded", "abs_tol": 0.0, "rel_tol": 0.0, "scale": "exact"}
          }
        }
        "#,
    )?;
    let source = r#"
        fn f_fold(a: &Matrix) -> f64 {
            let n = a.cols();
            let base = 1.5;
            fold(0..n, base, |acc, k| {
                let term = a[k];
                if k > 0 { acc + term } else { acc - term }
            })
        }

        fn f_scan(a: &Matrix) -> f64 {
            let n = a.cols();
            let base = 1.5;
            scan(0..n, base, |acc, k| {
                let term = a[k];
                if k > 0 { acc + term } else { acc - term }
            })
        }
    "#;
    let frozen = freeze_ok(source, &manifest)?;
    let value = frozen.to_json_value();
    let outputs = value["math"]["outputs"].as_array().ok_or("outputs")?;
    assert_eq!(outputs[0]["body"], outputs[1]["body"]);

    // Outer lets: n then base. Fold init is base (depth 0); lo is 0; hi is n (depth 1).
    let body = &outputs[0]["body"];
    assert_eq!(body["kind"], "let");
    assert_eq!(
        body["value"],
        json!({"kind": "length", "buf": 0, "axis": 1})
    );
    let body = &body["body"];
    assert_eq!(body["kind"], "let");
    assert_eq!(body["value"], json!({"kind": "real", "m": "3", "e": -1}));
    let fold = &body["body"];
    assert_eq!(fold["kind"], "fold");
    assert_eq!(fold["init"], json!({"kind": "local", "depth": 0}));
    assert_eq!(fold["lo"], json!({"kind": "int", "value": 0}));
    assert_eq!(fold["hi"], json!({"kind": "local", "depth": 1}));
    let step = &fold["step"];
    assert_eq!(step["kind"], "let");
    // term = a[k]: k is local depth 0 inside the callback after the local term binding?
    // Value is evaluated before term is bound, so k is depth 0 here.
    assert_eq!(
        step["value"],
        json!({"kind": "read", "buf": 0, "index": {"kind": "local", "depth": 0}})
    );
    let inner = &step["body"];
    assert_eq!(inner["kind"], "if");
    // After binding term: term=0, k=1, acc=2, base=3, n=4.
    assert_eq!(
        inner["cond"],
        json!({
            "kind": "binary",
            "op": "gt",
            "lhs": {"kind": "local", "depth": 1},
            "rhs": {"kind": "int", "value": 0}
        })
    );
    assert_eq!(
        inner["then"],
        json!({
            "kind": "binary",
            "op": "add",
            "lhs": {"kind": "local", "depth": 2},
            "rhs": {"kind": "local", "depth": 0}
        })
    );
    assert_eq!(
        inner["else"],
        json!({
            "kind": "binary",
            "op": "sub",
            "lhs": {"kind": "local", "depth": 2},
            "rhs": {"kind": "local", "depth": 0}
        })
    );
    Ok(())
}

// The ignored scalar argument is still evaluated. The matrix argument
// consumes no slot; the second scalar is under one Let, and the column
// initializer inside the helper is under a further row Let.
#[test]
fn nested_helper_keeps_strict_arguments_and_tuple_scopes() -> TestResult {
    let manifest = manifest_from_json(MATRIX_MANIFEST)?;
    let frozen = freeze_ok(
        r#"
        fn f(a: &Matrix) -> f64 {
            sum(0..a.rows(), |k| pick(a[k], a, k))
        }
        fn pick(unused: f64, a: &Matrix, pos: i64) -> f64 {
            a[(pos + 1, pos)]
        }
    "#,
        &manifest,
    )?;
    assert_eq!(
        frozen.to_json_value()["math"]["outputs"][0]["body"]["body"],
        json!({
            "kind": "let",
            "value": { "kind": "read", "buf": 0, "index": { "kind": "local", "depth": 0 } },
            "body": {
                "kind": "let",
                "value": { "kind": "local", "depth": 1 },
                "body": tuple_read(0, json!({
                    "kind": "binary", "op": "add",
                    "lhs": { "kind": "local", "depth": 0 },
                    "rhs": { "kind": "int", "value": 1 }
                }), json!({ "kind": "local", "depth": 1 }))
            }
        })
    );
    Ok(())
}

// A helper call lowers to nested `Expr::Let` bindings in source argument order (scale, shift,
// count), preserving call-by-value definedness and deterministic diagnostics; helper parameters
// then bind in reverse nesting depth (count=0, shift=1, scale=2). The test pins both the outer
// argument evaluation order and the depths inside the helper body (`scale * shift +
// to_real(count)`).
#[test]
fn helper_call_argument_lets_preserve_evaluation_order_and_depths() -> TestResult {
    let source = r#"
        fn f(x: f64, y: i64) -> f64 {
            let base = x + 1.0;
            helper(x, base, y)
        }

        fn helper(scale: f64, shift: f64, count: i64) -> f64 {
            scale * shift + to_real(count)
        }
    "#;
    let manifest = manifest_from_json(
        r#"
        {
          "dims": [],
          "scalars": [
            {"name": "x", "dtype": "f32"},
            {"name": "y", "dtype": "i32"}
          ],
          "buffers": [
            {"name": "out", "dtype": "f32", "shape": [{"kind": "const", "value": 1}, {"kind": "const", "value": 1}], "access": "out"}
          ],
          "constraints": [],
          "outputs": [{"target": "out", "function": "f"}],
          "numerics": {
            "mode": "exact_algebraic",
            "min_acc_dtype": "f32",
            "require_finite": true,
            "default_tolerance": {"kind": "bounded", "abs_tol": 0.0, "rel_tol": 0.0, "scale": "exact"}
          }
        }
        "#,
    )?;
    let frozen = freeze_ok(source, &manifest)?;
    let body = &frozen.to_json_value()["math"]["outputs"][0]["body"];
    assert_eq!(body["kind"], "let");
    assert_eq!(
        body["value"],
        json!({
            "kind": "binary",
            "op": "add",
            "lhs": {"kind": "scalar", "id": 0},
            "rhs": {"kind": "real", "m": "1", "e": 0}
        })
    );
    let call = &body["body"];
    assert_eq!(call["kind"], "let");
    assert_eq!(call["value"], json!({"kind": "scalar", "id": 0}));
    let second = &call["body"];
    assert_eq!(second["kind"], "let");
    assert_eq!(second["value"], json!({"kind": "local", "depth": 1}));
    let third = &second["body"];
    assert_eq!(third["kind"], "let");
    assert_eq!(third["value"], json!({"kind": "scalar", "id": 1}));
    let helper_body = &third["body"];
    // helper params scale, shift, count bind in order: count=0, shift=1, scale=2.
    assert_eq!(
        helper_body,
        &json!({
            "kind": "binary",
            "op": "add",
            "lhs": {
                "kind": "binary",
                "op": "mul",
                "lhs": {"kind": "local", "depth": 2},
                "rhs": {"kind": "local", "depth": 1}
            },
            "rhs": {
                "kind": "unary",
                "op": "to_real",
                "arg": {"kind": "local", "depth": 0}
            }
        })
    );
    Ok(())
}

// Check the JSON nesting of `abs(-x)` under `Expr::Cast` and `sqrt(exp(x))` under
// `Expr::Quantize`. The enclosing `from_bits_e4m3` call lowers to `Expr::Decode`,
// rendered with kind `from_bits` and source storage `e4m3`.
#[test]
fn cast_quantize_and_from_bits_lower_to_explicit_nodes() -> TestResult {
    let manifest = manifest_from_json(SCALAR_MANIFEST)?;
    let source = r#"
        fn f(x: f64) -> f64 {
            cast_bf16(abs(-x)) + from_bits_e4m3(quantize_e4m3(sqrt(exp(x))))
        }
    "#;
    let frozen = freeze_ok(source, &manifest)?;
    let body = &frozen.to_json_value()["math"]["outputs"][0]["body"];
    assert_eq!(
        body,
        &json!({
            "kind": "binary",
            "op": "add",
            "lhs": {
                "kind": "cast",
                "to": "bf16",
                "arg": {
                    "kind": "unary",
                    "op": "abs",
                    "arg": {
                        "kind": "unary",
                        "op": "neg",
                        "arg": {"kind": "scalar", "id": 0}
                    }
                }
            },
            "rhs": {
                "kind": "from_bits",
                "from": "e4m3",
                "bits": {
                    "kind": "quantize",
                    "to": "e4m3",
                    "arg": {
                        "kind": "unary",
                        "op": "sqrt",
                        "arg": {
                            "kind": "unary",
                            "op": "exp",
                            "arg": {"kind": "scalar", "id": 0}
                        }
                    }
                }
            }
        })
    );
    Ok(())
}

// Here the manifest decimals `±0.1` and `0.3` are the shortest round-trip decimals for
// their parsed binary64 values, but do not equal those values. Check the adjacent values
// outward for the range and downward for tolerances. The Rust literal `0.1` instead
// contributes its exact binary64 value, slightly above `1/10`, to the ideal expression.
#[test]
fn numeric_direction_rounds_bounds_outward_and_tolerances_inward() -> TestResult {
    let manifest = manifest_from_json(
        r#"
        {
          "dims": [],
          "scalars": [
            {"name": "x", "dtype": "f32", "value_range": {"min": -0.1, "max": 0.1}}
          ],
          "buffers": [
            {"name": "out", "dtype": "f32", "shape": [{"kind": "const", "value": 1}, {"kind": "const", "value": 1}], "access": "out"}
          ],
          "constraints": [],
          "outputs": [{"target": "out", "function": "f"}],
          "numerics": {
            "mode": "exact_algebraic",
            "min_acc_dtype": "f32",
            "require_finite": true,
            "default_tolerance": {"kind": "bounded", "abs_tol": 0.1, "rel_tol": 0.3, "scale": "exact"}
          }
        }
        "#,
    )?;
    let source = r#"
        fn f(x: f64, y: f64) -> f64 {
            if x < y { x - 0.1 } else { y / x }
        }
    "#;
    // Add y to the manifest scalars for this source.
    let mut manifest = manifest;
    manifest
        .scalars
        .push(verikernel_cli::math_frontend::ScalarSpec {
            name: "y".to_owned(),
            dtype: verikernel_cli::math_frontend::StorageSpec::F32,
            binds_dim: None,
            positive: false,
            value_range: None,
        });
    let frozen = freeze_ok(source, &manifest)?;
    let value = frozen.to_json_value();
    let range = &value["domain"]["scalars"][0]["value_range"];
    // Binary64 0.1 is 3602879701896397 * 2^-55. Pin the adjacent dyadics
    // independently of the frontend conversion helpers.
    assert_eq!(range["lo"], dy(-7_205_759_403_792_795, -56));
    assert_eq!(range["hi"], dy(7_205_759_403_792_795, -56));
    let tol = &value["numerics"]["default_tolerance"];
    assert_eq!(tol["abs_tol"], dy(7_205_759_403_792_793, -56));
    assert_eq!(tol["rel_tol"], dy(2_702_159_776_422_297, -53));

    let body = &value["math"]["outputs"][0]["body"];
    assert_eq!(body["kind"], "if");
    assert_eq!(
        body["cond"],
        json!({
            "kind": "binary",
            "op": "lt",
            "lhs": {"kind": "scalar", "id": 0},
            "rhs": {"kind": "scalar", "id": 1}
        })
    );
    assert_eq!(
        body["then"],
        json!({
            "kind": "binary",
            "op": "sub",
            "lhs": {"kind": "scalar", "id": 0},
            "rhs": {"kind": "real", "m": "3602879701896397", "e": -55}
        })
    );
    assert_eq!(
        body["else"],
        json!({
            "kind": "binary",
            "op": "div",
            "lhs": {"kind": "scalar", "id": 1},
            "rhs": {"kind": "scalar", "id": 0}
        })
    );
    Ok(())
}

// Integer storage requires exact-bit output policy: `INTEGER_MANIFEST` uses exact-bitwise mode
// and `default_tolerance: exact_bits`. Source integer division is rejected elsewhere, so explicit
// whitelisted `floor_div` and `floor_mod` lower to `BinaryOp::FloorDiv` and `BinaryOp::Mod`;
// operand order is preserved in each node.
#[test]
fn integer_output_requires_exact_bits_and_floor_ops_keep_order() -> TestResult {
    let manifest = manifest_from_json(INTEGER_MANIFEST)?;
    let source = r#"
        fn f(x: i64, y: i64) -> i64 {
            floor_div(x, y) + floor_mod(y, x)
        }
    "#;
    let frozen = freeze_ok(source, &manifest)?;
    let body = &frozen.to_json_value()["math"]["outputs"][0]["body"];
    assert_eq!(
        body,
        &json!({
            "kind": "binary",
            "op": "add",
            "lhs": {
                "kind": "binary",
                "op": "floor_div",
                "lhs": {"kind": "scalar", "id": 0},
                "rhs": {"kind": "scalar", "id": 1}
            },
            "rhs": {
                "kind": "binary",
                "op": "mod",
                "lhs": {"kind": "scalar", "id": 1},
                "rhs": {"kind": "scalar", "id": 0}
            }
        })
    );
    Ok(())
}

// A constraint helper lowers to a structured `Expr` over a buffer length and scalar, and a shape
// alias `let rows = a.rows() + 1` lowers to `Expr::Let` while `Matrix::from_fn` structurally
// matches the declared output shape `Extent::Add(Dim(m), Const(1))`. Shape matching compares the
// expression structure, not runtime values.
#[test]
fn constraint_expression_and_shape_alias_are_structured() -> TestResult {
    let manifest = manifest_from_json(
        r#"
        {
          "dims": [{"name": "m", "min": 1, "max": 8, "multiple_of": 1}],
          "scalars": [{"name": "index", "dtype": "i32"}],
          "buffers": [
            {"name": "a", "dtype": "f32", "shape": [{"kind": "dim", "dim": "m"}, {"kind": "const", "value": 1}], "access": "in"},
            {"name": "b", "dtype": "f32", "shape": [{"kind": "const", "value": 1}, {"kind": "const", "value": 1}], "access": "in"},
            {"name": "out", "dtype": "f32", "shape": [{"kind": "add", "lhs": {"kind": "dim", "dim": "m"}, "rhs": {"kind": "const", "value": 1}}, {"kind": "const", "value": 1}], "access": "out"}
          ],
          "constraints": ["check"],
          "outputs": [{"target": "out", "function": "f"}],
          "numerics": {
            "mode": "exact_algebraic",
            "min_acc_dtype": "f32",
            "require_finite": true,
            "default_tolerance": {"kind": "bounded", "abs_tol": 0.0, "rel_tol": 0.0, "scale": "exact"}
          }
        }
        "#,
    )?;
    let source = r#"
        fn check(a: &Matrix, index: i64) -> bool {
            a.rows() > index
        }

        fn f(a: &Matrix, b: &Matrix) -> Matrix {
            let rows = a.rows() + 1;
            Matrix::from_fn([rows, b.rows()], |i, j| a[(i, 0)] * b[(0, j)])
        }
    "#;
    let _ = manifest;
    let manifest = manifest_from_json(
        r#"
        {
          "dims": [{"name": "m", "min": 1, "max": 8, "multiple_of": 1}],
          "scalars": [{"name": "index", "dtype": "i32"}],
          "buffers": [
            {"name": "a", "dtype": "f32", "shape": [{"kind": "dim", "dim": "m"}, {"kind": "const", "value": 1}], "access": "in"},
            {"name": "b", "dtype": "f32", "shape": [{"kind": "const", "value": 1}, {"kind": "const", "value": 1}], "access": "in"},
            {"name": "out", "dtype": "f32", "shape": [{"kind": "add", "lhs": {"kind": "dim", "dim": "m"}, "rhs": {"kind": "const", "value": 1}}, {"kind": "const", "value": 1}], "access": "out"}
          ],
          "constraints": ["check"],
          "outputs": [{"target": "out", "function": "f"}],
          "numerics": {
            "mode": "exact_algebraic",
            "min_acc_dtype": "f32",
            "require_finite": true,
            "default_tolerance": {"kind": "bounded", "abs_tol": 0.0, "rel_tol": 0.0, "scale": "exact"}
          }
        }
        "#,
    )?;
    let frozen = freeze_ok(source, &manifest)?;
    let value = frozen.to_json_value();
    assert_eq!(
        value["domain"]["constraints"][0],
        json!({
            "kind": "binary",
            "op": "gt",
            "lhs": {"kind": "length", "buf": 0, "axis": 0},
            "rhs": {"kind": "scalar", "id": 0}
        })
    );
    // The shape alias `a.rows() + 1` lowers to a Let binding while matching the output extent.
    let body = &value["math"]["outputs"][0]["body"];
    assert_eq!(body["kind"], "let");
    assert_eq!(
        body["value"],
        json!({
            "kind": "binary",
            "op": "add",
            "lhs": {"kind": "length", "buf": 0, "axis": 0},
            "rhs": {"kind": "int", "value": 1}
        })
    );
    assert_eq!(body["body"]["kind"], "binary");
    assert_eq!(body["body"]["op"], "mul");
    Ok(())
}

// `&[f64]` is the narrow rank-one slice form: it requires a read-only rank-one F32 input buffer
// and indexing only by an unsuffixed integer literal in `i64` range. Rejections cover mutable
// references, `f32` slices, array references, `&Matrix` mismatch, tuple/suffixed/negative/float
// indices, cfg attributes on literals, out-of-range integers, shape-rank or dtype mismatch on the
// bound buffer, and passing a slice to a `&Matrix` helper; a matching `&[f64]` helper succeeds.
#[test]
fn slice_binding_requires_read_only_rank_one_f32_and_literal_indexing() -> TestResult {
    let manifest = manifest_from_json(COPY_MANIFEST)?;
    for (input, needle) in [
        ("&mut [f64]", "mutable reference"),
        ("&[f32]", "allowed as reference types"),
        ("&[f64; 1]", "allowed as reference types"),
        ("&Matrix", "must have exactly two axes"),
    ] {
        assert_rejected(&COPY_SOURCE.replace("&[f64]", input), &manifest, needle);
    }
    for index in ["(0, 0)", "0i64", "-1", "0.0"] {
        assert_rejected(
            &COPY_SOURCE.replace("x[0]", &format!("x[{index}]")),
            &manifest,
            "slice indexing requires an unsuffixed integer literal",
        );
    }
    assert_rejected(
        &COPY_SOURCE.replace("x[0]", "x[#[cfg(any())] 0]"),
        &manifest,
        "attributes on literal",
    );
    assert_rejected(
        &COPY_SOURCE.replace("x[0]", "x[9223372036854775808]"),
        &manifest,
        "outside the supported `i64` range",
    );
    assert_rejected(
        &COPY_SOURCE.replace("x[0]", "to_real(x.rows())"),
        &manifest,
        "requires a matrix",
    );
    assert_rejected(
        "fn first(a: &Matrix) -> f64 { a[0] } fn copy(x: &[f64]) -> f64 { first(x) }",
        &manifest,
        "expects borrowed matrix",
    );
    freeze_ok(
        "fn first(a: &[f64]) -> f64 { a[0] } fn copy(x: &[f64]) -> f64 { first(x) }",
        &manifest,
    )?;
    let mut wrong_rank = manifest.clone();
    wrong_rank.buffers[0]
        .shape
        .push(ExtentSpec::Const { value: 1 });
    let mut wrong_dtype = manifest.clone();
    wrong_dtype.buffers[0].dtype = StorageSpec::F16;
    for invalid in [wrong_rank, wrong_dtype] {
        assert_rejected(COPY_SOURCE, &invalid, "read-only rank-one F32 input");
    }
    let mut writable = manifest;
    writable.buffers[1].access = AccessSpec::InOut;
    assert_rejected(
        "fn copy(y: &[f64]) -> f64 { y[0] }",
        &writable,
        "read-only rank-one F32 input",
    );
    Ok(())
}

// `ValueSort` distinguishes `Matrix`, `&Matrix`, `&[f64]`, `Bool`, `Int` and `Real` so helper
// parameter and output sorts must match exactly (no implicit borrow/deref or boolean/real
// coercion). The test checks a bool output body rejects a real expression, owned/borrowed matrix
// helper mismatches in both directions, and the matching owned-matrix helper succeeds.
#[test]
fn scalar_output_and_matrix_helpers_must_match_declared_types() -> TestResult {
    let scalar = manifest_from_json(SCALAR_MANIFEST)?;
    assert_rejected(
        "fn f(x: f64) -> bool { x }",
        &scalar,
        "body expects boolean (`bool`), found real (`f64`)",
    );
    let matrix = manifest_from_json(MATRIX_MANIFEST)?;
    assert_rejected(
        "fn h(m: Matrix) -> f64 { m[0] } fn f(a: &Matrix) -> f64 { h(a) }",
        &matrix,
        "expects matrix (`Matrix`), found borrowed matrix (`&Matrix`)",
    );
    assert_rejected(
        "fn h(m: &Matrix) -> f64 { m[0] } fn f(a: Matrix) -> f64 { h(a) }",
        &matrix,
        "expects borrowed matrix (`&Matrix`), found matrix (`Matrix`)",
    );
    freeze_ok(
        "fn h(m: Matrix) -> f64 { m[0] } fn f(a: Matrix) -> f64 { h(a) }",
        &matrix,
    )?;
    Ok(())
}

// `Matrix::from_fn` matches shape expressions structurally: constants, row or column queries,
// local shape aliases, sums and products. Here we check only constants: attributes on the
// literal or its parentheses are rejected, and the literal for 2^63 fits the manifest's
// `u64` extent but not the required source `i64`.
#[test]
fn from_fn_dimensions_reject_attributes_and_out_of_range_literals() -> TestResult {
    let mut manifest = manifest_from_json(SCALAR_MANIFEST)?;
    for dimension in ["#[cfg(any())] 1", "#[cfg(any())] (1)", "(#[cfg(any())] 1)"] {
        let source = format!("fn f() -> Matrix {{ Matrix::from_fn([{dimension}, 1], |i,j| 0.0) }}");
        assert_rejected(
            &source,
            &manifest,
            "dimension expression must be an integer constant",
        );
    }
    manifest.buffers[0].shape[0] = ExtentSpec::Const { value: 1 << 63 };
    assert_rejected(
        "fn f() -> Matrix { Matrix::from_fn([9223372036854775808i64, 1], |i,j| 0.0) }",
        &manifest,
        "dimension expression must be an integer constant",
    );
    Ok(())
}

// Check one diagnostic substring per case across syntax, binding, typing and shape checks.
// Repeated sources check independent diagnostics within body translation: wrong `sum` arity
// and an unknown call target, or wrong callback arity and a recursive call.
#[test]
fn ambiguous_and_unsupported_source_is_rejected() -> TestResult {
    let scalar = manifest_from_json(SCALAR_MANIFEST)?;
    let integer = manifest_from_json(INTEGER_MANIFEST)?;
    let matrix = manifest_from_json(MATRIX_MANIFEST)?;
    let cases: Vec<(&str, &Manifest, &str)> = vec![
        (
            "fn f(x: f64, y: f64) -> f64 { let x = 1.0; x }",
            &scalar,
            "shadows a visible binding",
        ),
        (
            "fn f(x: f64, y: f64) -> f64 { let abs = 1.0; abs }",
            &scalar,
            "shadows a whitelisted primitive name",
        ),
        (
            "const N: i64 = 1; fn f(x: f64, y: f64) -> f64 { x }",
            &scalar,
            "unsupported top-level item `const` item",
        ),
        (
            "fn f(x: f64, y: f64) -> f64 { missing }",
            &scalar,
            "unbound identifier `missing`",
        ),
        (
            "fn f(x: f64, y: f64) -> f64 { missing(x) }",
            &scalar,
            "unknown call target `missing`",
        ),
        (
            "fn f(x: f64, y: f64) -> f64 { let mut z = x; z }",
            &scalar,
            "mutable bindings (`mut`) are unsupported",
        ),
        (
            "fn f(x: f64, y: f64) -> f64 { x = y }",
            &scalar,
            "unsupported expression: assignment",
        ),
        (
            "fn f(x: f64, y: f64) -> f64 { if x > y { x } }",
            &scalar,
            "must have an `else` branch",
        ),
        (
            "fn f(x: f64, y: f64) -> f64 { if let true = x > y { x } else { y } }",
            &scalar,
            "`if let` pattern conditions are unsupported",
        ),
        (
            "fn f(x: f64, y: f64) -> f64 { x as i64 }",
            &scalar,
            "`as` casts are unsupported",
        ),
        (
            "fn f(x: f64, y: f64) -> f64 { let g = |z| z; g(1.0) }",
            &scalar,
            "closure expressions are only allowed as callbacks",
        ),
        (
            "fn f(x: f64, y: f64) -> f64 { if (x > y) & (x > 0.0) { x } else { y } }",
            &scalar,
            "binary operator `&` is unsupported",
        ),
        (
            "fn f(x: f64, y: f64) -> f64 { if (x > y) + (x > 0.0) > 0.0 { x } else { y } }",
            &scalar,
            "does not accept boolean (`bool`) and boolean (`bool`)",
        ),
        (
            "fn f(x: f64, y: f64) -> f64 { return x }",
            &scalar,
            "`return` expression",
        ),
        (
            "fn f(x: f64, y: f64) -> f64 { match x { _ => x } }",
            &scalar,
            "`match` expression",
        ),
        (
            "fn f(x: f64, y: f64) -> f64 { std::f64::consts::PI }",
            &scalar,
            "unsupported path expression",
        ),
        (
            "fn f(x: f64, y: f64) -> f64 { x.max(y) }",
            &scalar,
            "not in the whitelist",
        ),
        (
            "fn f(x: f64, y: f64) -> f64 { [x, y] }",
            &scalar,
            "array literals are only allowed",
        ),
        (
            "fn f(x: f64, y: f64) -> f64 { (x, y) }",
            &scalar,
            "tuple expressions are only allowed",
        ),
        (
            "fn f(x: f64, y: f64) -> f64 { 1.0f32 }",
            &scalar,
            "unsupported float literal suffix `f32`",
        ),
        (
            "fn f(x: f64, y: f64) -> f64 { to_real(1u64) }",
            &scalar,
            "unsupported integer literal suffix `u64`",
        ),
        (
            "fn f(x: f64, y: f64) -> f64 { to_real(0b10f64) }",
            &scalar,
            "nondecimal integer literal cannot use the `f64` suffix",
        ),
        (
            "fn f(x: f64, x: f64) -> f64 { x }",
            &scalar,
            "duplicate binding `x` in parameter list",
        ),
        (
            "fn abs(x: f64, y: f64) -> f64 { x }",
            &scalar,
            "collides with a whitelisted primitive",
        ),
        (
            "fn f(x: f64, y: f64) -> f64 { x }\nfn f(x: f64, y: f64) -> f64 { y }",
            &scalar,
            "duplicate function name `f`",
        ),
        (
            "fn f(x: i64, y: i64) -> i64 { x / y }",
            &integer,
            "integer `/` is ambiguous with mathematical floor division",
        ),
        (
            "fn f(x: i64, y: i64) -> i64 { x % y }",
            &integer,
            "binary operator `%` is unsupported",
        ),
        (
            "fn f(x: i64, y: i64) -> i64 { !x }",
            &integer,
            "unary operator `!` requires a boolean operand",
        ),
        (
            "fn f(x: i64, y: i64) -> i64 { x + 1.0 }",
            &integer,
            "does not accept integer (`i64`) and real (`f64`) operands",
        ),
        (
            "fn f(a: &Matrix, b: &Matrix) -> f64 { sum(0..a.cols()) }",
            &matrix,
            "`sum` expects 2 arguments",
        ),
        (
            "fn f(a: &Matrix, b: &Matrix) -> f64 { sum(0..missing(a)) }",
            &matrix,
            "`sum` expects 2 arguments",
        ),
        (
            "fn f(a: &Matrix, b: &Matrix) -> f64 { sum(0..missing(a)) }",
            &matrix,
            "unknown call target `missing`",
        ),
        (
            "fn f(a: &Matrix, b: &Matrix) -> f64 { sum(0..a.cols(), |k, z| f(a, b)) }",
            &matrix,
            "expects 1 parameter(s), got 2",
        ),
        (
            "fn f(a: &Matrix, b: &Matrix) -> f64 { sum(0..a.cols(), |k, z| f(a, b)) }",
            &matrix,
            "recursive call cycle",
        ),
        (
            "fn f(a: &Matrix, b: &Matrix) -> Matrix { Matrix::from_fn([a.rows(), a.rows()], |i, j| 0.0) }",
            &matrix,
            "does not match the declared output buffer shape",
        ),
        (
            "fn f(a: &Matrix, b: &Matrix) -> Matrix { Matrix::from_fn([a.rows(), b.rows() - 1], |i, j| 0.0) }",
            &matrix,
            "dimension expression must be an integer constant",
        ),
        (
            "fn f(a: &Matrix, b: &Matrix) -> Matrix { from_fn([a.rows(), b.rows()], |i, j| 0.0) }",
            &matrix,
            "unqualified `from_fn` is unsupported",
        ),
        (
            "fn f(a: &Matrix, b: &Matrix) -> f64 { let m = Matrix::from_fn([a.rows(), b.rows()], |i, j| 0.0); 0.0 }",
            &matrix,
            "only allowed as the tail of a Matrix-returning output function",
        ),
        (
            "fn f(a: &Matrix, b: &Matrix) -> f64 { a.sum() }",
            &matrix,
            "not in the whitelist",
        ),
        (
            "fn f(a: &Matrix, b: &Matrix) -> f64 { a[(0,)] }",
            &matrix,
            "matrix index tuple must contain exactly two index expressions",
        ),
        (
            "fn f(a: &Matrix, b: &Matrix) -> f64 { a[1.0] }",
            &matrix,
            "matrix index expects an integer index scalar, found real (`f64`)",
        ),
        (
            "fn f(a: &Matrix, b: &Matrix) -> f64 { a.rows }",
            &matrix,
            "unsupported expression: field access",
        ),
        (
            "fn f(a: &Matrix, b: &Matrix) -> Matrix { Matrix::from_fn([a.rows(), b.rows()], |i, j| c[(i, j)]) }",
            &matrix,
            "unbound identifier `c`",
        ),
        (
            "fn f(a: &Matrix, b: &Matrix) -> f64 { f(a, b) }",
            &matrix,
            "recursive call cycle involving `f`",
        ),
        (
            "fn f(a: &Matrix, b: &Matrix) -> f64 { sum(0..a.cols(), move |k| 1.0) }",
            &matrix,
            "`move` closures are unsupported",
        ),
        (
            "fn f(a: &Matrix, b: &Matrix) -> f64 { sum(0..a.cols(), |k: f64| 1.0) }",
            &matrix,
            "callback parameter expects integer (`i64`), found real (`f64`)",
        ),
        (
            "fn f(a: &Matrix, b: &Matrix) -> f64 { fold(0..a.cols(), 0.0, |acc: i64, k| 1.0) }",
            &matrix,
            "callback parameter expects real (`f64`), found integer (`i64`)",
        ),
        (
            "fn f(a: &Matrix, b: &Matrix) -> f64 { sum(0..=a.cols(), |k| 1.0) }",
            &matrix,
            "half-open `start..end`",
        ),
        (
            "fn f(a: &Matrix, b: &Matrix) -> f64 { sum(..a.cols(), |k| 1.0) }",
            &matrix,
            "must specify both bounds",
        ),
        (
            "fn f(a: &Matrix, b: &Matrix) -> f64 { for k in 0..a.cols() { } }",
            &matrix,
            "`for` loop",
        ),
        (
            "fn r#match(x: f64, y: f64) -> f64 { x }",
            &scalar,
            "raw identifier `r#match` is unsupported",
        ),
        (
            "fn f(a: &Matrix, b: &Matrix) -> f64 { 1.0 }\nfn unused() -> f64 { 2.0 }",
            &matrix,
            "is not reachable from any manifest output or constraint",
        ),
        (
            "fn f(a: &Matrix, b: &Matrix) -> i64 { 1 }",
            &matrix,
            "requires real (`f64`)",
        ),
        (
            "fn f(a: &Matrix, b: &Matrix, z: f64) -> f64 { 1.0 }",
            &matrix,
            "parameter `z` is not declared as a manifest scalar",
        ),
    ];
    for (source, manifest, needle) in cases {
        assert_rejected(source, manifest, needle);
    }
    // A read of a write-only buffer is rejected even when the output shape matches.
    assert_rejected(
        "fn f(a: &Matrix, b: &Matrix, c: &Matrix) -> Matrix { Matrix::from_fn([a.rows(), b.rows()], |i, j| c[(i, j)]) }",
        &matrix,
        "is write-only and cannot be read",
    );
    Ok(())
}

// Manifest-level rejection helpers pass an empty source: `freeze_op_spec` calls
// `prepare_manifest` before parsing Rust syntax, so manifest declaration errors surface without
// constructing a valid program. The JSON variant additionally exercises `serde_json` decoding
// before manifest validation.
fn assert_manifest_rejected(manifest: &Manifest, needle: &str) {
    let found: Vec<String> = match freeze_op_spec("", manifest) {
        Ok(_) => Vec::new(),
        Err(errors) => errors.iter().map(ToString::to_string).collect(),
    };
    assert!(
        found.iter().any(|error| error.contains(needle)),
        "expected manifest error containing `{needle}`, got:\n{found:#?}"
    );
}

fn assert_manifest_json_rejected(raw: &str, needle: &str) {
    let found: Vec<String> = match freeze_op_spec_json("", raw) {
        Ok(_) => Vec::new(),
        Err(errors) => errors.iter().map(ToString::to_string).collect(),
    };
    assert!(
        found.iter().any(|error| error.contains(needle)),
        "expected manifest JSON error containing `{needle}`, got:\n{found:#?}"
    );
}

// Internally tagged unit-like struct variants (`Unique {}`, `ExactBits {}`) use empty structs so
// `#[serde(deny_unknown_fields)]` rejects payload fields that would otherwise be ignored; this
// pins rejection of `{"kind":"unique","value":-1}` and `{"kind":"exact_bits","abs_tol":1}`.
#[test]
fn tagged_unique_and_exact_bits_reject_extra_fields() -> TestResult {
    let mut manifest: Value = serde_json::from_str(FEATURE_MANIFEST)?;
    manifest["buffers"][3]["elem_invariant"] = json!({"kind": "unique", "value": -1});
    assert_manifest_json_rejected(&manifest.to_string(), "unknown field `value`");
    let mut manifest: Value = serde_json::from_str(FEATURE_MANIFEST)?;
    manifest["numerics"]["output_tolerance"][0]["policy"] =
        json!({"kind": "exact_bits", "abs_tol": 1});
    assert_manifest_json_rejected(&manifest.to_string(), "unknown field `abs_tol`");
    Ok(())
}

// Check rejection and a diagnostic substring for representative manifest schema and
// declaration errors, including zero divisors and duplicate tolerance overrides.
#[test]
fn malformed_manifest_is_rejected_before_lowering() -> TestResult {
    let base = manifest_from_json(MATRIX_MANIFEST)?;
    assert_manifest_json_rejected("{", "invalid manifest JSON");
    assert_manifest_json_rejected(
        r#"{"dims": [], "scalars": [], "buffers": [], "outputs": [], "numerics": {}}"#,
        "missing field",
    );
    let mut unknown = MATRIX_MANIFEST.to_owned();
    unknown = unknown.replace("\"dims\": [", "\"unknown\": true, \"dims\": [");
    assert_manifest_json_rejected(&unknown, "unknown field");

    let mut duplicate_dim = base.clone();
    duplicate_dim.dims[1].name = duplicate_dim.dims[0].name.clone();
    assert_manifest_rejected(&duplicate_dim, "duplicate dimension name");

    let mut bad_bounds = base.clone();
    bad_bounds.dims[0].min = 100;
    assert_manifest_rejected(&bad_bounds, "minimum 100 exceeds maximum");
    let mut zero_multiple = base.clone();
    zero_multiple.dims[0].multiple_of = 0;
    assert_manifest_rejected(&zero_multiple, "requires positive `multiple_of`");

    let mut bad_scalar_bind = base.clone();
    bad_scalar_bind
        .scalars
        .push(verikernel_cli::math_frontend::ScalarSpec {
            name: "z".to_owned(),
            dtype: verikernel_cli::math_frontend::StorageSpec::F32,
            binds_dim: Some("m".to_owned()),
            positive: false,
            value_range: None,
        });
    assert_manifest_rejected(&bad_scalar_bind, "has non-integer dtype");

    let mut bad_range = base.clone();
    bad_range.buffers[0].value_range = Some(verikernel_cli::math_frontend::RangeSpec {
        min: 2.0,
        max: -2.0,
    });
    assert_manifest_rejected(&bad_range, "exceeds maximum");
    let mut range_on_out = base.clone();
    range_on_out.buffers[2].value_range =
        Some(verikernel_cli::math_frontend::RangeSpec { min: 0.0, max: 1.0 });
    assert_manifest_rejected(
        &range_on_out,
        "value_range is allowed only on input or in-out",
    );

    let mut duplicate_name = base.clone();
    duplicate_name.buffers[1].name = duplicate_name.buffers[0].name.clone();
    assert_manifest_rejected(&duplicate_name, "duplicate name");
    let mut cross_name = base.clone();
    cross_name
        .scalars
        .push(verikernel_cli::math_frontend::ScalarSpec {
            name: "a".to_owned(),
            dtype: verikernel_cli::math_frontend::StorageSpec::F32,
            binds_dim: None,
            positive: false,
            value_range: None,
        });
    assert_manifest_rejected(&cross_name, "duplicate name");

    let mut unknown_dim = base.clone();
    unknown_dim.buffers[0].shape[0] = verikernel_cli::math_frontend::ExtentSpec::Dim {
        dim: "missing".to_owned(),
    };
    assert_manifest_rejected(&unknown_dim, "unknown dimension `missing`");
    let mut zero_div = base.clone();
    zero_div.buffers[0].shape[0] = verikernel_cli::math_frontend::ExtentSpec::Div {
        dim: "m".to_owned(),
        divisor: 0,
    };
    assert_manifest_rejected(&zero_div, "divisor must be positive");
    let mut inexact_div = base.clone();
    inexact_div.dims[0].multiple_of = 1;
    inexact_div.dims[0].min = 1;
    inexact_div.dims[0].max = 64;
    inexact_div.buffers[0].shape[0] = verikernel_cli::math_frontend::ExtentSpec::Div {
        dim: "m".to_owned(),
        divisor: 2,
    };
    assert_manifest_rejected(&inexact_div, "exact division by 2 is not guaranteed");

    let mut bad_invariant = base.clone();
    bad_invariant.buffers[0].elem_invariant =
        Some(verikernel_cli::math_frontend::UniquenessSpec::Unique {});
    assert_manifest_rejected(
        &bad_invariant,
        "elem_invariant requires a read-only integer buffer",
    );
    let mut bad_sentinel = base.clone();
    let mut small_integer = base.buffers[0].clone();
    small_integer.dtype = verikernel_cli::math_frontend::StorageSpec::U8;
    small_integer.elem_invariant =
        Some(verikernel_cli::math_frontend::UniquenessSpec::UniqueExcept { value: 300 });
    bad_sentinel.buffers[0] = small_integer;
    assert_manifest_rejected(
        &bad_sentinel,
        "uniqueness sentinel 300 is not representable",
    );

    let mut protected_out = base.clone();
    protected_out.buffers[2].null_slot_protected = true;
    assert_manifest_rejected(
        &protected_out,
        "null_slot_protected is allowed only on in-out",
    );
    let mut reserved_name = base.clone();
    reserved_name.buffers[0].name = "sum".to_owned();
    assert_manifest_rejected(&reserved_name, "collides with a whitelisted primitive");

    let mut missing_output = base.clone();
    missing_output.buffers[1].access = verikernel_cli::math_frontend::AccessSpec::Out;
    assert_manifest_rejected(&missing_output, "has no output definition");
    let mut bad_output_target = base.clone();
    bad_output_target.outputs[0].target = "missing".to_owned();
    assert_manifest_rejected(&bad_output_target, "unknown output buffer `missing`");
    let mut duplicate_output = base.clone();
    duplicate_output
        .outputs
        .push(verikernel_cli::math_frontend::OutputSpec {
            target: "c".to_owned(),
            function: "f".to_owned(),
        });
    assert_manifest_rejected(&duplicate_output, "duplicate output definition");
    let mut no_outputs = base.clone();
    no_outputs.outputs.clear();
    assert_manifest_rejected(&no_outputs, "at least one output definition is required");

    let mut bad_acc = base.clone();
    bad_acc.numerics.min_acc_dtype = verikernel_cli::math_frontend::StorageSpec::U8;
    assert_manifest_rejected(&bad_acc, "must be F16, Bf16, or F32");
    let mut bad_tolerance = base.clone();
    bad_tolerance.numerics.default_tolerance =
        verikernel_cli::math_frontend::ToleranceSpec::Bounded {
            abs_tol: -0.5,
            rel_tol: 0.0,
            scale: verikernel_cli::math_frontend::ScaleSpec::Exact,
        };
    assert_manifest_rejected(&bad_tolerance, "finite and nonnegative");
    let mut mode_mismatch = base.clone();
    mode_mismatch.numerics.mode = verikernel_cli::math_frontend::ModeSpec::ExactBitwise;
    assert_manifest_rejected(&mode_mismatch, "incompatible with mode");

    let mut bounded_integer = base.clone();
    bounded_integer.buffers[2].dtype = verikernel_cli::math_frontend::StorageSpec::U32;
    bounded_integer.numerics.default_tolerance =
        verikernel_cli::math_frontend::ToleranceSpec::Bounded {
            abs_tol: 0.0,
            rel_tol: 0.0,
            scale: verikernel_cli::math_frontend::ScaleSpec::Exact,
        };
    assert_manifest_rejected(&bounded_integer, "requires a compatible explicit tolerance");
    let mut override_on_input = base.clone();
    override_on_input.numerics.output_tolerance.push(
        verikernel_cli::math_frontend::OutputToleranceSpec {
            buffer: "a".to_owned(),
            policy: verikernel_cli::math_frontend::ToleranceSpec::ExactBits {},
        },
    );
    assert_manifest_rejected(&override_on_input, "must target an out or in-out buffer");
    let mut duplicate_override = base.clone();
    duplicate_override.numerics.output_tolerance = vec![
        verikernel_cli::math_frontend::OutputToleranceSpec {
            buffer: "c".to_owned(),
            policy: verikernel_cli::math_frontend::ToleranceSpec::ExactBits {},
        },
        verikernel_cli::math_frontend::OutputToleranceSpec {
            buffer: "c".to_owned(),
            policy: verikernel_cli::math_frontend::ToleranceSpec::ExactBits {},
        },
    ];
    assert_manifest_rejected(&duplicate_override, "duplicate output tolerance override");
    Ok(())
}

// The frontend keeps error classes distinct and deterministic: malformed Rust source yields a
// `Rust syntax error` diagnostic from `syn`, while malformed manifest JSON yields an
// `invalid manifest JSON` diagnostic from `serde_json` before Rust parsing.
#[test]
fn malformed_rust_and_missing_manifest_fields_are_separate_errors() -> TestResult {
    let manifest = manifest_from_json(SCALAR_MANIFEST)?;
    let syntax = freeze_op_spec("fn broken(a: &Matrix -> f64 { x }", &manifest)
        .err()
        .ok_or("expected syntax error")?;
    assert!(
        syntax
            .iter()
            .any(|error| error.to_string().contains("Rust syntax error"))
    );
    let without_dims = SCALAR_MANIFEST.replace("\"dims\": [],", "");
    let missing = freeze_op_spec_json("", &without_dims)
        .err()
        .ok_or("expected manifest error")?;
    assert!(
        missing
            .iter()
            .any(|error| error.to_string().contains("invalid manifest JSON"))
    );
    Ok(())
}

// Valid Rust (checked by `rustc_accepts` below) that the frontend still rejects: mutable local
// bindings, mutation and `loop`/`break`, plus a local named `sum` shadowing a whitelisted
// primitive. These are intentional subset exclusions, not syntax errors.
const NEGATIVE_BUT_VALID_RUST: &str = r#"
fn f(a: &Matrix, b: &Matrix) -> Matrix {
    let mut rows = a.rows();
    rows += 1;
    Matrix::from_fn([a.rows(), b.rows()], |i, j| {
        let sum = 0.0;
        sum
    })
}

fn looping() -> f64 {
    loop {
        break 1.0;
    }
}

"#;

// Confirms the fixture above compiles with `rustc` and that the frontend reports at least the
// mutable-binding diagnostic; this closes the gap between "valid Rust" and "accepted subset".
#[test]
fn negative_whitelist_examples_compile_as_rust_and_are_rejected_by_frontend() -> TestResult {
    let manifest = manifest_from_json(MATRIX_MANIFEST)?;
    let found = errors(NEGATIVE_BUT_VALID_RUST, &manifest);
    assert!(!found.is_empty());
    assert!(found.iter().any(|error| error.contains("mutable bindings")));
    let fixture = format!("{RUSTC_SUPPORT}\n{NEGATIVE_BUT_VALID_RUST}");
    rustc_accepts("whitelist-rejected Rust examples", &fixture)
}

// Boolean helper parameters and conditions are supported. The call `select(x > y, x, -y)`
// lowers arguments to nested `Let`s in source order (condition, then left, then right), after
// which helper parameters bind at reverse depths `right=0, left=1, flag=2`; the `if` expression
// `if flag { left } else { right }` therefore references those exact depths.
#[test]
fn helper_bool_parameters_and_conditions_lower_with_expected_depths() -> TestResult {
    let manifest = manifest_from_json(SCALAR_MANIFEST)?;
    let source = r#"
        fn f(x: f64, y: f64) -> f64 {
            select(x > y, x, -y)
        }

        fn select(flag: bool, left: f64, right: f64) -> f64 {
            if flag { left } else { right }
        }
    "#;
    let frozen = freeze_ok(source, &manifest)?;
    let body = &frozen.to_json_value()["math"]["outputs"][0]["body"];
    // select(flag, left, right): outer Let condition, then left, then right.
    assert_eq!(body["kind"], "let");
    assert_eq!(
        body["value"],
        json!({
            "kind": "binary",
            "op": "gt",
            "lhs": {"kind": "scalar", "id": 0},
            "rhs": {"kind": "scalar", "id": 1}
        })
    );
    let left = &body["body"];
    assert_eq!(left["kind"], "let");
    assert_eq!(left["value"], json!({"kind": "scalar", "id": 0}));
    let right = &left["body"];
    assert_eq!(right["kind"], "let");
    assert_eq!(
        right["value"],
        json!({"kind": "unary", "op": "neg", "arg": {"kind": "scalar", "id": 1}})
    );
    // right=0, left=1, flag=2.
    assert_eq!(
        right["body"],
        json!({
            "kind": "if",
            "cond": {"kind": "local", "depth": 2},
            "then": {"kind": "local", "depth": 1},
            "else": {"kind": "local", "depth": 0}
        })
    );
    Ok(())
}

// For each storage, check the JSON kind and `to` field for Cast and Quantize, and the
// `from_bits` kind and `from` field for Decode. The bit word is always an integer;
// the decoded result determines whether to use a real or integer output.
#[test]
fn every_whitelisted_storage_call_name_lowers_to_its_storage() -> TestResult {
    let scalar = manifest_from_json(SCALAR_MANIFEST)?;
    let integer = manifest_from_json(INTEGER_MANIFEST)?;
    let real_input_manifest = manifest_from_json(
        r#"
        {
          "dims": [],
          "scalars": [{"name": "bits", "dtype": "i32"}],
          "buffers": [
            {"name": "out", "dtype": "f32", "shape": [{"kind": "const", "value": 1}, {"kind": "const", "value": 1}], "access": "out"}
          ],
          "constraints": [],
          "outputs": [{"target": "out", "function": "f"}],
          "numerics": {
            "mode": "exact_algebraic",
            "min_acc_dtype": "f32",
            "require_finite": true,
            "default_tolerance": {"kind": "bounded", "abs_tol": 0.0, "rel_tol": 0.0, "scale": "exact"}
          }
        }
        "#,
    )?;
    let storages = [
        ("u8", false),
        ("u16", false),
        ("u32", false),
        ("i32", false),
        ("u64", false),
        ("f16", true),
        ("bf16", true),
        ("f32", true),
        ("e4m3", true),
        ("e5m2", true),
        ("e2m1x2", true),
        ("ue4m3", true),
        ("ue8m0", true),
    ];
    for (name, is_float) in storages {
        let cast_source = format!("fn f(x: f64) -> f64 {{ cast_{name}(x) }}");
        let cast = freeze_ok(&cast_source, &scalar)?;
        let cast_body = &cast.to_json_value()["math"]["outputs"][0]["body"];
        assert_eq!(cast_body["kind"], "cast", "cast_{name}");
        assert_eq!(cast_body["to"], name);

        let quantize_source = format!("fn f(x: i64) -> i64 {{ quantize_{name}(x) }}");
        let quantize = freeze_ok(&quantize_source, &integer)?;
        let quantize_body = &quantize.to_json_value()["math"]["outputs"][0]["body"];
        assert_eq!(quantize_body["kind"], "quantize", "quantize_{name}");
        assert_eq!(quantize_body["to"], name);

        if is_float {
            let bits_source = format!("fn f(bits: i64) -> f64 {{ from_bits_{name}(bits) }}");
            let bits = freeze_ok(&bits_source, &real_input_manifest)?;
            let bits_body = &bits.to_json_value()["math"]["outputs"][0]["body"];
            assert_eq!(bits_body["kind"], "from_bits", "from_bits_{name}");
            assert_eq!(bits_body["from"], name);
        } else {
            let bits_source = format!("fn f(x: i64) -> i64 {{ from_bits_{name}(x) }}");
            let bits = freeze_ok(&bits_source, &integer)?;
            let bits_body = &bits.to_json_value()["math"]["outputs"][0]["body"];
            assert_eq!(bits_body["kind"], "from_bits", "from_bits_{name}");
            assert_eq!(bits_body["from"], name);
        }
    }
    Ok(())
}

// Pins the external JSON spellings (`snake_case` for storage/access/mode/scale, tagged `kind`
// variants for uniqueness/exact-bits/extent) to the canonical enum values, so manifest syntax
// cannot drift from `verimath_model::opspec` names.
#[test]
fn manifest_json_spellings_match_canonical_storage_and_policy_names() -> TestResult {
    for (name, expected) in [
        ("u8", StorageSpec::U8),
        ("u16", StorageSpec::U16),
        ("u32", StorageSpec::U32),
        ("i32", StorageSpec::I32),
        ("u64", StorageSpec::U64),
        ("f16", StorageSpec::F16),
        ("bf16", StorageSpec::Bf16),
        ("f32", StorageSpec::F32),
        ("e4m3", StorageSpec::E4m3),
        ("e5m2", StorageSpec::E5m2),
        ("e2m1x2", StorageSpec::E2m1x2),
        ("ue4m3", StorageSpec::Ue4m3),
        ("ue8m0", StorageSpec::Ue8m0),
    ] {
        let parsed: StorageSpec = serde_json::from_str(&format!("\"{name}\""))?;
        assert_eq!(parsed, expected);
    }
    assert_eq!(
        serde_json::from_str::<AccessSpec>("\"in_out\"")?,
        AccessSpec::InOut
    );
    assert_eq!(
        serde_json::from_str::<ModeSpec>("\"exact_bitwise\"")?,
        ModeSpec::ExactBitwise
    );
    assert_eq!(
        serde_json::from_str::<ScaleSpec>("\"magnitude\"")?,
        ScaleSpec::Magnitude
    );
    assert_eq!(
        serde_json::from_str::<UniquenessSpec>("{\"kind\":\"unique\"}")?,
        UniquenessSpec::Unique {}
    );
    assert_eq!(
        serde_json::from_str::<ToleranceSpec>("{\"kind\":\"exact_bits\"}")?,
        ToleranceSpec::ExactBits {}
    );
    let _: ExtentSpec = serde_json::from_str(
        "{\"kind\":\"ceil_div\",\"expr\":{\"kind\":\"dim\",\"dim\":\"k\"},\"divisor\":3}",
    )?;
    Ok(())
}
