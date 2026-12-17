//! Shared one-element copy fixture for both CLI integration test binaries.
//!
//! `tests/inspect.rs` and `tests/math_frontend.rs` each compile their own `mod copy;` copy of this
//! file, so the slice-copy source and its manifest stay identical across inspection and frontend
//! tests instead of drifting as two inline fixtures. `COPY_SOURCE` is the accepted rank-one
//! `&[f64]` slice form (indexed only by an unsuffixed integer literal); `COPY_MANIFEST` declares
//! `x` as an input F32 buffer, `y` as an output F32 buffer, both extent one, with exact-algebraic
//! mode and a zero bounded tolerance. Keep the raw string bytes untouched when adding comments:
//! this file contains only the fixture literals, not executable test logic.

pub const COPY_SOURCE: &str = "fn copy(x: &[f64]) -> f64 { x[0] }";
pub const COPY_MANIFEST: &str = r#"
{
  "dims": [],
  "scalars": [],
  "buffers": [
    {"name": "x", "dtype": "f32", "shape": [{"kind": "const", "value": 1}], "access": "in"},
    {"name": "y", "dtype": "f32", "shape": [{"kind": "const", "value": 1}], "access": "out"}
  ],
  "constraints": [],
  "outputs": [{"target": "y", "function": "copy"}],
  "numerics": {
    "mode": "exact_algebraic",
    "min_acc_dtype": "f32",
    "require_finite": true,
    "default_tolerance": {"kind": "bounded", "abs_tol": 0.0, "rel_tol": 0.0, "scale": "exact"}
  }
}
"#;
