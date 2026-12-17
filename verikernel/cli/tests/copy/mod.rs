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
