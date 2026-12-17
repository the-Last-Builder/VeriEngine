//! Static collect-all-errors validation and symbolic N-D shape inference for [`OpSpec`].

use super::expr::{
    InferredShape, broadcast_inferred_shapes, dim_exprs_equivalent, shape_products_compatible,
    symbolic_sub,
};
use super::{
    BlockQuantFormat, BufferAccess, BufferElemInvariant, DimBound, ErrorTolerance, MathOp,
    NumericsMode, OpSpec, OutputPort, ParamSpec, PointwiseOp, ShapeDimExpr, SpecDType, ValueRange,
    normalize_axis,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Spec validation error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpecError {
    pub message: String,
}

impl fmt::Display for SpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "spec error: {}", self.message)
    }
}

fn check_dequant_tensor_scale(
    ts_shape: &InferredShape,
    out_dims: &[ShapeDimExpr],
    dims: &BTreeMap<String, DimBound>,
) -> Result<(), String> {
    if ts_shape.dims.len() == 1 {
        let d0 = ts_shape.dims[0].simplify(dims);
        if d0 == ShapeDimExpr::Const(1) || dim_exprs_equivalent(&d0, &out_dims[0], dims) {
            return Ok(());
        }
        return Err(format!(
            "Dequant 1D tensor_scale dimension `{d0}` must be `1` or match outer dim `{}`",
            out_dims[0]
        ));
    }
    if ts_shape.dims.len() > out_dims.len() {
        return Err(format!(
            "Dequant tensor_scale rank ({}) exceeds output rank ({})",
            ts_shape.dims.len(),
            out_dims.len()
        ));
    }
    let pad = out_dims.len() - ts_shape.dims.len();
    for (i, td) in ts_shape.dims.iter().enumerate() {
        let s_td = td.simplify(dims);
        let s_od = out_dims[pad + i].simplify(dims);
        if s_td != ShapeDimExpr::Const(1) && !dim_exprs_equivalent(&s_td, &s_od, dims) {
            return Err(format!(
                "Dequant tensor_scale dim `{s_td}` incompatible with output dim `{s_od}` on axis {}",
                pad + i
            ));
        }
    }
    Ok(())
}

fn shapes_equal(a: &[ShapeDimExpr], b: &[ShapeDimExpr], dims: &BTreeMap<String, DimBound>) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|(x, y)| dim_exprs_equivalent(x, y, dims))
}

fn check_head_divisibility(
    hq: &ShapeDimExpr,
    hkv: &ShapeDimExpr,
    dims: &BTreeMap<String, DimBound>,
) -> Result<(), String> {
    let sq = hq.simplify(dims);
    let skv = hkv.simplify(dims);
    if let (ShapeDimExpr::Const(q_v), ShapeDimExpr::Const(kv_v)) = (&sq, &skv)
        && (*kv_v == 0 || *q_v < *kv_v || *q_v % *kv_v != 0)
    {
        return Err(format!(
            "Attention H_q ({q_v}) must be a positive multiple of H_kv ({kv_v})"
        ));
    }
    Ok(())
}

fn check_declared_output_shape(
    out_name: &str,
    port: OutputPort,
    inferred: &InferredShape,
    declared_dims: &[ShapeDimExpr],
    declared_dtype: SpecDType,
    dims: &BTreeMap<String, DimBound>,
) -> Result<(), String> {
    // Convert logical E2m1x2 shape [..., K] to storage shape [..., cdiv(K, 2)] when checking
    // against a declared E2m1x2 buffer.
    let expected_dims: Vec<ShapeDimExpr> =
        if declared_dtype == SpecDType::E2m1x2 && !inferred.dims.is_empty() {
            let mut d = inferred.dims.clone();
            if let Some(last) = d.last_mut() {
                *last = ShapeDimExpr::CeilDiv(Box::new(last.clone()), 2).simplify(dims);
            }
            d
        } else {
            inferred.dims.iter().map(|d| d.simplify(dims)).collect()
        };

    if shapes_equal(&expected_dims, declared_dims, dims) {
        return Ok(());
    }
    // Leading size-1 broadcast `[1, d_1, ...]` matches declared `[W, d_1, ...]` (e.g. AllReduce
    // `Reduce(axis=0, keepdims=true)` broadcast across all `W` ranks).
    if expected_dims.len() == declared_dims.len()
        && expected_dims.len() >= 2
        && dim_exprs_equivalent(&expected_dims[0], &ShapeDimExpr::Const(1), dims)
        && shapes_equal(&expected_dims[1..], &declared_dims[1..], dims)
    {
        return Ok(());
    }
    // 2D -> 1D row-reduction `[D0]` (`axis: None`, `keepdims: false`) matches declared `[D0, 1]` output buffers.
    if inferred.axis0_broadcast_1d
        && expected_dims.len() == 1
        && declared_dims.len() == 2
        && dim_exprs_equivalent(&expected_dims[0], &declared_dims[0], dims)
        && dim_exprs_equivalent(&declared_dims[1], &ShapeDimExpr::Const(1), dims)
    {
        return Ok(());
    }
    // Quantize per-row `out_tensor_scale` `[...batch, rows, 1]` also accepts declared `[...batch, rows]`.
    if port == OutputPort::TensorScale
        && expected_dims.len() >= 2
        && dim_exprs_equivalent(
            &expected_dims[expected_dims.len() - 1],
            &ShapeDimExpr::Const(1),
            dims,
        )
        && shapes_equal(
            &expected_dims[..expected_dims.len() - 1],
            declared_dims,
            dims,
        )
    {
        return Ok(());
    }
    Err(format!(
        "output `{out_name}` inferred shape [{}] disagrees with declared buffer shape [{}]",
        expected_dims
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", "),
        declared_dims
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    ))
}

fn validate_value_range(owner: &str, dtype: SpecDType, range: ValueRange, errs: &mut Vec<String>) {
    if !range.min.is_finite() || !range.max.is_finite() {
        errs.push(format!(
            "{owner} value_range [{}, {}] must have finite bounds",
            range.min, range.max
        ));
        return;
    }
    if range.min > range.max {
        errs.push(format!(
            "{owner} value_range has min ({}) > max ({})",
            range.min, range.max
        ));
    }
    if let Some(dt_min) = dtype.min_finite_f64()
        && range.min < dt_min
    {
        errs.push(format!(
            "{owner} value_range min ({}) is below `{dtype:?}` minimum finite value ({dt_min})",
            range.min
        ));
    }
    if let Some(dt_max) = dtype.max_finite_f64()
        && range.max > dt_max
    {
        errs.push(format!(
            "{owner} value_range max ({}) exceeds `{dtype:?}` maximum finite value ({dt_max})",
            range.max
        ));
    }
}

fn validate_error_tolerance(
    owner: &str,
    tol: ErrorTolerance,
    mode: NumericsMode,
    errs: &mut Vec<String>,
) {
    if !tol.abs_tol.is_finite() || tol.abs_tol < 0.0 {
        errs.push(format!(
            "{owner} tolerance abs_tol ({}) must be finite and >= 0",
            tol.abs_tol
        ));
    }
    if !tol.rel_tol.is_finite() || tol.rel_tol < 0.0 {
        errs.push(format!(
            "{owner} tolerance rel_tol ({}) must be finite and >= 0",
            tol.rel_tol
        ));
    }
    if mode == NumericsMode::ExactBitwise
        && ((tol.abs_tol.is_finite() && tol.abs_tol > 0.0)
            || (tol.rel_tol.is_finite() && tol.rel_tol > 0.0))
    {
        errs.push(format!(
            "{owner} tolerance (abs_tol={}, rel_tol={}) must be zero under `exact_bitwise` numerics mode",
            tol.abs_tol, tol.rel_tol
        ));
    }
}

impl OpSpec {
    pub fn from_json_str(s: &str) -> Result<Self, SpecError> {
        let spec: Self = serde_json::from_str(s).map_err(|e| SpecError {
            message: e.to_string(),
        })?;
        spec.validate()?;
        Ok(spec)
    }

    /// Returns `true` iff any parameter declares an explicit `value_range`, `numerics.tolerance`
    /// is set, or any buffer parameter declares a per-buffer `tolerance`.
    pub fn has_explicit_numerics_bounds(&self) -> bool {
        if self.numerics.tolerance.is_some() {
            return true;
        }
        self.params.iter().any(|p| match p {
            ParamSpec::Buffer {
                value_range,
                tolerance,
                ..
            } => value_range.is_some() || tolerance.is_some(),
            ParamSpec::Scalar { value_range, .. } => value_range.is_some(),
        })
    }

    /// Resolves the effective floating-point error tolerance for an `out`/`in_out` float or
    /// quantized buffer (`param.tolerance.or(self.numerics.tolerance)`).
    pub fn effective_tolerance(&self, buf_name: &str) -> Option<ErrorTolerance> {
        self.params.iter().find_map(|p| match p {
            ParamSpec::Buffer {
                name,
                dtype,
                access: BufferAccess::Out | BufferAccess::InOut,
                tolerance,
                ..
            } if name == buf_name && dtype.is_float_or_quant() => {
                tolerance.or(self.numerics.tolerance)
            }
            _ => None,
        })
    }

    /// Returns the effective element-uniqueness precondition for an immutable `in` buffer,
    /// honoring explicit `ParamSpec::Buffer.elem_invariant` or single-step decode `CausalConv1d`
    /// default (`UniqueExcept { value: null_slot_id }`).
    pub fn effective_elem_invariant(&self, param_name: &str) -> Option<BufferElemInvariant> {
        if let Some(inv) = self.params.iter().find_map(|p| match p {
            ParamSpec::Buffer {
                name,
                elem_invariant,
                ..
            } if name == param_name => *elem_invariant,
            _ => None,
        }) {
            return Some(inv);
        }
        self.math.iter().find_map(|node| match node {
            MathOp::CausalConv1d {
                slot_ids,
                null_slot_id,
                ..
            } if slot_ids == param_name => Some(BufferElemInvariant::UniqueExcept {
                value: i64::from(*null_slot_id),
            }),
            _ => None,
        })
    }

    /// Collect-all-errors static validation of `OpSpec` (parameters, symbolic `ShapeDimExpr`
    /// bounds, numerics, DAG acyclicity, multi-output uniqueness, and symbolic N-D shapes).
    pub fn validate(&self) -> Result<(), SpecError> {
        self.infer_shapes().map(|_| ())
    }

    /// Validates `OpSpec` and returns the single-source symbolically inferred N-D shape map for
    /// every parameter, intermediate tensor, and output port in `self.math`.
    pub(crate) fn infer_shapes(&self) -> Result<BTreeMap<String, InferredShape>, SpecError> {
        let mut errs = Vec::new();
        if self.op_name.trim().is_empty() {
            errs.push("op_name must be non-empty".to_string());
        }
        if self.params.is_empty() {
            errs.push("params must be non-empty".to_string());
        }
        if !matches!(self.numerics.min_acc_dtype, SpecDType::F16 | SpecDType::F32) {
            errs.push(format!(
                "numerics.min_acc_dtype must be `f16` or `f32`, got `{:?}`",
                self.numerics.min_acc_dtype
            ));
        }
        if let Some(tol) = self.numerics.tolerance {
            validate_error_tolerance("numerics", tol, self.numerics.mode, &mut errs);
        }

        const MAX_DIM_BOUND: u64 = 1u64 << 48;
        for (dim, b) in &self.dims {
            for (label, val) in [
                ("min", b.min),
                ("max", b.max),
                ("eq", b.eq),
                ("multiple_of", b.multiple_of),
            ] {
                if let Some(v) = val
                    && v > MAX_DIM_BOUND
                {
                    errs.push(format!(
                        "dim `{dim}` {label} ({v}) exceeds maximum safe symbolic bound ({MAX_DIM_BOUND})"
                    ));
                }
            }
            if let Some(m) = b.multiple_of
                && m == 0
            {
                errs.push(format!("dim `{dim}` multiple_of cannot be 0"));
            }
            if let (Some(mn), Some(mx)) = (b.min, b.max)
                && mn > mx
            {
                errs.push(format!("dim `{dim}` has min ({mn}) > max ({mx})"));
            }
            if let Some(eq_v) = b.eq {
                if let Some(mn) = b.min
                    && eq_v < mn
                {
                    errs.push(format!("dim `{dim}` eq ({eq_v}) < min ({mn})"));
                }
                if let Some(mx) = b.max
                    && eq_v > mx
                {
                    errs.push(format!("dim `{dim}` eq ({eq_v}) > max ({mx})"));
                }
                if let Some(m) = b.multiple_of
                    && m > 0
                    && eq_v % m != 0
                {
                    errs.push(format!(
                        "dim `{dim}` eq ({eq_v}) is not divisible by multiple_of ({m})"
                    ));
                }
            } else if let (Some(mx), Some(m)) = (b.max, b.multiple_of)
                && m > 0
            {
                let lo = b.min.unwrap_or(0);
                let first_mult = lo.div_ceil(m).saturating_mul(m);
                if first_mult > mx {
                    errs.push(format!(
                        "dim `{dim}` has no multiple of {m} in [{lo}, {mx}]"
                    ));
                }
            }
        }

        let mut seen = BTreeSet::<&str>::new();
        let mut available_tensors = BTreeSet::<String>::new();
        let mut writable_outputs = BTreeSet::<String>::new();
        let mut inout_buffers = BTreeSet::<String>::new();
        let mut shapes = BTreeMap::<String, InferredShape>::new();
        let mut declared_buffers = BTreeMap::<String, (Vec<ShapeDimExpr>, SpecDType)>::new();

        for p in &self.params {
            if !seen.insert(p.name()) {
                errs.push(format!("duplicate param `{}`", p.name()));
            }
            match p {
                ParamSpec::Buffer {
                    name,
                    dtype,
                    shape,
                    access,
                    elem_invariant,
                    value_range,
                    tolerance,
                    ..
                } => {
                    if shape.is_empty() {
                        errs.push(format!(
                            "buffer `{name}` must declare at least one dimension"
                        ));
                    }
                    if let Some(r) = value_range {
                        if *access == BufferAccess::Out {
                            errs.push(format!(
                                "buffer `{name}` with value_range must have `in` or `in_out` access"
                            ));
                        }
                        validate_value_range(&format!("buffer `{name}`"), *dtype, *r, &mut errs);
                    }
                    if let Some(t) = tolerance {
                        if *access == BufferAccess::In {
                            errs.push(format!(
                                "buffer `{name}` with tolerance must have `out` or `in_out` access"
                            ));
                        }
                        if !dtype.is_float_or_quant() {
                            errs.push(format!(
                                "buffer `{name}` with tolerance must have a float or quantized dtype, got `{dtype:?}`"
                            ));
                        }
                        validate_error_tolerance(
                            &format!("buffer `{name}`"),
                            *t,
                            self.numerics.mode,
                            &mut errs,
                        );
                    }
                    if let Some(inv) = elem_invariant {
                        if *access != BufferAccess::In {
                            errs.push(format!(
                                "buffer `{name}` with elem_invariant must have `in` access"
                            ));
                        }
                        if !matches!(
                            dtype,
                            SpecDType::U8
                                | SpecDType::U16
                                | SpecDType::U32
                                | SpecDType::I32
                                | SpecDType::U64
                        ) {
                            errs.push(format!(
                                "buffer `{name}` with elem_invariant must have an integer dtype, got `{dtype:?}`"
                            ));
                        }
                        if let BufferElemInvariant::UniqueExcept { value } = inv {
                            let in_range = match dtype {
                                SpecDType::U8 => (0..=i64::from(u8::MAX)).contains(value),
                                SpecDType::U16 => (0..=i64::from(u16::MAX)).contains(value),
                                SpecDType::U32 => (0..=i64::from(u32::MAX)).contains(value),
                                SpecDType::I32 => {
                                    (i64::from(i32::MIN)..=i64::from(i32::MAX)).contains(value)
                                }
                                SpecDType::U64 => *value >= 0,
                                _ => true,
                            };
                            if !in_range {
                                errs.push(format!(
                                    "buffer `{name}` UniqueExcept value ({value}) out of range for `{dtype:?}`"
                                ));
                            }
                        }
                    }
                    let mut parsed_dims = Vec::with_capacity(shape.len());
                    let mut shape_ok = !shape.is_empty();
                    for tok in shape {
                        match ShapeDimExpr::parse(tok) {
                            Ok(expr) => {
                                if let Err(msg) = expr.validate(&self.dims, false) {
                                    errs.push(format!(
                                        "buffer `{name}` invalid dimension `{tok}`: {msg}"
                                    ));
                                    shape_ok = false;
                                } else {
                                    parsed_dims.push(expr.simplify(&self.dims));
                                }
                            }
                            Err(msg) => {
                                errs.push(format!(
                                    "buffer `{name}` failed to parse dimension `{tok}`: {msg}"
                                ));
                                shape_ok = false;
                            }
                        }
                    }
                    if shape_ok {
                        declared_buffers.insert(name.clone(), (parsed_dims.clone(), *dtype));
                    }
                    match access {
                        BufferAccess::In => {
                            available_tensors.insert(name.clone());
                            if shape_ok {
                                let mut logical = parsed_dims;
                                if *dtype == SpecDType::E2m1x2
                                    && let Some(last) = logical.last_mut()
                                {
                                    *last = ShapeDimExpr::Mul(
                                        Box::new(ShapeDimExpr::Const(2)),
                                        Box::new(last.clone()),
                                    )
                                    .simplify(&self.dims);
                                }
                                shapes.insert(name.clone(), InferredShape::standard(logical));
                            }
                        }
                        BufferAccess::InOut => {
                            available_tensors.insert(name.clone());
                            writable_outputs.insert(name.clone());
                            inout_buffers.insert(name.clone());
                            if shape_ok {
                                let mut logical = parsed_dims;
                                if *dtype == SpecDType::E2m1x2
                                    && let Some(last) = logical.last_mut()
                                {
                                    *last = ShapeDimExpr::Mul(
                                        Box::new(ShapeDimExpr::Const(2)),
                                        Box::new(last.clone()),
                                    )
                                    .simplify(&self.dims);
                                }
                                shapes.insert(name.clone(), InferredShape::standard(logical));
                            }
                        }
                        BufferAccess::Out => {
                            writable_outputs.insert(name.clone());
                        }
                    }
                }
                ParamSpec::Scalar {
                    name,
                    dtype,
                    binds_dim,
                    positive,
                    value_range,
                } => {
                    available_tensors.insert(name.clone());
                    shapes.insert(
                        name.clone(),
                        InferredShape::standard(vec![ShapeDimExpr::Const(1)]),
                    );
                    if let Some(d) = binds_dim
                        && !self.dims.contains_key(d)
                    {
                        errs.push(format!("scalar `{name}` binds undeclared dim `{d}`"));
                    }
                    if let Some(r) = value_range {
                        validate_value_range(&format!("scalar `{name}`"), *dtype, *r, &mut errs);
                        if *positive {
                            if r.min.is_finite() && r.min <= 0.0 {
                                errs.push(format!(
                                    "positive scalar `{name}` value_range min ({}) must be > 0",
                                    r.min
                                ));
                            }
                            if r.max.is_finite() && r.max <= 0.0 {
                                errs.push(format!(
                                    "positive scalar `{name}` value_range max ({}) must be > 0",
                                    r.max
                                ));
                            }
                        }
                    }
                }
            }
        }

        if self.math.is_empty() {
            errs.push("math DAG must contain at least one MathOp".to_string());
        }

        // Validate topological order (acyclic DAG), multi-output uniqueness, and symbolic N-D shapes.
        let mut produced = BTreeSet::<String>::new();
        for (idx, node) in self.math.iter().enumerate() {
            let inputs = node.input_names();

            let mut all_inputs_bound = true;
            for inp in &inputs {
                if !available_tensors.contains(*inp) {
                    errs.push(format!(
                        "math[{idx}] references unbound or cyclic tensor `{inp}`"
                    ));
                    all_inputs_bound = false;
                }
            }

            let out_ports = node.output_ports();
            if out_ports.is_empty() {
                errs.push(format!(
                    "math[{idx}] must declare at least one output tensor"
                ));
            }

            let mut inferred_outputs: Vec<(String, OutputPort, InferredShape)> = Vec::new();
            match node {
                MathOp::Pointwise {
                    out,
                    func,
                    inputs: in_names,
                    const_f64,
                } => {
                    let arity_ok = match func {
                        PointwiseOp::Rsqrt
                        | PointwiseOp::Exp
                        | PointwiseOp::Tanh
                        | PointwiseOp::Silu
                        | PointwiseOp::CastBf16
                        | PointwiseOp::Softcap
                        | PointwiseOp::Scale
                        | PointwiseOp::Neg
                        | PointwiseOp::Abs
                        | PointwiseOp::Sqrt
                        | PointwiseOp::Log
                        | PointwiseOp::Sin
                        | PointwiseOp::Cos
                        | PointwiseOp::Sigmoid
                        | PointwiseOp::Gelu
                        | PointwiseOp::CastF16
                        | PointwiseOp::CastF32 => in_names.len() == 1,
                        PointwiseOp::Add
                        | PointwiseOp::Sub
                        | PointwiseOp::Mul
                        | PointwiseOp::Div
                        | PointwiseOp::Max
                        | PointwiseOp::Min
                        | PointwiseOp::FloorDiv
                        | PointwiseOp::Mod
                        | PointwiseOp::CmpEq
                        | PointwiseOp::CmpLt
                        | PointwiseOp::CmpLe => {
                            in_names.len() == 2 || (in_names.len() == 1 && const_f64.is_some())
                        }
                        PointwiseOp::Where => {
                            in_names.len() == 3 || (in_names.len() == 2 && const_f64.is_some())
                        }
                    };
                    if !arity_ok {
                        errs.push(format!(
                            "math[{idx}] Pointwise `{out}` ({func:?}) has invalid input count {}",
                            in_names.len()
                        ));
                    } else if all_inputs_bound {
                        let in_shapes: Vec<&InferredShape> =
                            in_names.iter().filter_map(|n| shapes.get(n)).collect();
                        if in_shapes.len() == in_names.len() {
                            match broadcast_inferred_shapes(&in_shapes, &self.dims) {
                                Ok(sh) => {
                                    inferred_outputs.push((out.clone(), OutputPort::Primary, sh));
                                }
                                Err(msg) => {
                                    errs.push(format!("math[{idx}] Pointwise `{out}`: {msg}"))
                                }
                            }
                        }
                    }
                }
                MathOp::Reduce {
                    out,
                    input,
                    axis,
                    keepdims,
                    ..
                } => {
                    if all_inputs_bound && let Some(in_sh) = shapes.get(input) {
                        match normalize_axis(axis.unwrap_or(-1), in_sh.dims.len()) {
                            Ok(ax) => {
                                let (out_dims, axis0_broadcast_1d) = if *keepdims {
                                    let mut d = in_sh.dims.clone();
                                    d[ax] = ShapeDimExpr::Const(1);
                                    (d, false)
                                } else {
                                    let mut d = in_sh.dims.clone();
                                    d.remove(ax);
                                    if d.is_empty() {
                                        (vec![ShapeDimExpr::Const(1)], false)
                                    } else {
                                        let is_row_reduce_1d =
                                            axis.is_none() && in_sh.dims.len() == 2;
                                        (d, is_row_reduce_1d)
                                    }
                                };
                                inferred_outputs.push((
                                    out.clone(),
                                    OutputPort::Primary,
                                    InferredShape {
                                        dims: out_dims,
                                        axis0_broadcast_1d,
                                    },
                                ));
                            }
                            Err(msg) => errs.push(format!("math[{idx}] Reduce `{out}`: {msg}")),
                        }
                    }
                }
                MathOp::Contract {
                    out,
                    lhs,
                    rhs,
                    transpose_rhs,
                    lhs_index,
                    rhs_index,
                } => {
                    if all_inputs_bound
                        && let (Some(l_sh), Some(r_sh)) = (shapes.get(lhs), shapes.get(rhs))
                    {
                        if lhs_index.is_some() || rhs_index.is_some() {
                            // Grouped / indexed contraction.
                            let mut ok = true;
                            let mut prefix_dims: Option<Vec<ShapeDimExpr>> = None;
                            let l_k = if let Some(li_name) = lhs_index {
                                if l_sh.dims.len() != 2 {
                                    errs.push(format!(
                                        "math[{idx}] indexed Contract `{out}` lhs `{lhs}` must be 2D when lhs_index is set"
                                    ));
                                    ok = false;
                                    None
                                } else {
                                    if let Some(li_sh) = shapes.get(li_name) {
                                        prefix_dims = Some(li_sh.dims.clone());
                                    }
                                    Some(l_sh.dims[1].clone())
                                }
                            } else if l_sh.dims.len() < 2 {
                                errs.push(format!(
                                    "math[{idx}] indexed Contract `{out}` lhs `{lhs}` must have rank >= 2"
                                ));
                                ok = false;
                                None
                            } else {
                                prefix_dims = Some(l_sh.dims[..l_sh.dims.len() - 1].to_vec());
                                l_sh.dims.last().cloned()
                            };

                            let (r_k, r_n) = if let Some(ri_name) = rhs_index {
                                if r_sh.dims.len() != 3 {
                                    errs.push(format!(
                                        "math[{idx}] indexed Contract `{out}` rhs `{rhs}` must be 3D [E, K, N] or [E, N, K] when rhs_index is set"
                                    ));
                                    ok = false;
                                    (None, None)
                                } else {
                                    if let Some(ri_sh) = shapes.get(ri_name) {
                                        if let Some(ref p) = prefix_dims {
                                            if !shapes_equal(p, &ri_sh.dims, &self.dims) {
                                                errs.push(format!(
                                                    "math[{idx}] indexed Contract `{out}` prefix shape disagrees with rhs_index `{ri_name}`"
                                                ));
                                                ok = false;
                                            }
                                        } else {
                                            prefix_dims = Some(ri_sh.dims.clone());
                                        }
                                    }
                                    if *transpose_rhs {
                                        (Some(r_sh.dims[2].clone()), Some(r_sh.dims[1].clone()))
                                    } else {
                                        (Some(r_sh.dims[1].clone()), Some(r_sh.dims[2].clone()))
                                    }
                                }
                            } else if r_sh.dims.len() != 2 {
                                errs.push(format!(
                                    "math[{idx}] indexed Contract `{out}` rhs `{rhs}` must be 2D when rhs_index is unset"
                                ));
                                ok = false;
                                (None, None)
                            } else if *transpose_rhs {
                                (Some(r_sh.dims[1].clone()), Some(r_sh.dims[0].clone()))
                            } else {
                                (Some(r_sh.dims[0].clone()), Some(r_sh.dims[1].clone()))
                            };

                            if let (Some(lk), Some(rk)) = (&l_k, &r_k)
                                && !dim_exprs_equivalent(lk, rk, &self.dims)
                            {
                                errs.push(format!(
                                    "math[{idx}] indexed Contract `{out}` inner dim mismatch: lhs K=`{lk}` vs rhs K=`{rk}`"
                                ));
                                ok = false;
                            }
                            if ok && let (Some(mut out_dims), Some(n_dim)) = (prefix_dims, r_n) {
                                out_dims.push(n_dim);
                                inferred_outputs.push((
                                    out.clone(),
                                    OutputPort::Primary,
                                    InferredShape::standard(out_dims),
                                ));
                            }
                        } else {
                            // Standard 1D/2D or N-D batched contraction.
                            let l_rank = l_sh.dims.len();
                            let r_rank = r_sh.dims.len();
                            if r_rank < 2 {
                                errs.push(format!(
                                    "math[{idx}] Contract `{out}` rhs `{rhs}` must have rank >= 2"
                                ));
                            } else if l_rank == 1 && r_rank == 2 {
                                let lk = &l_sh.dims[0];
                                let (rk, rn) = if *transpose_rhs {
                                    (&r_sh.dims[1], &r_sh.dims[0])
                                } else {
                                    (&r_sh.dims[0], &r_sh.dims[1])
                                };
                                if !dim_exprs_equivalent(lk, rk, &self.dims) {
                                    errs.push(format!(
                                        "math[{idx}] Contract `{out}` inner dim mismatch: lhs K=`{lk}` vs rhs K=`{rk}`"
                                    ));
                                } else {
                                    inferred_outputs.push((
                                        out.clone(),
                                        OutputPort::Primary,
                                        InferredShape::standard(vec![
                                            ShapeDimExpr::Const(1),
                                            rn.clone(),
                                        ]),
                                    ));
                                }
                            } else if l_rank < 2 {
                                errs.push(format!(
                                    "math[{idx}] Contract `{out}` lhs `{lhs}` rank {l_rank} incompatible with rhs rank {r_rank}"
                                ));
                            } else {
                                let lm = &l_sh.dims[l_rank - 2];
                                let lk = &l_sh.dims[l_rank - 1];
                                let (rk, rn) = if *transpose_rhs {
                                    (&r_sh.dims[r_rank - 1], &r_sh.dims[r_rank - 2])
                                } else {
                                    (&r_sh.dims[r_rank - 2], &r_sh.dims[r_rank - 1])
                                };
                                if !dim_exprs_equivalent(lk, rk, &self.dims) {
                                    errs.push(format!(
                                        "math[{idx}] Contract `{out}` inner dim mismatch: lhs K=`{lk}` vs rhs K=`{rk}`"
                                    ));
                                } else {
                                    let l_batch = &l_sh.dims[..l_rank - 2];
                                    let r_batch = &r_sh.dims[..r_rank - 2];
                                    let batch_res = if l_batch.is_empty() && r_batch.is_empty() {
                                        Ok(Vec::new())
                                    } else {
                                        let lb = InferredShape::standard(if l_batch.is_empty() {
                                            vec![ShapeDimExpr::Const(1)]
                                        } else {
                                            l_batch.to_vec()
                                        });
                                        let rb = InferredShape::standard(if r_batch.is_empty() {
                                            vec![ShapeDimExpr::Const(1)]
                                        } else {
                                            r_batch.to_vec()
                                        });
                                        broadcast_inferred_shapes(&[&lb, &rb], &self.dims)
                                            .map(|b| b.dims)
                                    };
                                    match batch_res {
                                        Ok(mut out_dims) => {
                                            out_dims.push(lm.clone());
                                            out_dims.push(rn.clone());
                                            inferred_outputs.push((
                                                out.clone(),
                                                OutputPort::Primary,
                                                InferredShape::standard(out_dims),
                                            ));
                                        }
                                        Err(msg) => errs.push(format!(
                                            "math[{idx}] Contract `{out}` batch broadcast: {msg}"
                                        )),
                                    }
                                }
                            }
                        }
                    }
                }
                MathOp::Dequant {
                    out,
                    codes,
                    scales,
                    format,
                    tensor_scale,
                } => {
                    if all_inputs_bound
                        && let (Some(c_sh), Some(s_sh)) = (shapes.get(codes), shapes.get(scales))
                    {
                        let mut ok = true;
                        if c_sh.dims.len() < 2 {
                            errs.push(format!(
                                "math[{idx}] Dequant `{out}` codes `{codes}` must have rank >= 2"
                            ));
                            ok = false;
                        }
                        if ok {
                            let block_size = match format {
                                BlockQuantFormat::Nvfp4Ue4m3B16 => 16u64,
                                BlockQuantFormat::Mxfp8Ue8m0B32 => 32u64,
                            };
                            let mut expected_scales = c_sh.dims.clone();
                            if let Some(last) = expected_scales.last_mut() {
                                *last = ShapeDimExpr::CeilDiv(Box::new(last.clone()), block_size)
                                    .simplify(&self.dims);
                            }
                            if !shapes_equal(&s_sh.dims, &expected_scales, &self.dims) {
                                errs.push(format!(
                                    "math[{idx}] Dequant `{out}` scales `{scales}` shape disagrees with expected block-scale shape"
                                ));
                                ok = false;
                            }
                            if let Some(ts_name) = tensor_scale
                                && let Some(ts_sh) = shapes.get(ts_name)
                                && let Err(msg) =
                                    check_dequant_tensor_scale(ts_sh, &c_sh.dims, &self.dims)
                            {
                                errs.push(format!("math[{idx}] Dequant `{out}`: {msg}"));
                                ok = false;
                            }
                        }
                        if ok {
                            inferred_outputs.push((
                                out.clone(),
                                OutputPort::Primary,
                                InferredShape::standard(c_sh.dims.clone()),
                            ));
                        }
                    }
                }
                MathOp::Attention {
                    out,
                    q,
                    k,
                    v,
                    scale,
                    out_lse,
                    page_table,
                    kv_lens,
                    score_softcap,
                    sinks,
                    varlen_cu_seqlens,
                    ..
                } => {
                    let mut ok = true;
                    if !scale.is_finite() {
                        errs.push(format!(
                            "math[{idx}] Attention `{out}` scale must be finite"
                        ));
                        ok = false;
                    }
                    if let Some(cap) = score_softcap
                        && (!cap.is_finite() || *cap <= 0.0)
                    {
                        errs.push(format!(
                            "math[{idx}] Attention `{out}` score_softcap must be finite and > 0"
                        ));
                        ok = false;
                    }
                    if all_inputs_bound
                        && let (Some(q_sh), Some(k_sh), Some(v_sh)) =
                            (shapes.get(q), shapes.get(k), shapes.get(v))
                    {
                        let q_rank = q_sh.dims.len();
                        let k_rank = k_sh.dims.len();
                        let v_rank = v_sh.dims.len();
                        if let Some(pt_name) = page_table {
                            if let Some(pt_sh) = shapes.get(pt_name) {
                                if pt_sh.dims.len() != 2 {
                                    errs.push(format!(
                                        "math[{idx}] Attention `{out}` page_table `{pt_name}` must be 2D [B, max_pages]"
                                    ));
                                    ok = false;
                                }
                                if !(q_rank == 3 || q_rank == 4) {
                                    errs.push(format!(
                                        "math[{idx}] paged Attention `{out}` q `{q}` must be 3D or 4D"
                                    ));
                                    ok = false;
                                }
                                if k_rank != 4 || v_rank != 4 {
                                    errs.push(format!(
                                        "math[{idx}] paged Attention `{out}` k/v must be 4D [num_pages, page_size, H_kv, D]"
                                    ));
                                    ok = false;
                                }
                                if ok {
                                    if !shapes_equal(&k_sh.dims[..3], &v_sh.dims[..3], &self.dims) {
                                        errs.push(format!(
                                            "math[{idx}] paged Attention `{out}` k and v leading dims must match"
                                        ));
                                        ok = false;
                                    }
                                    if !dim_exprs_equivalent(
                                        &q_sh.dims[q_rank - 1],
                                        &k_sh.dims[3],
                                        &self.dims,
                                    ) {
                                        errs.push(format!(
                                            "math[{idx}] paged Attention `{out}` head dim mismatch between q and k"
                                        ));
                                        ok = false;
                                    }
                                    if let Err(msg) = check_head_divisibility(
                                        &q_sh.dims[1],
                                        &k_sh.dims[2],
                                        &self.dims,
                                    ) {
                                        errs.push(format!("math[{idx}] Attention `{out}`: {msg}"));
                                        ok = false;
                                    }
                                    if (q_rank == 4 || varlen_cu_seqlens.is_none())
                                        && !dim_exprs_equivalent(
                                            &q_sh.dims[0],
                                            &pt_sh.dims[0],
                                            &self.dims,
                                        )
                                    {
                                        errs.push(format!(
                                            "math[{idx}] paged Attention `{out}` q batch dim disagrees with page_table batch dim"
                                        ));
                                        ok = false;
                                    }
                                    if let Some(kl_name) = kv_lens
                                        && let Some(kl_sh) = shapes.get(kl_name)
                                        && (kl_sh.dims.len() != 1
                                            || !dim_exprs_equivalent(
                                                &kl_sh.dims[0],
                                                &pt_sh.dims[0],
                                                &self.dims,
                                            ))
                                    {
                                        errs.push(format!(
                                            "math[{idx}] paged Attention `{out}` kv_lens `{kl_name}` must be 1D [B]"
                                        ));
                                        ok = false;
                                    }
                                }
                            }
                        } else {
                            if !(q_rank == 2 || q_rank == 3 || q_rank == 4) {
                                errs.push(format!(
                                    "math[{idx}] Attention `{out}` q `{q}` must have rank 2, 3, or 4"
                                ));
                                ok = false;
                            }
                            if k_rank != q_rank || v_rank != q_rank {
                                errs.push(format!(
                                    "math[{idx}] Attention `{out}` q/k/v ranks must match (got {q_rank}, {k_rank}, {v_rank})"
                                ));
                                ok = false;
                            }
                            if ok {
                                if !dim_exprs_equivalent(
                                    &q_sh.dims[q_rank - 1],
                                    &k_sh.dims[k_rank - 1],
                                    &self.dims,
                                ) {
                                    errs.push(format!(
                                        "math[{idx}] Attention `{out}` head dim mismatch between q and k"
                                    ));
                                    ok = false;
                                }
                                match q_rank {
                                    2 => {
                                        if !dim_exprs_equivalent(
                                            &k_sh.dims[0],
                                            &v_sh.dims[0],
                                            &self.dims,
                                        ) {
                                            errs.push(format!(
                                                "math[{idx}] Attention `{out}` k and v sequence length mismatch"
                                            ));
                                            ok = false;
                                        }
                                    }
                                    3 => {
                                        if !shapes_equal(
                                            &k_sh.dims[..2],
                                            &v_sh.dims[..2],
                                            &self.dims,
                                        ) {
                                            errs.push(format!(
                                                "math[{idx}] Attention `{out}` k and v [T_kv, H_kv] mismatch"
                                            ));
                                            ok = false;
                                        }
                                        if let Err(msg) = check_head_divisibility(
                                            &q_sh.dims[1],
                                            &k_sh.dims[1],
                                            &self.dims,
                                        ) {
                                            errs.push(format!(
                                                "math[{idx}] Attention `{out}`: {msg}"
                                            ));
                                            ok = false;
                                        }
                                    }
                                    4 => {
                                        if !dim_exprs_equivalent(
                                            &q_sh.dims[0],
                                            &k_sh.dims[0],
                                            &self.dims,
                                        ) || !shapes_equal(
                                            &k_sh.dims[..3],
                                            &v_sh.dims[..3],
                                            &self.dims,
                                        ) {
                                            errs.push(format!(
                                                "math[{idx}] Attention `{out}` 4D q/k/v batch or kv shape mismatch"
                                            ));
                                            ok = false;
                                        }
                                        if let Err(msg) = check_head_divisibility(
                                            &q_sh.dims[1],
                                            &k_sh.dims[1],
                                            &self.dims,
                                        ) {
                                            errs.push(format!(
                                                "math[{idx}] Attention `{out}`: {msg}"
                                            ));
                                            ok = false;
                                        }
                                        if let Some(kl_name) = kv_lens
                                            && let Some(kl_sh) = shapes.get(kl_name)
                                            && (kl_sh.dims.len() != 1
                                                || !dim_exprs_equivalent(
                                                    &kl_sh.dims[0],
                                                    &q_sh.dims[0],
                                                    &self.dims,
                                                ))
                                        {
                                            errs.push(format!(
                                                "math[{idx}] Attention `{out}` kv_lens `{kl_name}` must be 1D [B]"
                                            ));
                                            ok = false;
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }

                        if ok
                            && let Some(snk_name) = sinks
                            && let Some(snk_sh) = shapes.get(snk_name)
                        {
                            let expected_h = if q_rank == 2 {
                                ShapeDimExpr::Const(1)
                            } else {
                                q_sh.dims[1].clone()
                            };
                            if snk_sh.dims.len() != 1
                                || !dim_exprs_equivalent(&snk_sh.dims[0], &expected_h, &self.dims)
                            {
                                errs.push(format!(
                                    "math[{idx}] Attention `{out}` sinks `{snk_name}` must have shape [{expected_h}]"
                                ));
                                ok = false;
                            }
                        }

                        if ok {
                            let mut out_dims = q_sh.dims.clone();
                            if let (Some(last_out), Some(v_last)) =
                                (out_dims.last_mut(), v_sh.dims.last())
                            {
                                *last_out = v_last.clone();
                            }
                            inferred_outputs.push((
                                out.clone(),
                                OutputPort::Primary,
                                InferredShape::standard(out_dims),
                            ));
                            if let Some(lse_name) = out_lse {
                                inferred_outputs.push((
                                    lse_name.clone(),
                                    OutputPort::Lse,
                                    InferredShape::standard(q_sh.dims[..q_rank - 1].to_vec()),
                                ));
                            }
                        }
                    }
                }
                MathOp::ChunkedWy {
                    out,
                    state_inout,
                    u,
                    seq_starts,
                    seq_counts,
                    ..
                } => {
                    if !inout_buffers.contains(state_inout) {
                        errs.push(format!("math[{idx}] ChunkedWy state_inout `{state_inout}` must be an `in_out` buffer"));
                    }
                    for name in [seq_starts, seq_counts] {
                        if !matches!(declared_buffers.get(name), Some((shape, SpecDType::U32)) if shape.len() == 1)
                        {
                            errs.push(format!(
                                "math[{idx}] ChunkedWy `{name}` must be a rank-one u32 buffer"
                            ));
                        }
                    }
                    if let (Some(starts), Some(counts)) =
                        (shapes.get(seq_starts), shapes.get(seq_counts))
                        && !shapes_equal(&starts.dims, &counts.dims, &self.dims)
                    {
                        errs.push(format!("math[{idx}] ChunkedWy sequence starts and counts must have matching shapes"));
                    }
                    if all_inputs_bound && let Some(shape) = shapes.get(u) {
                        inferred_outputs.push((out.clone(), OutputPort::Primary, shape.clone()));
                    }
                }
                MathOp::CausalConv1d {
                    out,
                    state_inout,
                    input,
                    slot_ids,
                    window,
                    null_slot_id,
                    ..
                } => {
                    if *window == 0 {
                        errs.push(format!("math[{idx}] CausalConv1d window must be >= 1"));
                    }
                    if !inout_buffers.contains(state_inout) {
                        errs.push(format!(
                            "math[{idx}] CausalConv1d state_inout `{state_inout}` must be an `in_out` buffer"
                        ));
                    }
                    if let Some(ParamSpec::Buffer {
                        dtype,
                        access,
                        elem_invariant,
                        ..
                    }) = self.params.iter().find(|p| p.name() == slot_ids)
                    {
                        if *access != BufferAccess::In
                            || !matches!(
                                dtype,
                                SpecDType::U8
                                    | SpecDType::U16
                                    | SpecDType::U32
                                    | SpecDType::I32
                                    | SpecDType::U64
                            )
                        {
                            errs.push(format!(
                                "math[{idx}] CausalConv1d slot_ids `{slot_ids}` must be an `in` integer buffer"
                            ));
                        }
                        if let Some(BufferElemInvariant::UniqueExcept { value }) = elem_invariant
                            && *value != i64::from(*null_slot_id)
                        {
                            errs.push(format!(
                                "math[{idx}] CausalConv1d slot_ids `{slot_ids}` elem_invariant value ({value}) conflicts with null_slot_id ({null_slot_id})"
                            ));
                        }
                    }
                    if all_inputs_bound && let Some(in_sh) = shapes.get(input) {
                        inferred_outputs.push((
                            out.clone(),
                            OutputPort::Primary,
                            InferredShape::standard(in_sh.dims.clone()),
                        ));
                    }
                }
                MathOp::Gather {
                    out,
                    table,
                    indices,
                    axis,
                    batch_dims,
                } => {
                    if all_inputs_bound
                        && let (Some(t_sh), Some(i_sh)) = (shapes.get(table), shapes.get(indices))
                    {
                        match normalize_axis(axis.unwrap_or(0), t_sh.dims.len()) {
                            Ok(ax) => {
                                let mut ok = true;
                                if *batch_dims > ax || *batch_dims > i_sh.dims.len() {
                                    errs.push(format!(
                                        "math[{idx}] Gather `{out}` batch_dims ({batch_dims}) exceeds axis ({ax}) or indices rank ({})",
                                        i_sh.dims.len()
                                    ));
                                    ok = false;
                                } else if !shapes_equal(
                                    &t_sh.dims[..*batch_dims],
                                    &i_sh.dims[..*batch_dims],
                                    &self.dims,
                                ) {
                                    errs.push(format!(
                                        "math[{idx}] Gather `{out}` leading {batch_dims} batch dim(s) disagree between table and indices"
                                    ));
                                    ok = false;
                                }
                                if ok {
                                    let mut out_dims = Vec::new();
                                    out_dims.extend_from_slice(&t_sh.dims[..ax]);
                                    out_dims.extend_from_slice(&i_sh.dims[*batch_dims..]);
                                    out_dims.extend_from_slice(&t_sh.dims[ax + 1..]);
                                    inferred_outputs.push((
                                        out.clone(),
                                        OutputPort::Primary,
                                        InferredShape::standard(out_dims),
                                    ));
                                }
                            }
                            Err(msg) => errs.push(format!("math[{idx}] Gather `{out}`: {msg}")),
                        }
                    }
                }
                MathOp::Reshape { out, input, shape } => {
                    if shape.is_empty() {
                        errs.push(format!(
                            "math[{idx}] Reshape `{out}` target shape must be non-empty"
                        ));
                    } else {
                        let mut parsed = Vec::with_capacity(shape.len());
                        let mut shape_ok = true;
                        for tok in shape {
                            match ShapeDimExpr::parse(tok) {
                                Ok(expr) => {
                                    if let Err(msg) = expr.validate(&self.dims, false) {
                                        errs.push(format!(
                                            "math[{idx}] Reshape `{out}` dim `{tok}`: {msg}"
                                        ));
                                        shape_ok = false;
                                    } else {
                                        parsed.push(expr.simplify(&self.dims));
                                    }
                                }
                                Err(msg) => {
                                    errs.push(format!(
                                        "math[{idx}] Reshape `{out}` dim `{tok}`: {msg}"
                                    ));
                                    shape_ok = false;
                                }
                            }
                        }
                        if shape_ok && all_inputs_bound {
                            if let Some(in_sh) = shapes.get(input)
                                && !shape_products_compatible(&in_sh.dims, &parsed, &self.dims)
                            {
                                errs.push(format!(
                                    "math[{idx}] Reshape `{out}` target element count disagrees with input `{input}`"
                                ));
                            } else {
                                inferred_outputs.push((
                                    out.clone(),
                                    OutputPort::Primary,
                                    InferredShape::standard(parsed),
                                ));
                            }
                        }
                    }
                }
                MathOp::Transpose { out, input, perm } => {
                    if all_inputs_bound && let Some(in_sh) = shapes.get(input) {
                        let rank = in_sh.dims.len();
                        let mut seen_axes = BTreeSet::new();
                        let valid_perm = perm.len() == rank
                            && perm.iter().all(|&p| p < rank && seen_axes.insert(p));
                        if !valid_perm {
                            errs.push(format!(
                                "math[{idx}] Transpose `{out}` perm {perm:?} is not a valid permutation of 0..{rank}"
                            ));
                        } else {
                            let out_dims = perm.iter().map(|&p| in_sh.dims[p].clone()).collect();
                            inferred_outputs.push((
                                out.clone(),
                                OutputPort::Primary,
                                InferredShape::standard(out_dims),
                            ));
                        }
                    }
                }
                MathOp::Slice {
                    out,
                    input,
                    axis,
                    start,
                    end,
                } => {
                    let s_res = ShapeDimExpr::parse(start).and_then(|e| {
                        e.validate(&self.dims, true)?;
                        Ok(e.simplify(&self.dims))
                    });
                    let e_res = ShapeDimExpr::parse(end).and_then(|e| {
                        e.validate(&self.dims, false)?;
                        Ok(e.simplify(&self.dims))
                    });
                    let mut ok = true;
                    let s_expr = match s_res {
                        Ok(e) => Some(e),
                        Err(msg) => {
                            errs.push(format!("math[{idx}] Slice `{out}` start `{start}`: {msg}"));
                            ok = false;
                            None
                        }
                    };
                    let e_expr = match e_res {
                        Ok(e) => Some(e),
                        Err(msg) => {
                            errs.push(format!("math[{idx}] Slice `{out}` end `{end}`: {msg}"));
                            ok = false;
                            None
                        }
                    };
                    if ok
                        && all_inputs_bound
                        && let (Some(in_sh), Some(se), Some(ee)) =
                            (shapes.get(input), s_expr, e_expr)
                    {
                        match normalize_axis(*axis, in_sh.dims.len()) {
                            Ok(ax) => {
                                let (e_lo, _) = ee.value_bounds(&self.dims);
                                let (_, d_hi) = in_sh.dims[ax].value_bounds(&self.dims);
                                if let Some(dh) = d_hi
                                    && e_lo > dh
                                {
                                    errs.push(format!(
                                        "math[{idx}] Slice `{out}` end `{end}` exceeds axis {ax} dim `{}`",
                                        in_sh.dims[ax]
                                    ));
                                } else {
                                    match symbolic_sub(&ee, &se, &self.dims) {
                                        Ok(Some(len_expr)) => {
                                            let mut out_dims = in_sh.dims.clone();
                                            out_dims[ax] = len_expr.simplify(&self.dims);
                                            inferred_outputs.push((
                                                out.clone(),
                                                OutputPort::Primary,
                                                InferredShape::standard(out_dims),
                                            ));
                                        }
                                        Ok(None) => {
                                            // Non-linear symbolic slice length; defer exact bound check to eval.
                                        }
                                        Err(msg) => {
                                            errs.push(format!("math[{idx}] Slice `{out}`: {msg}"))
                                        }
                                    }
                                }
                            }
                            Err(msg) => errs.push(format!("math[{idx}] Slice `{out}`: {msg}")),
                        }
                    }
                }
                MathOp::Concat {
                    out,
                    inputs: in_names,
                    axis,
                } => {
                    if in_names.is_empty() {
                        errs.push(format!(
                            "math[{idx}] Concat `{out}` requires at least one input"
                        ));
                    } else if all_inputs_bound {
                        let in_shapes: Vec<&InferredShape> =
                            in_names.iter().filter_map(|n| shapes.get(n)).collect();
                        if in_shapes.len() == in_names.len() {
                            let rank = in_shapes[0].dims.len();
                            match normalize_axis(*axis, rank) {
                                Ok(ax) => {
                                    let mut ok = true;
                                    for (i, sh) in in_shapes.iter().enumerate().skip(1) {
                                        if sh.dims.len() != rank {
                                            errs.push(format!(
                                                "math[{idx}] Concat `{out}` input[{i}] rank ({}) disagrees with input[0] rank ({rank})",
                                                sh.dims.len()
                                            ));
                                            ok = false;
                                        } else {
                                            for d in 0..rank {
                                                if d != ax
                                                    && !dim_exprs_equivalent(
                                                        &in_shapes[0].dims[d],
                                                        &sh.dims[d],
                                                        &self.dims,
                                                    )
                                                {
                                                    errs.push(format!(
                                                        "math[{idx}] Concat `{out}` non-concat axis {d} dim mismatch: `{}` vs `{}`",
                                                        in_shapes[0].dims[d], sh.dims[d]
                                                    ));
                                                    ok = false;
                                                }
                                            }
                                        }
                                    }
                                    if ok {
                                        let mut out_dims = in_shapes[0].dims.clone();
                                        let sum_expr = ShapeDimExpr::Add(
                                            in_shapes.iter().map(|s| s.dims[ax].clone()).collect(),
                                        )
                                        .simplify(&self.dims);
                                        out_dims[ax] = sum_expr;
                                        inferred_outputs.push((
                                            out.clone(),
                                            OutputPort::Primary,
                                            InferredShape::standard(out_dims),
                                        ));
                                    }
                                }
                                Err(msg) => {
                                    errs.push(format!("math[{idx}] Concat `{out}`: {msg}"));
                                }
                            }
                        }
                    }
                }
                MathOp::Scatter {
                    out,
                    base,
                    indices,
                    values,
                    axis,
                    batch_dims,
                    ..
                } => {
                    if all_inputs_bound
                        && let (Some(b_sh), Some(i_sh), Some(v_sh)) =
                            (shapes.get(base), shapes.get(indices), shapes.get(values))
                    {
                        match normalize_axis(*axis, b_sh.dims.len()) {
                            Ok(ax) => {
                                let mut ok = true;
                                if *batch_dims > ax || *batch_dims > i_sh.dims.len() {
                                    errs.push(format!(
                                        "math[{idx}] Scatter `{out}` batch_dims ({batch_dims}) exceeds axis ({ax}) or indices rank ({})",
                                        i_sh.dims.len()
                                    ));
                                    ok = false;
                                } else {
                                    if !shapes_equal(
                                        &b_sh.dims[..*batch_dims],
                                        &i_sh.dims[..*batch_dims],
                                        &self.dims,
                                    ) {
                                        errs.push(format!(
                                            "math[{idx}] Scatter `{out}` leading {batch_dims} batch dim(s) disagree between base and indices"
                                        ));
                                        ok = false;
                                    }
                                    let mut expected_vals = Vec::new();
                                    expected_vals.extend_from_slice(&b_sh.dims[..ax]);
                                    expected_vals.extend_from_slice(&i_sh.dims[*batch_dims..]);
                                    expected_vals.extend_from_slice(&b_sh.dims[ax + 1..]);
                                    let vals_broadcast_compat = v_sh.dims.len()
                                        == expected_vals.len()
                                        && v_sh.dims.iter().zip(expected_vals.iter()).all(
                                            |(vd, ed)| {
                                                dim_exprs_equivalent(vd, ed, &self.dims)
                                                    || dim_exprs_equivalent(
                                                        vd,
                                                        &ShapeDimExpr::Const(1),
                                                        &self.dims,
                                                    )
                                            },
                                        );
                                    if !vals_broadcast_compat {
                                        errs.push(format!(
                                            "math[{idx}] Scatter `{out}` values `{values}` shape disagrees with base/indices scatter shape"
                                        ));
                                        ok = false;
                                    }
                                }
                                if ok {
                                    inferred_outputs.push((
                                        out.clone(),
                                        OutputPort::Primary,
                                        InferredShape::standard(b_sh.dims.clone()),
                                    ));
                                }
                            }
                            Err(msg) => errs.push(format!("math[{idx}] Scatter `{out}`: {msg}")),
                        }
                    }
                }
                MathOp::TopK {
                    out_values,
                    out_indices,
                    input,
                    k,
                    axis,
                    ..
                } => {
                    let k_expr = match ShapeDimExpr::parse(k).and_then(|e| {
                        e.validate(&self.dims, false)?;
                        Ok(e.simplify(&self.dims))
                    }) {
                        Ok(e) => Some(e),
                        Err(msg) => {
                            errs.push(format!("math[{idx}] TopK k `{k}`: {msg}"));
                            None
                        }
                    };
                    if all_inputs_bound && let (Some(in_sh), Some(ke)) = (shapes.get(input), k_expr)
                    {
                        match normalize_axis(*axis, in_sh.dims.len()) {
                            Ok(ax) => {
                                let (k_lo, _) = ke.value_bounds(&self.dims);
                                let (_, d_hi) = in_sh.dims[ax].value_bounds(&self.dims);
                                if let Some(dh) = d_hi
                                    && k_lo > dh
                                {
                                    errs.push(format!(
                                        "math[{idx}] TopK k `{k}` exceeds axis {ax} dim `{}`",
                                        in_sh.dims[ax]
                                    ));
                                } else {
                                    let mut out_dims = in_sh.dims.clone();
                                    out_dims[ax] = ke;
                                    let out_sh = InferredShape::standard(out_dims);
                                    if let Some(vals) = out_values {
                                        inferred_outputs.push((
                                            vals.clone(),
                                            OutputPort::Primary,
                                            out_sh.clone(),
                                        ));
                                    }
                                    if let Some(idxs) = out_indices {
                                        inferred_outputs.push((
                                            idxs.clone(),
                                            OutputPort::Indices,
                                            out_sh,
                                        ));
                                    }
                                }
                            }
                            Err(msg) => errs.push(format!("math[{idx}] TopK: {msg}")),
                        }
                    }
                }
                MathOp::Quantize {
                    out_codes,
                    out_scales,
                    out_tensor_scale,
                    input,
                    format,
                } => {
                    if all_inputs_bound && let Some(in_sh) = shapes.get(input) {
                        if in_sh.dims.len() < 2 {
                            errs.push(format!(
                                "math[{idx}] Quantize `{out_codes}` input `{input}` must have rank >= 2"
                            ));
                        } else {
                            let block_size = match format {
                                BlockQuantFormat::Nvfp4Ue4m3B16 => 16u64,
                                BlockQuantFormat::Mxfp8Ue8m0B32 => 32u64,
                            };
                            inferred_outputs.push((
                                out_codes.clone(),
                                OutputPort::Primary,
                                InferredShape::standard(in_sh.dims.clone()),
                            ));
                            let mut scale_dims = in_sh.dims.clone();
                            if let Some(last) = scale_dims.last_mut() {
                                *last = ShapeDimExpr::CeilDiv(Box::new(last.clone()), block_size)
                                    .simplify(&self.dims);
                            }
                            inferred_outputs.push((
                                out_scales.clone(),
                                OutputPort::Scales,
                                InferredShape::standard(scale_dims),
                            ));
                            if let Some(ts_name) = out_tensor_scale {
                                let mut ts_dims = in_sh.dims.clone();
                                if let Some(last) = ts_dims.last_mut() {
                                    *last = ShapeDimExpr::Const(1);
                                }
                                inferred_outputs.push((
                                    ts_name.clone(),
                                    OutputPort::TensorScale,
                                    InferredShape::standard(ts_dims),
                                ));
                            }
                        }
                    }
                }
            }

            for (out_name, port) in out_ports {
                if out_name.trim().is_empty() {
                    errs.push(format!("math[{idx}] output name must be non-empty"));
                    continue;
                }
                if !produced.insert(out_name.to_string()) {
                    errs.push(format!("math[{idx}] redefines output tensor `{out_name}`"));
                }
                if available_tensors.contains(out_name) && !writable_outputs.contains(out_name) {
                    errs.push(format!(
                        "math[{idx}] attempts to overwrite read-only input `{out_name}`"
                    ));
                }
                available_tensors.insert(out_name.to_string());
                if let Some((_, _, inf_sh)) = inferred_outputs
                    .iter()
                    .find(|(n, p, _)| n == out_name && *p == port)
                {
                    if let Some((decl_dims, decl_dtype)) = declared_buffers.get(out_name)
                        && let Err(msg) = check_declared_output_shape(
                            out_name,
                            port,
                            inf_sh,
                            decl_dims,
                            *decl_dtype,
                            &self.dims,
                        )
                    {
                        errs.push(format!("math[{idx}] {msg}"));
                    }
                    shapes.insert(out_name.to_string(), inf_sh.clone());
                }
            }
        }

        if errs.is_empty() {
            Ok(shapes)
        } else {
            Err(SpecError {
                message: errs.join("; "),
            })
        }
    }
}
