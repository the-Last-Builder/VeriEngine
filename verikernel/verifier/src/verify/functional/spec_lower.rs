//! Symbolic lowering from any compositional `OpSpec.math` DAG output port into pure [`TensorExpr`].

use super::expr::{
    BinaryMathOp, ExprReduceKind, IdxAtom, IdxExpr, IdxGuard, ScalarConst, StoreOp, TensorExpr,
    TopKOutputKind, TopKTieBreak, UnaryMathOp, expr_add, expr_binary, expr_div, expr_mul, expr_neg,
    expr_sub, expr_unary,
};
use crate::ptx::VarTable;
use crate::spec::{
    BlockQuantFormat, DimBound, InferredShape, OpSpec, OutputPort, ParamSpec, PointwiseOp,
    ReduceKind, ScatterMode, ShapeDimExpr, SpecDType, TensorNode, dim_exprs_equivalent,
    normalize_axis,
};
use std::collections::{BTreeMap, BTreeSet};
use verikernel_core::ir::CmpOp;

/// Lowered scatter-site specification for verifying `TensorNode::Scatter` stores (`Write` or `AtomicAdd`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScatterUpdateSpec {
    pub out_name: String,
    pub base_name: String,
    pub expected_op: StoreOp,
    pub dst_coords: Vec<IdxExpr>,
    pub active_guards: Vec<IdxGuard>,
    pub value: TensorExpr,
}

/// Stateful symbolic lowering context for an [`OpSpec`] bound to a [`VarTable`].
pub struct SpecLowerCtx<'a> {
    pub spec: &'a OpSpec,
    pub dim_to_idx: BTreeMap<String, IdxExpr>,
    pub shapes: BTreeMap<String, InferredShape>,
    nodes_by_out: BTreeMap<&'a str, (usize, &'a TensorNode, OutputPort)>,
    buffer_dtypes: BTreeMap<&'a str, SpecDType>,
    scalar_params: BTreeSet<&'a str>,
    dim_to_scalar_param: BTreeMap<String, String>,
    next_bound_id: u32,
    active_producer_limit: Option<usize>,
}

impl<'a> SpecLowerCtx<'a> {
    /// Constructs a lowering context by resolving `OpSpec.dims` against `var_table` and
    /// reusing single-source symbolic N-D shape inference from [`OpSpec::infer_shapes`].
    pub fn new(spec: &'a OpSpec, var_table: &'a VarTable) -> Result<Self, String> {
        let shapes = spec.infer_shapes().map_err(|e| e.message)?;
        let mut dim_to_scalar_param: BTreeMap<String, String> = BTreeMap::new();
        let mut scalar_params: BTreeSet<&'a str> = BTreeSet::new();
        let mut buffer_dtypes: BTreeMap<&'a str, SpecDType> = BTreeMap::new();

        for p in &spec.params {
            match p {
                ParamSpec::Buffer { name, dtype, .. } => {
                    buffer_dtypes.insert(name.as_str(), *dtype);
                }
                ParamSpec::Scalar {
                    name, binds_dim, ..
                } => {
                    scalar_params.insert(name.as_str());
                    if let Some(d) = binds_dim {
                        dim_to_scalar_param.insert(d.clone(), name.clone());
                    }
                }
            }
        }

        let mut dim_to_idx: BTreeMap<String, IdxExpr> = BTreeMap::new();
        for (dim_name, bound) in &spec.dims {
            if let Some(eq) = bound.eq {
                let c = i64::try_from(eq)
                    .map_err(|_| format!("dim `{dim_name}` eq ({eq}) overflows i64"))?;
                dim_to_idx.insert(dim_name.clone(), IdxExpr::constant(c));
            } else if let Some(vid) = var_table.id_of(dim_name) {
                dim_to_idx.insert(dim_name.clone(), IdxExpr::var(vid));
            } else if let Some(param_name) = dim_to_scalar_param.get(dim_name)
                && let Some(vid) = var_table.id_of(param_name)
            {
                dim_to_idx.insert(dim_name.clone(), IdxExpr::var(vid));
            }
        }

        let mut nodes_by_out: BTreeMap<&'a str, (usize, &'a TensorNode, OutputPort)> =
            BTreeMap::new();
        for (node_idx, node) in spec.math.iter().enumerate() {
            for (out_name, port) in node.output_ports() {
                nodes_by_out.insert(out_name, (node_idx, node, port));
            }
        }

        Ok(Self {
            spec,
            dim_to_idx,
            shapes,
            nodes_by_out,
            buffer_dtypes,
            scalar_params,
            dim_to_scalar_param,
            next_bound_id: 0,
            active_producer_limit: None,
        })
    }

    pub fn inferred_shape(&self, name: &str) -> Option<&InferredShape> {
        self.shapes.get(name)
    }

    pub fn producer_of(&self, name: &str) -> Option<(&'a TensorNode, OutputPort)> {
        self.nodes_by_out
            .get(name)
            .map(|&(_, node, port)| (node, port))
    }

    fn fresh_bound_id(&mut self) -> u32 {
        let id = self.next_bound_id;
        self.next_bound_id = self.next_bound_id.saturating_add(1);
        id
    }

    /// Translates a symbolic [`ShapeDimExpr`] into an affine [`IdxExpr`].
    pub fn lower_shape_dim_expr(&self, expr: &ShapeDimExpr) -> Result<IdxExpr, String> {
        let simplified = expr.simplify(&self.spec.dims);
        self.lower_shape_dim_inner(&simplified)
    }

    fn lower_shape_dim_inner(&self, expr: &ShapeDimExpr) -> Result<IdxExpr, String> {
        match expr {
            ShapeDimExpr::Const(v) => {
                let c = i64::try_from(*v).map_err(|_| format!("dim constant {v} overflows i64"))?;
                Ok(IdxExpr::constant(c))
            }
            ShapeDimExpr::Sym(name) => self
                .dim_to_idx
                .get(name)
                .cloned()
                .ok_or_else(|| format!("unresolved symbolic dimension `{name}` in VarTable")),
            ShapeDimExpr::DivConst { sym, divisor } => {
                let d = i64::try_from(*divisor)
                    .map_err(|_| format!("divisor {divisor} overflows i64"))?;
                if d <= 0 {
                    return Err(format!("non-positive divisor {d} in `{expr}`"));
                }
                let base =
                    self.dim_to_idx.get(sym).cloned().ok_or_else(|| {
                        format!("unresolved symbolic dimension `{sym}` in VarTable")
                    })?;
                Ok(base.floor_div(d))
            }
            ShapeDimExpr::CeilDiv(inner, divisor) => {
                let d = i64::try_from(*divisor)
                    .map_err(|_| format!("cdiv divisor {divisor} overflows i64"))?;
                if d <= 0 {
                    return Err(format!("non-positive cdiv divisor {d} in `{expr}`"));
                }
                let base = self.lower_shape_dim_inner(inner)?;
                if d == 1 {
                    Ok(base)
                } else {
                    Ok(base.add(&IdxExpr::constant(d - 1)).floor_div(d))
                }
            }
            ShapeDimExpr::Mul(lhs, rhs) => {
                let l = self.lower_shape_dim_inner(lhs)?;
                let r = self.lower_shape_dim_inner(rhs)?;
                if let Some(c) = l.as_const() {
                    Ok(r.scale(c))
                } else if let Some(c) = r.as_const() {
                    Ok(l.scale(c))
                } else {
                    Err(format!(
                        "non-linear symbolic dimension product `{expr}` cannot be lowered to affine IdxExpr"
                    ))
                }
            }
            ShapeDimExpr::Add(terms) => {
                let mut acc = IdxExpr::zero();
                for t in terms {
                    let v = self.lower_shape_dim_inner(t)?;
                    acc = acc.add(&v);
                }
                Ok(acc)
            }
        }
    }

    fn shape_dim_to_tensor_expr(&self, expr: &ShapeDimExpr) -> Result<TensorExpr, String> {
        let s = expr.simplify(&self.spec.dims);
        match s {
            ShapeDimExpr::Const(v) => {
                let c = i64::try_from(v).map_err(|_| format!("dim constant {v} overflows i64"))?;
                Ok(TensorExpr::Const(ScalarConst::from_int(c)))
            }
            ShapeDimExpr::Sym(sym) => {
                let pname = self.dim_to_scalar_param.get(&sym).cloned().unwrap_or(sym);
                Ok(TensorExpr::ScalarParam(pname))
            }
            ShapeDimExpr::DivConst { sym, divisor } => {
                let d = i64::try_from(divisor)
                    .map_err(|_| format!("divisor {divisor} overflows i64"))?;
                let pname = self.dim_to_scalar_param.get(&sym).cloned().unwrap_or(sym);
                Ok(expr_div(
                    TensorExpr::ScalarParam(pname),
                    TensorExpr::Const(ScalarConst::from_int(d)),
                ))
            }
            ShapeDimExpr::Mul(lhs, rhs) => Ok(expr_mul(
                self.shape_dim_to_tensor_expr(&lhs)?,
                self.shape_dim_to_tensor_expr(&rhs)?,
            )),
            ShapeDimExpr::Add(terms) => {
                let mut iter = terms.iter();
                let first = iter
                    .next()
                    .ok_or_else(|| "empty addition in ShapeDimExpr".to_string())?;
                let mut acc = self.shape_dim_to_tensor_expr(first)?;
                for t in iter {
                    acc = expr_add(acc, self.shape_dim_to_tensor_expr(t)?);
                }
                Ok(acc)
            }
            ShapeDimExpr::CeilDiv(_, _) => Err(format!(
                "unsupported cdiv `{s}` in floating-point scalar denominator"
            )),
        }
    }

    /// Lowers an `OpSpec.math` output port `out_name` evaluated at logical element coordinates
    /// `dst_coords`, adapting legacy 2D `[row, 0]` <-> 1D `[row]` reduce outputs and per-row
    /// `TensorScale` outputs cleanly.
    pub fn lower_output(
        &mut self,
        out_name: &str,
        dst_coords: &[IdxExpr],
    ) -> Result<TensorExpr, String> {
        let port = self.nodes_by_out.get(out_name).map(|&(_, _, p)| p);
        let adapted: Vec<IdxExpr> = if let Some(inf) = self.shapes.get(out_name) {
            if dst_coords.len() == inf.dims.len() {
                dst_coords
                    .iter()
                    .zip(inf.dims.iter())
                    .map(|(c, dim)| {
                        if dim.simplify(&self.spec.dims) == ShapeDimExpr::Const(1) {
                            IdxExpr::zero()
                        } else {
                            c.clone()
                        }
                    })
                    .collect()
            } else if inf.axis0_broadcast_1d && inf.dims.len() == 1 && dst_coords.len() == 2 {
                vec![dst_coords[0].clone()]
            } else if port == Some(OutputPort::TensorScale)
                && inf.dims.len() == dst_coords.len() + 1
            {
                let mut v = dst_coords.to_vec();
                v.push(IdxExpr::zero());
                v
            } else {
                return Err(format!(
                    "rank mismatch lowering output `{out_name}`: expected {}, got {}",
                    inf.dims.len(),
                    dst_coords.len()
                ));
            }
        } else {
            dst_coords.to_vec()
        };
        let prev_limit = self.active_producer_limit;
        self.active_producer_limit = None;
        let mut visiting = BTreeSet::new();
        let res = self.lower_tensor_inner(out_name, &adapted, &mut visiting);
        self.active_producer_limit = prev_limit;
        res
    }

    /// Lowers a `TensorNode::Scatter` at source `values` coordinates `src_coords`, returning the
    /// expected store kind (`Write` or `AtomicAdd`), scattered destination coordinates, active
    /// guards (`in_bounds` and optional `!= null_index`), and value expression.
    pub fn lower_scatter_update(
        &mut self,
        node: &TensorNode,
        src_coords: &[IdxExpr],
    ) -> Result<ScatterUpdateSpec, String> {
        let TensorNode::Scatter {
            out,
            base,
            indices,
            values,
            axis,
            batch_dims,
            mode,
            null_index,
        } = node
        else {
            return Err("lower_scatter_update called on non-Scatter TensorNode".to_string());
        };
        let b_sh = self
            .shapes
            .get(base)
            .cloned()
            .ok_or_else(|| format!("unknown Scatter base `{base}`"))?;
        let i_sh = self
            .shapes
            .get(indices)
            .cloned()
            .ok_or_else(|| format!("unknown Scatter indices `{indices}`"))?;
        let v_sh = self
            .shapes
            .get(values)
            .cloned()
            .ok_or_else(|| format!("unknown Scatter values `{values}`"))?;
        if src_coords.len() != v_sh.dims.len() {
            return Err(format!(
                "Scatter `{out}` source rank mismatch: expected {}, got {}",
                v_sh.dims.len(),
                src_coords.len()
            ));
        }

        let ax = normalize_axis(*axis, b_sh.dims.len())?;
        let b = *batch_dims;
        let idx_extra = i_sh
            .dims
            .len()
            .checked_sub(b)
            .ok_or_else(|| format!("Scatter `{out}` batch_dims ({b}) exceeds indices rank"))?;
        let batch_c = &src_coords[..b];
        let mid_c = &src_coords[b..ax];
        let idx_slice_c = &src_coords[ax..ax + idx_extra];
        let inner_c = &src_coords[ax + idx_extra..];

        let mut indices_coords = Vec::with_capacity(i_sh.dims.len());
        indices_coords.extend_from_slice(batch_c);
        indices_coords.extend_from_slice(idx_slice_c);
        let scattered_idx = self.lower_int_index_expr(indices, &indices_coords)?;

        let mut dst_coords = Vec::with_capacity(b_sh.dims.len());
        dst_coords.extend_from_slice(batch_c);
        dst_coords.extend_from_slice(mid_c);
        dst_coords.push(scattered_idx.clone());
        dst_coords.extend_from_slice(inner_c);

        let axis_len = self.lower_shape_dim_expr(&b_sh.dims[ax])?;
        let mut active_guards = vec![
            IdxGuard::new(scattered_idx.clone(), CmpOp::Ge, IdxExpr::zero()),
            IdxGuard::new(scattered_idx.clone(), CmpOp::Lt, axis_len),
        ];
        if let Some(null_id) = null_index {
            active_guards.push(IdxGuard::new(
                scattered_idx,
                CmpOp::Ne,
                IdxExpr::constant(*null_id),
            ));
        }

        let val_coords: Vec<IdxExpr> = src_coords
            .iter()
            .zip(v_sh.dims.iter())
            .map(|(c, dim)| {
                if dim.simplify(&self.spec.dims) == ShapeDimExpr::Const(1) {
                    IdxExpr::zero()
                } else {
                    c.clone()
                }
            })
            .collect();
        let scatter_idx = self
            .spec
            .math
            .iter()
            .position(|n| std::ptr::eq(n, node))
            .or_else(|| self.nodes_by_out.get(out.as_str()).map(|&(idx, _, _)| idx));
        let prev_limit = self.active_producer_limit;
        self.active_producer_limit = scatter_idx;
        let mut visiting = BTreeSet::new();
        let value_res = self.lower_tensor_inner(values, &val_coords, &mut visiting);
        self.active_producer_limit = prev_limit;
        let value = value_res?;
        let expected_op = match mode {
            ScatterMode::Write => StoreOp::Write,
            ScatterMode::Add => StoreOp::AtomicAdd,
        };

        Ok(ScatterUpdateSpec {
            out_name: out.clone(),
            base_name: base.clone(),
            expected_op,
            dst_coords,
            active_guards,
            value,
        })
    }

    fn lower_tensor_inner(
        &mut self,
        name: &str,
        coords: &[IdxExpr],
        visiting: &mut BTreeSet<String>,
    ) -> Result<TensorExpr, String> {
        if self.scalar_params.contains(name) {
            return Ok(TensorExpr::ScalarParam(name.to_string()));
        }
        // Self-referencing `InOut` buffer reads its pre-update input value.
        if visiting.contains(name) {
            return Ok(TensorExpr::Load {
                buf: name.to_string(),
                coords: coords.to_vec(),
            });
        }
        let Some(&(node_idx, node, port)) = self.nodes_by_out.get(name) else {
            return Ok(TensorExpr::Load {
                buf: name.to_string(),
                coords: coords.to_vec(),
            });
        };
        if self
            .active_producer_limit
            .is_some_and(|limit| node_idx >= limit)
        {
            return Ok(TensorExpr::Load {
                buf: name.to_string(),
                coords: coords.to_vec(),
            });
        }

        let prev_limit = self.active_producer_limit.replace(node_idx);
        visiting.insert(name.to_string());
        let res = self.lower_node(node, port, coords, visiting);
        visiting.remove(name);
        self.active_producer_limit = prev_limit;
        res
    }

    fn lower_node(
        &mut self,
        node: &'a TensorNode,
        port: OutputPort,
        dst_coords: &[IdxExpr],
        visiting: &mut BTreeSet<String>,
    ) -> Result<TensorExpr, String> {
        match node {
            TensorNode::Pointwise {
                out,
                func,
                inputs,
                const_f64,
            } => self.lower_pointwise(out, *func, inputs, *const_f64, dst_coords, visiting),
            TensorNode::Reduce {
                out,
                input,
                kind,
                eps,
                axis,
                keepdims,
            } => self.lower_reduce(
                out, input, *kind, *eps, *axis, *keepdims, dst_coords, visiting,
            ),
            TensorNode::Contract {
                out,
                lhs,
                rhs,
                transpose_rhs,
                lhs_index,
                rhs_index,
            } => self.lower_contract(
                out,
                lhs,
                rhs,
                *transpose_rhs,
                lhs_index.as_deref(),
                rhs_index.as_deref(),
                dst_coords,
                visiting,
            ),
            TensorNode::Dequant {
                out,
                codes,
                scales,
                format,
                tensor_scale,
            } => self.lower_dequant(
                out,
                codes,
                scales,
                *format,
                tensor_scale.as_deref(),
                dst_coords,
                visiting,
            ),
            TensorNode::Reshape { out, input, .. } => {
                self.lower_reshape(out, input, dst_coords, visiting)
            }
            TensorNode::Transpose { out, input, perm } => {
                self.lower_transpose(out, input, perm, dst_coords, visiting)
            }
            TensorNode::Slice {
                out,
                input,
                axis,
                start,
                ..
            } => self.lower_slice(out, input, *axis, start, dst_coords, visiting),
            TensorNode::Concat { out, inputs, axis } => {
                self.lower_concat(out, inputs, *axis, dst_coords, visiting)
            }
            TensorNode::Gather {
                out,
                table,
                indices,
                axis,
                batch_dims,
            } => self.lower_gather(
                out,
                table,
                indices,
                *axis,
                *batch_dims,
                dst_coords,
                visiting,
            ),
            TensorNode::Scatter {
                out,
                base,
                indices,
                values,
                axis,
                batch_dims,
                mode,
                null_index,
            } => self.lower_scatter_at_dst(
                out,
                base,
                indices,
                values,
                *axis,
                *batch_dims,
                *mode,
                *null_index,
                dst_coords,
                visiting,
            ),
            TensorNode::TopK {
                input,
                k,
                axis,
                largest,
                ..
            } => self.lower_topk(input, k, *axis, *largest, port, dst_coords, visiting),
            TensorNode::Quantize {
                out_tensor_scale,
                input,
                format,
                ..
            } => self.lower_quantize(
                input,
                *format,
                out_tensor_scale.is_some(),
                port,
                dst_coords,
                visiting,
            ),
            TensorNode::CausalConv1d {
                out,
                state_inout,
                input,
                weight,
                slot_ids,
                positions,
                window,
                scale,
                null_slot_id,
            } => self.lower_causal_conv1d(
                out,
                state_inout,
                input,
                weight,
                slot_ids,
                positions,
                *window,
                *scale,
                *null_slot_id,
                dst_coords,
                visiting,
            ),
            TensorNode::Attention { .. } => {
                Err("Attention is verified by the dedicated online-softmax verifier".to_string())
            }
        }
    }

    fn broadcast_input_coords(
        &self,
        inp_name: &str,
        dst_coords: &[IdxExpr],
    ) -> Result<Vec<IdxExpr>, String> {
        if self.scalar_params.contains(inp_name) {
            return Ok(Vec::new());
        }
        let in_sh = self
            .shapes
            .get(inp_name)
            .ok_or_else(|| format!("unknown input shape `{inp_name}`"))?;
        let out_rank = dst_coords.len();
        let in_rank = in_sh.dims.len();
        if out_rank == 2 && in_rank == 1 && in_sh.axis0_broadcast_1d {
            let d0 = in_sh.dims[0].simplify(&self.spec.dims);
            return Ok(if d0 == ShapeDimExpr::Const(1) {
                vec![IdxExpr::zero()]
            } else {
                vec![dst_coords[0].clone()]
            });
        }
        if in_rank > out_rank {
            return Err(format!(
                "input `{inp_name}` rank ({in_rank}) exceeds output rank ({out_rank})"
            ));
        }
        let pad = out_rank - in_rank;
        let mut coords = Vec::with_capacity(in_rank);
        for (i, dim) in in_sh.dims.iter().enumerate() {
            if dim.simplify(&self.spec.dims) == ShapeDimExpr::Const(1) {
                coords.push(IdxExpr::zero());
            } else {
                coords.push(dst_coords[pad + i].clone());
            }
        }
        Ok(coords)
    }

    fn lower_pointwise(
        &mut self,
        out: &str,
        func: PointwiseOp,
        inputs: &[String],
        const_f64: Option<f64>,
        dst_coords: &[IdxExpr],
        visiting: &mut BTreeSet<String>,
    ) -> Result<TensorExpr, String> {
        let mut args = Vec::with_capacity(inputs.len());
        for inp in inputs {
            let in_coords = self.broadcast_input_coords(inp, dst_coords)?;
            args.push(self.lower_tensor_inner(inp, &in_coords, visiting)?);
        }

        let first = || {
            args.first()
                .cloned()
                .ok_or_else(|| format!("Pointwise `{out}` missing input 0"))
        };
        let second_or_const = || {
            if let Some(b) = args.get(1) {
                Ok(b.clone())
            } else if let Some(c) = const_f64 {
                Ok(TensorExpr::Const(ScalarConst::from_f64(c)))
            } else {
                Err(format!(
                    "Pointwise `{out}` ({func:?}) requires 2 inputs or const_f64"
                ))
            }
        };

        match func {
            PointwiseOp::Add => Ok(expr_add(first()?, second_or_const()?)),
            PointwiseOp::Sub => Ok(expr_sub(first()?, second_or_const()?)),
            PointwiseOp::Mul => Ok(expr_mul(first()?, second_or_const()?)),
            PointwiseOp::Div => Ok(expr_div(first()?, second_or_const()?)),
            PointwiseOp::Max => Ok(expr_binary(BinaryMathOp::Max, first()?, second_or_const()?)),
            PointwiseOp::Min => Ok(expr_binary(BinaryMathOp::Min, first()?, second_or_const()?)),
            PointwiseOp::FloorDiv => Ok(expr_binary(
                BinaryMathOp::FloorDiv,
                first()?,
                second_or_const()?,
            )),
            PointwiseOp::Mod => Ok(expr_binary(BinaryMathOp::Mod, first()?, second_or_const()?)),
            PointwiseOp::CmpEq => Ok(expr_binary(
                BinaryMathOp::CmpEq,
                first()?,
                second_or_const()?,
            )),
            PointwiseOp::CmpLt => Ok(expr_binary(
                BinaryMathOp::CmpLt,
                first()?,
                second_or_const()?,
            )),
            PointwiseOp::CmpLe => Ok(expr_binary(
                BinaryMathOp::CmpLe,
                first()?,
                second_or_const()?,
            )),
            PointwiseOp::Rsqrt => Ok(expr_unary(UnaryMathOp::Rsqrt, first()?)),
            PointwiseOp::Exp => Ok(expr_unary(UnaryMathOp::Exp, first()?)),
            PointwiseOp::Tanh => Ok(expr_unary(UnaryMathOp::Tanh, first()?)),
            PointwiseOp::Silu => Ok(expr_unary(UnaryMathOp::Silu, first()?)),
            PointwiseOp::Neg => Ok(expr_neg(first()?)),
            PointwiseOp::Abs => Ok(expr_unary(UnaryMathOp::Abs, first()?)),
            PointwiseOp::Sqrt => Ok(expr_unary(UnaryMathOp::Sqrt, first()?)),
            PointwiseOp::Log => Ok(expr_unary(UnaryMathOp::Log, first()?)),
            PointwiseOp::Sin => Ok(expr_unary(UnaryMathOp::Sin, first()?)),
            PointwiseOp::Cos => Ok(expr_unary(UnaryMathOp::Cos, first()?)),
            PointwiseOp::Sigmoid => Ok(expr_unary(UnaryMathOp::Sigmoid, first()?)),
            PointwiseOp::Gelu => Ok(expr_unary(UnaryMathOp::Gelu, first()?)),
            PointwiseOp::CastBf16 => {
                Ok(expr_unary(UnaryMathOp::RoundTo(SpecDType::Bf16), first()?))
            }
            PointwiseOp::CastF16 => Ok(expr_unary(UnaryMathOp::RoundTo(SpecDType::F16), first()?)),
            PointwiseOp::CastF32 => Ok(expr_unary(UnaryMathOp::RoundTo(SpecDType::F32), first()?)),
            PointwiseOp::Scale => Ok(expr_mul(
                first()?,
                TensorExpr::Const(ScalarConst::from_f64(const_f64.unwrap_or(1.0))),
            )),
            PointwiseOp::Softcap => {
                let cap = ScalarConst::from_f64(const_f64.unwrap_or(30.0));
                Ok(expr_mul(
                    TensorExpr::Const(cap.clone()),
                    expr_unary(
                        UnaryMathOp::Tanh,
                        expr_div(first()?, TensorExpr::Const(cap)),
                    ),
                ))
            }
            PointwiseOp::Where => {
                let cond = first()?;
                let then_val = args
                    .get(1)
                    .cloned()
                    .ok_or_else(|| format!("Where `{out}` missing then branch input"))?;
                let else_val = if let Some(f_arg) = args.get(2) {
                    f_arg.clone()
                } else if let Some(c) = const_f64 {
                    TensorExpr::Const(ScalarConst::from_f64(c))
                } else {
                    return Err(format!(
                        "Where `{out}` requires 3 inputs or 2 inputs with const_f64"
                    ));
                };
                if let TensorExpr::Const(c) = &cond {
                    return Ok(if !c.is_zero() { then_val } else { else_val });
                }
                if let Some(guard) = self.try_expr_as_idx_guard(&cond) {
                    return Ok(TensorExpr::Ite {
                        cond: vec![guard],
                        then_val: Box::new(then_val),
                        else_val: Box::new(else_val),
                    });
                }
                // General data-dependent condition: encode via 0/1 indicator multiplication.
                if matches!(
                    cond,
                    TensorExpr::Binary {
                        op: BinaryMathOp::CmpEq | BinaryMathOp::CmpLt | BinaryMathOp::CmpLe,
                        ..
                    }
                ) {
                    let one_minus =
                        expr_sub(TensorExpr::Const(ScalarConst::from_int(1)), cond.clone());
                    return Ok(expr_add(
                        expr_mul(cond, then_val),
                        expr_mul(one_minus, else_val),
                    ));
                }
                let is_zero = expr_binary(
                    BinaryMathOp::CmpEq,
                    cond,
                    TensorExpr::Const(ScalarConst::from_int(0)),
                );
                let is_nonzero =
                    expr_sub(TensorExpr::Const(ScalarConst::from_int(1)), is_zero.clone());
                Ok(expr_add(
                    expr_mul(is_nonzero, then_val),
                    expr_mul(is_zero, else_val),
                ))
            }
        }
    }

    fn is_integer_buffer(&self, name: &str) -> bool {
        self.buffer_dtypes.get(name).is_some_and(|dt| {
            matches!(
                dt,
                SpecDType::U8 | SpecDType::U16 | SpecDType::U32 | SpecDType::I32 | SpecDType::U64
            )
        })
    }

    fn try_expr_as_idx(&self, expr: &TensorExpr) -> Option<IdxExpr> {
        match expr {
            TensorExpr::Const(c) => {
                if !c.is_finite_f32() {
                    return None;
                }
                let f = c.to_f64();
                if f.fract() == 0.0 && f >= (i64::MIN as f64) && f <= (i64::MAX as f64) {
                    Some(IdxExpr::constant(f as i64))
                } else {
                    None
                }
            }
            TensorExpr::Load { buf, coords } if self.is_integer_buffer(buf) => {
                Some(IdxExpr::load_int(buf.clone(), coords.clone()))
            }
            TensorExpr::Binary { op, lhs, rhs } => {
                let l = self.try_expr_as_idx(lhs)?;
                let r = self.try_expr_as_idx(rhs)?;
                match op {
                    BinaryMathOp::Add => Some(l.add(&r)),
                    BinaryMathOp::Sub => Some(l.sub(&r)),
                    BinaryMathOp::Mul => {
                        if let Some(c) = l.as_const() {
                            Some(r.scale(c))
                        } else {
                            r.as_const().map(|c| l.scale(c))
                        }
                    }
                    BinaryMathOp::FloorDiv => {
                        r.as_const().filter(|&d| d > 0).map(|d| l.floor_div(d))
                    }
                    BinaryMathOp::Mod => r.as_const().filter(|&d| d > 0).map(|d| l.floor_mod(d)),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn try_expr_as_idx_guard(&self, cond: &TensorExpr) -> Option<IdxGuard> {
        match cond {
            TensorExpr::Load { buf, coords } if self.is_integer_buffer(buf) => Some(IdxGuard::new(
                IdxExpr::load_int(buf.clone(), coords.clone()),
                CmpOp::Ne,
                IdxExpr::zero(),
            )),
            TensorExpr::Binary {
                op: BinaryMathOp::CmpEq,
                lhs,
                rhs,
            } => Some(IdxGuard::new(
                self.try_expr_as_idx(lhs)?,
                CmpOp::Eq,
                self.try_expr_as_idx(rhs)?,
            )),
            TensorExpr::Binary {
                op: BinaryMathOp::CmpLt,
                lhs,
                rhs,
            } => Some(IdxGuard::new(
                self.try_expr_as_idx(lhs)?,
                CmpOp::Lt,
                self.try_expr_as_idx(rhs)?,
            )),
            TensorExpr::Binary {
                op: BinaryMathOp::CmpLe,
                lhs,
                rhs,
            } => Some(IdxGuard::new(
                self.try_expr_as_idx(lhs)?,
                CmpOp::Le,
                self.try_expr_as_idx(rhs)?,
            )),
            _ => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_reduce(
        &mut self,
        out: &str,
        input: &str,
        kind: ReduceKind,
        eps: Option<f64>,
        axis: Option<isize>,
        keepdims: bool,
        dst_coords: &[IdxExpr],
        visiting: &mut BTreeSet<String>,
    ) -> Result<TensorExpr, String> {
        let in_sh = self
            .shapes
            .get(input)
            .cloned()
            .ok_or_else(|| format!("unknown Reduce `{out}` input `{input}`"))?;
        let in_rank = in_sh.dims.len();
        let ax = normalize_axis(axis.unwrap_or(-1), in_rank)?;
        let reduce_dim = in_sh.dims[ax].clone();
        let hi = self.lower_shape_dim_expr(&reduce_dim)?;
        let bound_id = self.fresh_bound_id();

        let in_coords: Vec<IdxExpr> = if keepdims {
            if dst_coords.len() != in_rank {
                return Err(format!(
                    "Reduce `{out}` keepdims rank mismatch: expected {in_rank}, got {}",
                    dst_coords.len()
                ));
            }
            let mut c = dst_coords.to_vec();
            c[ax] = IdxExpr::bound(bound_id);
            c
        } else if in_rank == 1 {
            vec![IdxExpr::bound(bound_id)]
        } else {
            if dst_coords.len() + 1 != in_rank {
                return Err(format!(
                    "Reduce `{out}` rank mismatch: expected {}, got {}",
                    in_rank - 1,
                    dst_coords.len()
                ));
            }
            let mut c = Vec::with_capacity(in_rank);
            c.extend_from_slice(&dst_coords[..ax]);
            c.push(IdxExpr::bound(bound_id));
            c.extend_from_slice(&dst_coords[ax..]);
            c
        };

        let elem = self.lower_tensor_inner(input, &in_coords, visiting)?;
        match kind {
            ReduceKind::Sum => Ok(TensorExpr::Reduce {
                kind: ExprReduceKind::Sum,
                bound_id,
                lo: IdxExpr::zero(),
                hi,
                step: 1,
                body: Box::new(elem),
            }),
            ReduceKind::Max => Ok(TensorExpr::Reduce {
                kind: ExprReduceKind::Max,
                bound_id,
                lo: IdxExpr::zero(),
                hi,
                step: 1,
                body: Box::new(elem),
            }),
            ReduceKind::Min => Ok(TensorExpr::Reduce {
                kind: ExprReduceKind::Min,
                bound_id,
                lo: IdxExpr::zero(),
                hi,
                step: 1,
                body: Box::new(elem),
            }),
            ReduceKind::AbsMax => Ok(TensorExpr::Reduce {
                kind: ExprReduceKind::Max,
                bound_id,
                lo: IdxExpr::zero(),
                hi,
                step: 1,
                body: Box::new(expr_unary(UnaryMathOp::Abs, elem)),
            }),
            ReduceKind::MeanSq => {
                let sum_sq = TensorExpr::Reduce {
                    kind: ExprReduceKind::Sum,
                    bound_id,
                    lo: IdxExpr::zero(),
                    hi,
                    step: 1,
                    body: Box::new(expr_mul(elem.clone(), elem)),
                };
                let denom = self.shape_dim_to_tensor_expr(&reduce_dim)?;
                let mean = expr_div(sum_sq, denom);
                if let Some(ep) = eps
                    && ep != 0.0
                {
                    Ok(expr_add(mean, TensorExpr::Const(ScalarConst::from_f64(ep))))
                } else {
                    Ok(mean)
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_contract(
        &mut self,
        out: &str,
        lhs: &str,
        rhs: &str,
        transpose_rhs: bool,
        lhs_index: Option<&str>,
        rhs_index: Option<&str>,
        dst_coords: &[IdxExpr],
        visiting: &mut BTreeSet<String>,
    ) -> Result<TensorExpr, String> {
        let l_sh = self
            .shapes
            .get(lhs)
            .cloned()
            .ok_or_else(|| format!("unknown Contract `{out}` lhs `{lhs}`"))?;
        let r_sh = self
            .shapes
            .get(rhs)
            .cloned()
            .ok_or_else(|| format!("unknown Contract `{out}` rhs `{rhs}`"))?;

        let k_bound = self.fresh_bound_id();
        let k_idx = IdxExpr::bound(k_bound);

        if lhs_index.is_some() || rhs_index.is_some() {
            if dst_coords.len() < 2 {
                return Err(format!(
                    "indexed Contract `{out}` output rank must be >= 2, got {}",
                    dst_coords.len()
                ));
            }
            let prefix_coords = &dst_coords[..dst_coords.len() - 1];
            let n_coord = &dst_coords[dst_coords.len() - 1];

            let (lhs_coords, k_dim) = if let Some(li_name) = lhs_index {
                let l_row = self.lower_int_index_expr(li_name, prefix_coords)?;
                let kd = l_sh.dims.get(1).cloned().ok_or_else(|| {
                    format!("indexed Contract `{out}` lhs `{lhs}` rank must be >= 2")
                })?;
                (vec![l_row, k_idx.clone()], kd)
            } else {
                let mut lc = prefix_coords.to_vec();
                lc.push(k_idx.clone());
                let kd = l_sh
                    .dims
                    .last()
                    .cloned()
                    .ok_or_else(|| format!("Contract `{out}` lhs `{lhs}` has empty shape"))?;
                (lc, kd)
            };

            let rhs_coords = if let Some(ri_name) = rhs_index {
                let r_grp = self.lower_int_index_expr(ri_name, prefix_coords)?;
                if transpose_rhs {
                    vec![r_grp, n_coord.clone(), k_idx]
                } else {
                    vec![r_grp, k_idx, n_coord.clone()]
                }
            } else if transpose_rhs {
                vec![n_coord.clone(), k_idx]
            } else {
                vec![k_idx, n_coord.clone()]
            };

            let k_hi = self.lower_shape_dim_expr(&k_dim)?;
            let l_expr = self.lower_tensor_inner(lhs, &lhs_coords, visiting)?;
            let r_expr = self.lower_tensor_inner(rhs, &rhs_coords, visiting)?;
            return Ok(TensorExpr::Reduce {
                kind: ExprReduceKind::Sum,
                bound_id: k_bound,
                lo: IdxExpr::zero(),
                hi: k_hi,
                step: 1,
                body: Box::new(expr_mul(l_expr, r_expr)),
            });
        }

        // Standard 1D/2D or N-D batched contraction.
        if dst_coords.len() < 2 {
            return Err(format!(
                "Contract `{out}` output rank must be >= 2, got {}",
                dst_coords.len()
            ));
        }
        let batch_coords = &dst_coords[..dst_coords.len() - 2];
        let m_coord = &dst_coords[dst_coords.len() - 2];
        let n_coord = &dst_coords[dst_coords.len() - 1];

        let (lhs_coords, k_dim) = if l_sh.dims.len() == 1 {
            (vec![k_idx.clone()], l_sh.dims[0].clone())
        } else {
            let l_rank = l_sh.dims.len();
            let mut lc =
                broadcast_batch_coords(batch_coords, &l_sh.dims[..l_rank - 2], &self.spec.dims)?;
            lc.push(m_coord.clone());
            lc.push(k_idx.clone());
            (lc, l_sh.dims[l_rank - 1].clone())
        };

        let r_rank = r_sh.dims.len();
        if r_rank < 2 {
            return Err(format!("Contract `{out}` rhs `{rhs}` must have rank >= 2"));
        }
        let mut rhs_coords =
            broadcast_batch_coords(batch_coords, &r_sh.dims[..r_rank - 2], &self.spec.dims)?;
        if transpose_rhs {
            rhs_coords.push(n_coord.clone());
            rhs_coords.push(k_idx);
        } else {
            rhs_coords.push(k_idx);
            rhs_coords.push(n_coord.clone());
        }

        let k_hi = self.lower_shape_dim_expr(&k_dim)?;
        let l_expr = self.lower_tensor_inner(lhs, &lhs_coords, visiting)?;
        let r_expr = self.lower_tensor_inner(rhs, &rhs_coords, visiting)?;
        Ok(TensorExpr::Reduce {
            kind: ExprReduceKind::Sum,
            bound_id: k_bound,
            lo: IdxExpr::zero(),
            hi: k_hi,
            step: 1,
            body: Box::new(expr_mul(l_expr, r_expr)),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_dequant(
        &mut self,
        out: &str,
        codes: &str,
        scales: &str,
        format: BlockQuantFormat,
        tensor_scale: Option<&str>,
        dst_coords: &[IdxExpr],
        visiting: &mut BTreeSet<String>,
    ) -> Result<TensorExpr, String> {
        if dst_coords.len() < 2 {
            return Err(format!(
                "Dequant `{out}` requires rank >= 2, got {}",
                dst_coords.len()
            ));
        }
        let group_size: i64 = match format {
            BlockQuantFormat::Nvfp4Ue4m3B16 => 16,
            BlockQuantFormat::Mxfp8Ue8m0B32 => 32,
        };
        let code_coords = dst_coords.to_vec();
        let mut scale_coords = dst_coords.to_vec();
        if let Some(last) = scale_coords.last_mut() {
            *last = last.floor_div(group_size);
        }

        let ts_expr = if let Some(ts_name) = tensor_scale {
            let ts_sh = self
                .shapes
                .get(ts_name)
                .cloned()
                .ok_or_else(|| format!("unknown Dequant `{out}` tensor_scale `{ts_name}`"))?;
            let ts_coords = if ts_sh.dims.len() == 1 {
                let d0 = ts_sh.dims[0].simplify(&self.spec.dims);
                if d0 == ShapeDimExpr::Const(1) {
                    vec![IdxExpr::zero()]
                } else {
                    vec![dst_coords[0].clone()]
                }
            } else {
                broadcast_batch_coords(dst_coords, &ts_sh.dims, &self.spec.dims)?
            };
            Some(Box::new(
                self.lower_tensor_inner(ts_name, &ts_coords, visiting)?,
            ))
        } else {
            None
        };

        Ok(TensorExpr::DequantElem {
            format,
            codes_buf: codes.to_string(),
            code_coords,
            scales_buf: scales.to_string(),
            scale_coords,
            tensor_scale: ts_expr,
        })
    }

    fn lower_reshape(
        &mut self,
        out: &str,
        input: &str,
        dst_coords: &[IdxExpr],
        visiting: &mut BTreeSet<String>,
    ) -> Result<TensorExpr, String> {
        let out_sh = self
            .shapes
            .get(out)
            .cloned()
            .ok_or_else(|| format!("unknown Reshape `{out}` output shape"))?;
        let in_sh = self
            .shapes
            .get(input)
            .cloned()
            .ok_or_else(|| format!("unknown Reshape `{out}` input `{input}`"))?;
        let in_coords =
            pullback_reshape_coords(out, &in_sh.dims, &out_sh.dims, dst_coords, &self.spec.dims)?;
        self.lower_tensor_inner(input, &in_coords, visiting)
    }

    fn lower_transpose(
        &mut self,
        out: &str,
        input: &str,
        perm: &[usize],
        dst_coords: &[IdxExpr],
        visiting: &mut BTreeSet<String>,
    ) -> Result<TensorExpr, String> {
        let rank = perm.len();
        if dst_coords.len() != rank {
            return Err(format!(
                "Transpose `{out}` rank mismatch: perm len {rank} != coords len {}",
                dst_coords.len()
            ));
        }
        let mut in_coords = vec![IdxExpr::zero(); rank];
        for (out_ax, &in_ax) in perm.iter().enumerate() {
            if in_ax >= rank {
                return Err(format!(
                    "Transpose `{out}` invalid axis {in_ax} for rank {rank}"
                ));
            }
            in_coords[in_ax] = dst_coords[out_ax].clone();
        }
        self.lower_tensor_inner(input, &in_coords, visiting)
    }

    fn lower_slice(
        &mut self,
        out: &str,
        input: &str,
        axis: isize,
        start: &str,
        dst_coords: &[IdxExpr],
        visiting: &mut BTreeSet<String>,
    ) -> Result<TensorExpr, String> {
        let in_sh = self
            .shapes
            .get(input)
            .cloned()
            .ok_or_else(|| format!("unknown Slice `{out}` input `{input}`"))?;
        let ax = normalize_axis(axis, in_sh.dims.len())?;
        if dst_coords.len() != in_sh.dims.len() {
            return Err(format!(
                "Slice `{out}` rank mismatch: expected {}, got {}",
                in_sh.dims.len(),
                dst_coords.len()
            ));
        }
        let start_dim = ShapeDimExpr::parse(start)?;
        let start_idx = self.lower_shape_dim_expr(&start_dim)?;
        let mut in_coords = dst_coords.to_vec();
        in_coords[ax] = in_coords[ax].add(&start_idx);
        self.lower_tensor_inner(input, &in_coords, visiting)
    }

    fn lower_concat(
        &mut self,
        out: &str,
        inputs: &[String],
        axis: isize,
        dst_coords: &[IdxExpr],
        visiting: &mut BTreeSet<String>,
    ) -> Result<TensorExpr, String> {
        if inputs.is_empty() {
            return Err(format!("Concat `{out}` requires at least one input"));
        }
        let rank = dst_coords.len();
        let ax = normalize_axis(axis, rank)?;

        let mut offsets: Vec<IdxExpr> = Vec::with_capacity(inputs.len() + 1);
        offsets.push(IdxExpr::zero());
        for inp in inputs {
            let sh = self
                .shapes
                .get(inp)
                .cloned()
                .ok_or_else(|| format!("unknown Concat `{out}` input `{inp}`"))?;
            if sh.dims.len() != rank {
                return Err(format!(
                    "Concat `{out}` input `{inp}` rank {} != {rank}",
                    sh.dims.len()
                ));
            }
            let len = self.lower_shape_dim_expr(&sh.dims[ax])?;
            let next_off = offsets
                .last()
                .cloned()
                .unwrap_or_else(IdxExpr::zero)
                .add(&len);
            offsets.push(next_off);
        }

        let last_idx = inputs.len() - 1;
        let mut last_coords = dst_coords.to_vec();
        last_coords[ax] = dst_coords[ax].sub(&offsets[last_idx]);
        let mut acc = self.lower_tensor_inner(&inputs[last_idx], &last_coords, visiting)?;

        for i in (0..last_idx).rev() {
            let mut cur_coords = dst_coords.to_vec();
            cur_coords[ax] = dst_coords[ax].sub(&offsets[i]);
            let cur_expr = self.lower_tensor_inner(&inputs[i], &cur_coords, visiting)?;
            let cond = vec![IdxGuard::new(
                dst_coords[ax].clone(),
                CmpOp::Lt,
                offsets[i + 1].clone(),
            )];
            acc = TensorExpr::Ite {
                cond,
                then_val: Box::new(cur_expr),
                else_val: Box::new(acc),
            };
        }
        Ok(acc)
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_gather(
        &mut self,
        out: &str,
        table: &str,
        indices: &str,
        axis: Option<isize>,
        batch_dims: usize,
        dst_coords: &[IdxExpr],
        visiting: &mut BTreeSet<String>,
    ) -> Result<TensorExpr, String> {
        let t_sh = self
            .shapes
            .get(table)
            .cloned()
            .ok_or_else(|| format!("unknown Gather `{out}` table `{table}`"))?;
        let i_sh = self
            .shapes
            .get(indices)
            .cloned()
            .ok_or_else(|| format!("unknown Gather `{out}` indices `{indices}`"))?;
        let ax = normalize_axis(axis.unwrap_or(0), t_sh.dims.len())?;
        let idx_extra = i_sh.dims.len().checked_sub(batch_dims).ok_or_else(|| {
            format!("Gather `{out}` batch_dims ({batch_dims}) exceeds indices rank")
        })?;
        let expected_rank = t_sh.dims.len() - 1 + idx_extra;
        if dst_coords.len() != expected_rank {
            return Err(format!(
                "Gather `{out}` rank mismatch: expected {expected_rank}, got {}",
                dst_coords.len()
            ));
        }

        let batch_c = &dst_coords[..batch_dims];
        let mid_c = &dst_coords[batch_dims..ax];
        let idx_slice_c = &dst_coords[ax..ax + idx_extra];
        let inner_c = &dst_coords[ax + idx_extra..];

        let mut indices_coords = Vec::with_capacity(i_sh.dims.len());
        indices_coords.extend_from_slice(batch_c);
        indices_coords.extend_from_slice(idx_slice_c);
        let gathered_idx = self.lower_int_index_expr(indices, &indices_coords)?;

        let mut table_coords = Vec::with_capacity(t_sh.dims.len());
        table_coords.extend_from_slice(batch_c);
        table_coords.extend_from_slice(mid_c);
        table_coords.push(gathered_idx);
        table_coords.extend_from_slice(inner_c);

        self.lower_tensor_inner(table, &table_coords, visiting)
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_scatter_at_dst(
        &mut self,
        out: &str,
        base: &str,
        indices: &str,
        values: &str,
        axis: isize,
        batch_dims: usize,
        mode: ScatterMode,
        null_index: Option<i64>,
        dst_coords: &[IdxExpr],
        visiting: &mut BTreeSet<String>,
    ) -> Result<TensorExpr, String> {
        let b_sh = self
            .shapes
            .get(base)
            .cloned()
            .ok_or_else(|| format!("unknown Scatter `{out}` base `{base}`"))?;
        let i_sh = self
            .shapes
            .get(indices)
            .cloned()
            .ok_or_else(|| format!("unknown Scatter `{out}` indices `{indices}`"))?;
        let ax = normalize_axis(axis, b_sh.dims.len())?;
        if dst_coords.len() != b_sh.dims.len() {
            return Err(format!(
                "Scatter `{out}` dst rank mismatch: expected {}, got {}",
                b_sh.dims.len(),
                dst_coords.len()
            ));
        }

        let base_val = self.lower_tensor_inner(base, dst_coords, visiting)?;
        let batch_c = &dst_coords[..batch_dims];
        let mid_c = &dst_coords[batch_dims..ax];
        let target_ax = &dst_coords[ax];
        let inner_c = &dst_coords[ax + 1..];

        match mode {
            ScatterMode::Add => {
                // Sum over every slice coordinate in `indices[batch_dims..]` matching `target_ax`.
                let slice_dims = &i_sh.dims[batch_dims..];
                let mut bound_ids = Vec::with_capacity(slice_dims.len());
                let mut bound_his = Vec::with_capacity(slice_dims.len());
                for d in slice_dims {
                    bound_ids.push(self.fresh_bound_id());
                    bound_his.push(self.lower_shape_dim_expr(d)?);
                }

                let mut indices_coords = batch_c.to_vec();
                for &bid in &bound_ids {
                    indices_coords.push(IdxExpr::bound(bid));
                }
                let idx_expr = self.lower_int_index_expr(indices, &indices_coords)?;

                let mut val_coords = Vec::with_capacity(
                    batch_c.len() + mid_c.len() + bound_ids.len() + inner_c.len(),
                );
                val_coords.extend_from_slice(batch_c);
                val_coords.extend_from_slice(mid_c);
                for &bid in &bound_ids {
                    val_coords.push(IdxExpr::bound(bid));
                }
                val_coords.extend_from_slice(inner_c);
                if let Some(v_sh) = self.shapes.get(values).cloned()
                    && v_sh.dims.len() == val_coords.len()
                {
                    for (c, dim) in val_coords.iter_mut().zip(v_sh.dims.iter()) {
                        if dim.simplify(&self.spec.dims) == ShapeDimExpr::Const(1) {
                            *c = IdxExpr::zero();
                        }
                    }
                }
                let val_expr = self.lower_tensor_inner(values, &val_coords, visiting)?;

                let mut cond = vec![IdxGuard::new(
                    idx_expr.clone(),
                    CmpOp::Eq,
                    target_ax.clone(),
                )];
                if let Some(null_id) = null_index {
                    cond.push(IdxGuard::new(
                        idx_expr,
                        CmpOp::Ne,
                        IdxExpr::constant(null_id),
                    ));
                }
                let mut delta = TensorExpr::Ite {
                    cond,
                    then_val: Box::new(val_expr),
                    else_val: Box::new(TensorExpr::Const(ScalarConst::from_int(0))),
                };
                for (bid, hi) in bound_ids.into_iter().zip(bound_his).rev() {
                    delta = TensorExpr::Reduce {
                        kind: ExprReduceKind::Sum,
                        bound_id: bid,
                        lo: IdxExpr::zero(),
                        hi,
                        step: 1,
                        body: Box::new(delta),
                    };
                }
                Ok(expr_add(base_val, delta))
            }
            ScatterMode::Write => {
                // If `target_ax` is directly `LoadInt(indices, [batch_c..., idx_slice_c...])`,
                // lower to the exact written value guarded by `!= null_index`.
                if target_ax.constant == 0
                    && target_ax.terms.len() == 1
                    && let Some((IdxAtom::LoadInt { buf, coords: ic }, 1)) =
                        target_ax.terms.iter().next()
                    && buf == indices
                    && ic.len() == i_sh.dims.len()
                    && ic[..batch_dims] == *batch_c
                {
                    let idx_slice_c = &ic[batch_dims..];
                    let mut val_coords = Vec::with_capacity(
                        batch_c.len() + mid_c.len() + idx_slice_c.len() + inner_c.len(),
                    );
                    val_coords.extend_from_slice(batch_c);
                    val_coords.extend_from_slice(mid_c);
                    val_coords.extend_from_slice(idx_slice_c);
                    val_coords.extend_from_slice(inner_c);
                    if let Some(v_sh) = self.shapes.get(values).cloned()
                        && v_sh.dims.len() == val_coords.len()
                    {
                        for (c, dim) in val_coords.iter_mut().zip(v_sh.dims.iter()) {
                            if dim.simplify(&self.spec.dims) == ShapeDimExpr::Const(1) {
                                *c = IdxExpr::zero();
                            }
                        }
                    }
                    let val_expr = self.lower_tensor_inner(values, &val_coords, visiting)?;
                    if let Some(null_id) = null_index {
                        return Ok(TensorExpr::Ite {
                            cond: vec![IdxGuard::new(
                                target_ax.clone(),
                                CmpOp::Ne,
                                IdxExpr::constant(null_id),
                            )],
                            then_val: Box::new(val_expr),
                            else_val: Box::new(base_val),
                        });
                    }
                    return Ok(val_expr);
                }
                Err(format!(
                    "Scatter `{out}` (Write mode) requires `lower_scatter_update` at source coordinates"
                ))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_topk(
        &mut self,
        input: &str,
        k: &str,
        axis: isize,
        largest: bool,
        port: OutputPort,
        dst_coords: &[IdxExpr],
        visiting: &mut BTreeSet<String>,
    ) -> Result<TensorExpr, String> {
        let k_expr = ShapeDimExpr::parse(k)?.simplify(&self.spec.dims);
        if k_expr == ShapeDimExpr::Const(0) {
            return Err("TopK k must be >= 1".to_string());
        }
        let in_sh = self
            .shapes
            .get(input)
            .cloned()
            .ok_or_else(|| format!("unknown TopK input `{input}`"))?;
        let ax = normalize_axis(axis, in_sh.dims.len())?;
        if dst_coords.len() != in_sh.dims.len() {
            return Err(format!(
                "TopK rank mismatch: expected {}, got {}",
                in_sh.dims.len(),
                dst_coords.len()
            ));
        }
        let hi = self.lower_shape_dim_expr(&in_sh.dims[ax])?;
        let bound_id = self.fresh_bound_id();
        let mut in_coords = dst_coords.to_vec();
        in_coords[ax] = IdxExpr::bound(bound_id);
        let body = self.lower_tensor_inner(input, &in_coords, visiting)?;

        if k_expr == ShapeDimExpr::Const(1) {
            return match (port, largest) {
                (OutputPort::Primary, true) => Ok(TensorExpr::Reduce {
                    kind: ExprReduceKind::Max,
                    bound_id,
                    lo: IdxExpr::zero(),
                    hi,
                    step: 1,
                    body: Box::new(body),
                }),
                (OutputPort::Primary, false) => Ok(TensorExpr::Reduce {
                    kind: ExprReduceKind::Min,
                    bound_id,
                    lo: IdxExpr::zero(),
                    hi,
                    step: 1,
                    body: Box::new(body),
                }),
                (OutputPort::Indices, true) => Ok(TensorExpr::Reduce {
                    kind: ExprReduceKind::ArgMax,
                    bound_id,
                    lo: IdxExpr::zero(),
                    hi,
                    step: 1,
                    body: Box::new(body),
                }),
                (OutputPort::Indices, false) => Ok(TensorExpr::Reduce {
                    kind: ExprReduceKind::ArgMax,
                    bound_id,
                    lo: IdxExpr::zero(),
                    hi,
                    step: 1,
                    body: Box::new(expr_neg(body)),
                }),
                (other, _) => Err(format!("unexpected TopK output port `{other:?}`")),
            };
        }

        // Validate that `k` lowers to a well-formed affine symbolic bound.
        let _k_hi = self.lower_shape_dim_expr(&k_expr)?;
        let output = match port {
            OutputPort::Primary => TopKOutputKind::Value,
            OutputPort::Indices => TopKOutputKind::Index,
            other => return Err(format!("unexpected TopK output port `{other:?}`")),
        };
        Ok(TensorExpr::TopK {
            output,
            largest,
            tie_break: TopKTieBreak::LowerIndex,
            bound_id,
            lo: IdxExpr::zero(),
            hi,
            rank: dst_coords[ax].clone(),
            body: Box::new(body),
        })
    }

    fn lower_quantize(
        &mut self,
        input: &str,
        format: BlockQuantFormat,
        has_tensor_scale: bool,
        port: OutputPort,
        dst_coords: &[IdxExpr],
        visiting: &mut BTreeSet<String>,
    ) -> Result<TensorExpr, String> {
        let in_sh = self
            .shapes
            .get(input)
            .cloned()
            .ok_or_else(|| format!("unknown Quantize input `{input}`"))?;
        let rank = in_sh.dims.len();
        if rank < 2 || dst_coords.len() != rank {
            return Err(format!(
                "Quantize rank mismatch: expected {rank} (>= 2), got {}",
                dst_coords.len()
            ));
        }
        let group_size: i64 = match format {
            BlockQuantFormat::Nvfp4Ue4m3B16 => 16,
            BlockQuantFormat::Mxfp8Ue8m0B32 => 32,
        };
        let k_dim = in_sh.dims[rank - 1].clone();
        let k_hi = self.lower_shape_dim_expr(&k_dim)?;
        let row_prefix = &dst_coords[..rank - 1];

        let build_row_amax =
            |ctx: &mut Self, vis: &mut BTreeSet<String>| -> Result<TensorExpr, String> {
                let bid = ctx.fresh_bound_id();
                let mut coords = row_prefix.to_vec();
                coords.push(IdxExpr::bound(bid));
                let val = ctx.lower_tensor_inner(input, &coords, vis)?;
                Ok(TensorExpr::Reduce {
                    kind: ExprReduceKind::Max,
                    bound_id: bid,
                    lo: IdxExpr::zero(),
                    hi: k_hi.clone(),
                    step: 1,
                    body: Box::new(expr_unary(UnaryMathOp::Abs, val)),
                })
            };

        let k_divisible = shape_dim_divisible_by(&k_dim, group_size as u64, &self.spec.dims);

        let build_group_amax = |ctx: &mut Self,
                                group_idx: &IdxExpr,
                                vis: &mut BTreeSet<String>|
         -> Result<TensorExpr, String> {
            let bid = ctx.fresh_bound_id();
            let lo = group_idx.scale(group_size);
            let hi = lo.add(&IdxExpr::constant(group_size));
            let mut coords = row_prefix.to_vec();
            coords.push(IdxExpr::bound(bid));
            let val = ctx.lower_tensor_inner(input, &coords, vis)?;
            let abs_val = expr_unary(UnaryMathOp::Abs, val);
            let body = if k_divisible {
                abs_val
            } else {
                TensorExpr::Ite {
                    cond: vec![IdxGuard::new(IdxExpr::bound(bid), CmpOp::Lt, k_hi.clone())],
                    then_val: Box::new(abs_val),
                    else_val: Box::new(TensorExpr::Const(ScalarConst::from_int(0))),
                }
            };
            Ok(TensorExpr::Reduce {
                kind: ExprReduceKind::Max,
                bound_id: bid,
                lo,
                hi,
                step: 1,
                body: Box::new(body),
            })
        };

        match port {
            OutputPort::TensorScale => build_row_amax(self, visiting),
            OutputPort::Scales => {
                let g = &dst_coords[rank - 1];
                let amax = build_group_amax(self, g, visiting)?;
                let ts = if has_tensor_scale {
                    Some(Box::new(build_row_amax(self, visiting)?))
                } else {
                    None
                };
                Ok(TensorExpr::QuantizeScale {
                    format,
                    amax: Box::new(amax),
                    tensor_scale: ts,
                })
            }
            OutputPort::Primary => {
                let k_coord = &dst_coords[rank - 1];
                let g = k_coord.floor_div(group_size);
                let input_elem = self.lower_tensor_inner(input, dst_coords, visiting)?;
                let amax = build_group_amax(self, &g, visiting)?;
                let ts = if has_tensor_scale {
                    Some(Box::new(build_row_amax(self, visiting)?))
                } else {
                    None
                };
                let scale = TensorExpr::QuantizeScale {
                    format,
                    amax: Box::new(amax),
                    tensor_scale: ts.clone(),
                };
                Ok(TensorExpr::QuantizeCode {
                    format,
                    input: Box::new(input_elem),
                    scale: Box::new(scale),
                    tensor_scale: ts,
                })
            }
            other => Err(format!("unexpected Quantize output port `{other:?}`")),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_causal_conv1d(
        &mut self,
        out: &str,
        state_inout: &str,
        input: &str,
        weight: &str,
        slot_ids: &str,
        positions: &str,
        window: u32,
        scale: f64,
        null_slot_id: u32,
        dst_coords: &[IdxExpr],
        visiting: &mut BTreeSet<String>,
    ) -> Result<TensorExpr, String> {
        if dst_coords.len() != 2 {
            return Err(format!(
                "CausalConv1d `{out}` requires 2D [token, channel] coordinates, got {}",
                dst_coords.len()
            ));
        }
        let t = &dst_coords[0];
        let c = &dst_coords[1];
        let win = window.max(1);
        let hist = win - 1;

        let cur_x = self.lower_tensor_inner(input, &[t.clone(), c.clone()], visiting)?;
        let cur_w = self.lower_tensor_inner(
            weight,
            &[c.clone(), IdxExpr::constant(i64::from(hist))],
            visiting,
        )?;
        let mut acc = expr_mul(cur_w, cur_x);

        if hist > 0 {
            let slot = self.lower_int_index_expr(slot_ids, std::slice::from_ref(t))?;
            let pos = self.lower_int_index_expr(positions, std::slice::from_ref(t))?;
            let state_sh = self
                .shapes
                .get(state_inout)
                .cloned()
                .ok_or_else(|| format!("unknown CausalConv1d `{out}` state `{state_inout}`"))?;
            let n_slots = self.lower_shape_dim_expr(&state_sh.dims[0])?;
            let in_sh = self
                .shapes
                .get(input)
                .cloned()
                .ok_or_else(|| format!("unknown CausalConv1d `{out}` input `{input}`"))?;
            let h_dim = in_sh.dims[1].clone();

            let make_state_coords = |ctx: &Self, k_idx: &IdxExpr| -> Result<Vec<IdxExpr>, String> {
                match state_sh.dims.len() {
                    3 => Ok(vec![slot.clone(), k_idx.clone(), c.clone()]),
                    2 => {
                        if hist == 1 && k_idx.is_zero() {
                            Ok(vec![slot.clone(), c.clone()])
                        } else if let Some(k_c) = k_idx.as_const() {
                            let h_idx = ctx.lower_shape_dim_expr(&h_dim)?;
                            Ok(vec![slot.clone(), h_idx.scale(k_c).add(c)])
                        } else if let Some(h_c) = ctx.lower_shape_dim_expr(&h_dim)?.as_const() {
                            Ok(vec![slot.clone(), k_idx.scale(h_c).add(c)])
                        } else {
                            Err(format!(
                                "CausalConv1d `{out}` 2D multi-tap state requires constant channel dim"
                            ))
                        }
                    }
                    other => Err(format!(
                        "CausalConv1d `{out}` state `{state_inout}` unsupported rank {other}"
                    )),
                }
            };

            if hist <= 8 {
                for k in 0..hist {
                    let k_idx = IdxExpr::constant(i64::from(k));
                    let w_tap =
                        self.lower_tensor_inner(weight, &[c.clone(), k_idx.clone()], visiting)?;
                    let st_coords = make_state_coords(self, &k_idx)?;
                    let st_val = TensorExpr::Load {
                        buf: state_inout.to_string(),
                        coords: st_coords,
                    };
                    let cond = vec![
                        IdxGuard::new(
                            slot.clone(),
                            CmpOp::Ne,
                            IdxExpr::constant(i64::from(null_slot_id)),
                        ),
                        IdxGuard::new(slot.clone(), CmpOp::Lt, n_slots.clone()),
                        IdxGuard::new(
                            pos.clone(),
                            CmpOp::Ge,
                            IdxExpr::constant(i64::from(hist - k)),
                        ),
                    ];
                    let guarded_tap = TensorExpr::Ite {
                        cond,
                        then_val: Box::new(st_val),
                        else_val: Box::new(TensorExpr::Const(ScalarConst::from_int(0))),
                    };
                    acc = expr_add(expr_mul(w_tap, guarded_tap), acc);
                }
            } else {
                let bid = self.fresh_bound_id();
                let k_idx = IdxExpr::bound(bid);
                let w_tap =
                    self.lower_tensor_inner(weight, &[c.clone(), k_idx.clone()], visiting)?;
                let st_coords = make_state_coords(self, &k_idx)?;
                let st_val = TensorExpr::Load {
                    buf: state_inout.to_string(),
                    coords: st_coords,
                };
                let cond = vec![
                    IdxGuard::new(
                        slot.clone(),
                        CmpOp::Ne,
                        IdxExpr::constant(i64::from(null_slot_id)),
                    ),
                    IdxGuard::new(slot.clone(), CmpOp::Lt, n_slots.clone()),
                    IdxGuard::new(
                        pos.clone(),
                        CmpOp::Ge,
                        IdxExpr::constant(i64::from(hist)).sub(&k_idx),
                    ),
                ];
                let guarded_tap = TensorExpr::Ite {
                    cond,
                    then_val: Box::new(st_val),
                    else_val: Box::new(TensorExpr::Const(ScalarConst::from_int(0))),
                };
                let hist_sum = TensorExpr::Reduce {
                    kind: ExprReduceKind::Sum,
                    bound_id: bid,
                    lo: IdxExpr::zero(),
                    hi: IdxExpr::constant(i64::from(hist)),
                    step: 1,
                    body: Box::new(expr_mul(w_tap, guarded_tap)),
                };
                acc = expr_add(hist_sum, acc);
            }
        }

        if scale != 1.0 {
            Ok(expr_mul(
                TensorExpr::Const(ScalarConst::from_f64(scale)),
                acc,
            ))
        } else {
            Ok(acc)
        }
    }

    /// Pulls back an integer index tensor through view ops (`Reshape`/`Transpose`/`Slice`) to
    /// an `IdxAtom::LoadInt` on the underlying integer buffer.
    fn lower_int_index_expr(&self, name: &str, coords: &[IdxExpr]) -> Result<IdxExpr, String> {
        let mut cur_name = name;
        let mut cur_coords = coords.to_vec();
        for _ in 0..8 {
            let Some(&(_, node, _)) = self.nodes_by_out.get(cur_name) else {
                return Ok(IdxExpr::load_int(cur_name.to_string(), cur_coords));
            };
            match node {
                TensorNode::Reshape { out, input, .. } => {
                    let out_sh = self
                        .shapes
                        .get(out)
                        .ok_or_else(|| format!("unknown Reshape `{out}` shape"))?;
                    let in_sh = self
                        .shapes
                        .get(input)
                        .ok_or_else(|| format!("unknown Reshape `{input}` shape"))?;
                    cur_coords = pullback_reshape_coords(
                        out,
                        &in_sh.dims,
                        &out_sh.dims,
                        &cur_coords,
                        &self.spec.dims,
                    )?;
                    cur_name = input.as_str();
                }
                TensorNode::Transpose {
                    out, input, perm, ..
                } => {
                    let rank = perm.len();
                    if cur_coords.len() != rank {
                        return Err(format!("Transpose `{out}` index rank mismatch"));
                    }
                    let mut next = vec![IdxExpr::zero(); rank];
                    for (o_ax, &i_ax) in perm.iter().enumerate() {
                        if i_ax >= rank {
                            return Err(format!(
                                "Transpose `{out}` permutation index {i_ax} >= rank {rank}"
                            ));
                        }
                        next[i_ax] = cur_coords[o_ax].clone();
                    }
                    cur_coords = next;
                    cur_name = input.as_str();
                }
                TensorNode::Slice {
                    out,
                    input,
                    axis,
                    start,
                    ..
                } => {
                    let in_sh = self
                        .shapes
                        .get(input)
                        .ok_or_else(|| format!("unknown Slice `{out}` input `{input}`"))?;
                    let ax = normalize_axis(*axis, in_sh.dims.len())?;
                    let s_idx = self.lower_shape_dim_expr(&ShapeDimExpr::parse(start)?)?;
                    cur_coords[ax] = cur_coords[ax].add(&s_idx);
                    cur_name = input.as_str();
                }
                _ => {
                    return Ok(IdxExpr::load_int(cur_name.to_string(), cur_coords));
                }
            }
        }
        Err(format!(
            "integer index tensor `{name}` view chain exceeds maximum depth 8"
        ))
    }
}

fn broadcast_batch_coords(
    out_batch: &[IdxExpr],
    in_batch: &[ShapeDimExpr],
    dims: &BTreeMap<String, DimBound>,
) -> Result<Vec<IdxExpr>, String> {
    if in_batch.len() > out_batch.len() {
        return Err(format!(
            "batch rank ({}) exceeds output batch rank ({})",
            in_batch.len(),
            out_batch.len()
        ));
    }
    let pad = out_batch.len() - in_batch.len();
    let mut coords = Vec::with_capacity(in_batch.len());
    for (i, d) in in_batch.iter().enumerate() {
        if d.simplify(dims) == ShapeDimExpr::Const(1) {
            coords.push(IdxExpr::zero());
        } else {
            coords.push(out_batch[pad + i].clone());
        }
    }
    Ok(coords)
}

fn shape_dim_as_pos_i64(d: &ShapeDimExpr, dims: &BTreeMap<String, DimBound>) -> Option<i64> {
    match d.simplify(dims) {
        ShapeDimExpr::Const(v) if v > 0 => i64::try_from(v).ok(),
        _ => None,
    }
}

fn shape_dim_divisible_by(
    d: &ShapeDimExpr,
    divisor: u64,
    dims: &BTreeMap<String, DimBound>,
) -> bool {
    if divisor == 0 {
        return false;
    }
    if divisor == 1 {
        return true;
    }
    match d.simplify(dims) {
        ShapeDimExpr::Const(v) => v.is_multiple_of(divisor),
        ShapeDimExpr::Sym(sym) => dims.get(&sym).is_some_and(|b| {
            b.eq.is_some_and(|e| e.is_multiple_of(divisor))
                || b.multiple_of
                    .is_some_and(|m| m > 0 && m.is_multiple_of(divisor))
        }),
        ShapeDimExpr::Mul(lhs, rhs) => {
            shape_dim_divisible_by(&lhs, divisor, dims)
                || shape_dim_divisible_by(&rhs, divisor, dims)
        }
        ShapeDimExpr::Add(terms) => terms
            .iter()
            .all(|t| shape_dim_divisible_by(t, divisor, dims)),
        _ => false,
    }
}

/// Computes exact mixed-radix coordinate pullback for `Reshape` after peeling identical leading
/// and trailing axes (so outer/shared symbolic dims stay affine without failing closed).
fn pullback_reshape_coords(
    out_name: &str,
    in_dims: &[ShapeDimExpr],
    out_dims: &[ShapeDimExpr],
    dst_coords: &[IdxExpr],
    dims: &BTreeMap<String, DimBound>,
) -> Result<Vec<IdxExpr>, String> {
    if dst_coords.len() != out_dims.len() {
        return Err(format!(
            "Reshape `{out_name}` rank mismatch: expected {}, got {}",
            out_dims.len(),
            dst_coords.len()
        ));
    }

    let mut lead = 0usize;
    while lead < in_dims.len()
        && lead < out_dims.len()
        && dim_exprs_equivalent(&in_dims[lead], &out_dims[lead], dims)
    {
        lead += 1;
    }
    let mut trail = 0usize;
    while lead + trail < in_dims.len()
        && lead + trail < out_dims.len()
        && dim_exprs_equivalent(
            &in_dims[in_dims.len() - 1 - trail],
            &out_dims[out_dims.len() - 1 - trail],
            dims,
        )
    {
        trail += 1;
    }

    let mid_in = &in_dims[lead..in_dims.len() - trail];
    let mid_out = &out_dims[lead..out_dims.len() - trail];
    let mid_dst = &dst_coords[lead..dst_coords.len() - trail];

    let mid_in_coords: Vec<IdxExpr> = if mid_in.is_empty() {
        Vec::new()
    } else if mid_out.is_empty() {
        // Pure unit-dimension unsqueeze (every dim in `mid_in` must be 1).
        if mid_in
            .iter()
            .all(|d| d.simplify(dims) == ShapeDimExpr::Const(1))
        {
            vec![IdxExpr::zero(); mid_in.len()]
        } else {
            return Err(format!(
                "Reshape `{out_name}` non-unit input dims with empty output slice"
            ));
        }
    } else {
        // Compute constant suffix strides for `mid_out` (outermost `mid_out[0]` may be symbolic).
        let mut out_strides = vec![1i64; mid_out.len()];
        for i in (0..mid_out.len() - 1).rev() {
            let d = shape_dim_as_pos_i64(&mid_out[i + 1], dims).ok_or_else(|| {
                format!(
                    "Reshape `{out_name}` symbolic inner output dim `{}` cannot be pulled back affinely",
                    mid_out[i + 1]
                )
            })?;
            out_strides[i] = out_strides[i + 1]
                .checked_mul(d)
                .ok_or_else(|| format!("Reshape `{out_name}` output stride overflow"))?;
        }
        let mut flat = IdxExpr::zero();
        for (coord, &stride) in mid_dst.iter().zip(&out_strides) {
            flat = flat.add(&coord.scale(stride));
        }

        // Compute constant suffix strides for `mid_in` (outermost `mid_in[0]` may be symbolic).
        let mut in_strides = vec![1i64; mid_in.len()];
        for i in (0..mid_in.len() - 1).rev() {
            let d = shape_dim_as_pos_i64(&mid_in[i + 1], dims).ok_or_else(|| {
                format!(
                    "Reshape `{out_name}` symbolic inner input dim `{}` cannot be pulled back affinely",
                    mid_in[i + 1]
                )
            })?;
            in_strides[i] = in_strides[i + 1]
                .checked_mul(d)
                .ok_or_else(|| format!("Reshape `{out_name}` input stride overflow"))?;
        }

        let mut res = Vec::with_capacity(mid_in.len());
        for i in 0..mid_in.len() {
            if mid_in[i].simplify(dims) == ShapeDimExpr::Const(1) {
                res.push(IdxExpr::zero());
                continue;
            }
            let rem = if i == 0 {
                flat.clone()
            } else {
                flat.floor_mod(in_strides[i - 1])
            };
            res.push(rem.floor_div(in_strides[i]));
        }
        res
    };

    let mut in_coords = Vec::with_capacity(in_dims.len());
    in_coords.extend_from_slice(&dst_coords[..lead]);
    in_coords.extend(mid_in_coords);
    in_coords.extend_from_slice(&dst_coords[dst_coords.len() - trail..]);
    Ok(in_coords)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ptx::VarUniformity;
    use crate::spec::{BufferAccess, NumericsPolicy};

    fn buf(name: &str, dtype: SpecDType, shape: &[&str], access: BufferAccess) -> ParamSpec {
        ParamSpec::Buffer {
            name: name.to_string(),
            dtype,
            shape: shape.iter().map(|s| (*s).to_string()).collect(),
            access,
            null_slot_protected: false,
            elem_invariant: None,
            value_range: None,
            tolerance: None,
        }
    }

    fn alg_numerics() -> NumericsPolicy {
        NumericsPolicy {
            mode: crate::spec::NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        }
    }

    #[test]
    fn lowers_reshape_transpose_slice_concat_gather_pullback() {
        let mut dims = BTreeMap::new();
        dims.insert(
            "B".into(),
            DimBound {
                min: Some(1),
                max: Some(64),
                ..Default::default()
            },
        );
        let spec = OpSpec {
            op_name: "view_chain".into(),
            dims,
            params: vec![
                buf("table", SpecDType::F32, &["32", "16"], BufferAccess::In),
                buf("idx", SpecDType::U32, &["B"], BufferAccess::In),
                buf("extra", SpecDType::F32, &["B", "2", "4"], BufferAccess::In),
                buf("out", SpecDType::F32, &["B", "4", "4"], BufferAccess::Out),
            ],
            numerics: alg_numerics(),
            math: vec![
                TensorNode::Gather {
                    out: "g".into(),
                    table: "table".into(),
                    indices: "idx".into(),
                    axis: Some(0),
                    batch_dims: 0,
                },
                TensorNode::Reshape {
                    out: "r".into(),
                    input: "g".into(),
                    shape: vec!["B".into(), "4".into(), "4".into()],
                },
                TensorNode::Transpose {
                    out: "t".into(),
                    input: "r".into(),
                    perm: vec![0, 2, 1],
                },
                TensorNode::Slice {
                    out: "s".into(),
                    input: "t".into(),
                    axis: 1,
                    start: "2".into(),
                    end: "4".into(),
                },
                TensorNode::Concat {
                    out: "out".into(),
                    inputs: vec!["s".into(), "extra".into()],
                    axis: 1,
                },
            ],
        };
        spec.validate().expect("valid spec");

        let mut vt = VarTable::new();
        let _vb = vt.intern("B", VarUniformity::Grid, Some(1), Some(64), None, false);
        let b_coord = vt.intern("b_i", VarUniformity::Thread, Some(0), Some(63), None, true);
        let h_coord = vt.intern("h_i", VarUniformity::Thread, Some(0), Some(3), None, true);
        let d_coord = vt.intern("d_i", VarUniformity::Thread, Some(0), Some(3), None, true);

        let mut ctx = SpecLowerCtx::new(&spec, &vt).expect("ctx");
        let lowered = ctx
            .lower_output(
                "out",
                &[
                    IdxExpr::var(b_coord),
                    IdxExpr::var(h_coord),
                    IdxExpr::var(d_coord),
                ],
            )
            .expect("lower out");

        let TensorExpr::Ite {
            cond,
            then_val,
            else_val,
        } = lowered
        else {
            panic!("expected Concat Ite, got {lowered}");
        };
        assert_eq!(
            cond,
            vec![IdxGuard::new(
                IdxExpr::var(h_coord),
                CmpOp::Lt,
                IdxExpr::constant(2)
            )]
        );
        // `then_val` pulls through Slice(+2 on axis 1) -> Transpose([0, 2, 1]) -> Reshape([B, 4, 4] -> [B, 16]) -> Gather!
        // Transpose swaps axes 1 and 2, so in `r`: axis 1 = d_coord, axis 2 = h_coord + 2.
        // Flatten `[4, 4]` -> `4 * d_coord + (h_coord + 2)`.
        let expected_then = TensorExpr::Load {
            buf: "table".into(),
            coords: vec![
                IdxExpr::load_int("idx", vec![IdxExpr::var(b_coord)]),
                IdxExpr::var(d_coord)
                    .scale(4)
                    .add(&IdxExpr::var(h_coord))
                    .add(&IdxExpr::constant(2)),
            ],
        };
        assert_eq!(*then_val, expected_then);

        let expected_else = TensorExpr::Load {
            buf: "extra".into(),
            coords: vec![
                IdxExpr::var(b_coord),
                IdxExpr::var(h_coord).sub(&IdxExpr::constant(2)),
                IdxExpr::var(d_coord),
            ],
        };
        assert_eq!(*else_val, expected_else);
    }

    #[test]
    fn lowers_legacy_reduce_rmsnorm_broadcast_and_eps() {
        let mut dims = BTreeMap::new();
        dims.insert(
            "R".into(),
            DimBound {
                min: Some(1),
                max: Some(128),
                ..Default::default()
            },
        );
        dims.insert(
            "D".into(),
            DimBound {
                eq: Some(64),
                ..Default::default()
            },
        );
        let spec = OpSpec {
            op_name: "rmsnorm_sample".into(),
            dims,
            params: vec![
                buf("x", SpecDType::F32, &["R", "D"], BufferAccess::In),
                buf("w", SpecDType::F32, &["D"], BufferAccess::In),
                buf("y", SpecDType::F32, &["R", "D"], BufferAccess::Out),
            ],
            numerics: alg_numerics(),
            math: vec![
                TensorNode::Reduce {
                    out: "ms".into(),
                    input: "x".into(),
                    kind: ReduceKind::MeanSq,
                    eps: Some(1e-5),
                    axis: None,
                    keepdims: false,
                },
                TensorNode::Pointwise {
                    out: "inv".into(),
                    func: PointwiseOp::Rsqrt,
                    inputs: vec!["ms".into()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "normed".into(),
                    func: PointwiseOp::Mul,
                    inputs: vec!["x".into(), "inv".into()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "y".into(),
                    func: PointwiseOp::Mul,
                    inputs: vec!["normed".into(), "w".into()],
                    const_f64: None,
                },
            ],
        };
        spec.validate().expect("valid spec");

        let mut vt = VarTable::new();
        let _vr = vt.intern("R", VarUniformity::Grid, Some(1), Some(128), None, false);
        let r_i = vt.intern("r", VarUniformity::Thread, Some(0), Some(127), None, true);
        let c_i = vt.intern("c", VarUniformity::Thread, Some(0), Some(63), None, true);

        let mut ctx = SpecLowerCtx::new(&spec, &vt).expect("ctx");
        let lowered = ctx
            .lower_output("y", &[IdxExpr::var(r_i), IdxExpr::var(c_i)])
            .expect("lower y");
        let s = lowered.to_string();
        assert!(s.contains("Rsqrt"));
        assert!(s.contains("Sum("));
        assert!(s.contains(&format!("w[v{c_i}]")));
    }

    #[test]
    fn lowers_scatter_update_for_write_and_atomic_add() {
        let mut dims = BTreeMap::new();
        dims.insert(
            "N".into(),
            DimBound {
                eq: Some(16),
                ..Default::default()
            },
        );
        let spec = OpSpec {
            op_name: "scatter_add".into(),
            dims,
            params: vec![
                buf("dst", SpecDType::F32, &["N", "4"], BufferAccess::InOut),
                buf("idx", SpecDType::I32, &["8"], BufferAccess::In),
                buf("vals", SpecDType::F32, &["8", "4"], BufferAccess::In),
            ],
            numerics: alg_numerics(),
            math: vec![TensorNode::Scatter {
                out: "dst".into(),
                base: "dst".into(),
                indices: "idx".into(),
                values: "vals".into(),
                axis: 0,
                batch_dims: 0,
                mode: ScatterMode::Add,
                null_index: Some(-1),
            }],
        };
        spec.validate().expect("valid spec");

        let mut vt = VarTable::new();
        let s_i = vt.intern("s", VarUniformity::Thread, Some(0), Some(7), None, true);
        let d_i = vt.intern("d", VarUniformity::Thread, Some(0), Some(3), None, true);
        let mut ctx = SpecLowerCtx::new(&spec, &vt).expect("ctx");
        let upd = ctx
            .lower_scatter_update(&spec.math[0], &[IdxExpr::var(s_i), IdxExpr::var(d_i)])
            .expect("scatter update");
        assert_eq!(upd.expected_op, StoreOp::AtomicAdd);
        assert_eq!(
            upd.dst_coords,
            vec![
                IdxExpr::load_int("idx", vec![IdxExpr::var(s_i)]),
                IdxExpr::var(d_i),
            ]
        );
        assert_eq!(upd.active_guards.len(), 3);
        assert_eq!(
            upd.value,
            TensorExpr::Load {
                buf: "vals".into(),
                coords: vec![IdxExpr::var(s_i), IdxExpr::var(d_i)],
            }
        );
    }

    #[test]
    fn lowers_dequant_contract_quantize_topk_causal_conv_and_attention() {
        // 1. Dequant -> Contract (NVFP4 with tensor_scale) + Softcap pointwise.
        let mut dims = BTreeMap::new();
        dims.insert(
            "K".into(),
            DimBound {
                eq: Some(32),
                ..Default::default()
            },
        );
        let qgemm_spec = OpSpec {
            op_name: "qgemm_softcap".into(),
            dims,
            params: vec![
                buf("a", SpecDType::F32, &["16", "K"], BufferAccess::In),
                buf(
                    "b_codes",
                    SpecDType::E2m1x2,
                    &["8", "K / 2"],
                    BufferAccess::In,
                ),
                buf(
                    "b_scales",
                    SpecDType::Ue4m3,
                    &["8", "K / 16"],
                    BufferAccess::In,
                ),
                buf("b_ts", SpecDType::F32, &["1"], BufferAccess::In),
                buf("c", SpecDType::F32, &["16", "8"], BufferAccess::Out),
            ],
            numerics: alg_numerics(),
            math: vec![
                TensorNode::Dequant {
                    out: "b_deq".into(),
                    codes: "b_codes".into(),
                    scales: "b_scales".into(),
                    format: BlockQuantFormat::Nvfp4Ue4m3B16,
                    tensor_scale: Some("b_ts".into()),
                },
                TensorNode::Contract {
                    out: "mm".into(),
                    lhs: "a".into(),
                    rhs: "b_deq".into(),
                    transpose_rhs: true,
                    lhs_index: None,
                    rhs_index: None,
                },
                TensorNode::Pointwise {
                    out: "c".into(),
                    func: PointwiseOp::Softcap,
                    inputs: vec!["mm".into()],
                    const_f64: Some(30.0),
                },
            ],
        };
        qgemm_spec.validate().expect("valid qgemm spec");
        let mut vt = VarTable::new();
        let m = vt.intern("m", VarUniformity::Thread, Some(0), Some(15), None, true);
        let n = vt.intern("n", VarUniformity::Thread, Some(0), Some(7), None, true);
        let mut ctx = SpecLowerCtx::new(&qgemm_spec, &vt).expect("ctx");
        let lowered = ctx
            .lower_output("c", &[IdxExpr::var(m), IdxExpr::var(n)])
            .expect("lower c");
        let s = lowered.to_string();
        assert!(s.contains("Tanh"));
        assert!(s.contains("Dequant::Nvfp4Ue4m3B16"));
        assert!(s.contains("floordiv(b0, 16)"));

        // 2. Quantize (all 3 ports: Primary, Scales, TensorScale).
        let quant_spec = OpSpec {
            op_name: "quantize_nvfp4".into(),
            dims: BTreeMap::new(),
            params: vec![
                buf("x", SpecDType::F32, &["4", "32"], BufferAccess::In),
                buf("qc", SpecDType::E2m1x2, &["4", "16"], BufferAccess::Out),
                buf("qs", SpecDType::Ue4m3, &["4", "2"], BufferAccess::Out),
                buf("qts", SpecDType::F32, &["4"], BufferAccess::Out),
            ],
            numerics: alg_numerics(),
            math: vec![TensorNode::Quantize {
                out_codes: "qc".into(),
                out_scales: "qs".into(),
                out_tensor_scale: Some("qts".into()),
                input: "x".into(),
                format: BlockQuantFormat::Nvfp4Ue4m3B16,
            }],
        };
        quant_spec.validate().expect("valid quant spec");
        let mut qctx = SpecLowerCtx::new(&quant_spec, &vt).expect("qctx");
        let qc = qctx
            .lower_output("qc", &[IdxExpr::var(m), IdxExpr::var(n)])
            .expect("qc");
        assert!(matches!(qc, TensorExpr::QuantizeCode { .. }));
        let qs = qctx
            .lower_output("qs", &[IdxExpr::var(m), IdxExpr::zero()])
            .expect("qs");
        assert!(matches!(qs, TensorExpr::QuantizeScale { .. }));
        let qts = qctx.lower_output("qts", &[IdxExpr::var(m)]).expect("qts");
        assert!(matches!(
            qts,
            TensorExpr::Reduce {
                kind: ExprReduceKind::Max,
                ..
            }
        ));

        // 3. TopK k == 1 -> MaxOver & ArgMaxOver; k == 2 -> ranked value and index.
        let topk1_spec = OpSpec {
            op_name: "topk1".into(),
            dims: BTreeMap::new(),
            params: vec![
                buf("x", SpecDType::F32, &["4", "16"], BufferAccess::In),
                buf("vals", SpecDType::F32, &["4", "1"], BufferAccess::Out),
                buf("idxs", SpecDType::U32, &["4", "1"], BufferAccess::Out),
            ],
            numerics: alg_numerics(),
            math: vec![TensorNode::TopK {
                out_values: Some("vals".into()),
                out_indices: Some("idxs".into()),
                input: "x".into(),
                k: "1".into(),
                axis: -1,
                largest: true,
            }],
        };
        topk1_spec.validate().expect("valid topk1");
        let mut tctx = SpecLowerCtx::new(&topk1_spec, &vt).expect("tctx");
        let tv = tctx
            .lower_output("vals", &[IdxExpr::var(m), IdxExpr::zero()])
            .expect("vals");
        let ti = tctx
            .lower_output("idxs", &[IdxExpr::var(m), IdxExpr::zero()])
            .expect("idxs");
        assert!(matches!(
            tv,
            TensorExpr::Reduce {
                kind: ExprReduceKind::Max,
                ..
            }
        ));
        assert!(matches!(
            ti,
            TensorExpr::Reduce {
                kind: ExprReduceKind::ArgMax,
                ..
            }
        ));

        let topk2_spec = OpSpec {
            op_name: "topk2".into(),
            dims: BTreeMap::new(),
            params: vec![
                buf("x", SpecDType::F32, &["4", "16"], BufferAccess::In),
                buf("vals", SpecDType::F32, &["4", "2"], BufferAccess::Out),
                buf("idxs", SpecDType::U32, &["4", "2"], BufferAccess::Out),
            ],
            numerics: alg_numerics(),
            math: vec![TensorNode::TopK {
                out_values: Some("vals".into()),
                out_indices: Some("idxs".into()),
                input: "x".into(),
                k: "2".into(),
                axis: -1,
                largest: true,
            }],
        };
        topk2_spec.validate().expect("valid topk2");
        let mut t2ctx = SpecLowerCtx::new(&topk2_spec, &vt).expect("t2ctx");
        let tv2 = t2ctx
            .lower_output("vals", &[IdxExpr::var(m), IdxExpr::constant(1)])
            .expect("topk2 vals");
        let ti2 = t2ctx
            .lower_output("idxs", &[IdxExpr::var(m), IdxExpr::constant(1)])
            .expect("topk2 idxs");
        assert!(matches!(
            tv2,
            TensorExpr::TopK {
                output: TopKOutputKind::Value,
                largest: true,
                tie_break: TopKTieBreak::LowerIndex,
                rank,
                ..
            } if rank == IdxExpr::constant(1)
        ));
        assert!(matches!(
            ti2,
            TensorExpr::TopK {
                output: TopKOutputKind::Index,
                largest: true,
                tie_break: TopKTieBreak::LowerIndex,
                rank,
                ..
            } if rank == IdxExpr::constant(1)
        ));

        // 4. CausalConv1d lowers guarded rolling history + current tap + scale.
        let cc_spec = OpSpec {
            op_name: "conv1d_unit".into(),
            dims: BTreeMap::new(),
            params: vec![
                buf("x", SpecDType::F32, &["4", "8"], BufferAccess::In),
                buf("w", SpecDType::F32, &["8", "2"], BufferAccess::In),
                buf("st", SpecDType::F32, &["8", "1", "8"], BufferAccess::InOut),
                buf("slots", SpecDType::U32, &["4"], BufferAccess::In),
                buf("pos", SpecDType::U32, &["4"], BufferAccess::In),
                buf("y", SpecDType::F32, &["4", "8"], BufferAccess::Out),
            ],
            numerics: alg_numerics(),
            math: vec![TensorNode::CausalConv1d {
                out: "y".into(),
                state_inout: "st".into(),
                input: "x".into(),
                weight: "w".into(),
                slot_ids: "slots".into(),
                positions: "pos".into(),
                window: 2,
                scale: 0.5,
                null_slot_id: 0,
            }],
        };
        cc_spec.validate().expect("valid causal conv");
        let mut cctx = SpecLowerCtx::new(&cc_spec, &vt).expect("cctx");
        let ccy = cctx
            .lower_output("y", &[IdxExpr::var(m), IdxExpr::var(n)])
            .expect("ccy");
        let ccs = ccy.to_string();
        assert!(ccs.contains("ite("));
        assert!(ccs.contains("st["));
        assert!(ccs.contains("1*2^-1"));

        // 5. Attention returns dedicated-verifier Err cleanly.
        let attn_spec = OpSpec {
            op_name: "attn_unit".into(),
            dims: BTreeMap::new(),
            params: vec![
                buf("q", SpecDType::F32, &["4", "8"], BufferAccess::In),
                buf("k", SpecDType::F32, &["4", "8"], BufferAccess::In),
                buf("v", SpecDType::F32, &["4", "8"], BufferAccess::In),
                buf("o", SpecDType::F32, &["4", "8"], BufferAccess::Out),
            ],
            numerics: alg_numerics(),
            math: vec![TensorNode::Attention {
                out: "o".into(),
                q: "q".into(),
                k: "k".into(),
                v: "v".into(),
                scale: 0.25,
                causal: true,
                swa_window: None,
                varlen_cu_seqlens: None,
                out_lse: None,
                page_table: None,
                kv_lens: None,
                score_softcap: None,
                score_bias: None,
                sinks: None,
            }],
        };
        attn_spec.validate().expect("valid attn");
        let mut actx = SpecLowerCtx::new(&attn_spec, &vt).expect("actx");
        assert!(
            actx.lower_output("o", &[IdxExpr::var(m), IdxExpr::var(n)])
                .is_err()
        );
    }

    #[test]
    fn multi_output_inout_scatter_preserves_pre_update_state_reads() {
        let mut vt = VarTable::new();
        let b = vt.fresh("b", VarUniformity::Thread, Some(0), Some(3), None);
        let h = vt.fresh("h", VarUniformity::Thread, Some(0), Some(1), None);
        let dv = vt.fresh("dv", VarUniformity::Thread, Some(0), Some(3), None);

        let spec = OpSpec {
            op_name: "slot_inout_projection_unit".into(),
            dims: BTreeMap::new(),
            params: vec![
                buf(
                    "state",
                    SpecDType::F32,
                    &["8", "2", "4", "4"],
                    BufferAccess::InOut,
                ),
                buf("slot_ids", SpecDType::U32, &["4"], BufferAccess::In),
                buf("k", SpecDType::F32, &["4", "2", "4"], BufferAccess::In),
                buf("q", SpecDType::F32, &["4", "2", "4"], BufferAccess::In),
                buf("out", SpecDType::F32, &["4", "2", "4"], BufferAccess::Out),
            ],
            numerics: alg_numerics(),
            math: vec![
                TensorNode::Gather {
                    out: "s_cur".into(),
                    table: "state".into(),
                    indices: "slot_ids".into(),
                    axis: Some(0),
                    batch_dims: 0,
                },
                TensorNode::Reshape {
                    out: "k_4d".into(),
                    input: "k".into(),
                    shape: vec!["4".into(), "2".into(), "4".into(), "1".into()],
                },
                TensorNode::Pointwise {
                    out: "s_new".into(),
                    func: PointwiseOp::Add,
                    inputs: vec!["s_cur".into(), "k_4d".into()],
                    const_f64: None,
                },
                TensorNode::Scatter {
                    out: "state".into(),
                    base: "state".into(),
                    indices: "slot_ids".into(),
                    values: "s_new".into(),
                    axis: 0,
                    batch_dims: 0,
                    mode: ScatterMode::Write,
                    null_index: Some(0),
                },
                TensorNode::Reshape {
                    out: "q_4d".into(),
                    input: "q".into(),
                    shape: vec!["4".into(), "2".into(), "4".into(), "1".into()],
                },
                TensorNode::Pointwise {
                    out: "oq".into(),
                    func: PointwiseOp::Mul,
                    inputs: vec!["s_new".into(), "q_4d".into()],
                    const_f64: None,
                },
                TensorNode::Reduce {
                    out: "out".into(),
                    input: "oq".into(),
                    kind: ReduceKind::Sum,
                    eps: None,
                    axis: Some(2),
                    keepdims: false,
                },
            ],
        };
        spec.validate().expect("valid multi-output inout spec");
        let mut ctx = SpecLowerCtx::new(&spec, &vt).expect("ctx");
        let out_expr = ctx
            .lower_output("out", &[IdxExpr::var(b), IdxExpr::var(h), IdxExpr::var(dv)])
            .expect("lower out");
        let rendered = out_expr.to_string();
        assert!(
            rendered.contains("state["),
            "expected pre-update state load in out: {rendered}"
        );
        // Must NOT re-expand the Scatter `ite(...)` when `s_cur` reads pre-update `state`.
        assert!(
            !rendered.contains("ite("),
            "out must read pre-update state via s_cur, not re-expand post-update Scatter: {rendered}"
        );
    }
}
