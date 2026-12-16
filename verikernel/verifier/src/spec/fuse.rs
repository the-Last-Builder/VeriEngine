//! Pure mathematical `OpSpec` fusion (`fuse_op_specs`) and differential evaluation equivalence
//! checking (`check_fusion_eval_equivalence`).
//!
//! Deterministically composes an ordered sequence of validated component [`OpSpec`]s into a single
//! fused [`OpSpec`] without relying on hand-authored fused specifications:
//! - Unifies symbolic dimensions across stages via Union-Find and intersects [`DimBound`]s.
//! - Eliminates dead intermediate buffers while preserving externally live outputs and `in_out`
//!   semantics via deterministic SSA renaming.
//! - Under [`CastElisionPolicy::Mathematical`], elides internal storage-epilogue casts
//!   (`CastBf16` / `CastF16` / `CastF32` matching the producer output buffer's storage dtype) on
//!   `ExactAlgebraic` producer->consumer edges while keeping root `Cast*` epilogues at `depth == 0`
//!   on externally live outputs. Explicit `Quantize`/`Dequant` and `ExactBitwise` stages are
//!   never silently stripped.
//! - Propagates `value_range`, `elem_invariant`, `null_slot_protected`, `numerics`, and
//!   per-output `ErrorTolerance` fail-closed, then validates the resulting `OpSpec`.

use super::eval::eval_op_spec_stage;
use super::{
    BufferAccess, BufferElemInvariant, ConcreteInputs, DimBound, ErrorTolerance, NumericsMode,
    NumericsPolicy, OpSpec, OutputPort, ParamSpec, PointwiseOp, ShapeDimExpr, SpecDType,
    TensorNode, ValueRange, dim_exprs_equivalent, eval_op_spec,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

const MAX_DIM_BOUND: u64 = 1u64 << 48;

/// Policy controlling how storage-epilogue casts (`CastBf16` / `CastF16` / `CastF32`)
/// on internal fused producer->consumer edges are handled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CastElisionPolicy {
    /// Pure mathematical composition under `ExactAlgebraic`: when an `ExactAlgebraic` producer
    /// stage ends with a trailing `CastBf16`/`CastF16`/`CastF32` matching its output buffer's
    /// storage dtype, internal consumers wire directly to the pre-cast mathematical tensor.
    /// Live external outputs retain their root `Cast*` epilogue at `depth == 0`.
    /// Explicit `Quantize`/`Dequant` nodes and `ExactBitwise` stages are preserved verbatim.
    #[default]
    Mathematical,
    /// Preserves all producer `Cast*` nodes verbatim even on internal producer->consumer edges.
    Preserve,
}

/// Reference to a symbolic dimension inside a specific stage of a [`SpecFusionRequest`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct StageDimRef {
    pub stage: usize,
    pub dim: String,
}

/// Recorded mapping from one component stage's symbolic dimension to its canonical fused name.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct StageDimMapping {
    pub stage: usize,
    pub stage_dim: String,
    pub fused_dim: String,
}

/// One ordered operator stage in a [`SpecFusionRequest`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FusionStage {
    /// Component operator specification (validated before fusion).
    pub spec: OpSpec,
    /// Mapping from each `ParamSpec` name in `spec.params` to a logical tensor/scalar name
    /// in the fused composition.
    pub args: BTreeMap<String, String>,
}

/// Declarative request to mathematically compose an ordered sequence of component [`OpSpec`]s
/// into a single fused [`OpSpec`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpecFusionRequest {
    /// Name of the resulting fused `OpSpec`.
    pub fused_op_name: String,
    /// Ordered sequence of at least 2 component operator stages (sequential composition).
    pub stages: Vec<FusionStage>,
    /// Logical buffer names that remain externally observable after the fused op completes.
    /// Any buffer written inside `stages` and absent from `live_outputs` is eliminated as an
    /// internal intermediate wire.
    pub live_outputs: Vec<String>,
    /// Optional explicit dimension unification groups: `canonical_name -> [(stage, dim), ...]`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub dim_aliases: BTreeMap<String, Vec<StageDimRef>>,
    /// Optional explicit per-output `ErrorTolerance` overrides keyed by logical output buffer name.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub output_tolerances: BTreeMap<String, ErrorTolerance>,
    /// Policy for storage-epilogue casts on internal producer->consumer edges.
    #[serde(default)]
    pub cast_elision: CastElisionPolicy,
}

/// Result of mathematically fusing component [`OpSpec`]s.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpecFusionResult {
    /// Validated fused `OpSpec` ready for `verikernel verify` and `verikernel compile`.
    pub spec: OpSpec,
    /// Logical buffer names eliminated as purely internal intermediates.
    pub eliminated_intermediates: Vec<String>,
    /// Deterministic mapping from each component `(stage, stage_dim)` to its canonical fused dim.
    pub dim_map: Vec<StageDimMapping>,
    /// Provenance notes for internal storage-epilogue casts elided under mathematical semantics.
    pub elided_casts: Vec<String>,
}

/// Collect-all-errors diagnostic returned when [`fuse_op_specs`] rejects a fusion request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FusionError {
    pub errors: Vec<String>,
}

impl FusionError {
    fn from_errors(errors: Vec<String>) -> Self {
        Self { errors }
    }
}

impl fmt::Display for FusionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "spec fusion error: {}", self.errors.join("; "))
    }
}

impl std::error::Error for FusionError {}

// ============================================================================
// Union-Find for Cross-Stage Dimension Unification
// ============================================================================

struct DimUnionFind {
    keys: Vec<(usize, String)>,
    index: BTreeMap<(usize, String), usize>,
    parent: Vec<usize>,
    const_eq: Vec<Option<u64>>,
}

impl DimUnionFind {
    fn new(stages: &[FusionStage]) -> Self {
        let mut keys = Vec::new();
        let mut index = BTreeMap::new();
        for (stage_idx, stage) in stages.iter().enumerate() {
            for dim_name in stage.spec.dims.keys() {
                let id = keys.len();
                keys.push((stage_idx, dim_name.clone()));
                index.insert((stage_idx, dim_name.clone()), id);
            }
        }
        let n = keys.len();
        let parent = (0..n).collect();
        let const_eq = vec![None; n];
        Self {
            keys,
            index,
            parent,
            const_eq,
        }
    }

    fn id_of(&self, stage: usize, dim: &str) -> Option<usize> {
        self.index.get(&(stage, dim.to_owned())).copied()
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[x];
            self.parent[x] = self.parent[p];
            x = p;
        }
        x
    }

    fn union(&mut self, a: usize, b: usize, errs: &mut Vec<String>) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return;
        }
        let (keep, drop) = if ra < rb { (ra, rb) } else { (rb, ra) };
        self.parent[drop] = keep;
        match (self.const_eq[keep], self.const_eq[drop]) {
            (Some(c1), Some(c2)) if c1 != c2 => {
                errs.push(format!(
                    "conflicting constant dimension constraints ({c1} vs {c2}) unifying `{}` and `{}`",
                    fmt_stage_dim(&self.keys[a]),
                    fmt_stage_dim(&self.keys[b]),
                ));
            }
            (None, Some(c)) => {
                self.const_eq[keep] = Some(c);
            }
            _ => {}
        }
    }

    fn constrain_const(&mut self, id: usize, val: u64, ctx: &str, errs: &mut Vec<String>) {
        let r = self.find(id);
        match self.const_eq[r] {
            Some(prev) if prev != val => {
                errs.push(format!(
                    "{ctx}: conflicting constant dimension constraint on `{}` ({prev} vs {val})",
                    fmt_stage_dim(&self.keys[id]),
                ));
            }
            _ => {
                self.const_eq[r] = Some(val);
            }
        }
    }
}

fn fmt_stage_dim(k: &(usize, String)) -> String {
    format!("stage[{}].{}", k.0, k.1)
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn lcm_u64(a: u64, b: u64) -> Option<u64> {
    if a == 0 || b == 0 {
        return None;
    }
    let g = gcd_u64(a, b);
    (a / g).checked_mul(b)
}

fn unify_shape_exprs(
    uf: &mut DimUnionFind,
    stage_a: usize,
    expr_a: &ShapeDimExpr,
    stage_b: usize,
    expr_b: &ShapeDimExpr,
    ctx: &str,
    errs: &mut Vec<String>,
) {
    match (expr_a, expr_b) {
        (ShapeDimExpr::Const(c1), ShapeDimExpr::Const(c2)) => {
            if c1 != c2 {
                errs.push(format!(
                    "{ctx}: incompatible constant shape dimensions `{c1}` vs `{c2}`"
                ));
            }
        }
        (ShapeDimExpr::Sym(a), ShapeDimExpr::Sym(b)) => {
            if let (Some(ia), Some(ib)) = (uf.id_of(stage_a, a), uf.id_of(stage_b, b)) {
                uf.union(ia, ib, errs);
            }
        }
        (ShapeDimExpr::Sym(a), ShapeDimExpr::Const(c)) => {
            if let Some(ia) = uf.id_of(stage_a, a) {
                uf.constrain_const(ia, *c, ctx, errs);
            }
        }
        (ShapeDimExpr::Const(c), ShapeDimExpr::Sym(b)) => {
            if let Some(ib) = uf.id_of(stage_b, b) {
                uf.constrain_const(ib, *c, ctx, errs);
            }
        }
        (
            ShapeDimExpr::DivConst {
                sym: a,
                divisor: d1,
            },
            ShapeDimExpr::DivConst {
                sym: b,
                divisor: d2,
            },
        ) if d1 == d2 => {
            if let (Some(ia), Some(ib)) = (uf.id_of(stage_a, a), uf.id_of(stage_b, b)) {
                uf.union(ia, ib, errs);
            }
        }
        (ShapeDimExpr::DivConst { sym: a, divisor: d }, ShapeDimExpr::Const(c)) => {
            if let Some(prod) = c.checked_mul(*d)
                && let Some(ia) = uf.id_of(stage_a, a)
            {
                uf.constrain_const(ia, prod, ctx, errs);
            }
        }
        (ShapeDimExpr::Const(c), ShapeDimExpr::DivConst { sym: b, divisor: d }) => {
            if let Some(prod) = c.checked_mul(*d)
                && let Some(ib) = uf.id_of(stage_b, b)
            {
                uf.constrain_const(ib, prod, ctx, errs);
            }
        }
        (ShapeDimExpr::CeilDiv(inner_a, d1), ShapeDimExpr::CeilDiv(inner_b, d2)) if d1 == d2 => {
            unify_shape_exprs(uf, stage_a, inner_a, stage_b, inner_b, ctx, errs);
        }
        (ShapeDimExpr::Mul(l1, r1), ShapeDimExpr::Mul(l2, r2)) => {
            match (l1.as_ref(), r1.as_ref(), l2.as_ref(), r2.as_ref()) {
                (ShapeDimExpr::Const(c1), other1, ShapeDimExpr::Const(c2), other2)
                | (other1, ShapeDimExpr::Const(c1), other2, ShapeDimExpr::Const(c2))
                | (ShapeDimExpr::Const(c1), other1, other2, ShapeDimExpr::Const(c2))
                | (other1, ShapeDimExpr::Const(c1), ShapeDimExpr::Const(c2), other2)
                    if c1 == c2 =>
                {
                    unify_shape_exprs(uf, stage_a, other1, stage_b, other2, ctx, errs);
                }
                _ => {
                    // Defer complex multiplicative expressions to post-unification equivalence check.
                }
            }
        }
        _ => {
            // Defer non-trivial algebraic forms (e.g. `K + K` vs `2 * K`) to post-unification
            // `dim_exprs_equivalent` verification.
        }
    }
}

fn intersect_dim_bounds(
    dim_label: &str,
    bounds: &[DimBound],
    extra_eq: Option<u64>,
    errs: &mut Vec<String>,
) -> DimBound {
    let mut eq = extra_eq;
    let mut min: Option<u64> = None;
    let mut max: Option<u64> = None;
    let mut multiple_of: Option<u64> = None;

    for b in bounds {
        if let Some(e) = b.eq {
            match eq {
                Some(prev) if prev != e => {
                    errs.push(format!(
                        "dim `{dim_label}` has conflicting exact bounds ({prev} vs {e})"
                    ));
                }
                _ => eq = Some(e),
            }
        }
        if let Some(lo) = b.min {
            min = Some(min.map_or(lo, |cur| cur.max(lo)));
        }
        if let Some(hi) = b.max {
            max = Some(max.map_or(hi, |cur| cur.min(hi)));
        }
        if let Some(m) = b.multiple_of {
            multiple_of = match multiple_of {
                None => Some(m),
                Some(cur) => match lcm_u64(cur, m) {
                    Some(v) if v <= MAX_DIM_BOUND => Some(v),
                    _ => {
                        errs.push(format!(
                            "dim `{dim_label}` combined multiple_of lcm({cur}, {m}) overflows safe bound"
                        ));
                        Some(cur)
                    }
                },
            };
        }
    }

    if let Some(e) = eq {
        if let Some(lo) = min
            && e < lo
        {
            errs.push(format!(
                "dim `{dim_label}` exact value {e} violates intersected min {lo}"
            ));
        }
        if let Some(hi) = max
            && e > hi
        {
            errs.push(format!(
                "dim `{dim_label}` exact value {e} violates intersected max {hi}"
            ));
        }
        if let Some(m) = multiple_of
            && m > 0
            && e % m != 0
        {
            errs.push(format!(
                "dim `{dim_label}` exact value {e} is not divisible by multiple_of {m}"
            ));
        }
    } else if let (Some(lo), Some(hi)) = (min, max) {
        if lo > hi {
            errs.push(format!(
                "dim `{dim_label}` has empty intersected range [{lo}, {hi}]"
            ));
        } else if let Some(m) = multiple_of
            && m > 0
        {
            let first_mult = lo.div_ceil(m).saturating_mul(m);
            if first_mult > hi {
                errs.push(format!(
                    "dim `{dim_label}` has no multiple of {m} within intersected range [{lo}, {hi}]"
                ));
            }
        }
    }

    DimBound {
        min,
        max,
        eq,
        multiple_of,
    }
}

fn intersect_value_ranges(
    label: &str,
    ranges: &[ValueRange],
    errs: &mut Vec<String>,
) -> Option<ValueRange> {
    let mut iter = ranges.iter().copied();
    let mut acc = iter.next()?;
    for r in iter {
        acc.min = acc.min.max(r.min);
        acc.max = acc.max.min(r.max);
    }
    if acc.min > acc.max {
        errs.push(format!(
            "{label} has empty intersected value_range [{}, {}]",
            acc.min, acc.max
        ));
    }
    Some(acc)
}

fn combine_elem_invariants(invs: &[BufferElemInvariant]) -> Option<BufferElemInvariant> {
    let mut iter = invs.iter().copied();
    let mut acc = iter.next()?;
    for inv in iter {
        acc = match (acc, inv) {
            (BufferElemInvariant::Unique, _) | (_, BufferElemInvariant::Unique) => {
                BufferElemInvariant::Unique
            }
            (
                BufferElemInvariant::UniqueExcept { value: a },
                BufferElemInvariant::UniqueExcept { value: b },
            ) => {
                if a == b {
                    BufferElemInvariant::UniqueExcept { value: a }
                } else {
                    // `UniqueExcept(a) && UniqueExcept(b)` with `a != b` implies strict `Unique`.
                    BufferElemInvariant::Unique
                }
            }
        };
    }
    Some(acc)
}

// ============================================================================
// Logical Parameter & Buffer Analysis
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LogicalKind {
    Buffer,
    Scalar,
}

#[derive(Clone, Debug)]
struct BufferOccurrence {
    stage: usize,
    param_name: String,
    shape: Vec<String>,
    access: BufferAccess,
    null_slot_protected: bool,
    elem_invariant: Option<BufferElemInvariant>,
    value_range: Option<ValueRange>,
}

#[derive(Clone, Debug)]
struct ScalarOccurrence {
    stage: usize,
    binds_dim: Option<String>,
    positive: bool,
    value_range: Option<ValueRange>,
}

#[derive(Clone, Debug)]
struct LogicalBufferSummary {
    dtype: SpecDType,
    occurrences: Vec<BufferOccurrence>,
    first_read_before_write: bool,
    ever_written: bool,
    last_write_stage: Option<(usize, String)>,
    is_live_output: bool,
    causal_conv_state_stages: Vec<usize>,
    causal_conv_slot_id_stages: Vec<usize>,
}

impl LogicalBufferSummary {
    /// Classifies how this logical buffer appears (or disappears) in the fused `OpSpec.params`.
    fn fused_access(&self) -> Option<BufferAccess> {
        if !self.ever_written {
            Some(BufferAccess::In)
        } else if self.is_live_output {
            if self.first_read_before_write {
                Some(BufferAccess::InOut)
            } else {
                Some(BufferAccess::Out)
            }
        } else if self.first_read_before_write {
            // Read initially, then overwritten in-place, and dead at fused exit:
            // fused kernel only needs read access to the initial value.
            Some(BufferAccess::In)
        } else {
            // Purely internal dead intermediate.
            None
        }
    }
}

#[derive(Clone, Debug)]
struct LogicalScalarSummary {
    dtype: SpecDType,
    occurrences: Vec<ScalarOccurrence>,
}

// ============================================================================
// TensorNode Rewriting Helpers (All 14 Primitives)
// ============================================================================

pub(crate) fn trailing_storage_cast_op(
    node: &TensorNode,
    out_param: &str,
    buf_dtype: SpecDType,
) -> Option<(PointwiseOp, String)> {
    let TensorNode::Pointwise {
        out,
        func,
        inputs,
        const_f64: None,
    } = node
    else {
        return None;
    };
    if out != out_param || inputs.len() != 1 {
        return None;
    }
    let matches_storage = matches!(
        (func, buf_dtype),
        (PointwiseOp::CastBf16, SpecDType::Bf16)
            | (PointwiseOp::CastF16, SpecDType::F16)
            | (PointwiseOp::CastF32, SpecDType::F32)
    );
    matches_storage.then(|| (*func, inputs[0].clone()))
}

fn rewrite_dim_str(
    raw: &str,
    stage_dim_rename: &BTreeMap<String, String>,
    ctx: &str,
    errs: &mut Vec<String>,
) -> String {
    match ShapeDimExpr::parse(raw) {
        Ok(parsed) => parsed.remap_syms(stage_dim_rename).to_string(),
        Err(msg) => {
            errs.push(format!(
                "{ctx}: invalid dimension expression `{raw}`: {msg}"
            ));
            raw.to_owned()
        }
    }
}

pub(crate) fn rewrite_node(
    node: &TensorNode,
    resolve_in: &impl Fn(&str) -> String,
    resolve_out: &mut impl FnMut(&str) -> String,
    resolve_state_inout: &impl Fn(&str) -> String,
    stage_dim_rename: &BTreeMap<String, String>,
    ctx: &str,
    errs: &mut Vec<String>,
) -> TensorNode {
    match node {
        TensorNode::Pointwise {
            out,
            func,
            inputs,
            const_f64,
        } => {
            let new_inputs = inputs.iter().map(|i| resolve_in(i)).collect();
            let new_out = resolve_out(out);
            TensorNode::Pointwise {
                out: new_out,
                func: *func,
                inputs: new_inputs,
                const_f64: *const_f64,
            }
        }
        TensorNode::Reduce {
            out,
            input,
            kind,
            eps,
            axis,
            keepdims,
        } => {
            let new_in = resolve_in(input);
            let new_out = resolve_out(out);
            TensorNode::Reduce {
                out: new_out,
                input: new_in,
                kind: *kind,
                eps: *eps,
                axis: *axis,
                keepdims: *keepdims,
            }
        }
        TensorNode::Contract {
            out,
            lhs,
            rhs,
            transpose_rhs,
            lhs_index,
            rhs_index,
        } => {
            let new_lhs = resolve_in(lhs);
            let new_rhs = resolve_in(rhs);
            let new_li = lhs_index.as_deref().map(resolve_in);
            let new_ri = rhs_index.as_deref().map(resolve_in);
            let new_out = resolve_out(out);
            TensorNode::Contract {
                out: new_out,
                lhs: new_lhs,
                rhs: new_rhs,
                transpose_rhs: *transpose_rhs,
                lhs_index: new_li,
                rhs_index: new_ri,
            }
        }
        TensorNode::Dequant {
            out,
            codes,
            scales,
            format,
            tensor_scale,
        } => {
            let new_codes = resolve_in(codes);
            let new_scales = resolve_in(scales);
            let new_ts = tensor_scale.as_deref().map(resolve_in);
            let new_out = resolve_out(out);
            TensorNode::Dequant {
                out: new_out,
                codes: new_codes,
                scales: new_scales,
                format: *format,
                tensor_scale: new_ts,
            }
        }
        TensorNode::Attention {
            out,
            q,
            k,
            v,
            scale,
            causal,
            swa_window,
            varlen_cu_seqlens,
            out_lse,
            page_table,
            kv_lens,
            score_softcap,
            score_bias,
            sinks,
        } => {
            let new_q = resolve_in(q);
            let new_k = resolve_in(k);
            let new_v = resolve_in(v);
            let new_cu = varlen_cu_seqlens.as_deref().map(resolve_in);
            let new_pt = page_table.as_deref().map(resolve_in);
            let new_kv = kv_lens.as_deref().map(resolve_in);
            let new_bias = score_bias.as_deref().map(resolve_in);
            let new_sinks = sinks.as_deref().map(resolve_in);
            let new_out = resolve_out(out);
            let new_lse = out_lse.as_deref().map(resolve_out);
            TensorNode::Attention {
                out: new_out,
                q: new_q,
                k: new_k,
                v: new_v,
                scale: *scale,
                causal: *causal,
                swa_window: *swa_window,
                varlen_cu_seqlens: new_cu,
                out_lse: new_lse,
                page_table: new_pt,
                kv_lens: new_kv,
                score_softcap: *score_softcap,
                score_bias: new_bias,
                sinks: new_sinks,
            }
        }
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
        } => {
            let new_state = resolve_state_inout(state_inout);
            let new_in = resolve_in(input);
            let new_w = resolve_in(weight);
            let new_slots = resolve_in(slot_ids);
            let new_pos = resolve_in(positions);
            let new_out = resolve_out(out);
            TensorNode::CausalConv1d {
                out: new_out,
                state_inout: new_state,
                input: new_in,
                weight: new_w,
                slot_ids: new_slots,
                positions: new_pos,
                window: *window,
                scale: *scale,
                null_slot_id: *null_slot_id,
            }
        }
        TensorNode::Gather {
            out,
            table,
            indices,
            axis,
            batch_dims,
        } => {
            let new_table = resolve_in(table);
            let new_indices = resolve_in(indices);
            let new_out = resolve_out(out);
            TensorNode::Gather {
                out: new_out,
                table: new_table,
                indices: new_indices,
                axis: *axis,
                batch_dims: *batch_dims,
            }
        }
        TensorNode::Reshape { out, input, shape } => {
            let new_in = resolve_in(input);
            let new_shape = shape
                .iter()
                .map(|d| rewrite_dim_str(d, stage_dim_rename, ctx, errs))
                .collect();
            let new_out = resolve_out(out);
            TensorNode::Reshape {
                out: new_out,
                input: new_in,
                shape: new_shape,
            }
        }
        TensorNode::Transpose { out, input, perm } => {
            let new_in = resolve_in(input);
            let new_out = resolve_out(out);
            TensorNode::Transpose {
                out: new_out,
                input: new_in,
                perm: perm.clone(),
            }
        }
        TensorNode::Slice {
            out,
            input,
            axis,
            start,
            end,
        } => {
            let new_in = resolve_in(input);
            let new_start = rewrite_dim_str(start, stage_dim_rename, ctx, errs);
            let new_end = rewrite_dim_str(end, stage_dim_rename, ctx, errs);
            let new_out = resolve_out(out);
            TensorNode::Slice {
                out: new_out,
                input: new_in,
                axis: *axis,
                start: new_start,
                end: new_end,
            }
        }
        TensorNode::Concat { out, inputs, axis } => {
            let new_inputs = inputs.iter().map(|i| resolve_in(i)).collect();
            let new_out = resolve_out(out);
            TensorNode::Concat {
                out: new_out,
                inputs: new_inputs,
                axis: *axis,
            }
        }
        TensorNode::Scatter {
            out,
            base,
            indices,
            values,
            axis,
            batch_dims,
            mode,
            null_index,
        } => {
            let new_base = resolve_in(base);
            let new_indices = resolve_in(indices);
            let new_values = resolve_in(values);
            let new_out = resolve_out(out);
            TensorNode::Scatter {
                out: new_out,
                base: new_base,
                indices: new_indices,
                values: new_values,
                axis: *axis,
                batch_dims: *batch_dims,
                mode: *mode,
                null_index: *null_index,
            }
        }
        TensorNode::TopK {
            out_values,
            out_indices,
            input,
            k,
            axis,
            largest,
        } => {
            let new_in = resolve_in(input);
            let new_k = rewrite_dim_str(k, stage_dim_rename, ctx, errs);
            let new_vals = out_values.as_deref().map(&mut *resolve_out);
            let new_idxs = out_indices.as_deref().map(resolve_out);
            TensorNode::TopK {
                out_values: new_vals,
                out_indices: new_idxs,
                input: new_in,
                k: new_k,
                axis: *axis,
                largest: *largest,
            }
        }
        TensorNode::Quantize {
            out_codes,
            out_scales,
            out_tensor_scale,
            input,
            format,
        } => {
            let new_in = resolve_in(input);
            let new_codes = resolve_out(out_codes);
            let new_scales = resolve_out(out_scales);
            let new_ts = out_tensor_scale.as_deref().map(resolve_out);
            TensorNode::Quantize {
                out_codes: new_codes,
                out_scales: new_scales,
                out_tensor_scale: new_ts,
                input: new_in,
                format: *format,
            }
        }
    }
}

fn rename_node_output_port(node: &mut TensorNode, port: OutputPort, new_name: String) -> bool {
    match (node, port) {
        (
            TensorNode::Pointwise { out, .. }
            | TensorNode::Reduce { out, .. }
            | TensorNode::Contract { out, .. }
            | TensorNode::Dequant { out, .. }
            | TensorNode::Attention { out, .. }
            | TensorNode::CausalConv1d { out, .. }
            | TensorNode::Gather { out, .. }
            | TensorNode::Reshape { out, .. }
            | TensorNode::Transpose { out, .. }
            | TensorNode::Slice { out, .. }
            | TensorNode::Concat { out, .. }
            | TensorNode::Scatter { out, .. },
            OutputPort::Primary,
        ) => {
            *out = new_name;
            true
        }
        (
            TensorNode::Attention {
                out_lse: Some(lse), ..
            },
            OutputPort::Lse,
        ) => {
            *lse = new_name;
            true
        }
        (
            TensorNode::TopK {
                out_values: Some(vals),
                ..
            },
            OutputPort::Primary,
        ) => {
            *vals = new_name;
            true
        }
        (
            TensorNode::TopK {
                out_indices: Some(idxs),
                ..
            },
            OutputPort::Indices,
        ) => {
            *idxs = new_name;
            true
        }
        (TensorNode::Quantize { out_codes, .. }, OutputPort::Primary) => {
            *out_codes = new_name;
            true
        }
        (TensorNode::Quantize { out_scales, .. }, OutputPort::Scales) => {
            *out_scales = new_name;
            true
        }
        (
            TensorNode::Quantize {
                out_tensor_scale: Some(ts),
                ..
            },
            OutputPort::TensorScale,
        ) => {
            *ts = new_name;
            true
        }
        _ => false,
    }
}

fn replace_node_input_name(node: &mut TensorNode, from: &str, to: &str) {
    let rep = |s: &mut String| {
        if s == from {
            *s = to.to_owned();
        }
    };
    match node {
        TensorNode::Pointwise { inputs, .. } | TensorNode::Concat { inputs, .. } => {
            for i in inputs {
                rep(i);
            }
        }
        TensorNode::Reduce { input, .. }
        | TensorNode::Reshape { input, .. }
        | TensorNode::Transpose { input, .. }
        | TensorNode::Slice { input, .. }
        | TensorNode::TopK { input, .. }
        | TensorNode::Quantize { input, .. } => rep(input),
        TensorNode::Contract {
            lhs,
            rhs,
            lhs_index,
            rhs_index,
            ..
        } => {
            rep(lhs);
            rep(rhs);
            if let Some(li) = lhs_index {
                rep(li);
            }
            if let Some(ri) = rhs_index {
                rep(ri);
            }
        }
        TensorNode::Dequant {
            codes,
            scales,
            tensor_scale,
            ..
        } => {
            rep(codes);
            rep(scales);
            if let Some(ts) = tensor_scale {
                rep(ts);
            }
        }
        TensorNode::Attention {
            q,
            k,
            v,
            varlen_cu_seqlens,
            page_table,
            kv_lens,
            score_bias,
            sinks,
            ..
        } => {
            rep(q);
            rep(k);
            rep(v);
            if let Some(cu) = varlen_cu_seqlens {
                rep(cu);
            }
            if let Some(pt) = page_table {
                rep(pt);
            }
            if let Some(kv) = kv_lens {
                rep(kv);
            }
            if let Some(sb) = score_bias {
                rep(sb);
            }
            if let Some(sk) = sinks {
                rep(sk);
            }
        }
        TensorNode::CausalConv1d {
            input,
            weight,
            slot_ids,
            positions,
            ..
        } => {
            rep(input);
            rep(weight);
            rep(slot_ids);
            rep(positions);
        }
        TensorNode::Gather { table, indices, .. } => {
            rep(table);
            rep(indices);
        }
        TensorNode::Scatter {
            base,
            indices,
            values,
            ..
        } => {
            rep(base);
            rep(indices);
            rep(values);
        }
    }
}

fn fresh_ssa_name(
    stage_idx: usize,
    orig: &str,
    reserved: &BTreeSet<String>,
    used_ssa: &mut BTreeSet<String>,
) -> String {
    let base = format!("__s{stage_idx}_{orig}");
    if !reserved.contains(&base) && used_ssa.insert(base.clone()) {
        return base;
    }
    let mut suffix = 1usize;
    loop {
        let cand = format!("__vk_s{stage_idx}_{orig}_{suffix}");
        if !reserved.contains(&cand) && used_ssa.insert(cand.clone()) {
            return cand;
        }
        suffix += 1;
    }
}

// ============================================================================
// Core Fusion Engine
// ============================================================================

/// Deterministically fuses an ordered sequence of component [`OpSpec`]s into a single validated
/// [`OpSpec`] under mathematical composition semantics.
///
/// Collects all structural, dimensional, aliasing, precondition, and validation errors fail-closed.
pub fn fuse_op_specs(request: &SpecFusionRequest) -> Result<SpecFusionResult, FusionError> {
    compose_stages(request, 2, |_, _| {})
}

/// Reconstruct the math of one or more launches. Keep the originating stage
/// and node for each surviving definition, without adding optimizer-supplied
/// metadata to the serialized specification.
pub(crate) fn compose_stages(
    request: &SpecFusionRequest,
    minimum: usize,
    mut record_origin: impl FnMut(usize, usize),
) -> Result<SpecFusionResult, FusionError> {
    let mut errs: Vec<String> = Vec::new();

    if request.fused_op_name.trim().is_empty() {
        errs.push("fused_op_name must not be empty".to_owned());
    }
    if request.stages.len() < minimum {
        errs.push(format!(
            "spec fusion requires at least {minimum} stages, got {}",
            request.stages.len()
        ));
    }
    if request.live_outputs.is_empty() {
        errs.push("live_outputs must contain at least one output buffer".to_owned());
    }
    let mut live_output_set: BTreeSet<String> = BTreeSet::new();
    for out in &request.live_outputs {
        if out.trim().is_empty() {
            errs.push("live_outputs contains an empty buffer name".to_owned());
        } else if !live_output_set.insert(out.clone()) {
            errs.push(format!("duplicate entry `{out}` in live_outputs"));
        }
    }

    // 1. Validate every component OpSpec and its parameter argument bindings.
    for (s_idx, stage) in request.stages.iter().enumerate() {
        if let Err(e) = stage.spec.validate() {
            errs.push(format!(
                "stage[{s_idx}] (`{}`) failed OpSpec validation: {}",
                stage.spec.op_name, e.message
            ));
        }

        let mut declared_params: BTreeSet<&str> = BTreeSet::new();
        let mut stage_logical_buffers: BTreeMap<&str, Vec<(&str, BufferAccess)>> = BTreeMap::new();
        for p in &stage.spec.params {
            let pname = p.name();
            declared_params.insert(pname);
            match stage.args.get(pname) {
                Some(logical) if !logical.trim().is_empty() => {
                    if let ParamSpec::Buffer { access, .. } = p {
                        stage_logical_buffers
                            .entry(logical.as_str())
                            .or_default()
                            .push((pname, *access));
                    }
                }
                Some(_) => {
                    errs.push(format!(
                        "stage[{s_idx}] (`{}`) param `{pname}` maps to an empty logical name",
                        stage.spec.op_name
                    ));
                }
                None => {
                    errs.push(format!(
                        "stage[{s_idx}] (`{}`) missing arg binding for param `{pname}`",
                        stage.spec.op_name
                    ));
                }
            }
        }
        for arg_key in stage.args.keys() {
            if !declared_params.contains(arg_key.as_str()) {
                errs.push(format!(
                    "stage[{s_idx}] (`{}`) arg binding `{arg_key}` does not match any parameter",
                    stage.spec.op_name
                ));
            }
        }
        // Reject intra-stage aliasing whenever a logical buffer is written by this stage.
        for (logical, uses) in stage_logical_buffers {
            if uses.len() > 1
                && uses
                    .iter()
                    .any(|(_, acc)| matches!(acc, BufferAccess::Out | BufferAccess::InOut))
            {
                let names: Vec<&str> = uses.iter().map(|(n, _)| *n).collect();
                errs.push(format!(
                    "stage[{s_idx}] (`{}`) aliases writable logical buffer `{logical}` across parameters {:?}",
                    stage.spec.op_name, names
                ));
            }
        }
    }

    if !errs.is_empty() {
        return Err(FusionError::from_errors(errs));
    }

    // 2. Collect per-logical-entity summaries across stages in chronological order.
    let mut logical_kinds: BTreeMap<String, LogicalKind> = BTreeMap::new();
    let mut buffers: BTreeMap<String, LogicalBufferSummary> = BTreeMap::new();
    let mut scalars: BTreeMap<String, LogicalScalarSummary> = BTreeMap::new();
    let mut buf_first_seen: Vec<String> = Vec::new();
    let mut scalar_first_seen: Vec<String> = Vec::new();

    for (s_idx, stage) in request.stages.iter().enumerate() {
        // Identify CausalConv1d special buffer params (`state_inout` and `slot_ids`) in this stage.
        let mut stage_conv_states: BTreeSet<&str> = BTreeSet::new();
        let mut stage_conv_slot_ids: BTreeSet<&str> = BTreeSet::new();
        let mut stage_produced: BTreeSet<&str> = BTreeSet::new();
        for node in &stage.spec.math {
            for out_name in node.output_names() {
                stage_produced.insert(out_name);
            }
            if let TensorNode::CausalConv1d {
                state_inout,
                slot_ids,
                ..
            } = node
            {
                stage_conv_states.insert(state_inout.as_str());
                stage_conv_slot_ids.insert(slot_ids.as_str());
            }
        }

        for p in &stage.spec.params {
            let pname = p.name();
            let Some(logical) = stage.args.get(pname) else {
                continue;
            };
            match p {
                ParamSpec::Buffer {
                    name,
                    dtype,
                    shape,
                    access,
                    null_slot_protected,
                    elem_invariant,
                    value_range,
                    ..
                } => {
                    if let Some(&prev_kind) = logical_kinds.get(logical)
                        && prev_kind != LogicalKind::Buffer
                    {
                        errs.push(format!(
                            "logical name `{logical}` is bound as both a buffer (stage[{s_idx}].{name}) and a scalar"
                        ));
                        continue;
                    }
                    logical_kinds.insert(logical.clone(), LogicalKind::Buffer);

                    if matches!(access, BufferAccess::Out)
                        && !stage_produced.contains(name.as_str())
                    {
                        errs.push(format!(
                            "stage[{s_idx}] (`{}`) declares `out` buffer `{name}` not produced by any math node",
                            stage.spec.op_name
                        ));
                    }

                    let is_read = matches!(access, BufferAccess::In | BufferAccess::InOut);
                    let is_write = matches!(access, BufferAccess::Out | BufferAccess::InOut)
                        && (stage_produced.contains(name.as_str())
                            || stage_conv_states.contains(name.as_str()));

                    let entry = buffers.entry(logical.clone()).or_insert_with(|| {
                        buf_first_seen.push(logical.clone());
                        LogicalBufferSummary {
                            dtype: *dtype,
                            occurrences: Vec::new(),
                            first_read_before_write: false,
                            ever_written: false,
                            last_write_stage: None,
                            is_live_output: live_output_set.contains(logical),
                            causal_conv_state_stages: Vec::new(),
                            causal_conv_slot_id_stages: Vec::new(),
                        }
                    });

                    if entry.dtype != *dtype {
                        errs.push(format!(
                            "logical buffer `{logical}` dtype mismatch: `{:?}` vs `{:?}` at stage[{s_idx}].{name}",
                            entry.dtype, dtype
                        ));
                    }
                    if is_read && !entry.ever_written {
                        entry.first_read_before_write = true;
                    }
                    if is_write {
                        entry.ever_written = true;
                        entry.last_write_stage = Some((s_idx, name.clone()));
                    }
                    if stage_conv_states.contains(name.as_str()) {
                        entry.causal_conv_state_stages.push(s_idx);
                    }
                    if stage_conv_slot_ids.contains(name.as_str()) {
                        entry.causal_conv_slot_id_stages.push(s_idx);
                    }

                    entry.occurrences.push(BufferOccurrence {
                        stage: s_idx,
                        param_name: name.clone(),
                        shape: shape.clone(),
                        access: *access,
                        null_slot_protected: *null_slot_protected,
                        elem_invariant: *elem_invariant,
                        value_range: *value_range,
                    });
                }
                ParamSpec::Scalar {
                    name,
                    dtype,
                    binds_dim,
                    positive,
                    value_range,
                } => {
                    if let Some(&prev_kind) = logical_kinds.get(logical)
                        && prev_kind != LogicalKind::Scalar
                    {
                        errs.push(format!(
                            "logical name `{logical}` is bound as both a scalar (stage[{s_idx}].{name}) and a buffer"
                        ));
                        continue;
                    }
                    logical_kinds.insert(logical.clone(), LogicalKind::Scalar);

                    let entry = scalars.entry(logical.clone()).or_insert_with(|| {
                        scalar_first_seen.push(logical.clone());
                        LogicalScalarSummary {
                            dtype: *dtype,
                            occurrences: Vec::new(),
                        }
                    });
                    if entry.dtype != *dtype {
                        errs.push(format!(
                            "logical scalar `{logical}` dtype mismatch: `{:?}` vs `{:?}` at stage[{s_idx}].{name}",
                            entry.dtype, dtype
                        ));
                    }
                    entry.occurrences.push(ScalarOccurrence {
                        stage: s_idx,
                        binds_dim: binds_dim.clone(),
                        positive: *positive,
                        value_range: *value_range,
                    });
                }
            }
        }
    }

    // Check every declared live_output is actually written by at least one stage.
    for out in &request.live_outputs {
        match buffers.get(out) {
            Some(summary) if summary.ever_written => {}
            Some(_) => {
                errs.push(format!(
                    "live_outputs entry `{out}` is never written by any stage"
                ));
            }
            None => {
                errs.push(format!(
                    "live_outputs entry `{out}` does not match any stage buffer parameter"
                ));
            }
        }
    }

    // Check CausalConv1d & elem_invariant soundness constraints on logical buffers.
    for (logical, summary) in &buffers {
        if !summary.causal_conv_state_stages.is_empty() {
            if !summary.is_live_output {
                errs.push(format!(
                    "CausalConv1d state_inout buffer `{logical}` must remain in live_outputs"
                ));
            }
            if summary.causal_conv_state_stages.len() > 1 {
                errs.push(format!(
                    "CausalConv1d state_inout buffer `{logical}` cannot be mutated by multiple CausalConv1d stages"
                ));
            }
            let conv_stage = summary.causal_conv_state_stages[0];
            let other_writer = summary.occurrences.iter().any(|occ| {
                occ.stage != conv_stage
                    && matches!(occ.access, BufferAccess::Out | BufferAccess::InOut)
            });
            if other_writer {
                errs.push(format!(
                    "CausalConv1d state_inout buffer `{logical}` cannot also be written by another stage"
                ));
            }
        }
        if !summary.causal_conv_slot_id_stages.is_empty() && summary.ever_written {
            errs.push(format!(
                "CausalConv1d slot_ids buffer `{logical}` must be an immutable external `in` buffer"
            ));
        }

        // Fail closed if any consumer requires `elem_invariant` on a buffer written by an earlier stage.
        for occ in &summary.occurrences {
            if occ.elem_invariant.is_some()
                && summary.occurrences.iter().any(|prev| {
                    prev.stage < occ.stage
                        && matches!(prev.access, BufferAccess::Out | BufferAccess::InOut)
                })
            {
                errs.push(format!(
                    "stage[{}].{} requires elem_invariant on intermediate buffer `{logical}` produced by an earlier stage",
                    occ.stage, occ.param_name
                ));
            }
        }
    }

    // Validate output_tolerances keys refer to surviving float/quant live outputs.
    for out_name in request.output_tolerances.keys() {
        match buffers.get(out_name) {
            Some(summary) if summary.is_live_output && summary.dtype.is_float_or_quant() => {}
            Some(summary) if !summary.is_live_output => {
                errs.push(format!(
                    "output_tolerances key `{out_name}` is not in live_outputs"
                ));
            }
            Some(summary) => {
                errs.push(format!(
                    "output_tolerances key `{out_name}` has non-float dtype `{:?}`",
                    summary.dtype
                ));
            }
            None => {
                errs.push(format!(
                    "output_tolerances key `{out_name}` does not match any logical buffer"
                ));
            }
        }
    }

    if !errs.is_empty() {
        return Err(FusionError::from_errors(errs));
    }

    // 3. Unify symbolic dimensions across stages.
    let mut uf = DimUnionFind::new(&request.stages);

    // 3a. Apply explicit dim_aliases.
    let mut alias_preferred_name: BTreeMap<usize, String> = BTreeMap::new();
    for (canonical, refs) in &request.dim_aliases {
        if canonical.trim().is_empty() {
            errs.push("dim_aliases contains an empty canonical dimension name".to_owned());
            continue;
        }
        if refs.is_empty() {
            errs.push(format!(
                "dim_aliases[`{canonical}`] must reference at least one (stage, dim)"
            ));
            continue;
        }
        let mut first_id: Option<usize> = None;
        for r in refs {
            match uf.id_of(r.stage, &r.dim) {
                Some(id) => {
                    if let Some(fid) = first_id {
                        uf.union(fid, id, &mut errs);
                    } else {
                        first_id = Some(id);
                    }
                }
                None => {
                    errs.push(format!(
                        "dim_aliases[`{canonical}`] references undeclared dim stage[{}].{}",
                        r.stage, r.dim
                    ));
                }
            }
        }
        if let Some(fid) = first_id {
            let root = uf.find(fid);
            if let Some(prev) = alias_preferred_name.get(&root)
                && prev != canonical
            {
                errs.push(format!(
                    "conflicting dim_aliases canonical names `{prev}` and `{canonical}` for the same unified dimension"
                ));
            } else {
                alias_preferred_name.insert(root, canonical.clone());
            }
        }
    }

    // 3b. Unify dimensions bound to the same logical scalar.
    for summary in scalars.values() {
        let mut first_dim: Option<usize> = None;
        for occ in &summary.occurrences {
            if let Some(ref dname) = occ.binds_dim
                && let Some(id) = uf.id_of(occ.stage, dname)
            {
                if let Some(fid) = first_dim {
                    uf.union(fid, id, &mut errs);
                } else {
                    first_dim = Some(id);
                }
            }
        }
    }

    // 3c. Unify dimensions across shared logical buffer shapes (match raw symbolic expressions
    // first so equal-constant dims like `k0(eq=8)` and `k1(eq=8)` still unify cleanly).
    for (logical, summary) in &buffers {
        if summary.occurrences.len() < 2 {
            continue;
        }
        let first = &summary.occurrences[0];
        let first_dims = &request.stages[first.stage].spec.dims;
        let first_raw: Vec<ShapeDimExpr> = first
            .shape
            .iter()
            .filter_map(|s| ShapeDimExpr::parse(s).ok())
            .collect();
        if first_raw.len() != first.shape.len() {
            continue;
        }
        for other in &summary.occurrences[1..] {
            if other.shape.len() != first.shape.len() {
                errs.push(format!(
                    "logical buffer `{logical}` rank mismatch: stage[{}].{} has rank {}, stage[{}].{} has rank {}",
                    first.stage,
                    first.param_name,
                    first.shape.len(),
                    other.stage,
                    other.param_name,
                    other.shape.len()
                ));
                continue;
            }
            let other_dims = &request.stages[other.stage].spec.dims;
            for (ax, (fa_raw, ob_str)) in first_raw.iter().zip(other.shape.iter()).enumerate() {
                if let Ok(ob_raw) = ShapeDimExpr::parse(ob_str) {
                    let ctx = format!(
                        "logical buffer `{logical}` axis {ax} (stage[{}].{} vs stage[{}].{})",
                        first.stage, first.param_name, other.stage, other.param_name
                    );
                    unify_shape_exprs(
                        &mut uf,
                        first.stage,
                        fa_raw,
                        other.stage,
                        &ob_raw,
                        &ctx,
                        &mut errs,
                    );
                    let fa_simp = fa_raw.simplify(first_dims);
                    let ob_simp = ob_raw.simplify(other_dims);
                    if fa_simp != *fa_raw || ob_simp != ob_raw {
                        unify_shape_exprs(
                            &mut uf,
                            first.stage,
                            &fa_simp,
                            other.stage,
                            &ob_simp,
                            &ctx,
                            &mut errs,
                        );
                    }
                }
            }
        }
    }

    // Re-key preferred alias names after all unions have settled.
    let mut settled_alias: BTreeMap<usize, String> = BTreeMap::new();
    for (orig_root, name) in alias_preferred_name {
        let root = uf.find(orig_root);
        if let Some(prev) = settled_alias.get(&root)
            && prev != &name
        {
            errs.push(format!(
                "conflicting dim_aliases canonical names `{prev}` and `{name}` after shape unification"
            ));
        } else {
            settled_alias.insert(root, name);
        }
    }

    // Group equivalence classes deterministically by root id.
    let mut classes: BTreeMap<usize, Vec<(usize, String)>> = BTreeMap::new();
    for id in 0..uf.keys.len() {
        let root = uf.find(id);
        classes.entry(root).or_default().push(uf.keys[id].clone());
    }

    // Assign deterministic canonical dim names and intersect DimBounds.
    let mut used_dim_names: BTreeSet<String> = BTreeSet::new();
    let mut fused_dims: BTreeMap<String, DimBound> = BTreeMap::new();
    let mut stage_dim_renames: Vec<BTreeMap<String, String>> =
        vec![BTreeMap::new(); request.stages.len()];
    let mut dim_map: Vec<StageDimMapping> = Vec::new();

    for (root, members) in &classes {
        let canonical = if let Some(preferred) = settled_alias.get(root) {
            if !used_dim_names.insert(preferred.clone()) {
                errs.push(format!(
                    "dim_aliases canonical name `{preferred}` collides with another distinct dimension"
                ));
            }
            preferred.clone()
        } else {
            let (first_stage, first_name) = &members[0];
            if used_dim_names.insert(first_name.clone()) {
                first_name.clone()
            } else {
                let mut candidate = format!("{first_name}_s{first_stage}");
                let mut idx = 1usize;
                while !used_dim_names.insert(candidate.clone()) {
                    candidate = format!("{first_name}_s{first_stage}_{idx}");
                    idx += 1;
                }
                candidate
            }
        };

        let member_bounds: Vec<DimBound> = members
            .iter()
            .filter_map(|(s, d)| request.stages[*s].spec.dims.get(d).cloned())
            .collect();
        let merged_bound =
            intersect_dim_bounds(&canonical, &member_bounds, uf.const_eq[*root], &mut errs);
        fused_dims.insert(canonical.clone(), merged_bound);

        for (s, d) in members {
            stage_dim_renames[*s].insert(d.clone(), canonical.clone());
            dim_map.push(StageDimMapping {
                stage: *s,
                stage_dim: d.clone(),
                fused_dim: canonical.clone(),
            });
        }
    }

    // Verify all shared buffer shapes are algebraically equivalent under fused_dims.
    let mut canonical_buffer_shapes: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (logical, summary) in &buffers {
        let first = &summary.occurrences[0];
        let first_rewritten: Vec<String> = first
            .shape
            .iter()
            .map(|d| {
                rewrite_dim_str(
                    d,
                    &stage_dim_renames[first.stage],
                    &format!("logical buffer `{logical}`"),
                    &mut errs,
                )
            })
            .collect();
        let first_exprs: Vec<ShapeDimExpr> = first_rewritten
            .iter()
            .filter_map(|s| ShapeDimExpr::parse(s).ok())
            .collect();

        for other in &summary.occurrences[1..] {
            if other.shape.len() != first_rewritten.len() {
                continue;
            }
            for (ax, (fe, ob_str)) in first_exprs.iter().zip(other.shape.iter()).enumerate() {
                let ob_rewritten = rewrite_dim_str(
                    ob_str,
                    &stage_dim_renames[other.stage],
                    &format!("logical buffer `{logical}`"),
                    &mut errs,
                );
                if let Ok(oe) = ShapeDimExpr::parse(&ob_rewritten)
                    && !dim_exprs_equivalent(fe, &oe, &fused_dims)
                {
                    errs.push(format!(
                        "logical buffer `{logical}` axis {ax} shape mismatch after dim unification: `{fe}` (stage[{}].{}) vs `{oe}` (stage[{}].{})",
                        first.stage, first.param_name, other.stage, other.param_name
                    ));
                }
            }
        }
        canonical_buffer_shapes.insert(logical.clone(), first_rewritten);
    }

    if !errs.is_empty() {
        return Err(FusionError::from_errors(errs));
    }

    // 4. Emit fused math DAG with SSA renaming and mathematical storage-epilogue cast elision.
    let mut reserved_names: BTreeSet<String> = BTreeSet::new();
    for name in &buf_first_seen {
        if buffers
            .get(name)
            .and_then(LogicalBufferSummary::fused_access)
            .is_some()
        {
            reserved_names.insert(name.clone());
        }
    }
    for name in &scalar_first_seen {
        reserved_names.insert(name.clone());
    }

    #[derive(Clone, Debug)]
    struct EmittedNodeMeta {
        stage: usize,
        index: usize,
        node: TensorNode,
    }

    #[derive(Clone, Debug)]
    struct CurrentTensor {
        /// Pure mathematical SSA name used by internal downstream consumers.
        math_ssa: String,
        /// Full stage-output SSA name (differs from `math_ssa` when a trailing storage-epilogue
        /// `Cast*` was separated for mathematical elision).
        raw_ssa: String,
        /// Node index & output port in `emitted` that produced `raw_ssa` (None if updated via
        /// `CausalConv1d.state_inout`).
        raw_producer: Option<(usize, OutputPort)>,
        /// Producer stage index + elided cast description when `math_ssa != raw_ssa`.
        elided_cast_info: Option<(usize, PointwiseOp)>,
    }

    let mut emitted: Vec<EmittedNodeMeta> = Vec::new();
    let mut used_ssa: BTreeSet<String> = BTreeSet::new();
    let mut current_tensors: BTreeMap<String, CurrentTensor> = BTreeMap::new();
    let mut elided_casts: Vec<String> = Vec::new();
    let mut elided_cast_stages: BTreeSet<usize> = BTreeSet::new();

    for (s_idx, stage) in request.stages.iter().enumerate() {
        let mut stage_param_dtypes: BTreeMap<&str, (SpecDType, BufferAccess)> = BTreeMap::new();
        let mut stage_input_env: BTreeMap<String, String> = BTreeMap::new();
        let mut stage_state_inout_env: BTreeMap<String, String> = BTreeMap::new();

        for p in &stage.spec.params {
            let pname = p.name();
            let Some(logical) = stage.args.get(pname) else {
                continue;
            };
            match p {
                ParamSpec::Buffer { dtype, access, .. } => {
                    stage_param_dtypes.insert(pname, (*dtype, *access));
                    if matches!(access, BufferAccess::In | BufferAccess::InOut) {
                        if let Some(ct) = current_tensors.get(logical) {
                            stage_input_env.insert(pname.to_owned(), ct.math_ssa.clone());
                            if let Some((prod_stage, cast_op)) = ct.elided_cast_info {
                                elided_cast_stages.insert(prod_stage);
                                let note = format!(
                                    "{logical} (stage[{prod_stage}] -> stage[{s_idx}]: {cast_op:?})"
                                );
                                if !elided_casts.contains(&note) {
                                    elided_casts.push(note);
                                }
                            }
                        } else {
                            stage_input_env.insert(pname.to_owned(), logical.clone());
                        }
                    }
                    if matches!(access, BufferAccess::InOut) {
                        stage_state_inout_env.insert(pname.to_owned(), logical.clone());
                    }
                }
                ParamSpec::Scalar { .. } => {
                    stage_input_env.insert(pname.to_owned(), logical.clone());
                }
            }
        }

        let mut stage_local_defs: BTreeMap<String, String> = BTreeMap::new();
        let mut stage_local_producers: BTreeMap<String, (usize, OutputPort)> = BTreeMap::new();
        let mut stage_trailing_casts: BTreeMap<String, (PointwiseOp, String)> = BTreeMap::new();

        let allow_cast_elision = request.cast_elision == CastElisionPolicy::Mathematical
            && stage.spec.numerics.mode == NumericsMode::ExactAlgebraic;

        for (n_idx, orig_node) in stage.spec.math.iter().enumerate() {
            let ctx = format!("stage[{s_idx}].math[{n_idx}]");
            let resolve_in = |name: &str| -> String {
                if let Some(local) = stage_local_defs.get(name) {
                    local.clone()
                } else if let Some(ext) = stage_input_env.get(name) {
                    ext.clone()
                } else {
                    name.to_owned()
                }
            };
            let resolve_state_inout = |name: &str| -> String {
                stage_state_inout_env
                    .get(name)
                    .cloned()
                    .unwrap_or_else(|| name.to_owned())
            };

            let mut out_renames: Vec<(String, String)> = Vec::new();
            let mut resolve_out = |orig_out: &str| -> String {
                let ssa = fresh_ssa_name(s_idx, orig_out, &reserved_names, &mut used_ssa);
                out_renames.push((orig_out.to_owned(), ssa.clone()));
                ssa
            };

            let rewritten = rewrite_node(
                orig_node,
                &resolve_in,
                &mut resolve_out,
                &resolve_state_inout,
                &stage_dim_renames[s_idx],
                &ctx,
                &mut errs,
            );

            // Detect trailing storage-epilogue cast BEFORE updating `stage_local_defs`.
            if allow_cast_elision
                && let TensorNode::Pointwise { out, .. } = orig_node
                && let Some(&(buf_dtype, access)) = stage_param_dtypes.get(out.as_str())
                && matches!(access, BufferAccess::Out | BufferAccess::InOut)
                && let Some((cast_op, orig_pre)) =
                    trailing_storage_cast_op(orig_node, out, buf_dtype)
            {
                let pre_ssa = resolve_in(&orig_pre);
                stage_trailing_casts.insert(out.clone(), (cast_op, pre_ssa));
            }

            let emitted_idx = emitted.len();
            let orig_ports = orig_node.output_ports();
            for ((orig_out, ssa), (_, port)) in out_renames.into_iter().zip(orig_ports) {
                stage_local_defs.insert(orig_out.clone(), ssa);
                stage_local_producers.insert(orig_out, (emitted_idx, port));
            }
            emitted.push(EmittedNodeMeta {
                stage: s_idx,
                index: n_idx,
                node: rewritten,
            });
        }

        // Update current_tensors for every buffer written by this stage.
        for p in &stage.spec.params {
            let ParamSpec::Buffer { name, access, .. } = p else {
                continue;
            };
            if !matches!(access, BufferAccess::Out | BufferAccess::InOut) {
                continue;
            }
            let Some(logical) = stage.args.get(name) else {
                continue;
            };
            if let Some(raw_ssa) = stage_local_defs.get(name) {
                let raw_producer = stage_local_producers.get(name).copied();
                if let Some((cast_op, pre_ssa)) = stage_trailing_casts.get(name) {
                    current_tensors.insert(
                        logical.clone(),
                        CurrentTensor {
                            math_ssa: pre_ssa.clone(),
                            raw_ssa: raw_ssa.clone(),
                            raw_producer,
                            elided_cast_info: Some((s_idx, *cast_op)),
                        },
                    );
                } else {
                    current_tensors.insert(
                        logical.clone(),
                        CurrentTensor {
                            math_ssa: raw_ssa.clone(),
                            raw_ssa: raw_ssa.clone(),
                            raw_producer,
                            elided_cast_info: None,
                        },
                    );
                }
            }
        }
    }

    // 5. Bind final externally live outputs at root (`depth == 0`) by renaming their final
    // producing node output port from SSA name -> external logical buffer name.
    let mut claimed_producer_ports: BTreeSet<(usize, OutputPort)> = BTreeSet::new();
    for live_out in &request.live_outputs {
        let Some(summary) = buffers.get(live_out) else {
            continue;
        };
        if !summary.causal_conv_state_stages.is_empty() {
            // Updated directly as CausalConv1d `state_inout`; no separate output port to rename.
            continue;
        }
        let Some(ct) = current_tensors.get(live_out) else {
            errs.push(format!(
                "live output `{live_out}` has no producing math node"
            ));
            continue;
        };
        let Some((prod_idx, port)) = ct.raw_producer else {
            errs.push(format!(
                "live output `{live_out}` missing producing node location"
            ));
            continue;
        };
        if !claimed_producer_ports.insert((prod_idx, port)) {
            errs.push(format!(
                "live output `{live_out}` aliases the same producing port as another live output"
            ));
            continue;
        }
        let old_ssa = ct.raw_ssa.clone();
        if !rename_node_output_port(&mut emitted[prod_idx].node, port, live_out.clone()) {
            errs.push(format!(
                "internal error renaming output port for live output `{live_out}`"
            ));
            continue;
        }
        // Update any subsequent nodes that directly referenced `old_ssa` (occurs when `raw_ssa ==
        // math_ssa`, i.e., no trailing storage cast was separated).
        for later in emitted.iter_mut().skip(prod_idx + 1) {
            replace_node_input_name(&mut later.node, &old_ssa, live_out);
        }
    }

    if !errs.is_empty() {
        return Err(FusionError::from_errors(errs));
    }

    // 6. Dead-node elimination (reverse reachability from `live_outputs`).
    let mut producer_by_out: BTreeMap<String, usize> = BTreeMap::new();
    for (idx, item) in emitted.iter().enumerate() {
        for out_name in item.node.output_names() {
            producer_by_out.insert(out_name.to_owned(), idx);
        }
    }

    let mut live_node_indices: BTreeSet<usize> = BTreeSet::new();
    let mut worklist: Vec<usize> = Vec::new();
    for (idx, item) in emitted.iter().enumerate() {
        let writes_live = item
            .node
            .output_names()
            .iter()
            .any(|o| live_output_set.contains(*o))
            || matches!(
                &item.node,
                TensorNode::CausalConv1d { state_inout, .. }
                    if live_output_set.contains(state_inout)
            );
        if writes_live && live_node_indices.insert(idx) {
            worklist.push(idx);
        }
    }

    while let Some(idx) = worklist.pop() {
        let inputs: Vec<String> = emitted[idx]
            .node
            .input_names()
            .into_iter()
            .map(str::to_owned)
            .collect();
        for inp in inputs {
            if let Some(&prod_idx) = producer_by_out.get(&inp)
                && prod_idx < idx
                && live_node_indices.insert(prod_idx)
            {
                worklist.push(prod_idx);
            }
        }
    }

    let mut live_stages: BTreeSet<usize> = BTreeSet::new();
    let mut fused_math: Vec<TensorNode> = Vec::with_capacity(live_node_indices.len());
    for (idx, item) in emitted.into_iter().enumerate() {
        if live_node_indices.contains(&idx) {
            live_stages.insert(item.stage);
            record_origin(item.stage, item.index);
            fused_math.push(item.node);
        }
    }
    for (s_idx, stage) in request.stages.iter().enumerate() {
        if !live_stages.contains(&s_idx) && !elided_cast_stages.contains(&s_idx) {
            errs.push(format!(
                "stage[{s_idx}] (`{}`) does not contribute to any entry in live_outputs",
                stage.spec.op_name
            ));
        }
    }

    // 7. Assemble fused `NumericsPolicy` and `ParamSpec` list (buffers first, then scalars,
    // each in deterministic first-seen order).
    let all_exact_bitwise = request
        .stages
        .iter()
        .all(|s| s.spec.numerics.mode == NumericsMode::ExactBitwise);
    let fused_mode = if all_exact_bitwise && elided_casts.is_empty() {
        NumericsMode::ExactBitwise
    } else {
        NumericsMode::ExactAlgebraic
    };
    let fused_min_acc = if request
        .stages
        .iter()
        .any(|s| s.spec.numerics.min_acc_dtype == SpecDType::F32)
    {
        SpecDType::F32
    } else {
        SpecDType::F16
    };
    let fused_require_finite = request
        .stages
        .iter()
        .any(|s| s.spec.numerics.require_finite);

    let mut fused_params: Vec<ParamSpec> = Vec::new();
    let mut eliminated_intermediates: Vec<String> = Vec::new();

    for logical in &buf_first_seen {
        let Some(summary) = buffers.get(logical) else {
            continue;
        };
        let Some(access) = summary.fused_access() else {
            eliminated_intermediates.push(logical.clone());
            continue;
        };
        let shape = canonical_buffer_shapes
            .get(logical)
            .cloned()
            .unwrap_or_default();

        let null_slot_protected = summary.occurrences.iter().any(|o| o.null_slot_protected);

        // Input-domain preconditions apply only to reads of the initial external buffer value
        // (i.e. before any write inside the fused op).
        let mut initial_ranges = Vec::new();
        let mut initial_invs = Vec::new();
        let mut written_so_far = false;
        for occ in &summary.occurrences {
            if !written_so_far && matches!(occ.access, BufferAccess::In | BufferAccess::InOut) {
                if let Some(r) = occ.value_range {
                    initial_ranges.push(r);
                }
                if let Some(inv) = occ.elem_invariant {
                    initial_invs.push(inv);
                }
            }
            if matches!(occ.access, BufferAccess::Out | BufferAccess::InOut) {
                written_so_far = true;
            }
        }

        let value_range = if matches!(access, BufferAccess::In | BufferAccess::InOut) {
            intersect_value_ranges(&format!("buffer `{logical}`"), &initial_ranges, &mut errs)
        } else {
            None
        };
        let elem_invariant = if matches!(access, BufferAccess::In) {
            combine_elem_invariants(&initial_invs)
        } else {
            None
        };

        let tolerance = if matches!(access, BufferAccess::Out | BufferAccess::InOut)
            && summary.dtype.is_float_or_quant()
        {
            if let Some(&explicit) = request.output_tolerances.get(logical) {
                Some(explicit)
            } else if let Some((last_s, ref last_param)) = summary.last_write_stage {
                request.stages[last_s].spec.effective_tolerance(last_param)
            } else {
                None
            }
        } else {
            None
        };

        fused_params.push(ParamSpec::Buffer {
            name: logical.clone(),
            dtype: summary.dtype,
            shape,
            access,
            null_slot_protected,
            elem_invariant,
            value_range,
            tolerance,
        });
    }

    for logical in &scalar_first_seen {
        let Some(summary) = scalars.get(logical) else {
            continue;
        };
        let positive = summary.occurrences.iter().any(|o| o.positive);
        let ranges: Vec<ValueRange> = summary
            .occurrences
            .iter()
            .filter_map(|o| o.value_range)
            .collect();
        let value_range =
            intersect_value_ranges(&format!("scalar `{logical}`"), &ranges, &mut errs);
        let binds_dim = summary.occurrences.iter().find_map(|o| {
            o.binds_dim
                .as_ref()
                .and_then(|d| stage_dim_renames[o.stage].get(d).cloned())
        });

        fused_params.push(ParamSpec::Scalar {
            name: logical.clone(),
            dtype: summary.dtype,
            binds_dim,
            positive,
            value_range,
        });
    }

    if !errs.is_empty() {
        return Err(FusionError::from_errors(errs));
    }

    let fused_spec = OpSpec {
        op_name: request.fused_op_name.clone(),
        dims: fused_dims,
        params: fused_params,
        numerics: NumericsPolicy {
            mode: fused_mode,
            min_acc_dtype: fused_min_acc,
            require_finite: fused_require_finite,
            tolerance: None,
        },
        math: fused_math,
    };

    // 8. Final fail-closed self-validation against single-source OpSpec::validate().
    if let Err(spec_err) = fused_spec.validate() {
        return Err(FusionError::from_errors(vec![format!(
            "fused OpSpec failed post-fusion validation: {}",
            spec_err.message
        )]));
    }

    Ok(SpecFusionResult {
        spec: fused_spec,
        eliminated_intermediates,
        dim_map,
        elided_casts,
    })
}

// ============================================================================
// Differential Mathematical Evaluation Equivalence Checker
// ============================================================================

/// Evaluates `fused` and sequentially evaluates `request.stages` under matching mathematical
/// semantics on `inputs`, asserting that every externally live output matches within
/// `|fused - seq| <= atol + rtol * |seq|` (for exact mathematical fusion, `0.0` ULP).
pub fn check_fusion_eval_equivalence(
    request: &SpecFusionRequest,
    fusion: &SpecFusionResult,
    inputs: &ConcreteInputs,
    atol: f64,
    rtol: f64,
) -> Result<(), String> {
    let fused_outputs =
        eval_op_spec(&fusion.spec, inputs).map_err(|e| format!("fused spec eval failed: {e}"))?;

    // Build `(stage, stage_dim) -> concrete value` from `fusion.dim_map` and `inputs.dims`.
    let mut stage_dims: Vec<BTreeMap<String, usize>> = vec![BTreeMap::new(); request.stages.len()];
    for m in &fusion.dim_map {
        let val = if let Some(&v) = inputs.dims.get(&m.fused_dim) {
            v
        } else if let Some(eq) = fusion.spec.dims.get(&m.fused_dim).and_then(|b| b.eq) {
            usize::try_from(eq)
                .map_err(|_| format!("dim `{}` eq ({eq}) overflows usize", m.fused_dim))?
        } else {
            return Err(format!(
                "missing concrete dim `{}` for stage[{}].{}",
                m.fused_dim, m.stage, m.stage_dim
            ));
        };
        stage_dims[m.stage].insert(m.stage_dim.clone(), val);
    }

    let mut logical_raw: BTreeMap<String, Vec<u8>> = inputs.raw_buffers.clone();
    // Exact `f64` mathematical tensors passed between stages (for non-quantized float edges).
    let mut logical_math_f64: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    // Exact stage output `f64` tensors (including root cast for live outputs).
    let mut logical_out_f64: BTreeMap<String, Vec<f64>> = BTreeMap::new();

    for (s_idx, stage) in request.stages.iter().enumerate() {
        let mut s_inputs = ConcreteInputs {
            dims: stage_dims[s_idx].clone(),
            raw_buffers: BTreeMap::new(),
            scalars_f64: BTreeMap::new(),
            scalars_u64: BTreeMap::new(),
        };
        let mut f64_overrides: BTreeMap<String, Vec<f64>> = BTreeMap::new();

        for p in &stage.spec.params {
            let pname = p.name();
            let logical = stage
                .args
                .get(pname)
                .ok_or_else(|| format!("stage[{s_idx}] missing arg for `{pname}`"))?;
            match p {
                ParamSpec::Buffer { dtype, access, .. } => {
                    if matches!(access, BufferAccess::In | BufferAccess::InOut) {
                        if let Some(raw) = logical_raw.get(logical) {
                            s_inputs.raw_buffers.insert(pname.to_owned(), raw.clone());
                        }
                        let use_f64_override =
                            matches!(dtype, SpecDType::F32 | SpecDType::F16 | SpecDType::Bf16);
                        if use_f64_override && let Some(vals) = logical_math_f64.get(logical) {
                            f64_overrides.insert(pname.to_owned(), vals.clone());
                        }
                    }
                }
                ParamSpec::Scalar { .. } => {
                    if let Some(&v) = inputs.scalars_f64.get(logical) {
                        s_inputs.scalars_f64.insert(pname.to_owned(), v);
                    }
                    if let Some(&v) = inputs.scalars_u64.get(logical) {
                        s_inputs.scalars_u64.insert(pname.to_owned(), v);
                    }
                }
            }
        }

        let stage_res = eval_op_spec_stage(&stage.spec, &s_inputs, &f64_overrides)
            .map_err(|e| format!("stage[{s_idx}] (`{}`) eval failed: {e}", stage.spec.op_name))?;

        let allow_cast_elision = request.cast_elision == CastElisionPolicy::Mathematical
            && stage.spec.numerics.mode == NumericsMode::ExactAlgebraic;

        for p in &stage.spec.params {
            let ParamSpec::Buffer {
                name,
                dtype,
                access,
                ..
            } = p
            else {
                continue;
            };
            if !matches!(access, BufferAccess::Out | BufferAccess::InOut) {
                continue;
            }
            let logical = stage
                .args
                .get(name)
                .ok_or_else(|| format!("stage[{s_idx}] missing arg for `{name}`"))?;

            if let Some(raw) = stage_res.encoded.get(name) {
                logical_raw.insert(logical.clone(), raw.clone());
            }
            if let Some(out_vals) = stage_res.outputs.get(name) {
                logical_out_f64.insert(logical.clone(), out_vals.clone());
                let pre_cast_vals = if allow_cast_elision {
                    stage
                        .spec
                        .math
                        .iter()
                        .find_map(|n| trailing_storage_cast_op(n, name, *dtype))
                        .and_then(|(_, pre_name)| stage_res.all_tensors.get(&pre_name))
                } else {
                    None
                };
                if let Some(pre) = pre_cast_vals {
                    logical_math_f64.insert(logical.clone(), pre.clone());
                } else {
                    logical_math_f64.insert(logical.clone(), out_vals.clone());
                }
            }
        }
    }

    for live_out in &request.live_outputs {
        let got = fused_outputs
            .get(live_out)
            .ok_or_else(|| format!("fused outputs missing live output `{live_out}`"))?;
        let exp = logical_out_f64
            .get(live_out)
            .ok_or_else(|| format!("sequential outputs missing live output `{live_out}`"))?;
        if got.len() != exp.len() {
            return Err(format!(
                "live output `{live_out}` length mismatch: fused={} vs sequential={}",
                got.len(),
                exp.len()
            ));
        }
        for (idx, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
            let diff = (g - e).abs();
            let bound = atol + rtol * e.abs();
            if diff.is_nan() || diff > bound {
                return Err(format!(
                    "live output `{live_out}`[{idx}] mismatch: fused={g}, sequential={e}, diff={diff} > bound={bound}"
                ));
            }
        }
    }

    Ok(())
}
