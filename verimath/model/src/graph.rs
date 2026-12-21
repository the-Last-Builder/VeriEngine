//! Declarative multi-kernel graph decomposition, cut liveness, persistent state
//! transitions, and end-to-end semantic and numerical satisfaction (`graph_satisfied`).
//!
//! This module contains data and pure mathematical specifications only (`spec-purity.yml`).
//! Executable checking, cut extraction, and concrete counterexample witnesses live in
//! `verimath-check::verigraph`.
use crate::analysis::Cut;
use crate::number::{CoreDy, CoreErrorEnvelope, CoreValueRange};
use crate::opspec::expr::*;
use crate::opspec::semantics::*;
use crate::opspec::tensor::*;
use crate::opspec::value::quantity::Quantity;
use crate::opspec::value::*;
use crate::opspec::*;
use vstd::prelude::*;

verus! {

/// Role of one graph-level tensor slot in a candidate execution graph.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum SlotKind {
    /// Read-only external input or weight buffer matching `ref_spec.domain.buffers[ref_buf]`.
    ExternalIn { ref_buf: u32 },
    /// Write-only external output buffer matching `ref_spec.domain.buffers[ref_buf]`.
    ExternalOut { ref_buf: u32 },
    /// Persistent `InOut` state buffer matching `ref_spec.domain.buffers[ref_buf]`.
    State { ref_buf: u32 },
    /// Materialized cut intermediate / scratch buffer internal to the graph.
    Intermediate,
}

/// Declaration of one graph-level tensor slot.
#[derive(Debug)]
pub struct SlotDecl {
    pub kind: SlotKind,
    pub dtype: Storage,
    pub shape: Vec<Extent>,
    pub value_range: Option<CoreValueRange>,
}

/// Explicit persistent state transition tracked across one step.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct StateTransition {
    /// Reference `InOut` buffer ordinal in `ref_spec.domain.buffers`.
    pub ref_state_buf: u32,
    /// Graph slot carrying the old state at step entry.
    pub read_slot: u32,
    /// Graph slot carrying the updated state at step exit (for the next step).
    pub write_slot: u32,
    /// Whether outer coordinate `0` is protected from physical writes.
    pub null_slot_protected: bool,
}

/// Typed positional bindings mapping one kernel call's local `OpSpec` tables
/// onto the enclosing `GraphSpec`'s dimensions, scalars, and tensor slots.
#[derive(Debug)]
pub struct CallBinding {
    pub dims: Vec<u32>,
    pub scalars: Vec<u32>,
    pub buffers: Vec<u32>,
}

/// One kernel call (cut) in a candidate execution graph.
#[derive(Debug)]
pub struct CallCut {
    pub spec: OpSpec,
    pub binding: CallBinding,
}

/// Candidate multi-kernel execution graph decomposing one reference `OpSpec`.
#[derive(Debug)]
pub struct GraphSpec {
    pub slots: Vec<SlotDecl>,
    pub states: Vec<StateTransition>,
    pub calls: Vec<CallCut>,
}

/// Materialized input boundary for extracting a standalone cut `OpSpec`.
#[derive(Debug)]
pub struct CutInputSpec {
    pub value: ValueId,
    pub dtype: Storage,
    pub shape: Vec<Extent>,
    pub value_range: Option<CoreValueRange>,
}

/// Storage, shape, and tolerance override for an intermediate live-out of a cut.
#[derive(Debug)]
pub struct CutOutputOverride {
    pub value: ValueId,
    pub dtype: Storage,
    pub shape: Vec<Extent>,
    pub tolerance: Option<TolerancePolicy>,
}

/// Declarative cut boundary specification over an untouched reference `OpSpec`.
#[derive(Debug)]
pub struct CutRegion {
    /// Reference node ordinals computed inside this cut.
    pub nodes: Vec<u32>,
    /// Intermediate nodes computed outside this cut and supplied as `In` buffers.
    pub cut_inputs: Vec<CutInputSpec>,
    /// Layout and policy overrides for non-external live-outs exported by this cut.
    pub intermediate_outputs: Vec<CutOutputOverride>,
    pub default_tolerance: TolerancePolicy,
    pub mode: Mode,
    pub min_acc_dtype: Storage,
}

// ============================================================================
// Declarative Liveness Over Reference Expression DAGs
// ============================================================================
/// True iff expression node `op` directly references node ordinal `target`.
pub open spec fn expr_uses_node(op: Expr, target: u32) -> bool {
    match op {
        Expr::BoolLit { .. }
        | Expr::IntLit { .. }
        | Expr::RealLit { .. }
        | Expr::Dim { .. }
        | Expr::Scalar { .. }
        | Expr::Coord { .. }
        | Expr::Local { .. }
        | Expr::Length { .. } => false,
        Expr::Read { index, .. } => index.node == target,
        Expr::At { value, index, .. } => value.node == target || index.node == target,
        Expr::If { cond, then_expr, else_expr } => {
            cond.node == target || then_expr.node == target || else_expr.node == target
        },
        Expr::Unary { arg, .. } | Expr::Cast { arg, .. } | Expr::Quantize { arg, .. } => {
            arg.node == target
        },
        Expr::Binary { lhs, rhs, .. } => lhs.node == target || rhs.node == target,
        Expr::Decode { bits, .. } => bits.node == target,
        Expr::Reduce { lo, hi, body, .. } => {
            lo.node == target || hi.node == target || body.node == target
        },
        Expr::Fold { init, lo, hi, step } => {
            init.node == target || lo.node == target || hi.node == target || step.node == target
        },
        Expr::Let { value, body } => value.node == target || body.node == target,
    }
}

pub open spec fn node_in_set(nodes: Seq<u32>, id: u32) -> bool {
    exists|i: int| 0 <= i < nodes.len() && #[trigger] nodes[i] == id
}

pub open spec fn is_ref_output_node(ref_spec: &OpSpec, id: u32) -> bool {
    exists|oi: int|
        0 <= oi < ref_spec.math.outputs@.len() && (#[trigger] ref_spec.math.outputs@[oi]).body.node
            == id
}

/// True iff node `id` is reachable backwards from some `OutputDef` of `ref_spec`.
pub open spec fn node_live_in_spec(ref_spec: &OpSpec, id: int) -> bool
    decreases
            if 0 <= id < ref_spec.math.nodes@.len() {
                ref_spec.math.nodes@.len() - id
            } else {
                0
            },
{
    if id < 0 || id >= ref_spec.math.nodes@.len() || id > u32::MAX as int {
        false
    } else {
        is_ref_output_node(ref_spec, id as u32) || exists|k: int|
            id < k < ref_spec.math.nodes@.len() && expr_uses_node(
                #[trigger] ref_spec.math.nodes@[k],
                id as u32,
            ) && node_live_in_spec(ref_spec, k)
    }
}

/// Declarative cut live-out requirement: a node inside `cut_nodes` must be exported
/// as a live-out of the cut iff it is either a reference output itself or directly
/// consumed by a live reference node outside `cut_nodes`.
pub open spec fn cut_requires_live_out(ref_spec: &OpSpec, cut_nodes: Seq<u32>, id: u32) -> bool {
    node_in_set(cut_nodes, id) && (is_ref_output_node(ref_spec, id) || exists|k: int|
        (id as int) < k < ref_spec.math.nodes@.len() && k <= u32::MAX as int && !node_in_set(
            cut_nodes,
            k as u32,
        ) && expr_uses_node(#[trigger] ref_spec.math.nodes@[k], id) && node_live_in_spec(
            ref_spec,
            k,
        ))
}

// ============================================================================
// Structural Graph Well-Formedness
// ============================================================================
pub open spec fn slot_ref_buf(kind: SlotKind) -> Option<u32> {
    match kind {
        SlotKind::ExternalIn { ref_buf }
        | SlotKind::ExternalOut { ref_buf }
        | SlotKind::State { ref_buf } => Some(ref_buf),
        SlotKind::Intermediate => None,
    }
}

/// Structural equivalence of two `Extent` expressions under a call's dimension map.
pub open spec fn extent_equiv_under(e_call: Extent, dim_map: Seq<u32>, e_slot: Extent) -> bool
    decreases e_call,
{
    match (e_call, e_slot) {
        (Extent::Const { val: a }, Extent::Const { val: b }) => a == b,
        (Extent::Dim { dim_id: a }, Extent::Dim { dim_id: b }) => {
            a < dim_map.len() && dim_map[a as int] == b
        },
        (Extent::Div { dim_id: a, divisor: da }, Extent::Div { dim_id: b, divisor: db }) => {
            a < dim_map.len() && dim_map[a as int] == b && da == db
        },
        (Extent::Cdiv { dim_id: a, divisor: da }, Extent::Cdiv { dim_id: b, divisor: db }) => {
            a < dim_map.len() && dim_map[a as int] == b && da == db
        },
        (Extent::CeilDiv(a, da), Extent::CeilDiv(b, db)) => {
            da == db && extent_equiv_under(*a, dim_map, *b)
        },
        (Extent::Add(a1, a2), Extent::Add(b1, b2)) => {
            extent_equiv_under(*a1, dim_map, *b1) && extent_equiv_under(*a2, dim_map, *b2)
        },
        (Extent::Mul(a1, a2), Extent::Mul(b1, b2)) => {
            extent_equiv_under(*a1, dim_map, *b1) && extent_equiv_under(*a2, dim_map, *b2)
        },
        _ => false,
    }
}

pub open spec fn shape_equiv_under(
    s_call: Seq<Extent>,
    dim_map: Seq<u32>,
    s_slot: Seq<Extent>,
) -> bool {
    s_call.len() == s_slot.len() && forall|i: int|
        0 <= i < s_call.len() ==> extent_equiv_under(#[trigger] s_call[i], dim_map, s_slot[i])
}

pub open spec fn extent_eq(a: Extent, b: Extent) -> bool
    decreases a,
{
    match (a, b) {
        (Extent::Const { val: x }, Extent::Const { val: y }) => x == y,
        (Extent::Dim { dim_id: x }, Extent::Dim { dim_id: y }) => x == y,
        (Extent::Div { dim_id: x, divisor: dx }, Extent::Div { dim_id: y, divisor: dy }) => {
            x == y && dx == dy
        },
        (Extent::Cdiv { dim_id: x, divisor: dx }, Extent::Cdiv { dim_id: y, divisor: dy }) => {
            x == y && dx == dy
        },
        (Extent::CeilDiv(x, dx), Extent::CeilDiv(y, dy)) => dx == dy && extent_eq(*x, *y),
        (Extent::Add(x1, x2), Extent::Add(y1, y2)) => extent_eq(*x1, *y1) && extent_eq(*x2, *y2),
        (Extent::Mul(x1, x2), Extent::Mul(y1, y2)) => extent_eq(*x1, *y1) && extent_eq(*x2, *y2),
        _ => false,
    }
}

pub open spec fn shape_eq(a: Seq<Extent>, b: Seq<Extent>) -> bool {
    a.len() == b.len() && forall|i: int| 0 <= i < a.len() ==> extent_eq(#[trigger] a[i], b[i])
}

pub open spec fn dim_bound_covers(call_b: DimBound, ref_b: DimBound) -> bool {
    &&& call_b.multiple_of > 0
    &&& call_b.min <= ref_b.min
    &&& ref_b.max <= call_b.max
    &&& (ref_b.multiple_of % call_b.multiple_of == 0 || (ref_b.min == ref_b.max && ref_b.min
        % call_b.multiple_of == 0))
}

pub open spec fn range_covers(
    call_r: Option<CoreValueRange>,
    ref_r: Option<CoreValueRange>,
) -> bool {
    match call_r {
        None => true,
        Some(cr) => match ref_r {
            Some(rr) => real_dy(cr.lo) <= real_dy(rr.lo) && real_dy(rr.hi) <= real_dy(cr.hi),
            None => false,
        },
    }
}

pub open spec fn scalar_decl_covers(
    call_sc: ScalarDecl,
    ref_sc: ScalarDecl,
    dim_map: Seq<u32>,
) -> bool {
    &&& call_sc.dtype == ref_sc.dtype
    &&& (!call_sc.positive || ref_sc.positive)
    &&& range_covers(call_sc.value_range, ref_sc.value_range)
    &&& match call_sc.binds_dim {
        None => true,
        Some(cd) => cd < dim_map.len() && ref_sc.binds_dim == Some(dim_map[cd as int]),
    }
}

pub open spec fn slot_well_formed(ref_spec: &OpSpec, graph: &GraphSpec, sid: int) -> bool {
    if 0 <= sid < graph.slots@.len() {
        let sl = &graph.slots@[sid];
        &&& sl.shape@.len() > 0
        &&& shape_well_formed(ref_spec.domain.dims@, sl.shape@)
        &&& match sl.value_range {
            Some(r) => range_well_formed(r),
            None => true,
        }
        &&& match sl.kind {
            SlotKind::ExternalIn { ref_buf } => {
                &&& (ref_buf as int) < ref_spec.domain.buffers@.len()
                &&& access_at(ref_spec, ref_buf as int) == Some(Access::In)
                &&& sl.dtype == ref_spec.domain.buffers@[ref_buf as int].dtype
                &&& shape_eq(sl.shape@, ref_spec.domain.buffers@[ref_buf as int].shape@)
            },
            SlotKind::ExternalOut { ref_buf } => {
                &&& (ref_buf as int) < ref_spec.domain.buffers@.len()
                &&& access_at(ref_spec, ref_buf as int) == Some(Access::Out)
                &&& sl.dtype == ref_spec.domain.buffers@[ref_buf as int].dtype
                &&& shape_eq(sl.shape@, ref_spec.domain.buffers@[ref_buf as int].shape@)
            },
            SlotKind::State { ref_buf } => {
                &&& (ref_buf as int) < ref_spec.domain.buffers@.len()
                &&& access_at(ref_spec, ref_buf as int) == Some(Access::InOut)
                &&& sl.dtype == ref_spec.domain.buffers@[ref_buf as int].dtype
                &&& shape_eq(sl.shape@, ref_spec.domain.buffers@[ref_buf as int].shape@)
            },
            SlotKind::Intermediate => true,
        }
    } else {
        false
    }
}

pub open spec fn state_transition_well_formed(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ti: int,
) -> bool {
    if 0 <= ti < graph.states@.len() {
        let tr = graph.states@[ti];
        &&& (tr.ref_state_buf as int) < ref_spec.domain.buffers@.len()
        &&& access_at(ref_spec, tr.ref_state_buf as int) == Some(Access::InOut)
        &&& (tr.read_slot as int) < graph.slots@.len()
        &&& (tr.write_slot as int) < graph.slots@.len()
        &&& tr.read_slot == tr.write_slot
        &&& graph.slots@[tr.read_slot as int].kind == (SlotKind::State {
            ref_buf: tr.ref_state_buf,
        })
        &&& tr.null_slot_protected == null_slot_protected_at(ref_spec, tr.ref_state_buf as int)
    } else {
        false
    }
}

pub open spec fn call_well_formed(ref_spec: &OpSpec, graph: &GraphSpec, ci: int) -> bool {
    if 0 <= ci < graph.calls@.len() {
        let call = &graph.calls@[ci];
        let bnd = &call.binding;
        &&& well_formed(&call.spec)
        &&& acc_dtype_ok(call.spec.numerics.min_acc_dtype, ref_spec.numerics.min_acc_dtype)
        &&& bnd.dims@.len() == call.spec.domain.dims@.len()
        &&& bnd.scalars@.len() == call.spec.domain.scalars@.len()
        &&& bnd.buffers@.len() == call.spec.domain.buffers@.len()
        &&& forall|di: int|
            0 <= di < bnd.dims@.len() ==> {
                let rd = #[trigger] bnd.dims@[di];
                (rd as int) < ref_spec.domain.dims@.len() && dim_bound_covers(
                    call.spec.domain.dims@[di],
                    ref_spec.domain.dims@[rd as int],
                )
            }
        &&& forall|si: int|
            0 <= si < bnd.scalars@.len() ==> {
                let rs = #[trigger] bnd.scalars@[si];
                (rs as int) < ref_spec.domain.scalars@.len() && scalar_decl_covers(
                    call.spec.domain.scalars@[si],
                    ref_spec.domain.scalars@[rs as int],
                    bnd.dims@,
                )
            }
        &&& forall|bi: int|
            0 <= bi < bnd.buffers@.len() ==> {
                let sid = #[trigger] bnd.buffers@[bi];
                &&& (sid as int) < graph.slots@.len()
                &&& call.spec.domain.buffers@[bi].dtype == graph.slots@[sid as int].dtype
                &&& shape_equiv_under(
                    call.spec.domain.buffers@[bi].shape@,
                    bnd.dims@,
                    graph.slots@[sid as int].shape@,
                )
                &&& out_or_inout_at(&call.spec, bi) ==> {
                    &&& !(graph.slots@[sid as int].kind is ExternalIn)
                    &&& match graph.slots@[sid as int].kind {
                        SlotKind::State { ref_buf } => !null_slot_protected_at(
                            ref_spec,
                            ref_buf as int,
                        ) || (access_at(&call.spec, bi) == Some(Access::InOut)
                            && null_slot_protected_at(&call.spec, bi)),
                        _ => true,
                    }
                }
            }
            // No intra-call write aliasing: two writable buffers of one call cannot target the same slot.
        &&& forall|bi: int, bj: int|
            0 <= bi < bnd.buffers@.len() && 0 <= bj < bnd.buffers@.len() && bi != bj
                && out_or_inout_at(&call.spec, bi) && out_or_inout_at(&call.spec, bj)
                ==> #[trigger] bnd.buffers@[bi] != #[trigger] bnd.buffers@[bj]
        &&& call_contract_strict(ref_spec, graph, ci)
    } else {
        false
    }
}

/// Complete structural well-formedness of a candidate `GraphSpec` against `ref_spec`.
pub open spec fn graph_well_formed(ref_spec: &OpSpec, graph: &GraphSpec) -> bool {
    &&& well_formed(ref_spec)
    &&& graph.slots@.len() <= 4294967296
    &&& forall|sid: int|
        0 <= sid < graph.slots@.len() ==> slot_well_formed(
            ref_spec,
            graph,
            sid,
        )
    // Distinct external slots cannot claim the same reference buffer.
    &&& forall|s1: int, s2: int|
        0 <= s1 < graph.slots@.len() && 0 <= s2 < graph.slots@.len() && s1 != s2 && slot_ref_buf(
            #[trigger] graph.slots@[s1].kind,
        ) is Some ==> slot_ref_buf(graph.slots@[s1].kind) != slot_ref_buf(
            #[trigger] graph.slots@[s2].kind,
        )
    // Every reference buffer has a corresponding external slot.
    &&& forall|rb: u32|
        (rb as int) < ref_spec.domain.buffers@.len() ==> (#[trigger] slot_for_ref_buf(
            graph,
            rb,
        )) is Some
        // Persistent state transitions cover every `InOut` buffer uniquely and accurately.
    &&& forall|ti: int|
        0 <= ti < graph.states@.len() ==> state_transition_well_formed(ref_spec, graph, ti)
    &&& forall|t1: int, t2: int|
        0 <= t1 < graph.states@.len() && 0 <= t2 < graph.states@.len() && t1 != t2 ==> (
        #[trigger] graph.states@[t1]).ref_state_buf != (#[trigger] graph.states@[t2]).ref_state_buf
    &&& forall|rb: int|
        0 <= rb < ref_spec.domain.buffers@.len() && access_at(ref_spec, rb) == Some(Access::InOut)
            ==> exists|ti: int|
            0 <= ti < graph.states@.len() && (#[trigger] graph.states@[ti]).ref_state_buf
                == rb as u32
            // Every call cut is well-formed and properly bound.
    &&& forall|ci: int| 0 <= ci < graph.calls@.len() ==> call_well_formed(ref_spec, graph, ci)
}

// ============================================================================
// Ideal Mathematical Graph Semantics (`graph_ideal_satisfied`)
// ============================================================================
/// Exact mathematical value agreement: identical booleans/integers, or valid
/// real/completed quantities with identical completed real value `x`.
pub open spec fn value_agrees_exact(a: Value, b: Value) -> bool {
    match (a, b) {
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::Int(x), Value::Int(y)) => x == y,
        _ => match (Quantity::read(a), Quantity::read(b)) {
            (Some(qa), Some(qb)) => qa.valid() && qb.valid() && qa.x == qb.x,
            _ => false,
        },
    }
}

/// Ideal mathematical tensor (may hold exact `Completed` values such as `1/sqrt(u)`).
pub ghost struct IdealTensor {
    pub dims: Shape,
    pub at: spec_fn(Shape) -> Value,
    pub defined: bool,
}

impl IdealTensor {
    pub open spec fn get(self, p: Shape) -> Value {
        if self.defined && inside(self.dims, p) {
            (self.at)(p)
        } else {
            Value::Invalid
        }
    }
}

pub open spec fn decode_ideal_tensor(dtype: Storage, t: BitTensor) -> IdealTensor {
    IdealTensor {
        dims: t.dims,
        at: |p: Shape| decode_bits_value(dtype, t.get(p)),
        defined: t.defined,
    }
}

/// Ideal step evaluator over exact `IdealTensor` buffers (identical to `eval_steps`,
/// reading buffers directly from `ideal_bufs` without intermediate storage rounding).
pub open spec fn eval_steps_ideal(
    s: &OpSpec,
    nodes: Seq<Expr>,
    dims: spec_fn(u32) -> int,
    scalar_bits: spec_fn(u32) -> int,
    ideal_bufs: spec_fn(u32) -> IdealTensor,
    coords: Seq<int>,
    locals: Seq<Value>,
    reduction: Option<ReduceKind>,
    step: ValueId,
    i: int,
    hi: int,
    acc: Value,
) -> Value
    decreases
            step.node,
            (1int + if hi > i {
                hi - i
            } else {
                0int
            }),
{
    if i >= hi {
        acc
    } else {
        let frame = match reduction {
            Some(_) => seq![Value::Int(i)] + locals,
            None => seq![Value::Int(i), acc] + locals,
        };
        let term = eval_node_ideal(s, nodes, dims, scalar_bits, ideal_bufs, coords, frame, &step);
        if !value_valid(term) {
            Value::Invalid
        } else {
            let next = match reduction {
                Some(kind) => combine_reduce(kind, acc, term),
                None => term,
            };
            if !value_valid(next) {
                Value::Invalid
            } else {
                eval_steps_ideal(
                    s,
                    nodes,
                    dims,
                    scalar_bits,
                    ideal_bufs,
                    coords,
                    locals,
                    reduction,
                    step,
                    i + 1,
                    hi,
                    next,
                )
            }
        }
    }
}

/// Ideal expression evaluator over exact `IdealTensor` buffers.
pub open spec fn eval_node_ideal(
    s: &OpSpec,
    nodes: Seq<Expr>,
    dims: spec_fn(u32) -> int,
    scalar_bits: spec_fn(u32) -> int,
    ideal_bufs: spec_fn(u32) -> IdealTensor,
    coords: Seq<int>,
    locals: Seq<Value>,
    e: &ValueId,
) -> Value
    decreases e.node, 0nat,
{
    match node_at(nodes, *e) {
        None => Value::Invalid,
        Some(op) => match op {
            Expr::BoolLit { bool_val } => Value::Bool(bool_val),
            Expr::IntLit { int_val } => Value::Int(int_val as int),
            Expr::RealLit { real_val } => Value::Real(exact(real_dy(real_val))),
            Expr::Dim { id } => if id < s.domain.dims@.len() {
                Value::Int(dims(id))
            } else {
                Value::Invalid
            },
            Expr::Scalar { id } => if id < s.domain.scalars@.len() {
                decode_bits_value(s.domain.scalars@[id as int].dtype, scalar_bits(id))
            } else {
                Value::Invalid
            },
            Expr::Coord { axis } => if axis < coords.len() {
                Value::Int(coords[axis as int])
            } else {
                Value::Invalid
            },
            Expr::Local { depth } => if depth < locals.len() {
                locals[depth as int]
            } else {
                Value::Invalid
            },
            Expr::At { value, extent, index } => match eval_node_ideal(
                s,
                nodes,
                dims,
                scalar_bits,
                ideal_bufs,
                coords,
                locals,
                &index,
            ) {
                Value::Int(i) if 0 <= i < extent => eval_node_ideal(
                    s,
                    nodes,
                    dims,
                    scalar_bits,
                    ideal_bufs,
                    seq![i],
                    locals,
                    &value,
                ),
                _ => Value::Invalid,
            },
            Expr::Read { buf, index } => {
                let iv = eval_node_ideal(
                    s,
                    nodes,
                    dims,
                    scalar_bits,
                    ideal_bufs,
                    coords,
                    locals,
                    &index,
                );
                match iv {
                    Value::Int(idx) => if buf < s.domain.buffers@.len() && readable_buffer(
                        s,
                        buf as int,
                    ) {
                        let b = s.domain.buffers@[buf as int];
                        let sh = shape(b.shape@, dims);
                        let tensor = ideal_bufs(buf);
                        if positive(sh) && 0 <= idx < size(sh) {
                            let p = coord(sh, idx);
                            if tensor.defined && tensor.dims == sh && inside(sh, p) {
                                (tensor.at)(p)
                            } else {
                                Value::Invalid
                            }
                        } else {
                            Value::Invalid
                        }
                    } else {
                        Value::Invalid
                    },
                    _ => Value::Invalid,
                }
            },
            Expr::Length { buf, axis } => if buf < s.domain.buffers@.len() {
                let b = s.domain.buffers@[buf as int];
                if axis < b.shape@.len() {
                    let sh = shape(b.shape@, dims);
                    if axis < sh.len() {
                        Value::Int(sh[axis as int])
                    } else {
                        Value::Invalid
                    }
                } else {
                    Value::Invalid
                }
            } else {
                Value::Invalid
            },
            Expr::If { cond, then_expr, else_expr } => match eval_node_ideal(
                s,
                nodes,
                dims,
                scalar_bits,
                ideal_bufs,
                coords,
                locals,
                &cond,
            ) {
                Value::Bool(b) => if b {
                    eval_node_ideal(
                        s,
                        nodes,
                        dims,
                        scalar_bits,
                        ideal_bufs,
                        coords,
                        locals,
                        &then_expr,
                    )
                } else {
                    eval_node_ideal(
                        s,
                        nodes,
                        dims,
                        scalar_bits,
                        ideal_bufs,
                        coords,
                        locals,
                        &else_expr,
                    )
                },
                _ => Value::Invalid,
            },
            Expr::Unary { unary_op, arg } => eval_unary(
                unary_op,
                eval_node_ideal(s, nodes, dims, scalar_bits, ideal_bufs, coords, locals, &arg),
            ),
            Expr::Binary { binary_op, lhs, rhs } => {
                let left = eval_node_ideal(
                    s,
                    nodes,
                    dims,
                    scalar_bits,
                    ideal_bufs,
                    coords,
                    locals,
                    &lhs,
                );
                match (binary_op, left) {
                    (BinaryOp::And, Value::Bool(false)) => Value::Bool(false),
                    (BinaryOp::Or, Value::Bool(true)) => Value::Bool(true),
                    _ => eval_binary(
                        binary_op,
                        left,
                        eval_node_ideal(
                            s,
                            nodes,
                            dims,
                            scalar_bits,
                            ideal_bufs,
                            coords,
                            locals,
                            &rhs,
                        ),
                    ),
                }
            },
            Expr::Cast { to, arg } => value_cast(
                to,
                eval_node_ideal(s, nodes, dims, scalar_bits, ideal_bufs, coords, locals, &arg),
            ),
            Expr::Quantize { to, arg } => value_quantize(
                to,
                eval_node_ideal(s, nodes, dims, scalar_bits, ideal_bufs, coords, locals, &arg),
            ),
            Expr::Decode { from, bits } => match eval_node_ideal(
                s,
                nodes,
                dims,
                scalar_bits,
                ideal_bufs,
                coords,
                locals,
                &bits,
            ) {
                Value::Int(b) => decode_bits_value(from, b),
                _ => Value::Invalid,
            },
            Expr::Reduce { kind, lo, hi, body } => match (
                eval_node_ideal(s, nodes, dims, scalar_bits, ideal_bufs, coords, locals, &lo),
                eval_node_ideal(s, nodes, dims, scalar_bits, ideal_bufs, coords, locals, &hi),
            ) {
                (Value::Int(l), Value::Int(h)) => if l < h {
                    let first = eval_node_ideal(
                        s,
                        nodes,
                        dims,
                        scalar_bits,
                        ideal_bufs,
                        coords,
                        seq![Value::Int(l)] + locals,
                        &body,
                    );
                    if !value_valid(first) {
                        Value::Invalid
                    } else if l + 1 >= h {
                        first
                    } else {
                        eval_steps_ideal(
                            s,
                            nodes,
                            dims,
                            scalar_bits,
                            ideal_bufs,
                            coords,
                            locals,
                            Some(kind),
                            body,
                            l + 1,
                            h,
                            first,
                        )
                    }
                } else {
                    Value::Invalid
                },
                _ => Value::Invalid,
            },
            Expr::Fold { init, lo, hi, step } => {
                let initial = eval_node_ideal(
                    s,
                    nodes,
                    dims,
                    scalar_bits,
                    ideal_bufs,
                    coords,
                    locals,
                    &init,
                );
                match (
                    initial,
                    eval_node_ideal(s, nodes, dims, scalar_bits, ideal_bufs, coords, locals, &lo),
                    eval_node_ideal(s, nodes, dims, scalar_bits, ideal_bufs, coords, locals, &hi),
                ) {
                    (v, Value::Int(l), Value::Int(h)) => if !value_valid(v) {
                        Value::Invalid
                    } else if l > h {
                        Value::Invalid
                    } else if l == h {
                        v
                    } else {
                        eval_steps_ideal(
                            s,
                            nodes,
                            dims,
                            scalar_bits,
                            ideal_bufs,
                            coords,
                            locals,
                            None,
                            step,
                            l,
                            h,
                            v,
                        )
                    },
                    _ => Value::Invalid,
                }
            },
            Expr::Let { value, body } => {
                let v = eval_node_ideal(
                    s,
                    nodes,
                    dims,
                    scalar_bits,
                    ideal_bufs,
                    coords,
                    locals,
                    &value,
                );
                if !value_valid(v) {
                    Value::Invalid
                } else {
                    eval_node_ideal(
                        s,
                        nodes,
                        dims,
                        scalar_bits,
                        ideal_bufs,
                        coords,
                        seq![v] + locals,
                        &body,
                    )
                }
            },
        },
    }
}

pub open spec fn slot_shape(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    inp: &InputState,
    sid: int,
) -> Shape {
    if 0 <= sid < graph.slots@.len() {
        shape(graph.slots@[sid].shape@, inp.dims)
    } else {
        Seq::empty()
    }
}

/// Ideal memory state across graph slots during sequential ideal evaluation.
pub ghost struct IdealMem {
    pub tensors: spec_fn(u32) -> IdealTensor,
    pub init: spec_fn(u32) -> bool,
}

pub open spec fn init_ideal_mem(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    inp: &InputState,
) -> IdealMem {
    IdealMem {
        tensors: |sid: u32|
            if (sid as int) < graph.slots@.len() {
                match graph.slots@[sid as int].kind {
                    SlotKind::ExternalIn { ref_buf } | SlotKind::State { ref_buf } => {
                        decode_ideal_tensor(graph.slots@[sid as int].dtype, (inp.tensors)(ref_buf))
                    },
                    SlotKind::ExternalOut { .. } | SlotKind::Intermediate => {
                        IdealTensor {
                            dims: Seq::empty(),
                            at: |_: Shape| Value::Invalid,
                            defined: false,
                        }
                    },
                }
            } else {
                IdealTensor { dims: Seq::empty(), at: |_: Shape| Value::Invalid, defined: false }
            },
        init: |sid: u32|
            (sid as int) < graph.slots@.len() && match graph.slots@[sid as int].kind {
                SlotKind::ExternalIn { .. } | SlotKind::State { .. } => true,
                SlotKind::ExternalOut { .. } | SlotKind::Intermediate => false,
            },
    }
}

pub open spec fn call_ideal_dims(graph: &GraphSpec, inp: &InputState, ci: int) -> spec_fn(
    u32,
) -> int {
    let call = &graph.calls@[ci];
    |d: u32|
        if (d as int) < call.binding.dims@.len() {
            (inp.dims)(call.binding.dims@[d as int])
        } else {
            0int
        }
}

pub open spec fn call_ideal_scalars(graph: &GraphSpec, inp: &InputState, ci: int) -> spec_fn(
    u32,
) -> int {
    let call = &graph.calls@[ci];
    |s: u32|
        if (s as int) < call.binding.scalars@.len() {
            (inp.scalar_bits)(call.binding.scalars@[s as int])
        } else {
            0int
        }
}

pub open spec fn call_ideal_bufs(graph: &GraphSpec, mem: &IdealMem, ci: int) -> spec_fn(
    u32,
) -> IdealTensor {
    let call = &graph.calls@[ci];
    |b: u32|
        if (b as int) < call.binding.buffers@.len() {
            (mem.tensors)(call.binding.buffers@[b as int])
        } else {
            IdealTensor { dims: Seq::empty(), at: |_: Shape| Value::Invalid, defined: false }
        }
}

/// Find the unique `OutputDef` index of `call.spec` writing to graph slot `sid`, if any.
pub open spec fn call_writes_slot(call: &CallCut, sid: u32) -> Option<int> {
    if exists|oi: int|
        0 <= oi < call.spec.math.outputs@.len() && {
            let t = (#[trigger] call.spec.math.outputs@[oi]).target as int;
            t < call.binding.buffers@.len() && call.binding.buffers@[t] == sid
        } {
        Some(
            choose|oi: int|
                0 <= oi < call.spec.math.outputs@.len() && {
                    let t = (#[trigger] call.spec.math.outputs@[oi]).target as int;
                    t < call.binding.buffers@.len() && call.binding.buffers@[t] == sid
                },
        )
    } else {
        None
    }
}

pub open spec fn apply_call_ideal(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    inp: &InputState,
    mem: &IdealMem,
    ci: int,
) -> IdealMem {
    let call = &graph.calls@[ci];
    let cdims = call_ideal_dims(graph, inp, ci);
    let csc = call_ideal_scalars(graph, inp, ci);
    let cbufs = call_ideal_bufs(graph, mem, ci);
    IdealMem {
        tensors: |sid: u32|
            match call_writes_slot(call, sid) {
                Some(oi) => {
                    let o = call.spec.math.outputs@[oi];
                    let sh = slot_shape(ref_spec, graph, inp, sid as int);
                    IdealTensor {
                        dims: sh,
                        at: |p: Shape|
                            eval_node_ideal(
                                &call.spec,
                                call.spec.math.nodes@,
                                cdims,
                                csc,
                                cbufs,
                                p,
                                Seq::empty(),
                                &o.body,
                            ),
                        defined: positive(sh),
                    }
                },
                None => (mem.tensors)(sid),
            },
        init: |sid: u32| call_writes_slot(call, sid) is Some || (mem.init)(sid),
    }
}

pub open spec fn eval_graph_ideal(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    inp: &InputState,
    n: int,
) -> IdealMem
    decreases
            if n > 0 {
                n
            } else {
                0
            },
{
    if n <= 0 {
        init_ideal_mem(ref_spec, graph, inp)
    } else {
        let prev = eval_graph_ideal(ref_spec, graph, inp, n - 1);
        apply_call_ideal(ref_spec, graph, inp, &prev, n - 1)
    }
}

pub open spec fn call_ideal_inputs_ready(graph: &GraphSpec, mem: &IdealMem, ci: int) -> bool {
    let call = &graph.calls@[ci];
    forall|bi: int|
        0 <= bi < call.binding.buffers@.len() && readable_buffer(&call.spec, bi) ==> (mem.init)(
            #[trigger] call.binding.buffers@[bi],
        )
}

pub open spec fn ref_output_for_buf(ref_spec: &OpSpec, ref_buf: u32) -> Option<OutputDef> {
    if exists|oi: int|
        0 <= oi < ref_spec.math.outputs@.len() && (#[trigger] ref_spec.math.outputs@[oi]).target
            == ref_buf {
        let oi = choose|oi: int|
            0 <= oi < ref_spec.math.outputs@.len() && (#[trigger] ref_spec.math.outputs@[oi]).target
                == ref_buf;
        Some(ref_spec.math.outputs@[oi])
    } else {
        None
    }
}

/// Ideal mathematical satisfaction: for every legal input of `ref_spec`, every call reads
/// initialized slots and every final external output and persistent state slot matches
/// `ref_spec`'s exact mathematical output formula at every coordinate.
pub open spec fn graph_ideal_satisfied(ref_spec: &OpSpec, graph: &GraphSpec) -> bool {
    &&& graph_well_formed(ref_spec, graph)
    &&& spec_valid(ref_spec)
    &&& forall|inp: InputState|
        input_valid(ref_spec, &inp) ==> {
            &&& forall|ci: int|
                0 <= ci < graph.calls@.len() ==> call_ideal_inputs_ready(
                    graph,
                    &eval_graph_ideal(ref_spec, graph, &inp, ci),
                    ci,
                )
            &&& {
                let final_mem = eval_graph_ideal(ref_spec, graph, &inp, graph.calls@.len() as int);
                forall|sid: int|
                    0 <= sid < graph.slots@.len() ==> match #[trigger] graph.slots@[sid].kind {
                        SlotKind::ExternalOut { ref_buf } | SlotKind::State { ref_buf } => {
                            &&& (final_mem.init)(sid as u32)
                            &&& match ref_output_for_buf(ref_spec, ref_buf) {
                                Some(o) => {
                                    let sh = buffer_shape(ref_spec, &inp, ref_buf as int);
                                    let t = (final_mem.tensors)(sid as u32);
                                    t.defined && t.dims == sh && forall|p: Shape|
                                        inside(sh, p) ==> value_agrees_exact(
                                            #[trigger] (t.at)(p),
                                            eval_expr(ref_spec, &inp, p, Seq::empty(), &o.body),
                                        )
                                },
                                None => false,
                            }
                        },
                        _ => true,
                    }
            }
        }
}

// ============================================================================
// Concrete Execution & End-to-End Composed Satisfaction (`graph_satisfied`)
// ============================================================================
/// Concrete bit-level memory state across graph slots during sequential execution.
pub ghost struct GraphMem {
    pub tensors: spec_fn(u32) -> BitTensor,
    pub init: spec_fn(u32) -> bool,
    pub writes: spec_fn(u32, Seq<int>) -> nat,
}

pub open spec fn init_graph_mem(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    inp: &InputState,
) -> GraphMem {
    GraphMem {
        tensors: |sid: u32|
            if (sid as int) < graph.slots@.len() {
                match graph.slots@[sid as int].kind {
                    SlotKind::ExternalIn { ref_buf } | SlotKind::State { ref_buf } => {
                        (inp.tensors)(ref_buf)
                    },
                    SlotKind::ExternalOut { .. } | SlotKind::Intermediate => {
                        bit_tensor(Seq::empty(), false, |_: Shape| -1int)
                    },
                }
            } else {
                bit_tensor(Seq::empty(), false, |_: Shape| -1int)
            },
        init: |sid: u32|
            (sid as int) < graph.slots@.len() && match graph.slots@[sid as int].kind {
                SlotKind::ExternalIn { .. } | SlotKind::State { .. } => true,
                SlotKind::ExternalOut { .. } | SlotKind::Intermediate => false,
            },
        writes: |_: u32, _: Seq<int>| 0nat,
    }
}

pub open spec fn call_input_state(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    inp: &InputState,
    mem: &GraphMem,
    ci: int,
) -> InputState {
    let call = &graph.calls@[ci];
    InputState {
        dims: call_ideal_dims(graph, inp, ci),
        scalar_bits: call_ideal_scalars(graph, inp, ci),
        tensors: |b: u32|
            if (b as int) < call.binding.buffers@.len() {
                (mem.tensors)(call.binding.buffers@[b as int])
            } else {
                bit_tensor(Seq::empty(), false, |_: Shape| -1int)
            },
    }
}

pub open spec fn call_inputs_ready(graph: &GraphSpec, mem: &GraphMem, ci: int) -> bool {
    let call = &graph.calls@[ci];
    forall|bi: int|
        0 <= bi < call.binding.buffers@.len() && readable_buffer(&call.spec, bi) ==> (mem.init)(
            #[trigger] call.binding.buffers@[bi],
        )
}

/// Find the unique writable (`Out` or `InOut`) local buffer of `call` bound to `sid`, if any.
pub open spec fn call_writable_buf_for_slot(call: &CallCut, sid: u32) -> Option<u32> {
    if exists|bi: int|
        0 <= bi < call.binding.buffers@.len() && out_or_inout_at(&call.spec, bi) && (
        #[trigger] call.binding.buffers@[bi]) == sid {
        let bi = choose|bi: int|
            0 <= bi < call.binding.buffers@.len() && out_or_inout_at(&call.spec, bi) && (
            #[trigger] call.binding.buffers@[bi]) == sid;
        Some(bi as u32)
    } else {
        None
    }
}

pub open spec fn apply_call_exec(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    inp: &InputState,
    ci: int,
    mem: &GraphMem,
    exec: &Execution,
) -> GraphMem {
    let call = &graph.calls@[ci];
    GraphMem {
        tensors: |sid: u32|
            match call_writable_buf_for_slot(call, sid) {
                Some(bi) => {
                    let sh = slot_shape(ref_spec, graph, inp, sid as int);
                    bit_tensor(sh, true, |p: Shape| (exec.bits)(bi, p))
                },
                None => (mem.tensors)(sid),
            },
        init: |sid: u32| call_writable_buf_for_slot(call, sid) is Some || (mem.init)(sid),
        writes: |sid: u32, p: Seq<int>|
            match call_writable_buf_for_slot(call, sid) {
                Some(bi) => (mem.writes)(sid, p) + (exec.writes)(bi, p),
                None => (mem.writes)(sid, p),
            },
    }
}

pub open spec fn exec_graph_mem(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    inp: &InputState,
    execs: Seq<Execution>,
    n: int,
) -> GraphMem
    decreases
            if n > 0 {
                n
            } else {
                0
            },
{
    if n <= 0 {
        init_graph_mem(ref_spec, graph, inp)
    } else {
        let prev = exec_graph_mem(ref_spec, graph, inp, execs, n - 1);
        apply_call_exec(ref_spec, graph, inp, n - 1, &prev, &execs[n - 1])
    }
}

/// Find the graph slot corresponding to reference buffer `ref_buf`.
pub open spec fn slot_for_ref_buf(graph: &GraphSpec, ref_buf: u32) -> Option<u32> {
    if exists|sid: int|
        0 <= sid < graph.slots@.len() && slot_ref_buf(#[trigger] graph.slots@[sid].kind) == Some(
            ref_buf,
        ) {
        let sid = choose|sid: int|
            0 <= sid < graph.slots@.len() && slot_ref_buf(#[trigger] graph.slots@[sid].kind)
                == Some(ref_buf);
        Some(sid as u32)
    } else {
        None
    }
}

/// Project a final `GraphMem` onto a reference-level `Execution` observation.
pub open spec fn projected_execution(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    final_mem: &GraphMem,
) -> Execution {
    Execution {
        acc_dtype: ref_spec.numerics.min_acc_dtype,
        bits: |ref_buf: u32, p: Seq<int>|
            match slot_for_ref_buf(graph, ref_buf) {
                Some(sid) => (final_mem.tensors)(sid).get(p),
                None => -1int,
            },
        writes: |ref_buf: u32, p: Seq<int>|
            match slot_for_ref_buf(graph, ref_buf) {
                Some(sid) => (final_mem.writes)(sid, p),
                None => 0nat,
            },
    }
}

/// End-to-end concrete obligations on the final memory image of a graph run:
/// external inputs are untouched, protected null state slots have zero writes and preserved
/// bits, every external output and persistent state slot is initialized and meets `ref_spec`'s
/// per-output numeric policy (`output_value_ok`) at every coordinate.
pub open spec fn graph_final_obligations(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    inp: &InputState,
    final_mem: &GraphMem,
) -> bool {
    let proj = projected_execution(ref_spec, graph, final_mem);
    &&& forall|sid: int|
        0 <= sid < graph.slots@.len() ==> match #[trigger] graph.slots@[sid].kind {
            SlotKind::ExternalIn { ref_buf } => {
                let sh = buffer_shape(ref_spec, inp, ref_buf as int);
                forall|p: Shape|
                    inside(sh, p) ==> (final_mem.writes)(sid as u32, p) == 0nat && (
                    final_mem.tensors)(sid as u32).get(p) == old_bits(inp, ref_buf as int, p)
            },
            SlotKind::ExternalOut { .. } => (final_mem.init)(sid as u32),
            SlotKind::State { ref_buf } => {
                &&& (final_mem.init)(sid as u32)
                &&& null_slot_protected_at(ref_spec, ref_buf as int) ==> {
                    let sh = buffer_shape(ref_spec, inp, ref_buf as int);
                    forall|p: Shape|
                        inside(sh, p) && p.len() > 0 && p[0] == 0 ==> (final_mem.writes)(
                            sid as u32,
                            p,
                        ) == 0nat && (final_mem.tensors)(sid as u32).get(p) == old_bits(
                            inp,
                            ref_buf as int,
                            p,
                        )
                }
            },
            SlotKind::Intermediate => true,
        }
    &&& effects_satisfied(ref_spec, inp, &proj)
    &&& outputs_numeric_satisfied(ref_spec, inp, &proj)
}

/// Declarative `GraphSatisfied` predicate:
/// 1. Structural well-formedness (`graph_well_formed`).
/// 2. Exact external output and persistent state write multiplicity (`graph_external_write_multiplicity`).
/// 3. Exact ideal mathematical equivalence (`graph_ideal_satisfied`, including `spec_valid`).
/// 4. For every legal input of `ref_spec` and every admissible sequence of per-call concrete
///    observations satisfying each call's `OpSpec`, every call's input domain holds inductively
///    and the final graph state satisfies every output, persistent state, write-protection,
///    exact write-multiplicity (`effects_satisfied`), and numerical tolerance obligation of `ref_spec`.
pub open spec fn graph_satisfied(ref_spec: &OpSpec, graph: &GraphSpec) -> bool {
    &&& graph_well_formed(ref_spec, graph)
    &&& graph_external_write_multiplicity(graph)
    &&& graph_ideal_satisfied(ref_spec, graph)
    &&& forall|inp: InputState, execs: Seq<Execution>|
        input_valid(ref_spec, &inp) && execs.len() == graph.calls@.len() && (forall|k: int|
            #![trigger graph.calls@[k], execs[k]]
            0 <= k < graph.calls@.len() ==> {
                let mem_k = exec_graph_mem(ref_spec, graph, &inp, execs, k);
                let cinp = call_input_state(ref_spec, graph, &inp, &mem_k, k);
                call_inputs_ready(graph, &mem_k, k) && input_valid(&graph.calls@[k].spec, &cinp)
                    ==> run_obligations(&graph.calls@[k].spec, &cinp, &execs[k])
            }) ==> {
            &&& forall|k: int|
                #![trigger graph.calls@[k]]
                0 <= k < graph.calls@.len() ==> {
                    let mem_k = exec_graph_mem(ref_spec, graph, &inp, execs, k);
                    let cinp = call_input_state(ref_spec, graph, &inp, &mem_k, k);
                    call_inputs_ready(graph, &mem_k, k) && input_valid(&graph.calls@[k].spec, &cinp)
                }
            &&& graph_final_obligations(
                ref_spec,
                graph,
                &inp,
                &exec_graph_mem(ref_spec, graph, &inp, execs, graph.calls@.len() as int),
            )
        }
}

/// Completed-real dual-scale error envelope soundness over `Cut` values.
/// Encloses ideal value `x_star`, magnitude `m_star >= |x_star|`, and distance
/// `|h - x_star|` against absolute, exact-relative, and magnitude-relative bounds.
pub open spec fn cut_env_sound(e: CoreErrorEnvelope, h: Cut, x_star: Cut, m_star: Cut) -> bool {
    &&& h.wf()
    &&& x_star.wf()
    &&& m_star.wf()
    &&& !x_star.below(real_dy(e.ideal_lo))
    &&& !x_star.above(real_dy(e.ideal_hi))
    &&& !m_star.below(real_dy(e.mag_lo))
    &&& !m_star.above(real_dy(e.mag_hi))
    &&& x_star.abs().le(m_star)
    &&& h.sub(x_star).abs().le(Cut::point(real_dy(e.max_abs_err)))
    &&& h.sub(x_star).abs().le(
        Cut::point(real_dy(e.exact_rel)).mul(x_star.abs()).add(Cut::point(real_dy(e.exact_abs))),
    )
    &&& h.sub(x_star).abs().le(
        Cut::point(real_dy(e.mag_rel)).mul(m_star).add(Cut::point(real_dy(e.mag_abs))),
    )
}

/// Strict call interface obligations isolated behind an opaque boundary:
/// 1. `ExactAlgebraic` mode monotonicity (`ExactAlgebraic` reference requires `ExactAlgebraic` calls).
/// 2. Exact `null_slot_protected` agreement on writable `ExternalOut` and `State` bindings.
/// 3. No intra-call write or read-write slot aliasing (a writable buffer cannot share a slot
///    with any other buffer of the same call).
#[verifier::opaque]
pub open spec fn call_contract_strict(ref_spec: &OpSpec, graph: &GraphSpec, ci: int) -> bool {
    if 0 <= ci < graph.calls@.len() {
        let call = &graph.calls@[ci];
        let bnd = &call.binding;
        &&& (ref_spec.numerics.mode is ExactAlgebraic ==> call.spec.numerics.mode is ExactAlgebraic)
        &&& forall|bi: int|
            0 <= bi < bnd.buffers@.len() && out_or_inout_at(&call.spec, bi) ==> {
                let sid = #[trigger] bnd.buffers@[bi];
                (sid as int) < graph.slots@.len() && match graph.slots@[sid as int].kind {
                    SlotKind::ExternalOut { .. } => !null_slot_protected_at(&call.spec, bi),
                    SlotKind::State { ref_buf } => {
                        &&& null_slot_protected_at(&call.spec, bi) == null_slot_protected_at(
                            ref_spec,
                            ref_buf as int,
                        )
                        &&& (!null_slot_protected_at(ref_spec, ref_buf as int) || access_at(
                            &call.spec,
                            bi,
                        ) == Some(Access::InOut))
                    },
                    _ => true,
                }
            }
        &&& forall|bi: int, bj: int|
            0 <= bi < bnd.buffers@.len() && 0 <= bj < bnd.buffers@.len() && bi != bj && (
            out_or_inout_at(&call.spec, bi) || out_or_inout_at(&call.spec, bj))
                ==> #[trigger] bnd.buffers@[bi] != #[trigger] bnd.buffers@[bj]
    } else {
        false
    }
}

/// Every external output and persistent state slot is written by exactly one call.
#[verifier::opaque]
pub open spec fn graph_external_write_multiplicity(graph: &GraphSpec) -> bool {
    forall|sid: int|
        0 <= sid < graph.slots@.len() ==> match #[trigger] graph.slots@[sid].kind {
            SlotKind::ExternalOut { .. } | SlotKind::State { .. } => exists|ci: int|
                0 <= ci < graph.calls@.len() && #[trigger] call_writable_buf_for_slot(
                    &graph.calls@[ci],
                    sid as u32,
                ) is Some && forall|cj: int|
                    0 <= cj < graph.calls@.len() && cj != ci
                        ==> #[trigger] call_writable_buf_for_slot(
                        &graph.calls@[cj],
                        sid as u32,
                    ) is None,
            _ => true,
        }
}

} // verus!
