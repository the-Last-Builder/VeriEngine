//! Verified ideal graph inlining (`inline_graph_ideal`), symbolic equivalence checking
//! (`check_expr_equiv`), and exact dependency-diff extraction (`find_dependency_diff`).
use super::lemmas::*;
use super::types::*;
use super::well_formed::*;
use crate::model_proofs::number as number_proofs;
use crate::numerics::*;
use verimath_model::analysis::Cut;
use verimath_model::graph::*;
use verimath_model::number::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::quantity::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

/// Symbolic representation of a graph slot's ideal value in reference-domain coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotExpr {
    /// Initial external input or initial persistent state buffer of `ref_spec`.
    External { ref_buf: u32, rank: usize },
    /// Expression in `ComposedGraph.nodes` evaluated at `coords[0..rank]` with empty locals.
    Computed { body: ValueId, rank: usize },
}

/// Complete ideal composition of a candidate `GraphSpec` into a single reference-level DAG.
pub struct ComposedGraph {
    pub nodes: Vec<Expr>,
    pub final_slots: Vec<Option<SlotExpr>>,
}

/// Outcome of ideal graph inlining.
pub enum InlineOutcome {
    Composed(ComposedGraph),
    Violation(GraphViolation),
    Unsupported(UnsupportedReason),
}

pub open spec fn slot_expr_matches_ideal(
    ref_spec: &OpSpec,
    nodes: Seq<Expr>,
    inp: &InputState,
    se: Option<SlotExpr>,
    t: IdealTensor,
    init: bool,
    expected_shape: Shape,
) -> bool {
    &&& (se is Some) == init
    &&& match se {
        None => true,
        Some(SlotExpr::External { ref_buf, rank }) => {
            &&& (ref_buf as int) < ref_spec.domain.buffers@.len()
            &&& readable_buffer(ref_spec, ref_buf as int)
            &&& rank == ref_spec.domain.buffers@[ref_buf as int].shape@.len()
            &&& t == decode_ideal_tensor(
                ref_spec.domain.buffers@[ref_buf as int].dtype,
                (inp.tensors)(ref_buf),
            )
            &&& t.dims == expected_shape
            &&& t.defined
        },
        Some(SlotExpr::Computed { body, rank }) => {
            &&& before(body, nodes.len() as int)
            &&& rank == expected_shape.len()
            &&& t.dims == expected_shape
            &&& t.defined == positive(expected_shape)
            &&& forall|p: Shape|
                inside(expected_shape, p) ==> (#[trigger] (t.at)(p)) == eval_node(
                    ref_spec,
                    nodes,
                    inp,
                    p,
                    Seq::empty(),
                    &body,
                )
        },
    }
}

#[verifier::opaque]
pub open spec fn slots_match_ideal_mem(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    nodes: Seq<Expr>,
    inp: &InputState,
    slot_state: Seq<Option<SlotExpr>>,
    mem: &IdealMem,
) -> bool {
    &&& slot_state.len() == graph.slots@.len()
    &&& forall|sid: int|
        0 <= sid < graph.slots@.len() ==> slot_expr_matches_ideal(
            ref_spec,
            nodes,
            inp,
            #[trigger] slot_state[sid],
            (mem.tensors)(sid as u32),
            (mem.init)(sid as u32),
            slot_shape(ref_spec, graph, inp, sid),
        )
}

impl ComposedGraph {
    pub open spec fn matches_ideal(&self, ref_spec: &OpSpec, graph: &GraphSpec) -> bool {
        &&& graph_ordered(self.nodes@)
        &&& self.final_slots@.len() == graph.slots@.len()
        &&& forall|s: int|
            0 <= s < self.final_slots@.len() ==> match #[trigger] self.final_slots@[s] {
                Some(SlotExpr::Computed { body, .. }) => before(body, self.nodes@.len() as int),
                _ => true,
            }
        &&& forall|inp: InputState|
            input_valid(ref_spec, &inp) ==> {
                &&& forall|ci: int|
                    0 <= ci < graph.calls@.len() ==> call_ideal_inputs_ready(
                        graph,
                        &eval_graph_ideal(ref_spec, graph, &inp, ci),
                        ci,
                    )
                &&& slots_match_ideal_mem(
                    ref_spec,
                    graph,
                    self.nodes@,
                    &inp,
                    self.final_slots@,
                    &eval_graph_ideal(ref_spec, graph, &inp, graph.calls@.len() as int),
                )
            }
    }
}

// ============================================================================
// Core Node Evaluation Invariance & Coordinate Algebra Lemmas
// ============================================================================
pub proof fn lemma_eval_node_prefix(
    s: &OpSpec,
    nodes1: Seq<Expr>,
    nodes2: Seq<Expr>,
    inp: &InputState,
    coords: Seq<int>,
    locals: Seq<Value>,
    e: ValueId,
)
    requires
        graph_ordered(nodes1),
        nodes1.len() <= nodes2.len(),
        forall|i: int| 0 <= i < nodes1.len() ==> #[trigger] nodes2[i] == nodes1[i],
        before(e, nodes1.len() as int),
    ensures
        eval_node(s, nodes2, inp, coords, locals, &e) == eval_node(
            s,
            nodes1,
            inp,
            coords,
            locals,
            &e,
        ),
    decreases e.node, 0nat,
{
    let op = nodes1[e.node as int];
    assert(nodes2[e.node as int] == op);
    assert(operands_before(op, e.node as int));
    match op {
        Expr::BoolLit { .. }
        | Expr::IntLit { .. }
        | Expr::RealLit { .. }
        | Expr::Dim { .. }
        | Expr::Scalar { .. }
        | Expr::Coord { .. }
        | Expr::Local { .. }
        | Expr::Length { .. } => {},
        Expr::Read { index, .. } => {
            lemma_eval_node_prefix(s, nodes1, nodes2, inp, coords, locals, index);
        },
        Expr::At { value, extent, index } => {
            lemma_eval_node_prefix(s, nodes1, nodes2, inp, coords, locals, index);
            if let Value::Int(i) = eval_node(s, nodes1, inp, coords, locals, &index) {
                if 0 <= i < extent {
                    lemma_eval_node_prefix(s, nodes1, nodes2, inp, seq![i], locals, value);
                }
            }
        },
        Expr::If { cond, then_expr, else_expr } => {
            lemma_eval_node_prefix(s, nodes1, nodes2, inp, coords, locals, cond);
            if let Value::Bool(b) = eval_node(s, nodes1, inp, coords, locals, &cond) {
                if b {
                    lemma_eval_node_prefix(s, nodes1, nodes2, inp, coords, locals, then_expr);
                } else {
                    lemma_eval_node_prefix(s, nodes1, nodes2, inp, coords, locals, else_expr);
                }
            }
        },
        Expr::Unary { arg, .. } | Expr::Cast { arg, .. } | Expr::Quantize { arg, .. } => {
            lemma_eval_node_prefix(s, nodes1, nodes2, inp, coords, locals, arg);
        },
        Expr::Decode { bits, .. } => {
            lemma_eval_node_prefix(s, nodes1, nodes2, inp, coords, locals, bits);
        },
        Expr::Binary { lhs, rhs, .. } => {
            lemma_eval_node_prefix(s, nodes1, nodes2, inp, coords, locals, lhs);
            lemma_eval_node_prefix(s, nodes1, nodes2, inp, coords, locals, rhs);
        },
        Expr::Reduce { kind, lo, hi, body } => {
            lemma_eval_node_prefix(s, nodes1, nodes2, inp, coords, locals, lo);
            lemma_eval_node_prefix(s, nodes1, nodes2, inp, coords, locals, hi);
            match (
                eval_node(s, nodes1, inp, coords, locals, &lo),
                eval_node(s, nodes1, inp, coords, locals, &hi),
            ) {
                (Value::Int(l), Value::Int(h)) if l < h => {
                    lemma_eval_node_prefix(
                        s,
                        nodes1,
                        nodes2,
                        inp,
                        coords,
                        seq![Value::Int(l)] + locals,
                        body,
                    );
                    let first = eval_node(
                        s,
                        nodes1,
                        inp,
                        coords,
                        seq![Value::Int(l)] + locals,
                        &body,
                    );
                    if value_valid(first) && l + 1 < h {
                        lemma_eval_steps_prefix(
                            s,
                            nodes1,
                            nodes2,
                            inp,
                            coords,
                            locals,
                            Some(kind),
                            body,
                            l + 1,
                            h,
                            first,
                        );
                    }
                },
                _ => {},
            }
        },
        Expr::Fold { init, lo, hi, step } => {
            lemma_eval_node_prefix(s, nodes1, nodes2, inp, coords, locals, init);
            lemma_eval_node_prefix(s, nodes1, nodes2, inp, coords, locals, lo);
            lemma_eval_node_prefix(s, nodes1, nodes2, inp, coords, locals, hi);
            match (
                eval_node(s, nodes1, inp, coords, locals, &init),
                eval_node(s, nodes1, inp, coords, locals, &lo),
                eval_node(s, nodes1, inp, coords, locals, &hi),
            ) {
                (v, Value::Int(l), Value::Int(h)) if value_valid(v) && l < h => {
                    lemma_eval_steps_prefix(
                        s,
                        nodes1,
                        nodes2,
                        inp,
                        coords,
                        locals,
                        None,
                        step,
                        l,
                        h,
                        v,
                    );
                },
                _ => {},
            }
        },
        Expr::Let { value, body } => {
            lemma_eval_node_prefix(s, nodes1, nodes2, inp, coords, locals, value);
            let v = eval_node(s, nodes1, inp, coords, locals, &value);
            if value_valid(v) {
                lemma_eval_node_prefix(s, nodes1, nodes2, inp, coords, seq![v] + locals, body);
            }
        },
    }
}

proof fn lemma_eval_steps_prefix(
    s: &OpSpec,
    nodes1: Seq<Expr>,
    nodes2: Seq<Expr>,
    inp: &InputState,
    coords: Seq<int>,
    locals: Seq<Value>,
    reduction: Option<ReduceKind>,
    step: ValueId,
    i: int,
    hi: int,
    acc: Value,
)
    requires
        graph_ordered(nodes1),
        nodes1.len() <= nodes2.len(),
        forall|k: int| 0 <= k < nodes1.len() ==> #[trigger] nodes2[k] == nodes1[k],
        before(step, nodes1.len() as int),
    ensures
        eval_steps(s, nodes2, inp, coords, locals, reduction, step, i, hi, acc) == eval_steps(
            s,
            nodes1,
            inp,
            coords,
            locals,
            reduction,
            step,
            i,
            hi,
            acc,
        ),
    decreases
            step.node,
            (1int + if hi > i {
                hi - i
            } else {
                0int
            }),
{
    if i < hi {
        let frame = match reduction {
            Some(_) => seq![Value::Int(i)] + locals,
            None => seq![Value::Int(i), acc] + locals,
        };
        lemma_eval_node_prefix(s, nodes1, nodes2, inp, coords, frame, step);
        let term = eval_node(s, nodes1, inp, coords, frame, &step);
        if value_valid(term) {
            let next = match reduction {
                Some(kind) => combine_reduce(kind, acc, term),
                None => term,
            };
            if value_valid(next) {
                lemma_eval_steps_prefix(
                    s,
                    nodes1,
                    nodes2,
                    inp,
                    coords,
                    locals,
                    reduction,
                    step,
                    i + 1,
                    hi,
                    next,
                );
            }
        }
    }
}

pub(crate) proof fn lemma_coord_rank1(sh: Shape, i: int)
    requires
        sh.len() == 1,
        sh[0] > 0,
        0 <= i < sh[0],
    ensures
        positive(sh),
        size(sh) == sh[0] as nat,
        0 <= i < size(sh) as int,
        coord(sh, i) =~= seq![i],
        inside(sh, coord(sh, i)),
{
    assert(sh.skip(1).len() == 0);
    assert(size(sh.skip(1)) == 1nat);
    assert(size(sh) == (sh[0] as nat) * 1nat);
    assert((sh[0] as nat) * 1nat == sh[0] as nat);
    lemma_small_mod(i as nat, sh[0] as nat);
    assert((i / 1) % sh[0] == i);
}

pub(crate) proof fn lemma_coord_rank2(sh: Shape, i0: int, i1: int)
    requires
        sh.len() == 2,
        sh[0] > 0,
        sh[1] > 0,
        0 <= i0 < sh[0],
        0 <= i1 < sh[1],
    ensures
        positive(sh),
        size(sh) == (sh[0] as nat) * (sh[1] as nat),
        0 <= i0 * sh[1] + i1 < size(sh) as int,
        coord(sh, i0 * sh[1] + i1) =~= seq![i0, i1],
        inside(sh, coord(sh, i0 * sh[1] + i1)),
{
    let d0 = sh[0];
    let d1 = sh[1];
    assert(sh.skip(1) =~= seq![d1]);
    assert(sh.skip(2).len() == 0);
    assert(size(sh.skip(2)) == 1nat);
    assert(sh.skip(1).skip(1).len() == 0);
    assert(size(sh.skip(1).skip(1)) == 1nat);
    assert(size(sh.skip(1)) == (d1 as nat) * 1nat);
    assert(size(sh.skip(1)) == d1 as nat);
    assert(size(sh) == (d0 as nat) * (d1 as nat));
    let idx = i0 * d1 + i1;
    assert(0 <= idx && idx < d0 * d1) by (nonlinear_arith)
        requires
            0 <= i0 < d0,
            0 <= i1 < d1,
            idx == i0 * d1 + i1,
    ;
    lemma_fundamental_div_mod_converse(idx, d1, i0, i1);
    assert(idx / d1 == i0);
    assert(idx % d1 == i1);
    lemma_small_mod(i0 as nat, d0 as nat);
    assert((idx / (size(sh.skip(1)) as int)) % d0 == i0);
    assert((idx / (size(sh.skip(2)) as int)) % d1 == i1);
}

proof fn lemma_mod_trans(x: int, m: int, dv: int)
    requires
        m > 0,
        dv > 0,
        x % m == 0,
        m % dv == 0,
    ensures
        x % dv == 0,
{
    lemma_fundamental_div_mod(x, m);
    lemma_fundamental_div_mod(m, dv);
    let q = (x / m) * (m / dv);
    assert(x == q * dv) by (nonlinear_arith)
        requires
            x == m * (x / m) + 0,
            m == dv * (m / dv) + 0,
            q == (x / m) * (m / dv),
    ;
    lemma_mod_multiples_basic(q, dv);
}

// ============================================================================
// Positive Extent Check & Extent Translation
// ============================================================================
fn check_extent_positive(dims: &Vec<DimBound>, e: &Extent) -> (ok: bool)
    requires
        dims@.len() <= u32::MAX,
        forall|i: int| 0 <= i < dims@.len() ==> dim_bound_well_formed(#[trigger] dims@[i]),
    ensures
        ok ==> forall|dim_env: spec_fn(u32) -> int|
            (forall|d: u32|
                (d as int) < dims@.len() ==> dims@[d as int].min as int <= #[trigger] dim_env(d)
                    <= dims@[d as int].max as int && dim_env(d) % (
                dims@[d as int].multiple_of as int) == 0) ==> extent(*e, dim_env) > 0,
    decreases e,
{
    match e {
        Extent::Const { val } => *val > 0,
        Extent::Dim { dim_id } => {
            let d = *dim_id as usize;
            if d < dims.len() && dims[d].min > 0 {
                proof {
                    assert forall|dim_env: spec_fn(u32) -> int|
                        (forall|k: u32|
                            (k as int) < dims@.len() ==> dims@[k as int].min as int
                                <= #[trigger] dim_env(k) <= dims@[k as int].max as int && dim_env(k)
                                % (dims@[k as int].multiple_of as int) == 0) implies extent(
                        *e,
                        dim_env,
                    ) > 0 by {
                        assert(dim_env(*dim_id) >= dims@[d as int].min as int);
                    };
                }
                true
            } else {
                false
            }
        },
        Extent::Div { dim_id, divisor } => {
            let d = *dim_id as usize;
            if d >= dims.len() || *divisor == 0 {
                return false;
            }
            let b = dims[d];
            let div_ok = (b.min == b.max && b.min % *divisor == 0) || b.multiple_of % *divisor == 0;
            if !div_ok || b.min < *divisor {
                return false;
            }
            proof {
                assert forall|dim_env: spec_fn(u32) -> int|
                    (forall|k: u32|
                        (k as int) < dims@.len() ==> dims@[k as int].min as int
                            <= #[trigger] dim_env(k) <= dims@[k as int].max as int && dim_env(k) % (
                        dims@[k as int].multiple_of as int) == 0) implies extent(*e, dim_env)
                    > 0 by {
                    let x = dim_env(*dim_id);
                    let dv = *divisor as int;
                    if b.multiple_of % *divisor == 0 {
                        lemma_mod_trans(x, b.multiple_of as int, dv);
                    } else {
                        assert(x == b.min as int);
                        assert(x % dv == 0);
                    }
                    lemma_div_is_ordered(dv, x, dv);
                    lemma_div_by_self(dv);
                };
            }
            true
        },
        Extent::Cdiv { dim_id, divisor } => {
            let d = *dim_id as usize;
            if d >= dims.len() || *divisor == 0 || dims[d].min == 0 {
                return false;
            }
            proof {
                assert forall|dim_env: spec_fn(u32) -> int|
                    (forall|k: u32|
                        (k as int) < dims@.len() ==> dims@[k as int].min as int
                            <= #[trigger] dim_env(k) <= dims@[k as int].max as int && dim_env(k) % (
                        dims@[k as int].multiple_of as int) == 0) implies extent(*e, dim_env)
                    > 0 by {
                    let x = dim_env(*dim_id);
                    let dv = *divisor as int;
                    lemma_div_is_ordered(dv, x + dv - 1, dv);
                    lemma_div_by_self(dv);
                };
            }
            true
        },
        Extent::CeilDiv(inner, divisor) => {
            if *divisor == 0 || !check_extent_positive(dims, inner) {
                return false;
            }
            proof {
                assert forall|dim_env: spec_fn(u32) -> int|
                    (forall|k: u32|
                        (k as int) < dims@.len() ==> dims@[k as int].min as int
                            <= #[trigger] dim_env(k) <= dims@[k as int].max as int && dim_env(k) % (
                        dims@[k as int].multiple_of as int) == 0) implies extent(*e, dim_env)
                    > 0 by {
                    let n = extent(**inner, dim_env);
                    let dv = *divisor as int;
                    lemma_div_is_ordered(dv, n + dv - 1, dv);
                    lemma_div_by_self(dv);
                };
            }
            true
        },
        Extent::Add(a, b) => {
            if !check_extent_positive(dims, a) || !check_extent_positive(dims, b) {
                return false;
            }
            proof {
                assert forall|dim_env: spec_fn(u32) -> int|
                    (forall|k: u32|
                        (k as int) < dims@.len() ==> dims@[k as int].min as int
                            <= #[trigger] dim_env(k) <= dims@[k as int].max as int && dim_env(k) % (
                        dims@[k as int].multiple_of as int) == 0) implies extent(*e, dim_env)
                    > 0 by {
                    assert(extent(**a, dim_env) > 0 && extent(**b, dim_env) > 0);
                };
            }
            true
        },
        Extent::Mul(a, b) => {
            if !check_extent_positive(dims, a) || !check_extent_positive(dims, b) {
                return false;
            }
            proof {
                assert forall|dim_env: spec_fn(u32) -> int|
                    (forall|k: u32|
                        (k as int) < dims@.len() ==> dims@[k as int].min as int
                            <= #[trigger] dim_env(k) <= dims@[k as int].max as int && dim_env(k) % (
                        dims@[k as int].multiple_of as int) == 0) implies extent(*e, dim_env)
                    > 0 by {
                    lemma_mul_strictly_positive(extent(**a, dim_env), extent(**b, dim_env));
                };
            }
            true
        },
    }
}

pub(crate) fn check_shape_positive(ref_spec: &OpSpec, sh: &Vec<Extent>) -> (ok: bool)
    requires
        well_formed(ref_spec),
    ensures
        ok ==> forall|inp: InputState|
            input_valid(ref_spec, &inp) ==> positive(#[trigger] shape(sh@, inp.dims)),
{
    if ref_spec.domain.dims.len() > u32::MAX as usize {
        return false;
    }
    let mut i = 0;
    while i < sh.len()
        invariant
            well_formed(ref_spec),
            ref_spec.domain.dims@.len() <= u32::MAX,
            i <= sh.len(),
            forall|k: int, inp: InputState|
                0 <= k < i && input_valid(ref_spec, &inp) ==> #[trigger] extent(sh@[k], inp.dims)
                    > 0,
        decreases sh.len() - i,
    {
        if !check_extent_positive(&ref_spec.domain.dims, &sh[i]) {
            return false;
        }
        proof {
            assert forall|inp: InputState| input_valid(ref_spec, &inp) implies extent(
                sh@[i as int],
                inp.dims,
            ) > 0 by {
                assert forall|d: u32|
                    (d as int)
                        < ref_spec.domain.dims@.len() implies ref_spec.domain.dims@[d as int].min as int
                    <= #[trigger] (inp.dims)(d) <= ref_spec.domain.dims@[d as int].max as int && (
                inp.dims)(d) % (ref_spec.domain.dims@[d as int].multiple_of as int) == 0 by {
                    assert(dim_assignment_ok(ref_spec, &inp, d as int));
                };
            };
        }
        i += 1;
    }
    true
}

pub(crate) fn push_node(nodes: &mut Vec<Expr>, op: Expr) -> (res: Result<
    ValueId,
    UnsupportedReason,
>)
    requires
        graph_ordered(old(nodes)@),
        operands_before(op, old(nodes)@.len() as int),
    ensures
        res is Err ==> final(nodes)@ == old(nodes)@,
        res is Ok ==> {
            let v = res->Ok_0;
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() == old(nodes)@.len() + 1
            &&& v == (ValueId { node: old(nodes)@.len() as u32, output: 0 })
            &&& before(v, final(nodes)@.len() as int)
            &&& final(nodes)@[old(nodes)@.len() as int] == op
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
        },
{
    if nodes.len() as u64 >= u32::MAX as u64 {
        return Err(UnsupportedReason::ArithmeticOverflow);
    }
    let id = ValueId { node: nodes.len() as u32, output: 0 };
    nodes.push(op);
    Ok(id)
}

proof fn lemma_extent_nonneg(ref_spec: &OpSpec, inp: &InputState, e: Extent)
    requires
        well_formed(ref_spec),
        input_valid(ref_spec, inp),
        extent_well_formed(ref_spec.domain.dims@, e),
    ensures
        extent(e, inp.dims) >= 0,
    decreases e,
{
    match e {
        Extent::Const { .. } => {},
        Extent::Dim { dim_id } => {
            assert(dim_assignment_ok(ref_spec, inp, dim_id as int));
        },
        Extent::Div { dim_id, divisor } => {
            assert(dim_assignment_ok(ref_spec, inp, dim_id as int));
            let b = ref_spec.domain.dims@[dim_id as int];
            let x = (inp.dims)(dim_id);
            let dv = divisor as int;
            if b.multiple_of % divisor == 0 {
                lemma_mod_trans(x, b.multiple_of as int, dv);
            } else {
                assert(b.min == b.max && x == b.min as int);
            }
            assert(x % dv == 0);
            lemma_div_is_ordered(0, x, dv);
            assert(0int / dv == 0int) by (nonlinear_arith)
                requires
                    dv > 0,
            ;
        },
        Extent::Cdiv { dim_id, divisor } => {
            assert(dim_assignment_ok(ref_spec, inp, dim_id as int));
            let dv = divisor as int;
            lemma_div_is_ordered(0, (inp.dims)(dim_id) + dv - 1, dv);
            assert(0int / dv == 0int) by (nonlinear_arith)
                requires
                    dv > 0,
            ;
        },
        Extent::CeilDiv(a, divisor) => {
            lemma_extent_nonneg(ref_spec, inp, *a);
            let dv = divisor as int;
            lemma_div_is_ordered(0, extent(*a, inp.dims) + dv - 1, dv);
            assert(0int / dv == 0int) by (nonlinear_arith)
                requires
                    dv > 0,
            ;
        },
        Extent::Add(a, b) => {
            lemma_extent_nonneg(ref_spec, inp, *a);
            lemma_extent_nonneg(ref_spec, inp, *b);
        },
        Extent::Mul(a, b) => {
            lemma_extent_nonneg(ref_spec, inp, *a);
            lemma_extent_nonneg(ref_spec, inp, *b);
            assert(extent(*a, inp.dims) * extent(*b, inp.dims) >= 0) by (nonlinear_arith)
                requires
                    extent(*a, inp.dims) >= 0,
                    extent(*b, inp.dims) >= 0,
            ;
        },
    }
}

/// Emit an `Expr` evaluating identically to `extent(e, inp.dims)` for all `input_valid(ref_spec, inp)`.
fn emit_extent_expr(_ref_spec: &OpSpec, nodes: &mut Vec<Expr>, e: &Extent) -> (res: Result<
    ValueId,
    UnsupportedReason,
>)
    requires
        well_formed(_ref_spec),
        graph_ordered(old(nodes)@),
        extent_well_formed(_ref_spec.domain.dims@, *e),
    ensures
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                input_valid(_ref_spec, &inp) ==> eval_node(
                    _ref_spec,
                    final(nodes)@,
                    &inp,
                    coords,
                    locals,
                    &res->Ok_0,
                ) == Value::Int(extent(*e, inp.dims))
        },
    decreases e,
{
    match e {
        Extent::Const { val } => {
            if *val > i64::MAX as u64 {
                return Err(UnsupportedReason::ArithmeticOverflow);
            }
            push_node(nodes, Expr::IntLit { int_val: *val as i64 })
        },
        Extent::Dim { dim_id } => push_node(nodes, Expr::Dim { id: *dim_id }),
        Extent::Add(a, b) => {
            let va = emit_extent_expr(_ref_spec, nodes, a)?;
            let ghost mid_nodes = nodes@;
            let vb = emit_extent_expr(_ref_spec, nodes, b)?;
            let ghost pre_nodes = nodes@;
            let out = push_node(
                nodes,
                Expr::Binary { binary_op: BinaryOp::Add, lhs: va, rhs: vb },
            )?;
            proof {
                assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                    input_valid(_ref_spec, &inp) implies eval_node(
                    _ref_spec,
                    nodes@,
                    &inp,
                    coords,
                    locals,
                    &out,
                ) == Value::Int(extent(*e, inp.dims)) by {
                    lemma_eval_node_prefix(_ref_spec, mid_nodes, nodes@, &inp, coords, locals, va);
                    lemma_eval_node_prefix(_ref_spec, pre_nodes, nodes@, &inp, coords, locals, vb);
                    lemma_extent_nonneg(_ref_spec, &inp, **a);
                    lemma_extent_nonneg(_ref_spec, &inp, **b);
                };
            }
            Ok(out)
        },
        Extent::Mul(a, b) => {
            let va = emit_extent_expr(_ref_spec, nodes, a)?;
            let ghost mid_nodes = nodes@;
            let vb = emit_extent_expr(_ref_spec, nodes, b)?;
            let ghost pre_nodes = nodes@;
            let out = push_node(
                nodes,
                Expr::Binary { binary_op: BinaryOp::Mul, lhs: va, rhs: vb },
            )?;
            proof {
                assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                    input_valid(_ref_spec, &inp) implies eval_node(
                    _ref_spec,
                    nodes@,
                    &inp,
                    coords,
                    locals,
                    &out,
                ) == Value::Int(extent(*e, inp.dims)) by {
                    lemma_eval_node_prefix(_ref_spec, mid_nodes, nodes@, &inp, coords, locals, va);
                    lemma_eval_node_prefix(_ref_spec, pre_nodes, nodes@, &inp, coords, locals, vb);
                    lemma_extent_nonneg(_ref_spec, &inp, **a);
                    lemma_extent_nonneg(_ref_spec, &inp, **b);
                };
            }
            Ok(out)
        },
        _ => Err(UnsupportedReason::NonConstExtent),
    }
}

// ============================================================================
// Verified De Bruijn Lifting & Coordinate Substitution (Modular Per-Arm VCs)
// ============================================================================
spec fn shifted_equiv(
    ref_spec: &OpSpec,
    orig: Seq<Expr>,
    cur: Seq<Expr>,
    e: ValueId,
    out: ValueId,
    cutoff: u32,
    shift: u32,
) -> bool {
    forall|inp: InputState, coords: Seq<int>, inner: Seq<Value>, mid: Seq<Value>, outer: Seq<Value>|

        inner.len() == cutoff as int && mid.len() == shift as int ==> eval_node(
            ref_spec,
            cur,
            &inp,
            coords,
            inner + mid + outer,
            &out,
        ) == eval_node(ref_spec, orig, &inp, coords, inner + outer, &e)
}

fn shift_locals_local(
    ref_spec: &OpSpec,
    nodes: &mut Vec<Expr>,
    e: ValueId,
    depth: u32,
    cutoff: u32,
    shift: u32,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        graph_ordered(old(nodes)@),
        before(e, old(nodes)@.len() as int),
        old(nodes)@[e.node as int] == (Expr::Local { depth }),
    ensures
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& shifted_equiv(ref_spec, old(nodes)@, final(nodes)@, e, res->Ok_0, cutoff, shift)
        },
{
    let ghost orig = nodes@;
    if depth < cutoff {
        proof {
            assert forall|
                inp: InputState,
                coords: Seq<int>,
                inner: Seq<Value>,
                mid: Seq<Value>,
                outer: Seq<Value>,
            |
                inner.len() == cutoff as int && mid.len() == shift as int implies eval_node(
                ref_spec,
                nodes@,
                &inp,
                coords,
                inner + mid + outer,
                &e,
            ) == eval_node(ref_spec, orig, &inp, coords, inner + outer, &e) by {
                assert((inner + mid + outer)[depth as int] == (inner + outer)[depth as int]);
            };
        }
        return Ok(e);
    }
    if depth as u64 + shift as u64 > u32::MAX as u64 {
        return Err(UnsupportedReason::ArithmeticOverflow);
    }
    let out = push_node(nodes, Expr::Local { depth: depth + shift })?;
    proof {
        assert forall|
            inp: InputState,
            coords: Seq<int>,
            inner: Seq<Value>,
            mid: Seq<Value>,
            outer: Seq<Value>,
        |
            inner.len() == cutoff as int && mid.len() == shift as int implies eval_node(
            ref_spec,
            nodes@,
            &inp,
            coords,
            inner + mid + outer,
            &out,
        ) == eval_node(ref_spec, orig, &inp, coords, inner + outer, &e) by {
            let d = depth as int;
            let sh = shift as int;
            assert((inner + mid + outer).len() == inner.len() + sh + outer.len());
            assert((inner + outer).len() == inner.len() + outer.len());
            if d < (inner + outer).len() {
                assert((inner + mid + outer)[d + sh] == outer[d - inner.len()]);
                assert((inner + outer)[d] == outer[d - inner.len()]);
            }
        };
    }
    Ok(out)
}

fn shift_locals_unary(
    ref_spec: &OpSpec,
    nodes: &mut Vec<Expr>,
    e: ValueId,
    op: Expr,
    cutoff: u32,
    shift: u32,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        graph_ordered(old(nodes)@),
        before(e, old(nodes)@.len() as int),
        old(nodes)@[e.node as int] == op,
        operands_before(op, e.node as int),
        matches!(op, Expr::Read { .. } | Expr::Unary { .. }),
    ensures
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& shifted_equiv(ref_spec, old(nodes)@, final(nodes)@, e, res->Ok_0, cutoff, shift)
        },
    decreases e.node, 0nat,
{
    let ghost orig = nodes@;
    match op {
        Expr::Read { buf, index } => {
            let ni = shift_locals(ref_spec, nodes, index, cutoff, shift)?;
            let ghost pre = nodes@;
            let out = push_node(nodes, Expr::Read { buf, index: ni })?;
            proof {
                assert forall|
                    inp: InputState,
                    coords: Seq<int>,
                    inner: Seq<Value>,
                    mid: Seq<Value>,
                    outer: Seq<Value>,
                |
                    inner.len() == cutoff as int && mid.len() == shift as int implies eval_node(
                    ref_spec,
                    nodes@,
                    &inp,
                    coords,
                    inner + mid + outer,
                    &out,
                ) == eval_node(ref_spec, orig, &inp, coords, inner + outer, &e) by {
                    lemma_eval_node_prefix(
                        ref_spec,
                        pre,
                        nodes@,
                        &inp,
                        coords,
                        inner + mid + outer,
                        ni,
                    );
                };
            }
            Ok(out)
        },
        Expr::Unary { unary_op, arg } => {
            let na = shift_locals(ref_spec, nodes, arg, cutoff, shift)?;
            let ghost pre = nodes@;
            let out = push_node(nodes, Expr::Unary { unary_op, arg: na })?;
            proof {
                assert forall|
                    inp: InputState,
                    coords: Seq<int>,
                    inner: Seq<Value>,
                    mid: Seq<Value>,
                    outer: Seq<Value>,
                |
                    inner.len() == cutoff as int && mid.len() == shift as int implies eval_node(
                    ref_spec,
                    nodes@,
                    &inp,
                    coords,
                    inner + mid + outer,
                    &out,
                ) == eval_node(ref_spec, orig, &inp, coords, inner + outer, &e) by {
                    lemma_eval_node_prefix(
                        ref_spec,
                        pre,
                        nodes@,
                        &inp,
                        coords,
                        inner + mid + outer,
                        na,
                    );
                };
            }
            Ok(out)
        },
        _ => Err(UnsupportedReason::UnsupportedExpr),
    }
}

fn shift_locals_binary(
    ref_spec: &OpSpec,
    nodes: &mut Vec<Expr>,
    e: ValueId,
    binary_op: BinaryOp,
    lhs: ValueId,
    rhs: ValueId,
    cutoff: u32,
    shift: u32,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        graph_ordered(old(nodes)@),
        before(e, old(nodes)@.len() as int),
        old(nodes)@[e.node as int] == (Expr::Binary { binary_op, lhs, rhs }),
        before(lhs, e.node as int),
        before(rhs, e.node as int),
    ensures
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& shifted_equiv(ref_spec, old(nodes)@, final(nodes)@, e, res->Ok_0, cutoff, shift)
        },
    decreases e.node, 0nat,
{
    let ghost orig = nodes@;
    let nl = shift_locals(ref_spec, nodes, lhs, cutoff, shift)?;
    let ghost mid_n = nodes@;
    let nr = shift_locals(ref_spec, nodes, rhs, cutoff, shift)?;
    let ghost pre = nodes@;
    let out = push_node(nodes, Expr::Binary { binary_op, lhs: nl, rhs: nr })?;
    proof {
        assert forall|
            inp: InputState,
            coords: Seq<int>,
            inner: Seq<Value>,
            mid: Seq<Value>,
            outer: Seq<Value>,
        |
            inner.len() == cutoff as int && mid.len() == shift as int implies eval_node(
            ref_spec,
            nodes@,
            &inp,
            coords,
            inner + mid + outer,
            &out,
        ) == eval_node(ref_spec, orig, &inp, coords, inner + outer, &e) by {
            lemma_eval_node_prefix(ref_spec, mid_n, nodes@, &inp, coords, inner + mid + outer, nl);
            lemma_eval_node_prefix(ref_spec, pre, nodes@, &inp, coords, inner + mid + outer, nr);
            lemma_eval_node_prefix(ref_spec, orig, mid_n, &inp, coords, inner + outer, rhs);
        };
    }
    Ok(out)
}

/// Shift free `Local { depth }` variables (`depth >= cutoff`) by `+shift`.
fn shift_locals(
    ref_spec: &OpSpec,
    nodes: &mut Vec<Expr>,
    e: ValueId,
    cutoff: u32,
    shift: u32,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        graph_ordered(old(nodes)@),
        before(e, old(nodes)@.len() as int),
    ensures
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& shifted_equiv(ref_spec, old(nodes)@, final(nodes)@, e, res->Ok_0, cutoff, shift)
        },
    decreases e.node, 1nat,
{
    if shift == 0 {
        proof {
            assert forall|
                inp: InputState,
                coords: Seq<int>,
                inner: Seq<Value>,
                mid: Seq<Value>,
                outer: Seq<Value>,
            |
                inner.len() == cutoff as int && mid.len() == 0 implies eval_node(
                ref_spec,
                nodes@,
                &inp,
                coords,
                inner + mid + outer,
                &e,
            ) == eval_node(ref_spec, nodes@, &inp, coords, inner + outer, &e) by {
                assert(inner + mid + outer =~= inner + outer);
            };
        }
        return Ok(e);
    }
    let op = nodes[e.node as usize];
    assert(operands_before(op, e.node as int));
    match op {
        Expr::BoolLit { .. }
        | Expr::IntLit { .. }
        | Expr::RealLit { .. }
        | Expr::Dim { .. }
        | Expr::Scalar { .. }
        | Expr::Coord { .. }
        | Expr::Length { .. } => Ok(e),
        Expr::Local { depth } => shift_locals_local(ref_spec, nodes, e, depth, cutoff, shift),
        Expr::Read { .. } | Expr::Unary { .. } => shift_locals_unary(
            ref_spec,
            nodes,
            e,
            op,
            cutoff,
            shift,
        ),
        Expr::Binary { binary_op, lhs, rhs } => shift_locals_binary(
            ref_spec,
            nodes,
            e,
            binary_op,
            lhs,
            rhs,
            cutoff,
            shift,
        ),
        _ => Err(UnsupportedReason::UnsupportedExpr),
    }
}

spec fn subst_equiv(
    ref_spec: &OpSpec,
    orig: Seq<Expr>,
    cur: Seq<Expr>,
    e: ValueId,
    out: ValueId,
    coord_repls: Seq<ValueId>,
    extra_binders: u32,
) -> bool {
    forall|
        inp: InputState,
        outer_coords: Seq<int>,
        p: Seq<int>,
        locals_base: Seq<Value>,
        extra: Seq<Value>,
    |
        p.len() == coord_repls.len() && extra.len() == extra_binders as int && (forall|a: int|
            0 <= a < p.len() ==> eval_node(
                ref_spec,
                orig,
                &inp,
                outer_coords,
                locals_base,
                #[trigger] &coord_repls[a],
            ) == Value::Int(p[a])) ==> eval_node(
            ref_spec,
            cur,
            &inp,
            outer_coords,
            extra + locals_base,
            &out,
        ) == eval_node(ref_spec, orig, &inp, p, extra, &e)
}

proof fn lemma_subst_steps(
    ref_spec: &OpSpec,
    orig_nodes: Seq<Expr>,
    cur_nodes: Seq<Expr>,
    inp: &InputState,
    outer_coords: Seq<int>,
    p: Seq<int>,
    locals_base: Seq<Value>,
    extra: Seq<Value>,
    reduction: Option<ReduceKind>,
    orig_step: ValueId,
    new_step: ValueId,
    i: int,
    hi: int,
    acc: Value,
)
    requires
        forall|ex2: Seq<Value>|
            ex2.len() == extra.len() + (match reduction {
                Some(_) => 1int,
                None => 2int,
            }) ==> eval_node(
                ref_spec,
                cur_nodes,
                inp,
                outer_coords,
                #[trigger] (ex2 + locals_base),
                &new_step,
            ) == eval_node(ref_spec, orig_nodes, inp, p, ex2, &orig_step),
    ensures
        eval_steps(
            ref_spec,
            cur_nodes,
            inp,
            outer_coords,
            extra + locals_base,
            reduction,
            new_step,
            i,
            hi,
            acc,
        ) == eval_steps(ref_spec, orig_nodes, inp, p, extra, reduction, orig_step, i, hi, acc),
    decreases
            if hi > i {
                hi - i
            } else {
                0int
            },
{
    if i < hi {
        let ex2 = match reduction {
            Some(_) => seq![Value::Int(i)] + extra,
            None => seq![Value::Int(i), acc] + extra,
        };
        assert(ex2 + locals_base =~= match reduction {
            Some(_) => seq![Value::Int(i)] + (extra + locals_base),
            None => seq![Value::Int(i), acc] + (extra + locals_base),
        });
        let term = eval_node(ref_spec, orig_nodes, inp, p, ex2, &orig_step);
        if value_valid(term) {
            let next = match reduction {
                Some(kind) => combine_reduce(kind, acc, term),
                None => term,
            };
            if value_valid(next) {
                lemma_subst_steps(
                    ref_spec,
                    orig_nodes,
                    cur_nodes,
                    inp,
                    outer_coords,
                    p,
                    locals_base,
                    extra,
                    reduction,
                    orig_step,
                    new_step,
                    i + 1,
                    hi,
                    next,
                );
            }
        }
    }
}

fn subst_coords_coord(
    ref_spec: &OpSpec,
    nodes: &mut Vec<Expr>,
    e: ValueId,
    axis: u32,
    coord_repls: &Vec<ValueId>,
    extra_binders: u32,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        graph_ordered(old(nodes)@),
        before(e, old(nodes)@.len() as int),
        old(nodes)@[e.node as int] == (Expr::Coord { axis }),
        forall|a: int|
            0 <= a < coord_repls@.len() ==> before(
                #[trigger] coord_repls@[a],
                old(nodes)@.len() as int,
            ),
    ensures
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& subst_equiv(
                ref_spec,
                old(nodes)@,
                final(nodes)@,
                e,
                res->Ok_0,
                coord_repls@,
                extra_binders,
            )
        },
{
    let ghost orig = nodes@;
    let a = axis as usize;
    if a >= coord_repls.len() {
        return Err(UnsupportedReason::UnsupportedExpr);
    }
    let repl = coord_repls[a];
    let out = shift_locals(ref_spec, nodes, repl, 0, extra_binders)?;
    proof {
        assert forall|
            inp: InputState,
            outer_coords: Seq<int>,
            p: Seq<int>,
            locals_base: Seq<Value>,
            extra: Seq<Value>,
        |
            p.len() == coord_repls@.len() && extra.len() == extra_binders as int && (forall|k: int|
                0 <= k < p.len() ==> eval_node(
                    ref_spec,
                    orig,
                    &inp,
                    outer_coords,
                    locals_base,
                    #[trigger] &coord_repls@[k],
                ) == Value::Int(p[k])) implies eval_node(
            ref_spec,
            nodes@,
            &inp,
            outer_coords,
            extra + locals_base,
            &out,
        ) == eval_node(ref_spec, orig, &inp, p, extra, &e) by {
            let empty = Seq::<Value>::empty();
            assert(empty + extra + locals_base =~= extra + locals_base);
            assert(empty + locals_base =~= locals_base);
            assert(eval_node(
                ref_spec,
                orig,
                &inp,
                outer_coords,
                locals_base,
                &coord_repls@[a as int],
            ) == Value::Int(p[a as int]));
        };
    }
    Ok(out)
}

fn subst_coords_unary(
    ref_spec: &OpSpec,
    nodes: &mut Vec<Expr>,
    e: ValueId,
    op: Expr,
    coord_repls: &Vec<ValueId>,
    extra_binders: u32,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        graph_ordered(old(nodes)@),
        before(e, old(nodes)@.len() as int),
        old(nodes)@[e.node as int] == op,
        operands_before(op, e.node as int),
        matches!(
            op,
            Expr::Read { .. }
                | Expr::Unary { .. }
                | Expr::Cast { .. }
                | Expr::Quantize { .. }
                | Expr::Decode { .. }
        ),
        forall|a: int|
            0 <= a < coord_repls@.len() ==> before(
                #[trigger] coord_repls@[a],
                old(nodes)@.len() as int,
            ),
    ensures
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& subst_equiv(
                ref_spec,
                old(nodes)@,
                final(nodes)@,
                e,
                res->Ok_0,
                coord_repls@,
                extra_binders,
            )
        },
    decreases e.node, 0nat,
{
    let ghost orig = nodes@;
    let child = match op {
        Expr::Read { index, .. } => index,
        Expr::Unary { arg, .. } | Expr::Cast { arg, .. } | Expr::Quantize { arg, .. } => arg,
        Expr::Decode { bits, .. } => bits,
        _ => return Err(UnsupportedReason::UnsupportedExpr),
    };
    let nc = subst_coords(ref_spec, nodes, child, coord_repls, extra_binders)?;
    let ghost pre = nodes@;
    let new_op = match op {
        Expr::Read { buf, .. } => Expr::Read { buf, index: nc },
        Expr::Unary { unary_op, .. } => Expr::Unary { unary_op, arg: nc },
        Expr::Cast { to, .. } => Expr::Cast { to, arg: nc },
        Expr::Quantize { to, .. } => Expr::Quantize { to, arg: nc },
        Expr::Decode { from, .. } => Expr::Decode { from, bits: nc },
        _ => return Err(UnsupportedReason::UnsupportedExpr),
    };
    let out = push_node(nodes, new_op)?;
    proof {
        assert forall|
            inp: InputState,
            outer_coords: Seq<int>,
            p: Seq<int>,
            locals_base: Seq<Value>,
            extra: Seq<Value>,
        |
            p.len() == coord_repls@.len() && extra.len() == extra_binders as int && (forall|k: int|
                0 <= k < p.len() ==> eval_node(
                    ref_spec,
                    orig,
                    &inp,
                    outer_coords,
                    locals_base,
                    #[trigger] &coord_repls@[k],
                ) == Value::Int(p[k])) implies eval_node(
            ref_spec,
            nodes@,
            &inp,
            outer_coords,
            extra + locals_base,
            &out,
        ) == eval_node(ref_spec, orig, &inp, p, extra, &e) by {
            lemma_eval_node_prefix(
                ref_spec,
                pre,
                nodes@,
                &inp,
                outer_coords,
                extra + locals_base,
                nc,
            );
        };
    }
    Ok(out)
}

fn subst_coords_binary(
    ref_spec: &OpSpec,
    nodes: &mut Vec<Expr>,
    e: ValueId,
    binary_op: BinaryOp,
    lhs: ValueId,
    rhs: ValueId,
    coord_repls: &Vec<ValueId>,
    extra_binders: u32,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        graph_ordered(old(nodes)@),
        before(e, old(nodes)@.len() as int),
        old(nodes)@[e.node as int] == (Expr::Binary { binary_op, lhs, rhs }),
        before(lhs, e.node as int),
        before(rhs, e.node as int),
        forall|a: int|
            0 <= a < coord_repls@.len() ==> before(
                #[trigger] coord_repls@[a],
                old(nodes)@.len() as int,
            ),
    ensures
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& subst_equiv(
                ref_spec,
                old(nodes)@,
                final(nodes)@,
                e,
                res->Ok_0,
                coord_repls@,
                extra_binders,
            )
        },
    decreases e.node, 0nat,
{
    let ghost orig = nodes@;
    let nl = subst_coords(ref_spec, nodes, lhs, coord_repls, extra_binders)?;
    let ghost mid = nodes@;
    let nr = subst_coords(ref_spec, nodes, rhs, coord_repls, extra_binders)?;
    let ghost pre = nodes@;
    let out = push_node(nodes, Expr::Binary { binary_op, lhs: nl, rhs: nr })?;
    proof {
        assert forall|
            inp: InputState,
            outer_coords: Seq<int>,
            p: Seq<int>,
            locals_base: Seq<Value>,
            extra: Seq<Value>,
        |
            p.len() == coord_repls@.len() && extra.len() == extra_binders as int && (forall|k: int|
                0 <= k < p.len() ==> eval_node(
                    ref_spec,
                    orig,
                    &inp,
                    outer_coords,
                    locals_base,
                    #[trigger] &coord_repls@[k],
                ) == Value::Int(p[k])) implies eval_node(
            ref_spec,
            nodes@,
            &inp,
            outer_coords,
            extra + locals_base,
            &out,
        ) == eval_node(ref_spec, orig, &inp, p, extra, &e) by {
            assert forall|k: int| 0 <= k < p.len() implies eval_node(
                ref_spec,
                mid,
                &inp,
                outer_coords,
                locals_base,
                #[trigger] &coord_repls@[k],
            ) == Value::Int(p[k]) by {
                lemma_eval_node_prefix(
                    ref_spec,
                    orig,
                    mid,
                    &inp,
                    outer_coords,
                    locals_base,
                    coord_repls@[k],
                );
            };
            lemma_eval_node_prefix(
                ref_spec,
                mid,
                nodes@,
                &inp,
                outer_coords,
                extra + locals_base,
                nl,
            );
            lemma_eval_node_prefix(
                ref_spec,
                pre,
                nodes@,
                &inp,
                outer_coords,
                extra + locals_base,
                nr,
            );
            lemma_eval_node_prefix(ref_spec, orig, mid, &inp, p, extra, rhs);
        };
    }
    Ok(out)
}

fn subst_coords_if(
    ref_spec: &OpSpec,
    nodes: &mut Vec<Expr>,
    e: ValueId,
    cond: ValueId,
    then_expr: ValueId,
    else_expr: ValueId,
    coord_repls: &Vec<ValueId>,
    extra_binders: u32,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        graph_ordered(old(nodes)@),
        before(e, old(nodes)@.len() as int),
        old(nodes)@[e.node as int] == (Expr::If { cond, then_expr, else_expr }),
        before(cond, e.node as int),
        before(then_expr, e.node as int),
        before(else_expr, e.node as int),
        forall|a: int|
            0 <= a < coord_repls@.len() ==> before(
                #[trigger] coord_repls@[a],
                old(nodes)@.len() as int,
            ),
    ensures
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& subst_equiv(
                ref_spec,
                old(nodes)@,
                final(nodes)@,
                e,
                res->Ok_0,
                coord_repls@,
                extra_binders,
            )
        },
    decreases e.node, 0nat,
{
    let ghost orig = nodes@;
    let nc = subst_coords(ref_spec, nodes, cond, coord_repls, extra_binders)?;
    let ghost n1 = nodes@;
    let nt = subst_coords(ref_spec, nodes, then_expr, coord_repls, extra_binders)?;
    let ghost n2 = nodes@;
    let ne = subst_coords(ref_spec, nodes, else_expr, coord_repls, extra_binders)?;
    let ghost pre = nodes@;
    let out = push_node(nodes, Expr::If { cond: nc, then_expr: nt, else_expr: ne })?;
    proof {
        assert forall|
            inp: InputState,
            outer_coords: Seq<int>,
            p: Seq<int>,
            locals_base: Seq<Value>,
            extra: Seq<Value>,
        |
            p.len() == coord_repls@.len() && extra.len() == extra_binders as int && (forall|k: int|
                0 <= k < p.len() ==> eval_node(
                    ref_spec,
                    orig,
                    &inp,
                    outer_coords,
                    locals_base,
                    #[trigger] &coord_repls@[k],
                ) == Value::Int(p[k])) implies eval_node(
            ref_spec,
            nodes@,
            &inp,
            outer_coords,
            extra + locals_base,
            &out,
        ) == eval_node(ref_spec, orig, &inp, p, extra, &e) by {
            assert forall|k: int| 0 <= k < p.len() implies eval_node(
                ref_spec,
                n1,
                &inp,
                outer_coords,
                locals_base,
                #[trigger] &coord_repls@[k],
            ) == Value::Int(p[k]) && eval_node(
                ref_spec,
                n2,
                &inp,
                outer_coords,
                locals_base,
                &coord_repls@[k],
            ) == Value::Int(p[k]) by {
                lemma_eval_node_prefix(
                    ref_spec,
                    orig,
                    n1,
                    &inp,
                    outer_coords,
                    locals_base,
                    coord_repls@[k],
                );
                lemma_eval_node_prefix(
                    ref_spec,
                    orig,
                    n2,
                    &inp,
                    outer_coords,
                    locals_base,
                    coord_repls@[k],
                );
            };
            lemma_eval_node_prefix(
                ref_spec,
                n1,
                nodes@,
                &inp,
                outer_coords,
                extra + locals_base,
                nc,
            );
            lemma_eval_node_prefix(
                ref_spec,
                n2,
                nodes@,
                &inp,
                outer_coords,
                extra + locals_base,
                nt,
            );
            lemma_eval_node_prefix(
                ref_spec,
                pre,
                nodes@,
                &inp,
                outer_coords,
                extra + locals_base,
                ne,
            );
            lemma_eval_node_prefix(ref_spec, orig, n1, &inp, p, extra, then_expr);
            lemma_eval_node_prefix(ref_spec, orig, n2, &inp, p, extra, else_expr);
        };
    }
    Ok(out)
}

proof fn lemma_subst_coords_reduce_pointwise(
    ref_spec: &OpSpec,
    orig: Seq<Expr>,
    n1: Seq<Expr>,
    n2: Seq<Expr>,
    pre: Seq<Expr>,
    cur: Seq<Expr>,
    coord_repls: Seq<ValueId>,
    extra_binders: u32,
    inp: &InputState,
    outer_coords: Seq<int>,
    p: Seq<int>,
    locals_base: Seq<Value>,
    extra: Seq<Value>,
    e: ValueId,
    kind: ReduceKind,
    lo: ValueId,
    hi: ValueId,
    body: ValueId,
    nlo: ValueId,
    nhi: ValueId,
    nbody: ValueId,
    out: ValueId,
)
    requires
        graph_ordered(orig),
        graph_ordered(n1),
        graph_ordered(n2),
        graph_ordered(pre),
        graph_ordered(cur),
        orig.len() <= n1.len() <= n2.len() <= pre.len() <= cur.len(),
        forall|i: int| 0 <= i < orig.len() ==> #[trigger] n1[i] == orig[i],
        forall|i: int| 0 <= i < orig.len() ==> #[trigger] n2[i] == orig[i],
        forall|i: int| 0 <= i < n1.len() ==> #[trigger] cur[i] == n1[i],
        forall|i: int| 0 <= i < n2.len() ==> #[trigger] cur[i] == n2[i],
        forall|i: int| 0 <= i < pre.len() ==> #[trigger] cur[i] == pre[i],
        before(e, orig.len() as int),
        orig[e.node as int] == (Expr::Reduce { kind, lo, hi, body }),
        before(lo, e.node as int),
        before(hi, e.node as int),
        before(body, e.node as int),
        before(nlo, n1.len() as int),
        before(nhi, n2.len() as int),
        before(nbody, pre.len() as int),
        before(out, cur.len() as int),
        cur[out.node as int] == (Expr::Reduce { kind, lo: nlo, hi: nhi, body: nbody }),
        p.len() == coord_repls.len(),
        extra.len() == extra_binders as int,
        forall|k: int|
            0 <= k < coord_repls.len() ==> before(#[trigger] coord_repls[k], orig.len() as int),
        forall|k: int|
            0 <= k < p.len() ==> eval_node(
                ref_spec,
                orig,
                inp,
                outer_coords,
                locals_base,
                #[trigger] &coord_repls[k],
            ) == Value::Int(p[k]),
        eval_node(ref_spec, n1, inp, outer_coords, extra + locals_base, &nlo) == eval_node(
            ref_spec,
            orig,
            inp,
            p,
            extra,
            &lo,
        ),
        eval_node(ref_spec, n2, inp, outer_coords, extra + locals_base, &nhi) == eval_node(
            ref_spec,
            n1,
            inp,
            p,
            extra,
            &hi,
        ),
        forall|ex2: Seq<Value>|
            ex2.len() == extra.len() + 1 ==> eval_node(
                ref_spec,
                pre,
                inp,
                outer_coords,
                #[trigger] (ex2 + locals_base),
                &nbody,
            ) == eval_node(ref_spec, n2, inp, p, ex2, &body),
    ensures
        eval_node(ref_spec, cur, inp, outer_coords, extra + locals_base, &out) == eval_node(
            ref_spec,
            orig,
            inp,
            p,
            extra,
            &e,
        ),
{
    lemma_eval_node_prefix(ref_spec, n1, cur, inp, outer_coords, extra + locals_base, nlo);
    lemma_eval_node_prefix(ref_spec, n2, cur, inp, outer_coords, extra + locals_base, nhi);
    lemma_eval_node_prefix(ref_spec, orig, n1, inp, p, extra, hi);
    assert forall|ex2: Seq<Value>| ex2.len() == extra.len() + 1 implies eval_node(
        ref_spec,
        cur,
        inp,
        outer_coords,
        #[trigger] (ex2 + locals_base),
        &nbody,
    ) == eval_node(ref_spec, orig, inp, p, ex2, &body) by {
        lemma_eval_node_prefix(ref_spec, pre, cur, inp, outer_coords, ex2 + locals_base, nbody);
        lemma_eval_node_prefix(ref_spec, orig, n2, inp, p, ex2, body);
    };
    match (
        eval_node(ref_spec, orig, inp, p, extra, &lo),
        eval_node(ref_spec, orig, inp, p, extra, &hi),
    ) {
        (Value::Int(l), Value::Int(h)) if l < h => {
            let ex_first = seq![Value::Int(l)] + extra;
            assert(ex_first + locals_base =~= seq![Value::Int(l)] + (extra + locals_base));
            let first = eval_node(ref_spec, orig, inp, p, ex_first, &body);
            if value_valid(first) && l + 1 < h {
                lemma_subst_steps(
                    ref_spec,
                    orig,
                    cur,
                    inp,
                    outer_coords,
                    p,
                    locals_base,
                    extra,
                    Some(kind),
                    body,
                    nbody,
                    l + 1,
                    h,
                    first,
                );
            }
        },
        _ => {},
    }
}

fn subst_coords_reduce(
    ref_spec: &OpSpec,
    nodes: &mut Vec<Expr>,
    e: ValueId,
    kind: ReduceKind,
    lo: ValueId,
    hi: ValueId,
    body: ValueId,
    coord_repls: &Vec<ValueId>,
    extra_binders: u32,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        graph_ordered(old(nodes)@),
        before(e, old(nodes)@.len() as int),
        old(nodes)@[e.node as int] == (Expr::Reduce { kind, lo, hi, body }),
        before(lo, e.node as int),
        before(hi, e.node as int),
        before(body, e.node as int),
        forall|a: int|
            0 <= a < coord_repls@.len() ==> before(
                #[trigger] coord_repls@[a],
                old(nodes)@.len() as int,
            ),
    ensures
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& subst_equiv(
                ref_spec,
                old(nodes)@,
                final(nodes)@,
                e,
                res->Ok_0,
                coord_repls@,
                extra_binders,
            )
        },
    decreases e.node, 0nat,
{
    if extra_binders == u32::MAX {
        return Err(UnsupportedReason::ArithmeticOverflow);
    }
    let ghost orig = nodes@;
    let nlo = subst_coords(ref_spec, nodes, lo, coord_repls, extra_binders)?;
    let ghost n1 = nodes@;
    let nhi = subst_coords(ref_spec, nodes, hi, coord_repls, extra_binders)?;
    let ghost n2 = nodes@;
    let nbody = subst_coords(ref_spec, nodes, body, coord_repls, extra_binders + 1)?;
    let ghost pre = nodes@;
    let out = push_node(nodes, Expr::Reduce { kind, lo: nlo, hi: nhi, body: nbody })?;
    proof {
        assert forall|
            inp: InputState,
            outer_coords: Seq<int>,
            p: Seq<int>,
            locals_base: Seq<Value>,
            extra: Seq<Value>,
        |
            p.len() == coord_repls@.len() && extra.len() == extra_binders as int && (forall|k: int|
                0 <= k < p.len() ==> eval_node(
                    ref_spec,
                    orig,
                    &inp,
                    outer_coords,
                    locals_base,
                    #[trigger] &coord_repls@[k],
                ) == Value::Int(p[k])) implies eval_node(
            ref_spec,
            nodes@,
            &inp,
            outer_coords,
            extra + locals_base,
            &out,
        ) == eval_node(ref_spec, orig, &inp, p, extra, &e) by {
            assert forall|k: int| 0 <= k < p.len() implies eval_node(
                ref_spec,
                n1,
                &inp,
                outer_coords,
                locals_base,
                #[trigger] &coord_repls@[k],
            ) == Value::Int(p[k]) && eval_node(
                ref_spec,
                n2,
                &inp,
                outer_coords,
                locals_base,
                &coord_repls@[k],
            ) == Value::Int(p[k]) by {
                lemma_eval_node_prefix(
                    ref_spec,
                    orig,
                    n1,
                    &inp,
                    outer_coords,
                    locals_base,
                    coord_repls@[k],
                );
                lemma_eval_node_prefix(
                    ref_spec,
                    orig,
                    n2,
                    &inp,
                    outer_coords,
                    locals_base,
                    coord_repls@[k],
                );
            };
            assert(eval_node(ref_spec, n1, &inp, outer_coords, extra + locals_base, &nlo)
                == eval_node(ref_spec, orig, &inp, p, extra, &lo));
            assert(eval_node(ref_spec, n2, &inp, outer_coords, extra + locals_base, &nhi)
                == eval_node(ref_spec, n1, &inp, p, extra, &hi));
            assert forall|ex2: Seq<Value>| ex2.len() == extra.len() + 1 implies eval_node(
                ref_spec,
                pre,
                &inp,
                outer_coords,
                #[trigger] (ex2 + locals_base),
                &nbody,
            ) == eval_node(ref_spec, n2, &inp, p, ex2, &body) by {};
            lemma_subst_coords_reduce_pointwise(
                ref_spec,
                orig,
                n1,
                n2,
                pre,
                nodes@,
                coord_repls@,
                extra_binders,
                &inp,
                outer_coords,
                p,
                locals_base,
                extra,
                e,
                kind,
                lo,
                hi,
                body,
                nlo,
                nhi,
                nbody,
                out,
            );
        };
    }
    Ok(out)
}

fn subst_coords_let(
    ref_spec: &OpSpec,
    nodes: &mut Vec<Expr>,
    e: ValueId,
    value: ValueId,
    body: ValueId,
    coord_repls: &Vec<ValueId>,
    extra_binders: u32,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        graph_ordered(old(nodes)@),
        before(e, old(nodes)@.len() as int),
        old(nodes)@[e.node as int] == (Expr::Let { value, body }),
        before(value, e.node as int),
        before(body, e.node as int),
        forall|a: int|
            0 <= a < coord_repls@.len() ==> before(
                #[trigger] coord_repls@[a],
                old(nodes)@.len() as int,
            ),
    ensures
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& subst_equiv(
                ref_spec,
                old(nodes)@,
                final(nodes)@,
                e,
                res->Ok_0,
                coord_repls@,
                extra_binders,
            )
        },
    decreases e.node, 0nat,
{
    if extra_binders == u32::MAX {
        return Err(UnsupportedReason::ArithmeticOverflow);
    }
    let ghost orig = nodes@;
    let nv = subst_coords(ref_spec, nodes, value, coord_repls, extra_binders)?;
    let ghost n1 = nodes@;
    let nb = subst_coords(ref_spec, nodes, body, coord_repls, extra_binders + 1)?;
    let ghost pre = nodes@;
    let out = push_node(nodes, Expr::Let { value: nv, body: nb })?;
    proof {
        assert forall|
            inp: InputState,
            outer_coords: Seq<int>,
            p: Seq<int>,
            locals_base: Seq<Value>,
            extra: Seq<Value>,
        |
            p.len() == coord_repls@.len() && extra.len() == extra_binders as int && (forall|k: int|
                0 <= k < p.len() ==> eval_node(
                    ref_spec,
                    orig,
                    &inp,
                    outer_coords,
                    locals_base,
                    #[trigger] &coord_repls@[k],
                ) == Value::Int(p[k])) implies eval_node(
            ref_spec,
            nodes@,
            &inp,
            outer_coords,
            extra + locals_base,
            &out,
        ) == eval_node(ref_spec, orig, &inp, p, extra, &e) by {
            assert forall|k: int| 0 <= k < p.len() implies eval_node(
                ref_spec,
                n1,
                &inp,
                outer_coords,
                locals_base,
                #[trigger] &coord_repls@[k],
            ) == Value::Int(p[k]) by {
                lemma_eval_node_prefix(
                    ref_spec,
                    orig,
                    n1,
                    &inp,
                    outer_coords,
                    locals_base,
                    coord_repls@[k],
                );
            };
            lemma_eval_node_prefix(
                ref_spec,
                n1,
                nodes@,
                &inp,
                outer_coords,
                extra + locals_base,
                nv,
            );
            let v = eval_node(ref_spec, orig, &inp, p, extra, &value);
            if value_valid(v) {
                let ex2 = seq![v] + extra;
                assert(ex2 + locals_base =~= seq![v] + (extra + locals_base));
                lemma_eval_node_prefix(
                    ref_spec,
                    pre,
                    nodes@,
                    &inp,
                    outer_coords,
                    ex2 + locals_base,
                    nb,
                );
                lemma_eval_node_prefix(ref_spec, orig, n1, &inp, p, ex2, body);
            }
        };
    }
    Ok(out)
}

/// Clone a closed reference-level expression `e` inside `nodes`, substituting every
/// `Coord { axis }` with `coord_repls[axis]` (shifted under `extra_binders` local binders).
fn subst_coords(
    ref_spec: &OpSpec,
    nodes: &mut Vec<Expr>,
    e: ValueId,
    coord_repls: &Vec<ValueId>,
    extra_binders: u32,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        graph_ordered(old(nodes)@),
        before(e, old(nodes)@.len() as int),
        forall|a: int|
            0 <= a < coord_repls@.len() ==> before(
                #[trigger] coord_repls@[a],
                old(nodes)@.len() as int,
            ),
    ensures
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& subst_equiv(
                ref_spec,
                old(nodes)@,
                final(nodes)@,
                e,
                res->Ok_0,
                coord_repls@,
                extra_binders,
            )
        },
    decreases e.node, 1nat,
{
    let op = nodes[e.node as usize];
    assert(operands_before(op, e.node as int));
    match op {
        Expr::BoolLit { .. }
        | Expr::IntLit { .. }
        | Expr::RealLit { .. }
        | Expr::Dim { .. }
        | Expr::Scalar { .. }
        | Expr::Length { .. } => Ok(e),
        Expr::Coord { axis } => subst_coords_coord(
            ref_spec,
            nodes,
            e,
            axis,
            coord_repls,
            extra_binders,
        ),
        Expr::Local { depth } => {
            if depth >= extra_binders {
                return Err(UnsupportedReason::UnsupportedExpr);
            }
            proof {
                assert forall|
                    inp: InputState,
                    outer_coords: Seq<int>,
                    p: Seq<int>,
                    locals_base: Seq<Value>,
                    extra: Seq<Value>,
                |
                    #![trigger eval_node(ref_spec, nodes@, &inp, outer_coords, extra + locals_base, &e), eval_node(ref_spec, nodes@, &inp, p, extra, &e)]
                    p.len() == coord_repls@.len() && extra.len() == extra_binders as int && (forall|
                        k: int,
                    |
                        0 <= k < p.len() ==> eval_node(
                            ref_spec,
                            nodes@,
                            &inp,
                            outer_coords,
                            locals_base,
                            #[trigger] &coord_repls@[k],
                        ) == Value::Int(p[k])) implies eval_node(
                    ref_spec,
                    nodes@,
                    &inp,
                    outer_coords,
                    extra + locals_base,
                    &e,
                ) == eval_node(ref_spec, nodes@, &inp, p, extra, &e) by {
                    assert((extra + locals_base)[depth as int] == extra[depth as int]);
                };
            }
            Ok(e)
        },
        Expr::Read { .. }
        | Expr::Unary { .. }
        | Expr::Cast { .. }
        | Expr::Quantize { .. }
        | Expr::Decode { .. } => subst_coords_unary(
            ref_spec,
            nodes,
            e,
            op,
            coord_repls,
            extra_binders,
        ),
        Expr::Binary { binary_op, lhs, rhs } => subst_coords_binary(
            ref_spec,
            nodes,
            e,
            binary_op,
            lhs,
            rhs,
            coord_repls,
            extra_binders,
        ),
        Expr::If { cond, then_expr, else_expr } => subst_coords_if(
            ref_spec,
            nodes,
            e,
            cond,
            then_expr,
            else_expr,
            coord_repls,
            extra_binders,
        ),
        Expr::Reduce { kind, lo, hi, body } => subst_coords_reduce(
            ref_spec,
            nodes,
            e,
            kind,
            lo,
            hi,
            body,
            coord_repls,
            extra_binders,
        ),
        Expr::Let { value, body } => subst_coords_let(
            ref_spec,
            nodes,
            e,
            value,
            body,
            coord_repls,
            extra_binders,
        ),
        _ => Err(UnsupportedReason::UnsupportedExpr),
    }
}

// ============================================================================
// Integer Index Bounds & 1D/2D Coordinate Decoding for Inlined Reads
// ============================================================================
enum IntDomain {
    Unknown,
    BelowExtent(Extent),
}

spec fn int_domain_holds(ref_spec: &OpSpec, inp: &InputState, d: IntDomain, v: Value) -> bool {
    match d {
        IntDomain::Unknown => true,
        IntDomain::BelowExtent(ext) => match v {
            Value::Int(i) => 0 <= i < extent(ext, inp.dims),
            _ => false,
        },
    }
}

spec fn local_domains_hold(
    ref_spec: &OpSpec,
    inp: &InputState,
    doms: Seq<IntDomain>,
    locals: Seq<Value>,
) -> bool {
    &&& locals.len() == doms.len()
    &&& forall|d: int|
        0 <= d < doms.len() ==> int_domain_holds(
            ref_spec,
            inp,
            #[trigger] doms[doms.len() - 1 - d],
            locals[d],
        )
}

fn expr_matches_extent(ref_spec: &OpSpec, nodes: &Vec<Expr>, e: ValueId, target: &Extent) -> (ok:
    bool)
    requires
        well_formed(ref_spec),
        graph_ordered(nodes@),
        before(e, nodes@.len() as int),
    ensures
        ok ==> forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
            input_valid(ref_spec, &inp) ==> eval_node(ref_spec, nodes@, &inp, coords, locals, &e)
                == Value::Int(extent(*target, inp.dims)),
{
    match nodes[e.node as usize] {
        Expr::IntLit { int_val } => match target {
            Extent::Const { val } => int_val >= 0 && (int_val as u64) == *val,
            _ => false,
        },
        Expr::Dim { id } => match target {
            Extent::Dim { dim_id } => id == *dim_id && (id as usize) < ref_spec.domain.dims.len(),
            _ => false,
        },
        Expr::Length { buf, axis } => {
            let b = buf as usize;
            let a = axis as usize;
            if b < ref_spec.domain.buffers.len() && a < ref_spec.domain.buffers[b].shape.len() {
                if check_extent_eq(&ref_spec.domain.buffers[b].shape[a], target) {
                    proof {
                        assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                            input_valid(ref_spec, &inp) implies eval_node(
                            ref_spec,
                            nodes@,
                            &inp,
                            coords,
                            locals,
                            &e,
                        ) == Value::Int(extent(*target, inp.dims)) by {
                            lemma_extent_eq(
                                ref_spec.domain.buffers@[b as int].shape@[a as int],
                                *target,
                                inp.dims,
                            );
                        };
                    }
                    true
                } else {
                    false
                }
            } else {
                false
            }
        },
        _ => false,
    }
}

fn expr_in_extent(
    ref_spec: &OpSpec,
    nodes: &Vec<Expr>,
    out_shape: &Vec<Extent>,
    local_doms: &Vec<IntDomain>,
    e: ValueId,
    bound: &Extent,
) -> (ok: bool)
    requires
        well_formed(ref_spec),
        ref_spec.domain.dims@.len() <= u32::MAX,
        graph_ordered(nodes@),
        before(e, nodes@.len() as int),
    ensures
        ok ==> forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
            input_valid(ref_spec, &inp) && inside(shape(out_shape@, inp.dims), coords)
                && local_domains_hold(ref_spec, &inp, local_doms@, locals) ==> match eval_node(
                ref_spec,
                nodes@,
                &inp,
                coords,
                locals,
                &e,
            ) {
                Value::Int(i) => 0 <= i < extent(*bound, inp.dims),
                _ => false,
            },
{
    match nodes[e.node as usize] {
        Expr::IntLit { int_val } => {
            if int_val < 0 {
                return false;
            }
            match bound {
                Extent::Const { val } => (int_val as u64) < *val,
                _ => {
                    if int_val == 0 && check_extent_positive(&ref_spec.domain.dims, bound) {
                        proof {
                            assert forall|inp: InputState|
                                input_valid(ref_spec, &inp) implies extent(*bound, inp.dims)
                                > 0 by {
                                assert forall|d: u32|
                                    (d as int)
                                        < ref_spec.domain.dims@.len() implies ref_spec.domain.dims@[d as int].min as int
                                    <= #[trigger] (inp.dims)(d)
                                    <= ref_spec.domain.dims@[d as int].max as int && (inp.dims)(d)
                                    % (ref_spec.domain.dims@[d as int].multiple_of as int) == 0 by {
                                    assert(dim_assignment_ok(ref_spec, &inp, d as int));
                                };
                            };
                        }
                        true
                    } else {
                        false
                    }
                },
            }
        },
        Expr::Coord { axis } => {
            let a = axis as usize;
            if a < out_shape.len() && check_extent_eq(&out_shape[a], bound) {
                proof {
                    assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                        input_valid(ref_spec, &inp) && inside(shape(out_shape@, inp.dims), coords)
                            && local_domains_hold(
                            ref_spec,
                            &inp,
                            local_doms@,
                            locals,
                        ) implies match eval_node(ref_spec, nodes@, &inp, coords, locals, &e) {
                        Value::Int(i) => 0 <= i < extent(*bound, inp.dims),
                        _ => false,
                    } by {
                        lemma_extent_eq(out_shape@[a as int], *bound, inp.dims);
                    };
                }
                true
            } else {
                false
            }
        },
        Expr::Local { depth } => {
            let d = depth as usize;
            if d < local_doms.len() {
                match &local_doms[local_doms.len() - 1 - d] {
                    IntDomain::BelowExtent(ext) => {
                        if check_extent_eq(ext, bound) {
                            proof {
                                assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|

                                    input_valid(ref_spec, &inp) && inside(
                                        shape(out_shape@, inp.dims),
                                        coords,
                                    ) && local_domains_hold(
                                        ref_spec,
                                        &inp,
                                        local_doms@,
                                        locals,
                                    ) implies match eval_node(
                                    ref_spec,
                                    nodes@,
                                    &inp,
                                    coords,
                                    locals,
                                    &e,
                                ) {
                                    Value::Int(i) => 0 <= i < extent(*bound, inp.dims),
                                    _ => false,
                                } by {
                                    lemma_extent_eq(*ext, *bound, inp.dims);
                                    assert(int_domain_holds(
                                        ref_spec,
                                        &inp,
                                        local_doms@[local_doms@.len() - 1 - (d as int)],
                                        locals[d as int],
                                    ));
                                };
                            }
                            true
                        } else {
                            false
                        }
                    },
                    IntDomain::Unknown => false,
                }
            } else {
                false
            }
        },
        _ => false,
    }
}

fn try_decode_mul_order(
    ref_spec: &OpSpec,
    nodes: &Vec<Expr>,
    out_shape: &Vec<Extent>,
    local_doms: &Vec<IntDomain>,
    slot_sh: &Vec<Extent>,
    idx_e: ValueId,
    mul_side: ValueId,
    e0: ValueId,
    len1: ValueId,
    e1_cand: ValueId,
    mul_commuted: bool,
    add_commuted: bool,
) -> (ok: bool)
    requires
        well_formed(ref_spec),
        ref_spec.domain.dims@.len() <= u32::MAX,
        graph_ordered(nodes@),
        before(idx_e, nodes@.len() as int),
        before(mul_side, idx_e.node as int),
        before(e1_cand, idx_e.node as int),
        before(e0, mul_side.node as int),
        before(len1, mul_side.node as int),
        slot_sh@.len() == 2,
        nodes@[mul_side.node as int] == if !mul_commuted {
            Expr::Binary { binary_op: BinaryOp::Mul, lhs: e0, rhs: len1 }
        } else {
            Expr::Binary { binary_op: BinaryOp::Mul, lhs: len1, rhs: e0 }
        },
        nodes@[idx_e.node as int] == if !add_commuted {
            Expr::Binary { binary_op: BinaryOp::Add, lhs: mul_side, rhs: e1_cand }
        } else {
            Expr::Binary { binary_op: BinaryOp::Add, lhs: e1_cand, rhs: mul_side }
        },
    ensures
        ok ==> forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
            input_valid(ref_spec, &inp) && inside(shape(out_shape@, inp.dims), coords)
                && local_domains_hold(ref_spec, &inp, local_doms@, locals) ==> {
                let sh = shape(slot_sh@, inp.dims);
                match (
                    eval_node(ref_spec, nodes@, &inp, coords, locals, &e0),
                    eval_node(ref_spec, nodes@, &inp, coords, locals, &e1_cand),
                ) {
                    (Value::Int(i0), Value::Int(i1)) => 0 <= i0 < sh[0] && 0 <= i1 < sh[1]
                        && eval_node(ref_spec, nodes@, &inp, coords, locals, &idx_e) == Value::Int(
                        i0 * sh[1] + i1,
                    ),
                    _ => false,
                }
            },
{
    if !expr_matches_extent(ref_spec, nodes, len1, &slot_sh[1]) {
        return false;
    }
    if !expr_in_extent(ref_spec, nodes, out_shape, local_doms, e0, &slot_sh[0]) {
        return false;
    }
    if !expr_in_extent(ref_spec, nodes, out_shape, local_doms, e1_cand, &slot_sh[1]) {
        return false;
    }
    proof {
        assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
            input_valid(ref_spec, &inp) && inside(shape(out_shape@, inp.dims), coords)
                && local_domains_hold(ref_spec, &inp, local_doms@, locals) implies {
            let sh = shape(slot_sh@, inp.dims);
            match (
                eval_node(ref_spec, nodes@, &inp, coords, locals, &e0),
                eval_node(ref_spec, nodes@, &inp, coords, locals, &e1_cand),
            ) {
                (Value::Int(i0), Value::Int(i1)) => 0 <= i0 < sh[0] && 0 <= i1 < sh[1] && eval_node(
                    ref_spec,
                    nodes@,
                    &inp,
                    coords,
                    locals,
                    &idx_e,
                ) == Value::Int(i0 * sh[1] + i1),
                _ => false,
            }
        } by {
            let sh = shape(slot_sh@, inp.dims);
            let vl = eval_node(ref_spec, nodes@, &inp, coords, locals, &len1);
            let v0 = eval_node(ref_spec, nodes@, &inp, coords, locals, &e0);
            let v1 = eval_node(ref_spec, nodes@, &inp, coords, locals, &e1_cand);
            assert(vl == Value::Int(sh[1]));
            if let (Value::Int(i0), Value::Int(i1)) = (v0, v1) {
                if mul_commuted {
                    lemma_mul_is_commutative(sh[1], i0);
                }
                assert(eval_node(ref_spec, nodes@, &inp, coords, locals, &mul_side) == Value::Int(
                    i0 * sh[1],
                ));
            }
        };
    }
    true
}

fn try_decode_add_mul(
    ref_spec: &OpSpec,
    nodes: &Vec<Expr>,
    out_shape: &Vec<Extent>,
    local_doms: &Vec<IntDomain>,
    slot_sh: &Vec<Extent>,
    idx_e: ValueId,
    mul_side: ValueId,
    e1_cand: ValueId,
    add_commuted: bool,
) -> (res: Option<(ValueId, ValueId)>)
    requires
        well_formed(ref_spec),
        ref_spec.domain.dims@.len() <= u32::MAX,
        graph_ordered(nodes@),
        before(idx_e, nodes@.len() as int),
        before(mul_side, idx_e.node as int),
        before(e1_cand, idx_e.node as int),
        slot_sh@.len() == 2,
        nodes@[idx_e.node as int] == if !add_commuted {
            Expr::Binary { binary_op: BinaryOp::Add, lhs: mul_side, rhs: e1_cand }
        } else {
            Expr::Binary { binary_op: BinaryOp::Add, lhs: e1_cand, rhs: mul_side }
        },
    ensures
        res is Some ==> {
            let (e0, e1) = res->Some_0;
            &&& before(e0, nodes@.len() as int)
            &&& before(e1, nodes@.len() as int)
            &&& forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                input_valid(ref_spec, &inp) && inside(shape(out_shape@, inp.dims), coords)
                    && local_domains_hold(ref_spec, &inp, local_doms@, locals) ==> {
                    let sh = shape(slot_sh@, inp.dims);
                    match (
                        eval_node(ref_spec, nodes@, &inp, coords, locals, &e0),
                        eval_node(ref_spec, nodes@, &inp, coords, locals, &e1),
                    ) {
                        (Value::Int(i0), Value::Int(i1)) => 0 <= i0 < sh[0] && 0 <= i1 < sh[1]
                            && eval_node(ref_spec, nodes@, &inp, coords, locals, &idx_e)
                            == Value::Int(i0 * sh[1] + i1),
                        _ => false,
                    }
                }
        },
{
    let op = nodes[mul_side.node as usize];
    assert(operands_before(op, mul_side.node as int));
    if let Expr::Binary { binary_op: BinaryOp::Mul, lhs: m0, rhs: m1 } = op {
        if try_decode_mul_order(
            ref_spec,
            nodes,
            out_shape,
            local_doms,
            slot_sh,
            idx_e,
            mul_side,
            m0,
            m1,
            e1_cand,
            false,
            add_commuted,
        ) {
            return Some((m0, e1_cand));
        }
        if try_decode_mul_order(
            ref_spec,
            nodes,
            out_shape,
            local_doms,
            slot_sh,
            idx_e,
            mul_side,
            m1,
            m0,
            e1_cand,
            true,
            add_commuted,
        ) {
            return Some((m1, e1_cand));
        }
    }
    None
}

#[verifier::opaque]
spec fn decoded_coords_sound(
    ref_spec: &OpSpec,
    orig: Seq<Expr>,
    cur: Seq<Expr>,
    out_shape: Seq<Extent>,
    local_doms: Seq<IntDomain>,
    slot_sh: Seq<Extent>,
    idx_e: ValueId,
    repls: Seq<ValueId>,
) -> bool {
    forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
        input_valid(ref_spec, &inp) && inside(shape(out_shape, inp.dims), coords)
            && local_domains_hold(ref_spec, &inp, local_doms, locals) ==> {
            let sh = shape(slot_sh, inp.dims);
            match eval_node(ref_spec, orig, &inp, coords, locals, &idx_e) {
                Value::Int(idx) => {
                    &&& 0 <= idx < size(sh) as int
                    &&& inside(sh, coord(sh, idx))
                    &&& forall|a: int|
                        0 <= a < repls.len() ==> eval_node(
                            ref_spec,
                            cur,
                            &inp,
                            coords,
                            locals,
                            #[trigger] &repls[a],
                        ) == Value::Int(coord(sh, idx)[a])
                },
                _ => false,
            }
        }
}

fn decode_rank1_coord(
    ref_spec: &OpSpec,
    nodes: &Vec<Expr>,
    out_shape: &Vec<Extent>,
    local_doms: &Vec<IntDomain>,
    slot_sh: &Vec<Extent>,
    idx_e: ValueId,
) -> (res: Option<Vec<ValueId>>)
    requires
        well_formed(ref_spec),
        ref_spec.domain.dims@.len() <= u32::MAX,
        graph_ordered(nodes@),
        before(idx_e, nodes@.len() as int),
        slot_sh@.len() == 1,
        forall|inp: InputState|
            input_valid(ref_spec, &inp) ==> positive(#[trigger] shape(slot_sh@, inp.dims)),
    ensures
        res is Some ==> {
            let repls = res->Some_0@;
            &&& repls.len() == 1
            &&& before(repls[0], nodes@.len() as int)
            &&& decoded_coords_sound(
                ref_spec,
                nodes@,
                nodes@,
                out_shape@,
                local_doms@,
                slot_sh@,
                idx_e,
                repls,
            )
        },
{
    if expr_in_extent(ref_spec, nodes, out_shape, local_doms, idx_e, &slot_sh[0]) {
        let mut v = Vec::with_capacity(1);
        v.push(idx_e);
        proof {
            reveal(decoded_coords_sound);
            assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                input_valid(ref_spec, &inp) && inside(shape(out_shape@, inp.dims), coords)
                    && local_domains_hold(ref_spec, &inp, local_doms@, locals) implies {
                let sh = shape(slot_sh@, inp.dims);
                match eval_node(ref_spec, nodes@, &inp, coords, locals, &idx_e) {
                    Value::Int(idx) => {
                        &&& 0 <= idx < size(sh) as int
                        &&& inside(sh, coord(sh, idx))
                        &&& forall|a: int|
                            0 <= a < v@.len() ==> eval_node(
                                ref_spec,
                                nodes@,
                                &inp,
                                coords,
                                locals,
                                #[trigger] &v@[a],
                            ) == Value::Int(coord(sh, idx)[a])
                    },
                    _ => false,
                }
            } by {
                let sh = shape(slot_sh@, inp.dims);
                if let Value::Int(idx) = eval_node(ref_spec, nodes@, &inp, coords, locals, &idx_e) {
                    lemma_coord_rank1(sh, idx);
                }
            };
        }
        return Some(v);
    }
    None
}

fn decode_rank2_bcast(
    ref_spec: &OpSpec,
    nodes: &mut Vec<Expr>,
    out_shape: &Vec<Extent>,
    local_doms: &Vec<IntDomain>,
    slot_sh: &Vec<Extent>,
    idx_e: ValueId,
    axis_const_one: usize,
) -> (res: Option<Vec<ValueId>>)
    requires
        well_formed(ref_spec),
        ref_spec.domain.dims@.len() <= u32::MAX,
        graph_ordered(old(nodes)@),
        before(idx_e, old(nodes)@.len() as int),
        slot_sh@.len() == 2,
        axis_const_one == 0 || axis_const_one == 1,
        forall|inp: InputState|
            input_valid(ref_spec, &inp) ==> positive(#[trigger] shape(slot_sh@, inp.dims)),
    ensures
        graph_ordered(final(nodes)@),
        final(nodes)@.len() >= old(nodes)@.len(),
        forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i],
        res is None ==> final(nodes)@ == old(nodes)@,
        res is Some ==> {
            let repls = res->Some_0@;
            &&& repls.len() == 2
            &&& before(repls[0], final(nodes)@.len() as int)
            &&& before(repls[1], final(nodes)@.len() as int)
            &&& decoded_coords_sound(
                ref_spec,
                old(nodes)@,
                final(nodes)@,
                out_shape@,
                local_doms@,
                slot_sh@,
                idx_e,
                repls,
            )
        },
{
    let ghost orig = nodes@;
    let active_axis = 1 - axis_const_one;
    if !matches!(slot_sh[axis_const_one], Extent::Const { val: 1 }) || !expr_in_extent(
        ref_spec,
        nodes,
        out_shape,
        local_doms,
        idx_e,
        &slot_sh[active_axis],
    ) {
        return None;
    }
    let Ok(zero_id) = push_node(nodes, Expr::IntLit { int_val: 0 }) else {
        return None;
    };
    let mut v = Vec::with_capacity(2);
    if axis_const_one == 1 {
        v.push(idx_e);
        v.push(zero_id);
    } else {
        v.push(zero_id);
        v.push(idx_e);
    }
    proof {
        reveal(decoded_coords_sound);
        assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
            input_valid(ref_spec, &inp) && inside(shape(out_shape@, inp.dims), coords)
                && local_domains_hold(ref_spec, &inp, local_doms@, locals) implies {
            let sh = shape(slot_sh@, inp.dims);
            match eval_node(ref_spec, orig, &inp, coords, locals, &idx_e) {
                Value::Int(idx) => {
                    &&& 0 <= idx < size(sh) as int
                    &&& inside(sh, coord(sh, idx))
                    &&& forall|a: int|
                        0 <= a < v@.len() ==> eval_node(
                            ref_spec,
                            nodes@,
                            &inp,
                            coords,
                            locals,
                            #[trigger] &v@[a],
                        ) == Value::Int(coord(sh, idx)[a])
                },
                _ => false,
            }
        } by {
            let sh = shape(slot_sh@, inp.dims);
            lemma_eval_node_prefix(ref_spec, orig, nodes@, &inp, coords, locals, idx_e);
            if let Value::Int(idx) = eval_node(ref_spec, orig, &inp, coords, locals, &idx_e) {
                if axis_const_one == 1 {
                    assert(sh[1] == 1);
                    assert(idx * sh[1] + 0 == idx) by (nonlinear_arith)
                        requires
                            sh[1] == 1,
                    ;
                    lemma_coord_rank2(sh, idx, 0);
                } else {
                    assert(sh[0] == 1);
                    assert(0 * sh[1] + idx == idx);
                    lemma_coord_rank2(sh, 0, idx);
                }
            }
        };
    }
    Some(v)
}

fn decode_read_coords(
    ref_spec: &OpSpec,
    nodes: &mut Vec<Expr>,
    out_shape: &Vec<Extent>,
    local_doms: &Vec<IntDomain>,
    slot_sh: &Vec<Extent>,
    idx_e: ValueId,
) -> (res: Option<Vec<ValueId>>)
    requires
        well_formed(ref_spec),
        ref_spec.domain.dims@.len() <= u32::MAX,
        graph_ordered(old(nodes)@),
        before(idx_e, old(nodes)@.len() as int),
        forall|inp: InputState|
            input_valid(ref_spec, &inp) ==> positive(#[trigger] shape(slot_sh@, inp.dims)),
    ensures
        graph_ordered(final(nodes)@),
        final(nodes)@.len() >= old(nodes)@.len(),
        forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i],
        res is None ==> final(nodes)@ == old(nodes)@,
        res is Some ==> {
            let repls = res->Some_0@;
            &&& repls.len() == slot_sh@.len()
            &&& forall|a: int|
                0 <= a < repls.len() ==> before(#[trigger] repls[a], final(nodes)@.len() as int)
            &&& decoded_coords_sound(
                ref_spec,
                old(nodes)@,
                final(nodes)@,
                out_shape@,
                local_doms@,
                slot_sh@,
                idx_e,
                repls,
            )
        },
{
    if slot_sh.len() == 1 {
        return decode_rank1_coord(ref_spec, nodes, out_shape, local_doms, slot_sh, idx_e);
    }
    if slot_sh.len() == 2 {
        let op = nodes[idx_e.node as usize];
        assert(operands_before(op, idx_e.node as int));
        if let Expr::Binary { binary_op: BinaryOp::Add, lhs, rhs } = op {
            let decoded = match try_decode_add_mul(
                ref_spec,
                nodes,
                out_shape,
                local_doms,
                slot_sh,
                idx_e,
                lhs,
                rhs,
                false,
            ) {
                Some(pair) => Some(pair),
                None => try_decode_add_mul(
                    ref_spec,
                    nodes,
                    out_shape,
                    local_doms,
                    slot_sh,
                    idx_e,
                    rhs,
                    lhs,
                    true,
                ),
            };
            if let Some((e0, e1)) = decoded {
                let mut v = Vec::with_capacity(2);
                v.push(e0);
                v.push(e1);
                proof {
                    reveal(decoded_coords_sound);
                    assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                        input_valid(ref_spec, &inp) && inside(shape(out_shape@, inp.dims), coords)
                            && local_domains_hold(ref_spec, &inp, local_doms@, locals) implies {
                        let sh = shape(slot_sh@, inp.dims);
                        match eval_node(ref_spec, nodes@, &inp, coords, locals, &idx_e) {
                            Value::Int(idx) => {
                                &&& 0 <= idx < size(sh) as int
                                &&& inside(sh, coord(sh, idx))
                                &&& forall|a: int|
                                    0 <= a < v@.len() ==> eval_node(
                                        ref_spec,
                                        nodes@,
                                        &inp,
                                        coords,
                                        locals,
                                        #[trigger] &v@[a],
                                    ) == Value::Int(coord(sh, idx)[a])
                            },
                            _ => false,
                        }
                    } by {
                        let sh = shape(slot_sh@, inp.dims);
                        if let (Value::Int(i0), Value::Int(i1)) = (
                            eval_node(ref_spec, nodes@, &inp, coords, locals, &e0),
                            eval_node(ref_spec, nodes@, &inp, coords, locals, &e1),
                        ) {
                            lemma_coord_rank2(sh, i0, i1);
                        }
                    };
                }
                return Some(v);
            }
        }
        if let Some(v) = decode_rank2_bcast(
            ref_spec,
            nodes,
            out_shape,
            local_doms,
            slot_sh,
            idx_e,
            1,
        ) {
            return Some(v);
        }
        return decode_rank2_bcast(ref_spec, nodes, out_shape, local_doms, slot_sh, idx_e, 0);
    }
    None
}

// ============================================================================
// Call Expression Translation into Reference-Level DAG (Modular Per-Arm VCs)
// ============================================================================
#[verifier::opaque]
spec fn call_translated_equiv(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: int,
    cur: Seq<Expr>,
    out_shape: Seq<Extent>,
    local_doms: Seq<IntDomain>,
    e: ValueId,
    out: ValueId,
) -> bool {
    forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
        input_valid(ref_spec, &inp) && inside(shape(out_shape, inp.dims), coords)
            && local_domains_hold(ref_spec, &inp, local_doms, locals) ==> eval_node(
            ref_spec,
            cur,
            &inp,
            coords,
            locals,
            &out,
        ) == eval_node_ideal(
            &graph.calls@[ci].spec,
            graph.calls@[ci].spec.math.nodes@,
            call_ideal_dims(graph, &inp, ci),
            call_ideal_scalars(graph, &inp, ci),
            call_ideal_bufs(graph, &eval_graph_ideal(ref_spec, graph, &inp, ci), ci),
            coords,
            locals,
            &e,
        )
}

#[verifier::opaque]
spec fn translate_pre(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: int,
    slot_state: Seq<Option<SlotExpr>>,
    nodes: Seq<Expr>,
) -> bool {
    &&& graph_well_formed(ref_spec, graph)
    &&& ref_spec.domain.dims@.len() <= u32::MAX
    &&& 0 <= ci < graph.calls@.len()
    &&& slot_state.len() == graph.slots@.len()
    &&& graph_ordered(nodes)
    &&& forall|sid: int, inp: InputState|
        0 <= sid < graph.slots@.len() && input_valid(ref_spec, &inp) ==> positive(
            #[trigger] shape(graph.slots@[sid].shape@, inp.dims),
        )
    &&& forall|bi: int|
        0 <= bi < graph.calls@[ci].binding.buffers@.len() && readable_buffer(
            &graph.calls@[ci].spec,
            bi,
        ) ==> (#[trigger] slot_state[graph.calls@[ci].binding.buffers@[bi] as int]) is Some
    &&& forall|s: int|
        0 <= s < slot_state.len() ==> match #[trigger] slot_state[s] {
            Some(SlotExpr::Computed { body, .. }) => before(body, nodes.len() as int),
            _ => true,
        }
    &&& forall|inp: InputState|
        input_valid(ref_spec, &inp) ==> slots_match_ideal_mem(
            ref_spec,
            graph,
            nodes,
            &inp,
            slot_state,
            &eval_graph_ideal(ref_spec, graph, &inp, ci),
        )
}

proof fn lemma_translate_pre_prefix(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: int,
    slot_state: Seq<Option<SlotExpr>>,
    nodes1: Seq<Expr>,
    nodes2: Seq<Expr>,
)
    requires
        translate_pre(ref_spec, graph, ci, slot_state, nodes1),
        graph_ordered(nodes2),
        nodes1.len() <= nodes2.len(),
        forall|i: int| 0 <= i < nodes1.len() ==> #[trigger] nodes2[i] == nodes1[i],
    ensures
        translate_pre(ref_spec, graph, ci, slot_state, nodes2),
{
    reveal(translate_pre);
    lemma_slots_match_prefix(ref_spec, graph, nodes1, nodes2, slot_state, ci);
}

proof fn lemma_translate_pre_basics(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: int,
    slot_state: Seq<Option<SlotExpr>>,
    nodes: Seq<Expr>,
)
    requires
        translate_pre(ref_spec, graph, ci, slot_state, nodes),
    ensures
        graph_well_formed(ref_spec, graph),
        well_formed(ref_spec),
        ref_spec.domain.dims@.len() <= u32::MAX,
        0 <= ci < graph.calls@.len(),
        slot_state.len() == graph.slots@.len(),
        graph_ordered(nodes),
        call_well_formed(ref_spec, graph, ci),
{
    reveal(translate_pre);
}

#[verifier::opaque]
spec fn reduce_bound_sound(
    ref_spec: &OpSpec,
    nodes: Seq<Expr>,
    lo: ValueId,
    hi: ValueId,
    dom: IntDomain,
) -> bool {
    forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>, i: int|
        input_valid(ref_spec, &inp) && eval_node(ref_spec, nodes, &inp, coords, locals, &lo)
            == Value::Int(0) && match eval_node(ref_spec, nodes, &inp, coords, locals, &hi) {
            Value::Int(h) => 0 <= i < h,
            _ => false,
        } ==> int_domain_holds(ref_spec, &inp, dom, Value::Int(i))
}

fn infer_reduce_bound(ref_spec: &OpSpec, nodes: &Vec<Expr>, lo: ValueId, hi: ValueId) -> (dom:
    IntDomain)
    requires
        well_formed(ref_spec),
        graph_ordered(nodes@),
        before(lo, nodes@.len() as int),
        before(hi, nodes@.len() as int),
    ensures
        reduce_bound_sound(ref_spec, nodes@, lo, hi, dom),
        nodes@[lo.node as int] != (Expr::IntLit { int_val: 0 }) ==> dom is Unknown,
{
    if !matches!(nodes[lo.node as usize], Expr::IntLit { int_val: 0 }) {
        proof {
            reveal(reduce_bound_sound);
        }
        return IntDomain::Unknown;
    }
    let dom = match nodes[hi.node as usize] {
        Expr::IntLit { int_val } if int_val > 0 => IntDomain::BelowExtent(
            Extent::Const { val: int_val as u64 },
        ),
        Expr::Dim { id } if (id as usize) < ref_spec.domain.dims.len() => IntDomain::BelowExtent(
            Extent::Dim { dim_id: id },
        ),
        Expr::Length { buf, axis } => {
            let b = buf as usize;
            let a = axis as usize;
            if b < ref_spec.domain.buffers.len() && a < ref_spec.domain.buffers[b].shape.len() {
                let ext = clone_extent(&ref_spec.domain.buffers[b].shape[a]);
                proof {
                    assert forall|inp: InputState| input_valid(ref_spec, &inp) implies extent(
                        ext,
                        inp.dims,
                    ) == extent(ref_spec.domain.buffers@[b as int].shape@[a as int], inp.dims) by {
                        lemma_extent_eq(
                            ext,
                            ref_spec.domain.buffers@[b as int].shape@[a as int],
                            inp.dims,
                        );
                    };
                }
                IntDomain::BelowExtent(ext)
            } else {
                IntDomain::Unknown
            }
        },
        _ => IntDomain::Unknown,
    };
    proof {
        reveal(reduce_bound_sound);
        assert(node_at(nodes@, hi) == Some(nodes@[hi.node as int]));
    }
    dom
}

proof fn lemma_inline_steps(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: int,
    cur_nodes: Seq<Expr>,
    inp: &InputState,
    mem: &IdealMem,
    local_doms: Seq<IntDomain>,
    coords: Seq<int>,
    locals: Seq<Value>,
    reduction: Option<ReduceKind>,
    call_step: ValueId,
    new_step: ValueId,
    step_dom: IntDomain,
    i: int,
    hi: int,
    acc: Value,
)
    requires
        0 <= ci < graph.calls@.len(),
        local_domains_hold(ref_spec, inp, local_doms, locals),
        forall|k: int| i <= k < hi ==> int_domain_holds(ref_spec, inp, step_dom, Value::Int(k)),
        forall|fr: Seq<Value>|
            local_domains_hold(
                ref_spec,
                inp,
                match reduction {
                    Some(_) => local_doms.push(step_dom),
                    None => local_doms.push(IntDomain::Unknown).push(step_dom),
                },
                fr,
            ) ==> eval_node(ref_spec, cur_nodes, inp, coords, fr, &new_step) == eval_node_ideal(
                &graph.calls@[ci].spec,
                graph.calls@[ci].spec.math.nodes@,
                call_ideal_dims(graph, inp, ci),
                call_ideal_scalars(graph, inp, ci),
                call_ideal_bufs(graph, mem, ci),
                coords,
                fr,
                &call_step,
            ),
    ensures
        eval_steps(ref_spec, cur_nodes, inp, coords, locals, reduction, new_step, i, hi, acc)
            == eval_steps_ideal(
            &graph.calls@[ci].spec,
            graph.calls@[ci].spec.math.nodes@,
            call_ideal_dims(graph, inp, ci),
            call_ideal_scalars(graph, inp, ci),
            call_ideal_bufs(graph, mem, ci),
            coords,
            locals,
            reduction,
            call_step,
            i,
            hi,
            acc,
        ),
    decreases
            if hi > i {
                hi - i
            } else {
                0int
            },
{
    if i < hi {
        let frame = match reduction {
            Some(_) => seq![Value::Int(i)] + locals,
            None => seq![Value::Int(i), acc] + locals,
        };
        let ext_doms = match reduction {
            Some(_) => local_doms.push(step_dom),
            None => local_doms.push(IntDomain::Unknown).push(step_dom),
        };
        assert(local_domains_hold(ref_spec, inp, ext_doms, frame)) by {
            assert(int_domain_holds(ref_spec, inp, step_dom, Value::Int(i)));
            assert forall|d: int| 0 <= d < ext_doms.len() implies int_domain_holds(
                ref_spec,
                inp,
                #[trigger] ext_doms[ext_doms.len() - 1 - d],
                frame[d],
            ) by {
                match reduction {
                    Some(_) => {
                        if d > 0 {
                            assert(ext_doms[ext_doms.len() - 1 - d] == local_doms[local_doms.len()
                                - 1 - (d - 1)]);
                            assert(frame[d] == locals[d - 1]);
                        }
                    },
                    None => {
                        if d >= 2 {
                            assert(ext_doms[ext_doms.len() - 1 - d] == local_doms[local_doms.len()
                                - 1 - (d - 2)]);
                            assert(frame[d] == locals[d - 2]);
                        }
                    },
                }
            };
        };
        let term = eval_node(ref_spec, cur_nodes, inp, coords, frame, &new_step);
        if value_valid(term) {
            let next = match reduction {
                Some(kind) => combine_reduce(kind, acc, term),
                None => term,
            };
            if value_valid(next) {
                lemma_inline_steps(
                    ref_spec,
                    graph,
                    ci,
                    cur_nodes,
                    inp,
                    mem,
                    local_doms,
                    coords,
                    locals,
                    reduction,
                    call_step,
                    new_step,
                    step_dom,
                    i + 1,
                    hi,
                    next,
                );
            }
        }
    }
}

proof fn lemma_slots_match_prefix(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    nodes1: Seq<Expr>,
    nodes2: Seq<Expr>,
    slot_state: Seq<Option<SlotExpr>>,
    step: int,
)
    requires
        graph_ordered(nodes1),
        nodes1.len() <= nodes2.len(),
        forall|i: int| 0 <= i < nodes1.len() ==> #[trigger] nodes2[i] == nodes1[i],
        forall|inp: InputState|
            input_valid(ref_spec, &inp) ==> slots_match_ideal_mem(
                ref_spec,
                graph,
                nodes1,
                &inp,
                slot_state,
                &eval_graph_ideal(ref_spec, graph, &inp, step),
            ),
    ensures
        forall|inp: InputState|
            input_valid(ref_spec, &inp) ==> slots_match_ideal_mem(
                ref_spec,
                graph,
                nodes2,
                &inp,
                slot_state,
                &eval_graph_ideal(ref_spec, graph, &inp, step),
            ),
{
    reveal(slots_match_ideal_mem);
    assert forall|inp: InputState| input_valid(ref_spec, &inp) implies slots_match_ideal_mem(
        ref_spec,
        graph,
        nodes2,
        &inp,
        slot_state,
        &eval_graph_ideal(ref_spec, graph, &inp, step),
    ) by {
        let mem = eval_graph_ideal(ref_spec, graph, &inp, step);
        assert forall|sid: int| 0 <= sid < graph.slots@.len() implies slot_expr_matches_ideal(
            ref_spec,
            nodes2,
            &inp,
            #[trigger] slot_state[sid],
            (mem.tensors)(sid as u32),
            (mem.init)(sid as u32),
            slot_shape(ref_spec, graph, &inp, sid),
        ) by {
            assert(slot_expr_matches_ideal(
                ref_spec,
                nodes1,
                &inp,
                slot_state[sid],
                (mem.tensors)(sid as u32),
                (mem.init)(sid as u32),
                slot_shape(ref_spec, graph, &inp, sid),
            ));
            if let Some(SlotExpr::Computed { body, .. }) = slot_state[sid] {
                let sh = slot_shape(ref_spec, graph, &inp, sid);
                assert forall|p: Shape| inside(sh, p) implies ((mem.tensors)(sid as u32).at)(p)
                    == eval_node(ref_spec, nodes2, &inp, p, Seq::empty(), &body) by {
                    lemma_eval_node_prefix(ref_spec, nodes1, nodes2, &inp, p, Seq::empty(), body);
                };
            }
        };
    };
}

fn translate_call_leaf(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: usize,
    out_shape: &Vec<Extent>,
    local_doms: &Vec<IntDomain>,
    nodes: &mut Vec<Expr>,
    e: ValueId,
    op: Expr,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        graph_well_formed(ref_spec, graph),
        ci < graph.calls@.len(),
        graph_ordered(old(nodes)@),
        before(e, graph.calls@[ci as int].spec.math.nodes@.len() as int),
        graph.calls@[ci as int].spec.math.nodes@[e.node as int] == op,
        matches!(
            op,
            Expr::BoolLit { .. }
                | Expr::IntLit { .. }
                | Expr::RealLit { .. }
                | Expr::Coord { .. }
                | Expr::Local { .. }
                | Expr::Dim { .. }
                | Expr::Scalar { .. }
        ),
    ensures
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& call_translated_equiv(
                ref_spec,
                graph,
                ci as int,
                final(nodes)@,
                out_shape@,
                local_doms@,
                e,
                res->Ok_0,
            )
        },
{
    let bnd = &graph.calls[ci].binding;
    assert(call_well_formed(ref_spec, graph, ci as int));
    let out = match op {
        Expr::BoolLit { bool_val } => push_node(nodes, Expr::BoolLit { bool_val })?,
        Expr::IntLit { int_val } => push_node(nodes, Expr::IntLit { int_val })?,
        Expr::RealLit { real_val } => push_node(nodes, Expr::RealLit { real_val })?,
        Expr::Coord { axis } => push_node(nodes, Expr::Coord { axis })?,
        Expr::Local { depth } => push_node(nodes, Expr::Local { depth })?,
        Expr::Dim { id } => {
            if (id as usize) >= bnd.dims.len() {
                return Err(UnsupportedReason::UnsupportedExpr);
            }
            push_node(nodes, Expr::Dim { id: bnd.dims[id as usize] })?
        },
        Expr::Scalar { id } => {
            if (id as usize) >= bnd.scalars.len() {
                return Err(UnsupportedReason::UnsupportedExpr);
            }
            push_node(nodes, Expr::Scalar { id: bnd.scalars[id as usize] })?
        },
        _ => return Err(UnsupportedReason::UnsupportedExpr),
    };
    proof {
        reveal(call_translated_equiv);
    }
    Ok(out)
}

proof fn lemma_translate_length_ext_pointwise(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: int,
    nodes: Seq<Expr>,
    inp: &InputState,
    coords: Seq<int>,
    locals: Seq<Value>,
    e: ValueId,
    id: ValueId,
    buf: u32,
    axis: u32,
    sid: int,
    ref_buf: u32,
)
    requires
        graph_well_formed(ref_spec, graph),
        0 <= ci < graph.calls@.len(),
        input_valid(ref_spec, inp),
        before(e, graph.calls@[ci].spec.math.nodes@.len() as int),
        graph.calls@[ci].spec.math.nodes@[e.node as int] == (Expr::Length { buf, axis }),
        (buf as int) < graph.calls@[ci].binding.buffers@.len(),
        (axis as int) < graph.calls@[ci].spec.domain.buffers@[buf as int].shape@.len(),
        sid == graph.calls@[ci].binding.buffers@[buf as int] as int,
        slot_ref_buf(graph.slots@[sid].kind) == Some(ref_buf),
        before(id, nodes.len() as int),
        nodes[id.node as int] == (Expr::Length { buf: ref_buf, axis }),
    ensures
        eval_node(ref_spec, nodes, inp, coords, locals, &id) == eval_node_ideal(
            &graph.calls@[ci].spec,
            graph.calls@[ci].spec.math.nodes@,
            call_ideal_dims(graph, inp, ci),
            call_ideal_scalars(graph, inp, ci),
            call_ideal_bufs(graph, &eval_graph_ideal(ref_spec, graph, inp, ci), ci),
            coords,
            locals,
            &e,
        ),
{
    let call = &graph.calls@[ci];
    let bnd = &call.binding;
    let sl = &graph.slots@[sid];
    assert(call_well_formed(ref_spec, graph, ci));
    assert(slot_well_formed(ref_spec, graph, sid));
    lemma_shape_equiv_under(
        call.spec.domain.buffers@[buf as int].shape@,
        bnd.dims@,
        sl.shape@,
        inp.dims,
        call_ideal_dims(graph, inp, ci),
    );
    lemma_shape_eq(sl.shape@, ref_spec.domain.buffers@[ref_buf as int].shape@, inp.dims);
}

proof fn lemma_translate_length_any_pointwise(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: int,
    nodes: Seq<Expr>,
    inp: &InputState,
    coords: Seq<int>,
    locals: Seq<Value>,
    e: ValueId,
    id: ValueId,
    buf: u32,
    axis: u32,
    sid: int,
)
    requires
        graph_well_formed(ref_spec, graph),
        0 <= ci < graph.calls@.len(),
        input_valid(ref_spec, inp),
        before(e, graph.calls@[ci].spec.math.nodes@.len() as int),
        graph.calls@[ci].spec.math.nodes@[e.node as int] == (Expr::Length { buf, axis }),
        (buf as int) < graph.calls@[ci].binding.buffers@.len(),
        (axis as int) < graph.calls@[ci].spec.domain.buffers@[buf as int].shape@.len(),
        sid == graph.calls@[ci].binding.buffers@[buf as int] as int,
        eval_node(ref_spec, nodes, inp, coords, locals, &id) == Value::Int(
            extent(graph.slots@[sid].shape@[axis as int], inp.dims),
        ),
    ensures
        eval_node(ref_spec, nodes, inp, coords, locals, &id) == eval_node_ideal(
            &graph.calls@[ci].spec,
            graph.calls@[ci].spec.math.nodes@,
            call_ideal_dims(graph, inp, ci),
            call_ideal_scalars(graph, inp, ci),
            call_ideal_bufs(graph, &eval_graph_ideal(ref_spec, graph, inp, ci), ci),
            coords,
            locals,
            &e,
        ),
{
    let call = &graph.calls@[ci];
    let bnd = &call.binding;
    let sl = &graph.slots@[sid];
    assert(call_well_formed(ref_spec, graph, ci));
    assert(slot_well_formed(ref_spec, graph, sid));
    lemma_shape_equiv_under(
        call.spec.domain.buffers@[buf as int].shape@,
        bnd.dims@,
        sl.shape@,
        inp.dims,
        call_ideal_dims(graph, inp, ci),
    );
}

fn translate_call_length(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: usize,
    slot_state: &Vec<Option<SlotExpr>>,
    out_shape: &Vec<Extent>,
    local_doms: &Vec<IntDomain>,
    nodes: &mut Vec<Expr>,
    e: ValueId,
    buf: u32,
    axis: u32,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        translate_pre(ref_spec, graph, ci as int, slot_state@, old(nodes)@),
        before(e, graph.calls@[ci as int].spec.math.nodes@.len() as int),
        graph.calls@[ci as int].spec.math.nodes@[e.node as int] == (Expr::Length { buf, axis }),
    ensures
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& call_translated_equiv(
                ref_spec,
                graph,
                ci as int,
                final(nodes)@,
                out_shape@,
                local_doms@,
                e,
                res->Ok_0,
            )
        },
{
    proof {
        lemma_translate_pre_basics(ref_spec, graph, ci as int, slot_state@, nodes@);
    }
    let call = &graph.calls[ci];
    let bnd = &call.binding;
    let bi = buf as usize;
    let ax = axis as usize;
    if bi >= bnd.buffers.len() || ax >= call.spec.domain.buffers[bi].shape.len() {
        return Err(UnsupportedReason::UnsupportedExpr);
    }
    let sid = bnd.buffers[bi] as usize;
    let sl = &graph.slots[sid];
    let out = match slot_state[sid] {
        Some(SlotExpr::External { ref_buf, .. }) => {
            // Check `sl.kind` directly at runtime so no `slots_match_ideal_mem` unfolding is needed.
            let kind_ok = match sl.kind {
                SlotKind::ExternalIn { ref_buf: rb }
                | SlotKind::ExternalOut { ref_buf: rb }
                | SlotKind::State { ref_buf: rb } => rb == ref_buf,
                SlotKind::Intermediate => false,
            };
            if !kind_ok {
                return Err(UnsupportedReason::UnsupportedExpr);
            }
            let id = push_node(nodes, Expr::Length { buf: ref_buf, axis })?;
            proof {
                reveal(translate_pre);
                reveal(call_translated_equiv);
                assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                    input_valid(ref_spec, &inp) && inside(shape(out_shape@, inp.dims), coords)
                        && local_domains_hold(
                        ref_spec,
                        &inp,
                        local_doms@,
                        locals,
                    ) implies eval_node(ref_spec, nodes@, &inp, coords, locals, &id)
                    == eval_node_ideal(
                    &call.spec,
                    call.spec.math.nodes@,
                    call_ideal_dims(graph, &inp, ci as int),
                    call_ideal_scalars(graph, &inp, ci as int),
                    call_ideal_bufs(
                        graph,
                        &eval_graph_ideal(ref_spec, graph, &inp, ci as int),
                        ci as int,
                    ),
                    coords,
                    locals,
                    &e,
                ) by {
                    lemma_translate_length_ext_pointwise(
                        ref_spec,
                        graph,
                        ci as int,
                        nodes@,
                        &inp,
                        coords,
                        locals,
                        e,
                        id,
                        buf,
                        axis,
                        sid as int,
                        ref_buf,
                    );
                };
            }
            id
        },
        _ => {
            proof {
                reveal(translate_pre);
                assert(slot_well_formed(ref_spec, graph, sid as int));
            }
            let id = emit_extent_expr(ref_spec, nodes, &sl.shape[ax])?;
            proof {
                reveal(translate_pre);
                reveal(call_translated_equiv);
                assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                    input_valid(ref_spec, &inp) && inside(shape(out_shape@, inp.dims), coords)
                        && local_domains_hold(
                        ref_spec,
                        &inp,
                        local_doms@,
                        locals,
                    ) implies eval_node(ref_spec, nodes@, &inp, coords, locals, &id)
                    == eval_node_ideal(
                    &call.spec,
                    call.spec.math.nodes@,
                    call_ideal_dims(graph, &inp, ci as int),
                    call_ideal_scalars(graph, &inp, ci as int),
                    call_ideal_bufs(
                        graph,
                        &eval_graph_ideal(ref_spec, graph, &inp, ci as int),
                        ci as int,
                    ),
                    coords,
                    locals,
                    &e,
                ) by {
                    lemma_translate_length_any_pointwise(
                        ref_spec,
                        graph,
                        ci as int,
                        nodes@,
                        &inp,
                        coords,
                        locals,
                        e,
                        id,
                        buf,
                        axis,
                        sid as int,
                    );
                };
            }
            id
        },
    };
    Ok(out)
}

proof fn lemma_translate_read_ext_pointwise(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: int,
    slot_state: Seq<Option<SlotExpr>>,
    orig: Seq<Expr>,
    n_after_idx: Seq<Expr>,
    cur: Seq<Expr>,
    inp: &InputState,
    coords: Seq<int>,
    locals: Seq<Value>,
    e: ValueId,
    index: ValueId,
    idx_t: ValueId,
    out: ValueId,
    buf: u32,
    sid: int,
    ref_buf: u32,
)
    requires
        translate_pre(ref_spec, graph, ci, slot_state, orig),
        graph_ordered(n_after_idx),
        graph_ordered(cur),
        orig.len() <= n_after_idx.len() <= cur.len(),
        forall|i: int| 0 <= i < n_after_idx.len() ==> #[trigger] cur[i] == n_after_idx[i],
        input_valid(ref_spec, inp),
        before(e, graph.calls@[ci].spec.math.nodes@.len() as int),
        graph.calls@[ci].spec.math.nodes@[e.node as int] == (Expr::Read { buf, index }),
        (buf as int) < graph.calls@[ci].binding.buffers@.len(),
        readable_buffer(&graph.calls@[ci].spec, buf as int),
        sid == graph.calls@[ci].binding.buffers@[buf as int] as int,
        slot_state[sid] is Some && slot_state[sid]->Some_0 is External
            && slot_state[sid]->Some_0->External_ref_buf == ref_buf,
        before(idx_t, n_after_idx.len() as int),
        before(out, cur.len() as int),
        cur[out.node as int] == (Expr::Read { buf: ref_buf, index: idx_t }),
        eval_node(ref_spec, n_after_idx, inp, coords, locals, &idx_t) == eval_node_ideal(
            &graph.calls@[ci].spec,
            graph.calls@[ci].spec.math.nodes@,
            call_ideal_dims(graph, inp, ci),
            call_ideal_scalars(graph, inp, ci),
            call_ideal_bufs(graph, &eval_graph_ideal(ref_spec, graph, inp, ci), ci),
            coords,
            locals,
            &index,
        ),
    ensures
        eval_node(ref_spec, cur, inp, coords, locals, &out) == eval_node_ideal(
            &graph.calls@[ci].spec,
            graph.calls@[ci].spec.math.nodes@,
            call_ideal_dims(graph, inp, ci),
            call_ideal_scalars(graph, inp, ci),
            call_ideal_bufs(graph, &eval_graph_ideal(ref_spec, graph, inp, ci), ci),
            coords,
            locals,
            &e,
        ),
{
    reveal(translate_pre);
    reveal(slots_match_ideal_mem);
    let call = &graph.calls@[ci];
    let bnd = &call.binding;
    assert(call_well_formed(ref_spec, graph, ci));
    assert(slot_well_formed(ref_spec, graph, sid));
    let mem = eval_graph_ideal(ref_spec, graph, inp, ci);
    assert(slot_expr_matches_ideal(
        ref_spec,
        orig,
        inp,
        slot_state[sid],
        (mem.tensors)(sid as u32),
        (mem.init)(sid as u32),
        slot_shape(ref_spec, graph, inp, sid),
    ));
    lemma_eval_node_prefix(ref_spec, n_after_idx, cur, inp, coords, locals, idx_t);
    lemma_shape_equiv_under(
        call.spec.domain.buffers@[buf as int].shape@,
        bnd.dims@,
        graph.slots@[sid].shape@,
        inp.dims,
        call_ideal_dims(graph, inp, ci),
    );
    assert(buffer_input_ok(ref_spec, inp, ref_buf as int));
    assert((inp.tensors)(ref_buf).dims == shape(
        ref_spec.domain.buffers@[ref_buf as int].shape@,
        inp.dims,
    ));
}

proof fn lemma_translate_read_comp_pointwise(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: int,
    slot_state: Seq<Option<SlotExpr>>,
    orig: Seq<Expr>,
    n_after_idx: Seq<Expr>,
    n_before_subst: Seq<Expr>,
    cur: Seq<Expr>,
    out_shape: Seq<Extent>,
    local_doms: Seq<IntDomain>,
    inp: &InputState,
    coords: Seq<int>,
    locals: Seq<Value>,
    e: ValueId,
    index: ValueId,
    idx_t: ValueId,
    body: ValueId,
    repls: Seq<ValueId>,
    out: ValueId,
    buf: u32,
    sid: int,
)
    requires
        translate_pre(ref_spec, graph, ci, slot_state, orig),
        graph_ordered(n_after_idx),
        graph_ordered(n_before_subst),
        graph_ordered(cur),
        orig.len() <= n_after_idx.len() <= n_before_subst.len() <= cur.len(),
        forall|i: int| 0 <= i < orig.len() ==> #[trigger] n_before_subst[i] == orig[i],
        input_valid(ref_spec, inp),
        inside(shape(out_shape, inp.dims), coords),
        local_domains_hold(ref_spec, inp, local_doms, locals),
        before(e, graph.calls@[ci].spec.math.nodes@.len() as int),
        graph.calls@[ci].spec.math.nodes@[e.node as int] == (Expr::Read { buf, index }),
        (buf as int) < graph.calls@[ci].binding.buffers@.len(),
        readable_buffer(&graph.calls@[ci].spec, buf as int),
        sid == graph.calls@[ci].binding.buffers@[buf as int] as int,
        slot_state[sid] is Some && slot_state[sid]->Some_0 is Computed
            && slot_state[sid]->Some_0->Computed_body == body,
        before(idx_t, n_after_idx.len() as int),
        repls.len() == graph.slots@[sid].shape@.len(),
        decoded_coords_sound(
            ref_spec,
            n_after_idx,
            n_before_subst,
            out_shape,
            local_doms,
            graph.slots@[sid].shape@,
            idx_t,
            repls,
        ),
        subst_equiv(ref_spec, n_before_subst, cur, body, out, repls, 0),
        eval_node(ref_spec, n_after_idx, inp, coords, locals, &idx_t) == eval_node_ideal(
            &graph.calls@[ci].spec,
            graph.calls@[ci].spec.math.nodes@,
            call_ideal_dims(graph, inp, ci),
            call_ideal_scalars(graph, inp, ci),
            call_ideal_bufs(graph, &eval_graph_ideal(ref_spec, graph, inp, ci), ci),
            coords,
            locals,
            &index,
        ),
    ensures
        eval_node(ref_spec, cur, inp, coords, locals, &out) == eval_node_ideal(
            &graph.calls@[ci].spec,
            graph.calls@[ci].spec.math.nodes@,
            call_ideal_dims(graph, inp, ci),
            call_ideal_scalars(graph, inp, ci),
            call_ideal_bufs(graph, &eval_graph_ideal(ref_spec, graph, inp, ci), ci),
            coords,
            locals,
            &e,
        ),
{
    reveal(translate_pre);
    reveal(slots_match_ideal_mem);
    reveal(decoded_coords_sound);
    let call = &graph.calls@[ci];
    let bnd = &call.binding;
    assert(call_well_formed(ref_spec, graph, ci));
    let mem = eval_graph_ideal(ref_spec, graph, inp, ci);
    assert(slot_expr_matches_ideal(
        ref_spec,
        orig,
        inp,
        slot_state[sid],
        (mem.tensors)(sid as u32),
        (mem.init)(sid as u32),
        slot_shape(ref_spec, graph, inp, sid),
    ));
    lemma_shape_equiv_under(
        call.spec.domain.buffers@[buf as int].shape@,
        bnd.dims@,
        graph.slots@[sid].shape@,
        inp.dims,
        call_ideal_dims(graph, inp, ci),
    );
    let sh = shape(graph.slots@[sid].shape@, inp.dims);
    if let Value::Int(idx) = eval_node(ref_spec, n_after_idx, inp, coords, locals, &idx_t) {
        let p = coord(sh, idx);
        let empty = Seq::<Value>::empty();
        assert(empty + locals =~= locals);
        assert(eval_node(ref_spec, cur, inp, coords, locals, &out) == eval_node(
            ref_spec,
            n_before_subst,
            inp,
            p,
            empty,
            &body,
        ));
        lemma_eval_node_prefix(ref_spec, orig, n_before_subst, inp, p, empty, body);
    }
}

fn translate_call_read(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: usize,
    slot_state: &Vec<Option<SlotExpr>>,
    out_shape: &Vec<Extent>,
    local_doms: &mut Vec<IntDomain>,
    nodes: &mut Vec<Expr>,
    e: ValueId,
    buf: u32,
    index: ValueId,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        translate_pre(ref_spec, graph, ci as int, slot_state@, old(nodes)@),
        before(e, graph.calls@[ci as int].spec.math.nodes@.len() as int),
        graph.calls@[ci as int].spec.math.nodes@[e.node as int] == (Expr::Read { buf, index }),
        before(index, e.node as int),
    ensures
        final(local_doms)@ == old(local_doms)@,
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& call_translated_equiv(
                ref_spec,
                graph,
                ci as int,
                final(nodes)@,
                out_shape@,
                old(local_doms)@,
                e,
                res->Ok_0,
            )
        },
    decreases e.node, 0nat,
{
    proof {
        lemma_translate_pre_basics(ref_spec, graph, ci as int, slot_state@, nodes@);
    }
    let call = &graph.calls[ci];
    let bnd = &call.binding;
    let bi = buf as usize;
    if bi >= bnd.buffers.len()
        || !matches!(call.spec.effects.access[bi], Access::In | Access::InOut) {
        return Err(UnsupportedReason::UnsupportedExpr);
    }
    let ghost orig = nodes@;
    let sid = bnd.buffers[bi] as usize;
    let idx_t = translate_call_expr(
        ref_spec,
        graph,
        ci,
        slot_state,
        out_shape,
        local_doms,
        nodes,
        index,
    )?;
    let ghost n_after_idx = nodes@;
    match slot_state[sid] {
        Some(SlotExpr::External { ref_buf, .. }) => {
            let out = push_node(nodes, Expr::Read { buf: ref_buf, index: idx_t })?;
            proof {
                reveal(call_translated_equiv);
                assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                    input_valid(ref_spec, &inp) && inside(shape(out_shape@, inp.dims), coords)
                        && local_domains_hold(
                        ref_spec,
                        &inp,
                        old(local_doms)@,
                        locals,
                    ) implies eval_node(ref_spec, nodes@, &inp, coords, locals, &out)
                    == eval_node_ideal(
                    &call.spec,
                    call.spec.math.nodes@,
                    call_ideal_dims(graph, &inp, ci as int),
                    call_ideal_scalars(graph, &inp, ci as int),
                    call_ideal_bufs(
                        graph,
                        &eval_graph_ideal(ref_spec, graph, &inp, ci as int),
                        ci as int,
                    ),
                    coords,
                    locals,
                    &e,
                ) by {
                    lemma_translate_read_ext_pointwise(
                        ref_spec,
                        graph,
                        ci as int,
                        slot_state@,
                        orig,
                        n_after_idx,
                        nodes@,
                        &inp,
                        coords,
                        locals,
                        e,
                        index,
                        idx_t,
                        out,
                        buf,
                        sid as int,
                        ref_buf,
                    );
                };
            }
            Ok(out)
        },
        Some(SlotExpr::Computed { body, .. }) => {
            proof {
                reveal(translate_pre);
                assert(before(body, orig.len() as int));
            }
            let Some(repls) = decode_read_coords(
                ref_spec,
                nodes,
                out_shape,
                local_doms,
                &graph.slots[sid].shape,
                idx_t,
            ) else {
                return Err(UnsupportedReason::UnsupportedExpr);
            };
            let ghost n_before_subst = nodes@;
            let out = subst_coords(ref_spec, nodes, body, &repls, 0)?;
            proof {
                reveal(call_translated_equiv);
                assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                    input_valid(ref_spec, &inp) && inside(shape(out_shape@, inp.dims), coords)
                        && local_domains_hold(
                        ref_spec,
                        &inp,
                        old(local_doms)@,
                        locals,
                    ) implies eval_node(ref_spec, nodes@, &inp, coords, locals, &out)
                    == eval_node_ideal(
                    &call.spec,
                    call.spec.math.nodes@,
                    call_ideal_dims(graph, &inp, ci as int),
                    call_ideal_scalars(graph, &inp, ci as int),
                    call_ideal_bufs(
                        graph,
                        &eval_graph_ideal(ref_spec, graph, &inp, ci as int),
                        ci as int,
                    ),
                    coords,
                    locals,
                    &e,
                ) by {
                    lemma_translate_read_comp_pointwise(
                        ref_spec,
                        graph,
                        ci as int,
                        slot_state@,
                        orig,
                        n_after_idx,
                        n_before_subst,
                        nodes@,
                        out_shape@,
                        old(local_doms)@,
                        &inp,
                        coords,
                        locals,
                        e,
                        index,
                        idx_t,
                        body,
                        repls@,
                        out,
                        buf,
                        sid as int,
                    );
                };
            }
            Ok(out)
        },
        None => Err(UnsupportedReason::UnsupportedExpr),
    }
}

fn translate_call_unary(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: usize,
    slot_state: &Vec<Option<SlotExpr>>,
    out_shape: &Vec<Extent>,
    local_doms: &mut Vec<IntDomain>,
    nodes: &mut Vec<Expr>,
    e: ValueId,
    op: Expr,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        translate_pre(ref_spec, graph, ci as int, slot_state@, old(nodes)@),
        before(e, graph.calls@[ci as int].spec.math.nodes@.len() as int),
        graph.calls@[ci as int].spec.math.nodes@[e.node as int] == op,
        operands_before(op, e.node as int),
        matches!(
            op,
            Expr::Unary { .. } | Expr::Cast { .. } | Expr::Quantize { .. } | Expr::Decode { .. }
        ),
    ensures
        final(local_doms)@ == old(local_doms)@,
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& call_translated_equiv(
                ref_spec,
                graph,
                ci as int,
                final(nodes)@,
                out_shape@,
                old(local_doms)@,
                e,
                res->Ok_0,
            )
        },
    decreases e.node, 0nat,
{
    let child = match op {
        Expr::Unary { arg, .. } | Expr::Cast { arg, .. } | Expr::Quantize { arg, .. } => arg,
        Expr::Decode { bits, .. } => bits,
        _ => return Err(UnsupportedReason::UnsupportedExpr),
    };
    let nc = translate_call_expr(
        ref_spec,
        graph,
        ci,
        slot_state,
        out_shape,
        local_doms,
        nodes,
        child,
    )?;
    let ghost pre = nodes@;
    let new_op = match op {
        Expr::Unary { unary_op, .. } => Expr::Unary { unary_op, arg: nc },
        Expr::Cast { to, .. } => Expr::Cast { to, arg: nc },
        Expr::Quantize { to, .. } => Expr::Quantize { to, arg: nc },
        Expr::Decode { from, .. } => Expr::Decode { from, bits: nc },
        _ => return Err(UnsupportedReason::UnsupportedExpr),
    };
    let out = push_node(nodes, new_op)?;
    proof {
        reveal(call_translated_equiv);
        assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
            input_valid(ref_spec, &inp) && inside(shape(out_shape@, inp.dims), coords)
                && local_domains_hold(ref_spec, &inp, old(local_doms)@, locals) implies eval_node(
            ref_spec,
            nodes@,
            &inp,
            coords,
            locals,
            &out,
        ) == eval_node_ideal(
            &graph.calls@[ci as int].spec,
            graph.calls@[ci as int].spec.math.nodes@,
            call_ideal_dims(graph, &inp, ci as int),
            call_ideal_scalars(graph, &inp, ci as int),
            call_ideal_bufs(graph, &eval_graph_ideal(ref_spec, graph, &inp, ci as int), ci as int),
            coords,
            locals,
            &e,
        ) by {
            lemma_eval_node_prefix(ref_spec, pre, nodes@, &inp, coords, locals, nc);
        };
    }
    Ok(out)
}

fn translate_call_binary(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: usize,
    slot_state: &Vec<Option<SlotExpr>>,
    out_shape: &Vec<Extent>,
    local_doms: &mut Vec<IntDomain>,
    nodes: &mut Vec<Expr>,
    e: ValueId,
    binary_op: BinaryOp,
    lhs: ValueId,
    rhs: ValueId,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        translate_pre(ref_spec, graph, ci as int, slot_state@, old(nodes)@),
        before(e, graph.calls@[ci as int].spec.math.nodes@.len() as int),
        graph.calls@[ci as int].spec.math.nodes@[e.node as int] == (Expr::Binary {
            binary_op,
            lhs,
            rhs,
        }),
        before(lhs, e.node as int),
        before(rhs, e.node as int),
    ensures
        final(local_doms)@ == old(local_doms)@,
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& call_translated_equiv(
                ref_spec,
                graph,
                ci as int,
                final(nodes)@,
                out_shape@,
                old(local_doms)@,
                e,
                res->Ok_0,
            )
        },
    decreases e.node, 0nat,
{
    let ghost orig = nodes@;
    let nl = translate_call_expr(
        ref_spec,
        graph,
        ci,
        slot_state,
        out_shape,
        local_doms,
        nodes,
        lhs,
    )?;
    let ghost mid = nodes@;
    proof {
        lemma_translate_pre_prefix(ref_spec, graph, ci as int, slot_state@, orig, mid);
    }
    let nr = translate_call_expr(
        ref_spec,
        graph,
        ci,
        slot_state,
        out_shape,
        local_doms,
        nodes,
        rhs,
    )?;
    let ghost pre = nodes@;
    let out = push_node(nodes, Expr::Binary { binary_op, lhs: nl, rhs: nr })?;
    proof {
        reveal(call_translated_equiv);
        assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
            input_valid(ref_spec, &inp) && inside(shape(out_shape@, inp.dims), coords)
                && local_domains_hold(ref_spec, &inp, old(local_doms)@, locals) implies eval_node(
            ref_spec,
            nodes@,
            &inp,
            coords,
            locals,
            &out,
        ) == eval_node_ideal(
            &graph.calls@[ci as int].spec,
            graph.calls@[ci as int].spec.math.nodes@,
            call_ideal_dims(graph, &inp, ci as int),
            call_ideal_scalars(graph, &inp, ci as int),
            call_ideal_bufs(graph, &eval_graph_ideal(ref_spec, graph, &inp, ci as int), ci as int),
            coords,
            locals,
            &e,
        ) by {
            lemma_eval_node_prefix(ref_spec, mid, nodes@, &inp, coords, locals, nl);
            lemma_eval_node_prefix(ref_spec, pre, nodes@, &inp, coords, locals, nr);
        };
    }
    Ok(out)
}

fn translate_call_if(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: usize,
    slot_state: &Vec<Option<SlotExpr>>,
    out_shape: &Vec<Extent>,
    local_doms: &mut Vec<IntDomain>,
    nodes: &mut Vec<Expr>,
    e: ValueId,
    cond: ValueId,
    then_expr: ValueId,
    else_expr: ValueId,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        translate_pre(ref_spec, graph, ci as int, slot_state@, old(nodes)@),
        before(e, graph.calls@[ci as int].spec.math.nodes@.len() as int),
        graph.calls@[ci as int].spec.math.nodes@[e.node as int] == (Expr::If {
            cond,
            then_expr,
            else_expr,
        }),
        before(cond, e.node as int),
        before(then_expr, e.node as int),
        before(else_expr, e.node as int),
    ensures
        final(local_doms)@ == old(local_doms)@,
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& call_translated_equiv(
                ref_spec,
                graph,
                ci as int,
                final(nodes)@,
                out_shape@,
                old(local_doms)@,
                e,
                res->Ok_0,
            )
        },
    decreases e.node, 0nat,
{
    let ghost orig = nodes@;
    let nc = translate_call_expr(
        ref_spec,
        graph,
        ci,
        slot_state,
        out_shape,
        local_doms,
        nodes,
        cond,
    )?;
    let ghost n1 = nodes@;
    proof {
        lemma_translate_pre_prefix(ref_spec, graph, ci as int, slot_state@, orig, n1);
    }
    let nt = translate_call_expr(
        ref_spec,
        graph,
        ci,
        slot_state,
        out_shape,
        local_doms,
        nodes,
        then_expr,
    )?;
    let ghost n2 = nodes@;
    proof {
        lemma_translate_pre_prefix(ref_spec, graph, ci as int, slot_state@, orig, n2);
    }
    let ne = translate_call_expr(
        ref_spec,
        graph,
        ci,
        slot_state,
        out_shape,
        local_doms,
        nodes,
        else_expr,
    )?;
    let ghost pre = nodes@;
    let out = push_node(nodes, Expr::If { cond: nc, then_expr: nt, else_expr: ne })?;
    proof {
        reveal(call_translated_equiv);
        assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
            input_valid(ref_spec, &inp) && inside(shape(out_shape@, inp.dims), coords)
                && local_domains_hold(ref_spec, &inp, old(local_doms)@, locals) implies eval_node(
            ref_spec,
            nodes@,
            &inp,
            coords,
            locals,
            &out,
        ) == eval_node_ideal(
            &graph.calls@[ci as int].spec,
            graph.calls@[ci as int].spec.math.nodes@,
            call_ideal_dims(graph, &inp, ci as int),
            call_ideal_scalars(graph, &inp, ci as int),
            call_ideal_bufs(graph, &eval_graph_ideal(ref_spec, graph, &inp, ci as int), ci as int),
            coords,
            locals,
            &e,
        ) by {
            lemma_eval_node_prefix(ref_spec, n1, nodes@, &inp, coords, locals, nc);
            lemma_eval_node_prefix(ref_spec, n2, nodes@, &inp, coords, locals, nt);
            lemma_eval_node_prefix(ref_spec, pre, nodes@, &inp, coords, locals, ne);
        };
    }
    Ok(out)
}

fn translate_call_reduce(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: usize,
    slot_state: &Vec<Option<SlotExpr>>,
    out_shape: &Vec<Extent>,
    local_doms: &mut Vec<IntDomain>,
    nodes: &mut Vec<Expr>,
    e: ValueId,
    kind: ReduceKind,
    lo: ValueId,
    hi: ValueId,
    body: ValueId,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        translate_pre(ref_spec, graph, ci as int, slot_state@, old(nodes)@),
        before(e, graph.calls@[ci as int].spec.math.nodes@.len() as int),
        graph.calls@[ci as int].spec.math.nodes@[e.node as int] == (Expr::Reduce {
            kind,
            lo,
            hi,
            body,
        }),
        before(lo, e.node as int),
        before(hi, e.node as int),
        before(body, e.node as int),
    ensures
        final(local_doms)@ == old(local_doms)@,
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& call_translated_equiv(
                ref_spec,
                graph,
                ci as int,
                final(nodes)@,
                out_shape@,
                old(local_doms)@,
                e,
                res->Ok_0,
            )
        },
    decreases e.node, 0nat,
{
    let ghost orig = nodes@;
    proof {
        lemma_translate_pre_basics(ref_spec, graph, ci as int, slot_state@, orig);
    }
    let nlo = translate_call_expr(
        ref_spec,
        graph,
        ci,
        slot_state,
        out_shape,
        local_doms,
        nodes,
        lo,
    )?;
    let ghost n1 = nodes@;
    proof {
        lemma_translate_pre_prefix(ref_spec, graph, ci as int, slot_state@, orig, n1);
    }
    let nhi = translate_call_expr(
        ref_spec,
        graph,
        ci,
        slot_state,
        out_shape,
        local_doms,
        nodes,
        hi,
    )?;
    let ghost n2 = nodes@;
    proof {
        lemma_translate_pre_prefix(ref_spec, graph, ci as int, slot_state@, orig, n2);
    }
    let rdom = infer_reduce_bound(ref_spec, nodes, nlo, nhi);
    let ghost dom_g = rdom;
    let ghost orig_doms = local_doms@;
    local_doms.push(rdom);
    let res_body = translate_call_expr(
        ref_spec,
        graph,
        ci,
        slot_state,
        out_shape,
        local_doms,
        nodes,
        body,
    );
    let _ = local_doms.pop();
    assert(local_doms@ =~= orig_doms);
    let nbody = res_body?;
    let ghost pre = nodes@;
    let out = push_node(nodes, Expr::Reduce { kind, lo: nlo, hi: nhi, body: nbody })?;
    proof {
        reveal(call_translated_equiv);
        assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
            input_valid(ref_spec, &inp) && inside(shape(out_shape@, inp.dims), coords)
                && local_domains_hold(ref_spec, &inp, orig_doms, locals) implies eval_node(
            ref_spec,
            nodes@,
            &inp,
            coords,
            locals,
            &out,
        ) == eval_node_ideal(
            &graph.calls@[ci as int].spec,
            graph.calls@[ci as int].spec.math.nodes@,
            call_ideal_dims(graph, &inp, ci as int),
            call_ideal_scalars(graph, &inp, ci as int),
            call_ideal_bufs(graph, &eval_graph_ideal(ref_spec, graph, &inp, ci as int), ci as int),
            coords,
            locals,
            &e,
        ) by {
            let mem = eval_graph_ideal(ref_spec, graph, &inp, ci as int);
            lemma_eval_node_prefix(ref_spec, n1, nodes@, &inp, coords, locals, nlo);
            lemma_eval_node_prefix(ref_spec, n1, n2, &inp, coords, locals, nlo);
            lemma_eval_node_prefix(ref_spec, n2, nodes@, &inp, coords, locals, nhi);
            assert(eval_node(ref_spec, nodes@, &inp, coords, locals, &nlo) == eval_node_ideal(
                &graph.calls@[ci as int].spec,
                graph.calls@[ci as int].spec.math.nodes@,
                call_ideal_dims(graph, &inp, ci as int),
                call_ideal_scalars(graph, &inp, ci as int),
                call_ideal_bufs(graph, &mem, ci as int),
                coords,
                locals,
                &lo,
            ));
            assert(eval_node(ref_spec, nodes@, &inp, coords, locals, &nhi) == eval_node_ideal(
                &graph.calls@[ci as int].spec,
                graph.calls@[ci as int].spec.math.nodes@,
                call_ideal_dims(graph, &inp, ci as int),
                call_ideal_scalars(graph, &inp, ci as int),
                call_ideal_bufs(graph, &mem, ci as int),
                coords,
                locals,
                &hi,
            ));
            assert(match (
                eval_node(ref_spec, nodes@, &inp, coords, locals, &nlo),
                eval_node(ref_spec, nodes@, &inp, coords, locals, &nhi),
            ) {
                (Value::Int(l), Value::Int(h)) if l < h => forall|k: int|
                    l <= k < h ==> #[trigger] int_domain_holds(
                        ref_spec,
                        &inp,
                        dom_g,
                        Value::Int(k),
                    ),
                _ => true,
            }) by {
                match (
                    eval_node(ref_spec, nodes@, &inp, coords, locals, &nlo),
                    eval_node(ref_spec, nodes@, &inp, coords, locals, &nhi),
                ) {
                    (Value::Int(l), Value::Int(h)) if l < h => {
                        lemma_reduce_bound_at(
                            ref_spec,
                            n2,
                            &inp,
                            coords,
                            locals,
                            nlo,
                            nhi,
                            dom_g,
                            l,
                            h,
                        );
                    },
                    _ => {},
                }
            };
            assert forall|fr: Seq<Value>|
                local_domains_hold(ref_spec, &inp, orig_doms.push(dom_g), fr) implies eval_node(
                ref_spec,
                nodes@,
                &inp,
                coords,
                fr,
                &nbody,
            ) == eval_node_ideal(
                &graph.calls@[ci as int].spec,
                graph.calls@[ci as int].spec.math.nodes@,
                call_ideal_dims(graph, &inp, ci as int),
                call_ideal_scalars(graph, &inp, ci as int),
                call_ideal_bufs(graph, &mem, ci as int),
                coords,
                fr,
                &body,
            ) by {
                lemma_eval_node_prefix(ref_spec, pre, nodes@, &inp, coords, fr, nbody);
            };
            lemma_translate_reduce_pointwise(
                ref_spec,
                graph,
                ci as int,
                nodes@,
                orig_doms,
                dom_g,
                &inp,
                &mem,
                coords,
                locals,
                e,
                kind,
                lo,
                hi,
                body,
                nlo,
                nhi,
                nbody,
                out,
            );
        };
    }
    Ok(out)
}

proof fn lemma_reduce_bound_at(
    ref_spec: &OpSpec,
    n2: Seq<Expr>,
    inp: &InputState,
    coords: Seq<int>,
    locals: Seq<Value>,
    nlo: ValueId,
    nhi: ValueId,
    dom_g: IntDomain,
    l: int,
    h: int,
)
    requires
        input_valid(ref_spec, inp),
        before(nlo, n2.len() as int),
        eval_node(ref_spec, n2, inp, coords, locals, &nlo) == Value::Int(l),
        eval_node(ref_spec, n2, inp, coords, locals, &nhi) == Value::Int(h),
        reduce_bound_sound(ref_spec, n2, nlo, nhi, dom_g),
        n2[nlo.node as int] != (Expr::IntLit { int_val: 0 }) ==> dom_g is Unknown,
    ensures
        forall|k: int| l <= k < h ==> int_domain_holds(ref_spec, inp, dom_g, Value::Int(k)),
{
    reveal(reduce_bound_sound);
    assert forall|k: int| l <= k < h implies int_domain_holds(
        ref_spec,
        inp,
        dom_g,
        Value::Int(k),
    ) by {
        if l != 0 {
            assert(dom_g is Unknown) by {
                match n2[nlo.node as int] {
                    Expr::IntLit { int_val } if int_val == 0 => {
                        assert(l == 0);
                    },
                    _ => {},
                }
            };
        }
    };
}

proof fn lemma_translate_reduce_pointwise(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: int,
    cur: Seq<Expr>,
    orig_doms: Seq<IntDomain>,
    dom_g: IntDomain,
    inp: &InputState,
    mem: &IdealMem,
    coords: Seq<int>,
    locals: Seq<Value>,
    e: ValueId,
    kind: ReduceKind,
    lo: ValueId,
    hi: ValueId,
    body: ValueId,
    nlo: ValueId,
    nhi: ValueId,
    nbody: ValueId,
    out: ValueId,
)
    requires
        0 <= ci < graph.calls@.len(),
        local_domains_hold(ref_spec, inp, orig_doms, locals),
        before(e, graph.calls@[ci].spec.math.nodes@.len() as int),
        graph.calls@[ci].spec.math.nodes@[e.node as int] == (Expr::Reduce { kind, lo, hi, body }),
        before(lo, e.node as int),
        before(hi, e.node as int),
        before(body, e.node as int),
        before(out, cur.len() as int),
        cur[out.node as int] == (Expr::Reduce { kind, lo: nlo, hi: nhi, body: nbody }),
        before(nlo, out.node as int),
        before(nhi, out.node as int),
        before(nbody, out.node as int),
        eval_node(ref_spec, cur, inp, coords, locals, &nlo) == eval_node_ideal(
            &graph.calls@[ci].spec,
            graph.calls@[ci].spec.math.nodes@,
            call_ideal_dims(graph, inp, ci),
            call_ideal_scalars(graph, inp, ci),
            call_ideal_bufs(graph, mem, ci),
            coords,
            locals,
            &lo,
        ),
        eval_node(ref_spec, cur, inp, coords, locals, &nhi) == eval_node_ideal(
            &graph.calls@[ci].spec,
            graph.calls@[ci].spec.math.nodes@,
            call_ideal_dims(graph, inp, ci),
            call_ideal_scalars(graph, inp, ci),
            call_ideal_bufs(graph, mem, ci),
            coords,
            locals,
            &hi,
        ),
        match (
            eval_node(ref_spec, cur, inp, coords, locals, &nlo),
            eval_node(ref_spec, cur, inp, coords, locals, &nhi),
        ) {
            (Value::Int(l), Value::Int(h)) if l < h => forall|k: int|
                l <= k < h ==> #[trigger] int_domain_holds(ref_spec, inp, dom_g, Value::Int(k)),
            _ => true,
        },
        forall|fr: Seq<Value>|
            local_domains_hold(ref_spec, inp, orig_doms.push(dom_g), fr) ==> eval_node(
                ref_spec,
                cur,
                inp,
                coords,
                fr,
                &nbody,
            ) == eval_node_ideal(
                &graph.calls@[ci].spec,
                graph.calls@[ci].spec.math.nodes@,
                call_ideal_dims(graph, inp, ci),
                call_ideal_scalars(graph, inp, ci),
                call_ideal_bufs(graph, mem, ci),
                coords,
                fr,
                &body,
            ),
    ensures
        eval_node(ref_spec, cur, inp, coords, locals, &out) == eval_node_ideal(
            &graph.calls@[ci].spec,
            graph.calls@[ci].spec.math.nodes@,
            call_ideal_dims(graph, inp, ci),
            call_ideal_scalars(graph, inp, ci),
            call_ideal_bufs(graph, mem, ci),
            coords,
            locals,
            &e,
        ),
{
    assert(node_at(cur, out) == Some(Expr::Reduce { kind, lo: nlo, hi: nhi, body: nbody }));
    assert(node_at(graph.calls@[ci].spec.math.nodes@, e) == Some(
        Expr::Reduce { kind, lo, hi, body },
    ));
    match (
        eval_node(ref_spec, cur, inp, coords, locals, &nlo),
        eval_node(ref_spec, cur, inp, coords, locals, &nhi),
    ) {
        (Value::Int(l), Value::Int(h)) if l < h => {
            let ext_doms = orig_doms.push(dom_g);
            let frame0 = seq![Value::Int(l)] + locals;
            assert(local_domains_hold(ref_spec, inp, ext_doms, frame0)) by {
                assert(int_domain_holds(ref_spec, inp, dom_g, Value::Int(l)));
                assert forall|d: int| 0 <= d < ext_doms.len() implies int_domain_holds(
                    ref_spec,
                    inp,
                    #[trigger] ext_doms[ext_doms.len() - 1 - d],
                    frame0[d],
                ) by {
                    if d == 0 {
                        assert(ext_doms[ext_doms.len() - 1] == dom_g);
                    } else {
                        assert(ext_doms[ext_doms.len() - 1 - d] == orig_doms[orig_doms.len() - 1 - (
                        d - 1)]);
                        assert(frame0[d] == locals[d - 1]);
                    }
                };
            };
            let first = eval_node(ref_spec, cur, inp, coords, frame0, &nbody);
            assert(first == eval_node_ideal(
                &graph.calls@[ci].spec,
                graph.calls@[ci].spec.math.nodes@,
                call_ideal_dims(graph, inp, ci),
                call_ideal_scalars(graph, inp, ci),
                call_ideal_bufs(graph, mem, ci),
                coords,
                frame0,
                &body,
            ));
            if value_valid(first) && l + 1 < h {
                lemma_inline_steps(
                    ref_spec,
                    graph,
                    ci,
                    cur,
                    inp,
                    mem,
                    orig_doms,
                    coords,
                    locals,
                    Some(kind),
                    body,
                    nbody,
                    dom_g,
                    l + 1,
                    h,
                    first,
                );
            }
        },
        _ => {},
    }
}

fn translate_call_let(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: usize,
    slot_state: &Vec<Option<SlotExpr>>,
    out_shape: &Vec<Extent>,
    local_doms: &mut Vec<IntDomain>,
    nodes: &mut Vec<Expr>,
    e: ValueId,
    value: ValueId,
    body: ValueId,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        translate_pre(ref_spec, graph, ci as int, slot_state@, old(nodes)@),
        before(e, graph.calls@[ci as int].spec.math.nodes@.len() as int),
        graph.calls@[ci as int].spec.math.nodes@[e.node as int] == (Expr::Let { value, body }),
        before(value, e.node as int),
        before(body, e.node as int),
    ensures
        final(local_doms)@ == old(local_doms)@,
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& call_translated_equiv(
                ref_spec,
                graph,
                ci as int,
                final(nodes)@,
                out_shape@,
                old(local_doms)@,
                e,
                res->Ok_0,
            )
        },
    decreases e.node, 0nat,
{
    let ghost orig = nodes@;
    let nv = translate_call_expr(
        ref_spec,
        graph,
        ci,
        slot_state,
        out_shape,
        local_doms,
        nodes,
        value,
    )?;
    let ghost n1 = nodes@;
    proof {
        lemma_translate_pre_prefix(ref_spec, graph, ci as int, slot_state@, orig, n1);
    }
    let ghost orig_doms = local_doms@;
    local_doms.push(IntDomain::Unknown);
    let res_b = translate_call_expr(
        ref_spec,
        graph,
        ci,
        slot_state,
        out_shape,
        local_doms,
        nodes,
        body,
    );
    let _ = local_doms.pop();
    assert(local_doms@ =~= orig_doms);
    let nb = res_b?;
    let ghost pre = nodes@;
    let out = push_node(nodes, Expr::Let { value: nv, body: nb })?;
    proof {
        reveal(call_translated_equiv);
        assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
            input_valid(ref_spec, &inp) && inside(shape(out_shape@, inp.dims), coords)
                && local_domains_hold(ref_spec, &inp, orig_doms, locals) implies eval_node(
            ref_spec,
            nodes@,
            &inp,
            coords,
            locals,
            &out,
        ) == eval_node_ideal(
            &graph.calls@[ci as int].spec,
            graph.calls@[ci as int].spec.math.nodes@,
            call_ideal_dims(graph, &inp, ci as int),
            call_ideal_scalars(graph, &inp, ci as int),
            call_ideal_bufs(graph, &eval_graph_ideal(ref_spec, graph, &inp, ci as int), ci as int),
            coords,
            locals,
            &e,
        ) by {
            lemma_eval_node_prefix(ref_spec, n1, nodes@, &inp, coords, locals, nv);
            let v = eval_node(ref_spec, nodes@, &inp, coords, locals, &nv);
            if value_valid(v) {
                let ext_doms = orig_doms.push(IntDomain::Unknown);
                let fr = seq![v] + locals;
                assert(local_domains_hold(ref_spec, &inp, ext_doms, fr)) by {
                    assert forall|d: int| 0 <= d < ext_doms.len() implies int_domain_holds(
                        ref_spec,
                        &inp,
                        #[trigger] ext_doms[ext_doms.len() - 1 - d],
                        fr[d],
                    ) by {
                        if d == 0 {
                            assert(ext_doms[ext_doms.len() - 1] == IntDomain::Unknown);
                        } else {
                            assert(ext_doms[ext_doms.len() - 1 - d] == orig_doms[orig_doms.len() - 1
                                - (d - 1)]);
                            assert(fr[d] == locals[d - 1]);
                        }
                    };
                };
                lemma_eval_node_prefix(ref_spec, pre, nodes@, &inp, coords, fr, nb);
            }
        };
    }
    Ok(out)
}

fn translate_call_expr(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: usize,
    slot_state: &Vec<Option<SlotExpr>>,
    out_shape: &Vec<Extent>,
    local_doms: &mut Vec<IntDomain>,
    nodes: &mut Vec<Expr>,
    e: ValueId,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        translate_pre(ref_spec, graph, ci as int, slot_state@, old(nodes)@),
        before(e, graph.calls@[ci as int].spec.math.nodes@.len() as int),
    ensures
        final(local_doms)@ == old(local_doms)@,
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& call_translated_equiv(
                ref_spec,
                graph,
                ci as int,
                final(nodes)@,
                out_shape@,
                old(local_doms)@,
                e,
                res->Ok_0,
            )
        },
    decreases e.node, 1nat,
{
    proof {
        lemma_translate_pre_basics(ref_spec, graph, ci as int, slot_state@, nodes@);
    }
    let op = graph.calls[ci].spec.math.nodes[e.node as usize];
    assert(operands_before(op, e.node as int));
    match op {
        Expr::BoolLit { .. }
        | Expr::IntLit { .. }
        | Expr::RealLit { .. }
        | Expr::Coord { .. }
        | Expr::Local { .. }
        | Expr::Dim { .. }
        | Expr::Scalar { .. } => {
            proof {
                reveal(translate_pre);
            }
            translate_call_leaf(ref_spec, graph, ci, out_shape, local_doms, nodes, e, op)
        },
        Expr::Length { buf, axis } => translate_call_length(
            ref_spec,
            graph,
            ci,
            slot_state,
            out_shape,
            local_doms,
            nodes,
            e,
            buf,
            axis,
        ),
        Expr::Read { buf, index } => translate_call_read(
            ref_spec,
            graph,
            ci,
            slot_state,
            out_shape,
            local_doms,
            nodes,
            e,
            buf,
            index,
        ),
        Expr::Unary { .. } | Expr::Cast { .. } | Expr::Quantize { .. } | Expr::Decode { .. } => {
            translate_call_unary(
                ref_spec,
                graph,
                ci,
                slot_state,
                out_shape,
                local_doms,
                nodes,
                e,
                op,
            )
        },
        Expr::Binary { binary_op, lhs, rhs } => translate_call_binary(
            ref_spec,
            graph,
            ci,
            slot_state,
            out_shape,
            local_doms,
            nodes,
            e,
            binary_op,
            lhs,
            rhs,
        ),
        Expr::If { cond, then_expr, else_expr } => translate_call_if(
            ref_spec,
            graph,
            ci,
            slot_state,
            out_shape,
            local_doms,
            nodes,
            e,
            cond,
            then_expr,
            else_expr,
        ),
        Expr::Reduce { kind, lo, hi, body } => translate_call_reduce(
            ref_spec,
            graph,
            ci,
            slot_state,
            out_shape,
            local_doms,
            nodes,
            e,
            kind,
            lo,
            hi,
            body,
        ),
        Expr::Let { value, body } => translate_call_let(
            ref_spec,
            graph,
            ci,
            slot_state,
            out_shape,
            local_doms,
            nodes,
            e,
            value,
            body,
        ),
        _ => Err(UnsupportedReason::UnsupportedExpr),
    }
}

#[verifier::opaque]
spec fn call_updates_sound(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: int,
    nodes: Seq<Expr>,
    updates: Seq<(usize, SlotExpr)>,
    n_done: int,
) -> bool {
    &&& 0 <= ci < graph.calls@.len()
    &&& 0 <= n_done <= updates.len()
    &&& updates.len() <= graph.calls@[ci].spec.math.outputs@.len()
    &&& forall|k: int|
        0 <= k < n_done ==> {
            let (usid, se) = #[trigger] updates[k];
            let call = &graph.calls@[ci];
            let o = call.spec.math.outputs@[k];
            &&& usid == call.binding.buffers@[o.target as int] as usize
            &&& usid < graph.slots@.len()
            &&& se is Computed
            &&& before(se->Computed_body, nodes.len() as int)
            &&& se->Computed_rank == graph.slots@[usid as int].shape@.len()
            &&& forall|inp: InputState, p: Shape|
                input_valid(ref_spec, &inp) && inside(
                    slot_shape(ref_spec, graph, &inp, usid as int),
                    p,
                ) ==> eval_node(ref_spec, nodes, &inp, p, Seq::empty(), &se->Computed_body)
                    == eval_node_ideal(
                    &call.spec,
                    call.spec.math.nodes@,
                    call_ideal_dims(graph, &inp, ci),
                    call_ideal_scalars(graph, &inp, ci),
                    call_ideal_bufs(graph, &eval_graph_ideal(ref_spec, graph, &inp, ci), ci),
                    p,
                    Seq::empty(),
                    &o.body,
                )
        }
}

proof fn lemma_call_updates_extend(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: int,
    before_nodes: Seq<Expr>,
    after_nodes: Seq<Expr>,
    updates_old: Seq<(usize, SlotExpr)>,
    usid: usize,
    new_body: ValueId,
    rank: usize,
)
    requires
        0 <= ci < graph.calls@.len(),
        graph_well_formed(ref_spec, graph),
        graph_ordered(before_nodes),
        graph_ordered(after_nodes),
        before_nodes.len() <= after_nodes.len(),
        forall|i: int| 0 <= i < before_nodes.len() ==> after_nodes[i] == before_nodes[i],
        call_updates_sound(
            ref_spec,
            graph,
            ci,
            before_nodes,
            updates_old,
            updates_old.len() as int,
        ),
        updates_old.len() < graph.calls@[ci].spec.math.outputs@.len(),
        usid
            == graph.calls@[ci].binding.buffers@[graph.calls@[ci].spec.math.outputs@[updates_old.len() as int].target as int] as usize,
        usid < graph.slots@.len(),
        before(new_body, after_nodes.len() as int),
        rank == graph.slots@[usid as int].shape@.len(),
        call_translated_equiv(
            ref_spec,
            graph,
            ci,
            after_nodes,
            graph.slots@[usid as int].shape@,
            Seq::empty(),
            graph.calls@[ci].spec.math.outputs@[updates_old.len() as int].body,
            new_body,
        ),
    ensures
        call_updates_sound(
            ref_spec,
            graph,
            ci,
            after_nodes,
            updates_old.push((usid, SlotExpr::Computed { body: new_body, rank })),
            (updates_old.len() + 1) as int,
        ),
{
    reveal(call_updates_sound);
    reveal(call_translated_equiv);
    let call = &graph.calls@[ci];
    let oi = updates_old.len() as int;
    let upd = updates_old.push((usid, SlotExpr::Computed { body: new_body, rank }));
    assert forall|k: int| 0 <= k < oi + 1 implies {
        let (sid_k, se_k) = #[trigger] upd[k];
        let o_k = call.spec.math.outputs@[k];
        &&& sid_k == call.binding.buffers@[o_k.target as int] as usize
        &&& sid_k < graph.slots@.len()
        &&& se_k is Computed
        &&& before(se_k->Computed_body, after_nodes.len() as int)
        &&& se_k->Computed_rank == graph.slots@[sid_k as int].shape@.len()
        &&& forall|inp: InputState, p: Shape|
            input_valid(ref_spec, &inp) && inside(
                slot_shape(ref_spec, graph, &inp, sid_k as int),
                p,
            ) ==> eval_node(ref_spec, after_nodes, &inp, p, Seq::empty(), &se_k->Computed_body)
                == eval_node_ideal(
                &call.spec,
                call.spec.math.nodes@,
                call_ideal_dims(graph, &inp, ci),
                call_ideal_scalars(graph, &inp, ci),
                call_ideal_bufs(graph, &eval_graph_ideal(ref_spec, graph, &inp, ci), ci),
                p,
                Seq::empty(),
                &o_k.body,
            )
    } by {
        if k < oi {
            let (sid_k, se_k) = updates_old[k];
            assert(upd[k] == updates_old[k]);
            assert forall|inp: InputState, p: Shape|
                input_valid(ref_spec, &inp) && inside(
                    slot_shape(ref_spec, graph, &inp, sid_k as int),
                    p,
                ) implies eval_node(
                ref_spec,
                after_nodes,
                &inp,
                p,
                Seq::empty(),
                &se_k->Computed_body,
            ) == eval_node(ref_spec, before_nodes, &inp, p, Seq::empty(), &se_k->Computed_body) by {
                lemma_eval_node_prefix(
                    ref_spec,
                    before_nodes,
                    after_nodes,
                    &inp,
                    p,
                    Seq::empty(),
                    se_k->Computed_body,
                );
            };
        } else {
            assert(upd[oi] == (usid, SlotExpr::Computed { body: new_body, rank }));
            assert forall|inp: InputState, p: Shape|
                input_valid(ref_spec, &inp) && inside(
                    slot_shape(ref_spec, graph, &inp, usid as int),
                    p,
                ) implies eval_node(ref_spec, after_nodes, &inp, p, Seq::empty(), &new_body)
                == eval_node_ideal(
                &call.spec,
                call.spec.math.nodes@,
                call_ideal_dims(graph, &inp, ci),
                call_ideal_scalars(graph, &inp, ci),
                call_ideal_bufs(graph, &eval_graph_ideal(ref_spec, graph, &inp, ci), ci),
                p,
                Seq::empty(),
                &call.spec.math.outputs@[oi].body,
            ) by {
                assert(local_domains_hold(ref_spec, &inp, Seq::empty(), Seq::empty()));
            };
        }
    };
}

fn translate_call_outputs(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: usize,
    slot_state: &Vec<Option<SlotExpr>>,
    nodes: &mut Vec<Expr>,
) -> (res: Result<Vec<(usize, SlotExpr)>, UnsupportedReason>)
    requires
        translate_pre(ref_spec, graph, ci as int, slot_state@, old(nodes)@),
    ensures
        res is Ok ==> {
            &&& translate_pre(ref_spec, graph, ci as int, slot_state@, final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& res->Ok_0@.len() == graph.calls@[ci as int].spec.math.outputs@.len()
            &&& call_updates_sound(
                ref_spec,
                graph,
                ci as int,
                final(nodes)@,
                res->Ok_0@,
                res->Ok_0@.len() as int,
            )
        },
{
    proof {
        lemma_translate_pre_basics(ref_spec, graph, ci as int, slot_state@, nodes@);
        reveal(call_updates_sound);
    }
    let call = &graph.calls[ci];
    let bnd = &call.binding;
    let ghost pre_nodes = nodes@;
    let mut updates: Vec<(usize, SlotExpr)> = Vec::with_capacity(call.spec.math.outputs.len());
    let mut local_doms: Vec<IntDomain> = Vec::new();
    let mut oi = 0;
    while oi < call.spec.math.outputs.len()
        invariant
            translate_pre(ref_spec, graph, ci as int, slot_state@, nodes@),
            ci < graph.calls.len(),
            call == &graph.calls@[ci as int],
            bnd == &call.binding,
            call_well_formed(ref_spec, graph, ci as int),
            pre_nodes.len() <= nodes@.len(),
            forall|k: int| 0 <= k < pre_nodes.len() ==> nodes@[k] == pre_nodes[k],
            local_doms@.len() == 0,
            oi <= call.spec.math.outputs.len(),
            updates.len() == oi,
            call_updates_sound(ref_spec, graph, ci as int, nodes@, updates@, oi as int),
        decreases call.spec.math.outputs.len() - oi,
    {
        let o = &call.spec.math.outputs[oi];
        assert(output_def_well_formed(&call.spec, o.target, &o.body));
        let target_sid = bnd.buffers[o.target as usize] as usize;
        let ghost before_oi = nodes@;
        let new_body = translate_call_expr(
            ref_spec,
            graph,
            ci,
            slot_state,
            &graph.slots[target_sid].shape,
            &mut local_doms,
            nodes,
            o.body,
        )?;
        let rank = graph.slots[target_sid].shape.len();
        proof {
            assert(local_doms@ =~= Seq::<IntDomain>::empty());
            lemma_translate_pre_basics(ref_spec, graph, ci as int, slot_state@, before_oi);
            lemma_translate_pre_prefix(ref_spec, graph, ci as int, slot_state@, before_oi, nodes@);
            lemma_call_updates_extend(
                ref_spec,
                graph,
                ci as int,
                before_oi,
                nodes@,
                updates@,
                target_sid,
                new_body,
                rank,
            );
        }
        updates.push((target_sid, SlotExpr::Computed { body: new_body, rank }));
        oi += 1;
    }
    Ok(updates)
}

/// Inline the full candidate call sequence into a single reference-level DAG.
pub(crate) fn inline_graph_ideal(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    layout: &GraphLayout,
) -> (out: InlineOutcome)
    requires
        graph_well_formed(ref_spec, graph),
        layout.valid(ref_spec, graph),
    ensures
        out is Composed ==> out->Composed_0.matches_ideal(ref_spec, graph),
        out is Violation ==> !graph_ideal_satisfied(ref_spec, graph),
{
    if ref_spec.domain.dims.len() > u32::MAX as usize {
        return InlineOutcome::Unsupported(UnsupportedReason::ArithmeticOverflow);
    }
    let mut s_chk = 0;
    while s_chk < graph.slots.len()
        invariant
            well_formed(ref_spec),
            ref_spec.domain.dims@.len() <= u32::MAX,
            s_chk <= graph.slots.len(),
            forall|sid: int, inp: InputState|
                0 <= sid < s_chk && input_valid(ref_spec, &inp) ==> positive(
                    #[trigger] shape(graph.slots@[sid].shape@, inp.dims),
                ),
        decreases graph.slots.len() - s_chk,
    {
        if !check_shape_positive(ref_spec, &graph.slots[s_chk].shape) {
            return InlineOutcome::Unsupported(UnsupportedReason::NonConstExtent);
        }
        s_chk += 1;
    }

    let mut nodes: Vec<Expr> = Vec::new();
    let mut slot_state: Vec<Option<SlotExpr>> = Vec::with_capacity(graph.slots.len());
    let mut sid = 0;
    while sid < graph.slots.len()
        invariant
            graph_well_formed(ref_spec, graph),
            nodes@.len() == 0,
            sid <= graph.slots.len(),
            slot_state.len() == sid,
            forall|j: int|
                0 <= j < sid ==> match #[trigger] slot_state@[j] {
                    Some(SlotExpr::Computed { body, .. }) => before(body, nodes@.len() as int),
                    _ => true,
                },
            forall|j: int, inp: InputState|
                0 <= j < sid && input_valid(ref_spec, &inp) ==> slot_expr_matches_ideal(
                    ref_spec,
                    nodes@,
                    &inp,
                    slot_state@[j],
                    (init_ideal_mem(ref_spec, graph, &inp).tensors)(j as u32),
                    (init_ideal_mem(ref_spec, graph, &inp).init)(j as u32),
                    #[trigger] slot_shape(ref_spec, graph, &inp, j),
                ),
        decreases graph.slots.len() - sid,
    {
        let sl = &graph.slots[sid];
        assert(slot_well_formed(ref_spec, graph, sid as int));
        let init_se = match sl.kind {
            SlotKind::ExternalIn { ref_buf } | SlotKind::State { ref_buf } => {
                proof {
                    assert forall|inp: InputState| input_valid(ref_spec, &inp) implies {
                        let t = decode_ideal_tensor(sl.dtype, (inp.tensors)(ref_buf));
                        t.dims == slot_shape(ref_spec, graph, &inp, sid as int) && t.defined
                    } by {
                        assert(buffer_input_ok(ref_spec, &inp, ref_buf as int));
                        lemma_shape_eq(
                            sl.shape@,
                            ref_spec.domain.buffers@[ref_buf as int].shape@,
                            inp.dims,
                        );
                    };
                }
                Some(SlotExpr::External { ref_buf, rank: sl.shape.len() })
            },
            SlotKind::ExternalOut { .. } | SlotKind::Intermediate => None,
        };
        slot_state.push(init_se);
        sid += 1;
    }

    proof {
        reveal(slots_match_ideal_mem);
    }
    let mut ci = 0;
    while ci < graph.calls.len()
        invariant
            graph_well_formed(ref_spec, graph),
            ref_spec.domain.dims@.len() <= u32::MAX,
            layout.valid(ref_spec, graph),
            graph_ordered(nodes@),
            slot_state.len() == graph.slots.len(),
            ci <= graph.calls.len(),
            forall|s: int|
                0 <= s < slot_state@.len() ==> match #[trigger] slot_state@[s] {
                    Some(SlotExpr::Computed { body, .. }) => before(body, nodes@.len() as int),
                    _ => true,
                },
            forall|s: int, inp: InputState|
                0 <= s < graph.slots@.len() && input_valid(ref_spec, &inp) ==> positive(
                    #[trigger] shape(graph.slots@[s].shape@, inp.dims),
                ),
            forall|inp: InputState|
                input_valid(ref_spec, &inp) ==> {
                    &&& forall|k: int|
                        0 <= k < ci ==> call_ideal_inputs_ready(
                            graph,
                            &eval_graph_ideal(ref_spec, graph, &inp, k),
                            k,
                        )
                    &&& slots_match_ideal_mem(
                        ref_spec,
                        graph,
                        nodes@,
                        &inp,
                        slot_state@,
                        &eval_graph_ideal(ref_spec, graph, &inp, ci as int),
                    )
                },
        decreases graph.calls.len() - ci,
    {
        let call = &graph.calls[ci];
        let bnd = &call.binding;
        assert(call_well_formed(ref_spec, graph, ci as int));
        let mut bi = 0;
        while bi < bnd.buffers.len()
            invariant
                graph_well_formed(ref_spec, graph),
                ci < graph.calls.len(),
                call == &graph.calls@[ci as int],
                bnd == &call.binding,
                call_well_formed(ref_spec, graph, ci as int),
                slot_state.len() == graph.slots.len(),
                bi <= bnd.buffers.len(),
                forall|inp: InputState|
                    input_valid(ref_spec, &inp) ==> slots_match_ideal_mem(
                        ref_spec,
                        graph,
                        nodes@,
                        &inp,
                        slot_state@,
                        &eval_graph_ideal(ref_spec, graph, &inp, ci as int),
                    ),
                forall|j: int|
                    0 <= j < bi && readable_buffer(&call.spec, j) ==> (
                    #[trigger] slot_state@[bnd.buffers@[j] as int]) is Some,
            decreases bnd.buffers.len() - bi,
        {
            if matches!(call.spec.effects.access[bi], Access::In | Access::InOut) {
                let target_sid = bnd.buffers[bi];
                if slot_state[target_sid as usize].is_none() {
                    proof {
                        reveal(slots_match_ideal_mem);
                        if graph_ideal_satisfied(ref_spec, graph) {
                            assert(input_domain_nonempty(ref_spec));
                            let inp = choose|inp: InputState|
                                domain_assumptions(ref_spec, &inp) && constraints_hold(
                                    ref_spec,
                                    &inp,
                                );
                            assert(input_valid(ref_spec, &inp));
                            let mem = eval_graph_ideal(ref_spec, graph, &inp, ci as int);
                            assert(slots_match_ideal_mem(
                                ref_spec,
                                graph,
                                nodes@,
                                &inp,
                                slot_state@,
                                &mem,
                            ));
                            assert(slot_expr_matches_ideal(
                                ref_spec,
                                nodes@,
                                &inp,
                                slot_state@[target_sid as int],
                                (mem.tensors)(target_sid),
                                (mem.init)(target_sid),
                                slot_shape(ref_spec, graph, &inp, target_sid as int),
                            ));
                            assert(!(mem.init)(target_sid));
                            assert(0 <= ci < graph.calls@.len());
                            assert(readable_buffer(&call.spec, bi as int));
                            assert(!call_ideal_inputs_ready(graph, &mem, ci as int));
                            assert(false);
                        }
                    }
                    return InlineOutcome::Violation(
                        GraphViolation::UninitializedRead {
                            call: ci,
                            local_buf: bi as u32,
                            slot: target_sid,
                        },
                    );
                }
            }
            bi += 1;
        }
        proof {
            reveal(translate_pre);
        }
        let updates = match translate_call_outputs(ref_spec, graph, ci, &slot_state, &mut nodes) {
            Ok(u) => u,
            Err(reason) => return InlineOutcome::Unsupported(reason),
        };
        proof {
            reveal(translate_pre);
            reveal(call_updates_sound);
        }
        let ghost old_slot_state = slot_state@;
        let mut ui = 0;
        while ui < updates.len()
            invariant
                graph_well_formed(ref_spec, graph),
                ci < graph.calls.len(),
                call == &graph.calls@[ci as int],
                bnd == &call.binding,
                call_well_formed(ref_spec, graph, ci as int),
                updates.len() == call.spec.math.outputs.len(),
                slot_state.len() == graph.slots.len(),
                old_slot_state.len() == graph.slots.len(),
                ui <= updates.len(),
                call_updates_sound(
                    ref_spec,
                    graph,
                    ci as int,
                    nodes@,
                    updates@,
                    updates@.len() as int,
                ),
                forall|s: int|
                    0 <= s < old_slot_state.len() ==> match #[trigger] old_slot_state[s] {
                        Some(SlotExpr::Computed { body, .. }) => before(body, nodes@.len() as int),
                        _ => true,
                    },
                forall|s: int|
                    0 <= s < slot_state@.len() ==> match #[trigger] slot_state@[s] {
                        Some(SlotExpr::Computed { body, .. }) => before(body, nodes@.len() as int),
                        _ => true,
                    },
                forall|k: int|
                    0 <= k < ui ==> slot_state@[#[trigger] updates@[k].0 as int] == Some(
                        updates@[k].1,
                    ),
                forall|s: int|
                    0 <= s < graph.slots@.len() && (forall|k: int|
                        0 <= k < ui ==> (#[trigger] updates@[k]).0 != s)
                        ==> #[trigger] slot_state@[s] == old_slot_state[s],
            decreases updates.len() - ui,
        {
            proof {
                reveal(call_updates_sound);
            }
            let (usid, se) = updates[ui];
            slot_state[usid] = Some(se);
            proof {
                assert forall|k: int|
                    0 <= k < ui + 1 implies slot_state@[#[trigger] updates@[k].0 as int] == Some(
                    updates@[k].1,
                ) by {
                    if k < ui {
                        let t1 = call.spec.math.outputs@[k].target as int;
                        let t2 = call.spec.math.outputs@[ui as int].target as int;
                        assert(output_def_well_formed(
                            &call.spec,
                            call.spec.math.outputs@[k].target,
                            &call.spec.math.outputs@[k].body,
                        ));
                        assert(output_def_well_formed(
                            &call.spec,
                            call.spec.math.outputs@[ui as int].target,
                            &call.spec.math.outputs@[ui as int].body,
                        ));
                        assert(t1 != t2);
                        assert(out_or_inout_at(&call.spec, t1));
                        assert(out_or_inout_at(&call.spec, t2));
                        assert(bnd.buffers@[t1] != bnd.buffers@[t2]);
                        assert(updates@[k].0 != usid);
                    }
                };
            }
            ui += 1;
        }
        proof {
            reveal(slots_match_ideal_mem);
            reveal(call_updates_sound);
            assert forall|inp: InputState| input_valid(ref_spec, &inp) implies {
                &&& call_ideal_inputs_ready(
                    graph,
                    &eval_graph_ideal(ref_spec, graph, &inp, ci as int),
                    ci as int,
                )
                &&& slots_match_ideal_mem(
                    ref_spec,
                    graph,
                    nodes@,
                    &inp,
                    slot_state@,
                    &eval_graph_ideal(ref_spec, graph, &inp, (ci + 1) as int),
                )
            } by {
                let prev = eval_graph_ideal(ref_spec, graph, &inp, ci as int);
                let next = eval_graph_ideal(ref_spec, graph, &inp, (ci + 1) as int);
                assert(next == apply_call_ideal(ref_spec, graph, &inp, &prev, ci as int));
                assert forall|j: int|
                    0 <= j < bnd.buffers@.len() && readable_buffer(&call.spec, j) implies (
                prev.init)(#[trigger] bnd.buffers@[j]) by {
                    let s = bnd.buffers@[j] as int;
                    assert(slot_expr_matches_ideal(
                        ref_spec,
                        nodes@,
                        &inp,
                        old_slot_state[s],
                        (prev.tensors)(s as u32),
                        (prev.init)(s as u32),
                        slot_shape(ref_spec, graph, &inp, s),
                    ));
                };
                assert forall|s: int| 0 <= s < graph.slots@.len() implies slot_expr_matches_ideal(
                    ref_spec,
                    nodes@,
                    &inp,
                    #[trigger] slot_state@[s],
                    (next.tensors)(s as u32),
                    (next.init)(s as u32),
                    slot_shape(ref_spec, graph, &inp, s),
                ) by {
                    match call_writes_slot(call, s as u32) {
                        Some(ko) => {
                            assert(0 <= ko < updates@.len());
                            assert(updates@[ko].0 == s as usize);
                            assert(slot_state@[s] == Some(updates@[ko].1));
                        },
                        None => {
                            assert forall|k: int| 0 <= k < updates@.len() implies (
                            #[trigger] updates@[k]).0 != s by {
                                let o_k = call.spec.math.outputs@[k];
                                assert(bnd.buffers@[o_k.target as int] != s as u32);
                            };
                            assert(slot_state@[s] == old_slot_state[s]);
                            assert(slot_expr_matches_ideal(
                                ref_spec,
                                nodes@,
                                &inp,
                                old_slot_state[s],
                                (prev.tensors)(s as u32),
                                (prev.init)(s as u32),
                                slot_shape(ref_spec, graph, &inp, s),
                            ));
                        },
                    }
                };
            };
        }
        ci += 1;
    }

    InlineOutcome::Composed(ComposedGraph { nodes, final_slots: slot_state })
}

// ============================================================================
// Verified Symbolic Equivalence (`check_expr_equiv`) & Exact Dependency Diff
// ============================================================================
fn binary_op_eq(a: BinaryOp, b: BinaryOp) -> (eq: bool)
    ensures
        eq == (a == b),
{
    matches!(
        (a, b),
        (BinaryOp::Add, BinaryOp::Add)
            | (BinaryOp::Sub, BinaryOp::Sub)
            | (BinaryOp::Mul, BinaryOp::Mul)
            | (BinaryOp::Div, BinaryOp::Div)
            | (BinaryOp::FloorDiv, BinaryOp::FloorDiv)
            | (BinaryOp::Mod, BinaryOp::Mod)
            | (BinaryOp::Min, BinaryOp::Min)
            | (BinaryOp::Max, BinaryOp::Max)
            | (BinaryOp::Eq, BinaryOp::Eq)
            | (BinaryOp::Ne, BinaryOp::Ne)
            | (BinaryOp::Lt, BinaryOp::Lt)
            | (BinaryOp::Gt, BinaryOp::Gt)
            | (BinaryOp::Le, BinaryOp::Le)
            | (BinaryOp::Ge, BinaryOp::Ge)
            | (BinaryOp::And, BinaryOp::And)
            | (BinaryOp::Or, BinaryOp::Or)
    )
}

fn unary_op_eq(a: UnaryOp, b: UnaryOp) -> (eq: bool)
    ensures
        eq == (a == b),
{
    matches!(
        (a, b),
        (UnaryOp::Neg, UnaryOp::Neg)
            | (UnaryOp::Abs, UnaryOp::Abs)
            | (UnaryOp::Not, UnaryOp::Not)
            | (UnaryOp::ToReal, UnaryOp::ToReal)
            | (UnaryOp::ToInt, UnaryOp::ToInt)
            | (UnaryOp::Floor, UnaryOp::Floor)
            | (UnaryOp::Sqrt, UnaryOp::Sqrt)
            | (UnaryOp::Rsqrt, UnaryOp::Rsqrt)
            | (UnaryOp::Exp, UnaryOp::Exp)
            | (UnaryOp::Log, UnaryOp::Log)
            | (UnaryOp::Tanh, UnaryOp::Tanh)
            | (UnaryOp::Silu, UnaryOp::Silu)
            | (UnaryOp::Gelu, UnaryOp::Gelu)
            | (UnaryOp::Sigmoid, UnaryOp::Sigmoid)
            | (UnaryOp::Sin, UnaryOp::Sin)
            | (UnaryOp::Cos, UnaryOp::Cos)
    )
}

fn reduce_kind_eq(a: ReduceKind, b: ReduceKind) -> (eq: bool)
    ensures
        eq == (a == b),
{
    matches!(
        (a, b),
        (ReduceKind::Sum, ReduceKind::Sum)
            | (ReduceKind::Product, ReduceKind::Product)
            | (ReduceKind::Max, ReduceKind::Max)
            | (ReduceKind::Min, ReduceKind::Min)
            | (ReduceKind::All, ReduceKind::All)
            | (ReduceKind::Any, ReduceKind::Any)
    )
}

proof fn lemma_cut_add_comm_uncond(x: Cut, y: Cut)
    ensures
        x.add(y) == y.add(x),
{
    reveal(Cut::add);
    assert(x.add(y).lower =~= y.add(x).lower) by {
        assert forall|q: real| x.add(y).lower.contains(q) == y.add(x).lower.contains(q) by {
            if x.add(y).lower.contains(q) {
                let (a, b) = choose|a: real, b: real| #[trigger]
                    x.above(a) && #[trigger] y.above(b) && q < a + b;
                assert(y.above(b) && x.above(a) && q < b + a);
            }
            if y.add(x).lower.contains(q) {
                let (b, a) = choose|b: real, a: real| #[trigger]
                    y.above(b) && #[trigger] x.above(a) && q < b + a;
                assert(x.above(a) && y.above(b) && q < a + b);
            }
        };
    };
}

proof fn lemma_cut_product_comm_uncond(x: Cut, y: Cut)
    ensures
        x.product(y) == y.product(x),
{
    reveal(Cut::product);
    assert(x.product(y).lower =~= y.product(x).lower) by {
        assert forall|q: real| x.product(y).lower.contains(q) == y.product(x).lower.contains(q) by {
            if q >= 0real {
                if x.product(y).lower.contains(q) {
                    let (a, b) = choose|a: real, b: real|
                        0real < a && 0real < b && #[trigger] x.above(a) && #[trigger] y.above(b)
                            && q < a * b;
                    assert(a * b == b * a) by (nonlinear_arith);
                    assert(0real < b && 0real < a && y.above(b) && x.above(a) && q < b * a);
                }
                if y.product(x).lower.contains(q) {
                    let (b, a) = choose|b: real, a: real|
                        0real < b && 0real < a && #[trigger] y.above(b) && #[trigger] x.above(a)
                            && q < b * a;
                    assert(b * a == a * b) by (nonlinear_arith);
                    assert(0real < a && 0real < b && x.above(a) && y.above(b) && q < a * b);
                }
            }
        };
    };
}

proof fn lemma_cut_mul_comm_uncond(x: Cut, y: Cut)
    ensures
        x.mul(y) == y.mul(x),
{
    reveal(Cut::mul);
    if x.nonnegative() {
        if y.nonnegative() {
            lemma_cut_product_comm_uncond(x, y);
        } else {
            lemma_cut_product_comm_uncond(x, y.neg());
        }
    } else if y.nonnegative() {
        lemma_cut_product_comm_uncond(x.neg(), y);
    } else {
        lemma_cut_product_comm_uncond(x.neg(), y.neg());
    }
}

proof fn lemma_eval_binary_comm(op: BinaryOp, a: Value, b: Value)
    requires
        matches!(op, BinaryOp::Add | BinaryOp::Mul),
    ensures
        eval_binary(op, a, b) == eval_binary(op, b, a),
{
    match op {
        BinaryOp::Add => match (a, b) {
            (Value::Int(_), Value::Int(_)) => {},
            (Value::Real(x), Value::Real(y)) => {
                assert(x.plus(y) == y.plus(x));
            },
            _ => match (Quantity::read(a), Quantity::read(b)) {
                (Some(qa), Some(qb)) => {
                    lemma_cut_add_comm_uncond(qa.x, qb.x);
                    lemma_cut_add_comm_uncond(qa.mag, qb.mag);
                },
                _ => {},
            },
        },
        BinaryOp::Mul => match (a, b) {
            (Value::Int(x), Value::Int(y)) => {
                lemma_mul_is_commutative(x, y);
            },
            (Value::Real(x), Value::Real(y)) => {
                assert(x.x * y.x == y.x * x.x && x.mag * y.mag == y.mag * x.mag)
                    by (nonlinear_arith);
                assert(x.times(y) == y.times(x));
            },
            _ => match (Quantity::read(a), Quantity::read(b)) {
                (Some(qa), Some(qb)) => {
                    lemma_cut_mul_comm_uncond(qa.x, qb.x);
                    lemma_cut_mul_comm_uncond(qa.mag, qb.mag);
                },
                _ => {},
            },
        },
        _ => {},
    }
}

proof fn lemma_dy_eq_real(a: CoreDy, b: CoreDy)
    requires
        crate::numerics::rat_eq(crate::numerics::dy_to_rat(a), crate::numerics::dy_to_rat(b)),
    ensures
        real_dy(a) == real_dy(b),
{
    lemma_dy_to_rat_wf(a);
    lemma_dy_to_rat_wf(b);
    let ra = crate::numerics::dy_to_rat(a);
    let rb = crate::numerics::dy_to_rat(b);
    number_proofs::lemma_rat_defs(ra, rb);
    assert((ra.num * (rb.den as int)) as real == (rb.num * (ra.den as int)) as real);
    assert((ra.num as real) / (ra.den as real) == (rb.num as real) / (rb.den as real))
        by (nonlinear_arith)
        requires
            ra.den > 0,
            rb.den > 0,
            ra.num * (rb.den as int) == rb.num * (ra.den as int),
    ;
}

proof fn lemma_equiv_steps(
    ref_spec: &OpSpec,
    n1: Seq<Expr>,
    n2: Seq<Expr>,
    inp: &InputState,
    coords: Seq<int>,
    locals: Seq<Value>,
    reduction: Option<ReduceKind>,
    s1: ValueId,
    s2: ValueId,
    i: int,
    hi: int,
    acc: Value,
)
    requires
        forall|fr: Seq<Value>| #[trigger]
            eval_node(ref_spec, n1, inp, coords, fr, &s1) == eval_node(
                ref_spec,
                n2,
                inp,
                coords,
                fr,
                &s2,
            ),
    ensures
        eval_steps(ref_spec, n1, inp, coords, locals, reduction, s1, i, hi, acc) == eval_steps(
            ref_spec,
            n2,
            inp,
            coords,
            locals,
            reduction,
            s2,
            i,
            hi,
            acc,
        ),
    decreases
            if hi > i {
                hi - i
            } else {
                0int
            },
{
    if i < hi {
        let frame = match reduction {
            Some(_) => seq![Value::Int(i)] + locals,
            None => seq![Value::Int(i), acc] + locals,
        };
        let term = eval_node(ref_spec, n1, inp, coords, frame, &s1);
        if value_valid(term) {
            let next = match reduction {
                Some(kind) => combine_reduce(kind, acc, term),
                None => term,
            };
            if value_valid(next) {
                lemma_equiv_steps(
                    ref_spec,
                    n1,
                    n2,
                    inp,
                    coords,
                    locals,
                    reduction,
                    s1,
                    s2,
                    i + 1,
                    hi,
                    next,
                );
            }
        }
    }
}

#[verifier::opaque]
pub(crate) open spec fn exprs_sem_equiv(
    ref_spec: &OpSpec,
    n1: Seq<Expr>,
    n2: Seq<Expr>,
    e1: ValueId,
    e2: ValueId,
) -> bool {
    forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
        input_valid(ref_spec, &inp) ==> eval_node(ref_spec, n1, &inp, coords, locals, &e1)
            == eval_node(ref_spec, n2, &inp, coords, locals, &e2)
}

fn check_length_int_equiv(ref_spec: &OpSpec, buf: u32, axis: u32, int_val: i64) -> (ok: bool)
    requires
        well_formed(ref_spec),
    ensures
        ok ==> (buf as int) < ref_spec.domain.buffers@.len() && (axis as int)
            < ref_spec.domain.buffers@[buf as int].shape@.len() && forall|inp: InputState|
            input_valid(ref_spec, &inp) ==> shape(
                ref_spec.domain.buffers@[buf as int].shape@,
                inp.dims,
            )[axis as int] == int_val as int,
{
    let b = buf as usize;
    let a = axis as usize;
    if b < ref_spec.domain.buffers.len() && a < ref_spec.domain.buffers[b].shape.len() {
        match ref_spec.domain.buffers[b].shape[a] {
            Extent::Const { val } => int_val >= 0 && (int_val as u64) == val,
            _ => false,
        }
    } else {
        false
    }
}

fn check_length_dim_equiv(ref_spec: &OpSpec, buf: u32, axis: u32, dim_id: u32) -> (ok: bool)
    requires
        well_formed(ref_spec),
    ensures
        ok ==> (buf as int) < ref_spec.domain.buffers@.len() && (axis as int)
            < ref_spec.domain.buffers@[buf as int].shape@.len() && (dim_id as int)
            < ref_spec.domain.dims@.len() && forall|inp: InputState|
            input_valid(ref_spec, &inp) ==> shape(
                ref_spec.domain.buffers@[buf as int].shape@,
                inp.dims,
            )[axis as int] == (inp.dims)(dim_id),
{
    let b = buf as usize;
    let a = axis as usize;
    if b < ref_spec.domain.buffers.len() && a < ref_spec.domain.buffers[b].shape.len() {
        match ref_spec.domain.buffers[b].shape[a] {
            Extent::Dim { dim_id: d } => d == dim_id && (dim_id as usize)
                < ref_spec.domain.dims.len(),
            _ => false,
        }
    } else {
        false
    }
}

fn check_expr_equiv_leaf(
    ref_spec: &OpSpec,
    n1: &Vec<Expr>,
    n2: &Vec<Expr>,
    e1: ValueId,
    e2: ValueId,
    op1: Expr,
    op2: Expr,
) -> (eq: bool)
    requires
        well_formed(ref_spec),
        graph_ordered(n1@),
        graph_ordered(n2@),
        before(e1, n1@.len() as int),
        before(e2, n2@.len() as int),
        n1@[e1.node as int] == op1,
        n2@[e2.node as int] == op2,
    ensures
        eq ==> exprs_sem_equiv(ref_spec, n1@, n2@, e1, e2),
{
    let eq = match (op1, op2) {
        (Expr::BoolLit { bool_val: a }, Expr::BoolLit { bool_val: b }) => a == b,
        (Expr::IntLit { int_val: a }, Expr::IntLit { int_val: b }) => a == b,
        (Expr::RealLit { real_val: a }, Expr::RealLit { real_val: b }) => {
            if dy_cmp(a, b) == 0 {
                proof {
                    lemma_dy_eq_real(a, b);
                }
                true
            } else {
                false
            }
        },
        (Expr::Dim { id: a }, Expr::Dim { id: b }) => a == b,
        (Expr::Scalar { id: a }, Expr::Scalar { id: b }) => a == b,
        (Expr::Coord { axis: a }, Expr::Coord { axis: b }) => a == b,
        (Expr::Local { depth: a }, Expr::Local { depth: b }) => a == b,
        (Expr::Length { buf: b1, axis: a1 }, Expr::Length { buf: b2, axis: a2 }) => {
            if b1 == b2 && a1 == a2 {
                true
            } else {
                let bi1 = b1 as usize;
                let ax1 = a1 as usize;
                let bi2 = b2 as usize;
                let ax2 = a2 as usize;
                if bi1 < ref_spec.domain.buffers.len() && bi2 < ref_spec.domain.buffers.len() && ax1
                    < ref_spec.domain.buffers[bi1].shape.len() && ax2
                    < ref_spec.domain.buffers[bi2].shape.len() && check_extent_eq(
                    &ref_spec.domain.buffers[bi1].shape[ax1],
                    &ref_spec.domain.buffers[bi2].shape[ax2],
                ) {
                    proof {
                        assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                            input_valid(ref_spec, &inp) implies eval_node(
                            ref_spec,
                            n1@,
                            &inp,
                            coords,
                            locals,
                            &e1,
                        ) == eval_node(ref_spec, n2@, &inp, coords, locals, &e2) by {
                            lemma_extent_eq(
                                ref_spec.domain.buffers@[bi1 as int].shape@[ax1 as int],
                                ref_spec.domain.buffers@[bi2 as int].shape@[ax2 as int],
                                inp.dims,
                            );
                        };
                    }
                    true
                } else {
                    false
                }
            }
        },
        (Expr::Length { buf, axis }, Expr::IntLit { int_val })
        | (Expr::IntLit { int_val }, Expr::Length { buf, axis }) => check_length_int_equiv(
            ref_spec,
            buf,
            axis,
            int_val,
        ),
        (Expr::Length { buf, axis }, Expr::Dim { id })
        | (Expr::Dim { id }, Expr::Length { buf, axis }) => check_length_dim_equiv(
            ref_spec,
            buf,
            axis,
            id,
        ),
        _ => false,
    };
    proof {
        if eq {
            reveal(exprs_sem_equiv);
        }
    }
    eq
}

fn check_expr_equiv_unary(
    ref_spec: &OpSpec,
    n1: &Vec<Expr>,
    n2: &Vec<Expr>,
    e1: ValueId,
    e2: ValueId,
    op1: Expr,
    op2: Expr,
) -> (eq: bool)
    requires
        well_formed(ref_spec),
        graph_ordered(n1@),
        graph_ordered(n2@),
        before(e1, n1@.len() as int),
        before(e2, n2@.len() as int),
        n1@[e1.node as int] == op1,
        n2@[e2.node as int] == op2,
        operands_before(op1, e1.node as int),
        operands_before(op2, e2.node as int),
    ensures
        eq ==> exprs_sem_equiv(ref_spec, n1@, n2@, e1, e2),
    decreases e1.node, e2.node, 0nat,
{
    let eq = match (op1, op2) {
        (Expr::Read { buf: b1, index: i1 }, Expr::Read { buf: b2, index: i2 }) => {
            b1 == b2 && check_expr_equiv(ref_spec, n1, n2, i1, i2)
        },
        (Expr::Unary { unary_op: u1, arg: a1 }, Expr::Unary { unary_op: u2, arg: a2 }) => {
            unary_op_eq(u1, u2) && check_expr_equiv(ref_spec, n1, n2, a1, a2)
        },
        (Expr::Cast { to: t1, arg: a1 }, Expr::Cast { to: t2, arg: a2 }) => {
            storage_eq(t1, t2) && check_expr_equiv(ref_spec, n1, n2, a1, a2)
        },
        (Expr::Quantize { to: t1, arg: a1 }, Expr::Quantize { to: t2, arg: a2 }) => {
            storage_eq(t1, t2) && check_expr_equiv(ref_spec, n1, n2, a1, a2)
        },
        (Expr::Decode { from: f1, bits: b1 }, Expr::Decode { from: f2, bits: b2 }) => {
            storage_eq(f1, f2) && check_expr_equiv(ref_spec, n1, n2, b1, b2)
        },
        _ => false,
    };
    proof {
        if eq {
            reveal(exprs_sem_equiv);
            assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                input_valid(ref_spec, &inp) implies eval_node(
                ref_spec,
                n1@,
                &inp,
                coords,
                locals,
                &e1,
            ) == eval_node(ref_spec, n2@, &inp, coords, locals, &e2) by {
                match (op1, op2) {
                    (Expr::Read { index: i1, .. }, Expr::Read { index: i2, .. }) => {
                        assert(eval_node(ref_spec, n1@, &inp, coords, locals, &i1) == eval_node(
                            ref_spec,
                            n2@,
                            &inp,
                            coords,
                            locals,
                            &i2,
                        ));
                    },
                    (Expr::Unary { arg: a1, .. }, Expr::Unary { arg: a2, .. })
                    | (Expr::Cast { arg: a1, .. }, Expr::Cast { arg: a2, .. })
                    | (Expr::Quantize { arg: a1, .. }, Expr::Quantize { arg: a2, .. }) => {
                        assert(eval_node(ref_spec, n1@, &inp, coords, locals, &a1) == eval_node(
                            ref_spec,
                            n2@,
                            &inp,
                            coords,
                            locals,
                            &a2,
                        ));
                    },
                    (Expr::Decode { bits: b1, .. }, Expr::Decode { bits: b2, .. }) => {
                        assert(eval_node(ref_spec, n1@, &inp, coords, locals, &b1) == eval_node(
                            ref_spec,
                            n2@,
                            &inp,
                            coords,
                            locals,
                            &b2,
                        ));
                    },
                    _ => {},
                }
            };
        }
    }
    eq
}

fn check_expr_equiv_if(
    ref_spec: &OpSpec,
    n1: &Vec<Expr>,
    n2: &Vec<Expr>,
    e1: ValueId,
    e2: ValueId,
    c1: ValueId,
    t1: ValueId,
    f1: ValueId,
    c2: ValueId,
    t2: ValueId,
    f2: ValueId,
) -> (eq: bool)
    requires
        well_formed(ref_spec),
        graph_ordered(n1@),
        graph_ordered(n2@),
        before(e1, n1@.len() as int),
        before(e2, n2@.len() as int),
        n1@[e1.node as int] == (Expr::If { cond: c1, then_expr: t1, else_expr: f1 }),
        n2@[e2.node as int] == (Expr::If { cond: c2, then_expr: t2, else_expr: f2 }),
        before(c1, e1.node as int),
        before(t1, e1.node as int),
        before(f1, e1.node as int),
        before(c2, e2.node as int),
        before(t2, e2.node as int),
        before(f2, e2.node as int),
    ensures
        eq ==> exprs_sem_equiv(ref_spec, n1@, n2@, e1, e2),
    decreases e1.node, e2.node, 0nat,
{
    if check_expr_equiv(ref_spec, n1, n2, c1, c2) && check_expr_equiv(ref_spec, n1, n2, t1, t2)
        && check_expr_equiv(ref_spec, n1, n2, f1, f2) {
        proof {
            reveal(exprs_sem_equiv);
            assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                input_valid(ref_spec, &inp) implies eval_node(
                ref_spec,
                n1@,
                &inp,
                coords,
                locals,
                &e1,
            ) == eval_node(ref_spec, n2@, &inp, coords, locals, &e2) by {
                assert(eval_node(ref_spec, n1@, &inp, coords, locals, &c1) == eval_node(
                    ref_spec,
                    n2@,
                    &inp,
                    coords,
                    locals,
                    &c2,
                ));
                assert(eval_node(ref_spec, n1@, &inp, coords, locals, &t1) == eval_node(
                    ref_spec,
                    n2@,
                    &inp,
                    coords,
                    locals,
                    &t2,
                ));
                assert(eval_node(ref_spec, n1@, &inp, coords, locals, &f1) == eval_node(
                    ref_spec,
                    n2@,
                    &inp,
                    coords,
                    locals,
                    &f2,
                ));
            };
        }
        true
    } else {
        false
    }
}

fn check_expr_equiv_binary(
    ref_spec: &OpSpec,
    n1: &Vec<Expr>,
    n2: &Vec<Expr>,
    e1: ValueId,
    e2: ValueId,
    o1: BinaryOp,
    l1: ValueId,
    r1: ValueId,
    o2: BinaryOp,
    l2: ValueId,
    r2: ValueId,
) -> (eq: bool)
    requires
        well_formed(ref_spec),
        graph_ordered(n1@),
        graph_ordered(n2@),
        before(e1, n1@.len() as int),
        before(e2, n2@.len() as int),
        n1@[e1.node as int] == (Expr::Binary { binary_op: o1, lhs: l1, rhs: r1 }),
        n2@[e2.node as int] == (Expr::Binary { binary_op: o2, lhs: l2, rhs: r2 }),
        before(l1, e1.node as int),
        before(r1, e1.node as int),
        before(l2, e2.node as int),
        before(r2, e2.node as int),
    ensures
        eq ==> exprs_sem_equiv(ref_spec, n1@, n2@, e1, e2),
    decreases e1.node, e2.node, 0nat,
{
    if !binary_op_eq(o1, o2) {
        return false;
    }
    if check_expr_equiv(ref_spec, n1, n2, l1, l2) && check_expr_equiv(ref_spec, n1, n2, r1, r2) {
        proof {
            reveal(exprs_sem_equiv);
            assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                input_valid(ref_spec, &inp) implies eval_node(
                ref_spec,
                n1@,
                &inp,
                coords,
                locals,
                &e1,
            ) == eval_node(ref_spec, n2@, &inp, coords, locals, &e2) by {
                assert(eval_node(ref_spec, n1@, &inp, coords, locals, &l1) == eval_node(
                    ref_spec,
                    n2@,
                    &inp,
                    coords,
                    locals,
                    &l2,
                ));
                assert(eval_node(ref_spec, n1@, &inp, coords, locals, &r1) == eval_node(
                    ref_spec,
                    n2@,
                    &inp,
                    coords,
                    locals,
                    &r2,
                ));
            };
        }
        return true;
    }
    if matches!(o1, BinaryOp::Add | BinaryOp::Mul) && check_expr_equiv(ref_spec, n1, n2, l1, r2)
        && check_expr_equiv(ref_spec, n1, n2, r1, l2) {
        proof {
            reveal(exprs_sem_equiv);
            assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                input_valid(ref_spec, &inp) implies eval_node(
                ref_spec,
                n1@,
                &inp,
                coords,
                locals,
                &e1,
            ) == eval_node(ref_spec, n2@, &inp, coords, locals, &e2) by {
                let vl = eval_node(ref_spec, n1@, &inp, coords, locals, &l1);
                let vr = eval_node(ref_spec, n1@, &inp, coords, locals, &r1);
                assert(vl == eval_node(ref_spec, n2@, &inp, coords, locals, &r2));
                assert(vr == eval_node(ref_spec, n2@, &inp, coords, locals, &l2));
                lemma_eval_binary_comm(o1, vl, vr);
            };
        }
        return true;
    }
    false
}

fn check_expr_equiv_reduce(
    ref_spec: &OpSpec,
    n1: &Vec<Expr>,
    n2: &Vec<Expr>,
    e1: ValueId,
    e2: ValueId,
    k1: ReduceKind,
    lo1: ValueId,
    hi1: ValueId,
    b1: ValueId,
    k2: ReduceKind,
    lo2: ValueId,
    hi2: ValueId,
    b2: ValueId,
) -> (eq: bool)
    requires
        well_formed(ref_spec),
        graph_ordered(n1@),
        graph_ordered(n2@),
        before(e1, n1@.len() as int),
        before(e2, n2@.len() as int),
        n1@[e1.node as int] == (Expr::Reduce { kind: k1, lo: lo1, hi: hi1, body: b1 }),
        n2@[e2.node as int] == (Expr::Reduce { kind: k2, lo: lo2, hi: hi2, body: b2 }),
        before(lo1, e1.node as int),
        before(hi1, e1.node as int),
        before(b1, e1.node as int),
        before(lo2, e2.node as int),
        before(hi2, e2.node as int),
        before(b2, e2.node as int),
    ensures
        eq ==> exprs_sem_equiv(ref_spec, n1@, n2@, e1, e2),
    decreases e1.node, e2.node, 0nat,
{
    if reduce_kind_eq(k1, k2) && check_expr_equiv(ref_spec, n1, n2, lo1, lo2) && check_expr_equiv(
        ref_spec,
        n1,
        n2,
        hi1,
        hi2,
    ) && check_expr_equiv(ref_spec, n1, n2, b1, b2) {
        proof {
            reveal(exprs_sem_equiv);
            assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                input_valid(ref_spec, &inp) implies eval_node(
                ref_spec,
                n1@,
                &inp,
                coords,
                locals,
                &e1,
            ) == eval_node(ref_spec, n2@, &inp, coords, locals, &e2) by {
                match (
                    eval_node(ref_spec, n1@, &inp, coords, locals, &lo1),
                    eval_node(ref_spec, n1@, &inp, coords, locals, &hi1),
                ) {
                    (Value::Int(l), Value::Int(h)) if l < h => {
                        let first = eval_node(
                            ref_spec,
                            n1@,
                            &inp,
                            coords,
                            seq![Value::Int(l)] + locals,
                            &b1,
                        );
                        if value_valid(first) && l + 1 < h {
                            lemma_equiv_steps(
                                ref_spec,
                                n1@,
                                n2@,
                                &inp,
                                coords,
                                locals,
                                Some(k1),
                                b1,
                                b2,
                                l + 1,
                                h,
                                first,
                            );
                        }
                    },
                    _ => {},
                }
            };
        }
        true
    } else {
        false
    }
}

fn check_expr_equiv_fold(
    ref_spec: &OpSpec,
    n1: &Vec<Expr>,
    n2: &Vec<Expr>,
    e1: ValueId,
    e2: ValueId,
    i1: ValueId,
    lo1: ValueId,
    hi1: ValueId,
    s1: ValueId,
    i2: ValueId,
    lo2: ValueId,
    hi2: ValueId,
    s2: ValueId,
) -> (eq: bool)
    requires
        well_formed(ref_spec),
        graph_ordered(n1@),
        graph_ordered(n2@),
        before(e1, n1@.len() as int),
        before(e2, n2@.len() as int),
        n1@[e1.node as int] == (Expr::Fold { init: i1, lo: lo1, hi: hi1, step: s1 }),
        n2@[e2.node as int] == (Expr::Fold { init: i2, lo: lo2, hi: hi2, step: s2 }),
        before(i1, e1.node as int),
        before(lo1, e1.node as int),
        before(hi1, e1.node as int),
        before(s1, e1.node as int),
        before(i2, e2.node as int),
        before(lo2, e2.node as int),
        before(hi2, e2.node as int),
        before(s2, e2.node as int),
    ensures
        eq ==> exprs_sem_equiv(ref_spec, n1@, n2@, e1, e2),
    decreases e1.node, e2.node, 0nat,
{
    if check_expr_equiv(ref_spec, n1, n2, i1, i2) && check_expr_equiv(ref_spec, n1, n2, lo1, lo2)
        && check_expr_equiv(ref_spec, n1, n2, hi1, hi2) && check_expr_equiv(
        ref_spec,
        n1,
        n2,
        s1,
        s2,
    ) {
        proof {
            reveal(exprs_sem_equiv);
            assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                input_valid(ref_spec, &inp) implies eval_node(
                ref_spec,
                n1@,
                &inp,
                coords,
                locals,
                &e1,
            ) == eval_node(ref_spec, n2@, &inp, coords, locals, &e2) by {
                match (
                    eval_node(ref_spec, n1@, &inp, coords, locals, &i1),
                    eval_node(ref_spec, n1@, &inp, coords, locals, &lo1),
                    eval_node(ref_spec, n1@, &inp, coords, locals, &hi1),
                ) {
                    (v, Value::Int(l), Value::Int(h)) if value_valid(v) && l < h => {
                        lemma_equiv_steps(
                            ref_spec,
                            n1@,
                            n2@,
                            &inp,
                            coords,
                            locals,
                            None,
                            s1,
                            s2,
                            l,
                            h,
                            v,
                        );
                    },
                    _ => {},
                }
            };
        }
        true
    } else {
        false
    }
}

fn check_expr_equiv_let_at(
    ref_spec: &OpSpec,
    n1: &Vec<Expr>,
    n2: &Vec<Expr>,
    e1: ValueId,
    e2: ValueId,
    op1: Expr,
    op2: Expr,
) -> (eq: bool)
    requires
        well_formed(ref_spec),
        graph_ordered(n1@),
        graph_ordered(n2@),
        before(e1, n1@.len() as int),
        before(e2, n2@.len() as int),
        n1@[e1.node as int] == op1,
        n2@[e2.node as int] == op2,
        operands_before(op1, e1.node as int),
        operands_before(op2, e2.node as int),
    ensures
        eq ==> exprs_sem_equiv(ref_spec, n1@, n2@, e1, e2),
    decreases e1.node, e2.node, 0nat,
{
    let eq = match (op1, op2) {
        (Expr::Let { value: v1, body: b1 }, Expr::Let { value: v2, body: b2 }) => {
            check_expr_equiv(ref_spec, n1, n2, v1, v2) && check_expr_equiv(ref_spec, n1, n2, b1, b2)
        },
        (
            Expr::At { value: v1, extent: x1, index: i1 },
            Expr::At { value: v2, extent: x2, index: i2 },
        ) => {
            x1 == x2 && check_expr_equiv(ref_spec, n1, n2, v1, v2) && check_expr_equiv(
                ref_spec,
                n1,
                n2,
                i1,
                i2,
            )
        },
        _ => false,
    };
    proof {
        if eq {
            reveal(exprs_sem_equiv);
            assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                input_valid(ref_spec, &inp) implies eval_node(
                ref_spec,
                n1@,
                &inp,
                coords,
                locals,
                &e1,
            ) == eval_node(ref_spec, n2@, &inp, coords, locals, &e2) by {
                match (op1, op2) {
                    (Expr::Let { value: v1, body: b1 }, Expr::Let { value: v2, body: b2 }) => {
                        let v = eval_node(ref_spec, n1@, &inp, coords, locals, &v1);
                        assert(v == eval_node(ref_spec, n2@, &inp, coords, locals, &v2));
                        if value_valid(v) {
                            let fr = seq![v] + locals;
                            assert(eval_node(ref_spec, n1@, &inp, coords, fr, &b1) == eval_node(
                                ref_spec,
                                n2@,
                                &inp,
                                coords,
                                fr,
                                &b2,
                            ));
                        }
                    },
                    (
                        Expr::At { value: v1, extent: x1, index: i1 },
                        Expr::At { value: v2, extent: _x2, index: i2 },
                    ) => {
                        let idx = eval_node(ref_spec, n1@, &inp, coords, locals, &i1);
                        assert(idx == eval_node(ref_spec, n2@, &inp, coords, locals, &i2));
                        if let Value::Int(i) = idx {
                            if 0 <= i < x1 {
                                assert(eval_node(ref_spec, n1@, &inp, seq![i], locals, &v1)
                                    == eval_node(ref_spec, n2@, &inp, seq![i], locals, &v2));
                            }
                        }
                    },
                    _ => {},
                }
            };
        }
    }
    eq
}

/// Verified exact semantic equivalence checker between two reference-domain expressions.
pub(crate) fn check_expr_equiv(
    ref_spec: &OpSpec,
    n1: &Vec<Expr>,
    n2: &Vec<Expr>,
    e1: ValueId,
    e2: ValueId,
) -> (eq: bool)
    requires
        well_formed(ref_spec),
        graph_ordered(n1@),
        graph_ordered(n2@),
        before(e1, n1@.len() as int),
        before(e2, n2@.len() as int),
    ensures
        eq ==> exprs_sem_equiv(ref_spec, n1@, n2@, e1, e2),
    decreases e1.node, e2.node, 1nat,
{
    let op1 = n1[e1.node as usize];
    let op2 = n2[e2.node as usize];
    assert(operands_before(op1, e1.node as int));
    assert(operands_before(op2, e2.node as int));
    match (op1, op2) {
        (Expr::Read { .. }, Expr::Read { .. })
        | (Expr::Unary { .. }, Expr::Unary { .. })
        | (Expr::Cast { .. }, Expr::Cast { .. })
        | (Expr::Quantize { .. }, Expr::Quantize { .. })
        | (Expr::Decode { .. }, Expr::Decode { .. }) => check_expr_equiv_unary(
            ref_spec,
            n1,
            n2,
            e1,
            e2,
            op1,
            op2,
        ),
        (
            Expr::Binary { binary_op: o1, lhs: l1, rhs: r1 },
            Expr::Binary { binary_op: o2, lhs: l2, rhs: r2 },
        ) => check_expr_equiv_binary(ref_spec, n1, n2, e1, e2, o1, l1, r1, o2, l2, r2),
        (
            Expr::If { cond: c1, then_expr: t1, else_expr: f1 },
            Expr::If { cond: c2, then_expr: t2, else_expr: f2 },
        ) => check_expr_equiv_if(ref_spec, n1, n2, e1, e2, c1, t1, f1, c2, t2, f2),
        (
            Expr::Reduce { kind: k1, lo: lo1, hi: hi1, body: b1 },
            Expr::Reduce { kind: k2, lo: lo2, hi: hi2, body: b2 },
        ) => check_expr_equiv_reduce(ref_spec, n1, n2, e1, e2, k1, lo1, hi1, b1, k2, lo2, hi2, b2),
        (
            Expr::Fold { init: i1, lo: lo1, hi: hi1, step: s1 },
            Expr::Fold { init: i2, lo: lo2, hi: hi2, step: s2 },
        ) => check_expr_equiv_fold(ref_spec, n1, n2, e1, e2, i1, lo1, hi1, s1, i2, lo2, hi2, s2),
        (Expr::Let { .. }, Expr::Let { .. }) | (Expr::At { .. }, Expr::At { .. }) => {
            check_expr_equiv_let_at(ref_spec, n1, n2, e1, e2, op1, op2)
        },
        _ => check_expr_equiv_leaf(ref_spec, n1, n2, e1, e2, op1, op2),
    }
}

/// Extract the first structural dependency mismatch between reference expression `e1`
/// and candidate inlined expression `e2`.
pub(crate) fn find_dependency_diff(
    ref_spec: &OpSpec,
    n1: &Vec<Expr>,
    n2: &Vec<Expr>,
    e1: ValueId,
    e2: ValueId,
) -> (diff: DependencyDiff)
    requires
        well_formed(ref_spec),
        graph_ordered(n1@),
        graph_ordered(n2@),
        before(e1, n1@.len() as int),
        before(e2, n2@.len() as int),
    decreases e1.node, e2.node,
{
    let op1 = n1[e1.node as usize];
    let op2 = n2[e2.node as usize];
    assert(operands_before(op1, e1.node as int));
    assert(operands_before(op2, e2.node as int));
    match (op1, op2) {
        (Expr::Read { buf: b1, index: i1 }, Expr::Read { buf: b2, index: i2 }) => {
            if b1 != b2 {
                DependencyDiff::WrongBufferRead { expected_buf: b1, actual_buf: b2 }
            } else {
                find_dependency_diff(ref_spec, n1, n2, i1, i2)
            }
        },
        (Expr::Scalar { id: s1 }, Expr::Scalar { id: s2 }) => {
            if s1 != s2 {
                DependencyDiff::WrongScalarRead { expected_scalar: s1, actual_scalar: s2 }
            } else {
                DependencyDiff::ExprMismatch
            }
        },
        (Expr::Coord { axis: a1 }, Expr::Coord { axis: a2 }) => {
            if a1 != a2 {
                DependencyDiff::WrongCoordAxis { expected_axis: a1, actual_axis: a2 }
            } else {
                DependencyDiff::ExprMismatch
            }
        },
        (
            Expr::Unary { unary_op: u1, arg: a1 },
            Expr::Unary { unary_op: u2, arg: a2 },
        ) if unary_op_eq(u1, u2) => find_dependency_diff(ref_spec, n1, n2, a1, a2),
        (
            Expr::Binary { binary_op: o1, lhs: l1, rhs: r1 },
            Expr::Binary { binary_op: o2, lhs: l2, rhs: r2 },
        ) if binary_op_eq(o1, o2) => {
            if check_expr_equiv(ref_spec, n1, n2, l1, l2) {
                find_dependency_diff(ref_spec, n1, n2, r1, r2)
            } else if check_expr_equiv(ref_spec, n1, n2, r1, r2) {
                find_dependency_diff(ref_spec, n1, n2, l1, l2)
            } else if matches!(o1, BinaryOp::Add | BinaryOp::Mul) && check_expr_equiv(
                ref_spec,
                n1,
                n2,
                l1,
                r2,
            ) {
                find_dependency_diff(ref_spec, n1, n2, r1, l2)
            } else if matches!(o1, BinaryOp::Add | BinaryOp::Mul) && check_expr_equiv(
                ref_spec,
                n1,
                n2,
                r1,
                l2,
            ) {
                find_dependency_diff(ref_spec, n1, n2, l1, r2)
            } else {
                find_dependency_diff(ref_spec, n1, n2, l1, l2)
            }
        },
        (
            Expr::Reduce { kind: k1, lo: lo1, hi: hi1, body: b1 },
            Expr::Reduce { kind: k2, lo: lo2, hi: hi2, body: b2 },
        ) if reduce_kind_eq(k1, k2) => {
            if !check_expr_equiv(ref_spec, n1, n2, lo1, lo2) {
                find_dependency_diff(ref_spec, n1, n2, lo1, lo2)
            } else if !check_expr_equiv(ref_spec, n1, n2, hi1, hi2) {
                find_dependency_diff(ref_spec, n1, n2, hi1, hi2)
            } else {
                find_dependency_diff(ref_spec, n1, n2, b1, b2)
            }
        },
        (Expr::Let { value: v1, body: b1 }, Expr::Let { value: v2, body: b2 }) => {
            if !check_expr_equiv(ref_spec, n1, n2, v1, v2) {
                find_dependency_diff(ref_spec, n1, n2, v1, v2)
            } else {
                find_dependency_diff(ref_spec, n1, n2, b1, b2)
            }
        },
        (
            Expr::If { cond: c1, then_expr: t1, else_expr: f1 },
            Expr::If { cond: c2, then_expr: t2, else_expr: f2 },
        ) => {
            if !check_expr_equiv(ref_spec, n1, n2, c1, c2) {
                find_dependency_diff(ref_spec, n1, n2, c1, c2)
            } else if !check_expr_equiv(ref_spec, n1, n2, t1, t2) {
                find_dependency_diff(ref_spec, n1, n2, t1, t2)
            } else {
                find_dependency_diff(ref_spec, n1, n2, f1, f2)
            }
        },
        _ => DependencyDiff::ExprMismatch,
    }
}

} // verus!
