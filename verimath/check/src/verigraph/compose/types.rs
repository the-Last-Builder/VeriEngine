//! Core symbolic composition types and prefix evaluation invariance lemmas.
use super::super::lemmas::*;
use super::super::types::*;
use super::super::well_formed::*;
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

} // verus!
