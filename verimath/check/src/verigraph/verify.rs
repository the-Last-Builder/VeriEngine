//! Top-level verified graph decomposition checker (`verify_graph_decomposition`).
//!
//! Composes structural well-formedness, ideal DAG inlining, symbolic equivalence checking,
//! concrete counterexample refutation, domain non-emptiness witnessing, and completed-real
//! forward error propagation into a single sound three-valued verdict (`Pass` / `Fail` /
//! `Inconclusive`).
use super::compose::*;
use super::error_prop::*;
use super::lemmas::*;
use super::types::*;
use super::well_formed::*;
use super::witness::*;
use verimath_model::graph::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

proof fn lemma_eval_read_from_idx(
    ref_spec: &OpSpec,
    nodes: Seq<Expr>,
    inp: &InputState,
    rb: u32,
    idx: ValueId,
    body: ValueId,
    p: Shape,
    i: int,
)
    requires
        (rb as int) < ref_spec.domain.buffers@.len(),
        readable_buffer(ref_spec, rb as int),
        positive(buffer_shape(ref_spec, inp, rb as int)),
        inside(buffer_shape(ref_spec, inp, rb as int), p),
        (inp.tensors)(rb).defined,
        (inp.tensors)(rb).dims == buffer_shape(ref_spec, inp, rb as int),
        before(body, nodes.len() as int),
        before(idx, body.node as int),
        nodes[body.node as int] == (Expr::Read { buf: rb, index: idx }),
        eval_node(ref_spec, nodes, inp, p, Seq::empty(), &idx) == Value::Int(i),
        0 <= i < size(buffer_shape(ref_spec, inp, rb as int)) as int,
        coord(buffer_shape(ref_spec, inp, rb as int), i) == p,
    ensures
        eval_node(ref_spec, nodes, inp, p, Seq::empty(), &body) == decode_bits_value(
            ref_spec.domain.buffers@[rb as int].dtype,
            (inp.tensors)(rb).get(p),
        ),
{
}

#[verifier::opaque]
spec fn horner_prefix_ok(
    ref_spec: &OpSpec,
    nodes: Seq<Expr>,
    rb: u32,
    axis: int,
    acc: ValueId,
) -> bool {
    forall|inp: InputState, p: Shape|
        input_valid(ref_spec, &inp) && inside(buffer_shape(ref_spec, &inp, rb as int), p)
            ==> match eval_node(ref_spec, nodes, &inp, p, Seq::empty(), &acc) {
            Value::Int(idx) => {
                let pre_sh = buffer_shape(ref_spec, &inp, rb as int).take(axis);
                positive(pre_sh) && 0 <= idx < size(pre_sh) as int && coord(pre_sh, idx) =~= p.take(
                    axis,
                )
            },
            _ => false,
        }
}

proof fn lemma_horner_step_pointwise(
    ref_spec: &OpSpec,
    nodes: Seq<Expr>,
    inp: &InputState,
    rb: u32,
    axis: u32,
    acc: ValueId,
    len_a: ValueId,
    mul_a: ValueId,
    c_a: ValueId,
    next_acc: ValueId,
    p: Shape,
    q: int,
)
    requires
        (rb as int) < ref_spec.domain.buffers@.len(),
        1 <= (axis as int) < ref_spec.domain.buffers@[rb as int].shape@.len(),
        inside(buffer_shape(ref_spec, inp, rb as int), p),
        before(acc, mul_a.node as int),
        before(len_a, mul_a.node as int) && nodes[len_a.node as int] == (Expr::Length {
            buf: rb,
            axis,
        }),
        before(mul_a, next_acc.node as int) && nodes[mul_a.node as int] == (Expr::Binary {
            binary_op: BinaryOp::Mul,
            lhs: acc,
            rhs: len_a,
        }),
        before(c_a, next_acc.node as int) && nodes[c_a.node as int] == (Expr::Coord { axis }),
        before(next_acc, nodes.len() as int) && nodes[next_acc.node as int] == (Expr::Binary {
            binary_op: BinaryOp::Add,
            lhs: mul_a,
            rhs: c_a,
        }),
        eval_node(ref_spec, nodes, inp, p, Seq::empty(), &acc) == Value::Int(q),
        positive(buffer_shape(ref_spec, inp, rb as int).take(axis as int)),
        0 <= q < size(buffer_shape(ref_spec, inp, rb as int).take(axis as int)) as int,
        coord(buffer_shape(ref_spec, inp, rb as int).take(axis as int), q) =~= p.take(axis as int),
    ensures
        match eval_node(ref_spec, nodes, inp, p, Seq::empty(), &next_acc) {
            Value::Int(idx) => {
                let pre_sh = buffer_shape(ref_spec, inp, rb as int).take((axis as int) + 1);
                positive(pre_sh) && 0 <= idx < size(pre_sh) as int && coord(pre_sh, idx) =~= p.take(
                    (axis as int) + 1,
                )
            },
            _ => false,
        },
{
    let sh = buffer_shape(ref_spec, inp, rb as int);
    let a = axis as int;
    let pre_sh = sh.take(a);
    assert(pre_sh.push(sh[a]) =~= sh.take(a + 1));
    assert(p.take(a).push(p[a]) =~= p.take(a + 1));
    lemma_coord_snoc(pre_sh, sh[a], q, p[a]);
    assert(eval_node(ref_spec, nodes, inp, p, Seq::empty(), &len_a) == Value::Int(sh[a]));
    assert(eval_node(ref_spec, nodes, inp, p, Seq::empty(), &mul_a) == Value::Int(q * sh[a]));
    assert(eval_node(ref_spec, nodes, inp, p, Seq::empty(), &c_a) == Value::Int(p[a]));
    assert(eval_node(ref_spec, nodes, inp, p, Seq::empty(), &next_acc) == Value::Int(
        q * sh[a] + p[a],
    ));
}

fn push_horner_step(
    ref_spec: &OpSpec,
    nodes: &mut Vec<Expr>,
    rb: u32,
    acc: ValueId,
    axis: usize,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        well_formed(ref_spec),
        (rb as int) < ref_spec.domain.buffers@.len(),
        1 <= axis < ref_spec.domain.buffers@[rb as int].shape@.len(),
        axis <= u32::MAX,
        graph_ordered(old(nodes)@),
        before(acc, old(nodes)@.len() as int),
        horner_prefix_ok(ref_spec, old(nodes)@, rb, axis as int, acc),
    ensures
        res is Ok ==> {
            let next_acc = res->Ok_0;
            &&& graph_ordered(final(nodes)@)
            &&& old(nodes)@.len() <= final(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(next_acc, final(nodes)@.len() as int)
            &&& horner_prefix_ok(ref_spec, final(nodes)@, rb, (axis + 1) as int, next_acc)
        },
{
    let ghost n0 = nodes@;
    let len_a = push_node(nodes, Expr::Length { buf: rb, axis: axis as u32 })?;
    let mul_a = push_node(nodes, Expr::Binary { binary_op: BinaryOp::Mul, lhs: acc, rhs: len_a })?;
    let c_a = push_node(nodes, Expr::Coord { axis: axis as u32 })?;
    let next_acc = push_node(
        nodes,
        Expr::Binary { binary_op: BinaryOp::Add, lhs: mul_a, rhs: c_a },
    )?;
    proof {
        reveal(horner_prefix_ok);
        assert(forall|i: int| 0 <= i < n0.len() ==> #[trigger] nodes@[i] == n0[i]);
        assert forall|inp: InputState, p: Shape|
            input_valid(ref_spec, &inp) && inside(
                buffer_shape(ref_spec, &inp, rb as int),
                p,
            ) implies match eval_node(ref_spec, nodes@, &inp, p, Seq::empty(), &next_acc) {
            Value::Int(idx) => {
                let pre_sh = buffer_shape(ref_spec, &inp, rb as int).take((axis + 1) as int);
                positive(pre_sh) && 0 <= idx < size(pre_sh) as int && coord(pre_sh, idx) =~= p.take(
                    (axis + 1) as int,
                )
            },
            _ => false,
        } by {
            lemma_eval_node_prefix(ref_spec, n0, nodes@, &inp, p, Seq::empty(), acc);
            if let Value::Int(q) = eval_node(ref_spec, n0, &inp, p, Seq::empty(), &acc) {
                lemma_horner_step_pointwise(
                    ref_spec,
                    nodes@,
                    &inp,
                    rb,
                    axis as u32,
                    acc,
                    len_a,
                    mul_a,
                    c_a,
                    next_acc,
                    p,
                    q,
                );
            }
        };
    }
    Ok(next_acc)
}

fn build_horner_index_node(ref_spec: &OpSpec, nodes: &mut Vec<Expr>, rb: u32, rank: usize) -> (res:
    Result<ValueId, UnsupportedReason>)
    requires
        well_formed(ref_spec),
        (rb as int) < ref_spec.domain.buffers@.len(),
        rank > 0,
        rank == ref_spec.domain.buffers@[rb as int].shape@.len(),
        rank <= u32::MAX,
        graph_ordered(old(nodes)@),
    ensures
        res is Ok ==> {
            let acc = res->Ok_0;
            &&& graph_ordered(final(nodes)@)
            &&& old(nodes)@.len() <= final(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(acc, final(nodes)@.len() as int)
            &&& horner_prefix_ok(ref_spec, final(nodes)@, rb, rank as int, acc)
        },
{
    let ghost orig = nodes@;
    let mut acc = push_node(nodes, Expr::Coord { axis: 0 })?;
    proof {
        reveal(horner_prefix_ok);
        assert forall|inp: InputState, p: Shape|
            input_valid(ref_spec, &inp) && inside(
                buffer_shape(ref_spec, &inp, rb as int),
                p,
            ) implies match eval_node(ref_spec, nodes@, &inp, p, Seq::empty(), &acc) {
            Value::Int(idx) => {
                let pre_sh = buffer_shape(ref_spec, &inp, rb as int).take(1);
                positive(pre_sh) && 0 <= idx < size(pre_sh) as int && coord(pre_sh, idx) =~= p.take(
                    1,
                )
            },
            _ => false,
        } by {
            let sh = buffer_shape(ref_spec, &inp, rb as int);
            assert(buffer_input_ok(ref_spec, &inp, rb as int));
            let pre_sh = sh.take(1);
            assert(pre_sh =~= seq![sh[0]]);
            assert(p.take(1) =~= seq![p[0]]);
            lemma_coord_rank1(pre_sh, p[0]);
            assert(eval_node(ref_spec, nodes@, &inp, p, Seq::empty(), &acc) == Value::Int(p[0]));
        };
    }
    let mut axis: usize = 1;
    while axis < rank
        invariant
            well_formed(ref_spec),
            (rb as int) < ref_spec.domain.buffers@.len(),
            rank == ref_spec.domain.buffers@[rb as int].shape@.len(),
            rank <= u32::MAX,
            1 <= axis <= rank,
            graph_ordered(nodes@),
            orig.len() <= nodes@.len(),
            forall|i: int| 0 <= i < orig.len() ==> #[trigger] nodes@[i] == orig[i],
            before(acc, nodes@.len() as int),
            horner_prefix_ok(ref_spec, nodes@, rb, axis as int, acc),
        decreases rank - axis,
    {
        acc = push_horner_step(ref_spec, nodes, rb, acc, axis)?;
        axis += 1;
    }
    Ok(acc)
}

/// Materialize an unmodified `SlotExpr::External` slot into an explicit `Expr::Read`
/// node inside `composed.nodes` so symbolic equivalence and witness refutation treat
/// unchanged and updated persistent states uniformly across arbitrary ranks (`1D..ND`).
fn materialize_external_slot(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    composed: &mut ComposedGraph,
    sid: usize,
    rb: u32,
    rank: usize,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        graph_well_formed(ref_spec, graph),
        old(composed).matches_ideal(ref_spec, graph),
        sid < graph.slots@.len(),
        old(composed).final_slots@[sid as int] == Some(SlotExpr::External { ref_buf: rb, rank }),
    ensures
        res is Ok ==> {
            let body = res->Ok_0;
            &&& final(composed).matches_ideal(ref_spec, graph)
            &&& final(composed).final_slots@[sid as int] == Some(SlotExpr::Computed { body, rank })
            &&& before(body, final(composed).nodes@.len() as int)
            &&& forall|s: int|
                0 <= s < graph.slots@.len() && s != sid as int ==> final(composed).final_slots@[s]
                    == old(composed).final_slots@[s]
        },
{
    if rank == 0 || rank > u32::MAX as usize || (rb as usize) >= ref_spec.domain.buffers.len()
        || rank != ref_spec.domain.buffers[rb as usize].shape.len() {
        return Err(UnsupportedReason::UnsupportedExpr);
    }
    let ghost old_nodes = composed.nodes@;
    let ghost old_slots = composed.final_slots@;
    let acc = build_horner_index_node(ref_spec, &mut composed.nodes, rb, rank)?;
    let ghost pre_read_nodes = composed.nodes@;
    let body = push_node(&mut composed.nodes, Expr::Read { buf: rb, index: acc })?;
    composed.final_slots[sid] = Some(SlotExpr::Computed { body, rank });
    proof {
        reveal(horner_prefix_ok);
        let new_nodes = composed.nodes@;
        assert(old_nodes.len() <= new_nodes.len());
        assert(forall|i: int| 0 <= i < old_nodes.len() ==> #[trigger] new_nodes[i] == old_nodes[i]);
        assert forall|inp: InputState| input_valid(ref_spec, &inp) implies slots_match_ideal_mem(
            ref_spec,
            graph,
            new_nodes,
            &inp,
            composed.final_slots@,
            &eval_graph_ideal(ref_spec, graph, &inp, graph.calls@.len() as int),
        ) by {
            reveal(slots_match_ideal_mem);
            let final_mem = eval_graph_ideal(ref_spec, graph, &inp, graph.calls@.len() as int);
            assert forall|s: int| 0 <= s < graph.slots@.len() implies slot_expr_matches_ideal(
                ref_spec,
                new_nodes,
                &inp,
                #[trigger] composed.final_slots@[s],
                (final_mem.tensors)(s as u32),
                (final_mem.init)(s as u32),
                slot_shape(ref_spec, graph, &inp, s),
            ) by {
                assert(slot_expr_matches_ideal(
                    ref_spec,
                    old_nodes,
                    &inp,
                    old_slots[s],
                    (final_mem.tensors)(s as u32),
                    (final_mem.init)(s as u32),
                    slot_shape(ref_spec, graph, &inp, s),
                ));
                if s != sid as int {
                    if let Some(SlotExpr::Computed { body: sb, .. }) = old_slots[s] {
                        let sh = slot_shape(ref_spec, graph, &inp, s);
                        assert forall|p: Shape| inside(sh, p) implies ((final_mem.tensors)(
                            s as u32,
                        ).at)(p) == eval_node(ref_spec, new_nodes, &inp, p, Seq::empty(), &sb) by {
                            lemma_eval_node_prefix(
                                ref_spec,
                                old_nodes,
                                new_nodes,
                                &inp,
                                p,
                                Seq::empty(),
                                sb,
                            );
                        };
                    }
                } else {
                    assert(buffer_input_ok(ref_spec, &inp, rb as int));
                    let sh = slot_shape(ref_spec, graph, &inp, sid as int);
                    assert(sh == buffer_shape(ref_spec, &inp, rb as int));
                    assert forall|p: Shape| inside(sh, p) implies ((final_mem.tensors)(
                        sid as u32,
                    ).at)(p) == eval_node(ref_spec, new_nodes, &inp, p, Seq::empty(), &body) by {
                        lemma_eval_node_prefix(
                            ref_spec,
                            pre_read_nodes,
                            new_nodes,
                            &inp,
                            p,
                            Seq::empty(),
                            acc,
                        );
                        if let Value::Int(idx) = eval_node(
                            ref_spec,
                            pre_read_nodes,
                            &inp,
                            p,
                            Seq::empty(),
                            &acc,
                        ) {
                            assert(sh.take(rank as int) =~= sh);
                            assert(p.take(rank as int) =~= p);
                            assert(coord(sh, idx) =~= p);
                            lemma_eval_read_from_idx(
                                ref_spec,
                                new_nodes,
                                &inp,
                                rb,
                                acc,
                                body,
                                p,
                                idx,
                            );
                        }
                    };
                }
            };
        };
    }
    Ok(body)
}

#[allow(clippy::large_enum_variant)]
enum IdealCheckStep {
    Matched,
    Failed(GraphViolation),
    Inconclusive(GraphInconclusive),
}

/// Check exact ideal agreement for reference output `oi`, refuting with a concrete
/// witness on mismatch or `UnwrittenOutput` when the target slot was never written.
fn check_one_output_ideal(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    layout: &GraphLayout,
    composed: &mut ComposedGraph,
    oi: usize,
) -> (step: IdealCheckStep)
    requires
        graph_well_formed(ref_spec, graph),
        layout.valid(ref_spec, graph),
        old(composed).matches_ideal(ref_spec, graph),
        oi < ref_spec.math.outputs@.len(),
    ensures
        step is Matched ==> {
            &&& final(composed).matches_ideal(ref_spec, graph)
            &&& forall|inp: InputState|
                input_valid(ref_spec, &inp) ==> {
                    let o = ref_spec.math.outputs@[oi as int];
                    let sid = layout.ref_buf_to_slot@[o.target as int];
                    let final_ideal = eval_graph_ideal(
                        ref_spec,
                        graph,
                        &inp,
                        graph.calls@.len() as int,
                    );
                    let sh = buffer_shape(ref_spec, &inp, o.target as int);
                    let t = (final_ideal.tensors)(sid);
                    (final_ideal.init)(sid) && t.defined && t.dims == sh && forall|p: Shape|
                        inside(sh, p) ==> #[trigger] (t.at)(p) == eval_expr(
                            ref_spec,
                            &inp,
                            p,
                            Seq::empty(),
                            &o.body,
                        )
                }
        },
        step is Failed ==> !graph_ideal_satisfied(ref_spec, graph),
{
    let o = &ref_spec.math.outputs[oi];
    assert(output_def_well_formed(ref_spec, o.target, &o.body));
    let ref_buf = o.target;
    let sid_u32 = layout.ref_buf_to_slot[ref_buf as usize];
    let sid = sid_u32 as usize;
    let is_state = matches!(graph.slots[sid].kind, SlotKind::State { .. });
    assert(slot_well_formed(ref_spec, graph, sid as int));
    assert(graph.slots@[sid as int].kind is ExternalOut || graph.slots@[sid as int].kind is State)
        by {
        assert(out_or_inout_at(ref_spec, ref_buf as int));
    };
    let cand_body = match composed.final_slots[sid] {
        None => {
            proof {
                if graph_ideal_satisfied(ref_spec, graph) {
                    assert(input_domain_nonempty(ref_spec));
                    let inp = choose|inp: InputState|
                        domain_assumptions(ref_spec, &inp) && constraints_hold(ref_spec, &inp);
                    assert(input_valid(ref_spec, &inp));
                    let final_mem = eval_graph_ideal(
                        ref_spec,
                        graph,
                        &inp,
                        graph.calls@.len() as int,
                    );
                    reveal(slots_match_ideal_mem);
                    assert(slot_expr_matches_ideal(
                        ref_spec,
                        composed.nodes@,
                        &inp,
                        composed.final_slots@[sid as int],
                        (final_mem.tensors)(sid_u32),
                        (final_mem.init)(sid_u32),
                        slot_shape(ref_spec, graph, &inp, sid as int),
                    ));
                    assert(!(final_mem.init)(sid_u32));
                    assert(false);
                }
            }
            return IdealCheckStep::Failed(
                GraphViolation::UnwrittenOutput { ref_buf, slot: sid_u32 },
            );
        },
        Some(SlotExpr::External { ref_buf: rb2, rank }) => match materialize_external_slot(
            ref_spec,
            graph,
            composed,
            sid,
            rb2,
            rank,
        ) {
            Ok(b) => b,
            Err(reason) => {
                return IdealCheckStep::Inconclusive(GraphInconclusive::Unsupported { reason });
            },
        },
        Some(SlotExpr::Computed { body, .. }) => body,
    };
    if check_expr_equiv(ref_spec, &ref_spec.math.nodes, &composed.nodes, o.body, cand_body) {
        proof {
            reveal(exprs_sem_equiv);
            reveal(slots_match_ideal_mem);
            assert forall|inp: InputState| input_valid(ref_spec, &inp) implies {
                let final_ideal = eval_graph_ideal(
                    ref_spec,
                    graph,
                    &inp,
                    graph.calls@.len() as int,
                );
                let sh = buffer_shape(ref_spec, &inp, ref_buf as int);
                let t = (final_ideal.tensors)(sid_u32);
                (final_ideal.init)(sid_u32) && t.defined && t.dims == sh && forall|p: Shape|
                    inside(sh, p) ==> #[trigger] (t.at)(p) == eval_expr(
                        ref_spec,
                        &inp,
                        p,
                        Seq::empty(),
                        &o.body,
                    )
            } by {
                let final_ideal = eval_graph_ideal(
                    ref_spec,
                    graph,
                    &inp,
                    graph.calls@.len() as int,
                );
                lemma_shape_eq(
                    graph.slots@[sid as int].shape@,
                    ref_spec.domain.buffers@[ref_buf as int].shape@,
                    inp.dims,
                );
                assert(slot_expr_matches_ideal(
                    ref_spec,
                    composed.nodes@,
                    &inp,
                    composed.final_slots@[sid as int],
                    (final_ideal.tensors)(sid_u32),
                    (final_ideal.init)(sid_u32),
                    slot_shape(ref_spec, graph, &inp, sid as int),
                ));
                assert(buffer_input_ok(ref_spec, &inp, ref_buf as int));
            };
        }
        IdealCheckStep::Matched
    } else {
        proof {
            assert(ref_output_for_buf(ref_spec, ref_buf) == Some(*o)) by {
                assert(exists|k: int|
                    0 <= k < ref_spec.math.outputs@.len() && (
                    #[trigger] ref_spec.math.outputs@[k]).target == ref_buf);
                let k = choose|k: int|
                    0 <= k < ref_spec.math.outputs@.len() && (
                    #[trigger] ref_spec.math.outputs@[k]).target == ref_buf;
                assert(k == oi as int);
            };
        }
        let diff = find_dependency_diff(
            ref_spec,
            &ref_spec.math.nodes,
            &composed.nodes,
            o.body,
            cand_body,
        );
        if let Some(v) = try_refute_mismatch(
            ref_spec,
            graph,
            composed,
            ref_buf,
            is_state,
            sid,
            o.body,
            cand_body,
            diff,
        ) {
            IdealCheckStep::Failed(v)
        } else {
            IdealCheckStep::Inconclusive(
                GraphInconclusive::EquivalenceUnproved { ref_buf, is_state, diff },
            )
        }
    }
}

proof fn lemma_assemble_ideal_satisfied(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    layout: &GraphLayout,
    composed: &ComposedGraph,
)
    requires
        graph_well_formed(ref_spec, graph),
        layout.valid(ref_spec, graph),
        composed.matches_ideal(ref_spec, graph),
        ref_spec.domain.constraints@.len() == 0,
        input_domain_nonempty(ref_spec),
        outputs_ideally_match(ref_spec, graph, layout),
        forall|inp: InputState| input_valid(ref_spec, &inp) ==> outputs_defined(ref_spec, &inp),
        forall|inp: InputState, sid: int|
            #![trigger input_valid(ref_spec, &inp), graph.slots@[sid]]
            input_valid(ref_spec, &inp) && 0 <= sid < graph.slots@.len()
                ==> match graph.slots@[sid].kind {
                SlotKind::ExternalOut { ref_buf } | SlotKind::State { ref_buf } => {
                    let final_ideal = eval_graph_ideal(
                        ref_spec,
                        graph,
                        &inp,
                        graph.calls@.len() as int,
                    );
                    let sh = buffer_shape(ref_spec, &inp, ref_buf as int);
                    let t = (final_ideal.tensors)(sid as u32);
                    forall|p: Shape|
                        inside(sh, p) ==> value_agrees_exact(#[trigger] (t.at)(p), (t.at)(p))
                },
                _ => true,
            },
    ensures
        graph_ideal_satisfied(ref_spec, graph),
{
    assert(constraints_defined(ref_spec));
    assert(formula_defined(ref_spec));
    assert(spec_valid(ref_spec));
    assert forall|inp: InputState| input_valid(ref_spec, &inp) implies {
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
    } by {
        let final_mem = eval_graph_ideal(ref_spec, graph, &inp, graph.calls@.len() as int);
        assert forall|sid: int|
            0 <= sid < graph.slots@.len() implies match #[trigger] graph.slots@[sid].kind {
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
        } by {
            assert(slot_well_formed(ref_spec, graph, sid));
            match graph.slots@[sid].kind {
                SlotKind::ExternalOut { ref_buf } | SlotKind::State { ref_buf } => {
                    assert(exists|k: int|
                        0 <= k < ref_spec.math.outputs@.len() && (
                        #[trigger] ref_spec.math.outputs@[k]).target == ref_buf);
                    let k = choose|k: int|
                        0 <= k < ref_spec.math.outputs@.len() && (
                        #[trigger] ref_spec.math.outputs@[k]).target == ref_buf;
                    assert(ref_output_for_buf(ref_spec, ref_buf) == Some(
                        ref_spec.math.outputs@[k],
                    ));
                    assert(layout.ref_buf_to_slot@[ref_buf as int] == sid as u32);
                    let o = ref_spec.math.outputs@[k];
                    let sh = buffer_shape(ref_spec, &inp, ref_buf as int);
                    let t = (final_mem.tensors)(sid as u32);
                    assert forall|p: Shape| inside(sh, p) implies value_agrees_exact(
                        #[trigger] (t.at)(p),
                        eval_expr(ref_spec, &inp, p, Seq::empty(), &o.body),
                    ) by {
                        assert((t.at)(p) == eval_expr(ref_spec, &inp, p, Seq::empty(), &o.body));
                        assert(value_agrees_exact((t.at)(p), (t.at)(p)));
                    };
                },
                _ => {},
            }
        };
    };
}

proof fn lemma_assemble_graph_satisfied(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    layout: &GraphLayout,
    composed: &ComposedGraph,
)
    requires
        graph_well_formed(ref_spec, graph),
        graph_external_write_multiplicity(graph),
        layout.valid(ref_spec, graph),
        composed.matches_ideal(ref_spec, graph),
        ref_spec.domain.constraints@.len() == 0,
        input_domain_nonempty(ref_spec),
        outputs_ideally_match(ref_spec, graph, layout),
        forall|inp: InputState| input_valid(ref_spec, &inp) ==> outputs_defined(ref_spec, &inp),
        forall|inp: InputState, sid: int|
            #![trigger input_valid(ref_spec, &inp), graph.slots@[sid]]
            input_valid(ref_spec, &inp) && 0 <= sid < graph.slots@.len()
                ==> match graph.slots@[sid].kind {
                SlotKind::ExternalOut { ref_buf } | SlotKind::State { ref_buf } => {
                    let final_ideal = eval_graph_ideal(
                        ref_spec,
                        graph,
                        &inp,
                        graph.calls@.len() as int,
                    );
                    let sh = buffer_shape(ref_spec, &inp, ref_buf as int);
                    let t = (final_ideal.tensors)(sid as u32);
                    forall|p: Shape|
                        inside(sh, p) ==> value_agrees_exact(#[trigger] (t.at)(p), (t.at)(p))
                },
                _ => true,
            },
        forall|inp: InputState, execs: Seq<Execution>|
            input_valid(ref_spec, &inp) && execs.len() == graph.calls@.len()
                && #[trigger] execs_valid_prefix(
                ref_spec,
                graph,
                &inp,
                execs,
                graph.calls@.len() as int,
            ) ==> {
                &&& forall|k: int|
                    #![trigger graph.calls@[k]]
                    0 <= k < graph.calls@.len() ==> {
                        let mem_k = exec_graph_mem(ref_spec, graph, &inp, execs, k);
                        let cinp = call_input_state(ref_spec, graph, &inp, &mem_k, k);
                        call_inputs_ready(graph, &mem_k, k) && input_valid(
                            &graph.calls@[k].spec,
                            &cinp,
                        )
                    }
                &&& graph_final_obligations(
                    ref_spec,
                    graph,
                    &inp,
                    &exec_graph_mem(ref_spec, graph, &inp, execs, graph.calls@.len() as int),
                )
            },
    ensures
        graph_satisfied(ref_spec, graph),
{
    lemma_assemble_ideal_satisfied(ref_spec, graph, layout, composed);
    assert(graph_well_formed(ref_spec, graph));
    assert(graph_ideal_satisfied(ref_spec, graph));
    assert forall|inp: InputState, execs: Seq<Execution>|
        #![trigger input_valid(ref_spec, &inp), execs.len()]
        input_valid(ref_spec, &inp) && execs.len() == graph.calls@.len() && (forall|k: int|
            #![trigger graph.calls@[k], execs[k]]
            0 <= k < graph.calls@.len() ==> {
                let mem_k = exec_graph_mem(ref_spec, graph, &inp, execs, k);
                let cinp = call_input_state(ref_spec, graph, &inp, &mem_k, k);
                call_inputs_ready(graph, &mem_k, k) && input_valid(&graph.calls@[k].spec, &cinp)
                    ==> run_obligations(&graph.calls@[k].spec, &cinp, &execs[k])
            }) implies {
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
    } by {
        assert(execs_valid_prefix(ref_spec, graph, &inp, execs, graph.calls@.len() as int));
        assert(graph_final_obligations(
            ref_spec,
            graph,
            &inp,
            &exec_graph_mem(ref_spec, graph, &inp, execs, graph.calls@.len() as int),
        ));
    };
}

/// Complete verified graph decomposition checker.
///
/// - `GraphVerdict::Pass(cert)` guarantees `graph_satisfied(ref_spec, graph)`.
/// - `GraphVerdict::Fail(violation)` guarantees `!graph_satisfied(ref_spec, graph)`.
/// - `GraphVerdict::Inconclusive(reason)` reports conservative numerical bound overflow
///   or unsupported features without emitting a false rejection.
pub fn verify_graph_decomposition(ref_spec: &OpSpec, graph: &GraphSpec) -> (verdict: GraphVerdict)
    ensures
        verdict is Pass ==> graph_satisfied(ref_spec, graph),
        verdict is Fail ==> !graph_satisfied(ref_spec, graph),
{
    // 1. Structural well-formedness & interface compatibility.
    let layout = match check_graph_well_formed(ref_spec, graph) {
        Ok(l) => l,
        Err(v) => return GraphVerdict::Fail(v),
    };

    // 2. Ideal graph inlining into a single reference-domain DAG.
    let mut composed = match inline_graph_ideal(ref_spec, graph, &layout) {
        InlineOutcome::Composed(c) => c,
        InlineOutcome::Violation(v) => return GraphVerdict::Fail(v),
        InlineOutcome::Unsupported(reason) => {
            return GraphVerdict::Inconclusive(GraphInconclusive::Unsupported { reason });
        },
    };

    // 3. Exact ideal equivalence check and witness refutation across every output & state.
    let mut oi = 0;
    while oi < ref_spec.math.outputs.len()
        invariant
            graph_well_formed(ref_spec, graph),
            layout.valid(ref_spec, graph),
            composed.matches_ideal(ref_spec, graph),
            oi <= ref_spec.math.outputs.len(),
            forall|inp: InputState, k: int|
                #![trigger input_valid(ref_spec, &inp), ref_spec.math.outputs@[k]]
                input_valid(ref_spec, &inp) && 0 <= k < oi ==> {
                    let o = ref_spec.math.outputs@[k];
                    let sid = layout.ref_buf_to_slot@[o.target as int];
                    let final_ideal = eval_graph_ideal(
                        ref_spec,
                        graph,
                        &inp,
                        graph.calls@.len() as int,
                    );
                    let sh = buffer_shape(ref_spec, &inp, o.target as int);
                    let t = (final_ideal.tensors)(sid);
                    (final_ideal.init)(sid) && t.defined && t.dims == sh && forall|p: Shape|
                        inside(sh, p) ==> #[trigger] (t.at)(p) == eval_expr(
                            ref_spec,
                            &inp,
                            p,
                            Seq::empty(),
                            &o.body,
                        )
                },
        decreases ref_spec.math.outputs.len() - oi,
    {
        match check_one_output_ideal(ref_spec, graph, &layout, &mut composed, oi) {
            IdealCheckStep::Matched => {},
            IdealCheckStep::Failed(v) => return GraphVerdict::Fail(v),
            IdealCheckStep::Inconclusive(inc) => return GraphVerdict::Inconclusive(inc),
        }
        oi += 1;
    }

    // 3b. Exact external output & persistent state write multiplicity (`effects_satisfied`).
    if let Err(v) = check_external_write_multiplicity(ref_spec, graph) {
        return GraphVerdict::Fail(v);
    }
    // 4. Domain constraints & non-emptiness witness.

    if !ref_spec.domain.constraints.is_empty() {
        return GraphVerdict::Inconclusive(
            GraphInconclusive::Unsupported { reason: UnsupportedReason::UnsupportedExpr },
        );
    }
    let Some(_witness) = find_valid_witness(ref_spec) else {
        return GraphVerdict::Inconclusive(
            GraphInconclusive::Unsupported {
                reason: UnsupportedReason::DomainNonEmptinessUnproved,
            },
        );
    };

    // 5. Completed-real forward error propagation & concrete obligation soundness.
    let output_envelopes = match check_graph_numerics(ref_spec, graph, &layout, &composed) {
        Ok(envs) => envs,
        Err(inc) => return GraphVerdict::Inconclusive(inc),
    };

    // 6. Collect verified outputs/states summary and assemble `graph_satisfied`.
    let mut verified_outputs: Vec<u32> = Vec::new();
    let mut verified_states: Vec<u32> = Vec::new();
    let mut sid = 0;
    while sid < graph.slots.len()
        invariant
            sid <= graph.slots.len(),
        decreases graph.slots.len() - sid,
    {
        match graph.slots[sid].kind {
            SlotKind::ExternalOut { ref_buf } => verified_outputs.push(ref_buf),
            SlotKind::State { ref_buf } => verified_states.push(ref_buf),
            _ => {},
        }
        sid += 1;
    }

    proof {
        lemma_assemble_graph_satisfied(ref_spec, graph, &layout, &composed);
    }
    GraphVerdict::Pass(
        GraphCertificate {
            call_count: graph.calls.len(),
            slot_count: graph.slots.len(),
            verified_outputs,
            verified_states,
            output_envelopes,
        },
    )
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::verigraph::extract::extract_cut_spec;
    use verimath_model::number::{CoreDy, CoreValueRange};
    use verimath_model::opspec::{
        Access, BinaryOp, BufferDecl, Domain, Effects, Expr, Extent, Math, Mode, Numerics, OpSpec,
        OutputDef, ReduceKind, ScalarDecl, Storage, TolerancePolicy, ToleranceScale, UnaryOp,
        ValueId,
    };

    fn cshape(dims: &[u64]) -> Vec<Extent> {
        dims.iter().map(|&val| Extent::Const { val }).collect()
    }

    fn dy(m: i128, e: i64) -> CoreDy {
        CoreDy { m, e }
    }

    fn unit_range() -> CoreValueRange {
        CoreValueRange {
            lo: dy(-1, 0),
            hi: dy(1, 0),
        }
    }

    fn eps_range() -> CoreValueRange {
        CoreValueRange {
            lo: dy(1, 0),
            hi: dy(1, 0),
        }
    }

    fn tol_exact(exp: i64) -> TolerancePolicy {
        TolerancePolicy::Bounded {
            abs_tol: dy(1, exp),
            rel_tol: dy(1, exp),
            scale: ToleranceScale::Exact,
        }
    }

    struct Dag(Vec<Expr>);

    impl Dag {
        fn new() -> Self {
            Self(Vec::new())
        }

        fn push(&mut self, op: Expr) -> ValueId {
            let node = self.0.len() as u32;
            self.0.push(op);
            ValueId { node, output: 0 }
        }

        fn read_1d(&mut self, buf: u32, idx: ValueId) -> ValueId {
            self.push(Expr::Read { buf, index: idx })
        }

        fn read_2d(&mut self, buf: u32, row: ValueId, col: ValueId, cols: u64) -> ValueId {
            let w = self.push(Expr::IntLit {
                int_val: cols as i64,
            });
            let rw = self.push(Expr::Binary {
                binary_op: BinaryOp::Mul,
                lhs: row,
                rhs: w,
            });
            let idx = self.push(Expr::Binary {
                binary_op: BinaryOp::Add,
                lhs: rw,
                rhs: col,
            });
            self.push(Expr::Read { buf, index: idx })
        }

        fn add(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
            self.push(Expr::Binary {
                binary_op: BinaryOp::Add,
                lhs,
                rhs,
            })
        }

        fn mul(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
            self.push(Expr::Binary {
                binary_op: BinaryOp::Mul,
                lhs,
                rhs,
            })
        }

        fn div(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
            self.push(Expr::Binary {
                binary_op: BinaryOp::Div,
                lhs,
                rhs,
            })
        }

        fn rsqrt(&mut self, arg: ValueId) -> ValueId {
            self.push(Expr::Unary {
                unary_op: UnaryOp::Rsqrt,
                arg,
            })
        }

        fn row_rms_scale_from_sum_inputs(
            &mut self,
            buf_a: u32,
            buf_b: u32,
            eps_scalar: u32,
            cols: u64,
        ) -> ValueId {
            let lo = self.push(Expr::IntLit { int_val: 0 });
            let hi = self.push(Expr::IntLit {
                int_val: cols as i64,
            });
            let row = self.push(Expr::Coord { axis: 0 });
            let k = self.push(Expr::Local { depth: 0 });
            let va = self.read_2d(buf_a, row, k, cols);
            let vb = self.read_2d(buf_b, row, k, cols);
            let hk = self.add(va, vb);
            let sq = self.mul(hk, hk);
            let sum = self.push(Expr::Reduce {
                kind: ReduceKind::Sum,
                lo,
                hi,
                body: sq,
            });
            let inv_n = self.push(Expr::RealLit {
                real_val: dy(cols as i128, 0),
            });
            let ms = self.div(sum, inv_n);
            let eps = self.push(Expr::Scalar { id: eps_scalar });
            let shifted = self.add(ms, eps);
            self.rsqrt(shifted)
        }
    }

    fn make_spec(
        scalars: Vec<ScalarDecl>,
        buffers: Vec<BufferDecl>,
        access: Vec<Access>,
        null_slot_protected: Vec<bool>,
        nodes: Vec<Expr>,
        outputs: Vec<OutputDef>,
        default_tolerance: TolerancePolicy,
        output_tolerance: Vec<Option<TolerancePolicy>>,
        min_acc_dtype: Storage,
    ) -> OpSpec {
        OpSpec {
            domain: Domain {
                dims: Vec::new(),
                scalars,
                buffers,
                constraints: Vec::new(),
            },
            effects: Effects {
                access,
                null_slot_protected,
            },
            math: Math { nodes, outputs },
            numerics: Numerics {
                mode: Mode::ExactAlgebraic,
                min_acc_dtype,
                require_finite: true,
                default_tolerance: Some(default_tolerance),
                output_tolerance,
            },
        }
    }

    fn f32_buf(shape: &[u64], range: Option<CoreValueRange>) -> BufferDecl {
        BufferDecl {
            dtype: Storage::F32,
            shape: cshape(shape),
            value_range: range,
            elem_invariant: None,
        }
    }

    fn f32_eps_scalar() -> ScalarDecl {
        ScalarDecl {
            dtype: Storage::F32,
            binds_dim: None,
            positive: true,
            value_range: Some(eps_range()),
        }
    }

    /// Build the single untouched `RMSNorm + Residual` reference spec:
    /// `h = x + r`, `s = rsqrt(row_mean(h * h) + eps)`, `y = (h * s) * w`, `z = h + y`.
    /// Returns `(spec, h_id, s_id, y_id, z_id)`.
    fn build_rmsnorm_residual_ref(
        rows: u64,
        cols: u64,
        ref_tol: TolerancePolicy,
    ) -> (OpSpec, ValueId, ValueId, ValueId, ValueId) {
        let mut d = Dag::new();
        let c0 = d.push(Expr::Coord { axis: 0 });
        let c1 = d.push(Expr::Coord { axis: 1 });
        let x = d.read_2d(0, c0, c1, cols);
        let r = d.read_2d(1, c0, c1, cols);
        let h = d.add(x, r);
        let s = d.row_rms_scale_from_sum_inputs(0, 1, 0, cols);
        let hs = d.mul(h, s);
        let c1_w = d.push(Expr::Coord { axis: 1 });
        let w = d.read_1d(2, c1_w);
        let y = d.mul(hs, w);
        let z = d.add(h, y);
        let spec = make_spec(
            vec![f32_eps_scalar()],
            vec![
                f32_buf(&[rows, cols], Some(unit_range())),
                f32_buf(&[rows, cols], Some(unit_range())),
                f32_buf(&[1, cols], Some(unit_range())),
                f32_buf(&[rows, cols], None),
                f32_buf(&[rows, cols], None),
            ],
            vec![Access::In, Access::In, Access::In, Access::Out, Access::Out],
            vec![false; 5],
            d.0,
            vec![
                OutputDef { target: 3, body: y },
                OutputDef { target: 4, body: z },
            ],
            ref_tol,
            vec![None; 5],
            Storage::F32,
        );
        (spec, h, s, y, z)
    }

    fn build_add_2d_kernel(
        rows: u64,
        cols: u64,
        in_dtype: Storage,
        out_dtype: Storage,
        tol: TolerancePolicy,
    ) -> OpSpec {
        let mut d = Dag::new();
        let c0 = d.push(Expr::Coord { axis: 0 });
        let c1 = d.push(Expr::Coord { axis: 1 });
        let a = d.read_2d(0, c0, c1, cols);
        let b = d.read_2d(1, c0, c1, cols);
        let sum = d.add(a, b);
        make_spec(
            vec![],
            vec![
                BufferDecl {
                    dtype: in_dtype,
                    shape: cshape(&[rows, cols]),
                    value_range: None,
                    elem_invariant: None,
                },
                BufferDecl {
                    dtype: Storage::F32,
                    shape: cshape(&[rows, cols]),
                    value_range: None,
                    elem_invariant: None,
                },
                BufferDecl {
                    dtype: out_dtype,
                    shape: cshape(&[rows, cols]),
                    value_range: None,
                    elem_invariant: None,
                },
            ],
            vec![Access::In, Access::In, Access::Out],
            vec![false; 3],
            d.0,
            vec![OutputDef {
                target: 2,
                body: sum,
            }],
            tol,
            vec![None; 3],
            Storage::F32,
        )
    }

    fn build_rms_scale_kernel(
        rows: u64,
        cols: u64,
        h_dtype: Storage,
        tol: TolerancePolicy,
    ) -> OpSpec {
        let mut d = Dag::new();
        let lo = d.push(Expr::IntLit { int_val: 0 });
        let hi = d.push(Expr::IntLit {
            int_val: cols as i64,
        });
        let row = d.push(Expr::Coord { axis: 0 });
        let k = d.push(Expr::Local { depth: 0 });
        let hk = d.read_2d(0, row, k, cols);
        let sq = d.mul(hk, hk);
        let sum = d.push(Expr::Reduce {
            kind: ReduceKind::Sum,
            lo,
            hi,
            body: sq,
        });
        let inv_n = d.push(Expr::RealLit {
            real_val: dy(cols as i128, 0),
        });
        let ms = d.div(sum, inv_n);
        let eps = d.push(Expr::Scalar { id: 0 });
        let shifted = d.add(ms, eps);
        let s = d.rsqrt(shifted);
        make_spec(
            vec![f32_eps_scalar()],
            vec![
                BufferDecl {
                    dtype: h_dtype,
                    shape: cshape(&[rows, cols]),
                    value_range: None,
                    elem_invariant: None,
                },
                f32_buf(&[rows, 1], None),
            ],
            vec![Access::In, Access::Out],
            vec![false; 2],
            d.0,
            vec![OutputDef { target: 1, body: s }],
            tol,
            vec![None; 2],
            Storage::F32,
        )
    }

    fn build_scale_mul_kernel(
        rows: u64,
        cols: u64,
        h_dtype: Storage,
        transpose_s_axis: bool,
        tol: TolerancePolicy,
    ) -> OpSpec {
        let mut d = Dag::new();
        let c0 = d.push(Expr::Coord { axis: 0 });
        let c1 = d.push(Expr::Coord { axis: 1 });
        let h = d.read_2d(0, c0, c1, cols);
        let s_idx = if transpose_s_axis { c1 } else { c0 };
        let s = d.read_1d(1, s_idx);
        let hs = d.mul(h, s);
        let c1_w = d.push(Expr::Coord { axis: 1 });
        let w = d.read_1d(2, c1_w);
        let y = d.mul(hs, w);
        make_spec(
            vec![],
            vec![
                BufferDecl {
                    dtype: h_dtype,
                    shape: cshape(&[rows, cols]),
                    value_range: None,
                    elem_invariant: None,
                },
                f32_buf(&[rows, 1], None),
                f32_buf(&[1, cols], None),
                f32_buf(&[rows, cols], None),
            ],
            vec![Access::In, Access::In, Access::In, Access::Out],
            vec![false; 4],
            d.0,
            vec![OutputDef { target: 3, body: y }],
            tol,
            vec![None; 4],
            Storage::F32,
        )
    }

    fn build_stage1_h_s_kernel(
        rows: u64,
        cols: u64,
        h_dtype: Storage,
        h_tol: Option<TolerancePolicy>,
        default_tol: TolerancePolicy,
    ) -> OpSpec {
        let mut d = Dag::new();
        let c0 = d.push(Expr::Coord { axis: 0 });
        let c1 = d.push(Expr::Coord { axis: 1 });
        let x = d.read_2d(0, c0, c1, cols);
        let r = d.read_2d(1, c0, c1, cols);
        let h = d.add(x, r);
        let s = d.row_rms_scale_from_sum_inputs(0, 1, 0, cols);
        make_spec(
            vec![f32_eps_scalar()],
            vec![
                f32_buf(&[rows, cols], None),
                f32_buf(&[rows, cols], None),
                BufferDecl {
                    dtype: h_dtype,
                    shape: cshape(&[rows, cols]),
                    value_range: None,
                    elem_invariant: None,
                },
                f32_buf(&[rows, 1], None),
            ],
            vec![Access::In, Access::In, Access::Out, Access::Out],
            vec![false; 4],
            d.0,
            vec![
                OutputDef { target: 2, body: h },
                OutputDef { target: 3, body: s },
            ],
            default_tol,
            vec![None, None, h_tol, None],
            Storage::F32,
        )
    }

    fn build_stage2_y_z_kernel(
        rows: u64,
        cols: u64,
        h_dtype: Storage,
        tol: TolerancePolicy,
    ) -> OpSpec {
        let mut d = Dag::new();
        let c0 = d.push(Expr::Coord { axis: 0 });
        let c1 = d.push(Expr::Coord { axis: 1 });
        let h = d.read_2d(0, c0, c1, cols);
        let s = d.read_1d(1, c0);
        let hs = d.mul(h, s);
        let c1_w = d.push(Expr::Coord { axis: 1 });
        let w = d.read_1d(2, c1_w);
        let y = d.mul(hs, w);
        let z = d.add(h, y);
        make_spec(
            vec![],
            vec![
                BufferDecl {
                    dtype: h_dtype,
                    shape: cshape(&[rows, cols]),
                    value_range: None,
                    elem_invariant: None,
                },
                f32_buf(&[rows, 1], None),
                f32_buf(&[1, cols], None),
                f32_buf(&[rows, cols], None),
                f32_buf(&[rows, cols], None),
            ],
            vec![Access::In, Access::In, Access::In, Access::Out, Access::Out],
            vec![false; 5],
            d.0,
            vec![
                OutputDef { target: 3, body: y },
                OutputDef { target: 4, body: z },
            ],
            tol,
            vec![None; 5],
            Storage::F32,
        )
    }

    fn rmsnorm_base_slots(rows: u64, cols: u64) -> Vec<SlotDecl> {
        vec![
            SlotDecl {
                kind: SlotKind::ExternalIn { ref_buf: 0 },
                dtype: Storage::F32,
                shape: cshape(&[rows, cols]),
                value_range: Some(unit_range()),
            },
            SlotDecl {
                kind: SlotKind::ExternalIn { ref_buf: 1 },
                dtype: Storage::F32,
                shape: cshape(&[rows, cols]),
                value_range: Some(unit_range()),
            },
            SlotDecl {
                kind: SlotKind::ExternalIn { ref_buf: 2 },
                dtype: Storage::F32,
                shape: cshape(&[1, cols]),
                value_range: Some(unit_range()),
            },
            SlotDecl {
                kind: SlotKind::ExternalOut { ref_buf: 3 },
                dtype: Storage::F32,
                shape: cshape(&[rows, cols]),
                value_range: None,
            },
            SlotDecl {
                kind: SlotKind::ExternalOut { ref_buf: 4 },
                dtype: Storage::F32,
                shape: cshape(&[rows, cols]),
                value_range: None,
            },
        ]
    }

    #[test]
    fn rmsnorm_residual_single_ref_passes_all_three_realizations_and_exact_cut_liveness() {
        let rows = 4;
        let cols = 8;
        let (ref_spec, h_id, s_id, y_id, z_id) =
            build_rmsnorm_residual_ref(rows, cols, tol_exact(-8));
        let k_tol = tol_exact(-20);

        // Realization 1: unfused 4-kernel decomposition (`add`, `rms_scale`, `scale_mul`, `res_add`).
        let mut slots_unfused = rmsnorm_base_slots(rows, cols);
        slots_unfused.push(SlotDecl {
            kind: SlotKind::Intermediate,
            dtype: Storage::F32,
            shape: cshape(&[rows, cols]),
            value_range: None,
        });
        slots_unfused.push(SlotDecl {
            kind: SlotKind::Intermediate,
            dtype: Storage::F32,
            shape: cshape(&[rows, 1]),
            value_range: None,
        });
        let g_unfused = GraphSpec {
            slots: slots_unfused,
            states: vec![],
            calls: vec![
                CallCut {
                    spec: build_add_2d_kernel(rows, cols, Storage::F32, Storage::F32, k_tol),
                    binding: CallBinding {
                        dims: vec![],
                        scalars: vec![],
                        buffers: vec![0, 1, 5],
                    },
                },
                CallCut {
                    spec: build_rms_scale_kernel(rows, cols, Storage::F32, k_tol),
                    binding: CallBinding {
                        dims: vec![],
                        scalars: vec![0],
                        buffers: vec![5, 6],
                    },
                },
                CallCut {
                    spec: build_scale_mul_kernel(rows, cols, Storage::F32, false, k_tol),
                    binding: CallBinding {
                        dims: vec![],
                        scalars: vec![],
                        buffers: vec![5, 6, 2, 3],
                    },
                },
                CallCut {
                    spec: build_add_2d_kernel(rows, cols, Storage::F32, Storage::F32, k_tol),
                    binding: CallBinding {
                        dims: vec![],
                        scalars: vec![],
                        buffers: vec![5, 3, 4],
                    },
                },
            ],
        };
        let v1 = verify_graph_decomposition(&ref_spec, &g_unfused);
        match v1 {
            GraphVerdict::Pass(cert) => {
                assert_eq!(cert.call_count, 4);
                assert_eq!(cert.slot_count, 7);
                assert_eq!(cert.verified_outputs, vec![3, 4]);
                assert!(cert.verified_states.is_empty());
            }
            other => panic!("expected Pass for unfused realization, got {other:?}"),
        }

        // Realization 2: fully fused single kernel.
        let (fused_k, _, _, _, _) = build_rmsnorm_residual_ref(rows, cols, k_tol);
        let g_fused = GraphSpec {
            slots: rmsnorm_base_slots(rows, cols),
            states: vec![],
            calls: vec![CallCut {
                spec: fused_k,
                binding: CallBinding {
                    dims: vec![],
                    scalars: vec![0],
                    buffers: vec![0, 1, 2, 3, 4],
                },
            }],
        };
        let v2 = verify_graph_decomposition(&ref_spec, &g_fused);
        match v2 {
            GraphVerdict::Pass(cert) => {
                assert_eq!(cert.call_count, 1);
                assert_eq!(cert.slot_count, 5);
            }
            other => panic!("expected Pass for fused realization, got {other:?}"),
        }

        // Realization 3: re-cut after `s` carrying both `h[4, 8]` and `s[4, 1]` across 2 kernels.
        let mut slots_recut = rmsnorm_base_slots(rows, cols);
        slots_recut.push(SlotDecl {
            kind: SlotKind::Intermediate,
            dtype: Storage::F32,
            shape: cshape(&[rows, cols]),
            value_range: None,
        });
        slots_recut.push(SlotDecl {
            kind: SlotKind::Intermediate,
            dtype: Storage::F32,
            shape: cshape(&[rows, 1]),
            value_range: None,
        });
        let g_recut = GraphSpec {
            slots: slots_recut,
            states: vec![],
            calls: vec![
                CallCut {
                    spec: build_stage1_h_s_kernel(rows, cols, Storage::F32, None, k_tol),
                    binding: CallBinding {
                        dims: vec![],
                        scalars: vec![0],
                        buffers: vec![0, 1, 5, 6],
                    },
                },
                CallCut {
                    spec: build_stage2_y_z_kernel(rows, cols, Storage::F32, k_tol),
                    binding: CallBinding {
                        dims: vec![],
                        scalars: vec![],
                        buffers: vec![5, 6, 2, 3, 4],
                    },
                },
            ],
        };
        let v3 = verify_graph_decomposition(&ref_spec, &g_recut);
        match v3 {
            GraphVerdict::Pass(cert) => {
                assert_eq!(cert.call_count, 2);
                assert_eq!(cert.slot_count, 7);
            }
            other => panic!("expected Pass for re-cut realization, got {other:?}"),
        }

        // Exact cut liveness via `extract_cut_spec`:
        // (i) Cut up to `y` while `z` stays external MUST export `h` (missing `h` is rejected).
        let nodes_up_to_y: Vec<u32> = (0..=y_id.node).collect();
        let cut_missing_h = CutRegion {
            nodes: nodes_up_to_y.clone(),
            cut_inputs: vec![],
            intermediate_outputs: vec![],
            default_tolerance: k_tol,
            mode: Mode::ExactAlgebraic,
            min_acc_dtype: Storage::F32,
        };
        assert_eq!(
            extract_cut_spec(&ref_spec, &cut_missing_h).unwrap_err(),
            CutExtractError::MissingLiveOutSpec { node: h_id.node }
        );
        let cut_with_h = CutRegion {
            nodes: nodes_up_to_y,
            cut_inputs: vec![],
            intermediate_outputs: vec![CutOutputOverride {
                value: h_id,
                dtype: Storage::F32,
                shape: cshape(&[rows, cols]),
                tolerance: None,
            }],
            default_tolerance: k_tol,
            mode: Mode::ExactAlgebraic,
            min_acc_dtype: Storage::F32,
        };
        let ext_y_h = extract_cut_spec(&ref_spec, &cut_with_h).unwrap();
        assert_eq!(ext_y_h.live_outs, vec![h_id, y_id]);

        // (ii) Re-cut after `s` exports `{h, s}` cleanly.
        let nodes_up_to_s: Vec<u32> = (0..=s_id.node).collect();
        let cut_s = CutRegion {
            nodes: nodes_up_to_s,
            cut_inputs: vec![],
            intermediate_outputs: vec![
                CutOutputOverride {
                    value: h_id,
                    dtype: Storage::F32,
                    shape: cshape(&[rows, cols]),
                    tolerance: None,
                },
                CutOutputOverride {
                    value: s_id,
                    dtype: Storage::F32,
                    shape: cshape(&[rows, 1]),
                    tolerance: None,
                },
            ],
            default_tolerance: k_tol,
            mode: Mode::ExactAlgebraic,
            min_acc_dtype: Storage::F32,
        };
        let ext_s = extract_cut_spec(&ref_spec, &cut_s).unwrap();
        assert_eq!(ext_s.live_outs, vec![h_id, s_id]);

        // (iii) Fusing `{y, z}` keeps `h` and `s` completely internal.
        let all_nodes: Vec<u32> = (0..ref_spec.math.nodes.len() as u32).collect();
        let cut_all = CutRegion {
            nodes: all_nodes,
            cut_inputs: vec![],
            intermediate_outputs: vec![],
            default_tolerance: k_tol,
            mode: Mode::ExactAlgebraic,
            min_acc_dtype: Storage::F32,
        };
        let ext_all = extract_cut_spec(&ref_spec, &cut_all).unwrap();
        assert_eq!(ext_all.live_outs, vec![y_id, z_id]);
    }

    #[test]
    fn transposed_broadcast_axis_fails_on_square_matrix() {
        let n = 4;
        let (ref_spec, _, _, _, _) = build_rmsnorm_residual_ref(n, n, tol_exact(-8));
        let k_tol = tol_exact(-20);
        let mut slots = rmsnorm_base_slots(n, n);
        slots.push(SlotDecl {
            kind: SlotKind::Intermediate,
            dtype: Storage::F32,
            shape: cshape(&[n, n]),
            value_range: None,
        });
        slots.push(SlotDecl {
            kind: SlotKind::Intermediate,
            dtype: Storage::F32,
            shape: cshape(&[n, 1]),
            value_range: None,
        });
        let g_bad = GraphSpec {
            slots,
            states: vec![],
            calls: vec![
                CallCut {
                    spec: build_add_2d_kernel(n, n, Storage::F32, Storage::F32, k_tol),
                    binding: CallBinding {
                        dims: vec![],
                        scalars: vec![],
                        buffers: vec![0, 1, 5],
                    },
                },
                CallCut {
                    spec: build_rms_scale_kernel(n, n, Storage::F32, k_tol),
                    binding: CallBinding {
                        dims: vec![],
                        scalars: vec![0],
                        buffers: vec![5, 6],
                    },
                },
                // Bug: reads `s` using `Coord(1)` instead of `Coord(0)` on square `[4, 4]`.
                CallCut {
                    spec: build_scale_mul_kernel(n, n, Storage::F32, true, k_tol),
                    binding: CallBinding {
                        dims: vec![],
                        scalars: vec![],
                        buffers: vec![5, 6, 2, 3],
                    },
                },
                CallCut {
                    spec: build_add_2d_kernel(n, n, Storage::F32, Storage::F32, k_tol),
                    binding: CallBinding {
                        dims: vec![],
                        scalars: vec![],
                        buffers: vec![5, 3, 4],
                    },
                },
            ],
        };
        let verdict = verify_graph_decomposition(&ref_spec, &g_bad);
        match verdict {
            GraphVerdict::Fail(GraphViolation::SemanticMismatch {
                ref_buf: 3,
                is_state: false,
                diff:
                    DependencyDiff::WrongCoordAxis {
                        expected_axis: 0,
                        actual_axis: 1,
                    },
                ..
            }) => {}
            other => panic!("expected SemanticMismatch WrongCoordAxis(0, 1), got {other:?}"),
        }
    }

    #[test]
    fn dual_residual_norm_reordering_passes_and_swapped_residuals_fail_under_any_order() {
        let rows = 4;
        let cols = 8;
        // Reference: `y0 = norm(x + r0, w)`, `y1 = norm(x + r1, w)`.
        // Buffers: 0: x, 1: r0, 2: r1, 3: w, 4: y0 (Out), 5: y1 (Out).
        let mut d = Dag::new();
        let c0 = d.push(Expr::Coord { axis: 0 });
        let c1 = d.push(Expr::Coord { axis: 1 });
        let x = d.read_2d(0, c0, c1, cols);
        let r0 = d.read_2d(1, c0, c1, cols);
        let r1 = d.read_2d(2, c0, c1, cols);
        let w = d.read_1d(3, c1);
        let h0 = d.add(x, r0);
        let s0 = d.row_rms_scale_from_sum_inputs(0, 1, 0, cols);
        let h0s0 = d.mul(h0, s0);
        let y0 = d.mul(h0s0, w);
        let h1 = d.add(x, r1);
        let s1 = d.row_rms_scale_from_sum_inputs(0, 2, 0, cols);
        let h1s1 = d.mul(h1, s1);
        let y1 = d.mul(h1s1, w);
        let ref_spec = make_spec(
            vec![f32_eps_scalar()],
            vec![
                f32_buf(&[rows, cols], Some(unit_range())),
                f32_buf(&[rows, cols], Some(unit_range())),
                f32_buf(&[rows, cols], Some(unit_range())),
                f32_buf(&[1, cols], Some(unit_range())),
                f32_buf(&[rows, cols], None),
                f32_buf(&[rows, cols], None),
            ],
            vec![
                Access::In,
                Access::In,
                Access::In,
                Access::In,
                Access::Out,
                Access::Out,
            ],
            vec![false; 6],
            d.0,
            vec![
                OutputDef {
                    target: 4,
                    body: y0,
                },
                OutputDef {
                    target: 5,
                    body: y1,
                },
            ],
            tol_exact(-8),
            vec![None; 6],
            Storage::F32,
        );

        let k_tol = tol_exact(-20);
        let build_branch_kernel = || {
            let mut dk = Dag::new();
            let kc0 = dk.push(Expr::Coord { axis: 0 });
            let kc1 = dk.push(Expr::Coord { axis: 1 });
            let kx = dk.read_2d(0, kc0, kc1, cols);
            let kr = dk.read_2d(1, kc0, kc1, cols);
            let kw = dk.read_1d(2, kc1);
            let kh = dk.add(kx, kr);
            let ks = dk.row_rms_scale_from_sum_inputs(0, 1, 0, cols);
            let khs = dk.mul(kh, ks);
            let ky = dk.mul(khs, kw);
            make_spec(
                vec![f32_eps_scalar()],
                vec![
                    f32_buf(&[rows, cols], None),
                    f32_buf(&[rows, cols], None),
                    f32_buf(&[1, cols], None),
                    f32_buf(&[rows, cols], None),
                ],
                vec![Access::In, Access::In, Access::In, Access::Out],
                vec![false; 4],
                dk.0,
                vec![OutputDef {
                    target: 3,
                    body: ky,
                }],
                k_tol,
                vec![None; 4],
                Storage::F32,
            )
        };

        let make_graph = |swap_residuals: bool, reorder_calls: bool| {
            let slots = vec![
                SlotDecl {
                    kind: SlotKind::ExternalIn { ref_buf: 0 },
                    dtype: Storage::F32,
                    shape: cshape(&[rows, cols]),
                    value_range: Some(unit_range()),
                },
                SlotDecl {
                    kind: SlotKind::ExternalIn { ref_buf: 1 },
                    dtype: Storage::F32,
                    shape: cshape(&[rows, cols]),
                    value_range: Some(unit_range()),
                },
                SlotDecl {
                    kind: SlotKind::ExternalIn { ref_buf: 2 },
                    dtype: Storage::F32,
                    shape: cshape(&[rows, cols]),
                    value_range: Some(unit_range()),
                },
                SlotDecl {
                    kind: SlotKind::ExternalIn { ref_buf: 3 },
                    dtype: Storage::F32,
                    shape: cshape(&[1, cols]),
                    value_range: Some(unit_range()),
                },
                SlotDecl {
                    kind: SlotKind::ExternalOut { ref_buf: 4 },
                    dtype: Storage::F32,
                    shape: cshape(&[rows, cols]),
                    value_range: None,
                },
                SlotDecl {
                    kind: SlotKind::ExternalOut { ref_buf: 5 },
                    dtype: Storage::F32,
                    shape: cshape(&[rows, cols]),
                    value_range: None,
                },
            ];
            let (r_for_y0, r_for_y1) = if swap_residuals { (2, 1) } else { (1, 2) };
            let call_y0 = CallCut {
                spec: build_branch_kernel(),
                binding: CallBinding {
                    dims: vec![],
                    scalars: vec![0],
                    buffers: vec![0, r_for_y0, 3, 4],
                },
            };
            let call_y1 = CallCut {
                spec: build_branch_kernel(),
                binding: CallBinding {
                    dims: vec![],
                    scalars: vec![0],
                    buffers: vec![0, r_for_y1, 3, 5],
                },
            };
            let calls = if reorder_calls {
                vec![call_y1, call_y0]
            } else {
                vec![call_y0, call_y1]
            };
            GraphSpec {
                slots,
                states: vec![],
                calls,
            }
        };

        // 1. Original order, correct residuals -> Pass.
        assert!(matches!(
            verify_graph_decomposition(&ref_spec, &make_graph(false, false)),
            GraphVerdict::Pass(_)
        ));
        // 2. Reordered calls, correct residuals -> Pass.
        assert!(matches!(
            verify_graph_decomposition(&ref_spec, &make_graph(false, true)),
            GraphVerdict::Pass(_)
        ));
        // 3. Original order, swapped r0/r1 -> Fail with exact output/input diagnostic.
        match verify_graph_decomposition(&ref_spec, &make_graph(true, false)) {
            GraphVerdict::Fail(GraphViolation::SemanticMismatch {
                ref_buf: 4,
                is_state: false,
                diff:
                    DependencyDiff::WrongBufferRead {
                        expected_buf: 1,
                        actual_buf: 2,
                    },
                ..
            }) => {}
            other => panic!("expected WrongBufferRead(1, 2) on ref_buf 4, got {other:?}"),
        }
        // 4. Reordered calls AND swapped r0/r1 -> Fail with exact same diagnostic.
        match verify_graph_decomposition(&ref_spec, &make_graph(true, true)) {
            GraphVerdict::Fail(GraphViolation::SemanticMismatch {
                ref_buf: 4,
                is_state: false,
                diff:
                    DependencyDiff::WrongBufferRead {
                        expected_buf: 1,
                        actual_buf: 2,
                    },
                ..
            }) => {}
            other => panic!("expected WrongBufferRead(1, 2) under reordering, got {other:?}"),
        }
    }

    #[test]
    fn three_call_residual_rmsnorm_accounts_for_intermediate_precision() {
        use crate::verigraph::propagate_chain_envelopes;

        let (rows, cols) = (4, 8);
        let kernel = tol_exact(-20);
        let call = |spec, scalars, buffers| CallCut {
            spec,
            binding: CallBinding {
                dims: vec![],
                scalars,
                buffers,
            },
        };
        let build = |dtype| {
            let mut slots = rmsnorm_base_slots(rows, cols);
            slots.push(SlotDecl {
                kind: SlotKind::Intermediate,
                dtype,
                shape: cshape(&[rows, cols]),
                value_range: None,
            });
            slots.push(SlotDecl {
                kind: SlotKind::Intermediate,
                dtype: Storage::F32,
                shape: cshape(&[rows, 1]),
                value_range: None,
            });
            let add =
                build_add_2d_kernel(rows, cols, Storage::F32, dtype, TolerancePolicy::ExactBits);
            let scale = build_rms_scale_kernel(rows, cols, dtype, kernel);
            let output = build_stage2_y_z_kernel(rows, cols, dtype, kernel);
            GraphSpec {
                slots,
                states: vec![],
                calls: vec![
                    call(add, vec![], vec![0, 1, 5]),
                    call(scale, vec![0], vec![5, 6]),
                    call(output, vec![], vec![5, 6, 2, 3, 4]),
                ],
            }
        };
        let (tight, ..) = build_rmsnorm_residual_ref(rows, cols, tol_exact(-10));
        let (loose, ..) = build_rmsnorm_residual_ref(rows, cols, tol_exact(-2));
        let fp = build(Storage::F32);
        let bf = build(Storage::Bf16);
        let GraphVerdict::Pass(full) = verify_graph_decomposition(&tight, &fp) else {
            panic!("expected the FP32 residual to fit the tight budget")
        };
        assert!(matches!(
            verify_graph_decomposition(&tight, &bf),
            GraphVerdict::Inconclusive(GraphInconclusive::ErrorBudgetExceeded { .. })
        ));
        let result = verify_graph_decomposition(&loose, &bf);
        let GraphVerdict::Pass(reduced) = result else {
            panic!("expected the BF16 residual to fit the loose budget, got {result:?}")
        };
        assert_eq!(reduced.call_count, 3);
        let chain = propagate_chain_envelopes(&loose, &bf).unwrap();
        for ((buf, a), (other, b)) in full.output_envelopes.iter().zip(&reduced.output_envelopes) {
            assert_eq!(buf, other);
            assert!(crate::numerics::dy_lt(a.max_abs_err, b.max_abs_err));
            assert_eq!(*b, chain[*buf as usize].unwrap().envelope);
        }
    }

    #[test]
    fn bf16_intermediate_h_returns_inconclusive_on_tight_budget_and_pass_on_sufficient_budget() {
        let rows = 4;
        let cols = 8;
        let k_tol = tol_exact(-20);
        let build_bf16_recut = || {
            let mut slots = rmsnorm_base_slots(rows, cols);
            slots.push(SlotDecl {
                kind: SlotKind::Intermediate,
                dtype: Storage::Bf16,
                shape: cshape(&[rows, cols]),
                value_range: None,
            });
            slots.push(SlotDecl {
                kind: SlotKind::Intermediate,
                dtype: Storage::F32,
                shape: cshape(&[rows, 1]),
                value_range: None,
            });
            GraphSpec {
                slots,
                states: vec![],
                calls: vec![
                    CallCut {
                        spec: build_stage1_h_s_kernel(
                            rows,
                            cols,
                            Storage::Bf16,
                            Some(TolerancePolicy::ExactBits),
                            k_tol,
                        ),
                        binding: CallBinding {
                            dims: vec![],
                            scalars: vec![0],
                            buffers: vec![0, 1, 5, 6],
                        },
                    },
                    CallCut {
                        spec: build_stage2_y_z_kernel(rows, cols, Storage::Bf16, k_tol),
                        binding: CallBinding {
                            dims: vec![],
                            scalars: vec![],
                            buffers: vec![5, 6, 2, 3, 4],
                        },
                    },
                ],
            }
        };

        // Tight output budget (`2^-10`): BF16 rounding on `h` (~2^-8 * |h|) exceeds budget
        // -> MUST return `Inconclusive(ErrorBudgetExceeded)`, NEVER `Fail`!
        let (ref_tight, _, _, _, _) = build_rmsnorm_residual_ref(rows, cols, tol_exact(-10));
        match verify_graph_decomposition(&ref_tight, &build_bf16_recut()) {
            GraphVerdict::Inconclusive(GraphInconclusive::ErrorBudgetExceeded {
                ref_buf,
                propagated,
                ..
            }) => {
                assert!(ref_buf == 3 || ref_buf == 4);
                assert!(propagated.max_abs_err.m > 0);
            }
            other => panic!("expected Inconclusive(ErrorBudgetExceeded), got {other:?}"),
        }

        // Sufficient output budget (`2^-2`): BF16 propagated error fits -> `Pass`.
        let (ref_wide, _, _, _, _) = build_rmsnorm_residual_ref(rows, cols, tol_exact(-2));
        match verify_graph_decomposition(&ref_wide, &build_bf16_recut()) {
            GraphVerdict::Pass(cert) => {
                assert_eq!(cert.call_count, 2);
                assert_eq!(cert.output_envelopes.len(), 2);
                assert!(cert.output_envelopes[0].1.max_abs_err.m > 0);
            }
            other => panic!("expected Pass under sufficient BF16 budget, got {other:?}"),
        }
    }

    #[test]
    fn persistent_state_transitions_reject_wrong_slot_protection_drop_and_miswired_write() {
        // Two-state reference (`n = 4`):
        // Buffers: 0: x (In), 1: state_a (InOut, null_slot_protected), 2: state_b (InOut), 3: y (Out)
        // Formulas: y = x + state_a, next_a = x + state_a, next_b = state_b + state_b.
        let n = 4u64;
        let mut d = Dag::new();
        let c0 = d.push(Expr::Coord { axis: 0 });
        let x = d.read_1d(0, c0);
        let sa = d.read_1d(1, c0);
        let sb = d.read_1d(2, c0);
        let next_a = d.add(x, sa);
        let next_b = d.add(sb, sb);
        let ref_spec = make_spec(
            vec![],
            vec![
                f32_buf(&[n], Some(unit_range())),
                f32_buf(&[n], Some(unit_range())),
                f32_buf(&[n], Some(unit_range())),
                f32_buf(&[n], None),
            ],
            vec![Access::In, Access::InOut, Access::InOut, Access::Out],
            vec![false, true, false, false],
            d.0,
            vec![
                OutputDef {
                    target: 3,
                    body: next_a,
                },
                OutputDef {
                    target: 1,
                    body: next_a,
                },
                OutputDef {
                    target: 2,
                    body: next_b,
                },
            ],
            tol_exact(-10),
            vec![None; 4],
            Storage::F32,
        );

        let k_tol = tol_exact(-20);
        let build_state_a_kernel = |protect_state: bool, acc_dtype: Storage| {
            let mut dk = Dag::new();
            let kc0 = dk.push(Expr::Coord { axis: 0 });
            let kx = dk.read_1d(0, kc0);
            let ks = dk.read_1d(1, kc0);
            let sum = dk.add(kx, ks);
            make_spec(
                vec![],
                vec![
                    f32_buf(&[n], None),
                    f32_buf(&[n], None),
                    f32_buf(&[n], None),
                ],
                vec![Access::In, Access::InOut, Access::Out],
                vec![false, protect_state, false],
                dk.0,
                vec![
                    OutputDef {
                        target: 1,
                        body: sum,
                    },
                    OutputDef {
                        target: 2,
                        body: sum,
                    },
                ],
                k_tol,
                vec![None; 3],
                acc_dtype,
            )
        };
        let build_double_kernel = || {
            let mut dk = Dag::new();
            let kc0 = dk.push(Expr::Coord { axis: 0 });
            let ks = dk.read_1d(0, kc0);
            let dbl = dk.add(ks, ks);
            make_spec(
                vec![],
                vec![f32_buf(&[n], None)],
                vec![Access::InOut],
                vec![false],
                dk.0,
                vec![OutputDef {
                    target: 0,
                    body: dbl,
                }],
                k_tol,
                vec![None],
                Storage::F32,
            )
        };
        let build_write_x_plus_a_to_b_kernel = || {
            let mut dk = Dag::new();
            let kc0 = dk.push(Expr::Coord { axis: 0 });
            let kx = dk.read_1d(0, kc0);
            let ksa = dk.read_1d(1, kc0);
            let sum = dk.add(kx, ksa);
            make_spec(
                vec![],
                vec![
                    f32_buf(&[n], None),
                    f32_buf(&[n], None),
                    f32_buf(&[n], None),
                    f32_buf(&[n], None),
                ],
                vec![Access::In, Access::In, Access::InOut, Access::Out],
                vec![false; 4],
                dk.0,
                vec![
                    OutputDef {
                        target: 2,
                        body: sum,
                    },
                    OutputDef {
                        target: 3,
                        body: sum,
                    },
                ],
                k_tol,
                vec![None; 4],
                Storage::F32,
            )
        };

        let base_slots = || {
            vec![
                SlotDecl {
                    kind: SlotKind::ExternalIn { ref_buf: 0 },
                    dtype: Storage::F32,
                    shape: cshape(&[n]),
                    value_range: Some(unit_range()),
                },
                SlotDecl {
                    kind: SlotKind::State { ref_buf: 1 },
                    dtype: Storage::F32,
                    shape: cshape(&[n]),
                    value_range: Some(unit_range()),
                },
                SlotDecl {
                    kind: SlotKind::State { ref_buf: 2 },
                    dtype: Storage::F32,
                    shape: cshape(&[n]),
                    value_range: Some(unit_range()),
                },
                SlotDecl {
                    kind: SlotKind::ExternalOut { ref_buf: 3 },
                    dtype: Storage::F32,
                    shape: cshape(&[n]),
                    value_range: None,
                },
            ]
        };
        let valid_states = || {
            vec![
                StateTransition {
                    ref_state_buf: 1,
                    read_slot: 1,
                    write_slot: 1,
                    null_slot_protected: true,
                },
                StateTransition {
                    ref_state_buf: 2,
                    read_slot: 2,
                    write_slot: 2,
                    null_slot_protected: false,
                },
            ]
        };

        // 1. Valid two-state graph -> Pass.
        let g_valid = GraphSpec {
            slots: base_slots(),
            states: valid_states(),
            calls: vec![
                CallCut {
                    spec: build_state_a_kernel(true, Storage::F32),
                    binding: CallBinding {
                        dims: vec![],
                        scalars: vec![],
                        buffers: vec![0, 1, 3],
                    },
                },
                CallCut {
                    spec: build_double_kernel(),
                    binding: CallBinding {
                        dims: vec![],
                        scalars: vec![],
                        buffers: vec![2],
                    },
                },
            ],
        };
        match verify_graph_decomposition(&ref_spec, &g_valid) {
            GraphVerdict::Pass(cert) => {
                assert_eq!(cert.verified_outputs, vec![3]);
                assert_eq!(cert.verified_states, vec![1, 2]);
            }
            other => panic!("expected Pass for valid two-state graph, got {other:?}"),
        }

        // 2. Declared `StateTransition` pointing `write_slot` to `state_b` -> `WrongStateSlot`.
        let mut bad_states = valid_states();
        bad_states[0].write_slot = 2;
        let g_wrong_state_slot = GraphSpec {
            slots: base_slots(),
            states: bad_states,
            calls: vec![
                CallCut {
                    spec: build_state_a_kernel(true, Storage::F32),
                    binding: CallBinding {
                        dims: vec![],
                        scalars: vec![],
                        buffers: vec![0, 1, 3],
                    },
                },
                CallCut {
                    spec: build_double_kernel(),
                    binding: CallBinding {
                        dims: vec![],
                        scalars: vec![],
                        buffers: vec![2],
                    },
                },
            ],
        };
        assert_eq!(
            verify_graph_decomposition(&ref_spec, &g_wrong_state_slot),
            GraphVerdict::Fail(GraphViolation::WrongStateSlot {
                ref_state_buf: 1,
                expected_slot: 1,
                actual_slot: 2,
            })
        );

        // 3. Call writes `next_a = x + state_a` into `state_b` instead of `state_a`
        //    -> `Fail(SemanticMismatch { is_state: true, .. })`.
        let g_miswired_state_write = GraphSpec {
            slots: base_slots(),
            states: valid_states(),
            calls: vec![CallCut {
                spec: build_write_x_plus_a_to_b_kernel(),
                binding: CallBinding {
                    dims: vec![],
                    scalars: vec![],
                    buffers: vec![0, 1, 2, 3],
                },
            }],
        };
        match verify_graph_decomposition(&ref_spec, &g_miswired_state_write) {
            GraphVerdict::Fail(GraphViolation::SemanticMismatch {
                ref_buf: 1,
                is_state: true,
                ..
            }) => {}
            other => panic!("expected SemanticMismatch on state_a, got {other:?}"),
        }

        // 4. Call drops `null_slot_protected` on protected `state_a` -> `ProtectedSlotViolation`.
        let g_unprotected = GraphSpec {
            slots: base_slots(),
            states: valid_states(),
            calls: vec![
                CallCut {
                    spec: build_state_a_kernel(false, Storage::F32),
                    binding: CallBinding {
                        dims: vec![],
                        scalars: vec![],
                        buffers: vec![0, 1, 3],
                    },
                },
                CallCut {
                    spec: build_double_kernel(),
                    binding: CallBinding {
                        dims: vec![],
                        scalars: vec![],
                        buffers: vec![2],
                    },
                },
            ],
        };
        assert_eq!(
            verify_graph_decomposition(&ref_spec, &g_unprotected),
            GraphVerdict::Fail(GraphViolation::ProtectedSlotViolation {
                call: 0,
                local_buf: 1,
                slot: 1,
            })
        );

        // 5. Call uses weaker accumulator precision (`F16` < `F32`) -> `InsufficientAccDtype`.
        let g_weak_acc = GraphSpec {
            slots: base_slots(),
            states: valid_states(),
            calls: vec![
                CallCut {
                    spec: build_state_a_kernel(true, Storage::F16),
                    binding: CallBinding {
                        dims: vec![],
                        scalars: vec![],
                        buffers: vec![0, 1, 3],
                    },
                },
                CallCut {
                    spec: build_double_kernel(),
                    binding: CallBinding {
                        dims: vec![],
                        scalars: vec![],
                        buffers: vec![2],
                    },
                },
            ],
        };
        assert_eq!(
            verify_graph_decomposition(&ref_spec, &g_weak_acc),
            GraphVerdict::Fail(GraphViolation::InsufficientAccDtype {
                call: 0,
                actual: Storage::F16,
                required: Storage::F32,
            })
        );

        // 6. Unwritten external output slot -> `UnwrittenOutput`.
        let g_unwritten = GraphSpec {
            slots: base_slots(),
            states: valid_states(),
            calls: vec![CallCut {
                spec: build_double_kernel(),
                binding: CallBinding {
                    dims: vec![],
                    scalars: vec![],
                    buffers: vec![2],
                },
            }],
        };
        assert_eq!(
            verify_graph_decomposition(&ref_spec, &g_unwritten),
            GraphVerdict::Fail(GraphViolation::UnwrittenOutput {
                ref_buf: 3,
                slot: 3
            })
        );

        // 7. Uninitialized intermediate read -> `UninitializedRead`.
        let mut slots_uninit = base_slots();
        slots_uninit.push(SlotDecl {
            kind: SlotKind::Intermediate,
            dtype: Storage::F32,
            shape: cshape(&[n]),
            value_range: None,
        });
        let g_uninit = GraphSpec {
            slots: slots_uninit,
            states: valid_states(),
            calls: vec![CallCut {
                spec: build_state_a_kernel(true, Storage::F32),
                binding: CallBinding {
                    dims: vec![],
                    scalars: vec![],
                    buffers: vec![4, 1, 3],
                },
            }],
        };
        assert_eq!(
            verify_graph_decomposition(&ref_spec, &g_uninit),
            GraphVerdict::Fail(GraphViolation::UninitializedRead {
                call: 0,
                local_buf: 0,
                slot: 4,
            })
        );
    }

    #[test]
    fn rejects_zero_write_inout_duplicate_output_write_rw_aliasing_and_exact_bitwise_mode() {
        let n = 4u64;
        let k_tol = tol_exact(-20);

        // 1. Zero-write empty graph on an unprotected `InOut` identity reference -> UnwrittenOutput.
        let mut d_id = Dag::new();
        let c0 = d_id.push(Expr::Coord { axis: 0 });
        let s0 = d_id.read_1d(0, c0);
        let ref_inout_id = make_spec(
            vec![],
            vec![f32_buf(&[n], Some(unit_range()))],
            vec![Access::InOut],
            vec![false],
            d_id.0,
            vec![OutputDef {
                target: 0,
                body: s0,
            }],
            tol_exact(-10),
            vec![None],
            Storage::F32,
        );
        let g_empty_inout = GraphSpec {
            slots: vec![SlotDecl {
                kind: SlotKind::State { ref_buf: 0 },
                dtype: Storage::F32,
                shape: cshape(&[n]),
                value_range: Some(unit_range()),
            }],
            states: vec![StateTransition {
                ref_state_buf: 0,
                read_slot: 0,
                write_slot: 0,
                null_slot_protected: false,
            }],
            calls: vec![],
        };
        assert_eq!(
            verify_graph_decomposition(&ref_inout_id, &g_empty_inout),
            GraphVerdict::Fail(GraphViolation::UnwrittenOutput {
                ref_buf: 0,
                slot: 0,
            })
        );

        // Reference `y = x + x` (`0: x In`, `1: y Out`, `Mode::ExactAlgebraic`).
        let mut d_ref = Dag::new();
        let rc0 = d_ref.push(Expr::Coord { axis: 0 });
        let rx = d_ref.read_1d(0, rc0);
        let ry = d_ref.add(rx, rx);
        let ref_add = make_spec(
            vec![],
            vec![f32_buf(&[n], Some(unit_range())), f32_buf(&[n], None)],
            vec![Access::In, Access::Out],
            vec![false, false],
            d_ref.0,
            vec![OutputDef {
                target: 1,
                body: ry,
            }],
            tol_exact(-10),
            vec![None, None],
            Storage::F32,
        );

        let build_double_out = |mode: Mode| {
            let mut dk = Dag::new();
            let kc0 = dk.push(Expr::Coord { axis: 0 });
            let kx = dk.read_1d(0, kc0);
            let ky = dk.add(kx, kx);
            let default_tol = match mode {
                Mode::ExactBitwise => TolerancePolicy::ExactBits,
                Mode::ExactAlgebraic => k_tol,
            };
            OpSpec {
                domain: Domain {
                    dims: vec![],
                    scalars: vec![],
                    buffers: vec![f32_buf(&[n], None), f32_buf(&[n], None)],
                    constraints: vec![],
                },
                math: Math {
                    nodes: dk.0,
                    outputs: vec![OutputDef {
                        target: 1,
                        body: ky,
                    }],
                },
                numerics: Numerics {
                    mode,
                    min_acc_dtype: Storage::F32,
                    require_finite: true,
                    default_tolerance: Some(default_tol),
                    output_tolerance: vec![None, None],
                },
                effects: Effects {
                    access: vec![Access::In, Access::Out],
                    null_slot_protected: vec![false, false],
                },
            }
        };

        let slots_xy = || {
            vec![
                SlotDecl {
                    kind: SlotKind::ExternalIn { ref_buf: 0 },
                    dtype: Storage::F32,
                    shape: cshape(&[n]),
                    value_range: Some(unit_range()),
                },
                SlotDecl {
                    kind: SlotKind::ExternalOut { ref_buf: 1 },
                    dtype: Storage::F32,
                    shape: cshape(&[n]),
                    value_range: None,
                },
            ]
        };

        // 2. Duplicate write to external output slot `1` across two calls -> DuplicateOutputWrite.
        let g_dup_out = GraphSpec {
            slots: slots_xy(),
            states: vec![],
            calls: vec![
                CallCut {
                    spec: build_double_out(Mode::ExactAlgebraic),
                    binding: CallBinding {
                        dims: vec![],
                        scalars: vec![],
                        buffers: vec![0, 1],
                    },
                },
                CallCut {
                    spec: build_double_out(Mode::ExactAlgebraic),
                    binding: CallBinding {
                        dims: vec![],
                        scalars: vec![],
                        buffers: vec![0, 1],
                    },
                },
            ],
        };
        assert_eq!(
            verify_graph_decomposition(&ref_add, &g_dup_out),
            GraphVerdict::Fail(GraphViolation::DuplicateOutputWrite {
                ref_buf: 1,
                slot: 1,
                first_call: 0,
                second_call: 1,
            })
        );

        // 3. Intra-call `In` + `Out` aliasing on the same slot (both buffer orders) -> IllegalWrite.
        let mut slots_rw = slots_xy();
        slots_rw.push(SlotDecl {
            kind: SlotKind::Intermediate,
            dtype: Storage::F32,
            shape: cshape(&[n]),
            value_range: None,
        });
        let g_rw_in_then_out = GraphSpec {
            slots: slots_rw,
            states: vec![],
            calls: vec![
                CallCut {
                    spec: build_double_out(Mode::ExactAlgebraic),
                    binding: CallBinding {
                        dims: vec![],
                        scalars: vec![],
                        buffers: vec![0, 2],
                    },
                },
                CallCut {
                    spec: build_double_out(Mode::ExactAlgebraic),
                    binding: CallBinding {
                        dims: vec![],
                        scalars: vec![],
                        buffers: vec![2, 2],
                    },
                },
            ],
        };
        assert_eq!(
            verify_graph_decomposition(&ref_add, &g_rw_in_then_out),
            GraphVerdict::Fail(GraphViolation::IllegalWrite {
                call: 1,
                local_buf: 1,
                slot: 2,
            })
        );

        let mut dk_rev = Dag::new();
        let krc0 = dk_rev.push(Expr::Coord { axis: 0 });
        let krx = dk_rev.read_1d(1, krc0);
        let kry = dk_rev.add(krx, krx);
        let out_then_in_spec = make_spec(
            vec![],
            vec![f32_buf(&[n], None), f32_buf(&[n], None)],
            vec![Access::Out, Access::In],
            vec![false, false],
            dk_rev.0,
            vec![OutputDef {
                target: 0,
                body: kry,
            }],
            k_tol,
            vec![None, None],
            Storage::F32,
        );
        let mut slots_rw_rev = slots_xy();
        slots_rw_rev.push(SlotDecl {
            kind: SlotKind::Intermediate,
            dtype: Storage::F32,
            shape: cshape(&[n]),
            value_range: None,
        });
        let g_rw_out_then_in = GraphSpec {
            slots: slots_rw_rev,
            states: vec![],
            calls: vec![
                CallCut {
                    spec: build_double_out(Mode::ExactAlgebraic),
                    binding: CallBinding {
                        dims: vec![],
                        scalars: vec![],
                        buffers: vec![0, 2],
                    },
                },
                CallCut {
                    spec: out_then_in_spec,
                    binding: CallBinding {
                        dims: vec![],
                        scalars: vec![],
                        buffers: vec![2, 2],
                    },
                },
            ],
        };
        assert_eq!(
            verify_graph_decomposition(&ref_add, &g_rw_out_then_in),
            GraphVerdict::Fail(GraphViolation::IllegalWrite {
                call: 1,
                local_buf: 1,
                slot: 2,
            })
        );

        // 4. `ExactBitwise` call inside `ExactAlgebraic` reference -> CallModeIncompatible.
        let g_bitwise_in_alg = GraphSpec {
            slots: slots_xy(),
            states: vec![],
            calls: vec![CallCut {
                spec: build_double_out(Mode::ExactBitwise),
                binding: CallBinding {
                    dims: vec![],
                    scalars: vec![],
                    buffers: vec![0, 1],
                },
            }],
        };
        assert_eq!(
            verify_graph_decomposition(&ref_add, &g_bitwise_in_alg),
            GraphVerdict::Fail(GraphViolation::MalformedGraph {
                opt_call: Some(0),
                opt_slot: None,
                code: StructureError::CallModeIncompatible,
            })
        );
    }
}
