//! Per-call output translation and whole-graph ideal inlining.
use super::super::lemmas::*;
use super::super::types::*;
use super::super::well_formed::*;
use super::decode_domain::*;
use super::extent::*;
use super::translate::*;
use super::translate_spec::*;
use super::types::*;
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

} // verus!
