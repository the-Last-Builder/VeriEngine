//! Output envelope checks, finalization proofs, and graph numerics entry point.
use super::super::compose::*;
use super::super::cut_env::*;
use super::super::lemmas::*;
use super::super::rounding_err::*;
use super::super::types::*;
use super::super::well_formed::*;
use super::super::witness::*;
use super::advance::*;
use super::init::*;
use super::lemmas::*;
use super::spec::*;
use crate::model_proofs::analysis::addition::*;
use crate::model_proofs::analysis::cut as cut_proofs;
use crate::model_proofs::analysis::limits as limits_proofs;
use crate::model_proofs::analysis::quotient::*;
use crate::model_proofs::analysis::ring::*;
use crate::model_proofs::opspec::agreement;
use crate::model_proofs::opspec::quantity as quantity_proofs;
use crate::model_proofs::opspec::value as value_proofs;
use crate::numerics::policy::policy_at;
use crate::numerics::*;
use verimath_model::analysis::limits::*;
use verimath_model::analysis::*;
use verimath_model::graph::*;
use verimath_model::number::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::quantity::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

fn check_one_output_envelope(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    layout: &GraphLayout,
    tracks: &Vec<Option<SlotTrack>>,
    oi: usize,
) -> (res: Result<(u32, CoreErrorEnvelope), GraphInconclusive>)
    requires
        graph_well_formed(ref_spec, graph),
        layout.valid(ref_spec, graph),
        all_slots_positive(ref_spec, graph),
        outputs_ideally_match(ref_spec, graph, layout),
        step_invariant_at(ref_spec, graph, graph.calls@.len() as int, tracks@),
        oi < ref_spec.math.outputs@.len(),
    ensures
        res is Ok ==> output_envelope_ok(ref_spec, graph, layout, tracks@, oi as int),
{
    let o = &ref_spec.math.outputs[oi];
    assert(output_def_well_formed(ref_spec, o.target, &o.body));
    let ref_buf = o.target;
    let sid = layout.ref_buf_to_slot[ref_buf as usize];
    let dtype = ref_spec.domain.buffers[ref_buf as usize].dtype;
    let Some(tr) = tracks[sid as usize] else {
        return Err(GraphInconclusive::Unsupported { reason: UnsupportedReason::UnsupportedExpr });
    };
    if !is_acc_float_storage(dtype) {
        return Err(
            GraphInconclusive::Unsupported { reason: UnsupportedReason::UnsupportedStorage },
        );
    }
    if ref_spec.numerics.require_finite {
        let mf = match dtype {
            Storage::F32 => CoreDy { m: 16777215, e: 104 },
            Storage::Bf16 => CoreDy { m: 255, e: 120 },
            _ => CoreDy { m: 2047, e: 5 },
        };
        let neg_mf = CoreDy { m: -mf.m, e: mf.e };
        if !dy_le(neg_mf, tr.env.ideal_lo) || !dy_le(tr.env.ideal_hi, mf) {
            return Err(
                GraphInconclusive::Unsupported { reason: UnsupportedReason::ArithmeticOverflow },
            );
        }
        proof {
            lemma_dy_le_real(neg_mf, tr.env.ideal_lo);
            lemma_dy_le_real(tr.env.ideal_hi, mf);
            lemma_neg_dy_real(mf, neg_mf);
        }
    }
    let Some(pol) = policy_at(ref_spec, ref_buf as usize) else {
        return Err(GraphInconclusive::Unsupported { reason: UnsupportedReason::UnsupportedExpr });
    };
    match pol {
        TolerancePolicy::Bounded { abs_tol, rel_tol, scale } => {
            if !env_meets_bounded_policy(tr.env, abs_tol, rel_tol, scale) {
                return Err(
                    GraphInconclusive::ErrorBudgetExceeded {
                        ref_buf,
                        required_policy: pol,
                        propagated: tr.env,
                    },
                );
            }
        },
        TolerancePolicy::ExactBits => {
            if !tr.exact_bits_unperturbed || !storage_eq(tr.exact_bits_dtype, dtype) {
                return Err(
                    GraphInconclusive::Unsupported {
                        reason: UnsupportedReason::ExactBitsAfterApproximation,
                    },
                );
            }
        },
    }
    proof {
        assert forall|inp: InputState| input_valid(ref_spec, &inp) implies {
            let sh = buffer_shape(ref_spec, &inp, ref_buf as int);
            positive(sh) && forall|p: Shape|
                inside(sh, p) ==> reference_value_defined(
                    dtype,
                    eval_expr(ref_spec, &inp, p, Seq::empty(), &o.body),
                )
        } by {
            reveal(ideal_tracks_sound_at);
            let final_ideal = eval_graph_ideal(ref_spec, graph, &inp, graph.calls@.len() as int);
            let sh = buffer_shape(ref_spec, &inp, ref_buf as int);
            assert(slot_well_formed(ref_spec, graph, sid as int));
            lemma_shape_eq(
                graph.slots@[sid as int].shape@,
                ref_spec.domain.buffers@[ref_buf as int].shape@,
                inp.dims,
            );
            assert(sh == slot_shape(ref_spec, graph, &inp, sid as int));
            assert(ideal_slot_sound_one(
                ref_spec,
                graph,
                &inp,
                &final_ideal,
                sid as int,
                tracks@[sid as int],
            ));
            assert forall|p: Shape| inside(sh, p) implies reference_value_defined(
                dtype,
                eval_expr(ref_spec, &inp, p, Seq::empty(), &o.body),
            ) by {
                let ref_v = eval_expr(ref_spec, &inp, p, Seq::empty(), &o.body);
                assert(((final_ideal.tensors)(sid).at)(p) == ref_v);
                match ref_v {
                    Value::Real(n) => {
                        lemma_abs_point(n.x);
                        limits_proofs::lemma_point_order(abs(n.x), n.mag);
                    },
                    _ => {},
                }
            };
        };
        assert forall|inp: InputState, execs: Seq<Execution>|
            input_valid(ref_spec, &inp) && execs.len() == graph.calls@.len()
                && #[trigger] execs_valid_prefix(
                ref_spec,
                graph,
                &inp,
                execs,
                graph.calls@.len() as int,
            ) implies {
            let final_mem = exec_graph_mem(ref_spec, graph, &inp, execs, graph.calls@.len() as int);
            let proj = projected_execution(ref_spec, graph, &final_mem);
            let sh = buffer_shape(ref_spec, &inp, ref_buf as int);
            forall|p: Shape|
                inside(sh, p) ==> output_value_ok(ref_spec, &inp, &proj, ref_buf as int, p, &o.body)
        } by {
            reveal(tracks_sound_at);
            let final_mem = exec_graph_mem(ref_spec, graph, &inp, execs, graph.calls@.len() as int);
            let final_ideal = eval_graph_ideal(ref_spec, graph, &inp, graph.calls@.len() as int);
            let proj = projected_execution(ref_spec, graph, &final_mem);
            let sh = buffer_shape(ref_spec, &inp, ref_buf as int);
            assert(slot_well_formed(ref_spec, graph, sid as int));
            lemma_shape_eq(
                graph.slots@[sid as int].shape@,
                ref_spec.domain.buffers@[ref_buf as int].shape@,
                inp.dims,
            );
            assert(sh == slot_shape(ref_spec, graph, &inp, sid as int));
            assert(slot_track_sound_one(
                ref_spec,
                graph,
                &inp,
                &final_mem,
                &final_ideal,
                sid as int,
                tracks@[sid as int],
            ));
            assert(slot_for_ref_buf(graph, ref_buf) == Some(sid));
            assert forall|p: Shape| inside(sh, p) implies output_value_ok(
                ref_spec,
                &inp,
                &proj,
                ref_buf as int,
                p,
                &o.body,
            ) by {
                let ref_v = eval_expr(ref_spec, &inp, p, Seq::empty(), &o.body);
                assert(((final_ideal.tensors)(sid).at)(p) == ref_v);
                let qi = Quantity::read(ref_v)->Some_0;
                match ref_v {
                    Value::Real(n) => {
                        lemma_abs_point(n.x);
                        limits_proofs::lemma_point_order(abs(n.x), n.mag);
                    },
                    _ => {},
                }
                if ref_spec.numerics.require_finite {
                    let mf = acc_float_max_finite_dy(dtype);
                    cut_proofs::lemma_point(-real_dy(mf));
                    cut_proofs::lemma_point(real_dy(mf));
                    cut_proofs::lemma_point(real_dy(tr.env.ideal_lo));
                    cut_proofs::lemma_point(real_dy(tr.env.ideal_hi));
                    limits_proofs::lemma_point_order(-real_dy(mf), real_dy(tr.env.ideal_lo));
                    limits_proofs::lemma_point_order(real_dy(tr.env.ideal_hi), real_dy(mf));
                    lemma_cut_in_range_iff(
                        qi.x,
                        real_dy(tr.env.ideal_lo),
                        real_dy(tr.env.ideal_hi),
                    );
                    lemma_cut_in_range_iff(qi.x, -real_dy(mf), real_dy(mf));
                    lemma_float_max_finite_castable(dtype, qi.x);
                    match ref_v {
                        Value::Real(n) => agreement::lemma_encoding(dtype, n),
                        _ => {},
                    }
                }
            };
        };
    }
    Ok((ref_buf, tr.env))
}

proof fn lemma_finalize_ideal_agreement(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    layout: &GraphLayout,
    tracks: Seq<Option<SlotTrack>>,
)
    requires
        graph_well_formed(ref_spec, graph),
        layout.valid(ref_spec, graph),
        step_invariant_at(ref_spec, graph, graph.calls@.len() as int, tracks),
        forall|k: int|
            #![trigger ref_spec.math.outputs@[k]]
            0 <= k < ref_spec.math.outputs@.len() ==> output_envelope_ok(
                ref_spec,
                graph,
                layout,
                tracks,
                k,
            ),
    ensures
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
{
    assert forall|inp: InputState, sid: int|
        #![trigger input_valid(ref_spec, &inp), graph.slots@[sid]]
        input_valid(ref_spec, &inp) && 0 <= sid
            < graph.slots@.len() implies match graph.slots@[sid].kind {
        SlotKind::ExternalOut { ref_buf } | SlotKind::State { ref_buf } => {
            let final_ideal = eval_graph_ideal(ref_spec, graph, &inp, graph.calls@.len() as int);
            let sh = buffer_shape(ref_spec, &inp, ref_buf as int);
            let t = (final_ideal.tensors)(sid as u32);
            forall|p: Shape| inside(sh, p) ==> value_agrees_exact(#[trigger] (t.at)(p), (t.at)(p))
        },
        _ => true,
    } by {
        reveal(ideal_tracks_sound_at);
        assert(slot_well_formed(ref_spec, graph, sid));
        match graph.slots@[sid].kind {
            SlotKind::ExternalOut { ref_buf } | SlotKind::State { ref_buf } => {
                assert(exists|k: int|
                    0 <= k < ref_spec.math.outputs@.len() && (
                    #[trigger] ref_spec.math.outputs@[k]).target == ref_buf);
                let k = choose|k: int|
                    0 <= k < ref_spec.math.outputs@.len() && (
                    #[trigger] ref_spec.math.outputs@[k]).target == ref_buf;
                assert(output_envelope_ok(ref_spec, graph, layout, tracks, k));
                assert(layout.ref_buf_to_slot@[ref_buf as int] == sid as u32);
                assert(tracks[sid] is Some);
                let final_ideal = eval_graph_ideal(
                    ref_spec,
                    graph,
                    &inp,
                    graph.calls@.len() as int,
                );
                lemma_shape_eq(
                    graph.slots@[sid].shape@,
                    ref_spec.domain.buffers@[ref_buf as int].shape@,
                    inp.dims,
                );
                assert(ideal_slot_sound_one(ref_spec, graph, &inp, &final_ideal, sid, tracks[sid]));
                let sh = buffer_shape(ref_spec, &inp, ref_buf as int);
                let t = (final_ideal.tensors)(sid as u32);
                assert forall|p: Shape| inside(sh, p) implies value_agrees_exact(
                    #[trigger] (t.at)(p),
                    (t.at)(p),
                ) by {
                    let v = (t.at)(p);
                    assert(Quantity::read(v) is Some && Quantity::read(v)->Some_0.valid());
                };
            },
            _ => {},
        }
    };
}

proof fn lemma_finalize_graph_obligations(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    layout: &GraphLayout,
    tracks: Seq<Option<SlotTrack>>,
)
    requires
        graph_well_formed(ref_spec, graph),
        layout.valid(ref_spec, graph),
        step_invariant_at(ref_spec, graph, graph.calls@.len() as int, tracks),
        forall|k: int|
            #![trigger ref_spec.math.outputs@[k]]
            0 <= k < ref_spec.math.outputs@.len() ==> output_envelope_ok(
                ref_spec,
                graph,
                layout,
                tracks,
                k,
            ),
    ensures
        forall|inp: InputState, execs: Seq<Execution>|
            input_valid(ref_spec, &inp) && execs.len() == graph.calls@.len()
                && #[trigger] execs_valid_prefix(
                ref_spec,
                graph,
                &inp,
                execs,
                graph.calls@.len() as int,
            ) ==> graph_final_obligations(
                ref_spec,
                graph,
                &inp,
                &exec_graph_mem(ref_spec, graph, &inp, execs, graph.calls@.len() as int),
            ),
{
    assert forall|inp: InputState, execs: Seq<Execution>|
        input_valid(ref_spec, &inp) && execs.len() == graph.calls@.len()
            && #[trigger] execs_valid_prefix(
            ref_spec,
            graph,
            &inp,
            execs,
            graph.calls@.len() as int,
        ) implies graph_final_obligations(
        ref_spec,
        graph,
        &inp,
        &exec_graph_mem(ref_spec, graph, &inp, execs, graph.calls@.len() as int),
    ) by {
        reveal(tracks_sound_at);
        let final_mem = exec_graph_mem(ref_spec, graph, &inp, execs, graph.calls@.len() as int);
        let final_ideal = eval_graph_ideal(ref_spec, graph, &inp, graph.calls@.len() as int);
        assert forall|sid: int|
            0 <= sid < graph.slots@.len() implies match #[trigger] graph.slots@[sid].kind {
            SlotKind::ExternalIn { ref_buf } => {
                let sh = buffer_shape(ref_spec, &inp, ref_buf as int);
                forall|p: Shape|
                    inside(sh, p) ==> (final_mem.writes)(sid as u32, p) == 0nat && (
                    final_mem.tensors)(sid as u32).get(p) == old_bits(&inp, ref_buf as int, p)
            },
            SlotKind::ExternalOut { .. } => (final_mem.init)(sid as u32),
            SlotKind::State { ref_buf } => {
                &&& (final_mem.init)(sid as u32)
                &&& null_slot_protected_at(ref_spec, ref_buf as int) ==> {
                    let sh = buffer_shape(ref_spec, &inp, ref_buf as int);
                    forall|p: Shape|
                        inside(sh, p) && p.len() > 0 && p[0] == 0 ==> (final_mem.writes)(
                            sid as u32,
                            p,
                        ) == 0nat && (final_mem.tensors)(sid as u32).get(p) == old_bits(
                            &inp,
                            ref_buf as int,
                            p,
                        )
                }
            },
            SlotKind::Intermediate => true,
        } by {
            assert(slot_well_formed(ref_spec, graph, sid));
            assert(slot_track_sound_one(
                ref_spec,
                graph,
                &inp,
                &final_mem,
                &final_ideal,
                sid,
                tracks[sid],
            ));
            match graph.slots@[sid].kind {
                SlotKind::ExternalOut { ref_buf } | SlotKind::State { ref_buf } => {
                    assert(exists|k: int|
                        0 <= k < ref_spec.math.outputs@.len() && (
                        #[trigger] ref_spec.math.outputs@[k]).target == ref_buf);
                    let k = choose|k: int|
                        0 <= k < ref_spec.math.outputs@.len() && (
                        #[trigger] ref_spec.math.outputs@[k]).target == ref_buf;
                    assert(output_envelope_ok(ref_spec, graph, layout, tracks, k));
                    assert(layout.ref_buf_to_slot@[ref_buf as int] == sid as u32);
                    assert(tracks[sid] is Some);
                },
                _ => {},
            }
        };
    };
}

/// Complete verified forward error propagation and concrete execution soundness checker.
pub(crate) fn check_graph_numerics(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    layout: &GraphLayout,
    composed: &ComposedGraph,
) -> (res: Result<Vec<(u32, CoreErrorEnvelope)>, GraphInconclusive>)
    requires
        graph_well_formed(ref_spec, graph),
        layout.valid(ref_spec, graph),
        composed.matches_ideal(ref_spec, graph),
        ref_spec.domain.constraints@.len() == 0,
        outputs_ideally_match(ref_spec, graph, layout),
    ensures
        res is Ok ==> {
            &&& forall|inp: InputState|
                input_valid(ref_spec, &inp) ==> outputs_defined(ref_spec, &inp)
            &&& forall|inp: InputState, sid: int|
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
                }
            &&& forall|inp: InputState, execs: Seq<Execution>|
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
                }
        },
{
    // 1. Check all slot shapes are strictly positive on all legal inputs.
    let mut s_chk = 0;
    while s_chk < graph.slots.len()
        invariant
            graph_well_formed(ref_spec, graph),
            s_chk <= graph.slots.len(),
            forall|s: int, inp: InputState|
                0 <= s < s_chk && input_valid(ref_spec, &inp) ==> positive(
                    #[trigger] slot_shape(ref_spec, graph, &inp, s),
                ),
        decreases graph.slots.len() - s_chk,
    {
        if !check_shape_positive(ref_spec, &graph.slots[s_chk].shape) {
            return Err(
                GraphInconclusive::Unsupported { reason: UnsupportedReason::NonConstExtent },
            );
        }
        s_chk += 1;
    }

    // 2. Initialize slot tracks for step 0.
    let mut tracks = init_slot_tracks(ref_spec, graph)?;

    // 3. Propagate through calls `ci = 0..graph.calls.len()` (1-line loop body).
    let mut ci = 0;
    while ci < graph.calls.len()
        invariant
            graph_well_formed(ref_spec, graph),
            all_slots_positive(ref_spec, graph),
            ci <= graph.calls.len(),
            step_invariant_at(ref_spec, graph, ci as int, tracks@),
        decreases graph.calls.len() - ci,
    {
        propagate_one_call(ref_spec, graph, ci, &mut tracks)?;
        ci += 1;
    }

    // 4. Verify every `ref_spec` output against its tolerance policy and `require_finite`.
    let mut output_envelopes: Vec<(u32, CoreErrorEnvelope)> = Vec::with_capacity(
        ref_spec.math.outputs.len(),
    );
    let mut oi = 0;
    while oi < ref_spec.math.outputs.len()
        invariant
            graph_well_formed(ref_spec, graph),
            layout.valid(ref_spec, graph),
            all_slots_positive(ref_spec, graph),
            outputs_ideally_match(ref_spec, graph, layout),
            step_invariant_at(ref_spec, graph, graph.calls@.len() as int, tracks@),
            oi <= ref_spec.math.outputs.len(),
            forall|k: int|
                #![trigger ref_spec.math.outputs@[k]]
                0 <= k < oi ==> output_envelope_ok(ref_spec, graph, layout, tracks@, k),
        decreases ref_spec.math.outputs.len() - oi,
    {
        let pair = check_one_output_envelope(ref_spec, graph, layout, &tracks, oi)?;
        output_envelopes.push(pair);
        oi += 1;
    }

    // 5. Finalize `outputs_defined`, `value_agrees_exact`, and `graph_final_obligations`.
    proof {
        lemma_finalize_ideal_agreement(ref_spec, graph, layout, tracks@);
        lemma_finalize_graph_obligations(ref_spec, graph, layout, tracks@);
    }
    Ok(output_envelopes)
}

} // verus!
