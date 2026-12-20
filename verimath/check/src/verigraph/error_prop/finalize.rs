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

spec fn slot_write_count_prefix(graph: &GraphSpec, sid: u32, n: int) -> nat
    decreases
            if n > 0 {
                n
            } else {
                0
            },
{
    if n <= 0 {
        0nat
    } else {
        slot_write_count_prefix(graph, sid, n - 1) + if call_writable_buf_for_slot(
            &graph.calls@[n - 1],
            sid,
        ) is Some {
            1nat
        } else {
            0nat
        }
    }
}

proof fn lemma_unique_writer_count_one(graph: &GraphSpec, sid: u32, writer: int, n: int)
    requires
        0 <= writer < graph.calls@.len(),
        0 <= n <= graph.calls@.len(),
        call_writable_buf_for_slot(&graph.calls@[writer], sid) is Some,
        forall|cj: int|
            0 <= cj < graph.calls@.len() && cj != writer ==> #[trigger] call_writable_buf_for_slot(
                &graph.calls@[cj],
                sid,
            ) is None,
    ensures
        slot_write_count_prefix(graph, sid, n) == if writer < n {
            1nat
        } else {
            0nat
        },
    decreases n,
{
    if n > 0 {
        lemma_unique_writer_count_one(graph, sid, writer, n - 1);
    }
}

proof fn lemma_exec_graph_mem_writes_prefix(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    inp: &InputState,
    execs: Seq<Execution>,
    n: int,
    sid: int,
    p: Shape,
)
    requires
        graph_well_formed(ref_spec, graph),
        input_valid(ref_spec, inp),
        execs.len() == graph.calls@.len(),
        0 <= n <= graph.calls@.len(),
        0 <= sid < graph.slots@.len(),
        forall|k: int|
            #![trigger graph.calls@[k], execs[k]]
            0 <= k < n ==> {
                let mem_k = exec_graph_mem(ref_spec, graph, inp, execs, k);
                let cinp = call_input_state(ref_spec, graph, inp, &mem_k, k);
                run_obligations(&graph.calls@[k].spec, &cinp, &execs[k])
            },
    ensures
        ({
            let mem = exec_graph_mem(ref_spec, graph, inp, execs, n);
            let sh = slot_shape(ref_spec, graph, inp, sid);
            let w = (mem.writes)(sid as u32, p);
            match graph.slots@[sid].kind {
                SlotKind::ExternalIn { ref_buf } => {
                    &&& w == 0nat
                    &&& (inside(sh, p) ==> (mem.tensors)(sid as u32).get(p) == old_bits(
                        inp,
                        ref_buf as int,
                        p,
                    ))
                },
                SlotKind::ExternalOut { .. } => {
                    if inside(sh, p) {
                        w == slot_write_count_prefix(graph, sid as u32, n)
                    } else {
                        w == 0nat
                    }
                },
                SlotKind::State { ref_buf } => {
                    if inside(sh, p) {
                        if null_slot_protected_at(ref_spec, ref_buf as int) && p.len() > 0 && p[0]
                            == 0 {
                            &&& w == 0nat
                            &&& (mem.tensors)(sid as u32).get(p) == old_bits(inp, ref_buf as int, p)
                        } else {
                            w == slot_write_count_prefix(graph, sid as u32, n)
                        }
                    } else {
                        w == 0nat
                    }
                },
                SlotKind::Intermediate => true,
            }
        }),
    decreases n,
{
    assert(slot_well_formed(ref_spec, graph, sid));
    if n == 0 {
        let mem = init_graph_mem(ref_spec, graph, inp);
        assert((mem.writes)(sid as u32, p) == 0nat);
        match graph.slots@[sid].kind {
            SlotKind::ExternalIn { ref_buf } | SlotKind::State { ref_buf } => {
                assert((mem.tensors)(sid as u32) == (inp.tensors)(ref_buf));
                assert((mem.tensors)(sid as u32).get(p) == old_bits(inp, ref_buf as int, p));
            },
            _ => {},
        }
    } else {
        let ci = n - 1;
        lemma_exec_graph_mem_writes_prefix(ref_spec, graph, inp, execs, ci, sid, p);
        let call = &graph.calls@[ci];
        let prev_mem = exec_graph_mem(ref_spec, graph, inp, execs, ci);
        let next_mem = exec_graph_mem(ref_spec, graph, inp, execs, n);
        let cinp = call_input_state(ref_spec, graph, inp, &prev_mem, ci);
        let exec = &execs[ci];
        assert(next_mem == apply_call_exec(ref_spec, graph, inp, ci, &prev_mem, exec));
        assert(call_well_formed(ref_spec, graph, ci));
        reveal(call_contract_strict);
        assert(run_obligations(&call.spec, &cinp, exec));
        assert(effects_satisfied(&call.spec, &cinp, exec));
        match call_writable_buf_for_slot(call, sid as u32) {
            Some(lb) => {
                let bi = choose|bi: int|
                    0 <= bi < call.binding.buffers@.len() && out_or_inout_at(&call.spec, bi) && (
                    #[trigger] call.binding.buffers@[bi]) == sid as u32;
                assert(call.spec.domain.buffers@.len() <= 4294967296);
                assert(lb == bi as u32);
                assert(lb as int == bi);
                assert(0 <= (lb as int) < call.binding.buffers@.len());
                assert(out_or_inout_at(&call.spec, lb as int));
                assert(call.binding.buffers@[lb as int] == sid as u32);
                lemma_shape_equiv_under(
                    call.spec.domain.buffers@[lb as int].shape@,
                    call.binding.dims@,
                    graph.slots@[sid].shape@,
                    inp.dims,
                    cinp.dims,
                );
                let sh = slot_shape(ref_spec, graph, inp, sid);
                assert(buffer_shape(&call.spec, &cinp, lb as int) == sh);
                assert((exec.writes)(lb, p) == (exec.writes)(lb, p));
                match graph.slots@[sid].kind {
                    SlotKind::ExternalIn { .. } => {
                        assert(false);
                    },
                    SlotKind::ExternalOut { .. } => {
                        assert(!null_slot_protected_at(&call.spec, lb as int));
                        if inside(sh, p) {
                            assert((exec.writes)(lb, p) == 1nat);
                        } else {
                            assert((exec.writes)(lb, p) == 0nat);
                        }
                    },
                    SlotKind::State { ref_buf } => {
                        assert(null_slot_protected_at(&call.spec, lb as int)
                            == null_slot_protected_at(ref_spec, ref_buf as int));
                        if inside(sh, p) {
                            if null_slot_protected_at(ref_spec, ref_buf as int) && p.len() > 0
                                && p[0] == 0 {
                                assert(buffer_input_ok(ref_spec, inp, ref_buf as int));
                                lemma_shape_eq(
                                    graph.slots@[sid].shape@,
                                    ref_spec.domain.buffers@[ref_buf as int].shape@,
                                    inp.dims,
                                );
                                assert(positive(sh));
                                assert(access_at(&call.spec, lb as int) == Some(Access::InOut));
                                assert((exec.writes)(lb, p) == 0nat);
                                assert((exec.bits)(lb, p) == old_bits(&cinp, lb as int, p));
                                assert((cinp.tensors)(lb) == (prev_mem.tensors)(sid as u32));
                                assert(old_bits(&cinp, lb as int, p) == (prev_mem.tensors)(
                                    sid as u32,
                                ).get(p));
                                assert((next_mem.tensors)(sid as u32).get(p) == (exec.bits)(lb, p));
                                assert((next_mem.tensors)(sid as u32).get(p) == old_bits(
                                    inp,
                                    ref_buf as int,
                                    p,
                                ));
                            } else {
                                assert((exec.writes)(lb, p) == 1nat);
                            }
                        } else {
                            assert((exec.writes)(lb, p) == 0nat);
                        }
                    },
                    SlotKind::Intermediate => {},
                }
            },
            None => {
                assert((next_mem.writes)(sid as u32, p) == (prev_mem.writes)(sid as u32, p));
                assert((next_mem.tensors)(sid as u32) == (prev_mem.tensors)(sid as u32));
            },
        }
    }
}

proof fn lemma_effects_pointwise(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    layout: &GraphLayout,
    inp: &InputState,
    execs: Seq<Execution>,
    proj: &Execution,
    bi: u32,
    coords: Shape,
)
    requires
        graph_well_formed(ref_spec, graph),
        graph_external_write_multiplicity(graph),
        layout.valid(ref_spec, graph),
        input_valid(ref_spec, inp),
        execs.len() == graph.calls@.len(),
        *proj == projected_execution(
            ref_spec,
            graph,
            &exec_graph_mem(ref_spec, graph, inp, execs, graph.calls@.len() as int),
        ),
        forall|k: int|
            #![trigger graph.calls@[k], execs[k]]
            0 <= k < graph.calls@.len() ==> {
                let mem_k = exec_graph_mem(ref_spec, graph, inp, execs, k);
                let cinp = call_input_state(ref_spec, graph, inp, &mem_k, k);
                run_obligations(&graph.calls@[k].spec, &cinp, &execs[k])
            },
    ensures
        ({
            let w = (proj.writes)(bi, coords);
            if (bi as int) < ref_spec.domain.buffers@.len() {
                let sh = buffer_shape(ref_spec, inp, bi as int);
                if inside(sh, coords) {
                    match access_at(ref_spec, bi as int) {
                        Some(Access::In) => w == 0nat && (proj.bits)(bi, coords) == old_bits(
                            inp,
                            bi as int,
                            coords,
                        ),
                        Some(Access::Out) => if null_slot_protected_at(ref_spec, bi as int)
                            && coords.len() > 0 && coords[0] == 0 {
                            w == 0nat
                        } else {
                            w == 1nat
                        },
                        Some(Access::InOut) => if null_slot_protected_at(ref_spec, bi as int)
                            && coords.len() > 0 && coords[0] == 0 {
                            w == 0nat && (proj.bits)(bi, coords) == old_bits(inp, bi as int, coords)
                        } else {
                            w == 1nat
                        },
                        None => false,
                    }
                } else {
                    w == 0nat
                }
            } else {
                w == 0nat
            }
        }),
{
    reveal(graph_external_write_multiplicity);
    let final_mem = exec_graph_mem(ref_spec, graph, inp, execs, graph.calls@.len() as int);
    if (bi as int) < ref_spec.domain.buffers@.len() {
        let sid = layout.ref_buf_to_slot@[bi as int];
        assert(slot_well_formed(ref_spec, graph, sid as int));
        assert(slot_for_ref_buf(graph, bi) == Some(sid));
        assert(slot_ref_buf(graph.slots@[sid as int].kind) == Some(bi));
        assert((proj.writes)(bi, coords) == (final_mem.writes)(sid, coords));
        assert((proj.bits)(bi, coords) == (final_mem.tensors)(sid).get(coords));
        lemma_shape_eq(
            graph.slots@[sid as int].shape@,
            ref_spec.domain.buffers@[bi as int].shape@,
            inp.dims,
        );
        lemma_exec_graph_mem_writes_prefix(
            ref_spec,
            graph,
            inp,
            execs,
            graph.calls@.len() as int,
            sid as int,
            coords,
        );
        match graph.slots@[sid as int].kind {
            SlotKind::ExternalIn { ref_buf } => {
                assert(ref_buf == bi);
                assert(access_at(ref_spec, bi as int) == Some(Access::In));
            },
            SlotKind::ExternalOut { ref_buf } => {
                assert(ref_buf == bi);
                assert(access_at(ref_spec, bi as int) == Some(Access::Out));
                assert(!null_slot_protected_at(ref_spec, bi as int));
                let w = choose|ci: int|
                    0 <= ci < graph.calls@.len() && #[trigger] call_writable_buf_for_slot(
                        &graph.calls@[ci],
                        sid,
                    ) is Some && forall|cj: int|
                        0 <= cj < graph.calls@.len() && cj != ci
                            ==> #[trigger] call_writable_buf_for_slot(
                            &graph.calls@[cj],
                            sid,
                        ) is None;
                lemma_unique_writer_count_one(graph, sid, w, graph.calls@.len() as int);
            },
            SlotKind::State { ref_buf } => {
                assert(ref_buf == bi);
                assert(access_at(ref_spec, bi as int) == Some(Access::InOut));
                let w = choose|ci: int|
                    0 <= ci < graph.calls@.len() && #[trigger] call_writable_buf_for_slot(
                        &graph.calls@[ci],
                        sid,
                    ) is Some && forall|cj: int|
                        0 <= cj < graph.calls@.len() && cj != ci
                            ==> #[trigger] call_writable_buf_for_slot(
                            &graph.calls@[cj],
                            sid,
                        ) is None;
                lemma_unique_writer_count_one(graph, sid, w, graph.calls@.len() as int);
            },
            SlotKind::Intermediate => {
                assert(false);
            },
        }
    } else {
        assert(slot_for_ref_buf(graph, bi) is None) by {
            if let Some(sid) = slot_for_ref_buf(graph, bi) {
                assert(slot_well_formed(ref_spec, graph, sid as int));
                assert(false);
            }
        };
    }
}

proof fn lemma_effects_satisfied_final(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    layout: &GraphLayout,
    inp: &InputState,
    execs: Seq<Execution>,
    proj: Execution,
)
    requires
        graph_well_formed(ref_spec, graph),
        graph_external_write_multiplicity(graph),
        layout.valid(ref_spec, graph),
        input_valid(ref_spec, inp),
        execs.len() == graph.calls@.len(),
        proj == projected_execution(
            ref_spec,
            graph,
            &exec_graph_mem(ref_spec, graph, inp, execs, graph.calls@.len() as int),
        ),
        forall|k: int|
            #![trigger graph.calls@[k], execs[k]]
            0 <= k < graph.calls@.len() ==> {
                let mem_k = exec_graph_mem(ref_spec, graph, inp, execs, k);
                let cinp = call_input_state(ref_spec, graph, inp, &mem_k, k);
                run_obligations(&graph.calls@[k].spec, &cinp, &execs[k])
            },
    ensures
        effects_satisfied(ref_spec, inp, &proj),
{
    hide(projected_execution);
    hide(buffer_shape);
    hide(inside);
    hide(null_slot_protected_at);
    hide(old_bits);
    assert forall|bi: u32, coords: Shape|
        #![trigger (proj.writes)(bi, coords)]
        {
            let w = (proj.writes)(bi, coords);
            if (bi as int) < ref_spec.domain.buffers@.len() {
                let sh = buffer_shape(ref_spec, inp, bi as int);
                if inside(sh, coords) {
                    match access_at(ref_spec, bi as int) {
                        Some(Access::In) => w == 0nat && (proj.bits)(bi, coords) == old_bits(
                            inp,
                            bi as int,
                            coords,
                        ),
                        Some(Access::Out) => if null_slot_protected_at(ref_spec, bi as int)
                            && coords.len() > 0 && coords[0] == 0 {
                            w == 0nat
                        } else {
                            w == 1nat
                        },
                        Some(Access::InOut) => if null_slot_protected_at(ref_spec, bi as int)
                            && coords.len() > 0 && coords[0] == 0 {
                            w == 0nat && (proj.bits)(bi, coords) == old_bits(inp, bi as int, coords)
                        } else {
                            w == 1nat
                        },
                        None => false,
                    }
                } else {
                    w == 0nat
                }
            } else {
                w == 0nat
            }
        } by {
        lemma_effects_pointwise(ref_spec, graph, layout, inp, execs, &proj, bi, coords);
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
        graph_external_write_multiplicity(graph),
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
        assert forall|k: int|
            #![trigger graph.calls@[k], execs[k]]
            0 <= k < graph.calls@.len() implies {
            let mem_k = exec_graph_mem(ref_spec, graph, &inp, execs, k);
            let cinp = call_input_state(ref_spec, graph, &inp, &mem_k, k);
            run_obligations(&graph.calls@[k].spec, &cinp, &execs[k])
        } by {
            let mem_k = exec_graph_mem(ref_spec, graph, &inp, execs, k);
            let cinp = call_input_state(ref_spec, graph, &inp, &mem_k, k);
            assert(call_inputs_ready(graph, &mem_k, k) && input_valid(
                &graph.calls@[k].spec,
                &cinp,
            ));
        };
        let proj = projected_execution(ref_spec, graph, &final_mem);
        lemma_effects_satisfied_final(ref_spec, graph, layout, &inp, execs, proj);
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
        graph_external_write_multiplicity(graph),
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
