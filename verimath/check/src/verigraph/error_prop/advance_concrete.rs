//! Concrete slot-track preservation lemmas across a single graph call.
use super::super::compose::*;
use super::super::cut_env::*;
use super::super::lemmas::*;
use super::super::rounding_err::*;
use super::super::types::*;
use super::super::well_formed::*;
use super::super::witness::*;
use super::init::*;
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

proof fn lemma_advance_concrete_slot_one(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: int,
    inp: &InputState,
    prev_mem: &GraphMem,
    prev_ideal: &IdealMem,
    exec: &Execution,
    prev_tracks: Seq<Option<SlotTrack>>,
    updates: Seq<(usize, SlotTrack)>,
    new_tracks: Seq<Option<SlotTrack>>,
    s: int,
)
    requires
        graph_well_formed(ref_spec, graph),
        all_slots_positive(ref_spec, graph),
        0 <= ci < graph.calls@.len(),
        0 <= s < graph.slots@.len(),
        call_eval_env_valid(ref_spec, graph, ci, inp, prev_mem, prev_ideal, prev_tracks),
        run_obligations(
            &graph.calls@[ci].spec,
            &call_input_state(ref_spec, graph, inp, prev_mem, ci),
            exec,
        ),
        updates.len() == graph.calls@[ci].spec.math.outputs@.len(),
        forall|j: int|
            0 <= j < updates.len() ==> call_output_update_ok(
                ref_spec,
                graph,
                ci,
                j,
                prev_tracks,
                (#[trigger] updates[j]).0,
                updates[j].1,
            ),
        new_tracks.len() == graph.slots@.len(),
        forall|j: int|
            0 <= j < updates.len() ==> new_tracks[(#[trigger] updates[j]).0 as int] == Some(
                updates[j].1,
            ),
        forall|k: int|
            0 <= k < graph.slots@.len() && (forall|j: int|
                0 <= j < updates.len() ==> (#[trigger] updates[j]).0 != k)
                ==> #[trigger] new_tracks[k] == prev_tracks[k],
    ensures
        slot_track_sound_one(
            ref_spec,
            graph,
            inp,
            &apply_call_exec(ref_spec, graph, inp, ci, prev_mem, exec),
            &apply_call_ideal(ref_spec, graph, inp, prev_ideal, ci),
            s,
            new_tracks[s],
        ),
{
    reveal(tracks_sound_at);
    let call = &graph.calls@[ci];
    let cinp = call_input_state(ref_spec, graph, inp, prev_mem, ci);
    let next_mem = apply_call_exec(ref_spec, graph, inp, ci, prev_mem, exec);
    let next_ideal = apply_call_ideal(ref_spec, graph, inp, prev_ideal, ci);
    assert(call_well_formed(ref_spec, graph, ci));
    assert(slot_well_formed(ref_spec, graph, s));
    assert(slot_track_sound_one(ref_spec, graph, inp, prev_mem, prev_ideal, s, prev_tracks[s]));
    match call_writes_slot(call, s as u32) {
        Some(ko) => {
            assert(call_output_update_ok(
                ref_spec,
                graph,
                ci,
                ko,
                prev_tracks,
                updates[ko].0,
                updates[ko].1,
            ));
            let o_k = call.spec.math.outputs@[ko];
            assert(output_def_well_formed(&call.spec, o_k.target, &o_k.body));
            assert(out_or_inout_at(&call.spec, o_k.target as int));
            assert(call_writable_buf_for_slot(call, s as u32) == Some(o_k.target));
            assert(updates[ko].0 == s as usize);
            assert(new_tracks[s] == Some(updates[ko].1));
            if let SlotKind::State { ref_buf } = graph.slots@[s].kind {
                if null_slot_protected_at(ref_spec, ref_buf as int) {
                    assert(access_at(&call.spec, o_k.target as int) == Some(Access::InOut)
                        && null_slot_protected_at(&call.spec, o_k.target as int));
                    lemma_shape_eq(
                        graph.slots@[s].shape@,
                        ref_spec.domain.buffers@[ref_buf as int].shape@,
                        inp.dims,
                    );
                    lemma_shape_equiv_under(
                        call.spec.domain.buffers@[o_k.target as int].shape@,
                        call.binding.dims@,
                        graph.slots@[s].shape@,
                        inp.dims,
                        cinp.dims,
                    );
                    let rsh = buffer_shape(ref_spec, inp, ref_buf as int);
                    assert forall|p: Shape| inside(rsh, p) && p.len() > 0 && p[0] == 0 implies (
                    next_mem.writes)(s as u32, p) == 0nat && (next_mem.tensors)(s as u32).get(p)
                        == old_bits(inp, ref_buf as int, p) by {
                        assert((exec.writes)(o_k.target, p) == 0nat);
                        assert((exec.bits)(o_k.target, p) == old_bits(&cinp, o_k.target as int, p));
                    };
                }
            }
        },
        None => {
            assert(call_writable_buf_for_slot(call, s as u32) is None) by {
                if let Some(wb) = call_writable_buf_for_slot(call, s as u32) {
                    assert(out_or_inout_at(&call.spec, wb as int));
                    assert(exists|ko: int|
                        0 <= ko < call.spec.math.outputs@.len() && (
                        #[trigger] call.spec.math.outputs@[ko]).target == wb);
                }
            };
            assert forall|j: int| 0 <= j < updates.len() implies (#[trigger] updates[j]).0 != s by {
                let o_j = call.spec.math.outputs@[j];
                assert(call.binding.buffers@[o_j.target as int] != s as u32);
            };
            assert(new_tracks[s] == prev_tracks[s]);
        },
    }
}

pub(super) proof fn lemma_advance_concrete_tracks(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: int,
    prev_tracks: Seq<Option<SlotTrack>>,
    updates: Seq<(usize, SlotTrack)>,
    new_tracks: Seq<Option<SlotTrack>>,
)
    requires
        graph_well_formed(ref_spec, graph),
        all_slots_positive(ref_spec, graph),
        0 <= ci < graph.calls@.len(),
        step_invariant_at(ref_spec, graph, ci, prev_tracks),
        graph.calls@[ci].spec.domain.constraints@.len() == 0,
        forall|j: int|
            0 <= j < graph.calls@[ci].spec.domain.buffers@.len() && readable_buffer(
                &graph.calls@[ci].spec,
                j,
            ) ==> {
                let b = &graph.calls@[ci].spec.domain.buffers@[j];
                let target_sid = graph.calls@[ci].binding.buffers@[j] as int;
                &&& prev_tracks[target_sid] is Some
                &&& b.elem_invariant is None
                &&& match b.value_range {
                    None => true,
                    Some(cr) => {
                        let tr = prev_tracks[target_sid]->Some_0;
                        real_dy(cr.lo) <= real_dy(tr.conc_lo) && real_dy(tr.conc_hi) <= real_dy(
                            cr.hi,
                        )
                    },
                }
            },
        updates.len() == graph.calls@[ci].spec.math.outputs@.len(),
        forall|j: int|
            0 <= j < updates.len() ==> call_output_update_ok(
                ref_spec,
                graph,
                ci,
                j,
                prev_tracks,
                (#[trigger] updates[j]).0,
                updates[j].1,
            ),
        new_tracks.len() == graph.slots@.len(),
        forall|j: int|
            0 <= j < updates.len() ==> new_tracks[(#[trigger] updates[j]).0 as int] == Some(
                updates[j].1,
            ),
        forall|s: int|
            0 <= s < graph.slots@.len() && (forall|j: int|
                0 <= j < updates.len() ==> (#[trigger] updates[j]).0 != s)
                ==> #[trigger] new_tracks[s] == prev_tracks[s],
    ensures
        forall|inp: InputState, execs: Seq<Execution>|
            input_valid(ref_spec, &inp) && execs.len() == graph.calls@.len()
                && #[trigger] execs_valid_prefix(ref_spec, graph, &inp, execs, ci + 1) ==> {
                &&& forall|k: int|
                    #![trigger graph.calls@[k]]
                    0 <= k < ci + 1 ==> {
                        let mem_k = exec_graph_mem(ref_spec, graph, &inp, execs, k);
                        let cinp = call_input_state(ref_spec, graph, &inp, &mem_k, k);
                        call_inputs_ready(graph, &mem_k, k) && input_valid(
                            &graph.calls@[k].spec,
                            &cinp,
                        )
                    }
                &&& tracks_sound_at(
                    ref_spec,
                    graph,
                    &inp,
                    &exec_graph_mem(ref_spec, graph, &inp, execs, ci + 1),
                    &eval_graph_ideal(ref_spec, graph, &inp, ci + 1),
                    new_tracks,
                )
            },
{
    let next_ci = ci + 1;
    assert forall|inp: InputState, execs: Seq<Execution>|
        input_valid(ref_spec, &inp) && execs.len() == graph.calls@.len()
            && #[trigger] execs_valid_prefix(ref_spec, graph, &inp, execs, next_ci) implies {
        &&& forall|k: int|
            #![trigger graph.calls@[k]]
            0 <= k < next_ci ==> {
                let mem_k = exec_graph_mem(ref_spec, graph, &inp, execs, k);
                let cinp = call_input_state(ref_spec, graph, &inp, &mem_k, k);
                call_inputs_ready(graph, &mem_k, k) && input_valid(&graph.calls@[k].spec, &cinp)
            }
        &&& tracks_sound_at(
            ref_spec,
            graph,
            &inp,
            &exec_graph_mem(ref_spec, graph, &inp, execs, next_ci),
            &eval_graph_ideal(ref_spec, graph, &inp, next_ci),
            new_tracks,
        )
    } by {
        assert(execs_valid_prefix(ref_spec, graph, &inp, execs, ci));
        let prev_mem = exec_graph_mem(ref_spec, graph, &inp, execs, ci);
        let next_mem = exec_graph_mem(ref_spec, graph, &inp, execs, next_ci);
        let prev_ideal = eval_graph_ideal(ref_spec, graph, &inp, ci);
        let next_ideal = eval_graph_ideal(ref_spec, graph, &inp, next_ci);
        lemma_call_input_valid_step(ref_spec, graph, ci, &inp, &prev_mem, &prev_ideal, prev_tracks);
        let cinp = call_input_state(ref_spec, graph, &inp, &prev_mem, ci);
        let exec = execs[ci];
        assert(run_obligations(&graph.calls@[ci].spec, &cinp, &exec));
        assert(call_eval_env_valid(ref_spec, graph, ci, &inp, &prev_mem, &prev_ideal, prev_tracks));
        reveal(tracks_sound_at);
        assert forall|s: int| 0 <= s < graph.slots@.len() implies slot_track_sound_one(
            ref_spec,
            graph,
            &inp,
            &next_mem,
            &next_ideal,
            s,
            #[trigger] new_tracks[s],
        ) by {
            lemma_advance_concrete_slot_one(
                ref_spec,
                graph,
                ci,
                &inp,
                &prev_mem,
                &prev_ideal,
                &exec,
                prev_tracks,
                updates,
                new_tracks,
                s,
            );
        };
    };
}

} // verus!
