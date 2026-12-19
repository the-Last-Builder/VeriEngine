//! Combined step-invariant advancement and per-call error propagation.
use super::super::compose::*;
use super::super::cut_env::*;
use super::super::lemmas::*;
use super::super::rounding_err::*;
use super::super::types::*;
use super::super::well_formed::*;
use super::super::witness::*;
use super::advance_concrete::*;
use super::advance_ideal::*;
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

proof fn lemma_advance_step_invariant(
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
        step_invariant_at(ref_spec, graph, ci + 1, new_tracks),
{
    lemma_advance_ideal_tracks(ref_spec, graph, ci, prev_tracks, updates, new_tracks);
    lemma_advance_concrete_tracks(ref_spec, graph, ci, prev_tracks, updates, new_tracks);
}

pub(super) fn propagate_one_call(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: usize,
    tracks: &mut Vec<Option<SlotTrack>>,
) -> (res: Result<(), GraphInconclusive>)
    requires
        graph_well_formed(ref_spec, graph),
        all_slots_positive(ref_spec, graph),
        ci < graph.calls@.len(),
        step_invariant_at(ref_spec, graph, ci as int, old(tracks)@),
    ensures
        res is Ok ==> step_invariant_at(ref_spec, graph, (ci + 1) as int, final(tracks)@),
{
    let call = &graph.calls[ci];
    assert(call_well_formed(ref_spec, graph, ci as int));
    check_call_inputs(ref_spec, graph, ci, tracks)?;
    let mut updates: Vec<(usize, SlotTrack)> = Vec::with_capacity(call.spec.math.outputs.len());
    let mut oi = 0;
    while oi < call.spec.math.outputs.len()
        invariant
            graph_well_formed(ref_spec, graph),
            ci < graph.calls.len(),
            call == &graph.calls@[ci as int],
            tracks.len() == graph.slots.len(),
            oi <= call.spec.math.outputs.len(),
            updates.len() == oi,
            forall|j: int|
                0 <= j < oi ==> call_output_update_ok(
                    ref_spec,
                    graph,
                    ci as int,
                    j,
                    tracks@,
                    (#[trigger] updates@[j]).0,
                    updates@[j].1,
                ),
        decreases call.spec.math.outputs.len() - oi,
    {
        let upd = eval_one_call_output(ref_spec, graph, ci, oi, tracks)?;
        updates.push(upd);
        oi += 1;
    }
    let ghost prev_tracks = tracks@;
    let mut ui = 0;
    while ui < updates.len()
        invariant
            graph_well_formed(ref_spec, graph),
            ci < graph.calls.len(),
            call == &graph.calls@[ci as int],
            call_well_formed(ref_spec, graph, ci as int),
            updates.len() == call.spec.math.outputs.len(),
            tracks.len() == graph.slots.len(),
            prev_tracks.len() == graph.slots.len(),
            ui <= updates.len(),
            forall|j: int|
                0 <= j < updates@.len() ==> (#[trigger] updates@[j]).0
                    == call.binding.buffers@[call.spec.math.outputs@[j].target as int] as usize,
            forall|j: int|
                0 <= j < ui ==> tracks@[#[trigger] updates@[j].0 as int] == Some(updates@[j].1),
            forall|s: int|
                0 <= s < graph.slots@.len() && (forall|j: int|
                    0 <= j < ui ==> (#[trigger] updates@[j]).0 != s) ==> #[trigger] tracks@[s]
                    == prev_tracks[s],
        decreases updates.len() - ui,
    {
        let (usid, utr) = updates[ui];
        tracks[usid] = Some(utr);
        proof {
            assert forall|j: int| 0 <= j < ui + 1 implies tracks@[#[trigger] updates@[j].0 as int]
                == Some(updates@[j].1) by {
                if j < ui {
                    let t1 = call.spec.math.outputs@[j].target as int;
                    let t2 = call.spec.math.outputs@[ui as int].target as int;
                    assert(output_def_well_formed(
                        &call.spec,
                        call.spec.math.outputs@[j].target,
                        &call.spec.math.outputs@[j].body,
                    ));
                    assert(output_def_well_formed(
                        &call.spec,
                        call.spec.math.outputs@[ui as int].target,
                        &call.spec.math.outputs@[ui as int].body,
                    ));
                    assert(t1 != t2);
                    assert(out_or_inout_at(&call.spec, t1) && out_or_inout_at(&call.spec, t2));
                    assert(call.binding.buffers@[t1] != call.binding.buffers@[t2]);
                }
            };
        }
        ui += 1;
    }
    proof {
        lemma_advance_step_invariant(ref_spec, graph, ci as int, prev_tracks, updates@, tracks@);
    }
    Ok(())
}

} // verus!
