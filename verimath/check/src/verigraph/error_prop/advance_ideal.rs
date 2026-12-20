//! Ideal slot-track preservation lemma across a single graph call.
use super::super::compose::*;
use super::super::cut_env::*;
use super::super::lemmas::*;
use super::super::rounding_err::*;
use super::super::types::*;
use super::super::well_formed::*;
use super::super::witness::*;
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

pub(super) proof fn lemma_advance_ideal_tracks(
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
        forall|inp: InputState|
            input_valid(ref_spec, &inp) ==> ideal_tracks_sound_at(
                ref_spec,
                graph,
                &inp,
                &eval_graph_ideal(ref_spec, graph, &inp, ci + 1),
                new_tracks,
            ),
{
    let call = &graph.calls@[ci];
    assert(call_well_formed(ref_spec, graph, ci));
    let next_ci = ci + 1;
    assert forall|inp: InputState| input_valid(ref_spec, &inp) implies ideal_tracks_sound_at(
        ref_spec,
        graph,
        &inp,
        &eval_graph_ideal(ref_spec, graph, &inp, next_ci),
        new_tracks,
    ) by {
        let prev_ideal = eval_graph_ideal(ref_spec, graph, &inp, ci);
        let next_ideal = eval_graph_ideal(ref_spec, graph, &inp, next_ci);
        assert(ideal_eval_env_valid(ref_spec, graph, ci, &inp, &prev_ideal, prev_tracks));
        reveal(ideal_tracks_sound_at);
        assert forall|s: int| 0 <= s < graph.slots@.len() implies ideal_slot_sound_one(
            ref_spec,
            graph,
            &inp,
            &next_ideal,
            s,
            #[trigger] new_tracks[s],
        ) by {
            assert(ideal_slot_sound_one(ref_spec, graph, &inp, &prev_ideal, s, prev_tracks[s]));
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
                    assert(updates[ko].0 == s as usize);
                    assert(new_tracks[s] == Some(updates[ko].1));
                    assert(positive(slot_shape(ref_spec, graph, &inp, s)));
                },
                None => {
                    assert forall|j: int| 0 <= j < updates.len() implies (#[trigger] updates[j]).0
                        != s by {
                        let o_j = call.spec.math.outputs@[j];
                        assert(call.binding.buffers@[o_j.target as int] != s as u32);
                    };
                    assert(new_tracks[s] == prev_tracks[s]);
                },
            }
        };
    };
}

} // verus!
