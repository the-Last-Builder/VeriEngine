//! Ideal data flow over local pre-attempt views. The override maps are sparse:
//! agreeing on them does not identify the physical bytes used by `ideal_word`.
use super::*;
use crate::footprint::*;
use crate::hardware::scalar::*;
use crate::hardware::*;
use crate::launch::TargetArch;
use crate::operational::scalar::*;
use crate::visibility::*;
use verimath_model::analysis::Cut;
use verimath_model::number::*;

verus! {

/// Fold the first `k` actions, not necessarily all attempts. The caller supplies
/// the actual views; this fold does not establish their continuity or visibility.
pub open spec fn local_ideal_after(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    states: Seq<ThreadState>,
    k: nat,
) -> Option<IdealValues>
    decreases k,
{
    if k == 0 {
        Some(empty_ideal())
    } else if k > states.len() {
        None
    } else {
        let i = (k - 1) as nat;
        match local_ideal_after(lines, ctx, states, i) {
            None => None,
            Some(v) => ideal_step(lines, ctx, states[i as int], v),
        }
    }
}

/// The source at a cell start comes from *before* this committed store.
/// Only a plain F32 copy clears the entry, even on a same-bits write.
pub open spec fn store_override(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    states: Seq<ThreadState>,
    e: MemoryEvent,
    value: Option<Cut>,
) -> bool {
    &&& e.step_index < states.len()
    &&& e.is_write
    &&& {
        let s = states[e.step_index as int];
        &&& spec_step_mem_event(lines, ctx, s, e.step_index) == Some(e)
        &&& spec_mem_event_fields(lines, ctx, s, e.step_index, e)
        &&& match (lines[s.pc as int], local_ideal_after(lines, ctx, states, e.step_index)) {
            (FlatPtxLine::Inst { inst }, Some(before)) => store_provenance(inst, s, before) == Some(
                value,
            ),
            _ => false,
        }
    }
}

} // verus!
