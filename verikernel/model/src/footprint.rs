//! Local access footprints under arbitrary changes of the byte map between steps.
//! This comparison does not require coherence and does not rule out earlier faults.
use crate::ir::*;
use crate::operational::*;
use vstd::prelude::*;

verus! {

/// The entire private state, including floating-point bits, survives a memory refresh.
pub open spec fn spec_same_private(a: ThreadState, b: ThreadState) -> bool {
    a == ThreadState { mem: a.mem, ..b }
}

/// Each entry is the view before an attempted step. The last step need not succeed.
pub open spec fn spec_candidate_prefix(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    states: Seq<ThreadState>,
) -> bool {
    &&& states.len() > 0
    &&& spec_same_private(states[0], init)
    &&& forall|i: nat|
        i + 1 < states.len() ==> {
            let s = #[trigger] states[i as int];
            &&& spec_is_next(lines, ctx, s)
            &&& spec_same_private(states[(i + 1) as int], spec_next_state(lines, ctx, s))
        }
}

/// Floating-point data can affect success, but never a branch or address in this subset.
pub open spec fn spec_same_control(a: ThreadState, b: ThreadState) -> bool {
    &&& a == ThreadState { h: a.h, f: a.f, mem: a.mem, ..b }
    &&& a.h.len() == b.h.len()
    &&& forall|i: int| 0 <= i < a.h.len() ==> (#[trigger] a.h[i] is Some) == (b.h[i] is Some)
    &&& a.f.len() == b.f.len()
    &&& forall|i: int| 0 <= i < a.f.len() ==> (#[trigger] a.f[i] is Some) == (b.f[i] is Some)
}

/// Match the fetched instruction and its evaluated byte address *before* checking
/// whether the candidate can commit. No candidate byte need be present.
pub open spec fn spec_matches_attempt(
    lines: Seq<FlatPtxLine>,
    s: ThreadState,
    k: nat,
    e: MemoryEvent,
) -> bool {
    &&& s.pc < lines.len()
    &&& e.step_index == k && e.pc == s.pc
    &&& spec_fetched_access(lines[s.pc as int]) matches Some((rd, write, width)) && {
        &&& e.is_write == write && e.width == width
        &&& spec_current_rd(s, rd) == Ok(e.addr)
    }
}

} // verus!
