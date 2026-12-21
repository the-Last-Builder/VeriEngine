//! Single-thread replay for ordinary memory with no foreign writes at loaded locations.
//! Visibility is a conditional contract, not a PTX guarantee or a conflict check. A
//! composition must exclude conflicts independently, before relying on this contract.
use crate::effects::*;
use crate::footprint::*;
use crate::ir::*;
use crate::operational::*;
use vstd::prelude::*;

verus! {

/// Actual committed events in local step order, excluding attempt `k`.
pub open spec fn spec_local_events_before(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    states: Seq<ThreadState>,
    k: nat,
) -> Seq<MemoryEvent>
    recommends
        k <= states.len(),
    decreases k,
{
    if k == 0 {
        Seq::empty()
    } else {
        let i = (k - 1) as nat;
        let prior = spec_local_events_before(lines, ctx, states, i);
        match spec_step_mem_event(lines, ctx, states[i as int], i) {
            Some(e) => prior.push(e),
            None => prior,
        }
    }
}

/// Fetch and address evaluation only. Neither byte presence nor commit is tested.
pub open spec fn spec_attempted_load(lines: Seq<FlatPtxLine>, s: ThreadState) -> Option<
    (int, nat),
> {
    if s.pc < lines.len() {
        match spec_fetched_access(lines[s.pc as int]) {
            Some((rd, false, width)) => match spec_current_rd(s, rd) {
                Ok(addr) => Some((addr, width)),
                Err(_) => None,
            },
            _ => None,
        }
    } else {
        None
    }
}

pub open spec fn spec_visible_at(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    states: Seq<ThreadState>,
    k: nat,
) -> bool
    recommends
        k < states.len(),
{
    let s = states[k as int];
    let events = spec_local_events_before(lines, ctx, states, k);
    spec_attempted_load(lines, s) matches Some((addr, width)) ==> forall|a: int|
        addr <= a < addr + width ==> #[trigger] trace_byte_effect(init.mem, s.mem, events, a)
}

/// Each requested byte reflects the latest earlier own store or its initial
/// value (including absence). Other view bytes are unconstrained.
pub open spec fn spec_local_visibility(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    states: Seq<ThreadState>,
) -> bool {
    forall|k: nat| k < states.len() ==> #[trigger] spec_visible_at(lines, ctx, init, states, k)
}

pub open spec fn spec_same_load_bytes(
    view: ThreadState,
    reference: ThreadState,
    addr: int,
    width: nat,
) -> bool {
    &&& width == 2 || width == 4 || width == 8
    &&& spec_bytes_initialized(view.mem, addr, width)
    &&& spec_bytes_initialized(reference.mem, addr, width)
    &&& spec_access_bytes(view.mem, addr, width) == spec_access_bytes(reference.mem, addr, width)
    &&& forall|a: int|
        addr <= a < addr + width ==> #[trigger] byte_unchanged(reference.mem, view.mem, a)
}

/// Isolated pre-attempt views up to and including local step `last`.
pub open spec fn spec_isolated_views(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    last: nat,
) -> Seq<ThreadState> {
    Seq::new(last + 1, |i: int| spec_trace_state_after(lines, ctx, init, i as nat))
}

} // verus!
