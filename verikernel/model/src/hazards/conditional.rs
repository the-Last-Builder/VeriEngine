//! Ordinary byte visibility is a conditional device premise, not a hardware theorem.
//! Check interference on fetched attempts, independently of what the views contain.
use super::*;
use crate::coherence::*;
use crate::dispatch::adaptive::*;
use crate::effects::*;

verus! {

/// A fetched store with an address counts even if misaligned or missing its value.
pub open spec fn spec_store_attempt_at(lines: Seq<FlatPtxLine>, s: ThreadState, a: int) -> bool {
    &&& s.pc < lines.len()
    &&& spec_fetched_access(lines[s.pc as int]) matches Some((rd, true, width)) && spec_current_rd(
        s,
        rd,
    ) matches Ok(addr) && addr <= a < addr + width
}

/// Search the entire actual schedule, including later services and open tails.
pub open spec fn spec_no_foreign_store(
    lines: Seq<FlatPtxLine>,
    schedule: Seq<Service>,
    t: nat,
    a: int,
) -> bool {
    forall|j: int|
        0 <= j < schedule.len() && (#[trigger] schedule[j]).thread != t ==> !spec_store_attempt_at(
            lines,
            schedule[j].state,
            a,
        )
}

/// Only bytes without a foreign writer must reflect the last earlier local store
/// or the initial image (including absence). No load commit is required.
pub open spec fn spec_conditional_load(
    lines: Seq<FlatPtxLine>,
    init: ThreadState,
    schedule: Seq<Service>,
    i: int,
    earlier: Seq<MemoryEvent>,
) -> bool
    recommends
        0 <= i < schedule.len(),
{
    let service = schedule[i];
    spec_attempted_load(lines, service.state) matches Some((addr, width)) ==> forall|a: int|
        addr <= a < addr + width && spec_no_foreign_store(lines, schedule, service.thread, a)
            ==> #[trigger] trace_byte_effect(init.mem, service.state.mem, earlier, a)
}

pub open spec fn spec_conditional_visibility(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    schedule: Seq<Service>,
) -> bool {
    forall|i: int|
        0 <= i < schedule.len() ==> {
            let t = (#[trigger] schedule[i]).thread;
            let k = spec_projection(schedule.take(i), t).len();
            let states = spec_projection(schedule, t);
            spec_conditional_load(
                lines,
                init,
                schedule,
                i,
                spec_local_events_before(lines, contexts[t as int], states, k),
            )
        }
}

/// Use the request at each attempt, not the request at its scalar ordinal or
/// at the later load. As for fixed streams, only committed events are appended.
pub open spec fn spec_requested_events_before(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    states: Seq<ThreadState>,
    requests: spec_fn(nat) -> int,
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
        let prior = spec_requested_events_before(lines, ctx, states, requests, i);
        let local = spec_with_choices(ctx, |_: nat| requests(i));
        match spec_step_mem_event(lines, local, states[i as int], i) {
            Some(e) => prior.push(e),
            None => prior,
        }
    }
}

pub open spec fn spec_adaptive_visibility(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    schedule: Seq<Service>,
    requests: spec_fn(nat, nat) -> int,
) -> bool {
    forall|i: int|
        0 <= i < schedule.len() ==> {
            let t = (#[trigger] schedule[i]).thread;
            let k = spec_projection(schedule.take(i), t).len();
            let states = spec_projection(schedule, t);
            spec_conditional_load(
                lines,
                init,
                schedule,
                i,
                spec_requested_events_before(
                    lines,
                    contexts[t as int],
                    states,
                    |j: nat| requests(t, j),
                    k,
                ),
            )
        }
}

/// For a fixed family, the same isolated runs must return and exclude conflicts.
pub open spec fn spec_conflict_free_returns(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
) -> bool {
    exists|lengths: Seq<nat>| #[trigger]
        spec_isolated_returns(lines, contexts, init, lengths) && conflict_free(
            isolated_traces(lines, contexts, init, lengths),
        )
}

} // verus!
