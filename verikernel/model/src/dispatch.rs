//! Progress measured in serviced attempts, including faults and returns, not elapsed time.
//! Views are arbitrary. A visibility model must separately justify legal extensions.
use crate::footprint::*;
use crate::ir::*;
use crate::operational::*;
use vstd::prelude::*;

pub mod adaptive;
pub mod history;

verus! {

pub ghost struct Service {
    pub thread: nat,
    pub state: ThreadState,
}

/// Ordered pre-step views, with no entry for a delay or an unadmitted thread.
pub open spec fn spec_projection(schedule: Seq<Service>, t: nat) -> Seq<ThreadState>
    decreases schedule.len(),
{
    if schedule.len() == 0 {
        Seq::empty()
    } else {
        let earlier = spec_projection(schedule.drop_last(), t);
        if schedule.last().thread == t {
            earlier.push(schedule.last().state)
        } else {
            earlier
        }
    }
}

pub open spec fn spec_raw_schedule(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    schedule: Seq<Service>,
) -> bool {
    &&& contexts.len() > 0
    &&& forall|i: int| 0 <= i < schedule.len() ==> (#[trigger] schedule[i]).thread < contexts.len()
    &&& forall|t: nat|
        t < contexts.len() ==> {
            let states = #[trigger] spec_projection(schedule, t);
            states.len() > 0 ==> spec_candidate_prefix(lines, contexts[t as int], init, states)
        }
}

/// Only the isolated runs must return. The reference lengths count Next steps, not Ret.
pub open spec fn spec_isolated_returns(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    lengths: Seq<nat>,
) -> bool {
    &&& lengths.len() == contexts.len()
    &&& forall|t: nat|
        t < contexts.len() ==> {
            let ctx = contexts[t as int];
            let n = #[trigger] lengths[t as int];
            spec_trace_ends(
                lines,
                ctx,
                init,
                n,
                StepOutcome::Terminated(spec_trace_state_after(lines, ctx, init, n)),
            )
        }
}

pub open spec fn spec_returned(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    states: Seq<ThreadState>,
) -> bool {
    states.len() > 0 && spec_is_terminated(lines, ctx, states.last())
}

/// Sum over the first `threads` projections, including empty ones.
pub open spec fn spec_service_count(schedule: Seq<Service>, threads: nat) -> nat
    decreases threads,
{
    if threads == 0 {
        0
    } else {
        let t = (threads - 1) as nat;
        spec_service_count(schedule, t) + spec_projection(schedule, t).len()
    }
}

pub open spec fn spec_service_bound(lengths: Seq<nat>) -> nat
    decreases lengths.len(),
{
    if lengths.len() == 0 {
        0
    } else {
        spec_service_bound(lengths.drop_last()) + lengths.last() + 1
    }
}

/// A raw projection already requires every earlier attempt to be Next.
pub open spec fn spec_fault_free(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    schedule: Seq<Service>,
) -> bool {
    forall|t: nat|
        t < contexts.len() ==> {
            let states = #[trigger] spec_projection(schedule, t);
            states.len() > 0 ==> !(spec_step(lines, contexts[t as int], states.last()) is Faulted)
        }
}

pub open spec fn spec_all_returned(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    schedule: Seq<Service>,
) -> bool {
    forall|t: nat|
        t < contexts.len() ==> spec_returned(
            lines,
            contexts[t as int],
            #[trigger] spec_projection(schedule, t),
        )
}

/// Refresh only memory, either at admission or after the last Next.
pub open spec fn spec_service_view(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    states: Seq<ThreadState>,
    mem: Map<int, int>,
) -> ThreadState {
    let s = if states.len() == 0 {
        init
    } else {
        spec_next_state(lines, ctx, states.last())
    };
    ThreadState { mem, ..s }
}

} // verus!
