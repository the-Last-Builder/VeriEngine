//! Requests record decisions after any preceding services, including those of other threads.
//! Attempt ordinals index that record; only successful scalar instructions consume choices.
use super::*;
use crate::geometry::*;
use crate::launch::CoreLaunch;

verus! {

/// Admission and every subsequent service may refresh memory. An absent thread
/// contributes nothing, and the last attempt of each present thread is open.
pub open spec fn spec_adaptive_schedule(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    schedule: Seq<Service>,
    requests: spec_fn(nat, nat) -> int,
) -> bool {
    &&& contexts.len() > 0
    &&& forall|i: int| 0 <= i < schedule.len() ==> (#[trigger] schedule[i]).thread < contexts.len()
    &&& forall|t: nat|
        t < contexts.len() ==> {
            let states = #[trigger] spec_projection(schedule, t);
            &&& states.len() > 0 ==> spec_same_private(states[0], init)
            &&& forall|k: nat|
                k + 1 < states.len() ==> {
                    let s = #[trigger] states[k as int];
                    let local = spec_with_choices(contexts[t as int], |_: nat| requests(t, k));
                    &&& spec_is_next(lines, local, s)
                    &&& spec_same_private(states[(k + 1) as int], spec_next_state(lines, local, s))
                }
        }
}

/// The final local attempt must exist and actually return under its recorded request.
pub open spec fn spec_requested_returned(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    states: Seq<ThreadState>,
    requests: spec_fn(nat) -> int,
) -> bool {
    states.len() > 0 && spec_is_terminated(
        lines,
        spec_with_choices(ctx, |_: nat| requests((states.len() - 1) as nat)),
        states.last(),
    )
}

pub open spec fn spec_all_requested_returned(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    schedule: Seq<Service>,
    requests: spec_fn(nat, nat) -> int,
) -> bool {
    forall|t: nat|
        t < contexts.len() ==> spec_requested_returned(
            lines,
            contexts[t as int],
            #[trigger] spec_projection(schedule, t),
            |k: nat| requests(t, k),
        )
}

/// Keep the target, coordinates and parameter maps of each thread.
pub open spec fn spec_rebound_contexts(
    contexts: Seq<ThreadContext>,
    choices: spec_fn(nat, nat) -> int,
) -> Seq<ThreadContext> {
    Seq::new(contexts.len(), |i: int| spec_with_choices(contexts[i], |k: nat| choices(i as nat, k)))
}

pub open spec fn spec_replays_projection(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    states: Seq<ThreadState>,
    requests: spec_fn(nat) -> int,
    choices: spec_fn(nat) -> int,
) -> bool {
    &&& states.len() > 0 ==> spec_candidate_prefix(
        lines,
        spec_with_choices(ctx, choices),
        init,
        states,
    )
    &&& forall|k: nat|
        k < states.len() ==> scalar::spec_replays_attempt(
            lines,
            ctx,
            #[trigger] states[k as int],
            k,
            requests,
            choices,
        )
}

} // verus!
