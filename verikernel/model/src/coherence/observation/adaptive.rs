//! Observe the actual request at each local attempt. Rebinding the choice streams
//! preserves these observations without replacing any pre-attempt view.
use super::*;
use crate::dispatch::adaptive::*;
use crate::footprint::spec_same_private;
use crate::hazards::conditional::{lemma_requested_events_replay, spec_requested_events_before};

verus! {

/// A final open service can commit a memory event even without a successor.
pub open spec fn requested_traces(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    schedule: Seq<Service>,
    requests: spec_fn(nat, nat) -> int,
) -> Seq<Seq<MemoryEvent>> {
    Seq::new(
        contexts.len(),
        |t: int|
            {
                let states = spec_projection(schedule, t as nat);
                spec_requested_events_before(
                    lines,
                    contexts[t],
                    states,
                    |k: nat| requests(t as nat, k),
                    states.len(),
                )
            },
    )
}

pub open spec fn requested_returned(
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

pub open spec fn all_requested_returned(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    schedule: Seq<Service>,
    requests: spec_fn(nat, nat) -> int,
) -> bool {
    forall|t: nat|
        t < contexts.len() ==> requested_returned(
            lines,
            contexts[t as int],
            #[trigger] spec_projection(schedule, t),
            |k: nat| requests(t, k),
        )
}

pub open spec fn requested_ideal_after(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    states: Seq<ThreadState>,
    requests: spec_fn(nat) -> int,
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
        match requested_ideal_after(lines, ctx, states, requests, i) {
            None => None,
            Some(v) => ideal_step(
                lines,
                spec_with_choices(ctx, |_: nat| requests(i)),
                states[i as int],
                v,
            ),
        }
    }
}

/// Ret provides the boundary, not an ideal step or a source of final bytes.
pub open spec fn requested_folds(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    schedule: Seq<Service>,
    requests: spec_fn(nat, nat) -> int,
) -> Seq<Option<IdealValues>> {
    Seq::new(
        contexts.len(),
        |t: int|
            {
                let states = spec_projection(schedule, t as nat);
                let local = |k: nat| requests(t as nat, k);
                if requested_returned(lines, contexts[t], states, local) {
                    requested_ideal_after(
                        lines,
                        contexts[t],
                        states,
                        local,
                        (states.len() - 1) as nat,
                    )
                } else {
                    None
                }
            },
    )
}

/// The local visibility condition of a coherent schedule, using earlier
/// committed requests. This is stronger than conditional device visibility.
pub open spec fn requested_local_visibility(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    states: Seq<ThreadState>,
    requests: spec_fn(nat) -> int,
) -> bool {
    forall|k: nat|
        k < states.len() ==> {
            let s = states[k as int];
            let events = #[trigger] spec_requested_events_before(lines, ctx, states, requests, k);
            spec_attempted_load(lines, s) matches Some(addr) ==> forall|a: int|
                addr <= a < addr + 4 ==> #[trigger] trace_byte_effect(init.mem, s.mem, events, a)
        }
}

pub open spec fn requested_coherent_schedule(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    schedule: Seq<Service>,
    requests: spec_fn(nat, nat) -> int,
) -> bool {
    &&& spec_adaptive_schedule(lines, contexts, init, schedule, requests)
    &&& forall|t: nat|
        t < contexts.len() ==> requested_local_visibility(
            lines,
            contexts[t as int],
            init,
            #[trigger] spec_projection(schedule, t),
            |k: nat| requests(t, k),
        )
}

pub open spec fn requested_override(folds: Seq<Option<IdealValues>>, a: int, x: real) -> bool {
    exists|t: int|
        0 <= t < folds.len() && match #[trigger] folds[t] {
            Some(v) => v.words.contains_pair(a, x),
            None => false,
        }
}

pub open spec fn requested_ideal_completion(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    schedule: Seq<Service>,
    requests: spec_fn(nat, nat) -> int,
    after: Map<int, int>,
    words: Map<int, real>,
) -> bool {
    let folds = requested_folds(lines, contexts, schedule, requests);
    &&& requested_coherent_schedule(lines, contexts, init, schedule, requests)
    &&& all_requested_returned(lines, contexts, schedule, requests)
    &&& grid_completion(init.mem, after, requested_traces(lines, contexts, schedule, requests))
    &&& forall|t: int| 0 <= t < folds.len() ==> #[trigger] folds[t] is Some
    &&& forall|a: int, x: real| #[trigger]
        words.contains_pair(a, x) <==> requested_override(folds, a, x)
}

/// The transfer inspects the context only through the outcome's Next tag.
proof fn lemma_requested_ideal_replay(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    states: Seq<ThreadState>,
    requests: spec_fn(nat) -> int,
    choices: spec_fn(nat) -> int,
    k: nat,
)
    requires
        spec_replays_projection(lines, ctx, init, states, requests, choices),
        k <= states.len(),
    ensures
        requested_ideal_after(lines, ctx, states, requests, k) == local_ideal_after(
            lines,
            spec_with_choices(ctx, choices),
            states,
            k,
        ),
    decreases k,
{
    hide(spec_step);
    hide(ideal_transfer);
    if k > 0 {
        let i = (k - 1) as nat;
        lemma_requested_ideal_replay(lines, ctx, init, states, requests, choices, i);
        assert(scalar::spec_replays_attempt(lines, ctx, states[i as int], i, requests, choices));
    }
}

proof fn lemma_requested_visibility_replay(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    states: Seq<ThreadState>,
    requests: spec_fn(nat) -> int,
    choices: spec_fn(nat) -> int,
)
    requires
        spec_replays_projection(lines, ctx, init, states, requests, choices),
    ensures
        requested_local_visibility(lines, ctx, init, states, requests) <==> spec_local_visibility(
            lines,
            spec_with_choices(ctx, choices),
            init,
            states,
        ),
{
    hide(spec_replays_projection);
    hide(spec_requested_events_before);
    hide(spec_local_events_before);
    hide(spec_attempted_load);
    hide(trace_byte_effect);
    let replay = spec_with_choices(ctx, choices);
    assert forall|k: nat|
        #![trigger spec_visible_at(lines, replay, init, states, k)]
        #![trigger spec_requested_events_before(lines, ctx, states, requests, k)]
        k < states.len() implies {
        &&& spec_requested_events_before(lines, ctx, states, requests, k)
            == spec_local_events_before(lines, replay, states, k)
        &&& spec_local_visibility(lines, replay, init, states) ==> spec_visible_at(
            lines,
            replay,
            init,
            states,
            k,
        )
    } by {
        lemma_requested_events_replay(lines, ctx, init, states, requests, choices, k);
    }
}

/// Replay does not assert coherence. Both schedules must pass the same
/// admission, continuity and visibility checks, or both fail them.
proof fn lemma_requested_coherence_replay(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    schedule: Seq<Service>,
    requests: spec_fn(nat, nat) -> int,
    choices: spec_fn(nat, nat) -> int,
)
    requires
        forall|t: nat|
            t < contexts.len() ==> spec_replays_projection(
                lines,
                contexts[t as int],
                init,
                #[trigger] spec_projection(schedule, t),
                |k: nat| requests(t, k),
                |k: nat| choices(t, k),
            ),
    ensures
        requested_coherent_schedule(lines, contexts, init, schedule, requests)
            <==> spec_coherent_schedule(
            lines,
            spec_rebound_contexts(contexts, choices),
            init,
            schedule,
        ),
{
    hide(spec_step);
    hide(spec_projection);
    hide(spec_same_private);
    hide(spec_visible_at);
    hide(requested_local_visibility);
    let family = spec_rebound_contexts(contexts, choices);
    assert forall|t: nat| t < contexts.len() implies {
        let states = #[trigger] spec_projection(schedule, t);
        &&& requested_local_visibility(
            lines,
            contexts[t as int],
            init,
            states,
            |k: nat| requests(t, k),
        ) == spec_local_visibility(lines, family[t as int], init, states)
        &&& forall|k: nat|
            k + 1 < states.len() ==> {
                let s = #[trigger] states[k as int];
                let local = spec_with_choices(contexts[t as int], |_: nat| requests(t, k));
                &&& spec_is_next(lines, local, s)
                &&& spec_same_private(states[(k + 1) as int], spec_next_state(lines, local, s))
            }
    } by {
        let states = spec_projection(schedule, t);
        lemma_requested_visibility_replay(
            lines,
            contexts[t as int],
            init,
            states,
            |k: nat| requests(t, k),
            |k: nat| choices(t, k),
        );
    }
}

/// Any one joint replay suffices, even for an incomplete or faulting schedule.
/// The synchronized image and the union of overrides are compared relationally.
pub proof fn lemma_requested_projections(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    schedule: Seq<Service>,
    requests: spec_fn(nat, nat) -> int,
    choices: spec_fn(nat, nat) -> int,
)
    requires
        forall|t: nat|
            t < contexts.len() ==> spec_replays_projection(
                lines,
                contexts[t as int],
                init,
                #[trigger] spec_projection(schedule, t),
                |k: nat| requests(t, k),
                |k: nat| choices(t, k),
            ),
    ensures
        ({
            let family = spec_rebound_contexts(contexts, choices);
            &&& requested_traces(lines, contexts, schedule, requests) == projected_traces(
                lines,
                family,
                schedule,
            )
            &&& requested_folds(lines, contexts, schedule, requests) == projected_folds(
                lines,
                family,
                schedule,
            )
            &&& all_requested_returned(lines, contexts, schedule, requests) == spec_all_returned(
                lines,
                family,
                schedule,
            )
            &&& requested_coherent_schedule(lines, contexts, init, schedule, requests)
                == spec_coherent_schedule(lines, family, init, schedule)
            &&& forall|after: Map<int, int>, words: Map<int, real>|
                #![trigger requested_ideal_completion(lines, contexts, init, schedule, requests, after, words)]
                #![trigger projected_ideal_completion(lines, family, init, schedule, after, words)]
                requested_ideal_completion(lines, contexts, init, schedule, requests, after, words)
                    <==> projected_ideal_completion(lines, family, init, schedule, after, words)
        }),
{
    hide(spec_step);
    hide(spec_projection);
    hide(requested_ideal_after);
    hide(local_ideal_after);
    hide(spec_requested_events_before);
    hide(spec_local_events_before);
    hide(requested_coherent_schedule);
    hide(spec_coherent_schedule);
    hide(grid_completion);
    lemma_requested_coherence_replay(lines, contexts, init, schedule, requests, choices);
    let family = spec_rebound_contexts(contexts, choices);
    let traces = requested_traces(lines, contexts, schedule, requests);
    let folds = requested_folds(lines, contexts, schedule, requests);
    assert forall|t: nat| t < contexts.len() implies {
        let states = #[trigger] spec_projection(schedule, t);
        &&& requested_returned(lines, contexts[t as int], states, |k: nat| requests(t, k))
            == spec_returned(lines, family[t as int], states)
        &&& traces[t as int] == projected_traces(lines, family, schedule)[t as int]
        &&& folds[t as int] == projected_folds(lines, family, schedule)[t as int]
    } by {
        let states = spec_projection(schedule, t);
        let ctx = contexts[t as int];
        let local = |k: nat| requests(t, k);
        let stream = |k: nat| choices(t, k);
        lemma_requested_events_replay(lines, ctx, init, states, local, stream, states.len());
        if states.len() > 0 {
            let k = (states.len() - 1) as nat;
            assert(scalar::spec_replays_attempt(lines, ctx, states[k as int], k, local, stream));
            lemma_requested_ideal_replay(lines, ctx, init, states, local, stream, k);
        }
    }
    assert(traces =~= projected_traces(lines, family, schedule));
    assert(folds =~= projected_folds(lines, family, schedule));
    assert forall|a: int, x: real| #[trigger]
        requested_override(folds, a, x) <==> projected_override(lines, family, schedule, a, x) by {}
}

} // verus!
