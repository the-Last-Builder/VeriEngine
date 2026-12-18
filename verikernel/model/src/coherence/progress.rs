//! Finite extensions keep the original views and the entire request record.
//! Existence of such extensions imposes no service obligation on a device.
use super::*;
use crate::dispatch::adaptive::*;
use crate::footprint::spec_same_private;
use crate::global_effects::isolated_traces;
use crate::hazards::conditional::*;
use crate::interference::conflict_free;

verus! {

/// The last local attempt must exist and actually return under its request.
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

proof fn lemma_return_lengths(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
) -> (lengths: Seq<nat>)
    requires
        spec_conflict_free_returns(lines, contexts, init),
    ensures
        spec_isolated_returns(lines, contexts, init, lengths),
        lengths == choose|ns: Seq<nat>| spec_isolated_returns(lines, contexts, init, ns),
{
    let witness = choose|lengths: Seq<nat>| #[trigger]
        spec_isolated_returns(lines, contexts, init, lengths) && conflict_free(
            isolated_traces(lines, contexts, init, lengths),
        );
    assert(spec_isolated_returns(lines, contexts, init, witness));
    assert(exists|lengths: Seq<nat>| spec_isolated_returns(lines, contexts, init, lengths));
    choose|ns: Seq<nat>| spec_isolated_returns(lines, contexts, init, ns)
}

proof fn lemma_requested_events_push(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    states: Seq<ThreadState>,
    state: ThreadState,
    requests: spec_fn(nat) -> int,
    k: nat,
)
    requires
        k <= states.len(),
    ensures
        spec_requested_events_before(lines, ctx, states.push(state), requests, k)
            == spec_requested_events_before(lines, ctx, states, requests, k),
    decreases k,
{
    hide(spec_step_mem_event);
    if k > 0 {
        lemma_requested_events_push(lines, ctx, states, state, requests, (k - 1) as nat);
        assert(states.push(state)[k - 1] == states[k - 1]);
    }
}

/// Only the old attempts have to replay. Each private-state transition starts
/// at one of them, and even the new load uses only their committed events.
proof fn lemma_adaptive_push(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    schedule: Seq<Service>,
    requests: spec_fn(nat, nat) -> int,
    choices: spec_fn(nat, nat) -> int,
    a: Service,
)
    requires
        spec_coherent_schedule(
            lines,
            spec_rebound_contexts(contexts, choices),
            init,
            schedule.push(a),
        ),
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
        spec_adaptive_schedule(lines, contexts, init, schedule.push(a), requests),
        spec_adaptive_visibility(lines, contexts, init, schedule.push(a), requests),
{
    hide(spec_step);
    hide(spec_step_mem_event);
    let next = schedule.push(a);
    let family = spec_rebound_contexts(contexts, choices);
    assert forall|t: nat| t < contexts.len() implies {
        let states = #[trigger] spec_projection(next, t);
        &&& states.len() > 0 ==> spec_same_private(states[0], init)
        &&& forall|k: nat|
            k + 1 < states.len() ==> {
                let s = #[trigger] states[k as int];
                let local = spec_with_choices(contexts[t as int], |_: nat| requests(t, k));
                &&& spec_is_next(lines, local, s)
                &&& spec_same_private(states[(k + 1) as int], spec_next_state(lines, local, s))
            }
    } by {
        lemma_projection_push(schedule, a, t);
        let old = spec_projection(schedule, t);
        let states = spec_projection(next, t);
        assert forall|k: nat| k + 1 < states.len() implies {
            let s = #[trigger] states[k as int];
            let local = spec_with_choices(contexts[t as int], |_: nat| requests(t, k));
            &&& spec_is_next(lines, local, s)
            &&& spec_same_private(states[(k + 1) as int], spec_next_state(lines, local, s))
        } by {
            assert(k < old.len());
            assert(states[k as int] == old[k as int]);
            assert(spec_is_next(lines, family[t as int], states[k as int]));
        }
    }
    assert forall|i: int| 0 <= i < next.len() implies {
        let t = (#[trigger] next[i]).thread;
        let k = spec_projection(next.take(i), t).len();
        let states = spec_projection(next, t);
        spec_conditional_load(
            lines,
            init,
            next,
            i,
            spec_requested_events_before(
                lines,
                contexts[t as int],
                states,
                |j: nat| requests(t, j),
                k,
            ),
        )
    } by {
        lemma_service_position(next, i);
        let t = next[i].thread;
        lemma_projection_push(schedule, a, t);
        let k = spec_projection(next.take(i), t).len();
        let old = spec_projection(schedule, t);
        let local = |j: nat| requests(t, j);
        lemma_requested_events_replay(
            lines,
            contexts[t as int],
            init,
            old,
            local,
            |j: nat| choices(t, j),
            k,
        );
        if a.thread == t {
            lemma_requested_events_push(lines, contexts[t as int], old, a.state, local, k);
            lemma_events_push(lines, family[t as int], old, a.state, k);
        }
        assert(spec_visible_at(lines, family[t as int], init, spec_projection(next, t), k));
    }
}

/// Any absent thread or thread with a last requested Next can be serviced.
/// Under the premises the open last attempt cannot fault either.
pub proof fn lemma_extend_adaptive_schedule(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    schedule: Seq<Service>,
    requests: spec_fn(nat, nat) -> int,
    t: nat,
) -> (a: Service)
    requires
        forall|streams: spec_fn(nat, nat) -> int|
            spec_conflict_free_returns(
                lines,
                #[trigger] spec_rebound_contexts(contexts, streams),
                init,
            ),
        spec_adaptive_schedule(lines, contexts, init, schedule, requests),
        spec_adaptive_visibility(lines, contexts, init, schedule, requests),
        t < contexts.len(),
        !spec_requested_returned(
            lines,
            contexts[t as int],
            spec_projection(schedule, t),
            |j: nat| requests(t, j),
        ),
    ensures
        a.thread == t,
        spec_adaptive_schedule(lines, contexts, init, schedule.push(a), requests),
        spec_adaptive_visibility(lines, contexts, init, schedule.push(a), requests),
{
    hide(spec_step);
    let choices = lemma_adaptive_coherence(lines, contexts, init, schedule, requests);
    let family = spec_rebound_contexts(contexts, choices);
    let lengths = lemma_return_lengths(lines, family, init);
    let states = spec_projection(schedule, t);
    if states.len() > 0 {
        let k = (states.len() - 1) as nat;
        assert(states[k as int] == states.last());
        assert(spec_is_next(lines, family[t as int], states.last()));
    }
    let a = lemma_extend_coherent_schedule(lines, family, init, lengths, schedule, t);
    lemma_adaptive_push(lines, contexts, init, schedule, requests, choices, a);
    a
}

/// The original choices supply one bound for all prefixes, even when the
/// joint family replaying their attempts changes with every extension.
pub proof fn lemma_complete_adaptive_prefix(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    schedule: Seq<Service>,
    requests: spec_fn(nat, nat) -> int,
) -> (done: Seq<Service>)
    requires
        forall|streams: spec_fn(nat, nat) -> int|
            spec_conflict_free_returns(
                lines,
                #[trigger] spec_rebound_contexts(contexts, streams),
                init,
            ),
        spec_adaptive_schedule(lines, contexts, init, schedule, requests),
        spec_adaptive_visibility(lines, contexts, init, schedule, requests),
    ensures
        schedule.len() <= done.len(),
        done.take(schedule.len() as int) == schedule,
        spec_adaptive_schedule(lines, contexts, init, done, requests),
        spec_adaptive_visibility(lines, contexts, init, done, requests),
        forall|t: nat|
            t < contexts.len() ==> spec_requested_returned(
                lines,
                contexts[t as int],
                #[trigger] spec_projection(done, t),
                |j: nat| requests(t, j),
            ),
    decreases
            spec_service_bound(
                choose|ns: Seq<nat>| spec_isolated_returns(lines, contexts, init, ns),
            ) - schedule.len(),
{
    hide(spec_step);
    if forall|t: nat|
        t < contexts.len() ==> spec_requested_returned(
            lines,
            contexts[t as int],
            #[trigger] spec_projection(schedule, t),
            |j: nat| requests(t, j),
        ) {
        assert(schedule.take(schedule.len() as int) =~= schedule);
        schedule
    } else {
        let t = choose|t: nat|
            t < contexts.len() && !spec_requested_returned(
                lines,
                contexts[t as int],
                #[trigger] spec_projection(schedule, t),
                |j: nat| requests(t, j),
            );
        let a = lemma_extend_adaptive_schedule(lines, contexts, init, schedule, requests, t);
        let next = schedule.push(a);
        let original = |u: nat, k: nat|
            if u < contexts.len() {
                (contexts[u as int].scalar_choices)(k)
            } else {
                0int
            };
        assert(spec_rebound_contexts(contexts, original) =~= contexts) by {
            assert forall|i: int| 0 <= i < contexts.len() implies spec_rebound_contexts(
                contexts,
                original,
            )[i] == #[trigger] contexts[i] by {
                assert((|k: nat| original(i as nat, k)) =~= contexts[i].scalar_choices);
            }
        }
        let lengths = lemma_return_lengths(lines, contexts, init);
        lemma_adaptive_bound(lines, contexts, init, lengths, next, requests);
        let done = lemma_complete_adaptive_prefix(lines, contexts, init, next, requests);
        assert(done.take(schedule.len() as int) =~= schedule) by {
            assert forall|i: int| 0 <= i < schedule.len() implies done[i]
                == #[trigger] schedule[i] by {
                assert(done.take(next.len() as int)[i] == next[i]);
            }
        }
        done
    }
}

} // verus!
