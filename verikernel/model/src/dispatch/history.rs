//! Adaptive prefixes need not share a replay stream or even a request record.
use super::adaptive::*;
use super::*;
use crate::global_effects::isolated_traces;
use crate::hazards::conditional::*;
use crate::hazards::*;
use crate::interference::conflict_free;
use crate::visibility::spec_attempted_load;

verus! {

/// Apply at any common prefix containing both attempts. A later writer, even
/// one that faults on the open tail, counts without any visibility premise.
pub proof fn lemma_adaptive_exclusion(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    schedule: Seq<Service>,
    requests: spec_fn(nat, nat) -> int,
    i: int,
)
    requires
        spec_adaptive_schedule(lines, contexts, init, schedule, requests),
        forall|streams: spec_fn(nat, nat) -> int|
            spec_conflict_free_returns(
                lines,
                #[trigger] spec_rebound_contexts(contexts, streams),
                init,
            ),
        0 <= i < schedule.len(),
    ensures
        forall|j: int|
            0 <= j < schedule.len() && (#[trigger] schedule[j]).thread != schedule[i].thread ==> {
                let s = schedule[i].state;
                let r = schedule[j].state;
                &&& s.pc < lines.len() && r.pc < lines.len()
                &&& match (
                    spec_fetched_f32(lines[s.pc as int]),
                    spec_fetched_f32(lines[r.pc as int]),
                ) {
                    (Some((rd, write)), Some((other, other_write))) => {
                        let a = spec_current_rd(s, rd);
                        let b = spec_current_rd(r, other);
                        &&& a is Ok && b is Ok
                        &&& write || other_write ==> a->Ok_0 + 4 <= b->Ok_0 || b->Ok_0 + 4
                            <= a->Ok_0
                    },
                    _ => true,
                }
            },
        forall|a: int|
            ((spec_attempted_load(lines, schedule[i].state) matches Some(addr) && addr <= a < addr
                + 4) || spec_store_attempt_at(lines, schedule[i].state, a))
                ==> #[trigger] spec_no_foreign_store(lines, schedule, schedule[i].thread, a),
{
    hide(spec_step);
    let choices = lemma_schedule_choices(lines, contexts, init, schedule, requests);
    let family = spec_rebound_contexts(contexts, choices);
    let lengths = choose|lengths: Seq<nat>| #[trigger]
        spec_isolated_returns(lines, family, init, lengths) && conflict_free(
            isolated_traces(lines, family, init, lengths),
        );
    assert forall|j: int|
        0 <= j < schedule.len() && (#[trigger] schedule[j]).thread != schedule[i].thread implies {
        let s = schedule[i].state;
        let r = schedule[j].state;
        &&& s.pc < lines.len() && r.pc < lines.len()
        &&& match (spec_fetched_f32(lines[s.pc as int]), spec_fetched_f32(lines[r.pc as int])) {
            (Some((rd, write)), Some((other, other_write))) => {
                let a = spec_current_rd(s, rd);
                let b = spec_current_rd(r, other);
                &&& a is Ok && b is Ok
                &&& write || other_write ==> a->Ok_0 + 4 <= b->Ok_0 || b->Ok_0 + 4 <= a->Ok_0
            },
            _ => true,
        }
    } by {
        lemma_attempts_disjoint(lines, family, init, lengths, schedule, i, j);
    }
}

/// A fault is not a request for more service; it must be ruled out separately.
pub open spec fn spec_adaptive_pending(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    schedule: Seq<Service>,
    requests: spec_fn(nat, nat) -> int,
) -> bool {
    exists|t: nat|
        t < contexts.len() && {
            let states = #[trigger] spec_projection(schedule, t);
            states.len() == 0 || spec_is_next(
                lines,
                spec_with_choices(
                    contexts[t as int],
                    |_: nat| requests(t, (states.len() - 1) as nat),
                ),
                states.last(),
            )
        }
}

pub open spec fn spec_all_requested_returned(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    schedule: Seq<Service>,
    requests: spec_fn(nat, nat) -> int,
) -> bool {
    forall|t: nat|
        t < contexts.len() ==> {
            let states = #[trigger] spec_projection(schedule, t);
            states.len() > 0 && spec_is_terminated(
                lines,
                spec_with_choices(
                    contexts[t as int],
                    |_: nat| requests(t, (states.len() - 1) as nat),
                ),
                states.last(),
            )
        }
}

proof fn lemma_stable_length(history: spec_fn(nat) -> Seq<Service>, bound: nat, now: nat) -> (k:
    nat)
    requires
        forall|i: nat| (#[trigger] history(i)).len() <= bound,
        forall|i: nat, j: nat|
            i < j ==> (#[trigger] history(i)).len() <= (#[trigger] history(j)).len(),
    ensures
        k >= now,
        forall|j: nat| j >= k ==> (#[trigger] history(j)).len() == history(k).len(),
    decreases bound - history(now).len(),
{
    if exists|j: nat| j > now && (#[trigger] history(j)).len() > history(now).len() {
        let later = choose|j: nat| j > now && (#[trigger] history(j)).len() > history(now).len();
        lemma_stable_length(history, bound, later)
    } else {
        now
    }
}

/// Only aggregate progress is required, with arbitrary stutter. Visibility is
/// given separately at each observation, not projected from a longer schedule.
pub proof fn lemma_eventual_adaptive_termination(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    history: spec_fn(nat) -> Seq<Service>,
    requests: spec_fn(nat) -> spec_fn(nat, nat) -> int,
    now: nat,
) -> (k: nat)
    requires
        forall|streams: spec_fn(nat, nat) -> int|
            spec_conflict_free_returns(
                lines,
                #[trigger] spec_rebound_contexts(contexts, streams),
                init,
            ),
        forall|i: nat|
            spec_adaptive_schedule(lines, contexts, init, #[trigger] history(i), requests(i))
                && spec_adaptive_visibility(lines, contexts, init, history(i), requests(i)),
        forall|i: nat, j: nat|
            i < j ==> (#[trigger] history(i)).len() <= (#[trigger] history(j)).len(),
        forall|i: nat|
            spec_adaptive_pending(lines, contexts, #[trigger] history(i), requests(i)) ==> exists|
                j: nat,
            |
                j > i && (#[trigger] history(j)).len() > history(i).len(),
    ensures
        k >= now,
        forall|j: nat|
            j >= k ==> spec_all_requested_returned(
                lines,
                contexts,
                #[trigger] history(j),
                requests(j),
            ),
{
    hide(spec_step);
    hide(spec_adaptive_schedule);
    hide(spec_adaptive_visibility);
    let original = |t: nat, n: nat| (contexts[t as int].scalar_choices)(n);
    assert(spec_rebound_contexts(contexts, original) =~= contexts) by {
        assert forall|i: int| 0 <= i < contexts.len() implies #[trigger] spec_rebound_contexts(
            contexts,
            original,
        )[i] == contexts[i] by {
            assert((|n: nat| original(i as nat, n)) =~= contexts[i].scalar_choices);
        }
    }
    let lengths = choose|lengths: Seq<nat>| #[trigger]
        spec_isolated_returns(lines, contexts, init, lengths) && conflict_free(
            isolated_traces(lines, contexts, init, lengths),
        );
    assert forall|i: nat| (#[trigger] history(i)).len() <= spec_service_bound(lengths) by {
        lemma_adaptive_bound(lines, contexts, init, lengths, history(i), requests(i));
    }
    let k = lemma_stable_length(history, spec_service_bound(lengths), now);
    assert forall|j: nat| j >= k implies spec_all_requested_returned(
        lines,
        contexts,
        #[trigger] history(j),
        requests(j),
    ) by {
        assert(!spec_adaptive_pending(lines, contexts, history(j), requests(j)));
        lemma_adaptive_coherence(lines, contexts, init, history(j), requests(j));
        assert forall|t: nat| t < contexts.len() implies {
            let states = #[trigger] spec_projection(history(j), t);
            states.len() > 0 && spec_is_terminated(
                lines,
                spec_with_choices(
                    contexts[t as int],
                    |_: nat| requests(j)(t, (states.len() - 1) as nat),
                ),
                states.last(),
            )
        } by {
            let states = spec_projection(history(j), t);
            assert(states.len() > 0);
            let last = (states.len() - 1) as nat;
            assert(states[last as int] == states.last());
        }
    }
    k
}

} // verus!
