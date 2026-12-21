//! Observations of completed coherent schedules. Synchronized completion is a
//! model condition on the committed events, not a property of the last views.
//! `isolated_returns` fixes common parameters as well as each return length.
use super::*;
use crate::effects::element::ownership as cells;
use crate::global_effects::*;
use crate::ideal::grid::*;
use crate::ideal::views::*;
use crate::ideal::*;
use crate::interference::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::{OpSpec, Storage};

verus! {

/// Count every committed event, scanning even the terminal attempt.
pub open spec fn projected_traces(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    schedule: Seq<Service>,
) -> Seq<Seq<MemoryEvent>> {
    Seq::new(
        contexts.len(),
        |t: int|
            {
                let states = spec_projection(schedule, t as nat);
                spec_local_events_before(lines, contexts[t], states, states.len())
            },
    )
}

/// Ret emits no event but is not a successful ideal transfer. Only a returned
/// thread can supply a fold, taken just before its terminal attempt.
pub open spec fn projected_folds(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    schedule: Seq<Service>,
) -> Seq<Option<IdealValues>> {
    Seq::new(
        contexts.len(),
        |t: int|
            {
                let states = spec_projection(schedule, t as nat);
                if spec_returned(lines, contexts[t], states) {
                    local_ideal_after(lines, contexts[t], states, (states.len() - 1) as nat)
                } else {
                    None
                }
            },
    )
}

/// Pair membership retains every contribution. Undefined folds are rejected
/// separately, even when their absence would not change any pair.
pub open spec fn projected_override(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    schedule: Seq<Service>,
    a: int,
    x: Cut,
) -> bool {
    let folds = projected_folds(lines, contexts, schedule);
    exists|t: int|
        0 <= t < contexts.len() && match #[trigger] folds[t] {
            Some(v) => v.words.contains_pair(a, x),
            None => false,
        }
}

pub open spec fn projected_ideal_completion(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    schedule: Seq<Service>,
    after: Map<int, int>,
    words: Map<int, Cut>,
) -> bool {
    &&& spec_coherent_schedule(lines, contexts, init, schedule)
    &&& spec_all_returned(lines, contexts, schedule)
    &&& grid_completion(init.mem, after, projected_traces(lines, contexts, schedule))
    &&& forall|t: int|
        0 <= t < contexts.len() ==> #[trigger] projected_folds(lines, contexts, schedule)[t] is Some
    &&& forall|a: int, x: Cut| #[trigger]
        words.contains_pair(a, x) <==> projected_override(lines, contexts, schedule, a, x)
}

} // verus!
/// Observe the actual request at each local attempt. Rebinding the choice streams
/// preserves these observations without replacing any pre-attempt view.
pub mod adaptive {
    use super::*;
    use crate::dispatch::adaptive::*;
    use crate::footprint::*;
    use crate::hazards::conditional::*;
    use verimath_model::analysis::Cut;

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
                if spec_requested_returned(lines, contexts[t], states, local) {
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
            spec_attempted_load(lines, s) matches Some((addr, width)) ==> forall|a: int|
                addr <= a < addr + width ==> #[trigger] trace_byte_effect(
                    init.mem,
                    s.mem,
                    events,
                    a,
                )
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

pub open spec fn requested_override(folds: Seq<Option<IdealValues>>, a: int, x: Cut) -> bool {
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
    words: Map<int, Cut>,
) -> bool {
    let folds = requested_folds(lines, contexts, schedule, requests);
    &&& requested_coherent_schedule(lines, contexts, init, schedule, requests)
    &&& spec_all_requested_returned(lines, contexts, schedule, requests)
    &&& grid_completion(init.mem, after, requested_traces(lines, contexts, schedule, requests))
    &&& forall|t: int| 0 <= t < folds.len() ==> #[trigger] folds[t] is Some
    &&& forall|a: int, x: Cut| #[trigger]
        words.contains_pair(a, x) <==> requested_override(folds, a, x)
}

} // verus!
}
