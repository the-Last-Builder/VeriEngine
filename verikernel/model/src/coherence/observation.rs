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

pub mod adaptive;
mod controls;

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

/// The terminal view fixes the exact boundary between successful steps and Ret.
proof fn lemma_returned_view(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    n: nat,
    states: Seq<ThreadState>,
)
    requires
        spec_trace_ends(
            lines,
            ctx,
            init,
            n,
            StepOutcome::Terminated(spec_trace_state_after(lines, ctx, init, n)),
        ),
        crate::footprint::spec_candidate_prefix(lines, ctx, init, states),
        spec_local_visibility(lines, ctx, init, states),
        spec_returned(lines, ctx, states),
    ensures
        states.len() == n + 1,
        spec_step_mem_event(lines, ctx, states.last(), n) is None,
        spec_local_events_before(lines, ctx, states, states.len()) == spec_collect_trace_events(
            lines,
            ctx,
            init,
            n,
        ),
        local_ideal_after(lines, ctx, states, (states.len() - 1) as nat) == ideal_after(
            lines,
            ctx,
            init,
            n,
        ),
{
    hide(spec_step);
    hide(local_ideal_after);
    hide(ideal_after);
    lemma_visible_replay(lines, ctx, init, n, states, (states.len() - 1) as nat);
    assert(states.len() == n + 1);
    assert(spec_step_mem_event(lines, ctx, states.last(), n) is None);
    lemma_visible_ideal_replay(lines, ctx, init, n, states, n);
}

/// Use the same context (including its choices) and length for both replays.
/// No definedness premise: even a failed ideal transfer is preserved.
pub proof fn lemma_returned_projections(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
    schedule: Seq<Service>,
)
    requires
        isolated_returns(lines, contexts, init, ns),
        spec_coherent_schedule(lines, contexts, init, schedule),
        spec_all_returned(lines, contexts, schedule),
    ensures
        projected_traces(lines, contexts, schedule) == isolated_traces(lines, contexts, init, ns),
        forall|t: int|
            #![trigger ns[t]]
            #![trigger projected_folds(lines, contexts, schedule)[t]]
            #![trigger ideal_after(lines, contexts[t], init, ns[t])]
            0 <= t < contexts.len() ==> {
                let states = spec_projection(schedule, t as nat);
                &&& states.len() == ns[t] + 1
                &&& spec_step_mem_event(lines, contexts[t], states.last(), ns[t]) is None
                &&& projected_folds(lines, contexts, schedule)[t] == ideal_after(
                    lines,
                    contexts[t],
                    init,
                    ns[t],
                )
            },
{
    hide(spec_step);
    hide(spec_trace_ends);
    hide(ideal_after);
    hide(local_ideal_after);
    hide(spec_projection);
    hide(spec_collect_trace_events);
    hide(spec_local_events_before);
    hide(spec_step_mem_event);
    hide(crate::footprint::spec_candidate_prefix);
    hide(spec_local_visibility);
    let traces = projected_traces(lines, contexts, schedule);
    let folds = projected_folds(lines, contexts, schedule);
    assert forall|t: int|
        #![trigger ns[t]]
        #![trigger folds[t]]
        #![trigger traces[t]]
        0 <= t < contexts.len() implies {
        let states = spec_projection(schedule, t as nat);
        &&& states.len() == ns[t] + 1
        &&& spec_step_mem_event(lines, contexts[t], states.last(), ns[t]) is None
        &&& folds[t] == ideal_after(lines, contexts[t], init, ns[t])
        &&& traces[t] == isolated_traces(lines, contexts, init, ns)[t]
    } by {
        let states = spec_projection(schedule, t as nat);
        assert(spec_returned(lines, contexts[t], states));
        lemma_returned_view(lines, contexts[t], init, ns[t], states);
    }
    assert(traces =~= isolated_traces(lines, contexts, init, ns));
}

/// Conflict freedom is checked independently on the isolated traces. The
/// unique synchronized image need not agree with any terminal view.
pub proof fn lemma_projected_completion(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
    schedule: Seq<Service>,
) -> (image: Map<int, int>)
    requires
        isolated_returns(lines, contexts, init, ns),
        conflict_free(isolated_traces(lines, contexts, init, ns)),
        spec_coherent_schedule(lines, contexts, init, schedule),
        spec_all_returned(lines, contexts, schedule),
    ensures
        ({
            let traces = projected_traces(lines, contexts, schedule);
            &&& grid_completion(init.mem, image, traces)
            &&& forall|after: Map<int, int>| #[trigger]
                grid_completion(init.mem, after, traces) ==> after == image
            &&& forall|after: Map<int, int>| #[trigger]
                grid_completion(init.mem, after, traces) <==> grid_completion(
                    init.mem,
                    after,
                    isolated_traces(lines, contexts, init, ns),
                )
        }),
{
    lemma_returned_projections(lines, contexts, init, ns, schedule);
    lemma_isolated_completion(lines, contexts, init, ns);
    let traces = projected_traces(lines, contexts, schedule);
    let image = choose|after: Map<int, int>| grid_completion(init.mem, after, traces);
    assert forall|after: Map<int, int>| #[trigger]
        grid_completion(init.mem, after, traces) implies after == image by {
        lemma_grid_completion_unique(init.mem, after, image, traces);
    }
    image
}

/// Transfer membership in both directions at the same thread index, without
/// selecting a writer. If even one fold fails, neither union exists.
pub proof fn lemma_projected_ideal_completion(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
    schedule: Seq<Service>,
)
    requires
        isolated_returns(lines, contexts, init, ns),
        conflict_free(isolated_traces(lines, contexts, init, ns)),
        spec_coherent_schedule(lines, contexts, init, schedule),
        spec_all_returned(lines, contexts, schedule),
    ensures
        (forall|t: int|
            0 <= t < contexts.len() ==> #[trigger] projected_folds(
                lines,
                contexts,
                schedule,
            )[t] is Some) <==> defined_folds(lines, contexts, init, ns),
        forall|a: int, x: Cut| #[trigger]
            projected_override(lines, contexts, schedule, a, x) <==> supplied_override(
                lines,
                contexts,
                init,
                ns,
                a,
                x,
            ),
        forall|after: Map<int, int>, words: Map<int, Cut>|
            #![trigger projected_ideal_completion(lines, contexts, init, schedule, after, words)]
            #![trigger grid_ideal_completion(lines, contexts, init, ns, after, words)]
            projected_ideal_completion(lines, contexts, init, schedule, after, words)
                <==> grid_ideal_completion(lines, contexts, init, ns, after, words),
{
    hide(ideal_after);
    hide(projected_folds);
    hide(grid_completion);
    hide(spec_coherent_schedule);
    hide(spec_all_returned);
    hide(spec_trace_ends);
    lemma_returned_projections(lines, contexts, init, ns, schedule);
    let folds = projected_folds(lines, contexts, schedule);
    assert forall|a: int, x: Cut| #[trigger]
        projected_override(lines, contexts, schedule, a, x) <==> supplied_override(
            lines,
            contexts,
            init,
            ns,
            a,
            x,
        ) by {
        if projected_override(lines, contexts, schedule, a, x) {
            let t = choose|t: int|
                0 <= t < contexts.len() && match #[trigger] folds[t] {
                    Some(v) => v.words.contains_pair(a, x),
                    None => false,
                };
            assert(folds[t] == ideal_after(lines, contexts[t], init, ns[t]));
        } else if supplied_override(lines, contexts, init, ns, a, x) {
            let t = choose|t: int|
                0 <= t < contexts.len() && match #[trigger] ideal_after(
                    lines,
                    contexts[t],
                    init,
                    ns[t],
                ) {
                    Some(v) => v.words.contains_pair(a, x),
                    None => false,
                };
            assert(folds[t] == ideal_after(lines, contexts[t], init, ns[t]));
        }
    }
}

/// For any synchronized physical image, the actual ideal union exists exactly
/// when every fold is defined. Its words are unique on that same image.
pub proof fn lemma_projected_ideal_union(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
    schedule: Seq<Service>,
    after: Map<int, int>,
)
    requires
        isolated_returns(lines, contexts, init, ns),
        conflict_free(isolated_traces(lines, contexts, init, ns)),
        spec_coherent_schedule(lines, contexts, init, schedule),
        spec_all_returned(lines, contexts, schedule),
        grid_completion(init.mem, after, projected_traces(lines, contexts, schedule)),
    ensures
        (exists|words: Map<int, Cut>|
            projected_ideal_completion(lines, contexts, init, schedule, after, words))
            <==> defined_folds(lines, contexts, init, ns),
        forall|left: Map<int, Cut>, right: Map<int, Cut>| #[trigger]
            projected_ideal_completion(lines, contexts, init, schedule, after, left)
                && #[trigger] projected_ideal_completion(
                lines,
                contexts,
                init,
                schedule,
                after,
                right,
            ) ==> left == right,
{
    hide(projected_ideal_completion);
    hide(ideal_after);
    hide(grid_completion);
    hide(supplied_override);
    lemma_returned_projections(lines, contexts, init, ns, schedule);
    lemma_projected_ideal_completion(lines, contexts, init, ns, schedule);
    if defined_folds(lines, contexts, init, ns) {
        lemma_grid_ideal_exists(lines, contexts, init, ns);
        let (other, words) = choose|other: Map<int, int>, words: Map<int, Cut>|
            grid_ideal_completion(lines, contexts, init, ns, other, words);
        lemma_grid_completion_unique(
            init.mem,
            after,
            other,
            projected_traces(lines, contexts, schedule),
        );
        assert(projected_ideal_completion(lines, contexts, init, schedule, after, words));
    }
    assert forall|left: Map<int, Cut>, right: Map<int, Cut>| #[trigger]
        projected_ideal_completion(lines, contexts, init, schedule, after, left)
            && #[trigger] projected_ideal_completion(
            lines,
            contexts,
            init,
            schedule,
            after,
            right,
        ) implies left == right by {
        lemma_grid_ideal_unique(lines, contexts, init, ns, after, left, after, right);
    }
}

/// Equality of sequences preserves multiplicity, not just the set of touched
/// addresses. The ideal comparison decodes fallback bits from this same image.
pub proof fn lemma_projected_observation(
    s: &OpSpec,
    inp: &InputState,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
    schedule: Seq<Service>,
    after: Map<int, int>,
    acc_dtype: Storage,
)
    requires
        isolated_returns(lines, contexts, init, ns),
        conflict_free(isolated_traces(lines, contexts, init, ns)),
        spec_coherent_schedule(lines, contexts, init, schedule),
        spec_all_returned(lines, contexts, schedule),
        grid_completion(init.mem, after, projected_traces(lines, contexts, schedule)),
    ensures
        ({
            let actual = projected_traces(lines, contexts, schedule);
            let reference = isolated_traces(lines, contexts, init, ns);
            let observed = cells::image::observation(s, inp, contexts[0], after, actual, acc_dtype);
            let expected = cells::image::observation(
                s,
                inp,
                contexts[0],
                after,
                reference,
                acc_dtype,
            );
            &&& grid_events(actual) == grid_events(reference)
            &&& observed == expected
            &&& forall|b: u32, p: Seq<int>| #[trigger]
                (observed.writes)(b, p) == (expected.writes)(b, p)
        }),
        forall|words: Map<int, Cut>| #[trigger]
            projected_ideal_completion(lines, contexts, init, schedule, after, words)
                ==> grid_ideal_outputs_match(s, inp, lines, contexts, init, ns, after)
                == ideal_image_matches(
                s,
                inp,
                contexts[0],
                ThreadState { mem: after, ..init },
                IdealValues { words, ..empty_ideal() },
            ),
        grid_ideal_outputs_match(s, inp, lines, contexts, init, ns, after) <==> exists|
            words: Map<int, Cut>,
        |
            {
                &&& #[trigger] projected_ideal_completion(
                    lines,
                    contexts,
                    init,
                    schedule,
                    after,
                    words,
                )
                &&& ideal_image_matches(
                    s,
                    inp,
                    contexts[0],
                    ThreadState { mem: after, ..init },
                    IdealValues { words, ..empty_ideal() },
                )
            },
{
    hide(ideal_image_matches);
    hide(projected_ideal_completion);
    hide(grid_ideal_completion);
    lemma_returned_projections(lines, contexts, init, ns, schedule);
    lemma_projected_ideal_completion(lines, contexts, init, ns, schedule);
    assert forall|words: Map<int, Cut>| #[trigger]
        projected_ideal_completion(
            lines,
            contexts,
            init,
            schedule,
            after,
            words,
        ) implies grid_ideal_outputs_match(s, inp, lines, contexts, init, ns, after)
        == ideal_image_matches(
        s,
        inp,
        contexts[0],
        ThreadState { mem: after, ..init },
        IdealValues { words, ..empty_ideal() },
    ) by {
        lemma_grid_ideal_comparison(s, inp, lines, contexts, init, ns, after, words);
    }
}

} // verus!
