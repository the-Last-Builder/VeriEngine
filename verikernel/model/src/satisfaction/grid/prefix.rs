//! Safety of the attempts already serviced, without requiring a complete schedule.
use super::*;
use crate::coherence::observation::adaptive::*;
use crate::coherence::*;
use crate::dispatch::adaptive::*;
use crate::dispatch::*;
use crate::footprint::*;
use crate::hazards::conditional::*;
use crate::visibility::*;

verus! {

/// The cutoff counts steps, not events. Advance the base even on silent steps.
pub(crate) proof fn lemma_collected_prefix(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    base: nat,
    k: nat,
    n: nat,
)
    requires
        k <= n,
    ensures
        ({
            let prefix = spec_collect_trace_events_from(lines, ctx, init, base, k);
            let full = spec_collect_trace_events_from(lines, ctx, init, base, n);
            &&& prefix.len() <= full.len()
            &&& prefix == full.take(prefix.len() as int)
        }),
    decreases k,
{
    hide(spec_step);
    hide(spec_step_mem_event);
    if k > 0 {
        if let StepOutcome::Next(next) = spec_step(lines, ctx, init) {
            lemma_collected_prefix(lines, ctx, next, base + 1, (k - 1) as nat, (n - 1) as nat);
        }
    }
    let prefix = spec_collect_trace_events_from(lines, ctx, init, base, k);
    let full = spec_collect_trace_events_from(lines, ctx, init, base, n);
    assert(prefix =~= full.take(prefix.len() as int));
}

/// Rebinding scalar choices does not change a declared cell's physical address.
pub(crate) proof fn lemma_permitted_prefix(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    replay: ThreadContext,
    prefix: Seq<MemoryEvent>,
    full: Seq<MemoryEvent>,
)
    requires
        ctx.params_u64 == replay.params_u64,
        cells::accesses_allowed(s, inp, replay, full),
        prefix.len() <= full.len(),
        prefix == full.take(prefix.len() as int),
    ensures
        cells::accesses_allowed(s, inp, ctx, prefix),
{
    hide(f32_cell);
    hide(protected_location);
    hide(readable_buffer);
    assert forall|i: int| 0 <= i < prefix.len() implies exists|b: u32, p: Shape|
        cells::permitted_at(s, inp, ctx, #[trigger] prefix[i], b, p) by {
        assert(prefix[i] == full[i]);
        let (b, p) = choose|b: u32, p: Shape| cells::permitted_at(s, inp, replay, full[i], b, p);
        assert(cells::permitted_at(s, inp, ctx, prefix[i], b, p));
    }
}

pub open spec fn requested_prefix_safe(
    s: &OpSpec,
    p: &KernelProgram,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    schedule: Seq<Service>,
    requests: spec_fn(nat, nat) -> int,
    choices: spec_fn(nat, nat) -> int,
    ns: Seq<nat>,
) -> bool {
    let family = spec_rebound_contexts(contexts, choices);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let actual = requested_traces(lines, contexts, schedule, requests);
    let isolated = isolated_traces(lines, family, init, ns);
    &&& conflict_free(actual)
    &&& forall|t: int|
        0 <= t < contexts.len() ==> {
            let events = #[trigger] actual[t];
            &&& events.len() <= isolated[t].len()
            &&& events == isolated[t].take(events.len() as int)
            &&& cells::accesses_allowed(s, inp, contexts[t], events)
        }
    &&& forall|i: int|
        0 <= i < schedule.len() ==> {
            let service = #[trigger] schedule[i];
            let t = service.thread;
            let k = spec_projection(schedule.take(i), t).len();
            let ctx = spec_with_choices(contexts[t as int], |_: nat| requests(t, k));
            let reference = spec_trace_state_after(lines, family[t as int], init, k);
            &&& t < contexts.len()
            &&& k <= ns[t as int]
            &&& spec_same_private(service.state, reference)
            &&& !(spec_step(lines, ctx, service.state) is Faulted)
            &&& spec_attempted_load(lines, service.state) matches Some((addr, width))
                ==> spec_same_load_bytes(service.state, reference, addr, width)
        }
}

/// Use the joint replay from adaptive coherence. An open Next contributes its
/// event, a Ret contributes none, and an absent thread has the empty prefix.
/// Memory views may differ from isolation except at the bytes actually loaded.
pub proof fn lemma_requested_prefix_safety(
    s: &OpSpec,
    p: &KernelProgram,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    schedule: Seq<Service>,
    requests: spec_fn(nat, nat) -> int,
    choices: spec_fn(nat, nat) -> int,
    ns: Seq<nat>,
    after: Map<int, int>,
)
    requires
        ({
            let family = spec_rebound_contexts(contexts, choices);
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            &&& grid_return(s, p, inp, family, mem, ns, after)
            &&& spec_coherent_schedule(lines, family, init, schedule)
            &&& forall|t: nat|
                t < contexts.len() ==> spec_replays_projection(
                    lines,
                    contexts[t as int],
                    init,
                    #[trigger] spec_projection(schedule, t),
                    |k: nat| requests(t, k),
                    |k: nat| choices(t, k),
                )
        }),
    ensures
        requested_prefix_safe(s, p, inp, contexts, mem, schedule, requests, choices, ns),
{
    hide(grid_ideal_outputs_match);
    hide(grid_completion);
    hide(run_obligations);
    hide(cells::store_coverage);
    hide(cells::accesses_allowed);
    hide(spec_trace_ends);
    hide(spec_step);
    hide(spec_step_mem_event);
    hide(spec_projection);
    hide(spec_local_events_before);
    hide(spec_collect_trace_events_from);
    hide(spec_trace_state_after);
    hide(spec_same_private);
    hide(spec_attempted_load);
    hide(spec_same_load_bytes);
    hide(conflicts);
    let family = spec_rebound_contexts(contexts, choices);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let actual = requested_traces(lines, contexts, schedule, requests);
    let isolated = isolated_traces(lines, family, init, ns);
    lemma_coherent_replay(lines, family, init, ns, schedule);
    assert forall|t: int| 0 <= t < contexts.len() implies {
        let events = #[trigger] actual[t];
        &&& events.len() <= isolated[t].len()
        &&& events == isolated[t].take(events.len() as int)
        &&& cells::accesses_allowed(s, inp, contexts[t], events)
    } by {
        let states = spec_projection(schedule, t as nat);
        lemma_requested_events_replay(
            lines,
            contexts[t],
            init,
            states,
            |k: nat| requests(t as nat, k),
            |k: nat| choices(t as nat, k),
            states.len(),
        );
        lemma_thread_bound(lines, family, init, ns, schedule, t as nat);
        if states.len() <= ns[t] {
            lemma_collected_prefix(lines, family[t], init, 0, states.len(), ns[t]);
        } else {
            assert(spec_returned(lines, family[t], states));
            assert(actual[t] == isolated[t]);
            assert(actual[t] =~= isolated[t].take(actual[t].len() as int));
        }
        lemma_permitted_prefix(s, inp, contexts[t], family[t], actual[t], isolated[t]);
    }
    assert forall|t: int, i: int, u: int, j: int|
        occurrence(actual, t, i) && occurrence(actual, u, j) && t != u implies !conflicts(
        #[trigger] actual[t][i],
        #[trigger] actual[u][j],
    ) by {
        assert(actual[t][i] == isolated[t][i]);
        assert(actual[u][j] == isolated[u][j]);
    }
    assert forall|i: int| 0 <= i < schedule.len() implies {
        let service = #[trigger] schedule[i];
        let t = service.thread;
        let k = spec_projection(schedule.take(i), t).len();
        let ctx = spec_with_choices(contexts[t as int], |_: nat| requests(t, k));
        let reference = spec_trace_state_after(lines, family[t as int], init, k);
        &&& t < contexts.len()
        &&& k <= ns[t as int]
        &&& spec_same_private(service.state, reference)
        &&& !(spec_step(lines, ctx, service.state) is Faulted)
        &&& spec_attempted_load(lines, service.state) matches Some((addr, width))
            ==> spec_same_load_bytes(service.state, reference, addr, width)
    } by {
        lemma_service_position(schedule, i);
        let t = schedule[i].thread;
        let k = spec_projection(schedule.take(i), t).len();
        let states = spec_projection(schedule, t);
        lemma_visible_replay(lines, family[t as int], init, ns[t as int], states, k);
        assert(crate::operational::scalar::spec_replays_attempt(
            lines,
            contexts[t as int],
            states[k as int],
            k,
            |j: nat| requests(t, j),
            |j: nat| choices(t, j),
        ));
    }
}

} // verus!
