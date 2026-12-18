//! Extend a successful execution prefix without assuming it will terminate.
use super::*;
use crate::counted_loop::{lemma_prefix_trace, next_prefix};

verus! {

/// Replay reaches the witnessed endpoint, even for an empty prefix.
pub proof fn lemma_prefix_state(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    n: nat,
    end: ThreadState,
)
    requires
        next_prefix(lines, ctx, init, n, end),
    ensures
        spec_trace_state_after(lines, ctx, init, n) == end,
    decreases n,
{
    hide(spec_step);
    if n > 0 {
        lemma_prefix_state(lines, ctx, spec_next_state(lines, ctx, init), (n - 1) as nat, end);
    }
}

// Peeling a step advances the collector's base even if the head emits no event.
proof fn lemma_extend_from(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    base: nat,
    n: nat,
    end: ThreadState,
    t: ThreadState,
)
    requires
        next_prefix(lines, ctx, init, n, end),
        spec_step(lines, ctx, end) == StepOutcome::Next(t),
    ensures
        next_prefix(lines, ctx, init, n + 1, t),
        ({
            let before = spec_collect_trace_events_from(lines, ctx, init, base, n);
            let after = spec_collect_trace_events_from(lines, ctx, init, base, n + 1);
            match spec_step_mem_event(lines, ctx, end, base + n) {
                Some(e) => after == before.push(e),
                None => after == before,
            }
        }),
    decreases n,
{
    hide(spec_step);
    hide(spec_step_mem_event);
    if n == 0 {
        reveal_with_fuel(next_prefix, 2);
        reveal_with_fuel(spec_collect_trace_events_from, 2);
        if let Some(e) = spec_step_mem_event(lines, ctx, end, base) {
            assert(seq![e] + Seq::empty() =~= Seq::empty().push(e));
        }
    } else {
        let s = spec_next_state(lines, ctx, init);
        lemma_extend_from(lines, ctx, s, base + 1, (n - 1) as nat, end, t);
        if let Some(head) = spec_step_mem_event(lines, ctx, init, base) {
            if let Some(e) = spec_step_mem_event(lines, ctx, end, base + n) {
                let rest = spec_collect_trace_events_from(lines, ctx, s, base + 1, (n - 1) as nat);
                assert(seq![head] + rest.push(e) =~= (seq![head] + rest).push(e));
            }
        }
    }
}

/// Append a successful step. The event index counts steps, not earlier events.
pub proof fn lemma_extend_prefix(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    n: nat,
    end: ThreadState,
    t: ThreadState,
)
    requires
        next_prefix(lines, ctx, init, n, end),
        spec_step(lines, ctx, end) == StepOutcome::Next(t),
    ensures
        next_prefix(lines, ctx, init, n + 1, t),
        spec_trace_state_after(lines, ctx, init, n + 1) == t,
        ({
            let before = spec_collect_trace_events(lines, ctx, init, n);
            let after = spec_collect_trace_events(lines, ctx, init, n + 1);
            match spec_step_mem_event(lines, ctx, end, n) {
                Some(e) => e.step_index == n && after == before.push(e),
                None => after == before,
            }
        }),
{
    hide(spec_step);
    hide(spec_step_mem_event);
    lemma_extend_from(lines, ctx, init, 0, n, end, t);
    lemma_prefix_state(lines, ctx, init, n + 1, t);
    if let Some(e) = spec_step_mem_event(lines, ctx, end, n) {
        lemma_step_mem_event_fields(lines, ctx, end, n, e);
    }
}

/// A terminating fetch closes the trace without adding a step or an event.
pub proof fn lemma_terminate_prefix(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    n: nat,
    end: ThreadState,
)
    requires
        next_prefix(lines, ctx, init, n, end),
        spec_step(lines, ctx, end) == StepOutcome::Terminated(end),
    ensures
        spec_trace_state_after(lines, ctx, init, n) == end,
        spec_trace_outcome(lines, ctx, init, n) == StepOutcome::Terminated(end),
        spec_trace_ends(lines, ctx, init, n, StepOutcome::Terminated(end)),
        spec_trace_events(lines, ctx, init, n, spec_collect_trace_events(lines, ctx, init, n)),
{
    hide(spec_step);
    lemma_prefix_state(lines, ctx, init, n, end);
    lemma_prefix_trace(lines, ctx, init, n, end, n, StepOutcome::Terminated(end));
}

} // verus!
