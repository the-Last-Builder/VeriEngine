//! Cross-thread exclusion at fetch, before any visibility or commit requirement.
use crate::dispatch::*;
use crate::footprint::*;
use crate::global_effects::*;
use crate::interference::*;
use crate::ir::*;
use crate::operational::*;
use crate::visibility::*;
use vstd::prelude::*;

pub mod conditional;
mod controls;

verus! {

/// The returned index counts isolated memory events, not services or instructions.
/// A faulting attempt can have a reference occurrence but no committed event.
pub proof fn lemma_service_attempt(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    lengths: Seq<nat>,
    schedule: Seq<Service>,
    i: int,
) -> (index: Option<int>)
    requires
        spec_isolated_returns(lines, contexts, init, lengths),
        spec_raw_schedule(lines, contexts, init, schedule),
        0 <= i < schedule.len(),
    ensures
        ({
            let t = schedule[i].thread;
            let s = schedule[i].state;
            let k = spec_projection(schedule.take(i), t).len();
            let traces = isolated_traces(lines, contexts, init, lengths);
            &&& s.pc < lines.len()
            &&& match spec_fetched_access(lines[s.pc as int]) {
                Some((rd, write, width)) => {
                    &&& index is Some
                    &&& occurrence(traces, t as int, index->Some_0)
                    &&& {
                        let e = traces[t as int][index->Some_0];
                        &&& spec_matches_attempt(lines, s, k, e)
                        &&& spec_current_rd(s, rd) == Ok(e.addr)
                        &&& e.is_write == write && e.width == width
                        &&& 0 <= e.addr && e.addr + width <= 18446744073709551616
                        &&& (width == 2 && e.addr % 2 == 0) || (width == 4 && e.addr % 4 == 0)
                    }
                },
                None => index is None,
            }
        }),
{
    hide(spec_step);
    hide(spec_step_mem_event);
    lemma_service_position(schedule, i);
    let t = schedule[i].thread;
    let ctx = contexts[t as int];
    let k = spec_projection(schedule.take(i), t).len();
    let states = spec_projection(schedule, t);
    let n = lengths[t as int];
    lemma_access_prefix(lines, ctx, init, n, ctx.scalar_choices, states, k);
    let reference = spec_trace_state_after(lines, ctx, init, k);
    if let Some(e) = spec_step_mem_event(lines, ctx, reference, k) {
        lemma_step_mem_event_fields(lines, ctx, reference, k, e);
        let events = spec_collect_trace_events(lines, ctx, init, n);
        let j = choose|j: int| 0 <= j < events.len() && #[trigger] events[j] == e;
        Some(j)
    } else {
        None
    }
}

/// Distinct threads can share reads, but if either fetched a store the actual
/// byte ranges are disjoint. Neither service has to succeed.
pub proof fn lemma_attempts_disjoint(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    lengths: Seq<nat>,
    schedule: Seq<Service>,
    i: int,
    j: int,
)
    requires
        spec_isolated_returns(lines, contexts, init, lengths),
        conflict_free(isolated_traces(lines, contexts, init, lengths)),
        spec_raw_schedule(lines, contexts, init, schedule),
        0 <= i < schedule.len(),
        0 <= j < schedule.len(),
        schedule[i].thread != schedule[j].thread,
    ensures
        ({
            let s = schedule[i].state;
            let r = schedule[j].state;
            &&& s.pc < lines.len() && r.pc < lines.len()
            &&& match (
                spec_fetched_access(lines[s.pc as int]),
                spec_fetched_access(lines[r.pc as int]),
            ) {
                (Some((rd, write, width)), Some((other, other_write, other_width))) => {
                    let a = spec_current_rd(s, rd);
                    let b = spec_current_rd(r, other);
                    &&& a is Ok && b is Ok
                    &&& write || other_write ==> a->Ok_0 + width <= b->Ok_0 || b->Ok_0 + other_width
                        <= a->Ok_0
                },
                _ => true,
            }
        }),
{
    hide(spec_step);
    let left = lemma_service_attempt(lines, contexts, init, lengths, schedule, i);
    let right = lemma_service_attempt(lines, contexts, init, lengths, schedule, j);
    if let (Some(x), Some(y)) = (left, right) {
        let traces = isolated_traces(lines, contexts, init, lengths);
        assert(!conflicts(
            traces[schedule[i].thread as int][x],
            traces[schedule[j].thread as int][y],
        ));
    }
}

/// A loaded byte has no foreign reference writer, even later in an isolated
/// trace or in a thread that the schedule has not yet admitted.
pub proof fn lemma_attempted_load_no_foreign_writer(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    lengths: Seq<nat>,
    schedule: Seq<Service>,
    i: int,
    u: int,
    a: int,
)
    requires
        spec_isolated_returns(lines, contexts, init, lengths),
        conflict_free(isolated_traces(lines, contexts, init, lengths)),
        spec_raw_schedule(lines, contexts, init, schedule),
        0 <= i < schedule.len(),
        schedule[i].thread != u,
    ensures
        spec_attempted_load(lines, schedule[i].state) matches Some((addr, width)) ==> addr <= a
            < addr + width ==> !thread_writes_byte(
            isolated_traces(lines, contexts, init, lengths),
            u,
            a,
        ),
{
    hide(spec_step);
    let traces = isolated_traces(lines, contexts, init, lengths);
    let index = lemma_service_attempt(lines, contexts, init, lengths, schedule, i);
    if let Some((addr, width)) = spec_attempted_load(lines, schedule[i].state) {
        if addr <= a < addr + width && thread_writes_byte(traces, u, a) {
            let j = choose|j: int|
                occurrence(traces, u, j) && crate::effects::writes_byte(#[trigger] traces[u][j], a);
            lemma_writer_exclusive(traces, u, j, schedule[i].thread as int, index->Some_0, a);
        }
    }
}

} // verus!
