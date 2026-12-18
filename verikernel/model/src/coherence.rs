//! Finite schedules under conditional local visibility. Applying this memory
//! law requires independent exclusion of foreign writers at loaded locations.
//! Service order does not impose a global order on visible writes.
use crate::dispatch::*;
use crate::effects::*;
use crate::ir::*;
use crate::operational::*;
use crate::visibility::*;
use vstd::prelude::*;

pub mod observation;
pub mod progress;

verus! {

pub open spec fn spec_coherent_schedule(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    schedule: Seq<Service>,
) -> bool {
    &&& spec_raw_schedule(lines, contexts, init, schedule)
    &&& forall|t: nat|
        t < contexts.len() ==> {
            let states = #[trigger] spec_projection(schedule, t);
            states.len() > 0 ==> spec_local_visibility(lines, contexts[t as int], init, states)
        }
}

/// Even the open last attempt cannot fault. An unserved thread contributes
/// no events, and a final Ret does not consume an isolated Next step.
pub proof fn lemma_coherent_replay(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    lengths: Seq<nat>,
    schedule: Seq<Service>,
)
    requires
        spec_isolated_returns(lines, contexts, init, lengths),
        spec_coherent_schedule(lines, contexts, init, schedule),
    ensures
        spec_fault_free(lines, contexts, schedule),
        forall|t: nat|
            t < contexts.len() ==> {
                let states = #[trigger] spec_projection(schedule, t);
                let ctx = contexts[t as int];
                let events = spec_local_events_before(lines, ctx, states, states.len());
                &&& events == spec_collect_trace_events(lines, ctx, init, states.len())
                &&& spec_returned(lines, ctx, states) ==> events == spec_collect_trace_events(
                    lines,
                    ctx,
                    init,
                    lengths[t as int],
                )
            },
{
    hide(spec_step);
    assert forall|t: nat| t < contexts.len() implies {
        let states = #[trigger] spec_projection(schedule, t);
        let ctx = contexts[t as int];
        let events = spec_local_events_before(lines, ctx, states, states.len());
        &&& states.len() > 0 ==> !(spec_step(lines, ctx, states.last()) is Faulted)
        &&& events == spec_collect_trace_events(lines, ctx, init, states.len())
        &&& spec_returned(lines, ctx, states) ==> events == spec_collect_trace_events(
            lines,
            ctx,
            init,
            lengths[t as int],
        )
    } by {
        let states = spec_projection(schedule, t);
        if states.len() > 0 {
            let ctx = contexts[t as int];
            let k = (states.len() - 1) as nat;
            lemma_visible_replay(lines, ctx, init, lengths[t as int], states, k);
            if spec_returned(lines, ctx, states) {
                assert(spec_step_mem_event(lines, ctx, states.last(), k) == None);
            }
        }
    }
}

proof fn lemma_events_push(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    states: Seq<ThreadState>,
    state: ThreadState,
    k: nat,
)
    requires
        k <= states.len(),
    ensures
        spec_local_events_before(lines, ctx, states.push(state), k) == spec_local_events_before(
            lines,
            ctx,
            states,
            k,
        ),
    decreases k,
{
    hide(spec_step_mem_event);
    if k > 0 {
        lemma_events_push(lines, ctx, states, state, (k - 1) as nat);
        assert(states.push(state)[k - 1] == states[k - 1]);
    }
}

/// Only the new view uses the isolated memory. Its bytes are justified by
/// the actual earlier committed events, not by replacing the earlier views.
proof fn lemma_visibility_push(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    states: Seq<ThreadState>,
    state: ThreadState,
)
    requires
        states.len() > 0 ==> spec_local_visibility(lines, ctx, init, states),
        spec_local_events_before(lines, ctx, states, states.len()) == spec_collect_trace_events(
            lines,
            ctx,
            init,
            states.len(),
        ),
        state.mem == spec_trace_state_after(lines, ctx, init, states.len()).mem,
    ensures
        spec_local_visibility(lines, ctx, init, states.push(state)),
{
    let next = states.push(state);
    assert forall|k: nat| k < next.len() implies #[trigger] spec_visible_at(
        lines,
        ctx,
        init,
        next,
        k,
    ) by {
        lemma_events_push(lines, ctx, states, state, k);
        if k < states.len() {
            assert(spec_visible_at(lines, ctx, init, states, k));
        } else {
            let events = spec_local_events_before(lines, ctx, next, k);
            assert forall|a: int| #[trigger] trace_byte_effect(init.mem, state.mem, events, a) by {
                lemma_trace_byte(lines, ctx, init, 0, k, a);
            }
        }
    }
}

/// Any unfinished thread, including one not yet admitted, can be serviced.
pub proof fn lemma_extend_coherent_schedule(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    lengths: Seq<nat>,
    schedule: Seq<Service>,
    t: nat,
) -> (a: Service)
    requires
        spec_isolated_returns(lines, contexts, init, lengths),
        spec_coherent_schedule(lines, contexts, init, schedule),
        t < contexts.len(),
        !spec_returned(lines, contexts[t as int], spec_projection(schedule, t)),
    ensures
        a.thread == t,
        spec_coherent_schedule(lines, contexts, init, schedule.push(a)),
        forall|u: nat| #[trigger]
            spec_projection(schedule.push(a), u) == if u == t {
                spec_projection(schedule, u).push(a.state)
            } else {
                spec_projection(schedule, u)
            },
{
    hide(spec_step);
    let states = spec_projection(schedule, t);
    let ctx = contexts[t as int];
    lemma_coherent_replay(lines, contexts, init, lengths, schedule);
    let mem = spec_trace_state_after(lines, ctx, init, states.len()).mem;
    let state = spec_service_view(lines, ctx, init, states, mem);
    let a = Service { thread: t, state };
    lemma_extend_schedule(lines, contexts, init, schedule, t, mem);
    lemma_visibility_push(lines, ctx, init, states, state);
    assert forall|u: nat| #[trigger]
        spec_projection(schedule.push(a), u) == if u == t {
            spec_projection(schedule, u).push(a.state)
        } else {
            spec_projection(schedule, u)
        } by {
        lemma_projection_push(schedule, a, u);
    }
    a
}

pub proof fn lemma_maximal_coherent_termination(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    lengths: Seq<nat>,
    schedule: Seq<Service>,
)
    requires
        spec_isolated_returns(lines, contexts, init, lengths),
        spec_coherent_schedule(lines, contexts, init, schedule),
        forall|a: Service|
            !spec_coherent_schedule(lines, contexts, init, #[trigger] schedule.push(a)),
    ensures
        spec_all_returned(lines, contexts, schedule),
{
    assert forall|t: nat| t < contexts.len() implies spec_returned(
        lines,
        contexts[t as int],
        #[trigger] spec_projection(schedule, t),
    ) by {
        if !spec_returned(lines, contexts[t as int], spec_projection(schedule, t)) {
            lemma_extend_coherent_schedule(lines, contexts, init, lengths, schedule, t);
        }
    }
}

/// Complete a given coherent prefix without changing any past service.
pub proof fn lemma_complete_coherent_prefix(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    lengths: Seq<nat>,
    schedule: Seq<Service>,
) -> (done: Seq<Service>)
    requires
        spec_isolated_returns(lines, contexts, init, lengths),
        spec_coherent_schedule(lines, contexts, init, schedule),
    ensures
        schedule.len() <= done.len(),
        done.take(schedule.len() as int) == schedule,
        spec_coherent_schedule(lines, contexts, init, done),
        spec_all_returned(lines, contexts, done),
    decreases spec_service_bound(lengths) - schedule.len(),
{
    hide(spec_step);
    if spec_all_returned(lines, contexts, schedule) {
        assert(schedule.take(schedule.len() as int) =~= schedule);
        schedule
    } else {
        let t = choose|t: nat|
            t < contexts.len() && !spec_returned(
                lines,
                contexts[t as int],
                #[trigger] spec_projection(schedule, t),
            );
        let a = lemma_extend_coherent_schedule(lines, contexts, init, lengths, schedule, t);
        let next = schedule.push(a);
        lemma_schedule_bound(lines, contexts, init, lengths, next);
        let done = lemma_complete_coherent_prefix(lines, contexts, init, lengths, next);
        assert(done.take(schedule.len() as int) =~= schedule) by {
            assert forall|i: int| 0 <= i < schedule.len() implies done[i]
                == #[trigger] schedule[i] by {
                assert(done.take(next.len() as int)[i] == next[i]);
            }
        }
        done
    }
}

pub proof fn lemma_complete_coherent_schedule(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    lengths: Seq<nat>,
) -> (done: Seq<Service>)
    requires
        contexts.len() > 0,
        spec_isolated_returns(lines, contexts, init, lengths),
    ensures
        spec_coherent_schedule(lines, contexts, init, done),
        spec_all_returned(lines, contexts, done),
{
    lemma_complete_coherent_prefix(lines, contexts, init, lengths, Seq::empty())
}

/// Observations may stutter, but if some coherent extension exists, a later
/// observation must contain more services. No particular thread is promised.
pub proof fn lemma_eventual_coherent_termination(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    lengths: Seq<nat>,
    history: spec_fn(nat) -> Seq<Service>,
    now: nat,
) -> (k: nat)
    requires
        spec_isolated_returns(lines, contexts, init, lengths),
        forall|i: nat| spec_coherent_schedule(lines, contexts, init, #[trigger] history(i)),
        forall|i: nat, j: nat|
            i < j ==> (#[trigger] history(i)).len() <= (#[trigger] history(j)).len(),
        forall|i: nat, a: Service|
            spec_coherent_schedule(lines, contexts, init, #[trigger] history(i).push(a)) ==> exists|
                j: nat,
            |
                j > i && (#[trigger] history(j)).len() > history(i).len(),
    ensures
        k >= now,
        forall|j: nat| j >= k ==> spec_all_returned(lines, contexts, #[trigger] history(j)),
{
    hide(spec_step);
    assert forall|i: nat| spec_fault_free(lines, contexts, #[trigger] history(i)) by {
        lemma_coherent_replay(lines, contexts, init, lengths, history(i));
    }
    // A raw extension identifies an unfinished thread. The coherent witness
    // for that thread need not use the same memory as the raw extension.
    assert forall|i: nat, a: Service|
        spec_raw_schedule(lines, contexts, init, #[trigger] history(i).push(a)) implies exists|
        j: nat,
    |
        j > i && (#[trigger] history(j)).len() > history(i).len() by {
        let schedule = history(i);
        let t = a.thread;
        assert(schedule.push(a)[schedule.len() as int].thread == t);
        lemma_projection_push(schedule, a, t);
        lemma_thread_bound(lines, contexts, init, lengths, schedule, t);
        lemma_thread_bound(lines, contexts, init, lengths, schedule.push(a), t);
        lemma_extend_coherent_schedule(lines, contexts, init, lengths, schedule, t);
    }
    lemma_eventual_termination(lines, contexts, init, lengths, history, now)
}

/// The first thread refreshes an unrelated byte before loading. The second
/// can still be admitted, and completion cannot rewrite the first view.
proof fn example_delayed_load(left: ThreadContext, right: ThreadContext) {
    hide(spec_step);
    reveal_with_fuel(spec_projection, 2);
    reveal_with_fuel(spec_first_uninit_byte, 5);
    reveal_with_fuel(spec_trace_ends, 2);
    reveal_with_fuel(spec_trace_state_after, 2);
    let contexts = seq![left, right];
    let lengths = seq![1nat, 1nat];
    let lines = seq![
        FlatPtxLine::Inst {
            inst: KernelInst::LdGlobalF32 { addr_rd: Reg64 { id: 0 }, dst_f: RegF32 { id: 0 } },
        },
        FlatPtxLine::Ret,
    ];
    let mem = spec_store_u32_le(Map::empty(), 4, 0);
    let init = spec_set_rd(spec_initial_state_for_counts(0, 0, 0, 1, 1, mem), 0, 4);
    assert(spec_isolated_returns(lines, contexts, init, lengths)) by {
        reveal(spec_step);
    }
    let view = ThreadState { mem: mem.insert(8, 42), ..init };
    let first = seq![Service { thread: 0, state: view }];
    assert(!init.mem.dom().contains(8) && view.mem.dom().contains(8));
    assert forall|a: int| 4 <= a < 8 implies #[trigger] trace_byte_effect(
        mem,
        view.mem,
        Seq::empty(),
        a,
    ) by {}
    assert(spec_visible_at(lines, left, init, seq![view], 0));
    assert(spec_projection(first, 0) =~= seq![view]);
    assert(spec_projection(first, 1).len() == 0);
    assert(spec_local_visibility(lines, left, init, seq![view]));
    assert(spec_raw_schedule(lines, contexts, init, first));
    assert(spec_coherent_schedule(lines, contexts, init, first));
    assert(!spec_all_returned(lines, contexts, first));
    let a = lemma_extend_coherent_schedule(lines, contexts, init, lengths, first, 1);
    let done = lemma_complete_coherent_prefix(lines, contexts, init, lengths, first.push(a));
    assert(done.take(2)[0].state == view);
    assert(done.take(2)[1] == a);
    assert(done[0].state == view && done[1].thread == 1);
}

/// Removing a requested byte is raw but not coherent. With that byte
/// initially absent instead, the same fault is coherent.
proof fn example_missing_byte(left: ThreadContext) {
    hide(spec_step);
    reveal_with_fuel(spec_projection, 2);
    reveal_with_fuel(spec_first_uninit_byte, 5);
    let contexts = seq![left];
    let lines = seq![
        FlatPtxLine::Inst {
            inst: KernelInst::LdGlobalF32 { addr_rd: Reg64 { id: 0 }, dst_f: RegF32 { id: 0 } },
        },
        FlatPtxLine::Ret,
    ];
    let mem = spec_store_u32_le(Map::empty(), 4, 0);
    let init = spec_set_rd(spec_initial_state_for_counts(0, 0, 0, 1, 1, mem), 0, 4);
    let missing = ThreadState { mem: mem.remove(7), ..init };
    let bad = seq![Service { thread: 0, state: missing }];
    assert(spec_projection(bad, 0) =~= seq![missing]);
    assert(spec_raw_schedule(lines, contexts, init, bad));
    assert(spec_step(lines, left, missing) is Faulted) by {
        reveal(spec_step);
    }
    let events = spec_local_events_before(lines, left, seq![missing], 0);
    assert(spec_attempted_load(lines, missing) == Some((4, 4)));
    assert(!trace_byte_effect(init.mem, missing.mem, events, 7));
    assert(!spec_visible_at(lines, left, init, seq![missing], 0));
    assert(!spec_local_visibility(lines, left, init, seq![missing]));
    assert(!spec_coherent_schedule(lines, contexts, init, bad));
    assert(spec_visible_at(lines, left, missing, seq![missing], 0));
    assert(spec_local_visibility(lines, left, missing, seq![missing]));
    assert(spec_coherent_schedule(lines, contexts, missing, bad));
}

} // verus!
