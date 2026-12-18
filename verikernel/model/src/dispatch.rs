//! Progress measured in serviced attempts, including faults and returns, not elapsed time.
//! Views are arbitrary. A visibility model must separately justify legal extensions.
use crate::footprint::*;
use crate::ir::*;
use crate::operational::*;
use vstd::prelude::*;

pub mod adaptive;
pub mod history;

verus! {

pub ghost struct Service {
    pub thread: nat,
    pub state: ThreadState,
}

/// Ordered pre-step views, with no entry for a delay or an unadmitted thread.
pub open spec fn spec_projection(schedule: Seq<Service>, t: nat) -> Seq<ThreadState>
    decreases schedule.len(),
{
    if schedule.len() == 0 {
        Seq::empty()
    } else {
        let earlier = spec_projection(schedule.drop_last(), t);
        if schedule.last().thread == t {
            earlier.push(schedule.last().state)
        } else {
            earlier
        }
    }
}

pub proof fn lemma_projection_push(schedule: Seq<Service>, a: Service, t: nat)
    ensures
        spec_projection(schedule.push(a), t) == if a.thread == t {
            spec_projection(schedule, t).push(a.state)
        } else {
            spec_projection(schedule, t)
        },
{
    assert(schedule.push(a).drop_last() =~= schedule);
}

pub open spec fn spec_raw_schedule(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    schedule: Seq<Service>,
) -> bool {
    &&& contexts.len() > 0
    &&& forall|i: int| 0 <= i < schedule.len() ==> (#[trigger] schedule[i]).thread < contexts.len()
    &&& forall|t: nat|
        t < contexts.len() ==> {
            let states = #[trigger] spec_projection(schedule, t);
            states.len() > 0 ==> spec_candidate_prefix(lines, contexts[t as int], init, states)
        }
}

/// The ordinal of a service is the number of its thread's earlier attempts.
pub proof fn lemma_service_position(schedule: Seq<Service>, i: int)
    requires
        0 <= i < schedule.len(),
    ensures
        ({
            let t = schedule[i].thread;
            let states = spec_projection(schedule, t);
            let k = spec_projection(schedule.take(i), t).len();
            &&& k < states.len()
            &&& states[k as int] == schedule[i].state
            &&& forall|j: int|
                i < j < schedule.len() && (#[trigger] schedule[j]).thread == t ==> k + 1
                    < states.len()
        }),
    decreases schedule.len(),
{
    let earlier = schedule.drop_last();
    if i < earlier.len() {
        lemma_service_position(earlier, i);
        assert(earlier.take(i) =~= schedule.take(i));
        let t = schedule[i].thread;
        let k = spec_projection(schedule.take(i), t).len();
        assert forall|j: int|
            i < j < schedule.len() && (#[trigger] schedule[j]).thread == t implies k + 1
            < spec_projection(schedule, t).len() by {
            if j < earlier.len() {
                assert(earlier[j].thread == t);
            }
        }
    } else {
        assert(earlier =~= schedule.take(i));
    }
}

/// Neither a return nor a fault can be followed by another service of that thread.
pub proof fn lemma_no_service_after_stop(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    schedule: Seq<Service>,
    i: int,
)
    requires
        spec_raw_schedule(lines, contexts, init, schedule),
        0 <= i < schedule.len(),
        !spec_is_next(lines, contexts[schedule[i].thread as int], schedule[i].state),
    ensures
        forall|j: int|
            i < j < schedule.len() ==> (#[trigger] schedule[j]).thread != schedule[i].thread,
{
    hide(spec_step);
    lemma_service_position(schedule, i);
    let t = schedule[i].thread;
    let k = spec_projection(schedule.take(i), t).len();
    assert(spec_projection(schedule, t)[k as int] == schedule[i].state);
}

/// Only the isolated runs must return. The reference lengths count Next steps, not Ret.
pub open spec fn spec_isolated_returns(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    lengths: Seq<nat>,
) -> bool {
    &&& lengths.len() == contexts.len()
    &&& forall|t: nat|
        t < contexts.len() ==> {
            let ctx = contexts[t as int];
            let n = #[trigger] lengths[t as int];
            spec_trace_ends(
                lines,
                ctx,
                init,
                n,
                StepOutcome::Terminated(spec_trace_state_after(lines, ctx, init, n)),
            )
        }
}

pub open spec fn spec_returned(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    states: Seq<ThreadState>,
) -> bool {
    states.len() > 0 && spec_is_terminated(lines, ctx, states.last())
}

pub proof fn lemma_thread_bound(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    lengths: Seq<nat>,
    schedule: Seq<Service>,
    t: nat,
)
    requires
        spec_isolated_returns(lines, contexts, init, lengths),
        spec_raw_schedule(lines, contexts, init, schedule),
        t < contexts.len(),
    ensures
        ({
            let states = spec_projection(schedule, t);
            &&& states.len() <= lengths[t as int] + 1
            &&& spec_returned(lines, contexts[t as int], states) == (states.len()
                == lengths[t as int] + 1)
        }),
{
    hide(spec_step);
    let states = spec_projection(schedule, t);
    if states.len() > 0 {
        let ctx = contexts[t as int];
        lemma_access_prefix(
            lines,
            ctx,
            init,
            lengths[t as int],
            ctx.scalar_choices,
            states,
            (states.len() - 1) as nat,
        );
    }
}

/// Sum over the first `threads` projections, including empty ones.
pub open spec fn spec_service_count(schedule: Seq<Service>, threads: nat) -> nat
    decreases threads,
{
    if threads == 0 {
        0
    } else {
        let t = (threads - 1) as nat;
        spec_service_count(schedule, t) + spec_projection(schedule, t).len()
    }
}

pub open spec fn spec_service_bound(lengths: Seq<nat>) -> nat
    decreases lengths.len(),
{
    if lengths.len() == 0 {
        0
    } else {
        spec_service_bound(lengths.drop_last()) + lengths.last() + 1
    }
}

proof fn lemma_count_push(schedule: Seq<Service>, a: Service, threads: nat)
    ensures
        spec_service_count(schedule.push(a), threads) == spec_service_count(schedule, threads) + (
        if a.thread < threads {
            1nat
        } else {
            0nat
        }),
    decreases threads,
{
    if threads > 0 {
        let t = (threads - 1) as nat;
        lemma_count_push(schedule, a, t);
        lemma_projection_push(schedule, a, t);
    }
}

proof fn lemma_exact_count(schedule: Seq<Service>, threads: nat)
    requires
        forall|i: int| 0 <= i < schedule.len() ==> (#[trigger] schedule[i]).thread < threads,
    ensures
        spec_service_count(schedule, threads) == schedule.len(),
    decreases schedule.len(), threads,
{
    if schedule.len() > 0 {
        let earlier = schedule.drop_last();
        assert(earlier.push(schedule.last()) =~= schedule);
        lemma_exact_count(earlier, threads);
        lemma_count_push(earlier, schedule.last(), threads);
    } else if threads > 0 {
        lemma_exact_count(schedule, (threads - 1) as nat);
    }
}

proof fn lemma_sum_bounds(schedule: Seq<Service>, lengths: Seq<nat>)
    requires
        forall|t: nat|
            t < lengths.len() ==> (#[trigger] spec_projection(schedule, t)).len()
                <= lengths[t as int] + 1,
    ensures
        spec_service_count(schedule, lengths.len()) <= spec_service_bound(lengths),
    decreases lengths.len(),
{
    if lengths.len() > 0 {
        lemma_sum_bounds(schedule, lengths.drop_last());
        let t = (lengths.len() - 1) as nat;
        assert(spec_projection(schedule, t).len() <= lengths[t as int] + 1);
    }
}

pub proof fn lemma_schedule_bound(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    lengths: Seq<nat>,
    schedule: Seq<Service>,
)
    requires
        spec_isolated_returns(lines, contexts, init, lengths),
        spec_raw_schedule(lines, contexts, init, schedule),
    ensures
        schedule.len() == spec_service_count(schedule, contexts.len()),
        schedule.len() <= spec_service_bound(lengths),
{
    lemma_exact_count(schedule, contexts.len());
    assert forall|t: nat| t < lengths.len() implies (#[trigger] spec_projection(schedule, t)).len()
        <= lengths[t as int] + 1 by {
        lemma_thread_bound(lines, contexts, init, lengths, schedule, t);
    }
    lemma_sum_bounds(schedule, lengths);
}

/// No fairness premise: the prefix one service beyond the bound cannot be raw.
pub proof fn lemma_no_infinite_schedule(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    lengths: Seq<nat>,
    stream: spec_fn(nat) -> Service,
)
    requires
        spec_isolated_returns(lines, contexts, init, lengths),
    ensures
        !spec_raw_schedule(
            lines,
            contexts,
            init,
            Seq::new(spec_service_bound(lengths) + 1, |i: int| stream(i as nat)),
        ),
{
    let prefix = Seq::new(spec_service_bound(lengths) + 1, |i: int| stream(i as nat));
    if spec_raw_schedule(lines, contexts, init, prefix) {
        lemma_schedule_bound(lines, contexts, init, lengths, prefix);
    }
}

/// A raw projection already requires every earlier attempt to be Next.
pub open spec fn spec_fault_free(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    schedule: Seq<Service>,
) -> bool {
    forall|t: nat|
        t < contexts.len() ==> {
            let states = #[trigger] spec_projection(schedule, t);
            states.len() > 0 ==> !(spec_step(lines, contexts[t as int], states.last()) is Faulted)
        }
}

pub open spec fn spec_all_returned(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    schedule: Seq<Service>,
) -> bool {
    forall|t: nat|
        t < contexts.len() ==> spec_returned(
            lines,
            contexts[t as int],
            #[trigger] spec_projection(schedule, t),
        )
}

/// Refresh only memory, either at admission or after the last Next.
pub open spec fn spec_service_view(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    states: Seq<ThreadState>,
    mem: Map<int, int>,
) -> ThreadState {
    let s = if states.len() == 0 {
        init
    } else {
        spec_next_state(lines, ctx, states.last())
    };
    ThreadState { mem, ..s }
}

/// The new attempt itself may fault. No condition is imposed on other threads' tails.
pub proof fn lemma_extend_schedule(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    schedule: Seq<Service>,
    t: nat,
    mem: Map<int, int>,
)
    requires
        spec_raw_schedule(lines, contexts, init, schedule),
        t < contexts.len(),
        spec_projection(schedule, t).len() > 0 ==> spec_is_next(
            lines,
            contexts[t as int],
            spec_projection(schedule, t).last(),
        ),
    ensures
        ({
            let state = spec_service_view(
                lines,
                contexts[t as int],
                init,
                spec_projection(schedule, t),
                mem,
            );
            spec_raw_schedule(lines, contexts, init, schedule.push(Service { thread: t, state }))
        }),
{
    hide(spec_step);
    let states = spec_projection(schedule, t);
    let ctx = contexts[t as int];
    let state = spec_service_view(lines, ctx, init, states, mem);
    let a = Service { thread: t, state };
    let next = states.push(state);
    assert forall|i: nat| i + 1 < next.len() implies {
        let s = #[trigger] next[i as int];
        &&& spec_is_next(lines, ctx, s)
        &&& spec_same_private(next[(i + 1) as int], spec_next_state(lines, ctx, s))
    } by {
        assert(states[i as int] == next[i as int]);
    }
    assert(spec_candidate_prefix(lines, ctx, init, next));
    assert forall|u: nat| u < contexts.len() implies {
        let views = #[trigger] spec_projection(schedule.push(a), u);
        views.len() > 0 ==> spec_candidate_prefix(lines, contexts[u as int], init, views)
    } by {
        lemma_projection_push(schedule, a, u);
    }
}

/// Maximal means no one-attempt raw extension, not a timeout or a visibility restriction.
pub proof fn lemma_maximal_termination(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    schedule: Seq<Service>,
)
    requires
        spec_raw_schedule(lines, contexts, init, schedule),
        spec_fault_free(lines, contexts, schedule),
        forall|a: Service| !spec_raw_schedule(lines, contexts, init, #[trigger] schedule.push(a)),
    ensures
        spec_all_returned(lines, contexts, schedule),
{
    hide(spec_step);
    assert forall|t: nat| t < contexts.len() implies spec_returned(
        lines,
        contexts[t as int],
        #[trigger] spec_projection(schedule, t),
    ) by {
        if !spec_returned(lines, contexts[t as int], spec_projection(schedule, t)) {
            lemma_extend_schedule(lines, contexts, init, schedule, t, init.mem);
        }
    }
}

/// Conditional only: observations can repeat for arbitrarily long, but every
/// extendible history must eventually gain a service (not necessarily of any particular thread).
pub proof fn lemma_eventual_termination(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    lengths: Seq<nat>,
    history: spec_fn(nat) -> Seq<Service>,
    now: nat,
) -> (k: nat)
    requires
        spec_isolated_returns(lines, contexts, init, lengths),
        forall|i: nat|
            spec_raw_schedule(lines, contexts, init, #[trigger] history(i)) && spec_fault_free(
                lines,
                contexts,
                history(i),
            ),
        forall|i: nat, j: nat|
            i < j ==> (#[trigger] history(i)).len() <= (#[trigger] history(j)).len(),
        forall|i: nat, a: Service|
            spec_raw_schedule(lines, contexts, init, #[trigger] history(i).push(a)) ==> exists|
                j: nat,
            |
                j > i && (#[trigger] history(j)).len() > history(i).len(),
    ensures
        k >= now,
        forall|j: nat| j >= k ==> spec_all_returned(lines, contexts, #[trigger] history(j)),
    decreases spec_service_bound(lengths) - history(now).len(),
{
    hide(spec_raw_schedule);
    hide(spec_fault_free);
    hide(spec_all_returned);
    hide(spec_isolated_returns);
    if exists|j: nat| j > now && (#[trigger] history(j)).len() > history(now).len() {
        let later = choose|j: nat| j > now && (#[trigger] history(j)).len() > history(now).len();
        lemma_schedule_bound(lines, contexts, init, lengths, history(later));
        lemma_eventual_termination(lines, contexts, init, lengths, history, later)
    } else {
        assert forall|j: nat| j >= now implies spec_all_returned(
            lines,
            contexts,
            #[trigger] history(j),
        ) by {
            lemma_maximal_termination(lines, contexts, init, history(j));
        }
        now
    }
}

/// Both orders attain the bound. Repeating the first Ret instead of admitting
/// the postponed thread is invalid even though the total length is unchanged.
proof fn example_postponed_admission(left: ThreadContext, right: ThreadContext, reverse: bool) {
    reveal_with_fuel(spec_service_bound, 3);
    reveal_with_fuel(spec_projection, 3);
    let contexts = seq![left, right];
    let lengths = seq![0nat, 0nat];
    let lines = seq![FlatPtxLine::Ret];
    let init = spec_initial_state_for_counts(0, 0, 0, 0, 0, Map::empty());
    let empty = Seq::<Service>::empty();
    assert(spec_isolated_returns(lines, contexts, init, lengths));
    assert(spec_raw_schedule(lines, contexts, init, empty));
    assert(spec_fault_free(lines, contexts, empty));
    assert(!spec_returned(lines, left, spec_projection(empty, 0)));
    assert(!spec_all_returned(lines, contexts, empty));
    lemma_schedule_bound(lines, contexts, init, lengths, empty);

    let t = if reverse {
        1nat
    } else {
        0nat
    };
    let u = (1 - t) as nat;
    let a = Service { thread: t, state: init };
    let one = empty.push(a);
    lemma_extend_schedule(lines, contexts, init, empty, t, init.mem);
    assert(spec_raw_schedule(lines, contexts, init, one));
    assert(spec_projection(one, u).len() == 0);
    assert(spec_returned(lines, contexts[t as int], spec_projection(one, t)));
    assert(!spec_raw_schedule(lines, contexts, init, one.push(a))) by {
        if spec_raw_schedule(lines, contexts, init, one.push(a)) {
            lemma_no_service_after_stop(lines, contexts, init, one.push(a), 0);
            assert(one.push(a)[1].thread == t);
        }
    }
    let both = one.push(Service { thread: u, state: init });
    lemma_extend_schedule(lines, contexts, init, one, u, init.mem);
    assert(spec_raw_schedule(lines, contexts, init, both));
    assert(spec_fault_free(lines, contexts, both));
    assert(both.len() == spec_service_bound(lengths));
    assert forall|b: Service|
        !spec_raw_schedule(lines, contexts, init, #[trigger] both.push(b)) by {
        if spec_raw_schedule(lines, contexts, init, both.push(b)) {
            lemma_schedule_bound(lines, contexts, init, lengths, both.push(b));
        }
    }
    lemma_maximal_termination(lines, contexts, init, both);
    assert(spec_all_returned(lines, contexts, both));
}

/// A maximal raw schedule need not return: a refreshed load can fault before Ret.
proof fn example_missing_byte(base: ThreadContext) {
    reveal_with_fuel(spec_first_uninit_byte, 5);
    reveal_with_fuel(spec_trace_state_after, 3);
    reveal_with_fuel(spec_trace_ends, 3);
    reveal_with_fuel(spec_projection, 3);
    let ctx = ThreadContext { params_u64: Map::empty().insert(0, 4), ..base };
    let contexts = seq![ctx];
    let lengths = seq![2nat];
    let rd = Reg64 { id: 0 };
    let lines = seq![
        FlatPtxLine::Inst { inst: KernelInst::LoadParamU64 { dst_rd: rd, param_id: 0 } },
        FlatPtxLine::Inst {
            inst: KernelInst::LdGlobalF32 { addr_rd: rd, dst_f: RegF32 { id: 0 } },
        },
        FlatPtxLine::Ret,
    ];
    let mem = spec_store_u32_le(Map::empty(), 4, 0);
    let init = spec_initial_state_for_counts(0, 0, 0, 1, 1, mem);
    let load = spec_next_state(lines, ctx, init);
    assert(load.pc == 1 && load.rd[0] == Some(4));
    let end = spec_next_state(lines, ctx, load);
    assert(end.pc == 2);
    assert(spec_trace_ends(lines, ctx, init, 2, StepOutcome::Terminated(end)));
    assert(spec_isolated_returns(lines, contexts, init, lengths));
    let first = seq![Service { thread: 0, state: init }];
    let state = ThreadState { mem: mem.remove(7), ..load };
    let stopped = first.push(Service { thread: 0, state });
    lemma_extend_schedule(lines, contexts, init, first, 0, state.mem);
    assert(spec_raw_schedule(lines, contexts, init, stopped));
    assert(spec_step(lines, ctx, state) == StepOutcome::Faulted(
        state,
        StepFault::UninitializedRead { addr: 7 },
    ));
    assert(spec_projection(stopped, 0).last() == state);
    assert(!spec_fault_free(lines, contexts, stopped));
    lemma_thread_bound(lines, contexts, init, lengths, stopped, 0);
    assert(!spec_all_returned(lines, contexts, stopped));
    assert forall|a: Service|
        !spec_raw_schedule(lines, contexts, init, #[trigger] stopped.push(a)) by {
        if spec_raw_schedule(lines, contexts, init, stopped.push(a)) {
            lemma_no_service_after_stop(lines, contexts, init, stopped.push(a), 1);
            assert(stopped.push(a)[2].thread == 0);
        }
    }
}

} // verus!
