//! Single-thread replay for ordinary memory with no foreign writes at loaded locations.
//! Visibility is a conditional contract, not a PTX guarantee or a conflict check. A
//! composition must exclude conflicts independently, before relying on this contract.
use crate::effects::*;
use crate::footprint::*;
use crate::ir::*;
use crate::operational::*;
use vstd::prelude::*;

mod controls;

verus! {

/// Actual committed events in local step order, excluding attempt `k`.
pub open spec fn spec_local_events_before(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    states: Seq<ThreadState>,
    k: nat,
) -> Seq<MemoryEvent>
    recommends
        k <= states.len(),
    decreases k,
{
    if k == 0 {
        Seq::empty()
    } else {
        let i = (k - 1) as nat;
        let prior = spec_local_events_before(lines, ctx, states, i);
        match spec_step_mem_event(lines, ctx, states[i as int], i) {
            Some(e) => prior.push(e),
            None => prior,
        }
    }
}

/// Fetch and address evaluation only. Neither byte presence nor commit is tested.
pub open spec fn spec_attempted_load(lines: Seq<FlatPtxLine>, s: ThreadState) -> Option<
    (int, nat),
> {
    if s.pc < lines.len() {
        match spec_fetched_access(lines[s.pc as int]) {
            Some((rd, false, width)) => match spec_current_rd(s, rd) {
                Ok(addr) => Some((addr, width)),
                Err(_) => None,
            },
            _ => None,
        }
    } else {
        None
    }
}

pub open spec fn spec_visible_at(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    states: Seq<ThreadState>,
    k: nat,
) -> bool
    recommends
        k < states.len(),
{
    let s = states[k as int];
    let events = spec_local_events_before(lines, ctx, states, k);
    spec_attempted_load(lines, s) matches Some((addr, width)) ==> forall|a: int|
        addr <= a < addr + width ==> #[trigger] trace_byte_effect(init.mem, s.mem, events, a)
}

/// Each requested byte reflects the latest earlier own store or its initial
/// value (including absence). Other view bytes are unconstrained.
pub open spec fn spec_local_visibility(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    states: Seq<ThreadState>,
) -> bool {
    forall|k: nat| k < states.len() ==> #[trigger] spec_visible_at(lines, ctx, init, states, k)
}

pub proof fn lemma_trace_byte_functional(
    before: Map<int, int>,
    x: Map<int, int>,
    y: Map<int, int>,
    events: Seq<MemoryEvent>,
    a: int,
)
    requires
        trace_byte_effect(before, x, events, a),
        trace_byte_effect(before, y, events, a),
    ensures
        byte_unchanged(x, y, a),
{
    if !(forall|i: int| 0 <= i < events.len() ==> !writes_byte(#[trigger] events[i], a)) {
        let i = choose|i: int|
            {
                &&& 0 <= i < events.len()
                &&& writes_byte(#[trigger] events[i], a)
                &&& x[a] == events[i].bytes[a - events[i].addr]
                &&& forall|j: int| i < j < events.len() ==> !writes_byte(#[trigger] events[j], a)
            };
        let j = choose|i: int|
            {
                &&& 0 <= i < events.len()
                &&& writes_byte(#[trigger] events[i], a)
                &&& y[a] == events[i].bytes[a - events[i].addr]
                &&& forall|j: int| i < j < events.len() ==> !writes_byte(#[trigger] events[j], a)
            };
        assert(i == j);
    }
}

/// Relate the head-recursive isolated collector to appending one local attempt.
proof fn lemma_extend_trace(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    base: nat,
    k: nat,
)
    ensures
        ({
            let s = spec_trace_state_after(lines, ctx, init, k);
            let events = spec_collect_trace_events_from(lines, ctx, init, base, k);
            &&& spec_trace_state_after(lines, ctx, init, k + 1) == spec_next_state(lines, ctx, s)
            &&& spec_collect_trace_events_from(lines, ctx, init, base, k + 1)
                == match spec_step_mem_event(lines, ctx, s, base + k) {
                Some(e) => events.push(e),
                None => events,
            }
        }),
    decreases k,
{
    hide(spec_step);
    if let StepOutcome::Next(t) = spec_step(lines, ctx, init) {
        if k == 0 {
            assert(spec_trace_state_after(lines, ctx, t, 0) == t);
            assert(spec_collect_trace_events_from(lines, ctx, t, base + 1, 0) == Seq::<
                MemoryEvent,
            >::empty());
        } else {
            lemma_extend_trace(lines, ctx, t, base + 1, (k - 1) as nat);
            if let Some(first) = spec_step_mem_event(lines, ctx, init, base) {
                let rest = spec_collect_trace_events_from(lines, ctx, t, base + 1, (k - 1) as nat);
                let s = spec_trace_state_after(lines, ctx, init, k);
                if let Some(last) = spec_step_mem_event(lines, ctx, s, base + k) {
                    assert(seq![first] + rest.push(last) =~= (seq![first] + rest).push(last));
                }
            }
        }
    }
}

pub open spec fn spec_same_load_bytes(
    view: ThreadState,
    reference: ThreadState,
    addr: int,
    width: nat,
) -> bool {
    &&& width == 2 || width == 4
    &&& spec_bytes_initialized(view.mem, addr, width)
    &&& spec_bytes_initialized(reference.mem, addr, width)
    &&& spec_access_bytes(view.mem, addr, width) == spec_access_bytes(reference.mem, addr, width)
    &&& forall|a: int|
        addr <= a < addr + width ==> #[trigger] byte_unchanged(reference.mem, view.mem, a)
}

proof fn lemma_visible_load(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    states: Seq<ThreadState>,
    k: nat,
    e: MemoryEvent,
)
    requires
        k < states.len(),
        spec_visible_at(lines, ctx, init, states, k),
        spec_local_events_before(lines, ctx, states, k) == spec_collect_trace_events(
            lines,
            ctx,
            init,
            k,
        ),
        spec_matches_attempt(lines, states[k as int], k, e),
        spec_step_mem_event(lines, ctx, spec_trace_state_after(lines, ctx, init, k), k) == Some(e),
        !e.is_write,
    ensures
        spec_same_load_bytes(
            states[k as int],
            spec_trace_state_after(lines, ctx, init, k),
            e.addr,
            e.width,
        ),
        spec_access_bytes(states[k as int].mem, e.addr, e.width) == e.bytes,
{
    hide(spec_step);
    reveal_with_fuel(spec_bytes_initialized, 5);
    let view = states[k as int];
    let reference = spec_trace_state_after(lines, ctx, init, k);
    let events = spec_collect_trace_events(lines, ctx, init, k);
    lemma_step_mem_event_fields(lines, ctx, reference, k, e);
    assert(spec_attempted_load(lines, view) == Some((e.addr, e.width)));
    assert forall|a: int| e.addr <= a < e.addr + e.width implies #[trigger] byte_unchanged(
        reference.mem,
        view.mem,
        a,
    ) by {
        lemma_trace_byte(lines, ctx, init, 0, k, a);
        lemma_trace_byte_functional(init.mem, reference.mem, view.mem, events, a);
    }
    assert(byte_unchanged(reference.mem, view.mem, e.addr));
    assert(byte_unchanged(reference.mem, view.mem, e.addr + 1));
    if e.width == 4 {
        assert(byte_unchanged(reference.mem, view.mem, e.addr + 2));
        assert(byte_unchanged(reference.mem, view.mem, e.addr + 3));
    }
}

proof fn lemma_ret_iff(lines: Seq<FlatPtxLine>, ctx: ThreadContext, s: ThreadState)
    requires
        s.pc < lines.len(),
    ensures
        (lines[s.pc as int] is Ret) == spec_is_terminated(lines, ctx, s),
{
    hide(spec_exec_inst);
}

/// The same context fixes the same scalar choices. The candidate need not
/// complete the trace or even commit its last attempt in the premises.
pub proof fn lemma_visible_replay(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    n: nat,
    states: Seq<ThreadState>,
    k: nat,
)
    requires
        spec_trace_ends(
            lines,
            ctx,
            init,
            n,
            StepOutcome::Terminated(spec_trace_state_after(lines, ctx, init, n)),
        ),
        spec_candidate_prefix(lines, ctx, init, states),
        spec_local_visibility(lines, ctx, init, states),
        k < states.len(),
    ensures
        k <= n,
        spec_local_events_before(lines, ctx, states, k) == spec_collect_trace_events(
            lines,
            ctx,
            init,
            k,
        ),
        spec_local_events_before(lines, ctx, states, k + 1) == spec_collect_trace_events(
            lines,
            ctx,
            init,
            k + 1,
        ),
        ({
            let s = states[k as int];
            let reference = spec_trace_state_after(lines, ctx, init, k);
            &&& spec_same_private(s, reference)
            &&& s.pc < lines.len()
            &&& (lines[s.pc as int] is Ret) == (k == n)
            &&& spec_step_mem_event(lines, ctx, s, k) == spec_step_mem_event(
                lines,
                ctx,
                reference,
                k,
            )
            &&& spec_attempted_load(lines, s) matches Some((addr, width)) ==> spec_same_load_bytes(
                s,
                reference,
                addr,
                width,
            )
            &&& spec_is_next(lines, ctx, s) == (k < n)
            &&& k < n ==> spec_same_private(
                spec_next_state(lines, ctx, s),
                spec_trace_state_after(lines, ctx, init, k + 1),
            )
            &&& spec_is_terminated(lines, ctx, s) == (k == n)
            &&& !(spec_step(lines, ctx, s) is Faulted)
        }),
    decreases k,
{
    hide(spec_step);
    let s = states[k as int];
    let reference = spec_trace_state_after(lines, ctx, init, k);
    if k > 0 {
        let i = (k - 1) as nat;
        lemma_visible_replay(lines, ctx, init, n, states, i);
        assert(spec_is_next(lines, ctx, states[i as int]));
    }
    assert(spec_same_private(s, reference));
    assert(spec_local_events_before(lines, ctx, states, k) == spec_collect_trace_events(
        lines,
        ctx,
        init,
        k,
    ));
    lemma_access_prefix(lines, ctx, init, n, ctx.scalar_choices, states, k);
    lemma_ret_iff(lines, ctx, s);
    if let Some(e) = spec_step_mem_event(lines, ctx, reference, k) {
        if !e.is_write {
            lemma_visible_load(lines, ctx, init, states, k, e);
        }
    }
    if k < n {
        lemma_replay_step(lines, ctx, reference, s, k);
    }
    lemma_extend_trace(lines, ctx, init, 0, k);
}

proof fn lemma_take_events(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    states: Seq<ThreadState>,
    len: nat,
    k: nat,
)
    requires
        k <= len <= states.len(),
    ensures
        spec_local_events_before(lines, ctx, states.take(len as int), k)
            == spec_local_events_before(lines, ctx, states, k),
    decreases k,
{
    hide(spec_step_mem_event);
    if k > 0 {
        lemma_take_events(lines, ctx, states, len, (k - 1) as nat);
        assert(states.take(len as int)[k - 1] == states[k - 1]);
    }
}

/// Truncation leaves the new last attempt open and its visibility unchanged.
pub proof fn lemma_visible_prefix(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    states: Seq<ThreadState>,
    len: nat,
)
    requires
        spec_candidate_prefix(lines, ctx, init, states),
        spec_local_visibility(lines, ctx, init, states),
        0 < len <= states.len(),
    ensures
        spec_candidate_prefix(lines, ctx, init, states.take(len as int)),
        spec_local_visibility(lines, ctx, init, states.take(len as int)),
{
    hide(spec_step);
    let prefix = states.take(len as int);
    assert forall|k: nat| k < prefix.len() implies #[trigger] spec_visible_at(
        lines,
        ctx,
        init,
        prefix,
        k,
    ) by {
        lemma_take_events(lines, ctx, states, len, k);
        assert(spec_visible_at(lines, ctx, init, states, k));
    }
}

/// Isolated pre-attempt views up to and including local step `last`.
pub open spec fn spec_isolated_views(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    last: nat,
) -> Seq<ThreadState> {
    Seq::new(last + 1, |i: int| spec_trace_state_after(lines, ctx, init, i as nat))
}

proof fn lemma_isolated_events(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    last: nat,
    k: nat,
)
    requires
        k <= last,
    ensures
        spec_local_events_before(lines, ctx, spec_isolated_views(lines, ctx, init, last), k)
            == spec_collect_trace_events(lines, ctx, init, k),
    decreases k,
{
    hide(spec_step_mem_event);
    if k > 0 {
        let i = (k - 1) as nat;
        lemma_isolated_events(lines, ctx, init, last, i);
        lemma_extend_trace(lines, ctx, init, 0, i);
        assert(spec_isolated_views(lines, ctx, init, last)[i as int] == spec_trace_state_after(
            lines,
            ctx,
            init,
            i,
        ));
    }
}

/// Every isolated finite run admits these views through its final attempt,
/// even when the final attempt faults.
pub proof fn lemma_isolated_visibility(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    n: nat,
    outcome: StepOutcome,
    last: nat,
)
    requires
        spec_trace_ends(lines, ctx, init, n, outcome),
        last <= n,
    ensures
        ({
            let states = spec_isolated_views(lines, ctx, init, last);
            &&& states.len() == last + 1
            &&& spec_candidate_prefix(lines, ctx, init, states)
            &&& spec_local_visibility(lines, ctx, init, states)
        }),
{
    hide(spec_step);
    let states = spec_isolated_views(lines, ctx, init, last);
    crate::ideal::lemma_trace_successful_prefix(lines, ctx, init, n, outcome);
    assert forall|i: nat| i + 1 < states.len() implies {
        let s = #[trigger] states[i as int];
        &&& spec_is_next(lines, ctx, s)
        &&& spec_same_private(states[(i + 1) as int], spec_next_state(lines, ctx, s))
    } by {
        lemma_extend_trace(lines, ctx, init, 0, i);
    }
    assert forall|k: nat| k < states.len() implies #[trigger] spec_visible_at(
        lines,
        ctx,
        init,
        states,
        k,
    ) by {
        lemma_isolated_events(lines, ctx, init, last, k);
        let events = spec_local_events_before(lines, ctx, states, k);
        assert forall|a: int| #[trigger]
            trace_byte_effect(init.mem, states[k as int].mem, events, a) by {
            lemma_trace_byte(lines, ctx, init, 0, k, a);
        }
    }
}

} // verus!
