//! Verified proof lemmas for `verikernel_model::visibility`.
use crate::model_proofs::effects::core::*;
use crate::model_proofs::footprint::*;
use crate::model_proofs::operational::core::*;
use verikernel_model::effects::*;
use verikernel_model::footprint::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::visibility::*;
use vstd::prelude::*;

verus! {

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
pub(crate) proof fn lemma_extend_trace(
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

proof fn lemma_committed_load_bytes(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    k: nat,
    e: MemoryEvent,
)
    requires
        spec_step_mem_event(lines, ctx, s, k) == Some(e),
        !e.is_write,
    ensures
        e.width == 2 || e.width == 4 || e.width == 8,
        spec_bytes_initialized(s.mem, e.addr, e.width),
        spec_access_bytes(s.mem, e.addr, e.width) == e.bytes,
{
    hide(spec_step);
    hide(spec_step_mem_event);
    lemma_step_mem_event_fields(lines, ctx, s, k, e);
    if let FlatPtxLine::Inst { inst } = lines[s.pc as int] {
        if word::spec_access(inst) is Some {
            assert(spec_first_uninit_byte(s.mem, e.addr, e.width) is None);
            lemma_first_uninit_byte_none_iff_initialized(s.mem, e.addr, e.width);
        }
    }
}

pub(crate) proof fn lemma_visible_load(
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
    hide(spec_step_mem_event);
    hide(spec_fetched_access);
    hide(spec_trace_state_after);
    reveal_with_fuel(spec_bytes_initialized, 9);
    let view = states[k as int];
    let reference = spec_trace_state_after(lines, ctx, init, k);
    let events = spec_collect_trace_events(lines, ctx, init, k);
    lemma_committed_load_bytes(lines, ctx, reference, k, e);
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
    if e.width >= 4 {
        assert(byte_unchanged(reference.mem, view.mem, e.addr + 2));
        assert(byte_unchanged(reference.mem, view.mem, e.addr + 3));
    }
    if e.width == 8 {
        assert(byte_unchanged(reference.mem, view.mem, e.addr + 4));
        assert(byte_unchanged(reference.mem, view.mem, e.addr + 5));
        assert(byte_unchanged(reference.mem, view.mem, e.addr + 6));
        assert(byte_unchanged(reference.mem, view.mem, e.addr + 7));
        assert(spec_access_bytes(view.mem, e.addr, 8) =~= spec_access_bytes(
            reference.mem,
            e.addr,
            8,
        ));
    }
}

pub(crate) proof fn lemma_ret_iff(lines: Seq<FlatPtxLine>, ctx: ThreadContext, s: ThreadState)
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
    assert(k <= n) by {
        if k > 0 {
            assert(spec_is_next(lines, ctx, states[k - 1]));
        }
    }
    lemma_access_prefix(lines, ctx, init, n, states, k);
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

pub(crate) proof fn lemma_isolated_events(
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
    crate::model_proofs::ideal::core::lemma_trace_successful_prefix(lines, ctx, init, n, outcome);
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
