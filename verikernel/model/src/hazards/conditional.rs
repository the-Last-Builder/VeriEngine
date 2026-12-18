//! Ordinary byte visibility is a conditional device premise, not a hardware theorem.
//! Check interference on fetched attempts, independently of what the views contain.
use super::*;
use crate::coherence::*;
use crate::dispatch::adaptive::*;
use crate::effects::*;

verus! {

/// A fetched store with an address counts even if misaligned or missing its value.
pub open spec fn spec_store_attempt_at(lines: Seq<FlatPtxLine>, s: ThreadState, a: int) -> bool {
    &&& s.pc < lines.len()
    &&& spec_fetched_access(lines[s.pc as int]) matches Some((rd, true, width)) && spec_current_rd(
        s,
        rd,
    ) matches Ok(addr) && addr <= a < addr + width
}

/// Search the entire actual schedule, including later services and open tails.
pub open spec fn spec_no_foreign_store(
    lines: Seq<FlatPtxLine>,
    schedule: Seq<Service>,
    t: nat,
    a: int,
) -> bool {
    forall|j: int|
        0 <= j < schedule.len() && (#[trigger] schedule[j]).thread != t ==> !spec_store_attempt_at(
            lines,
            schedule[j].state,
            a,
        )
}

/// Only bytes without a foreign writer must reflect the last earlier local store
/// or the initial image (including absence). No load commit is required.
pub open spec fn spec_conditional_load(
    lines: Seq<FlatPtxLine>,
    init: ThreadState,
    schedule: Seq<Service>,
    i: int,
    earlier: Seq<MemoryEvent>,
) -> bool
    recommends
        0 <= i < schedule.len(),
{
    let service = schedule[i];
    spec_attempted_load(lines, service.state) matches Some((addr, width)) ==> forall|a: int|
        addr <= a < addr + width && spec_no_foreign_store(lines, schedule, service.thread, a)
            ==> #[trigger] trace_byte_effect(init.mem, service.state.mem, earlier, a)
}

pub open spec fn spec_conditional_visibility(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    schedule: Seq<Service>,
) -> bool {
    forall|i: int|
        0 <= i < schedule.len() ==> {
            let t = (#[trigger] schedule[i]).thread;
            let k = spec_projection(schedule.take(i), t).len();
            let states = spec_projection(schedule, t);
            spec_conditional_load(
                lines,
                init,
                schedule,
                i,
                spec_local_events_before(lines, contexts[t as int], states, k),
            )
        }
}

/// Discharge the visibility guard without any visibility hypothesis.
pub proof fn lemma_load_excludes_foreign_stores(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    lengths: Seq<nat>,
    schedule: Seq<Service>,
    i: int,
    a: int,
)
    requires
        spec_isolated_returns(lines, contexts, init, lengths),
        conflict_free(isolated_traces(lines, contexts, init, lengths)),
        spec_raw_schedule(lines, contexts, init, schedule),
        0 <= i < schedule.len(),
        spec_attempted_load(lines, schedule[i].state) matches Some((addr, width)) && addr <= a
            < addr + width,
    ensures
        spec_no_foreign_store(lines, schedule, schedule[i].thread, a),
{
    hide(spec_step);
    assert forall|j: int|
        0 <= j < schedule.len() && (#[trigger] schedule[j]).thread
            != schedule[i].thread implies !spec_store_attempt_at(lines, schedule[j].state, a) by {
        lemma_attempts_disjoint(lines, contexts, init, lengths, schedule, i, j);
    }
}

/// Invert projection at a given ordinal, even when two views are identical.
proof fn lemma_projected_service(schedule: Seq<Service>, t: nat, k: nat) -> (i: int)
    requires
        k < spec_projection(schedule, t).len(),
    ensures
        0 <= i < schedule.len(),
        schedule[i].thread == t,
        schedule[i].state == spec_projection(schedule, t)[k as int],
        spec_projection(schedule.take(i), t).len() == k,
    decreases schedule.len(),
{
    let earlier = schedule.drop_last();
    if k < spec_projection(earlier, t).len() {
        let i = lemma_projected_service(earlier, t, k);
        assert(earlier.take(i) =~= schedule.take(i));
        i
    } else {
        assert(earlier =~= schedule.take(schedule.len() - 1));
        schedule.len() - 1
    }
}

pub proof fn lemma_conditional_coherence(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    lengths: Seq<nat>,
    schedule: Seq<Service>,
)
    requires
        spec_isolated_returns(lines, contexts, init, lengths),
        conflict_free(isolated_traces(lines, contexts, init, lengths)),
        spec_raw_schedule(lines, contexts, init, schedule),
        spec_conditional_visibility(lines, contexts, init, schedule),
    ensures
        spec_coherent_schedule(lines, contexts, init, schedule),
        spec_fault_free(lines, contexts, schedule),
{
    hide(spec_step);
    assert forall|t: nat| t < contexts.len() implies {
        let states = #[trigger] spec_projection(schedule, t);
        states.len() > 0 ==> spec_local_visibility(lines, contexts[t as int], init, states)
    } by {
        let states = spec_projection(schedule, t);
        let ctx = contexts[t as int];
        assert forall|k: nat| k < states.len() implies #[trigger] spec_visible_at(
            lines,
            ctx,
            init,
            states,
            k,
        ) by {
            let i = lemma_projected_service(schedule, t, k);
            let events = spec_local_events_before(lines, ctx, states, k);
            let s = schedule[i].state;
            if let Some((addr, width)) = spec_attempted_load(lines, s) {
                assert forall|a: int| addr <= a < addr + width implies #[trigger] trace_byte_effect(
                    init.mem,
                    s.mem,
                    events,
                    a,
                ) by {
                    lemma_load_excludes_foreign_stores(
                        lines,
                        contexts,
                        init,
                        lengths,
                        schedule,
                        i,
                        a,
                    );
                    assert(spec_conditional_load(lines, init, schedule, i, events));
                }
            }
        }
    }
    lemma_coherent_replay(lines, contexts, init, lengths, schedule);
}

/// Use the request at each attempt, not the request at its scalar ordinal or
/// at the later load. As for fixed streams, only committed events are appended.
pub open spec fn spec_requested_events_before(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    states: Seq<ThreadState>,
    requests: spec_fn(nat) -> int,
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
        let prior = spec_requested_events_before(lines, ctx, states, requests, i);
        let local = spec_with_choices(ctx, |_: nat| requests(i));
        match spec_step_mem_event(lines, local, states[i as int], i) {
            Some(e) => prior.push(e),
            None => prior,
        }
    }
}

pub open spec fn spec_adaptive_visibility(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    schedule: Seq<Service>,
    requests: spec_fn(nat, nat) -> int,
) -> bool {
    forall|i: int|
        0 <= i < schedule.len() ==> {
            let t = (#[trigger] schedule[i]).thread;
            let k = spec_projection(schedule.take(i), t).len();
            let states = spec_projection(schedule, t);
            spec_conditional_load(
                lines,
                init,
                schedule,
                i,
                spec_requested_events_before(
                    lines,
                    contexts[t as int],
                    states,
                    |j: nat| requests(t, j),
                    k,
                ),
            )
        }
}

pub proof fn lemma_requested_events_replay(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    states: Seq<ThreadState>,
    requests: spec_fn(nat) -> int,
    choices: spec_fn(nat) -> int,
    k: nat,
)
    requires
        spec_replays_projection(lines, ctx, init, states, requests, choices),
        k <= states.len(),
    ensures
        spec_requested_events_before(lines, ctx, states, requests, k) == spec_local_events_before(
            lines,
            spec_with_choices(ctx, choices),
            states,
            k,
        ),
    decreases k,
{
    hide(spec_step_mem_event);
    if k > 0 {
        let i = (k - 1) as nat;
        lemma_requested_events_replay(lines, ctx, init, states, requests, choices, i);
        assert(scalar::spec_replays_attempt(lines, ctx, states[i as int], i, requests, choices));
    }
}

/// For a fixed family, the same isolated runs must return and exclude conflicts.
pub open spec fn spec_conflict_free_returns(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
) -> bool {
    exists|lengths: Seq<nat>| #[trigger]
        spec_isolated_returns(lines, contexts, init, lengths) && conflict_free(
            isolated_traces(lines, contexts, init, lengths),
        )
}

/// A single joint family replays every attempt, including each open last service.
/// Reference lengths may depend on the family; neither they nor the family
/// participate in the device premise. Absent threads have no attempts to check.
pub proof fn lemma_adaptive_coherence(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    schedule: Seq<Service>,
    requests: spec_fn(nat, nat) -> int,
) -> (choices: spec_fn(nat, nat) -> int)
    requires
        spec_adaptive_schedule(lines, contexts, init, schedule, requests),
        spec_adaptive_visibility(lines, contexts, init, schedule, requests),
        forall|streams: spec_fn(nat, nat) -> int|
            spec_conflict_free_returns(
                lines,
                #[trigger] spec_rebound_contexts(contexts, streams),
                init,
            ),
    ensures
        spec_coherent_schedule(lines, spec_rebound_contexts(contexts, choices), init, schedule),
        spec_fault_free(lines, spec_rebound_contexts(contexts, choices), schedule),
        forall|t: nat|
            t < contexts.len() ==> {
                let states = #[trigger] spec_projection(schedule, t);
                let ctx = contexts[t as int];
                &&& spec_replays_projection(
                    lines,
                    ctx,
                    init,
                    states,
                    |j: nat| requests(t, j),
                    |j: nat| choices(t, j),
                )
                &&& forall|k: nat|
                    k < states.len() ==> !(spec_step(
                        lines,
                        spec_with_choices(ctx, |_: nat| requests(t, k)),
                        #[trigger] states[k as int],
                    ) is Faulted)
            },
{
    hide(spec_step);
    hide(spec_step_mem_event);
    let choices = lemma_schedule_choices(lines, contexts, init, schedule, requests);
    let family = spec_rebound_contexts(contexts, choices);
    let lengths = choose|lengths: Seq<nat>| #[trigger]
        spec_isolated_returns(lines, family, init, lengths) && conflict_free(
            isolated_traces(lines, family, init, lengths),
        );
    assert forall|i: int| 0 <= i < schedule.len() implies {
        let t = (#[trigger] schedule[i]).thread;
        let k = spec_projection(schedule.take(i), t).len();
        let states = spec_projection(schedule, t);
        spec_conditional_load(
            lines,
            init,
            schedule,
            i,
            spec_local_events_before(lines, family[t as int], states, k),
        )
    } by {
        lemma_service_position(schedule, i);
        let t = schedule[i].thread;
        let k = spec_projection(schedule.take(i), t).len();
        lemma_requested_events_replay(
            lines,
            contexts[t as int],
            init,
            spec_projection(schedule, t),
            |j: nat| requests(t, j),
            |j: nat| choices(t, j),
            k,
        );
    }
    lemma_conditional_coherence(lines, family, init, lengths, schedule);
    assert forall|t: nat| t < contexts.len() implies {
        let states = #[trigger] spec_projection(schedule, t);
        forall|k: nat|
            k < states.len() ==> !(spec_step(
                lines,
                spec_with_choices(contexts[t as int], |_: nat| requests(t, k)),
                #[trigger] states[k as int],
            ) is Faulted)
    } by {
        let states = spec_projection(schedule, t);
        assert forall|k: nat| k < states.len() implies !(spec_step(
            lines,
            spec_with_choices(contexts[t as int], |_: nat| requests(t, k)),
            #[trigger] states[k as int],
        ) is Faulted) by {
            if k + 1 == states.len() {
                assert(states[k as int] == states.last());
            } else {
                assert(spec_is_next(lines, family[t as int], states[k as int]));
            }
        }
    }
    choices
}

/// The missing byte violates visibility until a later foreign store attempts
/// just that byte of the loaded word. Neither fault emits an event.
proof fn example_faulting_foreign_store(ctx: ThreadContext, requests: spec_fn(nat, nat) -> int) {
    hide(spec_step);
    reveal_with_fuel(spec_projection, 4);
    let f = RegF32 { id: 0 };
    let lines = seq![
        FlatPtxLine::Inst { inst: KernelInst::LdGlobalF32 { addr_rd: Reg64 { id: 0 }, dst_f: f } },
        FlatPtxLine::Inst { inst: KernelInst::StGlobalF32 { addr_rd: Reg64 { id: 1 }, val_f: f } },
        FlatPtxLine::Ret,
    ];
    let mem = spec_store_u32_le(Map::empty(), 4, 0);
    let init = ThreadState {
        rd: seq![Some(4), Some(7)],
        ..spec_initial_state_for_counts(0, 0, 0, 2, 1, mem)
    };
    let contexts = seq![ctx, ctx];
    let missing = ThreadState { mem: mem.remove(7), ..init };
    let store = spec_next_state(lines, ctx, init);
    assert(spec_step(lines, ctx, missing) is Faulted && spec_is_next(lines, ctx, init) && store.pc
        == 1 && store.rd == init.rd && spec_step(lines, ctx, store) is Faulted) by {
        reveal(spec_step);
        reveal_with_fuel(spec_first_uninit_byte, 5);
    }
    assert(spec_step_mem_event(lines, ctx, missing, 0) == None);
    assert(spec_step_mem_event(lines, ctx, store, 1) == None);
    let prefix = seq![Service { thread: 0, state: missing }];
    assert(spec_raw_schedule(lines, contexts, init, prefix));
    assert(spec_adaptive_schedule(lines, contexts, init, prefix, requests));
    assert(spec_projection(prefix, 1).len() == 0);
    assert(spec_no_foreign_store(lines, prefix, 0, 7));
    assert(!trace_byte_effect(mem, missing.mem, Seq::empty(), 7));
    assert(prefix[0].state == missing && prefix[0].thread == 0);
    assert(spec_attempted_load(lines, prefix[0].state) == Some((4, 4)));
    assert(!spec_conditional_load(lines, init, prefix, 0, Seq::empty())) by {
        if spec_conditional_load(lines, init, prefix, 0, Seq::empty()) {
            assert(trace_byte_effect(init.mem, prefix[0].state.mem, Seq::empty(), 7));
        }
    }
    assert(!spec_conditional_visibility(lines, contexts, init, prefix));
    assert(!spec_adaptive_visibility(lines, contexts, init, prefix, requests));
    // The same absence is required, rather than forbidden, if it was initial.
    assert(spec_conditional_visibility(lines, contexts, missing, prefix));
    let schedule = prefix.push(Service { thread: 1, state: init }).push(
        Service { thread: 1, state: store },
    );
    assert(spec_projection(schedule, 0) =~= seq![missing]);
    assert(spec_projection(schedule, 1) =~= seq![init, store]);
    assert(spec_raw_schedule(lines, contexts, init, schedule));
    assert(spec_adaptive_schedule(lines, contexts, init, schedule, requests)) by {
        reveal(spec_step);
        reveal_with_fuel(spec_first_uninit_byte, 5);
    }
    assert(spec_store_attempt_at(lines, schedule[2].state, 7));
    assert(!spec_no_foreign_store(lines, schedule, 0, 7));
    assert(spec_no_foreign_store(lines, schedule, 0, 6));
    assert forall|a: int| 4 <= a < 7 implies #[trigger] trace_byte_effect(
        mem,
        missing.mem,
        Seq::empty(),
        a,
    ) by {}
    assert(spec_conditional_load(lines, init, schedule, 0, Seq::empty()));
    assert(spec_conditional_load(lines, init, schedule, 1, Seq::empty()));
    assert(spec_projection(schedule.take(1), 1).len() == 0);
    assert(spec_conditional_visibility(lines, contexts, init, schedule));
    assert(spec_adaptive_visibility(lines, contexts, init, schedule, requests));
    assert(!spec_visible_at(lines, ctx, init, spec_projection(schedule, 0), 0));
    assert(!spec_coherent_schedule(lines, contexts, init, schedule));
}

/// A successful open reload must see the earlier local commit, not the initial
/// byte. Arbitrary adaptive requests and an unrelated refresh are harmless.
proof fn example_adaptive_reload(ctx: ThreadContext, requests: spec_fn(nat, nat) -> int) {
    hide(spec_step);
    reveal_with_fuel(spec_projection, 3);
    reveal_with_fuel(spec_requested_events_before, 2);
    let f = RegF32 { id: 0 };
    let rd = Reg64 { id: 0 };
    let lines = seq![
        FlatPtxLine::Inst { inst: KernelInst::StGlobalF32 { addr_rd: rd, val_f: f } },
        FlatPtxLine::Inst { inst: KernelInst::LdGlobalF32 { addr_rd: rd, dst_f: f } },
        FlatPtxLine::Ret,
    ];
    let mem = spec_store_u32_le(Map::empty(), 4, 0);
    let init = ThreadState {
        rd: seq![Some(4)],
        f: seq![Some(1)],
        ..spec_initial_state_for_counts(0, 0, 0, 1, 1, mem)
    };
    let contexts = seq![ctx];
    let stored = spec_store_u32_le(mem, 4, 1);
    let load = ThreadState { pc: 1, mem: stored.insert(8, 42), ..init };
    let stale = ThreadState { pc: 1, ..init };
    let first = Service { thread: 0, state: init };
    let good = seq![first, Service { thread: 0, state: load }];
    let bad = seq![first, Service { thread: 0, state: stale }];
    let local = spec_with_choices(ctx, |_: nat| requests(0, 0));
    assert(spec_is_next(lines, local, init) && spec_same_private(
        spec_next_state(lines, local, init),
        load,
    ) && spec_is_next(lines, spec_with_choices(ctx, |_: nat| requests(0, 1)), stale)) by {
        reveal(spec_step);
        reveal_with_fuel(spec_first_uninit_byte, 5);
    }
    assert(spec_adaptive_schedule(lines, contexts, init, good, requests));
    assert(spec_adaptive_schedule(lines, contexts, init, bad, requests));
    let events = spec_requested_events_before(
        lines,
        ctx,
        spec_projection(good, 0),
        |k: nat| requests(0, k),
        1,
    );
    assert(spec_projection(good, 0) =~= seq![init, load]);
    assert(spec_projection(bad, 0) =~= seq![init, stale]);
    assert(spec_projection(bad.take(1), 0).len() == 1);
    assert(spec_projection(good.take(1), 0).len() == 1);
    assert(spec_step_mem_event(lines, local, init, 0) is Some);
    assert(events.len() == 1 && writes_byte(events[0], 4) && events[0].bytes.len() == 4);
    assert(events[0].bytes[0] == 1);
    assert(events == spec_requested_events_before(
        lines,
        ctx,
        spec_projection(bad, 0),
        |k: nat| requests(0, k),
        1,
    ));
    assert(!trace_byte_effect(mem, stale.mem, events, 4));
    assert(spec_no_foreign_store(lines, bad, 0, 4));
    assert(spec_attempted_load(lines, bad[1].state) == Some((4, 4)));
    assert(!spec_conditional_load(lines, init, bad, 1, events));
    assert(!spec_adaptive_visibility(lines, contexts, init, bad, requests));
    assert forall|a: int| 4 <= a < 8 implies #[trigger] trace_byte_effect(
        mem,
        load.mem,
        events,
        a,
    ) by {
        assert(a == 4 || a == 5 || a == 6 || a == 7);
        assert(writes_byte(events[0], a));
        assert(load.mem[a] == events[0].bytes[a - 4]);
    }
    assert(spec_adaptive_visibility(lines, contexts, init, good, requests));
    assert forall|streams: spec_fn(nat, nat) -> int|
        spec_conflict_free_returns(
            lines,
            #[trigger] spec_rebound_contexts(contexts, streams),
            init,
        ) by {
        let family = spec_rebound_contexts(contexts, streams);
        let lengths = seq![2nat];
        assert(spec_isolated_returns(lines, family, init, lengths)) by {
            reveal(spec_step);
            reveal_with_fuel(spec_first_uninit_byte, 5);
            reveal_with_fuel(spec_trace_ends, 3);
            reveal_with_fuel(spec_trace_state_after, 3);
        }
        assert(conflict_free(isolated_traces(lines, family, init, lengths)));
    }
    let choices = lemma_adaptive_coherence(lines, contexts, init, good, requests);
    let family = spec_rebound_contexts(contexts, choices);
    assert(spec_fault_free(lines, family, good));
    assert(!spec_all_returned(lines, family, good)) by {
        reveal(spec_step);
    }
}

/// Faulting narrow stores still exclude both addressed bytes, but never
/// the adjacent halfword. An overlapping word covers both halves.
proof fn example_store_spans(ctx: ThreadContext) {
    let rd = Reg64 { id: 0 };
    let f = RegF32 { id: 0 };
    let narrow = seq![
        FlatPtxLine::Inst {
            inst: KernelInst::StGlobalF32AsBf16 { addr_rd: rd, tmp_h: Reg16 { id: 0 }, val_f: f },
        },
    ];
    let wide = seq![FlatPtxLine::Inst { inst: KernelInst::StGlobalF32 { addr_rd: rd, val_f: f } }];
    let s = spec_set_rd(spec_initial_state_for_counts(0, 1, 0, 1, 1, Map::empty()), 0, 4);
    assert(spec_step(narrow, ctx, s) is Faulted);
    assert(spec_step_mem_event(narrow, ctx, s, 0) is None);
    assert(spec_store_attempt_at(narrow, s, 4) && spec_store_attempt_at(narrow, s, 5));
    assert(!spec_store_attempt_at(narrow, s, 3) && !spec_store_attempt_at(narrow, s, 6));
    assert(spec_store_attempt_at(wide, s, 6) && spec_store_attempt_at(wide, s, 7));
    assert(!spec_store_attempt_at(wide, s, 8));
}

} // verus!
