use super::*;

verus! {

/// A missing last byte cannot escape visibility by preventing the event.
/// If initially absent, the same faulting attempt is visible instead.
proof fn example_missing_byte(ctx: ThreadContext) {
    reveal_with_fuel(spec_first_uninit_byte, 5);
    let lines = seq![
        FlatPtxLine::Inst {
            inst: KernelInst::LdGlobalF32 { addr_rd: Reg64 { id: 0 }, dst_f: RegF32 { id: 0 } },
        },
        FlatPtxLine::Ret,
    ];
    let mem = spec_store_u32_le(Map::empty(), 4, 0);
    let init = spec_set_rd(spec_initial_state_for_counts(0, 0, 0, 1, 1, mem), 0, 4);
    let missing = ThreadState { mem: mem.remove(7), ..init };
    let states = seq![missing];
    assert(spec_is_next(lines, ctx, init));
    assert(spec_candidate_prefix(lines, ctx, init, states));
    assert(spec_attempted_load(lines, missing) == Some((4, 4)));
    assert(spec_step(lines, ctx, missing) == StepOutcome::Faulted(
        missing,
        StepFault::UninitializedRead { addr: 7 },
    ));
    assert(spec_step_mem_event(lines, ctx, missing, 0) == None);
    let events = spec_local_events_before(lines, ctx, states, 0);
    assert(!trace_byte_effect(init.mem, missing.mem, events, 7));
    assert(!spec_visible_at(lines, ctx, init, states, 0));
    assert(!spec_local_visibility(lines, ctx, init, states));
    assert(spec_local_visibility(lines, ctx, missing, states));
}

proof fn lemma_reload_bytes(before: Map<int, int>, view: Map<int, int>, events: Seq<MemoryEvent>)
    requires
        events.len() == 1,
        events[0].is_write,
        events[0].addr == 4,
        events[0].width == 4,
        events[0].bytes == spec_u32_le_bytes(0x3f800000int),
        view == spec_store_u32_le(before, 4, 0x3f800000int).insert(8, 42),
    ensures
        forall|a: int| 4 <= a < 8 ==> #[trigger] trace_byte_effect(before, view, events, a),
{
    assert forall|a: int| 4 <= a < 8 implies #[trigger] trace_byte_effect(
        before,
        view,
        events,
        a,
    ) by {
        assert(writes_byte(events[0], a));
        assert(a == 4 || a == 5 || a == 6 || a == 7);
        assert(view[a] == events[0].bytes[a - 4]);
    }
}

spec fn update_lines() -> Seq<FlatPtxLine> {
    let rd = Reg64 { id: 0 };
    seq![
        FlatPtxLine::Inst {
            inst: KernelInst::StGlobalF32 { addr_rd: rd, val_f: RegF32 { id: 0 } },
        },
        FlatPtxLine::Inst {
            inst: KernelInst::LdGlobalF32 { addr_rd: rd, dst_f: RegF32 { id: 1 } },
        },
        FlatPtxLine::Ret,
    ]
}

spec fn update_init() -> ThreadState {
    let mem = spec_store_u32_le(Map::empty(), 4, 0);
    ThreadState {
        rd: seq![Some(4)],
        f: seq![Some(0x3f800000int), None],
        ..spec_initial_state_for_counts(0, 0, 0, 1, 2, mem)
    }
}

proof fn lemma_update_returns(ctx: ThreadContext)
    ensures
        ({
            let lines = update_lines();
            let init = update_init();
            let end = spec_trace_state_after(lines, ctx, init, 2);
            &&& spec_trace_ends(lines, ctx, init, 2, StepOutcome::Terminated(end))
            &&& end.f[1] == Some(0x3f800000int)
        }),
{
    reveal_with_fuel(spec_first_uninit_byte, 5);
    reveal_with_fuel(spec_trace_ends, 3);
    reveal_with_fuel(spec_trace_state_after, 3);
    let reference = spec_next_state(update_lines(), ctx, update_init());
    assert(reference.pc == 1 && reference.mem[7] == 63);
    assert(spec_next_state(update_lines(), ctx, reference).pc == 2);
}

/// In-place +0 to +1 update. A store does not need an initialized view of
/// its destination. A reload tolerates an unrelated byte at the next address.
proof fn example_store_reload(ctx: ThreadContext) {
    let lines = update_lines();
    let init = update_init();
    let store = ThreadState { mem: Map::empty(), ..init };
    let reference = spec_next_state(lines, ctx, init);
    let reload = ThreadState { mem: reference.mem.insert(8, 42), ..reference };
    let states = seq![store, reload];
    assert(!reference.mem.dom().contains(8) && reload.mem.dom().contains(8));
    assert(spec_candidate_prefix(lines, ctx, init, states));
    let events = spec_local_events_before(lines, ctx, states, 1);
    assert(spec_local_events_before(lines, ctx, states, 0) == Seq::<MemoryEvent>::empty());
    assert(events.len() == 1 && events[0].is_write && events[0].addr == 4);
    lemma_reload_bytes(init.mem, reload.mem, events);
    assert(spec_visible_at(lines, ctx, init, states, 0));
    assert(spec_visible_at(lines, ctx, init, states, 1));
    assert forall|k: nat| k < states.len() implies #[trigger] spec_visible_at(
        lines,
        ctx,
        init,
        states,
        k,
    ) by {
        assert(k == 0 || k == 1);
    }
    lemma_update_returns(ctx);
    lemma_visible_replay(lines, ctx, init, 2, states, 1);
    assert(spec_next_state(lines, ctx, reload).f[1] == Some(0x3f800000int));
}

/// Even a successful reload cannot read the initial value after the update.
proof fn example_stale_reload(ctx: ThreadContext) {
    reveal_with_fuel(spec_first_uninit_byte, 5);
    let lines = update_lines();
    let init = update_init();
    let stale = ThreadState { pc: 1, ..init };
    let states = seq![init, stale];
    assert(spec_candidate_prefix(lines, ctx, init, states));
    assert(spec_is_next(lines, ctx, stale));
    assert(spec_next_state(lines, ctx, stale).f[1] == Some(0));
    lemma_update_returns(ctx);
    assert(!spec_local_visibility(lines, ctx, init, states)) by {
        if spec_local_visibility(lines, ctx, init, states) {
            lemma_visible_replay(lines, ctx, init, 2, states, 1);
        }
    }
}

/// A halfword at the upper address limit needs both of its bytes and no
/// neighbor. Deleting its high byte prevents commit, not the attempted load.
proof fn example_halfword_views(ctx: ThreadContext) {
    let a = 18446744073709551614int;
    let lines = seq![
        FlatPtxLine::Inst {
            inst: KernelInst::LdGlobalBf16ToF32 {
                dst_f: RegF32 { id: 0 },
                tmp_h: Reg16 { id: 0 },
                addr_rd: Reg64 { id: 0 },
            },
        },
        FlatPtxLine::Ret,
    ];
    let mem = map![a=>0int,a+1=>128int];
    let s = spec_set_rd(spec_initial_state_for_counts(0, 1, 0, 1, 1, mem), 0, a);
    let view = ThreadState { mem: mem.insert(a - 1, 77), ..s };
    let missing = ThreadState { mem: mem.remove(a + 1), ..s };
    let changed = ThreadState { mem: mem.insert(a + 1, 0), ..s };
    reveal_with_fuel(spec_first_uninit_byte, 3);
    reveal_with_fuel(spec_bytes_initialized, 3);
    assert(spec_attempted_load(lines, missing) == Some((a, 2)));
    assert(spec_step(lines, ctx, missing) == StepOutcome::Faulted(
        missing,
        StepFault::UninitializedRead { addr: a + 1 },
    ));
    assert(spec_step_mem_event(lines, ctx, missing, 0) is None);
    let absent = spec_local_events_before(lines, ctx, seq![missing], 0);
    let different = spec_local_events_before(lines, ctx, seq![changed], 0);
    assert(!trace_byte_effect(s.mem, missing.mem, absent, a + 1));
    assert(!trace_byte_effect(s.mem, changed.mem, different, a + 1));
    assert(!spec_visible_at(lines, ctx, s, seq![missing], 0));
    assert(!spec_visible_at(lines, ctx, s, seq![changed], 0));
    assert forall|b: int| a <= b < a + 2 implies #[trigger] byte_unchanged(mem, view.mem, b) by {
        assert(b == a || b == a + 1);
    }
    assert(spec_visible_at(lines, ctx, s, seq![view], 0));
    assert(spec_same_load_bytes(view, s, a, 2));
    assert(!spec_same_load_bytes(changed, s, a, 2));
    if spec_is_next(lines, ctx, s) {
        lemma_replay_step(lines, ctx, s, view, 0);
        assert(spec_next_state(lines, ctx, view).h[0] == Some(32768int));
        assert(spec_next_state(lines, ctx, view).f[0] == Some(2147483648int));
    }
}

} // verus!
