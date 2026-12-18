use super::*;

verus! {

/// Read a common word and write it to byte address tid.x.
spec fn scatter() -> Seq<FlatPtxLine> {
    let rd = Reg64 { id: 0 };
    let f = RegF32 { id: 0 };
    let r = Reg32 { id: 0 };
    seq![
        FlatPtxLine::Inst { inst: KernelInst::LdGlobalF32 { addr_rd: rd, dst_f: f } },
        FlatPtxLine::Inst { inst: KernelInst::ReadSpecial { dst_r: r, reg: SpecialReg::TidX } },
        FlatPtxLine::Inst { inst: KernelInst::CvtU64U32 { dst_rd: rd, src_r: r } },
        FlatPtxLine::Inst { inst: KernelInst::StGlobalF32 { addr_rd: rd, val_f: f } },
        FlatPtxLine::Ret,
    ]
}

spec fn scatter_init(addr: int) -> ThreadState {
    let mem = spec_store_u32_le(Map::empty(), addr, 0);
    spec_set_rd(spec_initial_state_for_counts(0, 0, 1, 1, 1, mem), 0, addr)
}

proof fn lemma_scatter_steps(ctx: ThreadContext, addr: int, view: ThreadState, bit: int)
    requires
        addr == 4 || addr == 8,
        ctx.coords.tid_x == 0 || ctx.coords.tid_x == 4,
        bit == 0 || bit == 1,
        (view == ThreadState {
            mem: scatter_init(addr).mem.insert(addr, bit),
            ..scatter_init(addr)
        }),
    ensures
        ({
            let lines = scatter();
            let read = spec_next_state(lines, ctx, view);
            let tid = spec_next_state(lines, ctx, read);
            let store = spec_next_state(lines, ctx, tid);
            let end = spec_next_state(lines, ctx, store);
            &&& spec_is_next(lines, ctx, view)
            &&& spec_is_next(lines, ctx, read) && read.pc == 1
            &&& spec_is_next(lines, ctx, tid) && tid.pc == 2
            &&& spec_is_next(lines, ctx, store) && store.pc == 3
            &&& store.rd[0] == Some(ctx.coords.tid_x as int) && store.rd.len() == 1
            &&& store.f[0] == Some(bit) && store.f.len() == 1
            &&& spec_step(lines, ctx, end) == StepOutcome::Terminated(end)
        }),
{
    hide(spec_exec_inst);
    let lines = scatter();
    let rd = Reg64 { id: 0 };
    let f = RegF32 { id: 0 };
    let r = Reg32 { id: 0 };
    let dst = ctx.coords.tid_x as int;
    let read = spec_with_pc(spec_set_f(view, 0, bit), 1);
    let tid = spec_with_pc(spec_set_r(read, 0, dst), 2);
    let store = spec_with_pc(spec_set_rd(tid, 0, dst), 3);
    assert(spec_current_rd(view, rd) == Ok(addr));
    assert(spec_load_u32_le(view.mem, addr) == bit);
    assert(spec_exec_inst(KernelInst::LdGlobalF32 { addr_rd: rd, dst_f: f }, ctx, view) == Ok(
        spec_set_f(view, 0, bit),
    )) by {
        reveal(spec_exec_inst);
        reveal_with_fuel(spec_first_uninit_byte, 5);
    }
    assert(spec_step(lines, ctx, view) == StepOutcome::Next(read));
    assert(spec_exec_inst(KernelInst::ReadSpecial { dst_r: r, reg: SpecialReg::TidX }, ctx, read)
        == Ok(spec_set_r(read, 0, dst))) by {
        reveal(spec_exec_inst);
    }
    assert(spec_step(lines, ctx, read) == StepOutcome::Next(tid));
    assert(spec_exec_inst(KernelInst::CvtU64U32 { dst_rd: rd, src_r: r }, ctx, tid) == Ok(
        spec_set_rd(tid, 0, dst),
    )) by {
        reveal(spec_exec_inst);
    }
    assert(spec_step(lines, ctx, tid) == StepOutcome::Next(store));
    assert(spec_current_rd(store, rd) == Ok(dst));
    assert(spec_current_f(store, f) == Ok(bit));
    assert(spec_exec_inst(KernelInst::StGlobalF32 { addr_rd: rd, val_f: f }, ctx, store) is Ok) by {
        reveal(spec_exec_inst);
    }
}

proof fn lemma_scatter_returns(ctx: ThreadContext, addr: int)
    requires
        addr == 4 || addr == 8,
        ctx.coords.tid_x == 0 || ctx.coords.tid_x == 4,
    ensures
        ({
            let lines = scatter();
            let init = scatter_init(addr);
            let end = spec_trace_state_after(lines, ctx, init, 4);
            let events = spec_collect_trace_events(lines, ctx, init, 4);
            &&& spec_trace_ends(lines, ctx, init, 4, StepOutcome::Terminated(end))
            &&& events.len() == 2
            &&& !events[0].is_write && events[0].addr == addr && events[0].width == 4
            &&& events[1].is_write && events[1].addr == ctx.coords.tid_x as int && events[1].width
                == 4
            &&& events[1].bytes[0] == 0
        }),
{
    hide(spec_step);
    reveal_with_fuel(spec_trace_ends, 5);
    reveal_with_fuel(spec_trace_state_after, 5);
    reveal_with_fuel(spec_collect_trace_events_from, 5);
    let init = scatter_init(addr);
    assert(init.mem.insert(addr, 0) =~= init.mem);
    lemma_scatter_steps(ctx, addr, init, 0);
}

/// The first service faults on the last byte, while the other thread sees
/// changed bits. Moving the shared input onto the second output creates a race
/// even though that first service emits no event.
proof fn example_partial_view(base: ThreadContext, alias: bool) {
    hide(spec_step);
    hide(spec_trace_ends);
    hide(spec_collect_trace_events);
    reveal_with_fuel(spec_projection, 6);
    let addr = if alias {
        4int
    } else {
        8int
    };
    let lines = scatter();
    let init = scatter_init(addr);
    let left = ThreadContext { coords: ThreadCoords { tid_x: 0, ..base.coords }, ..base };
    let right = ThreadContext { coords: ThreadCoords { tid_x: 4, ..base.coords }, ..base };
    let contexts = seq![left, right];
    let lengths = seq![4nat, 4nat];
    lemma_scatter_returns(left, addr);
    lemma_scatter_returns(right, addr);
    assert(isolated_returns(lines, contexts, init, lengths));
    let traces = isolated_traces(lines, contexts, init, lengths);
    let missing = ThreadState { mem: init.mem.remove(addr + 3), ..init };
    assert(spec_attempted_load(lines, missing) == Some((addr, 4)));
    assert(spec_step(lines, left, missing) == StepOutcome::Faulted(
        missing,
        StepFault::UninitializedRead { addr: addr + 3 },
    )) by {
        reveal(spec_step);
        reveal_with_fuel(spec_first_uninit_byte, 5);
    }
    assert(spec_step_mem_event(lines, left, missing, 0) == None);
    let changed = ThreadState { mem: init.mem.insert(addr, 1), ..init };
    lemma_scatter_steps(right, addr, changed, 1);
    let read = spec_next_state(lines, right, changed);
    let tid = spec_next_state(lines, right, read);
    let store = spec_next_state(lines, right, tid);
    assert(store.pc == 3 && store.rd[0] == Some(4));
    let schedule = seq![
        Service { thread: 0, state: missing },
        Service { thread: 1, state: changed },
        Service { thread: 1, state: read },
        Service { thread: 1, state: tid },
        Service { thread: 1, state: store },
    ];
    assert(spec_projection(schedule, 0) =~= seq![missing]);
    assert(spec_projection(schedule, 1) =~= seq![changed, read, tid, store]);
    assert(spec_raw_schedule(lines, contexts, init, schedule));
    let actual = spec_step_mem_event(lines, right, store, 3);
    assert(actual is Some && actual->Some_0.is_write && actual->Some_0.addr == 4);
    assert(actual->Some_0.bytes[0] == 1 && traces[1][1].bytes[0] == 0);
    let index = lemma_service_attempt(lines, contexts, init, lengths, schedule, 0);
    assert(index == Some(0int));
    if alias {
        assert(conflicts(traces[0][0], traces[1][1]));
        assert(!conflict_free(traces));
        assert(crate::effects::writes_byte(traces[1][1], addr + 3));
        assert(thread_writes_byte(traces, 1, addr + 3));
        assert(crate::effects::writes_byte(actual->Some_0, addr + 3));
    } else {
        assert forall|t: int, i: int, u: int, j: int|
            occurrence(traces, t, i) && occurrence(traces, u, j) && t != u implies !conflicts(
            #[trigger] traces[t][i],
            #[trigger] traces[u][j],
        ) by {
            assert(t == 0 && u == 1 || t == 1 && u == 0);
            assert((i == 0 || i == 1) && (j == 0 || j == 1));
        }
        lemma_attempts_disjoint(lines, contexts, init, lengths, schedule, 0, 4);
        lemma_attempted_load_no_foreign_writer(
            lines,
            contexts,
            init,
            lengths,
            schedule,
            0,
            1,
            addr + 3,
        );
        assert(!thread_writes_byte(traces, 1, addr + 3));
    }
}

} // verus!
