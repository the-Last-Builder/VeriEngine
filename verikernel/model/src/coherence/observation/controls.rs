//! Returned schedules, not proposed event sequences or shadow memories.
use super::*;
use verimath_model::analysis::Cut;

verus! {

/// Equal reads contribute two occurrences and cannot change any byte.
proof fn lemma_equal_reads(mem: Map<int, int>, after: Map<int, int>, e: MemoryEvent)
    requires
        !e.is_write,
        grid_completion(mem, after, seq![seq![e], seq![e]]),
    ensures
        grid_events(seq![seq![e], seq![e]]) == seq![e, e],
        after == mem,
{
    let traces = seq![seq![e], seq![e]];
    assert(grid_events(traces) =~= seq![e, e]) by {
        reveal_with_fuel(Seq::flatten, 3);
    }
    assert forall|a: int| #[trigger] byte_unchanged(mem, after, a) by {
        lemma_grid_trace_byte(mem, after, traces, a);
        assert forall|i: int| 0 <= i < grid_events(traces).len() implies !writes_byte(
            #[trigger] grid_events(traces)[i],
            a,
        ) by {
            assert(i == 0 || i == 1);
        }
    }
    assert(after =~= mem) by {
        assert forall|a: int| #[trigger]
            after.dom().contains(a) == mem.dom().contains(a) && (mem.dom().contains(a) ==> after[a]
                == mem[a]) by {
            assert(byte_unchanged(mem, after, a));
        }
    }
}

spec fn reader() -> Seq<FlatPtxLine> {
    seq![
        FlatPtxLine::Inst {
            inst: KernelInst::LdGlobalF32 { addr_rd: Reg64 { id: 0 }, dst_f: RegF32 { id: 0 } },
        },
        FlatPtxLine::Ret,
    ]
}

spec fn reader_init() -> ThreadState {
    let mem = spec_store_u32_le(Map::empty(), 4, 0);
    spec_set_rd(spec_initial_state_for_counts(0, 0, 0, 1, 1, mem), 0, 4)
}

spec fn refreshed() -> ThreadState {
    let init = reader_init();
    ThreadState { pc: 1, f: seq![Some(0int)], mem: init.mem.insert(8, 42), ..init }
}

proof fn lemma_reader(ctx: ThreadContext)
    ensures
        ({
            let init = reader_init();
            let lines = reader();
            let states = seq![init, refreshed()];
            &&& spec_trace_ends(
                lines,
                ctx,
                init,
                1,
                StepOutcome::Terminated(spec_trace_state_after(lines, ctx, init, 1)),
            )
            &&& crate::footprint::spec_candidate_prefix(lines, ctx, init, states)
            &&& spec_local_visibility(lines, ctx, init, states)
            &&& spec_returned(lines, ctx, states)
            &&& spec_collect_trace_events(lines, ctx, init, 1) == seq![
                MemoryEvent {
                    step_index: 0,
                    pc: 0,
                    is_write: false,
                    addr: 4,
                    width: 4,
                    bytes: spec_mem_bytes_le(init.mem, 4),
                },
            ]
        }),
{
    let init = reader_init();
    let end = ThreadState { mem: init.mem, ..refreshed() };
    reveal_with_fuel(spec_first_uninit_byte, 5);
    reveal_with_fuel(spec_trace_ends, 2);
    reveal_with_fuel(spec_trace_state_after, 2);
    reveal_with_fuel(spec_collect_trace_events_from, 2);
    assert(init.f.update(0, Some(0int)) =~= end.f);
    assert(spec_step(reader(), ctx, init) == StepOutcome::Next(end));
}

/// Both readers see the same word, then refresh a byte outside it. Neither
/// terminal view is a synchronized image. The two equal reads still count twice.
proof fn example_refreshed_returns(ctx: ThreadContext) {
    hide(spec_step);
    hide(spec_trace_ends);
    hide(spec_collect_trace_events);
    hide(crate::footprint::spec_candidate_prefix);
    hide(spec_local_visibility);
    hide(grid_completion);
    hide(projected_traces);
    hide(projected_folds);
    hide(ideal_after);
    let lines = reader();
    let contexts = Seq::new(
        2,
        |t: int| ThreadContext { coords: ThreadCoords { tid_x: t as u32, ..ctx.coords }, ..ctx },
    );
    let ns = seq![1nat, 1nat];
    let init = reader_init();
    let mem = init.mem;
    let view = refreshed();
    let states = seq![init, view];
    let schedule = seq![
        Service { thread: 0, state: init },
        Service { thread: 1, state: init },
        Service { thread: 1, state: view },
        Service { thread: 0, state: view },
    ];
    lemma_reader(contexts[0]);
    lemma_reader(contexts[1]);
    assert(isolated_returns(lines, contexts, init, ns));
    assert forall|t: nat| t < 2 implies #[trigger] spec_projection(schedule, t) == states by {
        reveal_with_fuel(spec_projection, 5);
        assert(spec_projection(schedule, t) =~= states);
    }
    assert(spec_raw_schedule(lines, contexts, init, schedule));
    assert(spec_coherent_schedule(lines, contexts, init, schedule));
    assert(spec_all_returned(lines, contexts, schedule));
    let traces = isolated_traces(lines, contexts, init, ns);
    let e = traces[0][0];
    assert(!e.is_write && e.addr == 4);
    assert(traces =~= seq![seq![e], seq![e]]);
    assert forall|t: int, i: int| occurrence(traces, t, i) implies #[trigger] traces[t][i] == e by {
        assert(t == 0 || t == 1);
    }
    assert(conflict_free(traces));
    let after = lemma_projected_completion(lines, contexts, init, ns, schedule);
    lemma_returned_projections(lines, contexts, init, ns, schedule);
    let actual = projected_traces(lines, contexts, schedule);
    lemma_equal_reads(mem, after, e);
    assert(grid_events(actual) == seq![e, e]);
    assert(!after.dom().contains(8));
    assert(view.mem.dom().contains(8));
    assert(!grid_completion(mem, view.mem, actual));
}

/// Storing the same bits twice produces two events but no override. Counting
/// Ret in the ideal fold instead would reject this real returned schedule.
proof fn example_terminal_fold(ctx: ThreadContext) {
    hide(spec_step);
    hide(ideal_transfer);
    let store = FlatPtxLine::Inst {
        inst: KernelInst::StGlobalF32 { addr_rd: Reg64 { id: 0 }, val_f: RegF32 { id: 0 } },
    };
    let lines = seq![store, store, FlatPtxLine::Ret];
    let contexts = seq![ctx];
    let ns = seq![2nat];
    let init = ThreadState {
        f: seq![Some(0int)],
        rd: seq![Some(4int)],
        ..spec_initial_state_for_counts(0, 0, 0, 1, 1, Map::empty())
    };
    let first = ThreadState { pc: 1, mem: spec_store_u32_le(init.mem, 4, 0), ..init };
    let end = ThreadState { pc: 2, mem: spec_store_u32_le(first.mem, 4, 0), ..first };
    assert(spec_step(lines, ctx, init) == StepOutcome::Next(first) && spec_step(lines, ctx, first)
        == StepOutcome::Next(end) && spec_step(lines, ctx, end) == StepOutcome::Terminated(end))
        by {
        reveal(spec_step);
    }
    reveal_with_fuel(spec_trace_ends, 3);
    reveal_with_fuel(spec_trace_state_after, 3);
    reveal_with_fuel(spec_collect_trace_events_from, 3);
    assert(isolated_returns(lines, contexts, init, ns));
    assert(spec_isolated_returns(lines, contexts, init, ns));
    let events = spec_collect_trace_events(lines, ctx, init, 2);
    assert(events.len() == 2 && events[0].is_write && events[1].is_write && events[0].bytes
        == events[1].bytes);
    assert(ideal_after(lines, ctx, init, 2) == Some(empty_ideal())) by {
        reveal(ideal_transfer);
        reveal_with_fuel(ideal_after, 3);
        assert(Map::<int, Cut>::empty().remove(4) =~= Map::empty());
    }
    let done = lemma_complete_coherent_schedule(lines, contexts, init, ns);
    let states = spec_projection(done, 0);
    lemma_returned_projections(lines, contexts, init, ns, done);
    let actual = projected_traces(lines, contexts, done);
    assert(actual =~= seq![events]);
    lemma_single_thread(events);
    assert(projected_folds(lines, contexts, done)[0] == Some(empty_ideal()));
    assert(states.len() == 3);
    lemma_visible_ideal_replay(lines, ctx, init, 2, states, states.len());
    assert(local_ideal_after(lines, ctx, states, states.len()) is None);
    let after = lemma_projected_completion(lines, contexts, init, ns, done);
    lemma_projected_ideal_union(lines, contexts, init, ns, done, after);
    assert(projected_ideal_completion(lines, contexts, init, done, after, Map::empty()));
    let invented = Map::empty().insert(4int, Cut::point(0real));
    assert(invented.dom().contains(4));
    assert(!projected_ideal_completion(lines, contexts, init, done, after, invented));
}

} // verus!
