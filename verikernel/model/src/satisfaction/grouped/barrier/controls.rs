//! Two real warp ordinals. These are controls for the service model, not
//! additional instructions or launch admission rules.
use super::service::*;
use super::*;

mod repeated;

verus! {

spec fn example(base: ThreadContext, lines: Seq<FlatPtxLine>) -> Cta {
    Cta {
        lines,
        contexts: Seq::new(
            64,
            |t: int|
                ThreadContext {
                    coords: ThreadCoords {
                        tid_x: t as u32,
                        lane_id: (t % 32) as u32,
                        ..single_thread_coords()
                    },
                    ..base
                },
        ),
        init: spec_initial_state_for_counts(1, 0, 1, 0, 0, Map::empty()),
        warps: 2,
        // A stalling response even on non-work: if accidentally dispatched
        // it would suppress arrival, ordinary execution, faults or return.
        work: |_: int, x: Local| Some(x.group.warp),
    }
}

proof fn geometry(base: ThreadContext, lines: Seq<FlatPtxLine>)
    ensures
        fixed(example(base, lines)),
        !fixed(Cta { contexts: example(base, lines).contexts.take(32), ..example(base, lines) }),
{
    let b = example(base, lines);
    assert forall|g: int| 0 <= g < 2 implies rounds::participants(
        #[trigger] members(b.contexts, g),
    ) by {
        let c = members(b.contexts, g);
        assert forall|l: int| 0 <= l < 32 implies {
            &&& (#[trigger] c[l]).coords.tid_x == g * 32 + l
            &&& c[l].coords.lane_id == l
        } by {
            assert(c[l] == b.contexts[g * 32 + l]);
        }
    }
}

// Both slices contain 32 lanes, but neither a duplicate ordinal nor a
// warp from a different block may stand in for the expected second warp.
proof fn foreign_or_duplicate(base: ThreadContext, lines: Seq<FlatPtxLine>) {
    let b = example(base, lines);
    let duplicate = Cta { contexts: Seq::new(64, |t: int| b.contexts[t % 32]), ..b };
    let mixed = Cta {
        contexts: Seq::new(
            64,
            |t: int|
                {
                    let c = b.contexts[t];
                    ThreadContext {
                        coords: ThreadCoords { cta_x: (t / 32) as u32, ncta_x: 2, ..c.coords },
                        ..c
                    }
                },
        ),
        ..b
    };
    assert(members(duplicate.contexts, 1)[0].coords.tid_x == 0);
    assert(!fixed(duplicate));
    assert(members(mixed.contexts, 1)[0].coords.cta_x != mixed.contexts[0].coords.cta_x);
    assert(!fixed(mixed));
}

// Fault freedom is a result for balanced paths, never a filter on service.
proof fn faulting_fetch(base: ThreadContext) {
    hide(spec_exec_inst);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(shuffle::ideal_shuffle_step);
    let lines = Seq::<FlatPtxLine>::empty();
    let b = example(base, lines);
    geometry(base, lines);
    let s = Seq::<int>::empty();
    lemma_extend(b, s, 1);
    let x = run(b, s)[1];
    let c = members(b.contexts, 1);
    assert(spec_step(lines, c[0], x.group.warp.threads[0]) is Faulted);
    assert(!terminal(lines, c, x.group.warp));
    assert forall|w: WarpState| !(#[trigger] advances(lines, c, x.group, w)) by {
        if rounds::ordinary(lines, c, 0, x.group.warp, w) {
            assert(spec_step(lines, c[0], x.group.warp.threads[0]) is Next);
        }
    }
    assert(run(b, s.push(1))[1].group.status is Fault);
}

// A work fetch in lane zero cannot hide a peer's barrier, even with
// a supplied response. The mixed snapshot faults without logging a visit.
proof fn mixed_barrier(base: ThreadContext) {
    hide(attempt);
    let lines = seq![
        FlatPtxLine::Inst { inst: KernelInst::SmemBase { dst_r: Reg32 { id: 0 }, region_id: 0 } },
        FlatPtxLine::Inst { inst: KernelInst::BarSync },
    ];
    let b = example(base, lines);
    geometry(base, lines);
    let x = start(b.init);
    assert(at_work(b, 0, x));
    let w = x.group.warp;
    let warp = WarpState { threads: w.threads.update(31, spec_with_pc(b.init, 1)), ..w };
    let mixed = Local { group: Group { warp, ..x.group }, ..x };
    assert((b.work)(0, mixed) is Some);
    assert(!at_barrier(lines, members(b.contexts, 0), warp));
    lemma_no_bypass(b, 0, mixed, 31);
    assert(step(b, 0, mixed).group.status is Fault);
    assert(step(b, 0, mixed).visits.len() == 0);
}

// Both warps reach exactly the same local. A response for 0 is available
// before release, but cannot run. After release, 1 must use its own None.
proof fn blocked_and_faulting_work(base: ThreadContext) {
    hide(attempt);
    let lines = seq![
        FlatPtxLine::Inst { inst: KernelInst::BarSync },
        FlatPtxLine::Inst { inst: KernelInst::SmemBase { dst_r: Reg32 { id: 0 }, region_id: 0 } },
    ];
    geometry(base, lines);
    let b = Cta {
        work: |g: int, x: Local|
            if g == 0 && x.group.round == 1 && x.visits == seq![0nat] {
                Some(x.group.warp)
            } else {
                None
            },
        ..example(base, lines)
    };
    let e = Seq::<int>::empty();
    let x = start(b.init);
    lemma_arrival(b, 0, x);
    lemma_arrival(b, 1, x);
    let y = step(b, 0, x);
    assert(y == step(b, 1, x));
    assert(at_work(b, 0, y) && (b.work)(0, y) is Some);
    lemma_extend(b, e, 0);
    let s = e.push(0);
    lemma_waiting(b, run(b, s), 0, 0, 1);
    assert(s.push(0).drop_last() =~= s);
    assert(!admissible(b, s.push(0)) && run(b, s.push(0)) == run(b, s));
    lemma_extend(b, s, 1);
    let both = s.push(1);
    assert(run(b, both)[0] == y && run(b, both)[1] == y);
    assert(eligible(b, run(b, both), 0) && eligible(b, run(b, both), 1));
    lemma_external(b, 0, y);
    lemma_external(b, 1, y);
    lemma_extend(b, both, 0);
    lemma_extend(b, both, 1);
    assert(run(b, both.push(0))[0].group.round == 2);
    let t = both.push(1);
    assert(run(b, t)[1] == (Local { group: Group { status: Status::Fault, ..y.group }, ..y }));
    assert(!eligible(b, run(b, t), 1));
    assert forall|ps: Seq<Seq<Local>>| !(#[trigger] balanced(b, ps)) by {
        if balanced(b, ps) {
            service::lemma_services(b, ps, t);
            assert(tracks(ps[1], run(b, t)[1]));
        }
    }
}

// Omitting ordinal 1 leaves it enabled and blocks even the Ret of 0.
// Indefinite stuttering here violates aggregate service, not safety.
proof fn starvation(base: ThreadContext) {
    hide(attempt);
    hide(spec_exec_inst);
    let lines = seq![FlatPtxLine::Inst { inst: KernelInst::BarSync }, FlatPtxLine::Ret];
    let b = example(base, lines);
    geometry(base, lines);
    let e = Seq::<int>::empty();
    let x = start(b.init);
    let y = step(b, 0, x);
    let paths = seq![seq![x, y], seq![x, y]];
    assert forall|g: int| 0 <= g < 2 implies executable(b, g, #[trigger] paths[g]) by {
        let c = members(b.contexts, g);
        assert(at_barrier(lines, c, x.group.warp));
        lemma_arrival(b, g, x);
        assert(y == step(b, g, x));
        assert(terminal(lines, c, y.group.warp));
        lemma_ret(b, g, y);
        assert(step(b, g, y).group.status is Retired);
    }
    assert(balanced(b, paths));
    lemma_extend(b, e, 0);
    let s = e.push(0);
    let xs = run(b, s);
    assert(xs[1] == x && xs[0] == y);
    assert(xs[0].visits == seq![0nat]);
    lemma_waiting(b, xs, 0, 0, 1);
    assert(!admissible(b, s.push(0))) by {
        assert(s.push(0).drop_last() =~= s);
    }
    assert(eligible(b, xs, 1));
    let stalled = |_: nat| s;
    assert(!serviced(b, stalled)) by {
        assert(eligible(b, run(b, stalled(0)), 1));
    }
    lemma_extend(b, s, 1);
    let both = s.push(1);
    assert(released(b, run(b, both), 0, 0));
    let done = lemma_continuation(b, paths, both);
    reveal_with_fuel(spec_service_bound, 3);
    assert(done.len() == 4);
    assert(done.take(2) == both);
    lemma_before(b, done, 2);
    assert(run(b, both)[done[2]].visits.len() == 1);
    let i = lemma_release_order(b, done, 2, 0, 1);
    assert(i == 1);
}

} // verus!
