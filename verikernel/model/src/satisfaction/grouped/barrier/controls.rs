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
    let y = step(lines, members(b.contexts, 0), x);
    let paths = seq![seq![x, y], seq![x, y]];
    assert forall|g: int| 0 <= g < 2 implies executable(b, g, #[trigger] paths[g]) by {
        let c = members(b.contexts, g);
        assert(at_barrier(lines, c, x.group.warp));
        lemma_arrival(lines, c, x);
        assert(y == step(lines, c, x));
        assert(terminal(lines, c, y.group.warp));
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
