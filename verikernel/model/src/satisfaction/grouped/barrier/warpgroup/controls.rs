//! Physical fetch and occurrence controls. The supplied local work callback is
//! deliberately not evidence about register effects or numerical results.
use super::agenda::*;
use super::*;

verus! {

// No reachability premise: a malformed wait in a zero-trip loop is still
// an unsupported line even though the scheduler can identify the opcode.
proof fn skipped_wait(
    s: &verimath_model::opspec::OpSpec,
    p: &crate::ir::KernelProgram,
    l: &crate::launch::CoreLaunch,
    i: int,
)
    requires
        0 <= i < crate::satisfaction::kernel_lines(p).len(),
        crate::satisfaction::kernel_lines(p)[i] == (FlatPtxLine::Inst {
            inst: KernelInst::WgmmaWaitGroup { max_pending: 8 },
        }),
    ensures
        !crate::satisfaction::kernel_satisfies_spec(s, p, l),
{
    let invalid = KernelInst::WgmmaWaitGroup { max_pending: 8 };
    assert(collective(invalid));
    crate::satisfaction::lemma_unsupported_line_excluded(s, p, l, i, invalid);
}

// A dead use still has to describe a legal tile and matching accumulator count.
proof fn skipped_shape(
    s: &verimath_model::opspec::OpSpec,
    p: &crate::ir::KernelProgram,
    l: &crate::launch::CoreLaunch,
    i: int,
    inst: KernelInst,
)
    requires
        0 <= i < crate::satisfaction::kernel_lines(p).len(),
        crate::satisfaction::kernel_lines(p)[i] == (FlatPtxLine::Inst { inst }),
        match inst {
            KernelInst::WgmmaMmaAsyncSsBf16 { n_dim, d_regs, .. }
            | KernelInst::WgmmaMmaAsyncRsBf16 { n_dim, d_regs, .. } => {
                !(8 <= n_dim <= 256 && n_dim % 8 == 0 && d_regs@.len() == n_dim / 2)
            },
            _ => false,
        },
    ensures
        !crate::satisfaction::kernel_satisfies_spec(s, p, l),
{
    assert(collective(inst));
    crate::satisfaction::lemma_unsupported_line_excluded(s, p, l, i, inst);
}

spec fn example(base: ThreadContext) -> Cta {
    Cta {
        lines: seq![FlatPtxLine::Inst { inst: KernelInst::WgmmaFence }, FlatPtxLine::Ret],
        contexts: Seq::new(
            128,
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
        warps: 4,
        work: |_: int, x: Local| Some(x.group.warp),
    }
}

proof fn geometry(base: ThreadContext)
    ensures
        fixed(example(base)),
        forall|g: int|
            0 <= g < 4 ==> #[trigger] together(example(base), g, start(example(base).init)),
{
    let b = example(base);
    assert forall|g: int| 0 <= g < 4 implies rounds::participants(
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
    assert(fixed(b));
    let x = start(b.init);
    assert(rounds::full(x.group.warp));
    assert(crate::warp::warp_ready(b.lines, x.group.warp.threads));
}

proof fn all_or_none(base: ThreadContext) {
    hide(step);
    hide(at_work);
    hide(together);
    hide(fixed);
    geometry(base);
    let b = example(base);
    let s = Seq::<int>::empty();
    let xs = run(b, s);
    assert forall|g: int| 0 <= g < 4 implies together(b, g, #[trigger] xs[g]) by {
        assert(xs[g] == start(b.init));
        assert(together(b, g, start(b.init)));
    }
    assert(ready(b, xs, 0));
    assert(!ready(b, xs, 1));
    assert(!ready(b, xs, 2));
    assert(!ready(b, xs, 3));
    lemma_bundle(b, s, 0, 4);
    let picks = seq![0int];
    progress::lemma_pick(b, s, 0);
    assert(scheduled(b, picks));
    assert(expand(b, picks) =~= seq![0int, 1int, 2int, 3int]) by {
        reveal_with_fuel(append, 5);
    }
    let departed = Local { group: Group { status: Status::Retired, ..xs[3].group }, ..xs[3] };
    let missing = xs.update(3, departed);
    assert(!ready(b, missing, 0)) by {
        assert(!eligible(b, missing, 3));
    }
    let early = xs.update(2, Local { visits: seq![1nat], ..xs[2] });
    assert(!ready(b, early, 0)) by {
        assert(site(early[2]) != site(early[0]));
    }
}

// The last snapshot has no outgoing fetch. Count each preceding fetch
// separately even when neither the release generation nor the PC changes.
proof fn repeated_agendas(b: Cta, x: Local)
    requires
        together(b, 0, x),
        together(b, 1, x),
    ensures
        remaining(b, 0, seq![x, x, x], 0) == seq![site(x), site(x)],
        remaining(b, 1, seq![x, x], 0) == seq![site(x)],
{
    hide(together);
    hide(site);
    let twice = seq![x, x, x];
    let once = seq![x, x];
    assert(remaining(b, 0, twice, 2) == Seq::<Site>::empty());
    assert(remaining(b, 0, twice, 1) =~= seq![site(x)]);
    assert(remaining(b, 0, twice, 0) =~= seq![site(x), site(x)]);
    assert(remaining(b, 1, once, 1) == Seq::<Site>::empty());
    assert(remaining(b, 1, once, 0) =~= seq![site(x)]);
}

proof fn initial_mismatch(b: Cta, paths: Paths)
    requires
        b.warps == 4,
        paths.len() == 4,
        remaining(b, 0, paths[0], 0).len() == 2,
        remaining(b, 1, paths[1], 0).len() == 1,
    ensures
        !agenda::aligned(b, paths, run(b, Seq::empty())),
{
    hide(remaining);
    hide(step);
    hide(eligible);
    let xs = run(b, Seq::empty());
    assert(xs.len() == 4);
    assert(xs[0].group.round == 0 && xs[1].group.round == 0);
    assert(pending(b, paths, xs, 0).len() == 2);
    assert(pending(b, paths, xs, 1).len() == 1);
    if agenda::aligned(b, paths, xs) {
        assert(pending(b, paths, xs, 1) == pending(b, paths, xs, 0));
    }
}

proof fn occurrence_identity(base: ThreadContext) {
    hide(together);
    hide(fixed);
    hide(remaining);
    hide(run);
    hide(agenda::aligned);
    geometry(base);
    let b = example(base);
    let x = start(b.init);
    let twice = seq![x, x, x];
    let once = seq![x, x];
    assert(together(b, 0, x) && together(b, 1, x));
    assert(site(x) == (0nat, 0nat));
    repeated_agendas(b, x);
    assert(remaining(b, 0, twice, 0) =~= seq![(0nat, 0nat), (0nat, 0nat)]);
    assert(remaining(b, 1, once, 0) =~= seq![(0nat, 0nat)]);
    let paths = seq![twice, once, twice, twice];
    let xs = run(b, Seq::empty());
    initial_mismatch(b, paths);
    assert(!agenda::aligned(b, paths, xs));
}

proof fn kinds() {
    assert(collective(KernelInst::WgmmaFence));
    assert(collective(KernelInst::WgmmaCommitGroup));
    assert(collective(KernelInst::WgmmaWaitGroup { max_pending: 1 }));
    assert(!collective(KernelInst::FenceProxyAsyncSharedCta));
    assert(!collective(KernelInst::BarSync));
}

} // verus!
