//! Full-CTA `bar.sync 0` in one fixed x block. Arrival commits the PC;
//! release gates the next service, including a terminal fetch. This supplies
//! order, not shared bytes, asynchronous completion or a visibility policy.
use super::*;
use crate::warp::shuffle;

mod controls;
pub mod service;

verus! {

pub ghost struct Cta {
    pub lines: Seq<FlatPtxLine>,
    pub contexts: Seq<ThreadContext>,
    pub init: ThreadState,
    pub warps: nat,
}

/// The expected width is fixed before any service, not inferred from the
/// warps that happen to show up. Choices remain private to each lane.
pub open spec fn fixed(b: Cta) -> bool {
    &&& 1 <= b.warps <= 32
    &&& b.contexts.len() == b.warps * 32
    &&& forall|g: int|
        0 <= g < b.warps ==> {
            let c = #[trigger] members(b.contexts, g);
            let a = b.contexts[0];
            &&& rounds::participants(c)
            &&& c[0].coords.tid_x == g * 32
            &&& c[0].coords.cta_x == a.coords.cta_x && c[0].coords.cta_y == a.coords.cta_y
            &&& c[0].coords.cta_z == a.coords.cta_z
            &&& c[0].coords.ncta_x == a.coords.ncta_x && c[0].coords.ncta_y == a.coords.ncta_y
            &&& c[0].coords.ncta_z == a.coords.ncta_z
            &&& c[0].target_arch == a.target_arch
            &&& c[0].params_u32 == a.params_u32 && c[0].params_u64 == a.params_u64
        }
}

/// Instantiate with the actual lowering, register file and slice of the grid.
pub proof fn lemma_launch(
    l: &CoreLaunch,
    p: &KernelProgram,
    base: ThreadContext,
    choices: spec_fn(nat, nat) -> int,
    mem: Map<int, int>,
    cta: nat,
) -> (b: Cta)
    requires
        grid_geometry(l),
        l.block[0] % 32 == 0,
        cta < grid_ctas(l),
    ensures
        fixed(b),
        b.lines == kernel_lines(p),
        b.init == spec_initial_state_for_program(p, mem),
        b.warps * 32 == l.block[0],
        forall|t: int|
            0 <= t < l.block[0] ==> {
                let c = #[trigger] b.contexts[t];
                &&& c == grid_context(l, base, (cta * l.block[0] as nat + t) as nat, choices)
                &&& c.coords.cta_x == cta && c.coords.tid_x == t
            },
{
    hide(kernel_lines);
    hide(spec_initial_state_for_program);
    let n = l.block[0] as nat;
    let first = cta * n;
    let all = grid_contexts(l, base, choices);
    crate::geometry::lemma_grid_index(l, cta, (n - 1) as nat);
    let b = Cta {
        lines: kernel_lines(p),
        contexts: all.subrange(first as int, (first + n) as int),
        init: spec_initial_state_for_program(p, mem),
        warps: n / 32,
    };
    assert forall|t: int| 0 <= t < n implies {
        let c = #[trigger] b.contexts[t];
        &&& c == grid_context(l, base, (first + t) as nat, choices)
        &&& c.coords.cta_x == cta && c.coords.tid_x == t
    } by {
        crate::geometry::lemma_grid_index(l, cta, t as nat);
    }
    vstd::arithmetic::mul::lemma_mul_is_associative(cta as int, n as int / 32, 32);
    assert(first == 32 * (cta * (n / 32)));
    assert forall|g: int| 0 <= g < b.warps implies {
        let c = #[trigger] members(b.contexts, g);
        &&& rounds::participants(c)
        &&& c[0] == b.contexts[g * 32]
    } by {
        let global = cta * (n / 32) + g;
        lemma_members(l, base, choices, global);
        assert(members(b.contexts, g) =~= members(all, global));
    }
    b
}

/// One log per physical ordinal. The index is the generation, the entry is
/// the lowered PC. Keeping older entries lets slow and fast warps overlap.
pub ghost struct Local {
    pub group: Group,
    pub visits: Seq<nat>,
}

pub open spec fn start(init: ThreadState) -> Local {
    Local {
        group: Group { round: 0, warp: rounds::start(init), status: Status::Ready },
        visits: Seq::empty(),
    }
}

pub open spec fn at_barrier(lines: Seq<FlatPtxLine>, c: Seq<ThreadContext>, w: WarpState) -> bool {
    &&& rounds::participants(c) && rounds::full(w)
    &&& crate::warp::warp_ready(lines, w.threads)
    &&& lines[w.threads[0].pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync })
}

/// Unpaced local dispatch. Only `run` may select a warp for CTA service.
pub open spec fn step(lines: Seq<FlatPtxLine>, c: Seq<ThreadContext>, x: Local) -> Local {
    let w = x.group.warp;
    if at_barrier(lines, c, w) {
        let threads = Seq::new(32, |l: int| spec_with_pc(w.threads[l], w.threads[l].pc + 1));
        Local {
            group: Group { round: x.group.round + 1, warp: WarpState { threads, ..w }, ..x.group },
            visits: x.visits.push(w.threads[0].pc),
        }
    } else {
        Local { group: attempt(lines, c, x.group), ..x }
    }
}

/// Even one lane fetching BarSync rules out retirement and ordinary work.
/// A partial or otherwise malformed warp cannot bypass the wait as work.
pub proof fn lemma_no_bypass(lines: Seq<FlatPtxLine>, c: Seq<ThreadContext>, x: Local, l: int)
    requires
        rounds::full(x.group.warp) && c.len() == 32,
        0 <= l < 32,
        x.group.warp.threads[l].pc < lines.len(),
        lines[x.group.warp.threads[l].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::BarSync,
        }),
    ensures
        !terminal(lines, c, x.group.warp),
        forall|post: WarpState| !(#[trigger] advances(lines, c, x.group, post)),
        !at_barrier(lines, c, x.group.warp) ==> step(lines, c, x) == (Local {
            group: Group { status: Status::Fault, ..x.group },
            ..x
        }),
{
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(spec_exec_inst);
    let w = x.group.warp;
    lemma_unsupported_inst_faults(KernelInst::BarSync, c[l], w.threads[l]);
    assert(spec_step(lines, c[l], w.threads[l]) is Faulted);
    if shuffle::shuffle_step(lines, w.threads) is Some {
        assert(w.threads[l].pc == w.threads[0].pc);
    }
    assert forall|post: WarpState| !(#[trigger] advances(lines, c, x.group, post)) by {
        if rounds::ordinary(lines, c, x.group.round, w, post) {
            assert(spec_step(lines, c[l], w.threads[l]) is Next);
        }
    }
}

/// Not a scalar instruction or a shuffle. All lanes consume this exact
/// fetch and no choice, register, byte, ideal value or access event changes.
pub proof fn lemma_arrival(lines: Seq<FlatPtxLine>, c: Seq<ThreadContext>, x: Local)
    requires
        x.group.status is Ready,
        at_barrier(lines, c, x.group.warp),
    ensures
        !terminal(lines, c, x.group.warp),
        forall|post: WarpState| !(#[trigger] advances(lines, c, x.group, post)),
        ({
            let w = x.group.warp;
            let y = step(lines, c, x);
            let post = y.group.warp;
            &&& y.group.status is Ready && y.group.round == x.group.round + 1
            &&& y.visits == x.visits.push(w.threads[0].pc)
            &&& rounds::full(post) && post.ideals == w.ideals && post.traces == w.traces
            &&& forall|l: int|
                0 <= l < 32 ==> {
                    let s = w.threads[l];
                    let t = #[trigger] post.threads[l];
                    &&& s.pc == w.threads[0].pc < lines.len()
                    &&& lines[s.pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync })
                    &&& t == spec_with_pc(s, s.pc + 1) && spec_state_well_formed(t)
                    &&& t.scalar_ordinal == s.scalar_ordinal && t.mem == s.mem
                    &&& t.p == s.p && t.h == s.h && t.r == s.r && t.rd == s.rd && t.f == s.f
                }
        }),
{
    hide(attempt);
    hide(terminal);
    hide(advances);
    lemma_no_bypass(lines, c, x, 0);
}

/// Ordinary and shuffle rounds remain the existing physical and ideal
/// transitions. They cannot consume a barrier, nor fabricate an arrival.
pub proof fn lemma_work(lines: Seq<FlatPtxLine>, c: Seq<ThreadContext>, x: Local, w: WarpState)
    requires
        x.group.status is Ready,
        advances(lines, c, x.group, w),
    ensures
        !at_barrier(lines, c, x.group.warp),
        step(lines, c, x) == (Local {
            group: Group { round: x.group.round + 1, warp: w, status: Status::Ready },
            ..x
        }),
{
    hide(spec_exec_inst);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(shuffle::ideal_shuffle_step);
    let pre = x.group.warp;
    if at_barrier(lines, c, pre) {
        lemma_arrival(lines, c, x);
    }
    if shuffle::shuffle_step(lines, pre.threads) is Some {
        lemma_unsupported_inst_faults(
            lines[pre.threads[0].pc as int]->Inst_inst,
            c[0],
            pre.threads[0],
        );
        assert(spec_step(lines, c[0], pre.threads[0]) is Faulted);
    } else {
        assert(spec_step(lines, c[0], pre.threads[0]) is Next);
    }
    assert(!terminal(lines, c, pre));
    let y = attempt(lines, c, x.group).warp;
    assert(advances(lines, c, x.group, y));
    if rounds::ordinary(lines, c, x.group.round, pre, w) {
        assert(rounds::ordinary(lines, c, x.group.round, pre, y));
        assert forall|l: int|
            #![trigger w.threads[l]]
            #![trigger w.ideals[l]]
            #![trigger w.traces[l]]
            0 <= l < 32 implies {
            &&& w.threads[l] == y.threads[l]
            &&& w.ideals[l] == y.ideals[l]
            &&& w.traces[l] == y.traces[l]
        } by {
            assert(spec_step(lines, c[l], pre.threads[l]) is Next);
        }
        assert(w.threads =~= y.threads);
        assert(w.ideals =~= y.ideals);
        assert(w.traces =~= y.traces);
    }
}

/// A rendezvous on reached locals; `lemma_release_order` recovers the
/// underlying service and instruction for each matching visit.
pub open spec fn released(b: Cta, xs: Seq<Local>, k: int, pc: nat) -> bool {
    &&& fixed(b) && xs.len() == b.warps
    &&& 0 <= k
    &&& forall|h: int|
        0 <= h < xs.len() ==> {
            let v = (#[trigger] xs[h]).visits;
            &&& k < v.len() && v[k] == pc
        }
}

/// No path, predicted success, service budget or fairness in enabledness.
/// A malformed fetch may fault, but a waiting warp cannot even attempt it.
pub open spec fn eligible(b: Cta, xs: Seq<Local>, g: int) -> bool {
    &&& fixed(b) && xs.len() == b.warps
    &&& 0 <= g < xs.len() && xs[g].group.status is Ready
    &&& forall|k: int|
        0 <= k < xs[g].visits.len() ==> #[trigger] released(b, xs, k, xs[g].visits[k])
}

pub proof fn lemma_waiting(b: Cta, xs: Seq<Local>, g: int, k: int, h: int)
    requires
        0 <= g < xs.len() && 0 <= h < xs.len(),
        0 <= k < xs[g].visits.len(),
        k >= xs[h].visits.len() || xs[h].visits[k] != xs[g].visits[k],
    ensures
        !released(b, xs, k, xs[g].visits[k]),
        !eligible(b, xs, g),
{
    if eligible(b, xs, g) {
        assert(released(b, xs, k, xs[g].visits[k]));
    }
}

pub open spec fn run(b: Cta, s: Seq<int>) -> Seq<Local>
    decreases s.len(),
{
    if s.len() == 0 {
        Seq::new(b.warps, |_: int| start(b.init))
    } else {
        let xs = run(b, s.drop_last());
        let g = s.last();
        if eligible(b, xs, g) {
            xs.update(g, step(b.lines, members(b.contexts, g), xs[g]))
        } else {
            xs
        }
    }
}

pub open spec fn admissible(b: Cta, s: Seq<int>) -> bool
    decreases s.len(),
{
    if s.len() == 0 {
        fixed(b)
    } else {
        admissible(b, s.drop_last()) && eligible(b, run(b, s.drop_last()), s.last())
    }
}

pub proof fn lemma_extend(b: Cta, s: Seq<int>, g: int)
    requires
        admissible(b, s),
        eligible(b, run(b, s), g),
    ensures
        admissible(b, s.push(g)),
        run(b, s.push(g)) == run(b, s).update(
            g,
            step(b.lines, members(b.contexts, g), run(b, s)[g]),
        ),
{
    hide(step);
    assert(s.push(g).drop_last() =~= s);
}

pub proof fn lemma_before(b: Cta, s: Seq<int>, j: int)
    requires
        admissible(b, s),
        0 <= j < s.len(),
    ensures
        admissible(b, s.take(j)),
        eligible(b, run(b, s.take(j)), s[j]),
    decreases s.len(),
{
    hide(run);
    if j < s.len() - 1 {
        lemma_before(b, s.drop_last(), j);
        assert(s.drop_last().take(j) =~= s.take(j));
    } else {
        assert(s.take(j) =~= s.drop_last());
    }
}

proof fn lemma_origin(b: Cta, s: Seq<int>, h: int, k: int) -> (i: int)
    requires
        admissible(b, s),
        0 <= h < b.warps,
        0 <= k < run(b, s)[h].visits.len(),
    ensures
        0 <= i < s.len() && s[i] == h,
        ({
            let x = run(b, s.take(i))[h];
            &&& x.visits.len() == k
            &&& at_barrier(b.lines, members(b.contexts, h), x.group.warp)
            &&& x.group.warp.threads[0].pc == run(b, s)[h].visits[k]
        }),
    decreases s.len(),
{
    hide(attempt);
    hide(at_barrier);
    hide(fixed);
    assert(s.len() > 0);
    let prior = s.drop_last();
    let x = run(b, prior)[h];
    if k < x.visits.len() {
        let i = lemma_origin(b, prior, h, k);
        assert(prior.take(i) =~= s.take(i));
        i
    } else {
        assert(s.take(s.len() - 1) =~= prior);
        s.len() - 1
    }
}

/// For any post-barrier service j (including a fault or Ret), recover a
/// strictly earlier actual arrival of *each* ordinal h at that generation.
/// No balanced reference traces or eventual service are needed for order.
pub proof fn lemma_release_order(b: Cta, s: Seq<int>, j: int, k: int, h: int) -> (i: int)
    requires
        admissible(b, s),
        0 <= j < s.len(),
        0 <= h < b.warps,
        0 <= k < run(b, s.take(j))[s[j]].visits.len(),
    ensures
        0 <= i < j && s[i] == h,
        ({
            let before = run(b, s.take(j));
            let pc = before[s[j]].visits[k];
            let x = run(b, s.take(i))[h];
            &&& released(b, before, k, pc)
            &&& eligible(b, run(b, s.take(i)), h)
            &&& x.visits.len() == k && x.group.warp.threads[0].pc == pc
            &&& at_barrier(b.lines, members(b.contexts, h), x.group.warp)
            &&& run(b, s.take(i + 1))[h] == step(b.lines, members(b.contexts, h), x)
        }),
{
    hide(step);
    hide(run);
    hide(fixed);
    hide(at_barrier);
    lemma_before(b, s, j);
    let xs = run(b, s.take(j));
    assert(released(b, xs, k, xs[s[j]].visits[k]));
    let i = lemma_origin(b, s.take(j), h, k);
    assert(s.take(j).take(i) =~= s.take(i));
    lemma_before(b, s, i);
    lemma_extend(b, s.take(i), h);
    assert(s.take(i).push(h) =~= s.take(i + 1));
    i
}

} // verus!
