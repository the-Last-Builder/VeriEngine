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
    /// A local response for the fetched work instruction, not evidence of
    /// its physical legality. The consumer must justify the returned warp.
    pub work: spec_fn(int, Local) -> Option<WarpState>,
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
    work: spec_fn(int, Local) -> Option<WarpState>,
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
        b.work == work,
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
        work,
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

/// Only the selected physical warp's uniform, well-formed fetch can
/// request a response. This says nothing about operands or memory views.
pub open spec fn at_work(b: Cta, g: int, x: Local) -> bool {
    let w = x.group.warp;
    &&& fixed(b) && 0 <= g < b.warps && x.group.status is Ready
    &&& rounds::full(w) && crate::warp::warp_ready(b.lines, w.threads)
    &&& match b.lines[w.threads[0].pc as int] {
        FlatPtxLine::Inst { inst } => {
            inst is SmemBase || inst is CvtRnBf16x2F32 || inst is LdMatrixX4B16
                || inst is StMatrixX4B16 || inst is MmaSyncBf16M16N8K16
        },
        _ => false,
    }
}

/// Unpaced local dispatch. Only `run` may select a warp for CTA service.
pub open spec fn step(b: Cta, g: int, x: Local) -> Local {
    let lines = b.lines;
    let c = members(b.contexts, g);
    let w = x.group.warp;
    if at_barrier(lines, c, w) {
        let threads = Seq::new(32, |l: int| spec_with_pc(w.threads[l], w.threads[l].pc + 1));
        Local {
            group: Group { round: x.group.round + 1, warp: WarpState { threads, ..w }, ..x.group },
            visits: x.visits.push(w.threads[0].pc),
        }
    } else if at_work(b, g, x) {
        let group = match (b.work)(g, x) {
            Some(warp) => Group { round: x.group.round + 1, warp, ..x.group },
            None => Group { status: Status::Fault, ..x.group },
        };
        Local { group, ..x }
    } else {
        Local { group: attempt(lines, c, x.group), ..x }
    }
}

/// Even one lane fetching BarSync rules out retirement and ordinary work.
/// A partial or otherwise malformed warp cannot bypass the wait as work.
pub proof fn lemma_no_bypass(b: Cta, g: int, x: Local, l: int)
    requires
        rounds::full(x.group.warp) && members(b.contexts, g).len() == 32,
        0 <= l < 32,
        x.group.warp.threads[l].pc < b.lines.len(),
        b.lines[x.group.warp.threads[l].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::BarSync,
        }),
    ensures
        !at_work(b, g, x),
        !terminal(b.lines, members(b.contexts, g), x.group.warp),
        forall|post: WarpState|
            !(#[trigger] advances(b.lines, members(b.contexts, g), x.group, post)),
        !at_barrier(b.lines, members(b.contexts, g), x.group.warp) ==> step(b, g, x) == (Local {
            group: Group { status: Status::Fault, ..x.group },
            ..x
        }),
{
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(spec_exec_inst);
    let lines = b.lines;
    let c = members(b.contexts, g);
    let w = x.group.warp;
    lemma_unsupported_inst_faults(KernelInst::BarSync, c[l], w.threads[l]);
    assert(spec_step(lines, c[l], w.threads[l]) is Faulted);
    if at_work(b, g, x) || shuffle::shuffle_step(lines, w.threads) is Some {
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
pub proof fn lemma_arrival(b: Cta, g: int, x: Local)
    requires
        x.group.status is Ready,
        at_barrier(b.lines, members(b.contexts, g), x.group.warp),
    ensures
        !at_work(b, g, x),
        !terminal(b.lines, members(b.contexts, g), x.group.warp),
        forall|post: WarpState|
            !(#[trigger] advances(b.lines, members(b.contexts, g), x.group, post)),
        ({
            let lines = b.lines;
            let w = x.group.warp;
            let y = step(b, g, x);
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
    lemma_no_bypass(b, g, x, 0);
}

/// Responses can supply only the next snapshot, never service accounting,
/// history, a retry or an alternative to a scalar or shuffle round.
pub proof fn lemma_external(b: Cta, g: int, x: Local)
    requires
        at_work(b, g, x),
    ensures
        !at_barrier(b.lines, members(b.contexts, g), x.group.warp),
        !terminal(b.lines, members(b.contexts, g), x.group.warp),
        forall|post: WarpState|
            !(#[trigger] advances(b.lines, members(b.contexts, g), x.group, post)),
        step(b, g, x).visits == x.visits,
        step(b, g, x).group == match (b.work)(g, x) {
            Some(warp) => Group { round: x.group.round + 1, warp, status: Status::Ready },
            None => Group { status: Status::Fault, ..x.group },
        },
{
    hide(attempt);
    hide(spec_exec_inst);
    hide(ideal_step);
    hide(spec_step_mem_event);
    let c = members(b.contexts, g);
    let w = x.group.warp;
    let s = w.threads[0];
    lemma_unsupported_inst_faults(b.lines[s.pc as int]->Inst_inst, c[0], s);
    assert(spec_step(b.lines, c[0], s) is Faulted);
    assert forall|post: WarpState| !(#[trigger] advances(b.lines, c, x.group, post)) by {
        if rounds::ordinary(b.lines, c, x.group.round, w, post) {
            assert(spec_step(b.lines, c[0], s) is Next);
        }
    }
}

pub proof fn lemma_ret(b: Cta, g: int, x: Local)
    requires
        terminal(b.lines, members(b.contexts, g), x.group.warp),
    ensures
        !at_work(b, g, x),
        step(b, g, x) == (Local { group: Group { status: Status::Retired, ..x.group }, ..x }),
{
    hide(advances);
    hide(spec_exec_inst);
    let s = x.group.warp.threads[0];
    assert(spec_step(b.lines, members(b.contexts, g)[0], s) is Terminated);
    assert(b.lines[s.pc as int] is Ret);
}

/// Ordinary and shuffle rounds remain the existing physical and ideal
/// transitions. They cannot consume a barrier, nor fabricate an arrival.
pub proof fn lemma_work(b: Cta, g: int, x: Local, w: WarpState)
    requires
        x.group.status is Ready,
        advances(b.lines, members(b.contexts, g), x.group, w),
    ensures
        !at_work(b, g, x),
        !at_barrier(b.lines, members(b.contexts, g), x.group.warp),
        step(b, g, x) == (Local {
            group: Group { round: x.group.round + 1, warp: w, status: Status::Ready },
            ..x
        }),
{
    hide(spec_exec_inst);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(shuffle::ideal_shuffle_step);
    let lines = b.lines;
    let c = members(b.contexts, g);
    let pre = x.group.warp;
    if at_barrier(lines, c, pre) {
        lemma_arrival(b, g, x);
    }
    if at_work(b, g, x) {
        lemma_external(b, g, x);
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
            xs.update(g, step(b, g, xs[g]))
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
        run(b, s.push(g)) == run(b, s).update(g, step(b, g, run(b, s)[g])),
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
    hide(at_work);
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
            &&& run(b, s.take(i + 1))[h] == step(b, h, x)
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
