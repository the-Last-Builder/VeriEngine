//! Verified proof lemmas for `satisfaction_grouped` declarative specifications.
pub use super::satisfaction_grouped_work::{work, work_choices, work_frame};

pub mod barrier {
    use crate::model_proofs::operational::core::*;
    use crate::model_proofs::satisfaction_grid::joint::*;
    use verikernel_model::dispatch::*;
    use verikernel_model::effects::element::ownership as cells;
    use verikernel_model::effects::*;
    use verikernel_model::geometry::*;
    use verikernel_model::global_effects::*;
    use verikernel_model::hardware::*;
    use verikernel_model::ideal::grid::*;
    use verikernel_model::ideal::*;
    use verikernel_model::interference::*;
    use verikernel_model::ir::*;
    use verikernel_model::launch::CoreLaunch;
    use verikernel_model::launch::CoreParamKind;
    use verikernel_model::launch::DimExpr;
    use verikernel_model::machine::*;
    use verikernel_model::operational::*;
    use verikernel_model::satisfaction::grid::joint;
    use verikernel_model::satisfaction::grid::joint::*;
    use verikernel_model::satisfaction::grid::*;
    use verikernel_model::satisfaction::grouped::barrier::*;
    use verikernel_model::satisfaction::grouped::*;
    use verikernel_model::satisfaction::*;
    use verikernel_model::warp::rounds;
    use verikernel_model::warp::rounds::WarpState;
    use verikernel_model::warp::shuffle;
    use verimath_model::analysis::Cut;
    use verimath_model::opspec::expr::*;
    use verimath_model::opspec::semantics::*;
    use verimath_model::opspec::tensor::*;
    use verimath_model::opspec::value::*;
    use verimath_model::opspec::Access;
    use verimath_model::opspec::Expr;
    use verimath_model::opspec::Mode;
    use verimath_model::opspec::OpSpec;
    use verimath_model::opspec::Storage;
    use verimath_model::opspec::TolerancePolicy;
    use verimath_model::opspec::ToleranceScale;
    use verimath_model::CoreDy;
    use vstd::arithmetic::div_mod::*;
    use vstd::arithmetic::mul::*;
    use vstd::arithmetic::power2::*;
    use vstd::prelude::*;

    verus! {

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
    crate::model_proofs::geometry::core::lemma_grid_index(l, cta, (n - 1) as nat);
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
        crate::model_proofs::geometry::core::lemma_grid_index(l, cta, t as nat);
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

} // verus!
}

pub mod phase {
    use verikernel_model::ir::*;
    use verikernel_model::launch::placement;
    use verikernel_model::launch::placement::Placement;
    use verikernel_model::launch::*;
    use verikernel_model::machine::*;
    use verikernel_model::operational::*;
    use verikernel_model::satisfaction::grouped::barrier::transaction::phase::*;
    use verikernel_model::satisfaction::grouped::barrier::transaction::*;
    use verikernel_model::warp::matrix::SharedRange;
    use vstd::prelude::*;

    verus! {

pub proof fn lemma_change(b: Phase, d: Change, t: Phase)
    requires
        change(b, d) == Some(t),
    ensures
        valid(b),
        valid(t),
        b.address == t.address,
        b.expected == t.expected,
        b.generation <= t.generation <= b.generation + 1,
        b.generation < t.generation ==> t.pending == t.expected && t.debt == 0 && !t.observed,
        d is Complete ==> b.pending == 0 || b.generation == t.generation && t.pending == b.pending,
{
}

} // verus!
}

pub mod phase_balance {
    use crate::model_proofs::satisfaction_grouped::phase::*;
    use verikernel_model::ir::*;
    use verikernel_model::launch::placement;
    use verikernel_model::launch::placement::Placement;
    use verikernel_model::launch::*;
    use verikernel_model::machine::*;
    use verikernel_model::operational::*;
    use verikernel_model::satisfaction::grouped::barrier::transaction::phase::balance::*;
    use verikernel_model::satisfaction::grouped::barrier::transaction::phase::*;
    use verikernel_model::satisfaction::grouped::barrier::transaction::*;
    use verikernel_model::warp::matrix::SharedRange;
    use vstd::prelude::*;

    verus! {

pub proof fn lemma_prefix(b: Phase, r: Remaining, d: Change, t: Remaining) -> (out: Phase)
    requires
        pending(b, r),
        consumes(r, d, t),
    ensures
        change(b, d) == Some(out),
        valid(out),
        out.address == b.address && out.expected == b.expected,
        t.arrivals + t.credit < r.arrivals + r.credit,
        if empty(t) {
            &&& out.generation == b.generation + 1
            &&& out.pending == b.expected && out.debt == 0 && !out.observed
        } else {
            &&& out.generation == b.generation
            &&& pending(out, t)
        },
{
    assert(in_range(t.credit - t.expect));
    assert(empty(t) <==> t.arrivals == 0 && t.credit == t.expect);
    assert(change(b, d) is Some);
    let out = change(b, d)->Some_0;
    lemma_change(b, d, out);
    out
}

/// The phase cannot advance at any proper prefix. Finite completion follows
/// when the outstanding work is served; this does not assume a fair device.
pub proof fn lemma_schedule(b: Phase, r: Remaining, steps: Seq<Change>) -> (out: Phase)
    requires
        pending(b, r),
        schedule(r, steps),
    ensures
        steps.len() > 0,
        execute(b, steps) == Some(out),
        out == (Phase {
            generation: b.generation + 1,
            pending: b.expected,
            debt: 0,
            observed: false,
            ..b
        }),
        forall|i: int|
            0 <= i < steps.len() ==> {
                let pre = #[trigger] execute(b, steps.take(i));
                &&& pre is Some && pre->Some_0.generation == b.generation
                &&& valid(pre->Some_0)
            },
    decreases steps.len(),
{
    assert(!empty(r));
    assert(steps.len() > 0);
    let rest = steps.drop_first();
    let t = choose|t: Remaining| #[trigger] consumes(r, steps[0], t) && schedule(t, rest);
    let next = lemma_prefix(b, r, steps[0], t);
    let out = if empty(t) {
        if rest.len() > 0 {
            let u = choose|u: Remaining| #[trigger]
                consumes(t, rest[0], u) && schedule(u, rest.drop_first());
            assert(false);
        }
        assert(execute(next, rest) == Some(next));
        next
    } else {
        lemma_schedule(next, t, rest)
    };
    assert(steps.drop_first() == rest);
    assert(execute(b, steps) == execute(next, rest));
    assert forall|i: int| 0 <= i < steps.len() implies {
        let pre = #[trigger] execute(b, steps.take(i));
        &&& pre is Some && pre->Some_0.generation == b.generation
        &&& valid(pre->Some_0)
    } by {
        if i > 0 {
            assert(steps.take(i)[0] == steps[0]);
            assert(steps.take(i).drop_first() =~= rest.take(i - 1));
            assert(execute(next, rest.take(i - 1)) is Some);
        }
    }
    out
}

} // verus!
}

pub mod publication {
    use crate::model_proofs::warp_matrix::matrix::*;
    use verikernel_model::ir::*;
    use verikernel_model::operational::*;
    use verikernel_model::satisfaction::grouped::publication::*;
    use verikernel_model::warp::matrix::*;
    use verikernel_model::warp::rounds::WarpState;
    use verimath_model::analysis::Cut;
    use vstd::prelude::*;

    verus! {

/// The callee supplies the companion ideal transfer. Its initialized
/// written halves are paired with the physical halves at the same keys.
pub proof fn lemma_record(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    range: SharedRange,
    pre: WarpState,
    shared: Map<int, u16>,
    out: Transfer,
    exact: Map<int, Cut>,
    k: nat,
)
    requires
        matrix_step(lines, contexts, range, pre, shared) == Some(out),
        out.writes.subset_of(exact.dom()),
    ensures
        ({
            let t = record(k, out, exact);
            let inst = lines[pre.threads[0].pc as int]->Inst_inst;
            &&& (t.reads, t.writes.dom()) == footprint_at(inst, pre)
            &&& t.reads.subset_of(shared.dom())
            &&& forall|a: int| #[trigger]
                t.writes.dom().contains(a) ==> {
                    &&& 0 <= a && a % 2 == 0 && a + 2 <= 4294967296
                    &&& out.shared.get(a) == Some(t.writes[a].0)
                    &&& exact.get(a) == Some(t.writes[a].1)
                }
        }),
{
    match lines[pre.threads[0].pc as int] {
        FlatPtxLine::Inst { inst: KernelInst::StMatrixX4B16 { addr_r, vals_r4, trans } } => {
            lemma_store_frame(lines, contexts, range, pre, shared, out, addr_r, vals_r4, trans);
            assert forall|a: int| #[trigger]
                record(k, out, exact).writes.dom().contains(a) implies {
                &&& 0 <= a && a % 2 == 0 && a + 2 <= 4294967296
                &&& out.shared.get(a) == Some(record(k, out, exact).writes[a].0)
                &&& exact.get(a) == Some(record(k, out, exact).writes[a].1)
            } by {
                assert(out.shared.dom().contains(a));
            }
        },
        _ => {},
    }
}

pub proof fn lemma_add(events: Map<Issue, Access>, i: Issue, e: Access)
    requires
        separated(events),
        !events.dom().contains(i),
        clear(events, e.generation, e.reads, e.writes.dom()),
    ensures
        separated(events.insert(i, e)),
{
    let next = events.insert(i, e);
    assert forall|x: Issue, y: Issue|
        #![trigger next[x], next[y]]
        x != y && next.dom().contains(x) && next.dom().contains(y) && next[x].generation
            == next[y].generation implies compatible(
        next[x].reads,
        next[x].writes.dom(),
        next[y],
    ) by {
        if i == y {
            assert(compatible(e.reads, e.writes.dom(), events[x]));
            assert forall|a: int| #[trigger]
                events[x].writes.dom().contains(a) implies !e.reads.contains(a)
                && !e.writes.dom().contains(a) by {
                if e.reads.contains(a) || e.writes.dom().contains(a) {
                    assert(!events[x].writes.dom().contains(a));
                }
            }
            assert forall|a: int| #[trigger]
                events[x].reads.contains(a) implies !e.writes.dom().contains(a) by {
                if e.writes.dom().contains(a) {
                    assert(!events[x].reads.contains(a));
                }
            }
        }
    }
}

pub proof fn lemma_source(events: Map<Issue, Access>, k: nat, a: int)
    requires
        separated(events),
    ensures
        match source(events, k, a) {
            Some(i) => latest(events, k, a, i),
            None => forall|j: Issue|
                events.dom().contains(j) && (#[trigger] events[j]).writes.dom().contains(a)
                    ==> events[j].generation >= k,
        },
    decreases k,
{
    if k != 0 {
        let h = (k - 1) as nat;
        if exists|i: Issue| #[trigger] writer(events, i, h, a) {
            let i = choose|i: Issue| #[trigger] writer(events, i, h, a);
            assert forall|j: Issue|
                events.dom().contains(j) && (#[trigger] events[j]).writes.dom().contains(a)
                    && events[j].generation < k && j != i implies events[j].generation
                < events[i].generation by {
                if events[j].generation == h {
                    assert(compatible(events[i].reads, events[i].writes.dom(), events[j]));
                    assert(events[i].writes.dom().contains(a));
                }
            }
        } else {
            lemma_source(events, h, a);
            assert forall|j: Issue|
                events.dom().contains(j) && (#[trigger] events[j]).writes.dom().contains(a)
                    && events[j].generation < k implies events[j].generation < h by {
                assert(!writer(events, j, h, a));
            }
        }
    }
}

/// Two prefixes may contain different subsets of outstanding work. If
/// they agree through the last release, both select the identical dynamic
/// producer, not just equal bits or matching slot parity.
pub proof fn lemma_independent(xs: Map<Issue, Access>, ys: Map<Issue, Access>, k: nat, a: int)
    requires
        separated(xs),
        separated(ys),
        earlier(xs, ys, k),
        earlier(ys, xs, k),
    ensures
        source(xs, k, a) == source(ys, k, a),
        source(xs, k, a) is Some ==> ({
            let i = source(xs, k, a)->Some_0;
            xs.dom().contains(i) && ys.dom().contains(i) && xs[i] == ys[i]
        }),
{
    lemma_source(xs, k, a);
    lemma_source(ys, k, a);
    if let Some(i) = source(xs, k, a) {
        assert(ys.get(i) == Some(xs[i]));
        assert(ys[i].writes.dom().contains(a));
    }
    if let Some(j) = source(ys, k, a) {
        assert(xs.get(j) == Some(ys[j]));
        assert(xs[j].writes.dom().contains(a));
    }
}

pub proof fn lemma_images(xs: Map<Issue, Access>, ys: Map<Issue, Access>, k: nat)
    requires
        separated(xs),
        separated(ys),
        earlier(xs, ys, k),
        earlier(ys, xs, k),
    ensures
        bits(xs, k) == bits(ys, k),
        ideals(xs, k) == ideals(ys, k),
{
    assert forall|a: int| #[trigger]
        bits(xs, k).dom().contains(a) <==> bits(ys, k).dom().contains(a) by {
        lemma_independent(xs, ys, k, a);
    }
    assert(bits(xs, k).dom() =~= bits(ys, k).dom());
    assert forall|a: int| #[trigger] bits(xs, k).dom().contains(a) implies bits(xs, k)[a] == bits(
        ys,
        k,
    )[a] && ideals(xs, k)[a] == ideals(ys, k)[a] by {
        lemma_independent(xs, ys, k, a);
    }
    assert(bits(xs, k) =~= bits(ys, k));
    assert(ideals(xs, k) =~= ideals(ys, k));
}

} // verus!
}
