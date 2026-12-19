//! A post-publication branch, a contiguous elected copy/arrival, and the
//! common join. No payment, successful polling or endpoint state is an input.
use super::*;
use crate::{
    satisfaction::grouped::{
        self, barrier,
        realization::{
            dispatch::{self, run},
            packet,
        },
    },
    warp::{self, rounds},
};
use publication::{
    producer::arm::{self, Arm},
    wait::Cut,
};

pub mod reentry;
pub mod service;

verus! {

/// The prefix here stops at the guard, before choosing the load PC.
pub open spec fn load(pre: Fetch, d: Arm) -> Fetch {
    Fetch { live: d.next(pre.live, pre.warp, pre.lane), prefix: pre.prefix.push(pre.warp), ..pre }
}

pub open spec fn guard(g: Projection, pre: Fetch, d: Arm) -> bool {
    let w = pre.publication;
    let x = pre.warp;
    &&& w.cta.lines == g.lines && w.init.phase == g.initial && g.initial.expected == 1
    &&& publication::available(&g.launch, g.placement, w, pre.prefix, pre.live, x, pre.lane)
    &&& pre.live.views[x].len() == 32
    &&& d.join == d.header + 3 && d.at(g.lines, pre.live.xs[x].group.warp, pre.lane, d.header)
}

/// The copy, expect_tx and wait operands are all read from the very
/// same register files. The two instruction fetches differ only in PC.
pub open spec fn operands(g: Projection, pre: Fetch, d: Arm, q: Request) -> bool {
    let s = pre.thread();
    let l = &g.launch;
    let p = g.placement;
    let inst = g.lines[d.header as int + 2];
    &&& tile::request(
        &g.op,
        &g.inp,
        l,
        g.binding,
        p,
        g.lines,
        pre.ctx(),
        spec_with_pc(s, d.header + 1),
    ) == Some(q)
    &&& q.barrier == Some(g.initial.address)
    &&& inst is Inst && phase::arrival(
        l,
        p,
        spec_with_pc(s, d.header + 2),
        inst->Inst_inst,
        g.initial.address,
    ) == Some(Change::Arrive(q.bytes() as u32))
    &&& wait_layout(g.lines, d.join + 1)
    &&& forall|a: int|
        0 <= a < 32 ==> {
            let t = #[trigger] pre.live.xs[pre.warp].group.warp.threads[a];
            let i = g.lines[d.join as int + 2]->Inst_inst;
            &&& i->MbarrierWaitParity_pred.id < t.p.len()
            &&& resolve_target(l, p, t, i->MbarrierWaitParity_target) == Some(g.initial.address)
            &&& resolve_parity(t, i->MbarrierWaitParity_parity) == Some(0)
        }
}

proof fn branch(g: Projection, pre: Fetch, d: Arm)
    requires
        guard(g, pre, d),
    ensures
        ({
            let w = pre.publication;
            let b = w.cta;
            let a = load(pre, d);
            let x = pre.warp;
            let y = a.live;
            &&& dispatch::apply(&g.launch, g.placement, b, w.choices, pre.live, x) == Some(y)
            &&& publication::available(&g.launch, g.placement, w, a.prefix, y, x, a.lane)
            &&& producer::attached(&g.launch, b) && dispatch::coherent(y)
            &&& d.at(g.lines, y.xs[x].group.warp, a.lane, d.header + 1)
            &&& y.xs[x].group.round == pre.live.xs[x].group.round + 1 && y.xs[x].visits
                == pre.live.xs[x].visits
            &&& y.views == pre.live.views && y.seen == pre.live.seen
            &&& y.xs[x].group.warp.ideals == pre.live.xs[x].group.warp.ideals
            &&& y.xs[x].group.warp.traces == pre.live.xs[x].group.warp.traces
            &&& forall|j: int| 0 <= j < b.warps && j != x ==> #[trigger] y.xs[j] == pre.live.xs[j]
        }),
{
    hide(dispatch::apply);
    hide(dispatch::coherent);
    hide(arm::waiting);
    hide(packet::service);
    hide(issue::issue);
    hide(spec_step);
    reveal(publication::available);
    let l = &g.launch;
    let p = g.placement;
    let w = pre.publication;
    let b = w.cta;
    let x = pre.warp;
    let a = load(pre, d);
    publication::lemma_published(l, p, w);
    publication::frame::lemma_prefix(l, p, w, w.after, pre.prefix, pre.live, 0, x);
    producer::lemma_frame(l, b, w.before, w.warp, w.lane, w.initialized, w.lane);
    assert(producer::attached(l, b));
    arm::lemma_step(l, p, b, w.choices, pre.live, x, d, pre.lane, d.header);
    let s = a.prefix;
    let start = run::empty(w.after);
    assert(s.drop_last() =~= pre.prefix);
    assert(s.last() == x);
    assert(run::steps(l, p, b, w.choices, start, s) is Some);
    assert(publication::preserves(l, p, w, w.after, s, a.live));
}

/// Inspect one lane after the join without unfolding four whole CTA states
/// in each proof that needs to read a wait operand.
proof fn frame(pre: Fetch, d: Arm, j: int)
    requires
        0 <= j < 32,
        0 <= pre.lane < 32,
        0 <= pre.warp < pre.live.xs.len(),
        d.at(pre.publication.cta.lines, pre.live.xs[pre.warp].group.warp, pre.lane, d.header),
        d.join == d.header + 3,
    ensures
        ({
            let x = pre.warp;
            let lane = pre.lane;
            let a = load(pre, d);
            let u = d.next(a.live, x, lane);
            let v = d.next(u, x, lane);
            let y = d.next(v, x, lane);
            &&& a.thread() == spec_with_pc(pre.thread(), d.header + 1)
            &&& y.xs[x].group.warp.threads[j] == spec_with_pc(
                pre.live.xs[x].group.warp.threads[j],
                d.join + 1,
            )
        }),
{
    hide(spec_state_well_formed);
    assert(pre.thread().pc == d.header);
}

/// Both control edges execute through the ordinary dispatcher. Each
/// intervening issuer round has a concrete successful producer transition.
pub open spec fn issued(
    g: Projection,
    pre: Fetch,
    d: Arm,
    q: Request,
    first: Round,
    next: Round,
    w: Cut,
) -> bool {
    let p = pre.publication;
    let b = p.cta;
    let x = pre.warp;
    let t = pre.lane;
    let a = load(pre, d);
    let h = seq![a.step(), step(a)];
    let y = w.live;
    let r = pre.live.xs[x];
    let u = y.xs[x];
    &&& dispatch::apply(&g.launch, g.placement, b, p.choices, pre.live, x) == Some(a.live)
    &&& a.request(g) == Some(q)
    &&& producer::produce(g, b, a.live, x, t, Seq::empty()) == Some(first)
    &&& producer::produce(g, b, first.live, x, t, seq![a.step()]) == Some(next)
    &&& first.step == a.step() && next.step == step(a)
    &&& reached(g, h) == Some(next.ledger) && !complete(g, h)
    &&& next.ledger.phase == (phase::Phase { pending: 0, debt: q.bytes(), ..g.initial })
    &&& next.ledger.loads.len() == 1 && next.ledger.loads[0].request == q
    &&& next.ledger.loads[0].due == set_int_range(0, q.bytes())
    &&& credit::outstanding(next.ledger.loads) == q.bytes() > 0
    &&& dispatch::apply(&g.launch, g.placement, b, p.choices, next.live, x) == Some(y)
    &&& w.cta == b && w.warp == x && w.index == 2 && w.history == h
    &&& y.views == pre.live.views && y.seen == pre.live.seen
    &&& u.group.round == r.group.round + 4 && u.visits == r.visits
    &&& u.group.warp.ideals == r.group.warp.ideals && u.group.warp.traces == r.group.warp.traces
    &&& forall|j: int| 0 <= j < b.warps && j != x ==> #[trigger] y.xs[j] == pre.live.xs[j]
    &&& forall|j: int|
        0 <= j < 32 ==> #[trigger] u.group.warp.threads[j] == spec_with_pc(
            r.group.warp.threads[j],
            d.join + 1,
        )
}

proof fn produce(g: Projection, pre: Fetch, d: Arm, q: Request) -> (out: (Round, Round, Cut))
    requires
        guard(g, pre, d),
        operands(g, pre, d, q),
    ensures
        ({
            let w = out.2;
            &&& issued(g, pre, d, q, out.0, out.1, w)
            &&& producer::attached(&g.launch, w.cta) && dispatch::coherent(w.live)
            &&& barrier::eligible(w.cta, w.live.xs, w.warp) && funded(g, w.history)
            &&& d.at(g.lines, w.live.xs[w.warp].group.warp, pre.lane, d.join + 1)
        }),
{
    hide(dispatch::apply);
    hide(dispatch::coherent);
    hide(phase::arrival);
    hide(tile::request);
    hide(publication::preserves);
    hide(publication::published);
    hide(producer::peers);
    hide(producer::produce);
    hide(producer::lift);
    hide(arm::waiting);
    hide(Arm::next);
    hide(spec_state_well_formed);
    hide(resolve_target);
    hide(wait_layout);
    hide(history::paid);
    hide(history::replay);
    hide(credit::outstanding);
    hide(funded);
    hide(reached);
    hide(complete);
    reveal(publication::available);
    let x = pre.warp;
    let t = pre.lane;
    let p = pre.publication;
    let l = &g.launch;
    let b = p.cta;
    branch(g, pre, d);
    frame(pre, d, t);
    let a = load(pre, d);
    assert(a.request(g) == Some(q));
    arm::lemma_step(l, g.placement, b, p.choices, a.live, x, d, t, d.header + 1);
    let u = d.next(a.live, x, t);
    arm::lemma_step(l, g.placement, b, p.choices, u, x, d, t, d.header + 2);
    let v = d.next(u, x, t);
    let (first, next) = lemma_dispatch(g, a, q);
    producer::lemma_produce(g, b, a.live, x, t, Seq::empty(), first);
    assert(first.live == u);
    producer::lemma_produce(g, b, u, x, t, seq![a.step()], next);
    assert(next.live == v);
    arm::lemma_step(l, g.placement, b, p.choices, v, x, d, t, d.join);
    let y = d.next(v, x, t);
    assert forall|j: int| 0 <= j < 32 implies #[trigger] y.xs[x].group.warp.threads[j]
        == spec_with_pc(pre.live.xs[x].group.warp.threads[j], d.join + 1) by {
        frame(pre, d, j);
    }
    let w = Cut { cta: b, live: y, warp: x, index: 2, history: seq![a.step(), step(a)] };
    (first, next, w)
}

/// Changing only the program counter preserves both operand lookups,
/// including the optional register forms of target and parity.
proof fn rebase(
    l: &CoreLaunch,
    p: Placement,
    t: ThreadState,
    pc: nat,
    target: MbarTarget,
    parity: ParityOperand,
)
    ensures
        resolve_target(l, p, spec_with_pc(t, pc), target) == resolve_target(l, p, t, target),
        resolve_parity(spec_with_pc(t, pc), parity) == resolve_parity(t, parity),
{
    hide(placement::binding);
    hide(covers);
}

/// A funded transition is not a completed transition. Even a single lane
/// reporting success at this cut would not be a valid phase observation.
pub proof fn lemma_waiting(g: Projection, pre: Fetch, d: Arm, q: Request) -> (out: (
    Round,
    Round,
    Cut,
))
    requires
        guard(g, pre, d),
        operands(g, pre, d, q),
    ensures
        issued(g, pre, d, q, out.0, out.1, out.2),
        out.2.ready(g),
        forall|j: int|
            0 <= j < 32 ==> #[trigger] out.2.test(g, j, true) is None && out.2.test(
                g,
                j,
                false,
            ) is Some,
{
    hide(dispatch::apply);
    hide(dispatch::coherent);
    hide(phase::poll);
    hide(phase::arrival);
    hide(tile::request);
    hide(producer::produce);
    hide(spec_state_well_formed);
    hide(resolve_target);
    hide(resolve_parity);
    hide(credit::outstanding);
    hide(funded);
    hide(reached);
    hide(complete);
    let (first, next, w) = produce(g, pre, d, q);
    let b = w.cta;
    let x = w.warp;
    let u = w.live.xs[x].group.warp;
    assert(w.history.take(w.index) =~= w.history);
    assert(warp::warp_ready(b.lines, u.threads));
    let a = load(pre, d);
    lemma_issue(g, a, q);
    assert(g.initial.generation == 0);
    assert forall|j: int| 0 <= j < 32 implies (#[trigger] w.visit(j)).waiting(g) by {
        let m = grouped::members(b.contexts, x);
        let t = pre.live.xs[x].group.warp.threads[j];
        let i = g.lines[d.join as int + 2]->Inst_inst;
        assert(rounds::participants(m) && m[j] == w.visit(j).ctx);
        assert(w.visit(j).pre == spec_with_pc(t, d.join + 1));
        rebase(
            &g.launch,
            g.placement,
            t,
            d.join + 1,
            i->MbarrierWaitParity_target,
            i->MbarrierWaitParity_parity,
        );
    }
    assert(w.ready(g));
    assert forall|j: int| 0 <= j < 32 implies #[trigger] w.test(g, j, true) is None && w.test(
        g,
        j,
        false,
    ) is Some by {
        publication::wait::lemma_lane(g, w, j, true);
        publication::wait::lemma_lane(g, w, j, false);
    }
    (first, next, w)
}

} // verus!
