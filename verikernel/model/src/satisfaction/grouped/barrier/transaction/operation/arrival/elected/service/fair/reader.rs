//! One synchronized feed from the elected guard to a real matrix load.
//! The consuming execution still owes the complete ordered projections in
//! `bytes`, including pending requests and operations with unchanged images.
use super::*;
use matrix::panel::{address, load::issue as reader};
use observation::{handoff::matrix, regions};
use run::rendezvous;

verus! {

/// Every companion is already parked at the next barrier; only the
/// elected warp executes the common test loop.
pub open spec fn parked(b: barrier::Cta, z: Live, voter: int, pc: nat) -> bool {
    &&& pc < b.lines.len()
    &&& b.lines[pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync })
    &&& forall|h: int| 0 <= h < b.warps ==> (#[trigger] z.views[h]).len() == 32
    &&& forall|h: int|
        0 <= h < b.warps && h != voter ==> {
            let x = #[trigger] z.xs[h];
            &&& x.group.status is Ready && x.group.warp.threads[0].pc == pc
            &&& barrier::at_barrier(b.lines, grouped::members(b.contexts, h), x.group.warp)
        }
}

// Project the two fields consumed by the reader before introducing any
// selected lane or quantifying over unrelated warps. In particular, do not
// rewrite an entire ThreadState through a predicate update at each use.
proof fn bank(g: Projection, w: Cut, feed: spec_fn(nat) -> obs::Action, n: nat, c: Cut)
    requires
        w.ready(g),
        w.index == w.history.len(),
        obs::legal(g, w.visit(0), feed),
        polls::before(g, w, feed, n) == Some(c),
    ensures
        c.warp == w.warp,
        w.live.xs.len() == w.cta.warps,
        c.live.xs[w.warp].group.warp.threads[0].pc == w.live.xs[w.warp].group.warp.threads[0].pc,
        forall|a: int|
            0 <= a < 32 ==> (#[trigger] c.live.xs[w.warp].group.warp.threads[a]).r
                == w.live.xs[w.warp].group.warp.threads[a].r,
{
    hide(Cut::ready);
    hide(Cut::visit);
    hide(obs::legal);
    hide(polls::before);
    polls::registers::lemma_retained(g, w, feed, n, c);
    assert(w.live.xs.len() == w.cta.warps) by {
        reveal(Cut::ready);
    }
}

proof fn frames(
    g: Projection,
    pre: Fetch,
    d: Arm,
    q: Request,
    feed: spec_fn(nat) -> obs::Action,
    start: (Round, Round, Cut),
    end: (nat, Cut, wait::After),
)
    requires
        synchronized(g, pre, d, q, feed, start, end),
        obs::legal(g, waiting_cut(g, pre, d).visit(0), feed),
        parked(pre.publication.cta, pre.live, pre.warp, d.join + 4),
    ensures
        ({
            let c = end.1;
            &&& c.cta == pre.publication.cta && c.warp == pre.warp
            &&& c.live.xs.len() == c.cta.warps
            &&& c.live.xs[c.warp].group.warp.threads[0].pc == d.join + 1
            &&& parked(c.cta, c.live, c.warp, d.join + 4)
            &&& forall|j: int| 0 < j < c.history.len() ==> !(#[trigger] c.history[j] is Load)
            &&& forall|h: int, j: int|
                0 <= h < c.cta.warps && 0 <= j < 32 ==> (
                #[trigger] c.live.xs[h].group.warp.threads[j]).r
                    == pre.live.xs[h].group.warp.threads[j].r
        }),
{
    hide(obs::legal);
    hide(Cut::visit);
    hide(Cut::ready);
    hide(polls::before);
    hide(polls::step);
    hide(complete);
    hide(reached);
    hide(wait::framed);
    hide(wait::executed);
    hide(producer::produce);
    hide(dispatch::apply);
    hide(Fetch::request);
    hide(Fetch::step);
    hide(load);
    hide(credit::outstanding);
    hide(barrier::at_barrier);
    reveal(synchronized);
    reveal(first_release);
    let w = start.2;
    let c = end.1;
    let x = pre.warp;
    bank(g, w, feed, end.0, c);
    assert(c.live.xs.len() == c.cta.warps);
    assert(c.live.xs[x].group.warp.threads[0].pc == d.join + 1);
    assert forall|j: int| 0 < j < c.history.len() implies !(#[trigger] c.history[j] is Load) by {
        if j == 1 {
            assert(c.history.take(2)[1] == c.history[1]);
            assert(c.history[1] == step(load(pre, d)));
        }
    }
    assert forall|h: int| 0 <= h < c.cta.warps && h != x implies #[trigger] c.live.xs[h]
        == pre.live.xs[h] by {
        assert(w.live.xs[h] == pre.live.xs[h]);
    }
    assert forall|h: int, j: int| 0 <= h < c.cta.warps && 0 <= j < 32 implies (
    #[trigger] c.live.xs[h].group.warp.threads[j]).r == pre.live.xs[h].group.warp.threads[j].r by {
        if h == x {
            assert(w.live.xs[x].group.warp.threads[j] == spec_with_pc(
                pre.live.xs[x].group.warp.threads[j],
                d.join + 1,
            ));
        }
    }
}

proof fn range(
    b: barrier::Cta,
    z: Live,
    pc: nat,
    h: int,
    addr: Reg32,
    dst: [Reg32; 4],
    base: int,
    r: address::Registers,
)
    requires
        reader::inputs(b, z, pc, h, addr, dst, base, r),
    ensures
        0 <= h < b.warps,
{
    hide(address::operands);
}

// The synchronization proof is independent of the reader's suffix. Carry
// only the actual register bank needed by the selected warp across it.
proof fn meet(
    g: Projection,
    pre: Fetch,
    d: Arm,
    q: Request,
    feed: spec_fn(nat) -> obs::Action,
    lane: int,
    bytes: ByteHistory,
    h: int,
    addr: Reg32,
    dst: [Reg32; 4],
    r: address::Registers,
    start: (Round, Round, Cut),
    end: (nat, Cut, wait::After),
)
    requires
        synchronized(g, pre, d, q, feed, start, end),
        obs::legal(g, waiting_cut(g, pre, d).visit(0), feed),
        load(pre, d).request(g) == Some(q),
        regions::regions(g, load(pre, d), q, bytes),
        parked(pre.publication.cta, pre.live, pre.warp, d.join + 4),
        reader::inputs(pre.publication.cta, pre.live, d.join + 4, h, addr, dst, q.shared, r),
        bytes.protected(g, load(pre, d), q, end.1) ==> observation::evidence(
            g,
            load(pre, d),
            q,
            end.1,
            lane,
            bytes,
        ),
    ensures
        ({
            let a = load(pre, d);
            let z = bytes.inserted(g, a, q, end.1);
            let b = pre.publication.cta;
            &&& a.publication == pre.publication
            &&& observation::evidence(g, a, q, end.1, lane, bytes)
            &&& rendezvous::poised(b, z, halves_log::epoch(a), d.join + 4)
            &&& reader::inputs(b, z, d.join + 4, h, addr, dst, q.shared, r)
        }),
{
    hide(obs::legal);
    hide(Cut::visit);
    hide(Arm::next);
    hide(Fetch::request);
    hide(regions::regions);
    hide(ByteHistory::protected);
    hide(ByteHistory::inserted);
    hide(reader::inputs);
    hide(rendezvous::poised);
    hide(barrier::at_barrier);
    let c = end.1;
    let a = load(pre, d);
    let b = pre.publication.cta;
    let pc = d.join + 4;
    frames(g, pre, d, q, feed, start, end);
    regions::lemma_protected(g, a, q, c, bytes);
    reader::arrival::lemma_poised(g, a, q, c, lane, bytes, pc);
    let z = bytes.inserted(g, a, q, c);
    range(b, pre.live, pc, h, addr, dst, q.shared, r);
    assert forall|j: int| 0 <= j < 32 implies (#[trigger] z.xs[h].group.warp.threads[j]).r
        == pre.live.xs[h].group.warp.threads[j].r by {
        assert(c.live.xs[h].group.warp.threads[j].r == pre.live.xs[h].group.warp.threads[j].r);
    }
    reader::arrival::lemma_inputs(b, pre.live, z, pc, h, addr, dst, q.shared, r);
}

/// The returned voting cut and the read are produced, not selected by the
/// caller. A service fragment need not end between BF16 elements.
pub proof fn lemma_reader(
    g: Projection,
    pre: Fetch,
    d: Arm,
    q: Request,
    feed: spec_fn(nat) -> obs::Action,
    lane: int,
    bytes: ByteHistory,
    order: Seq<int>,
    h: int,
    addr: Reg32,
    dst: [Reg32; 4],
    r: address::Registers,
) -> (out: ((Round, Round, Cut), (nat, Cut, wait::After), matrix::Load))
    requires
        guard(g, pre, d),
        operands(g, pre, d, q),
        prior(pre, q),
        obs::legal(g, waiting_cut(g, pre, d).visit(0), feed),
        obs::fair(g, waiting_cut(g, pre, d).visit(0), feed),
        q.dtype == Storage::Bf16 && 256 <= q.count(),
        0 <= lane < 32,
        input_valid(&g.op, &g.inp),
        readable_buffer(&g.op, q.desc.map.buf_id as int),
        arguments::bound(
            &g.op,
            &g.inp,
            &g.launch,
            g.binding,
            pre.ctx(),
            pre.publication.cta.init.mem,
        ),
        regions::regions(g, load(pre, d), q, bytes),
        parked(pre.publication.cta, pre.live, pre.warp, d.join + 4),
        rendezvous::permutation(pre.publication.cta.warps, order),
        reader::inputs(pre.publication.cta, pre.live, d.join + 4, h, addr, dst, q.shared, r),
    ensures
        synchronized(g, pre, d, q, feed, out.0, out.1),
        load(pre, d).publication == pre.publication,
        reader::observed(g, load(pre, d), q, out.1.1, lane, bytes, order, h, addr, dst, out.2),
{
    hide(guard);
    hide(operands);
    hide(load);
    hide(prior);
    hide(obs::legal);
    hide(obs::fair);
    hide(Cut::visit);
    hide(Fetch::request);
    hide(Fetch::ctx);
    hide(Request::count);
    hide(input_valid);
    hide(readable_buffer);
    hide(arguments::bound);
    hide(regions::regions);
    hide(ByteHistory::protected);
    hide(ByteHistory::inserted);
    hide(observation::published);
    hide(observation::continuity);
    hide(reader::inputs);
    hide(rendezvous::poised);
    hide(parked);
    hide(rendezvous::permutation);
    hide(reader::observed);
    let (start, end) = lemma_publish(g, pre, d, q, feed, lane);
    meet(g, pre, d, q, feed, lane, bytes, h, addr, dst, r, start, end);
    let a = load(pre, d);
    let c = end.1;
    let pc = d.join + 4;
    let rd = reader::lemma_issue(g, a, q, c, lane, bytes, pc, order, h, addr, dst, r);
    (start, end, rd)
}

} // verus!
