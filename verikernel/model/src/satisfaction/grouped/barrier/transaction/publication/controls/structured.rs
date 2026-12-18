//! A single elected init and a two-instruction load/arrival arm. Both
//! use the empty-else lowering: a negated branch straight to the join.
use super::*;
use producer::arm::{self, Arm};

verus! {

spec fn branch() -> FlatPtxLine {
    FlatPtxLine::BranchIf { pred: Pred { id: 0 }, negated: true, target_label: 3 }
}

spec fn entry(second: bool) -> Live {
    let x = local(0, 10);
    let threads = Seq::new(
        32,
        |i: int| ThreadState { p: seq![Some(i == 0 || (second && i == 1))], ..state(0) },
    );
    let warp = rounds::WarpState { threads, ..x.group.warp };
    live(Local { group: Group { warp, ..x.group }, ..x })
}

proof fn split(l: &CoreLaunch, c: ThreadContext, q: Requests, lines: Seq<FlatPtxLine>, d: Arm)
    requires
        example(l),
        d.valid(lines),
        d.header == 0,
        lines[0] == branch(),
    ensures
        ({
            let ret = FlatPtxLine::Ret;
            let b = Cta { lines, ..window(c, q, ret, ret, ret).cta };
            let z = entry(false);
            let y = d.next(z, 0, 0);
            &&& dispatch::apply(l, placement(), b, q, z, 0) == Some(y)
            &&& eligible(b, y.xs, 0) && dispatch::coherent(y) && producer::attached(l, b)
            &&& d.at(lines, y.xs[0].group.warp, 0, 1) && y.views[0].len() == 32
            &&& y.seen.dom() == Set::<Issue>::empty()
            &&& !d.at(lines, entry(true).xs[0].group.warp, 0, 0)
            &&& !d.at(lines, z.xs[0].group.warp, 1, 0)
        }),
{
    hide(dispatch::apply);
    let ret = FlatPtxLine::Ret;
    reached(l, c, q, ret, ret, ret);
    let b = Cta { lines, ..window(c, q, ret, ret, ret).cta };
    let z = entry(false);
    assert(spec_state_well_formed(state(0)));
    assert(d.at(lines, z.xs[0].group.warp, 0, 0));
    let u = entry(true).xs[0].group.warp;
    assert(u.threads[1].p[0] == Some(true));
    assert(z.xs[0].group.warp.threads[1].p[0] == Some(false));
    arm::lemma_step(l, placement(), b, q, z, 0, d, 0, 0);
}

proof fn initializer(l: &CoreLaunch, c: ThreadContext, q: Requests)
    requires
        example(l),
{
    hide(dispatch::apply);
    hide(placement::binding);
    hide(placement::admissible);
    hide(tile::binding::layout);
    hide(spec_state_well_formed);
    hide(producer::lift);
    hide(producer::peers);
    hide(arm::waiting);
    hide(fixed);
    hide(packet::service);
    let ret = FlatPtxLine::Ret;
    let lines = seq![
        branch(),
        init(),
        FlatPtxLine::Label { id: 3 },
        line(KernelInst::FenceProxyAsyncSharedCta),
        ret,
    ];
    let b = Cta { lines, ..window(c, q, ret, ret, ret).cta };
    let d = Arm { header: 0, join: 2 };
    reveal_with_fuel(spec_find_label_from, 4);
    assert(d.valid(lines));
    split(l, c, q, lines, d);
    placed(l);
    let p = placement();
    let z = d.next(entry(false), 0, 0);
    arm::lemma_step(l, p, b, q, z, 0, d, 0, 1);
    let y = d.next(z, 0, 0);
    let s = z.xs[0].group.warp.threads[0];
    assert(spec_state_well_formed(s));
    assert(s.r[2] == Some(160int));
    assert(resolve_target(l, p, s, MbarTarget::AddrReg { addr: Reg32 { id: 2 } }) == Some(160int));
    assert(issue::issue(l, p, lines, s, None) is Some);
    assert(y.xs[0].group.warp.threads[1] == z.xs[0].group.warp.threads[1]);
    arm::lemma_step(l, p, b, q, y, 0, d, 0, 2);
    let f = d.next(y, 0, 0);
    let ts = f.xs[0].group.warp.threads;
    assert forall|a: int| 0 <= a < 32 implies (#[trigger] ts[a]).pc == 3 && spec_state_well_formed(
        ts[a],
    ) by {}
    assert(crate::warp::warp_ready(lines, ts));
    assert(at_work(b, 0, f.xs[0]));
    packet::lemma_control(l, p, b, q, f, 0);
    let w = Publication {
        cta: b,
        choices: q,
        warp: 0,
        lane: 0,
        before: z,
        prior: None,
        init: issue::issue(l, p, lines, s, None)->Some_0,
        initialized: y,
        intervening: seq![0int],
        fence: f,
        after: packet::control(b, f, 0),
    };
    assert(initialized(l, p, w));
    reveal_with_fuel(run::steps, 2);
    assert(published(l, p, w));
    lemma_published(l, p, w);
    assert(w.after.xs[0].group.round == 14 && w.init.phase == phase::start(160, 1));
}

proof fn pair(l: &CoreLaunch, c: ThreadContext, q: Requests, coords: Arc<Vec<Reg32>>)
    requires
        example(l),
{
    hide(dispatch::apply);
    let ret = FlatPtxLine::Ret;
    let arrival = line(
        KernelInst::MbarrierArriveExpectTx {
            target: MbarTarget::AddrReg { addr: Reg32 { id: 2 } },
            tx_bytes: 16,
        },
    );
    let lines = seq![
        branch(),
        load(coords, 2),
        arrival,
        FlatPtxLine::Label { id: 3 },
        FlatPtxLine::Label { id: 4 },
    ];
    let b = Cta { lines, ..window(c, q, ret, ret, ret).cta };
    let d = Arm { header: 0, join: 3 };
    reveal_with_fuel(spec_find_label_from, 5);
    assert(d.valid(lines));
    split(l, c, q, lines, d);
    let p = placement();
    let z = d.next(entry(false), 0, 0);
    arm::lemma_step(l, p, b, q, z, 0, d, 0, 1);
    let y = d.next(z, 0, 0);
    arm::lemma_step(l, p, b, q, y, 0, d, 0, 2);
    let t = d.next(y, 0, 0);
    assert(t.xs[0].group.warp.threads[31] == z.xs[0].group.warp.threads[31]);
    assert(t.xs[0].group.warp.threads[0].pc == 3);
    arm::lemma_step(l, p, b, q, t, 0, d, 0, 3);
    let u = d.next(t, 0, 0).xs[0].group.warp;
    assert(crate::warp::warp_ready(lines, u.threads));
    assert(u.threads[31].pc == 4 && u.threads[0].pc == 4);
    let wrong = lines.update(2, FlatPtxLine::Label { id: 4 });
    assert(!arm::elected(wrong[2]));
    assert(!d.valid(wrong));
    assert(!d.valid(lines.update(0, FlatPtxLine::Branch { target_label: 3 })));
}

} // verus!
