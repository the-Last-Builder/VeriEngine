//! From the elected branch through init, join, proxy fence and CTA release.
//! The enclosing execution must supply the reached entry and establish fresh
//! storage, including exclusion of pending writers not recorded in `seen`.
use super::*;
use producer::arm::{fresh, Arm};

verus! {

/// All lanes resume after the barrier. The requester need not be the
/// initializer; no transfer has been issued by this sequence.
pub proof fn lemma_entry(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    z: Live,
    lane: int,
    d: Arm,
    a: int,
    requester: int,
) -> (out: (Publication, Live))
    requires
        eligible(b, z.xs, 0),
        dispatch::coherent(z),
        producer::attached(l, b),
        z.views[0].len() == 32,
        d.at(b.lines, z.xs[0].group.warp, lane, d.header),
        d.join == d.header + 2,
        b.lines[d.header as int + 1] matches FlatPtxLine::Inst {
            inst: KernelInst::MbarrierInit { target, expected_arrivals: 1 },
        } && resolve_target(
            l,
            p,
            spec_with_pc(z.xs[0].group.warp.threads[lane], d.header + 1),
            target,
        ) == Some(a),
        reserved(z.seen, a),
        b.warps == 1,
        placement::admissible(l, p),
        0 <= requester < 32,
        d.join + 2 < b.lines.len(),
        b.lines[d.join as int + 1] == (FlatPtxLine::Inst {
            inst: KernelInst::FenceProxyAsyncSharedCta,
        }),
        b.lines[d.join as int + 2] == (FlatPtxLine::Inst { inst: KernelInst::BarSync }),
    ensures
        ({
            let (w, y) = out;
            let x = z.xs[0];
            let t = y.xs[0];
            &&& w.cta == b && w.warp == 0 && w.lane == lane && w.choices == q
            &&& w.before == d.next(z, 0, lane) && dispatch::apply(l, p, b, q, z, 0) == Some(
                w.before,
            )
            &&& w.before.xs[0].group.warp.threads[lane] == spec_with_pc(
                x.group.warp.threads[lane],
                d.header + 1,
            )
            &&& w.prior is None && w.init.phase == phase::start(a, 1)
            &&& w.initialized == d.next(w.before, 0, lane) && initialized(l, p, w)
            &&& w.init.post == w.initialized.xs[0].group.warp.threads[lane]
            &&& w.intervening == seq![0int] && w.fence == d.next(w.initialized, 0, lane)
            &&& w.after == packet::control(b, w.fence, 0)
            &&& dispatch::apply(l, p, b, q, w.fence, 0) == Some(w.after)
            &&& published(l, p, w) && preserves(l, p, w, w.after, seq![0int], y)
            &&& available(l, p, w, seq![0int], y, 0, requester)
            &&& y.seen == z.seen && y.views == z.views && y.xs.len() == 1
            &&& eligible(b, y.xs, 0) && dispatch::coherent(y)
            &&& released(b, y.xs, x.visits.len() as int, d.join + 2)
            &&& t.visits == x.visits.push(d.join + 2) && t.group.round == x.group.round + 5
            &&& rounds::full(t.group.warp)
            &&& forall|i: int|
                0 <= i < 32 ==> {
                    let s = #[trigger] t.group.warp.threads[i];
                    &&& s == spec_with_pc(x.group.warp.threads[i], d.join + 3)
                    &&& spec_state_well_formed(s)
                }
        }),
{
    hide(dispatch::apply);
    hide(placement::admissible);
    hide(resolve_target);
    hide(reserved);
    hide(initialized);
    hide(preserves);
    hide(packet::control);
    hide(packet::service);
    hide(fixed);
    hide(released);
    hide(step);
    hide(spec_state_well_formed);
    let w = fresh::lemma_init(l, p, b, q, z, 0, lane, d, a);
    let x = z.xs[0];
    assert(x.group.warp.threads[lane].pc == d.header);
    assert(w.before.xs[0].group.warp.threads[lane] == spec_with_pc(
        x.group.warp.threads[lane],
        d.header + 1,
    ));
    packet::proxy::lemma_proxy(l, p, b, q, w.fence, 0, d.join + 1);
    assert(published(l, p, w));
    let y = acquire::lemma_acquire(l, p, w, d.join + 2, requester);
    assert forall|i: int| 0 <= i < 32 implies {
        let s = #[trigger] y.xs[0].group.warp.threads[i];
        &&& s == spec_with_pc(x.group.warp.threads[i], d.join + 3)
        &&& spec_state_well_formed(s)
    } by {
        let f = w.fence.xs[0].group.warp.threads[i];
        let u = w.after.xs[0].group.warp.threads[i];
        assert(f == spec_with_pc(x.group.warp.threads[i], d.join + 1));
        assert(u == spec_with_pc(f, d.join + 2));
    }
    (w, y)
}

} // verus!
