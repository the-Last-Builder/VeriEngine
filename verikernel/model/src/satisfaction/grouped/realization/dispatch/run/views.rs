//! Packed lane counts along the physical service order.
use super::*;

verus! {

proof fn lemma_step(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
    y: Live,
    h: int,
)
    requires
        coherent(z),
        0 <= h < z.xs.len(),
        z.views[h].len() == 32,
        apply(l, p, b, q, z, g) == Some(y),
    ensures
        coherent(y),
        y.xs.len() == z.xs.len(),
        y.views[h].len() == 32,
{
    hide(packet::handles);
    hide(packet::service);
    hide(warpgroup::ready);
    hide(warpgroup::together);
    hide(eligible);
    hide(member);
    hide(separated);
    hide(safe_issue);
    hide(step);
    hide(at_work);
    hide(work::evaluate);
    hide(bits);
    hide(ideals);
    hide(clear);
    lemma_frame(l, p, b, q, z, g, y);
    if packet::handles(b, g, z.xs[g]) {
        packet::frame::lemma_frame(l, p, b, q, z, g, y, h, 0);
    } else if h != g {
        assert(y.views[h] == z.views[h]);
    } else {
        let x = z.xs[g];
        let v = z.views[g];
        if at_work(b, g, x) {
            let k = x.visits.len();
            let r = response(l, p, b, g, x, v, z.seen, q)->Some_0;
            work::frame::lemma_frame(
                l,
                p,
                b,
                g,
                x,
                bits(z.seen, k),
                MatrixValues { packed: v, shared: ideals(z.seen, k) },
                q((g, x.group.round)),
                r,
            );
        } else if step(b, g, x).group.status is Retired {
            assert(y.views[g] == v);
        } else {
            assert(y.views[g] == words::advance(b.lines, x.group.warp, v));
        }
    }
}

/// Only the observed warp needs a full packed view at the start of the suffix.
pub proof fn lemma_reached(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    z: Live,
    s: Seq<int>,
    t: Trace,
    h: int,
)
    requires
        coherent(z),
        0 <= h < z.xs.len(),
        z.views[h].len() == 32,
        steps(l, p, b, q, empty(z), s) == Some(t),
    ensures
        coherent(t.live),
        t.live.xs.len() == z.xs.len(),
        t.live.views.len() == t.live.xs.len(),
        t.paths.len() == t.live.xs.len(),
        t.live.views[h].len() == 32,
    decreases s.len(),
{
    hide(apply);
    hide(separated);
    hide(warpgroup::width);
    if s.len() > 0 {
        let r = steps(l, p, b, q, empty(z), s.drop_last())->Some_0;
        lemma_reached(l, p, b, q, z, s.drop_last(), r, h);
        lemma_step(l, p, b, q, r.live, s.last(), t.live, h);
    }
}

} // verus!
