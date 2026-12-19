//! Execute the branch, fresh init and common label up to the proxy fence.
//! The enclosing execution must justify vacant storage and exclude pending
//! writers. `reserved` covers recorded accesses only, not object history.
use super::*;

verus! {

/// `None` selects the fresh-object transition. The proposed fence successor
/// becomes a publication only after the caller establishes packet service.
pub proof fn lemma_init(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
    lane: int,
    d: Arm,
    a: int,
) -> (w: Publication)
    requires
        eligible(b, z.xs, g),
        dispatch::coherent(z),
        attached(l, b),
        z.views[g].len() == 32,
        d.at(b.lines, z.xs[g].group.warp, lane, d.header),
        d.join == d.header + 2,
        b.lines[d.header as int + 1] matches FlatPtxLine::Inst {
            inst: KernelInst::MbarrierInit { target, expected_arrivals: 1 },
        } && resolve_target(
            l,
            p,
            spec_with_pc(z.xs[g].group.warp.threads[lane], d.header + 1),
            target,
        ) == Some(a),
        reserved(z.seen, a),
    ensures
        w.cta == b && w.choices == q && w.warp == g && w.lane == lane,
        w.before == d.next(z, g, lane) && dispatch::apply(l, p, b, q, z, g) == Some(w.before),
        w.prior == None && w.init.phase == phase::start(a, 1),
        w.initialized == d.next(w.before, g, lane) && initialized(l, p, w),
        w.init.post == w.initialized.xs[g].group.warp.threads[lane],
        w.intervening == seq![g] && w.fence == d.next(w.initialized, g, lane),
        preserves(l, p, w, w.initialized, w.intervening, w.fence),
        w.after == packet::control(b, w.fence, g),
        eligible(b, w.fence.xs, g) && dispatch::coherent(w.fence),
        w.fence.seen == z.seen && w.fence.views == z.views,
        ({
            let x = z.xs[g];
            let y = w.fence.xs[g];
            &&& y.visits == x.visits && y.group.round == x.group.round + 3
            &&& rounds::full(y.group.warp)
            &&& forall|i: int|
                0 <= i < 32 ==> {
                    let t = #[trigger] y.group.warp.threads[i];
                    &&& t == spec_with_pc(x.group.warp.threads[i], d.join + 1)
                    &&& spec_state_well_formed(t)
                }
        }),
{
    hide(dispatch::apply);
    hide(dispatch::coherent);
    hide(attached);
    hide(lift);
    hide(resolve_target);
    hide(reserved);
    hide(packet::control);
    lemma_step(l, p, b, q, z, g, d, lane, d.header);
    let before = d.next(z, g, lane);
    let s = before.xs[g].group.warp.threads[lane];
    assert(s == spec_with_pc(z.xs[g].group.warp.threads[lane], d.header + 1));
    assert(spec_state_well_formed(s));
    let init = Issued { phase: phase::start(a, 1), post: spec_with_pc(s, d.join), delta: None };
    assert(issue::issue(l, p, b.lines, s, None) == Some(init));
    lemma_step(l, p, b, q, before, g, d, lane, d.header + 1);
    let issued = d.next(before, g, lane);
    lemma_step(l, p, b, q, issued, g, d, lane, d.join);
    let fence = d.next(issued, g, lane);
    let r = run::empty(issued);
    assert(run::steps(l, p, b, q, r, seq![g]) == Some(run::record(b, r, g, fence))) by {
        reveal_with_fuel(run::steps, 2);
    }
    assert forall|i: int| 0 <= i < 32 implies {
        let t = #[trigger] fence.xs[g].group.warp.threads[i];
        &&& t == spec_with_pc(z.xs[g].group.warp.threads[i], d.join + 1)
        &&& spec_state_well_formed(t)
    } by {
        let u = before.xs[g].group.warp.threads[i];
        let v = issued.xs[g].group.warp.threads[i];
        assert(u == spec_with_pc(z.xs[g].group.warp.threads[i], d.pc(lane, i, d.header + 1)));
        assert(v == spec_with_pc(u, d.join));
    }
    Publication {
        cta: b,
        choices: q,
        warp: g,
        lane,
        before,
        prior: None,
        init,
        initialized: issued,
        intervening: seq![g],
        fence,
        after: packet::control(b, fence, g),
    }
}

} // verus!
