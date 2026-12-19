//! Reuse the initializer's predicate after the fence and CTA barrier.
use super::*;

verus! {

pub proof fn lemma_guard(
    g: Projection,
    z: Live,
    init: Arm,
    d: Arm,
    w: Publication,
    y: Live,
    lane: int,
) -> (pre: Fetch)
    requires
        w.cta.lines == g.lines,
        w.cta.warps == 1,
        w.init.phase == g.initial,
        g.initial.expected == 1,
        y.xs.len() == 1,
        y.views[0].len() == 32,
        publication::available(&g.launch, g.placement, w, seq![0int], y, 0, lane),
        rounds::full(y.xs[0].group.warp),
        forall|i: int|
            0 <= i < 32 ==> {
                let t = #[trigger] y.xs[0].group.warp.threads[i];
                &&& t == spec_with_pc(z.xs[0].group.warp.threads[i], init.join + 3)
                &&& spec_state_well_formed(t)
            },
        init.at(g.lines, z.xs[0].group.warp, lane, init.header),
        d.valid(g.lines),
        d.header == init.join + 3,
        d.join == d.header + 3,
        g.lines[d.header as int]->BranchIf_pred == g.lines[init.header as int]->BranchIf_pred,
    ensures
        pre == (Fetch { publication: w, prefix: seq![0int], live: y, warp: 0, lane }),
        guard(g, pre, d),
        forall|q: Request| y.seen == Map::empty() ==> #[trigger] service::prior(pre, q),
        load(pre, d).publication == w,
        forall|i: int|
            0 <= i < 32 ==> #[trigger] load(pre, d).live.xs[0].group.warp.threads[i]
                == spec_with_pc(z.xs[0].group.warp.threads[i], d.pc(lane, i, d.header + 1)),
{
    hide(spec_state_well_formed);
    let pre = Fetch { publication: w, prefix: seq![0int], live: y, warp: 0, lane };
    let p = g.lines[d.header as int]->BranchIf_pred;
    assert forall|i: int| 0 <= i < 32 implies {
        let t = #[trigger] y.xs[0].group.warp.threads[i];
        &&& spec_state_well_formed(t) && t.pc == d.pc(lane, i, d.header)
        &&& spec_current_p(t, p) == Ok(i == lane)
    } by {
        assert(spec_current_p(z.xs[0].group.warp.threads[i], p) == Ok(i == lane));
    }
    assert(d.at(g.lines, y.xs[0].group.warp, lane, d.header));
    assert(pre.thread().pc == d.header);
    pre
}

} // verus!
