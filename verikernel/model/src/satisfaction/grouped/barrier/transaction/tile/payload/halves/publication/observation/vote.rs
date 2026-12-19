//! Project the physical release and preserve the original insertion slot.
use super::*;

verus! {

/// Keep the lowered three-round implementation local to the vote proof.
/// Consumers can reveal either definition; neither presupposes a result.
#[verifier::opaque]
pub open spec fn paid(g: Projection, w: wait::Cut) -> bool {
    w.ready(g) && w.index == w.history.len() && generation::complete(g, w.history)
}

#[verifier::opaque]
pub open spec fn unanimous(g: Projection, w: wait::Cut) -> Option<wait::After> {
    wait::attempt(g, w, convergence::yes())
}

/// The vote supplies both the actual lane poststate and its enclosing Live.
/// The object generation need not be the CTA's publication epoch.
pub proof fn lemma_observe(
    g: Projection,
    a: Fetch,
    w: wait::Cut,
    lane: int,
    bytes: ByteHistory,
) -> (r: wait::After)
    requires
        w.cta == a.publication.cta && paid(g, w) && 0 <= lane < 32,
    ensures
        unanimous(g, w) == Some(r) && r.outcome is Release,
        generation::complete(g, w.history),
        wait::framed(w, r.live) && r.ledger.phase == reuse::at(g, 1).initial,
        phase::credit::outstanding(r.ledger.loads) == 0,
        ({
            let c = bytes.cut(g, w, lane);
            &&& c.live == r.live && c.wait == w.visit(lane) && c.wait.history == w.history
            &&& c.observed(g, a) && reuse::linked(g, c.wait, r.ledger.phase)
            &&& r.live.xs[w.warp].group.warp.threads[lane].pc == c.wait.pre.pc + 3
        }),
{
    hide(wait::attempt);
    hide(wait::Cut::ready);
    hide(generation::complete);
    hide(generation::reached);
    hide(Visit::waiting);
    hide(reuse::linked);
    hide(reuse::at);
    hide(phase::credit::outstanding);
    hide(phase::poll);
    hide(phase::waiting_for);
    hide(spec_step);
    hide(try_wait);
    hide(spec_state_well_formed);
    hide(dispatch::coherent);
    reveal(paid);
    reveal(unanimous);
    let votes = convergence::yes();
    assert(votes[lane] && votes.contains(true) && !votes.contains(false));
    wait::lemma_attempt(g, w, votes);
    let r = wait::attempt(g, w, votes)->Some_0;
    let post = r.live.xs[w.warp].group.warp.threads[lane];
    assert(wait::executed(g, w, lane, true, post));
    assert(w.history.take(w.index) =~= w.history);
    r
}

proof fn lemma_fresh(g: Projection, a: Fetch, q: Request)
    requires
        a.request(g) == Some(q),
    ensures
        0 <= a.warp < a.live.xs.len() == a.publication.cta.warps,
        !a.live.seen.dom().contains(key(a)),
        init_log::reserved(a.live.seen, a.publication.init.phase.address),
{
    hide(Fetch::request);
    hide(Fetch::thread);
    hide(Fetch::step);
    hide(request);
    hide(Request::supported);
    hide(generation::reached);
    hide(phase::credit::outstanding);
    hide(phase::credit::history::paid);
    hide(init_log::published);
    hide(init_log::reserved);
    hide(shared_log::separated);
    hide(run::steps);
    hide(barrier::fixed);
    reveal(init_log::available);
    operation::lemma_issue(g, a, q);
    let p = a.publication;
    let z = run::empty(p.after);
    let t = run::steps(&g.launch, g.placement, p.cta, p.choices, z, a.prefix)->Some_0;
    run::lemma_reached(&g.launch, g.placement, p.cta, p.choices, z, a.prefix, t);
    if a.live.seen.dom().contains(key(a)) {
        assert(key(a).1 < a.live.xs[a.warp].group.round);
    }
}

pub proof fn lemma_vacant(g: Projection, a: Fetch, q: Request, w: wait::Cut, z: Live)
    requires
        a.request(g) == Some(q),
        continuity(a, q, w) && wait::framed(w, z),
    ensures
        vacant(a, q, z),
        !a.live.seen.dom().contains(key(a)) && !z.seen.dom().contains(key(a)),
        key(a).1 < z.xs[a.warp].group.round,
{
    hide(Fetch::request);
    hide(dispatch::coherent);
    hide(barrier::fixed);
    hide(shared_log::clear);
    hide(init_log::reserved);
    hide(keys);
    lemma_fresh(g, a, q);
    assert forall|h: int| 0 <= h < z.xs.len() implies {
        let x = #[trigger] z.xs[h];
        &&& x.visits == a.live.xs[h].visits && x.visits.len() == epoch(a)
        &&& a.live.xs[h].group.round <= x.group.round
    } by {
        assert(w.live.xs[h].visits == a.live.xs[h].visits);
    }
    assert(w.live.xs[a.warp].group.round <= z.xs[a.warp].group.round);
}

} // verus!
