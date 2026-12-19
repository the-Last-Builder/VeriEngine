//! Exclude a partial, failed or premature vote even when a positive lane
//! alone would have set the phase flag. Identities are dynamic, not data.
use super::*;

verus! {

proof fn only_unanimous(g: Projection, w: wait::Cut, reports: Seq<bool>)
    requires
        w.ready(g),
    ensures
        (wait::attempt(g, w, reports) matches Some(r) && r.outcome is Release) <==> reports
            == convergence::yes() && w.index == w.history.len() && generation::complete(
            g,
            w.history,
        ),
{
    hide(wait::Cut::ready);
    hide(wait::Cut::test);
    hide(wait::executed);
    hide(wait::framed);
    hide(generation::complete);
    hide(generation::reached);
    hide(phase::credit::outstanding);
    hide(wait::attempt);
    if reports.len() == 32 {
        wait::lemma_attempt(g, w, reports);
        assert(!convergence::yes().contains(false));
        if !reports.contains(false) {
            assert(reports =~= convergence::yes());
            assert(reports[0] && reports.contains(true));
        }
    } else {
        reveal(wait::attempt);
    }
}

proof fn blocked(g: Projection, a: Fetch, q: Request, c: Cut, h: int)
    requires
        0 <= h < c.live.xs.len(),
        c.live.seen.dom().contains(key(a)) || !init_log::reserved(
            c.live.seen,
            a.publication.init.phase.address,
        ) || c.live.xs[h].visits != a.live.xs[h].visits || c.live.xs[h].visits.len() != epoch(a)
            || c.live.xs[a.warp].group.round <= key(a).1,
    ensures
        c.publish(g, a, q) is None,
{
    hide(init_log::reserved);
    hide(dispatch::coherent);
    hide(shared_log::clear);
    hide(Cut::observed);
    hide(Fetch::request);
    hide(generation::complete);
    hide(input_valid);
    hide(initialized);
    hide(operation::interval);
    hide(release::preserved);
    hide(record);
    assert(!vacant(a, q, c.live));
}

/// Even an identical payload cannot be credited to an older round or to
/// the waiter, nor can it be stamped with the mbarrier's successor epoch.
proof fn original_issue(g: Projection, a: Fetch, q: Request, c: Cut, i: Issue, e: Access)
    requires
        c.publish(g, a, q) == Some(Live { seen: c.live.seen.insert(i, e), ..c.live }),
    ensures
        i == key(a) && e.generation == epoch(a),
{
    hide(Cut::ready);
    hide(Cut::delivered);
    hide(Cut::observed);
    hide(reuse::linked);
    hide(init_log::reserved);
    hide(dispatch::coherent);
    hide(shared_log::bits);
    hide(shared_log::ideals);
    hide(Request::supported);
    hide(after);
    hide(record);
    hide(keys);
    lemma_publish(g, a, q, c);
    assert(c.live.seen.insert(i, e).dom().contains(key(a)));
}

} // verus!
