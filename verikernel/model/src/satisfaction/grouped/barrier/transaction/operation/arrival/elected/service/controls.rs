//! A legal split is not enough to justify an early report or a foreign payment.
use super::*;

verus! {

proof fn early(g: Projection, pre: Fetch, d: Arm, q: Request, n: int, wrong: Ticket)
    requires
        guard(g, pre, d),
        operands(g, pre, d, q),
        0 < n < q.bytes(),
        wrong != fragment(g, load(pre, d), 0, n).ticket,
{
    hide(guard);
    hide(operands);
    hide(issued);
    hide(split);
    hide(credit::issue_load);
    hide(issue::issue);
    hide(placement::binding);
    hide(warp::warp_ready);
    hide(rounds::full);
    hide(Fetch::request);
    hide(Arm::next);
    hide(credit::outstanding);
    hide(complete);
    hide(funded);
    hide(wait::attempt);
    hide(wait::executed);
    hide(wait::framed);
    hide(phase::poll);
    hide(reuse::Visit::waiting);
    hide(dispatch::coherent);
    hide(barrier::eligible);
    let (_, _, start, paid) = service_cut(g, pre, d, q, n);
    let a = load(pre, d);
    let h = split(g, a, q, n);
    let p = h.take(3);
    extend(g, start, p);
    let partial = convergence::paid(start, p);
    let yes = convergence::yes();
    assert(yes[0]);
    assert(yes.contains(true)) by {
        assert(exists|i: int| 0 <= i < yes.len() && #[trigger] yes[i] == true);
    }
    wait::lemma_attempt(g, partial, yes);
    assert(wait::attempt(g, partial, yes) is None);
    let early = Cut { index: 3, ..paid };
    assert forall|j: int| 0 <= j < 32 implies (#[trigger] early.visit(j)).waiting(g) by {
        assert(paid.visit(j).waiting(g));
    }
    assert(early.ready(g));
    wait::lemma_attempt(g, early, yes);
    assert(wait::attempt(g, early, yes) is None);
    let f = Fragment { ticket: wrong, ..fragment(g, a, n, q.bytes()) };
    let y = reached(g, p)->Some_0;
    assert(!credit::enabled(y, f)) by {
        if wrong.ordinal == 0 {
            assert(y.loads[wrong.ordinal as int].ticket != wrong);
        }
    }
    let bad = p.push(Step::Complete(f));
    assert(bad.drop_last() =~= p);
    assert(reached(g, bad) is None);
}

proof fn stale(pre: Fetch, q: Request, i: Issue, h: int)
    requires
        pre.live.seen.dom().contains(i),
        0 <= h < pre.live.xs.len(),
        pre.live.seen[i].generation > halves_log::epoch(pre) || pre.live.xs[h].visits.len()
            != halves_log::epoch(pre),
    ensures
        !prior(pre, q),
{
    hide(shared_log::clear);
}

} // verus!
