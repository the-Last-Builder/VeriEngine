//! Service bounds count physical warp fetches. Each collective pick pays for
//! four, each other pick for one. Stuttering needs no per-warp fairness.
use super::agenda::*;
use super::*;

verus! {

pub proof fn lemma_prefix(b: Cta, paths: Paths, picks: Seq<int>)
    requires
        paired(b, paths),
        scheduled(b, picks),
    ensures
        ({
            let s = expand(b, picks);
            let xs = run(b, s);
            &&& admissible(b, s) && agenda::aligned(b, paths, xs)
            &&& picks.len() <= s.len() <= 4 * picks.len()
            &&& s.len() <= spec_service_bound(lengths(paths))
            &&& finished(groups(xs)) == (s.len() == spec_service_bound(lengths(paths)))
            &&& !finished(groups(xs)) ==> exists|g: int| ready(b, xs, g)
        }),
    decreases picks.len(),
{
    hide(ready);
    hide(eligible);
    hide(run);
    hide(balanced);
    hide(agenda::aligned);
    hide(finished);
    hide(spec_service_bound);
    if picks.len() > 0 {
        let prior = picks.drop_last();
        lemma_prefix(b, paths, prior);
        lemma_preserved(b, paths, expand(b, prior), picks.last());
    }
    let s = expand(b, picks);
    let xs = run(b, s);
    service::lemma_services(b, paths, s);
    if !finished(groups(xs)) {
        let g = choose|g: int| eligible(b, xs, g);
        agenda::lemma_enabled(b, paths, xs, g);
    }
}

pub proof fn lemma_pick(b: Cta, picks: Seq<int>, g: int)
    requires
        scheduled(b, picks),
        ready(b, run(b, expand(b, picks)), g),
    ensures
        scheduled(b, picks.push(g)),
        expand(b, picks.push(g)) == append(
            expand(b, picks),
            g,
            width(b, run(b, expand(b, picks)), g),
        ),
{
    hide(ready);
    hide(run);
    assert(picks.push(g).drop_last() =~= picks);
}

/// Even a prefix with no services for some warps can finish unchanged.
pub proof fn lemma_finish(b: Cta, paths: Paths, picks: Seq<int>) -> (done: Seq<int>)
    requires
        paired(b, paths),
        scheduled(b, picks),
    ensures
        scheduled(b, done),
        picks.len() <= done.len() && done.take(picks.len() as int) == picks,
        expand(b, done).len() == spec_service_bound(lengths(paths)),
        finished(groups(run(b, expand(b, done)))),
    decreases spec_service_bound(lengths(paths)) - expand(b, picks).len(),
{
    hide(run);
    hide(balanced);
    hide(ready);
    hide(scheduled);
    hide(expand);
    hide(finished);
    hide(spec_service_bound);
    lemma_prefix(b, paths, picks);
    let s = expand(b, picks);
    let xs = run(b, s);
    if finished(groups(xs)) {
        assert(picks.take(picks.len() as int) =~= picks);
        picks
    } else {
        let g = choose|g: int| ready(b, xs, g);
        lemma_pick(b, picks, g);
        lemma_preserved(b, paths, s, g);
        let next = picks.push(g);
        lemma_prefix(b, paths, next);
        let done = lemma_finish(b, paths, next);
        assert(done.take(picks.len() as int) =~= picks) by {
            assert forall|i: int| 0 <= i < picks.len() implies done[i] == #[trigger] picks[i] by {
                assert(done.take(next.len() as int)[i] == next[i]);
            }
        }
        done
    }
}

/// An unbounded number of idle ticks is allowed between two dispatches,
/// but an enabled machine must eventually receive *some* next pick.
pub open spec fn served(b: Cta, history: spec_fn(nat) -> Seq<int>) -> bool {
    &&& forall|i: nat| scheduled(b, #[trigger] history(i))
    &&& forall|i: nat, j: nat|
        i < j ==> {
            &&& (#[trigger] history(i)).len() <= (#[trigger] history(j)).len()
            &&& history(j).take(history(i).len() as int) == history(i)
        }
    &&& forall|i: nat, g: int| #[trigger]
        ready(b, run(b, expand(b, history(i))), g) ==> exists|j: nat|
            j > i && (#[trigger] history(j)).len() > history(i).len()
}

pub proof fn lemma_return(b: Cta, paths: Paths, history: spec_fn(nat) -> Seq<int>, now: nat) -> (k:
    nat)
    requires
        paired(b, paths),
        served(b, history),
    ensures
        k >= now,
        forall|j: nat|
            j >= k ==> {
                let s = expand(b, #[trigger] history(j));
                &&& finished(groups(run(b, s)))
                &&& s.len() == spec_service_bound(lengths(paths))
            },
    decreases spec_service_bound(lengths(paths)) - history(now).len(),
{
    hide(paired);
    hide(scheduled);
    hide(expand);
    hide(run);
    hide(ready);
    hide(finished);
    hide(spec_service_bound);
    lemma_prefix(b, paths, history(now));
    if exists|j: nat| j > now && (#[trigger] history(j)).len() > history(now).len() {
        let j = choose|j: nat| j > now && (#[trigger] history(j)).len() > history(now).len();
        lemma_prefix(b, paths, history(j));
        lemma_return(b, paths, history, j)
    } else {
        let xs = run(b, expand(b, history(now)));
        if !finished(groups(xs)) {
            let g = choose|g: int| ready(b, xs, g);
            assert(exists|j: nat| j > now && (#[trigger] history(j)).len() > history(now).len());
        }
        assert forall|j: nat| j >= now implies #[trigger] history(j) == history(now) by {
            if j > now {
                assert(history(j).take(history(now).len() as int) =~= history(j));
            }
        }
        now
    }
}

} // verus!
