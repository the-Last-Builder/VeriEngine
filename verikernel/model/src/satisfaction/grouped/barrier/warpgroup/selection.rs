//! Simultaneously ready picks share a CTA generation but no physical warp.
//! Readiness depends on the selected locals and already released visits only.
use super::*;

verus! {

proof fn lemma_peer(b: Cta, xs: Seq<Local>, g: int, h: int)
    requires
        ready(b, xs, g),
        ready(b, xs, h),
    ensures
        g < h ==> g + width(b, xs, g) <= h,
        xs[g].visits.len() <= xs[h].visits.len(),
{
    hide(together);
    hide(fixed);
    if g < h < g + width(b, xs, g) {
        // A follower fetches the collective too, so cannot issue alone.
        assert(together(b, h, xs[h]));
        assert(leader(h) == g);
    }
    if xs[h].visits.len() < xs[g].visits.len() {
        lemma_waiting(b, xs, g, xs[h].visits.len() as int, h);
    }
}

pub proof fn lemma_independent(b: Cta, xs: Seq<Local>, g: int, h: int)
    requires
        ready(b, xs, g),
        ready(b, xs, h),
        g != h,
    ensures
        g + width(b, xs, g) <= h || h + width(b, xs, h) <= g,
        xs[g].visits.len() == xs[h].visits.len(),
{
    hide(ready);
    hide(width);
    lemma_peer(b, xs, g, h);
    lemma_peer(b, xs, h, g);
}

pub open spec fn visits_extend(xs: Seq<Local>, ys: Seq<Local>) -> bool {
    &&& ys.len() == xs.len()
    &&& forall|i: int|
        0 <= i < xs.len() ==> {
            let a = xs[i].visits;
            let v = (#[trigger] ys[i]).visits;
            &&& a.len() <= v.len()
            &&& forall|k: int| 0 <= k < a.len() ==> #[trigger] v[k] == a[k]
        }
}

/// Even several later arrivals elsewhere cannot undo an existing release.
pub proof fn lemma_persistent(b: Cta, xs: Seq<Local>, ys: Seq<Local>, g: int)
    requires
        ready(b, xs, g),
        visits_extend(xs, ys),
        forall|i: int| g <= i < g + width(b, xs, g) ==> #[trigger] ys[i] == xs[i],
    ensures
        ready(b, ys, g),
        width(b, ys, g) == width(b, xs, g),
        forall|i: int| g <= i < g + width(b, ys, g) ==> #[trigger] ys[i] == xs[i],
{
    hide(together);
    hide(fixed);
    assert forall|i: int| g <= i < g + width(b, xs, g) implies #[trigger] eligible(b, ys, i) by {
        assert(ys[i] == xs[i]);
        assert(eligible(b, xs, i));
        assert forall|k: int| 0 <= k < ys[i].visits.len() implies #[trigger] released(
            b,
            ys,
            k,
            ys[i].visits[k],
        ) by {
            assert(released(b, xs, k, xs[i].visits[k]));
            assert forall|j: int| 0 <= j < ys.len() implies {
                let v = (#[trigger] ys[j]).visits;
                &&& k < v.len() && v[k] == ys[i].visits[k]
            } by {
                assert(k < xs[j].visits.len());
                assert(ys[j].visits[k] == xs[j].visits[k]);
            }
        }
    }
}

/// A dispatch confined to h's original range leaves g's entire pick intact.
pub proof fn lemma_frame(b: Cta, xs: Seq<Local>, ys: Seq<Local>, g: int, h: int)
    requires
        ready(b, xs, g),
        ready(b, xs, h),
        g != h,
        visits_extend(xs, ys),
        forall|i: int|
            0 <= i < xs.len() && !(h <= i < h + width(b, xs, h)) ==> #[trigger] ys[i] == xs[i],
    ensures
        ready(b, ys, g),
        width(b, ys, g) == width(b, xs, g),
        forall|i: int| g <= i < g + width(b, ys, g) ==> #[trigger] ys[i] == xs[i],
{
    hide(together);
    hide(fixed);
    hide(visits_extend);
    lemma_independent(b, xs, g, h);
    lemma_persistent(b, xs, ys, g);
}

pub proof fn lemma_finished(b: Cta, xs: Seq<Local>)
    requires
        finished(groups(xs)),
    ensures
        forall|g: int| !(#[trigger] ready(b, xs, g)),
{
    hide(together);
    hide(fixed);
    assert forall|g: int| !(#[trigger] ready(b, xs, g)) by {
        if ready(b, xs, g) {
            assert(groups(xs)[g].status is Retired);
        }
    }
}

} // verus!
