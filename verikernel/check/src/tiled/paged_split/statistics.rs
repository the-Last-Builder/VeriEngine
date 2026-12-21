//! Range and non-emptiness of a causal softmax prefix. A maximum is
//! attained at an active key, whose shifted exponential contributes one.
use super::distance::*;
use super::estimate::*;
use super::merge::*;
use super::ratio::*;
use verimath_check::model_proofs::analysis::{weighted::*, weighted_range::*};
use vstd::prelude::*;

verus! {

pub open spec fn good(xs: Samples) -> bool {
    &&& xs.wf()
    &&& 0 < xs.active.len() <= 4096
    &&& forall|j: int|
        0 <= j < xs.active.len() ==> {
            &&& #[trigger] xs.active[j]
            &&& bounded(xs.values[j], 1real)
            &&& bounded(xs.scores[j], 13real)
        }
}

pub open spec fn peak(scores: Seq<Cut>, lo: int, end: int) -> Cut
    decreases end - lo,
{
    if end <= lo {
        pt(-16real)
    } else {
        greater(peak(scores, lo, end - 1), scores[end - 1])
    }
}

pub open spec fn summary(xs: Samples, lo: int, end: int) -> Partial {
    let m = peak(xs.scores, lo, end);
    Partial { peak: m, sum: xs.fold(lo, end, m) }
}

pub open spec fn attained(xs: Samples, lo: int, end: int, m: Cut) -> bool {
    exists|i: int| lo <= i < end && #[trigger] xs.scores[i] == m
}

pub open spec fn covers(xs: Samples, lo: int, end: int, m: Cut) -> bool {
    forall|i: int| lo <= i < end ==> (#[trigger] xs.scores[i]).le(m)
}

pub proof fn maximum_at(xs: Samples, lo: int, end: int)
    requires
        good(xs),
        0 <= lo <= end <= xs.active.len(),
    ensures
        ({
            let m = peak(xs.scores, lo, end);
            &&& m.wf() && covers(xs, lo, end, m)
            &&& lo < end ==> attained(xs, lo, end, m) && bounded(m, 13real)
        }),
    decreases end - lo,
{
    lemma_point(-16real);
    if lo < end {
        let j = end - 1;
        maximum_at(xs, lo, j);
        let x = xs.scores[j];
        let old = peak(xs.scores, lo, j);
        let m = peak(xs.scores, lo, end);
        assert(xs.active[j]);
        maximum(old, x);
        if lo == j {
            enclosure(x, 13real);
            lemma_point_order(-16real, -13real);
            assert(old.le(x));
        }
        assert(m == greater(old, x));
        assert(attained(xs, lo, end, m));
        assert forall|i: int| lo <= i < end implies (#[trigger] xs.scores[i]).le(m) by {
            if i < j {
                assert(xs.scores[i].le(old));
            }
        }
    }
}

pub proof fn term(xs: Samples, i: int, m: Cut)
    requires
        good(xs),
        0 <= i < xs.active.len(),
        m.wf(),
        xs.scores[i].le(m),
    ensures
        ({
            let t = xs.term(i, m);
            &&& t.wf() && bounded(t.mass, 1real) && bounded(t.numerator, 1real)
            &&& xs.scores[i] == m ==> t.mass == pt(1real)
        }),
{
    assert(xs.active[i]);
    scaled_exp(xs.scores[i], m);
    product_bound(xs.term(i, m).mass, xs.values[i], 1real, 1real);
}

pub proof fn totals(xs: Samples, lo: int, end: int, m: Cut)
    requires
        good(xs),
        0 <= lo <= end <= xs.active.len(),
        m.wf(),
        covers(xs, lo, end, m),
    ensures
        ({
            let p = xs.fold(lo, end, m);
            &&& p.wf()
            &&& bounded(p.mass, (end - lo) as real)
            &&& bounded(p.numerator, (end - lo) as real)
            &&& attained(xs, lo, end, m) ==> pt(1real).le(p.mass)
        }),
    decreases end - lo,
{
    lemma_fold(xs, lo, end, m);
    if lo == end {
        native(0real, 0real, 0real);
    } else {
        let j = end - 1;
        totals(xs, lo, j, m);
        term(xs, j, m);
        let p = xs.fold(lo, j, m);
        let t = xs.term(j, m);
        let n = (j - lo) as real;
        plus_bound(p.mass, t.mass, n, 1real);
        plus_bound(p.numerator, t.numerator, n, 1real);
        lemma_point(0real);
        lemma_add_order(pt(0real), p.mass, t.mass);
        lemma_add_order(pt(0real), t.mass, p.mass);
        lemma_add_zero(p.mass);
        lemma_add_zero(t.mass);
        lemma_add(pt(0real), p.mass);
        lemma_add(pt(0real), t.mass);
        lemma_add(p.mass, t.mass);
        if attained(xs, lo, end, m) && xs.scores[j] != m {
            assert(attained(xs, lo, j, m));
        }
    }
}

pub proof fn component(xs: Samples, lo: int, end: int)
    requires
        good(xs),
        0 <= lo < end <= xs.active.len(),
        512 <= end - lo <= 2048,
        super::mass::bounded_scores(xs),
    ensures
        ({
            let t = summary(xs, lo, end);
            &&& t.legal()
            &&& bounded(t.peak, 13real) && bounded(t.sum.numerator, 2048real) && bounded(
                t.sum.mass,
                2048real,
            )
            &&& pt(256real).le(t.sum.mass)
        }),
{
    maximum_at(xs, lo, end);
    totals(xs, lo, end, peak(xs.scores, lo, end));
    super::mass::peak_bound(xs, lo, end);
    super::mass::lower(xs, lo, end, peak(xs.scores, lo, end));
    lemma_point_order(256real, (end - lo) as real / 2real);
    lemma_point_order(240real, 256real);
    lemma_point_order((end - lo) as real, 2048real);
    lemma_point_order(2048real, 2304real);
    lemma_point_order(13real, 16real);
}

pub proof fn attention(xs: Samples)
    requires
        good(xs),
    ensures
        ({
            let p = xs.fold(0, xs.active.len() as int, pt(0real));
            &&& p.wf() && p.mass.above(0real)
            &&& bounded(normalized(p), 1real)
        }),
{
    let n = xs.active.len() as int;
    assert(xs.active[0]);
    assert(xs.has_active(0, n));
    lemma_point(0real);
    lemma_point(1real);
    lemma_fold_bound(xs, 0, n, pt(0real), pt(1real));
}

pub open spec fn halves(xs: Samples) -> Pair {
    Pair { a: summary(xs, 0, 2048), b: summary(xs, 2048, xs.active.len() as int) }
}

pub proof fn disjoint(xs: Samples)
    requires
        good(xs),
        2560 <= xs.active.len(),
        super::mass::bounded_scores(xs),
    ensures
        halves(xs).legal(),
        halves(xs).out() == normalized(xs.fold(0, xs.active.len() as int, pt(0real))),
        bounded(halves(xs).out(), 1real),
        pt(1280real).le(halves(xs).total().mass),
{
    let n = xs.active.len() as int;
    attention(xs);
    component(xs, 0, 2048);
    component(xs, 2048, n);
    assert(xs.active[0]);
    let p = halves(xs);
    reunite(xs, n, p);
    super::mass::peak_bound(xs, 0, 2048);
    super::mass::peak_bound(xs, 2048, n);
    maximum(p.a.peak, p.b.peak);
    maximum_at(xs, 0, 2048);
    maximum_at(xs, 2048, n);
    assert forall|i: int| 0 <= i < n implies (#[trigger] xs.scores[i]).le(p.top()) by {
        if i < 2048 {
            assert(xs.scores[i].le(p.a.peak));
        } else {
            assert(xs.scores[i].le(p.b.peak));
        }
    }
    super::mass::lower(xs, 0, n, p.top());
    lemma_point_order(1280real, (n as real) / 2real);
}

} // verus!
