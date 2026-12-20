//! Proof laws for range enclosure of exponential-weighted normalized averages.
use super::addition::*;
use super::exponential::*;
use super::quotient::*;
use super::ring::*;
use super::weighted::*;
use crate::model_proofs::analysis::cut as cut_proofs;
use crate::model_proofs::analysis::weighted as weighted_proofs;
use verimath_model::analysis::exponential::weighted::*;
use verimath_model::analysis::*;
use vstd::prelude::*;

verus! {

proof fn both_signs(x: Cut, bound: Cut)
    requires
        x.wf(),
        x.abs().le(bound),
    ensures
        x.le(bound),
        x.neg().le(bound),
        x.neg().wf(),
{
    cut_proofs::lemma_point(0real);
    lemma_neg(x);
    lemma_abs(x);
    cut_proofs::lemma_order(x, Cut::point(0real));
    cut_proofs::lemma_order(x.neg(), Cut::point(0real));
}

proof fn bounded_sum(x: Cut, y: Cut, a: Cut, b: Cut)
    requires
        x.wf(),
        y.wf(),
        a.wf(),
        b.wf(),
        x.abs().le(a),
        y.abs().le(b),
    ensures
        x.add(y).abs().le(a.add(b)),
{
    both_signs(x, a);
    both_signs(y, b);
    lemma_neg_add(x, y);
    let positive = x.add(y).nonnegative();
    let u = if positive {
        x
    } else {
        x.neg()
    };
    let v = if positive {
        y
    } else {
        y.neg()
    };
    lemma_add_order(u, a, v);
    lemma_add(a, v);
    lemma_add_order(v, b, a);
    lemma_add(a, b);
}

// Use the forward direction on a term and the reverse direction only when
// the whole mass is positive. Neither direction requires a sign for x.
proof fn weighted_bound(x: Cut, weight: Cut, bound: Cut)
    requires
        x.wf(),
        weight.wf(),
        weight.nonnegative(),
        bound.wf(),
    ensures
        x.abs().le(bound) ==> weight.mul(x).abs().le(weight.mul(bound)),
        weight.above(0real) && weight.mul(x).abs().le(weight.mul(bound)) ==> x.abs().le(bound),
{
    lemma_abs(x);
    lemma_mul(weight, x);
    lemma_mul_neg(weight, x);
    lemma_abs(weight.mul(x));
    lemma_mul(weight, x.abs());
    assert(weight.mul(x).abs() == weight.mul(x.abs()));
    lemma_mul(weight, bound);
    lemma_mul_order(x.abs(), bound, weight);
}

/// The numerator estimate also covers the empty sum. Only a nonempty
/// active set gives a quotient; masked storage has no value obligation.
pub proof fn lemma_fold_bound(xs: Samples, lo: int, hi: int, shift: Cut, bound: Cut)
    requires
        xs.wf(),
        0 <= lo <= hi <= xs.active.len(),
        shift.wf(),
        bound.wf(),
        bound.nonnegative(),
        forall|i: int| lo <= i < hi && #[trigger] xs.active[i] ==> xs.values[i].abs().le(bound),
    ensures
        ({
            let p = xs.fold(lo, hi, shift);
            &&& p.wf()
            &&& p.mass.mul(bound).wf()
            &&& p.numerator.abs().le(p.mass.mul(bound))
            &&& !xs.has_active(lo, hi) ==> p == Totals::zero() && p.normalized() == None
            &&& xs.has_active(lo, hi) ==> {
                let y = p.numerator.div(p.mass);
                &&& p.mass.above(0real)
                &&& p.normalized() == Some(y)
                &&& y.wf()
                &&& y.abs().le(bound)
            }
        }),
    decreases hi - lo,
{
    let p = xs.fold(lo, hi, shift);
    weighted_proofs::lemma_fold(xs, lo, hi, shift);
    lemma_mul(p.mass, bound);
    cut_proofs::lemma_point(0real);
    if !xs.has_active(lo, hi) {
        lemma_mul_zero(bound);
    } else {
        let i = hi - 1;
        let prefix = xs.fold(lo, i, shift);
        let t = xs.term(i, shift);
        lemma_fold_bound(xs, lo, i, shift, bound);
        weighted_proofs::lemma_term(xs, i, shift);
        if xs.active[i] {
            weighted_bound(xs.values[i], t.mass, bound);
        } else {
            lemma_mul_zero(bound);
        }
        lemma_mul(t.mass, bound);
        bounded_sum(prefix.numerator, t.numerator, prefix.mass.mul(bound), t.mass.mul(bound));
        lemma_mul(prefix.mass, bound);
        lemma_distributive(bound, prefix.mass, t.mass);
        assert(p.numerator.abs().le(p.mass.mul(bound)));

        let y = p.numerator.div(p.mass);
        lemma_div(p.numerator, p.mass);
        lemma_mul(y, p.mass);
        weighted_bound(y, p.mass, bound);
    }
}

/// Apply to a value and the normalized result of `lemma_fold_bound`.
pub proof fn lemma_difference_bound(v: Cut, y: Cut, bound: Cut)
    requires
        v.wf(),
        y.wf(),
        bound.wf(),
        v.abs().le(bound),
        y.abs().le(bound),
    ensures
        v.sub(y).wf(),
        v.sub(y).abs().le(bound.add(bound)),
        v.sub(y).abs().le(Cut::point(2real).mul(bound)),
{
    lemma_neg(y);
    lemma_abs(y);
    lemma_sub(v, y);
    bounded_sum(v, y.neg(), bound, bound);
    cut_proofs::lemma_point(1real);
    cut_proofs::lemma_point(2real);
    lemma_add_points(1real, 1real);
    lemma_distributive(bound, Cut::point(1real), Cut::point(1real));
    lemma_mul_one(bound);
    lemma_mul(Cut::point(2real), bound);
}

proof fn empty_control(score: Cut, value: Cut) {
    let zero = Cut::point(0real);
    let xs = Samples { scores: seq![score], values: seq![value], active: seq![false] };
    cut_proofs::lemma_point(0real);
    assert forall|i: int| 0 <= i < xs.active.len() implies !#[trigger] xs.active[i] by {}
    lemma_fold_bound(xs, 0, 0, zero, zero);
    lemma_fold_bound(xs, 0, 1, zero, zero);
    assert(xs.fold(0, 0, zero) == Totals::zero());
    assert(xs.fold(0, 1, zero) == Totals::zero());
    assert(xs.fold(0, 1, zero).normalized() == None);
}

// A negative endpoint attains both bounds. Neither the large masked value
// nor its arbitrary score can change the answer or justify a tighter bound.
proof fn endpoint_control(masked_score: Cut) {
    let zero = Cut::point(0real);
    let bound = Cut::point(3real);
    let x = Cut::point(-3real);
    let xs = Samples {
        scores: seq![zero, masked_score],
        values: seq![x, Cut::point(1000000real)],
        active: seq![true, false],
    };
    cut_proofs::lemma_point(0real);
    cut_proofs::lemma_point(3real);
    cut_proofs::lemma_point(-3real);
    lemma_abs_point(-3real);
    assert forall|i: int| 0 <= i < 2 && #[trigger] xs.active[i] implies i == 0 by {}
    assert(xs.active[0]);
    lemma_fold_bound(xs, 0, 2, zero, bound);
    let p = xs.fold(0, 2, zero);
    let y = p.numerator.div(p.mass);
    lemma_neg(zero);
    lemma_exp_zero();
    lemma_mul_one(x);
    lemma_add_points(0real, -3real);
    lemma_add_points(0real, 1real);
    lemma_add_points(1real, 0real);
    lemma_add_points(-3real, 0real);
    assert(xs.fold(0, 0, zero) == Totals::zero());
    assert(xs.fold(0, 1, zero) == (Totals { mass: Cut::point(1real), numerator: x }));
    assert(p == xs.fold(0, 1, zero));
    lemma_div_points(-3real, 1real);
    assert(p.normalized() == Some(x));
    assert(y.abs() == bound);
    lemma_difference_bound(bound, y, bound);
    lemma_add_points(3real, 3real);
    lemma_abs_point(6real);
    assert(bound.sub(y).abs() == Cut::point(6real));
    cut_proofs::lemma_point(2real);
    assert(y.abs().above(2real));
    assert(!y.abs().le(Cut::point(2real)));
    assert(!xs.values[0].abs().le(Cut::point(2real)));
}

} // verus!
