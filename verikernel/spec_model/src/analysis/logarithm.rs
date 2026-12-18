//! An order-theoretic inverse of the strict, positive exponential.
//! Only a finite, one-sided continuity bound is needed to rule out a gap.
use super::addition::*;
use super::exponential::*;
use super::limits::*;
use super::multiplication::*;
use super::positive::*;
use super::series::*;
use super::*;
use crate::opspec::value::exponential::*;

verus! {

impl Cut {
    /// A logarithm has a well-formed cut precisely on the positive domain.
    pub closed spec fn log(self) -> Cut {
        Cut { lower: ISet::new(|q: real| !self.le(Cut::point(q).exp())) }
    }
}

pub proof fn lemma_log_above(x: Cut, q: real)
    ensures
        x.log().above(q) == !x.le(Cut::point(q).exp()),
{
}

// If 0 < x < y, then x exp(d) < y for a sufficiently small positive
// native d. The degree-zero tail bound exp(d) <= 1 + 2d suffices.
proof fn small_step(x: Cut, y: Cut) -> (d: real)
    requires
        x.wf(),
        y.wf(),
        x.above(0real),
        !y.le(x),
    ensures
        0real < d,
        !y.le(x.product(Cut::point(d).exp())),
{
    let b = choose|q: real| y.above(q) && !x.above(q);
    lemma_separate(x, 0real, b);
    let r = lemma_raise(y, b);
    let h = (r - b) / (4real * b);
    let d = if h > 1real {
        1real
    } else {
        h
    };
    assert(h > 0real && 4real * b * h == r - b) by (nonlinear_arith)
        requires
            h == (r - b) / (4real * b),
            0real < b < r,
    ;
    let t = 1real + 2real * d;
    assert(b * t < r) by (nonlinear_arith)
        requires
            t == 1real + 2real * d,
            0real < b < r,
            4real * b * h == r - b,
            d <= h,
    ;
    let u = Cut::point(d);
    lemma_point(d);
    lemma_point(b);
    lemma_point(t);
    lemma_exp(u);
    lemma_series_upper(u, d, 0);
    lemma_linear_terms(d);
    assert(upper(d, 0) == t);
    let e = u.exp();
    let p = Cut::point(b);
    let v = Cut::point(t);
    lemma_endpoints(x, b);
    lemma_product(e, p);
    lemma_product(p, v);
    lemma_product_order(x, p, e);
    lemma_product_order(e, v, p);
    lemma_product_points(b, t);
    assert(!p.product(v).above(r));
    assert(!p.product(e).above(r));
    assert(!x.product(e).above(r));
    d
}

// The image of the exponential is cofinal at both ends of (0, infinity).
proof fn logarithm_bracket(x: Cut)
    requires
        x.wf(),
        x.above(0real),
    ensures
        (exists|p: real| x.log().above(p)),
        (exists|q: real| !x.log().above(q)),
{
    let b = lemma_raise(x, 0real);
    let a = 1real / b;
    assert(0real < a && 1real / a == b) by (nonlinear_arith)
        requires
            a == 1real / b,
            b > 0real,
    ;
    let z = Cut::point(a);
    lemma_point(a);
    lemma_exp(z);
    lemma_series_lower(z, a, 1);
    lemma_linear_terms(a);
    assert(z.exp().above(a));
    lemma_inverse_order(z.exp(), a);
    lemma_add_points(a, 0real);
    lemma_exp_neg(z);
    lemma_reciprocal(z.exp());
    lemma_endpoints(z.neg().exp(), b);
    assert(!z.neg().exp().above(b));
    lemma_log_above(x, -a);
    assert(x.log().above(-a));

    let r = choose|q: real| !x.above(q);
    lemma_separate(x, 0real, r);
    lemma_point(r);
    lemma_exp(Cut::point(r));
    lemma_series_lower(Cut::point(r), r, 1);
    lemma_linear_terms(r);
    lemma_endpoints(x, r);
    assert(x.le(Cut::point(r).exp()));
    lemma_log_above(x, r);
    assert(!x.log().above(r));
}

pub proof fn lemma_log_wf(x: Cut)
    requires
        x.wf(),
    ensures
        x.log().wf() == x.above(0real),
{
    let z = x.log();
    if !x.above(0real) {
        lemma_endpoints(x, 0real);
        assert forall|p: real| !z.above(p) by {
            lemma_log_above(x, p);
            lemma_point(p);
            lemma_exp(Cut::point(p));
            assert(x.le(Cut::point(p).exp()));
        }
        return;
    }
    logarithm_bracket(x);
    assert forall|p: real, q: real| p < q && #[trigger] z.above(q) implies #[trigger] z.above(
        p,
    ) by {
        lemma_log_above(x, p);
        lemma_log_above(x, q);
        lemma_point(p);
        lemma_point(q);
        lemma_point_order(p, q);
        lemma_exp_order(Cut::point(p), Cut::point(q));
        if x.le(Cut::point(p).exp()) {
            assert(x.le(Cut::point(q).exp()));
        }
    }
    assert forall|p: real| z.above(p) implies #[trigger] z.extends(p) by {
        lemma_log_above(x, p);
        lemma_point(p);
        lemma_exp(Cut::point(p));
        let d = small_step(Cut::point(p).exp(), x);
        lemma_point(d);
        lemma_add_points(p, d);
        lemma_exp_add(Cut::point(p), Cut::point(d));
        lemma_log_above(x, p + d);
        lemma_extend(z, p, p + d);
    }
}

/// The two possible gaps contradict the same short bracket straddling log(x).
pub proof fn lemma_exp_log(x: Cut)
    requires
        x.wf(),
        x.above(0real),
    ensures
        x.log().wf(),
        x.log().exp() == x,
{
    let z = x.log();
    lemma_log_wf(x);
    lemma_exp(z);
    let e = z.exp();
    if !x.le(e) {
        let d = small_step(e, x);
        let p = lemma_bracket(z, d);
        lemma_log_above(x, p + d);
        lemma_point(p);
        lemma_point(d);
        lemma_add_points(p, d);
        lemma_endpoints(z, p);
        lemma_add_order(Cut::point(p), z, Cut::point(d));
        lemma_add(z, Cut::point(d));
        lemma_point(p + d);
        lemma_exp_order(Cut::point(p + d), z.add(Cut::point(d)));
        lemma_exp_add(z, Cut::point(d));
        assert(x.le(e.product(Cut::point(d).exp())));
    }
    if !e.le(x) {
        let d = small_step(x, e);
        let p = lemma_bracket(z, d);
        lemma_endpoints(z, p + d);
        lemma_log_above(x, p);
        let a = Cut::point(p);
        let b = Cut::point(d);
        lemma_point(p);
        lemma_point(d);
        lemma_point(p + d);
        lemma_exp(a);
        lemma_exp(b);
        lemma_order(x, a.exp());
        lemma_product_order(a.exp(), x, b.exp());
        lemma_add_points(p, d);
        lemma_exp_order(z, Cut::point(p + d));
        lemma_exp_add(a, b);
        assert(e.le(x.product(b.exp())));
    }
    lemma_order(e, x);
}

pub proof fn lemma_log_exp(x: Cut)
    requires
        x.wf(),
    ensures
        x.exp().log() == x,
{
    lemma_exp(x);
    lemma_exp_log(x.exp());
    lemma_exp_order(x.exp().log(), x);
    lemma_exp_order(x, x.exp().log());
    lemma_order(x, x.exp().log());
}

/// Transport strict rational exponential bounds to a reciprocal logarithm.
/// Use strict comparisons on both sides: a midpoint is not an interior point.
pub proof fn lemma_inverse_log_order(x: Cut, a: real, b: real)
    requires
        x.wf(),
        x.above(0real),
        0real < a,
        0real < b,
        !x.le(Cut::point(a).exp()),
        !Cut::point(b).exp().le(x),
    ensures
        x.log().wf(),
        x.log().above(0real),
        x.log().reciprocal().wf(),
        x.log().reciprocal().above(0real),
        x.log().reciprocal().above(1real / b),
        x.log().reciprocal().below(1real / a),
{
    lemma_exp_log(x);
    lemma_log_above(x, a);
    lemma_point(b);
    lemma_exp_order(Cut::point(b), x.log());
    lemma_endpoints(x.log(), b);
    lemma_reciprocal(x.log());
    lemma_inverse_order(x.log(), a);
    lemma_inverse_order(x.log(), b);
}

pub proof fn lemma_inverse_log_cell()
    ensures
        ({
            let y = Cut::point(2real).log().reciprocal();
            &&& y.wf()
            &&& y.above(24204405real / 16777216real)
            &&& y.below(24204407real / 16777216real)
        }),
{
    let a = 16777216real / 24204407real;
    let b = 16777216real / 24204405real;
    let x = Cut::point(2real);
    lemma_point(2real);
    lemma_point(a);
    lemma_point(b);
    lemma_exp(Cut::point(a));
    lemma_exp(Cut::point(b));
    lemma_series_upper(Cut::point(a), a, 9);
    lemma_series_lower(Cut::point(b), b, 9);
    log_two_bounds();
    assert(upper(a, 9) < 2real);
    assert(!Cut::point(a).exp().above(upper(a, 9)));
    assert(x.above(upper(a, 9)));
    assert(Cut::point(b).exp().above(2real));
    lemma_inverse_log_order(x, a, b);
}

} // verus!
