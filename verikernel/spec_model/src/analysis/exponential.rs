//! The Taylor construction on nonnegative arguments extends to the entire
//! additive group by reciprocation. No step chooses a native irrational.
use super::addition::*;
use super::multiplication::*;
use super::positive::*;
use super::series::*;
use super::*;
use crate::opspec::value::exponential::{poly, poly_monotone, poly_product};

verus! {

impl Cut {
    #[verifier::opaque]
    pub open spec fn exp(self) -> Cut {
        if self.nonnegative() {
            self.exp_nonnegative()
        } else {
            self.neg().exp_nonnegative().reciprocal()
        }
    }
}

// A nonnegative sum may have a zero summand. Clamp a negative native
// witness to zero, not the cut or the mathematical argument itself.
proof fn sum_witness(x: Cut, y: Cut, t: real) -> (pair: (real, real))
    requires
        x.wf(),
        y.wf(),
        sample(x.add(y), t),
    ensures
        sample(x, pair.0),
        sample(y, pair.1),
        t <= pair.0 + pair.1,
{
    if t == 0real {
        (0real, 0real)
    } else {
        let (a, b) = lemma_add_elim(x, y, t);
        (
            if a < 0real {
                0real
            } else {
                a
            },
            if b < 0real {
                0real
            } else {
                b
            },
        )
    }
}

proof fn sum_sample(x: Cut, y: Cut, a: real, b: real)
    requires
        x.wf(),
        y.wf(),
        x.nonnegative(),
        y.nonnegative(),
        sample(x, a),
        sample(y, b),
    ensures
        sample(x.add(y), a + b),
{
    if a > 0real {
        let p = lemma_raise(x, a);
        let q = b - (p - a) / 2real;
        assert(y.above(q));
        lemma_add_intro(x, y, p, q, a + b);
    } else if b > 0real {
        let q = lemma_raise(y, b);
        let p = -(q - b) / 2real;
        assert(x.above(p));
        lemma_add_intro(x, y, p, q, a + b);
    }
}

// Inner triangle of the finite convolution gives the lower product bound.
proof fn series_add_le(x: Cut, y: Cut)
    requires
        x.wf(),
        y.wf(),
        x.nonnegative(),
        y.nonnegative(),
    ensures
        x.add(y).exp_nonnegative().le(x.exp_nonnegative().product(y.exp_nonnegative())),
{
    let u = x.exp_nonnegative();
    let v = y.exp_nonnegative();
    let w = x.add(y).exp_nonnegative();
    lemma_series(x);
    lemma_series(y);
    assert forall|q: real| w.above(q) implies u.product(v).above(q) by {
        let (t, n) = lemma_series_elim(x.add(y), q);
        let (a, b) = sum_witness(x, y, t);
        poly_monotone(t, a + b, n, n);
        poly_product(a, b, n);
        let p = Cut::point(poly(a, n));
        let r = Cut::point(poly(b, n));
        poly_monotone(a, a, n, n);
        poly_monotone(b, b, n, n);
        lemma_point(poly(a, n));
        lemma_point(poly(b, n));
        assert forall|k: real| p.above(k) implies u.above(k) by {
            lemma_series_intro(x, a, n, k);
        }
        assert forall|k: real| r.above(k) implies v.above(k) by {
            lemma_series_intro(y, b, n, k);
        }
        lemma_product_points(poly(a, n), poly(b, n));
        lemma_product_order(p, u, r);
        lemma_product_order(r, v, u);
        lemma_product(u, r);
        lemma_product(u, v);
        assert(p.product(r).above(q));
        assert(u.product(r).above(q));
    }
}

// A common degree encloses the two finite witnesses. The outer triangle
// then supplies a witness for the sum, without rearranging infinite series.
proof fn series_product_le(x: Cut, y: Cut)
    requires
        x.wf(),
        y.wf(),
        x.nonnegative(),
        y.nonnegative(),
    ensures
        x.exp_nonnegative().product(y.exp_nonnegative()).le(x.add(y).exp_nonnegative()),
{
    let u = x.exp_nonnegative();
    let v = y.exp_nonnegative();
    let z = x.add(y);
    assert forall|q: real| u.product(v).above(q) implies z.exp_nonnegative().above(q) by {
        if q < 0real {
            lemma_linear_terms(0real);
            lemma_series_intro(z, 0real, 0, q);
        } else {
            let (p, r) = lemma_product_elim(u, v, q);
            let (a, n) = lemma_series_elim(x, p);
            let (b, m) = lemma_series_elim(y, r);
            let k = if n > m {
                n
            } else {
                m
            };
            poly_monotone(a, a, n, k);
            poly_monotone(b, b, m, k);
            poly_product(a, b, k);
            assert(q < poly(a, k) * poly(b, k)) by (nonlinear_arith)
                requires
                    0real < p < poly(a, k),
                    0real < r < poly(b, k),
                    q < p * r,
            ;
            sum_sample(x, y, a, b);
            lemma_series_intro(z, a + b, 2 * k, q);
        }
    }
}

pub proof fn lemma_exp(x: Cut)
    requires
        x.wf(),
    ensures
        x.exp().wf(),
        x.exp().above(0real),
        x.exp().nonnegative(),
        x.nonnegative() ==> x.exp() == x.exp_nonnegative() && Cut::point(1real).le(x.exp()),
        x.above(0real) ==> x.exp().above(1real),
{
    reveal(Cut::exp);
    if x.nonnegative() {
        lemma_series(x);
        if x.above(0real) {
            let a = lemma_raise(x, 0real);
            lemma_linear_terms(a);
            lemma_series_intro(x, a, 1, 1real);
        }
    } else {
        let q = choose|q: real| Cut::point(0real).above(q) && !x.above(q);
        assert(q < 0real);
        lemma_neg(x);
        lemma_neg_order(x, 0real);
        assert(x.neg().above(0real));
        lemma_series(x.neg());
        lemma_reciprocal(x.neg().exp_nonnegative());
    }
}

pub proof fn lemma_exp_zero()
    ensures
        Cut::point(0real).exp() == Cut::point(1real),
{
    lemma_point(0real);
    lemma_series_zero();
    lemma_exp(Cut::point(0real));
}

pub proof fn lemma_exp_neg(x: Cut)
    requires
        x.wf(),
    ensures
        x.neg().exp() == x.exp().reciprocal(),
        x.exp().product(x.neg().exp()) == Cut::point(1real),
{
    reveal(Cut::exp);
    let zero = Cut::point(0real);
    lemma_point(0real);
    lemma_neg(x);
    lemma_exp(x);
    lemma_exp(x.neg());
    lemma_reciprocal(x.exp());
    if !x.nonnegative() {
        lemma_order(x, zero);
        lemma_sub_order(zero, x);
        lemma_add(zero, x.neg());
        lemma_add_zero(x.neg());
        lemma_inverse_inverse(x.neg().exp());
    } else if x.neg().nonnegative() {
        lemma_sub_order(zero, x);
        lemma_add(zero, x.neg());
        lemma_add_zero(x.neg());
        lemma_order(x, zero);
        assert(x == zero);
        lemma_add_points(0real, 0real);
        lemma_exp_zero();
        lemma_product_one(x.exp().reciprocal());
        lemma_product(x.exp(), x.exp().reciprocal());
    }
}

proof fn series_add(x: Cut, y: Cut)
    requires
        x.wf(),
        y.wf(),
        x.nonnegative(),
        y.nonnegative(),
    ensures
        x.add(y).nonnegative(),
        x.add(y).exp() == x.exp().product(y.exp()),
{
    let z = x.add(y);
    lemma_add(x, y);
    lemma_point(0real);
    lemma_add_zero(y);
    lemma_add(Cut::point(0real), y);
    lemma_add_order(Cut::point(0real), x, y);
    assert(y.le(z) && z.nonnegative());
    lemma_exp(x);
    lemma_exp(y);
    lemma_exp(z);
    series_add_le(x, y);
    series_product_le(x, y);
    lemma_product(x.exp(), y.exp());
    lemma_order(z.exp(), x.exp().product(y.exp()));
}

proof fn nonnegative_sum(x: Cut, y: Cut)
    requires
        x.wf(),
        y.wf(),
        x.add(y).nonnegative(),
        x.nonnegative() || !y.nonnegative(),
    ensures
        x.add(y).exp() == x.exp().product(y.exp()),
{
    if !y.nonnegative() {
        let z = x.add(y);
        lemma_add(x, y);
        lemma_neg(y);
        lemma_sub(x, y.neg());
        lemma_point(0real);
        lemma_order(y, Cut::point(0real));
        lemma_sub_order(Cut::point(0real), y);
        lemma_add(Cut::point(0real), y.neg());
        lemma_add_zero(y.neg());
        assert(y.neg().nonnegative());
        series_add(z, y.neg());
        lemma_exp_neg(y);
        lemma_exp(z);
        lemma_exp(y);
        lemma_exp(y.neg());
        lemma_product_assoc(z.exp(), y.neg().exp(), y.exp());
        lemma_product(y.exp(), y.neg().exp());
        lemma_product_one(z.exp());
    } else {
        series_add(x, y);
    }
}

// Cancel the nonpositive summand first. At most one can be strictly
// negative when the sum is nonnegative.
proof fn add_above_zero(x: Cut, y: Cut)
    requires
        x.wf(),
        y.wf(),
        x.add(y).nonnegative(),
    ensures
        x.add(y).exp() == x.exp().product(y.exp()),
{
    lemma_point(0real);
    if !x.nonnegative() {
        lemma_add(x, y);
        lemma_exp(x);
        lemma_exp(y);
        lemma_product(x.exp(), y.exp());
        nonnegative_sum(y, x);
    } else {
        nonnegative_sum(x, y);
    }
}

proof fn neg_sum(x: Cut, y: Cut)
    requires
        x.wf(),
        y.wf(),
    ensures
        x.add(y).neg() == x.neg().add(y.neg()),
{
    let z = x.add(y);
    lemma_add(x, y);
    lemma_neg(x);
    lemma_neg(y);
    lemma_neg(z);
    lemma_sub(x, y.neg());
    lemma_add(y.neg(), z);
    lemma_add_assoc(x.neg(), y.neg(), z);
    lemma_add(x.neg(), y.neg());
    lemma_add(x, x.neg());
    let p = x.neg().add(y.neg());
    assert(p.add(z) == Cut::point(0real));
    lemma_sub(p, z.neg());
    lemma_point(0real);
    lemma_add(Cut::point(0real), z.neg());
    lemma_add_zero(z.neg());
}

pub proof fn lemma_exp_add(x: Cut, y: Cut)
    requires
        x.wf(),
        y.wf(),
    ensures
        x.add(y).exp() == x.exp().product(y.exp()),
{
    let z = x.add(y);
    lemma_add(x, y);
    if z.nonnegative() {
        add_above_zero(x, y);
    } else {
        lemma_point(0real);
        lemma_neg(z);
        lemma_neg(x);
        lemma_neg(y);
        neg_sum(x, y);
        lemma_sub_order(Cut::point(0real), z);
        lemma_add(Cut::point(0real), z.neg());
        lemma_add_zero(z.neg());
        lemma_order(z, Cut::point(0real));
        add_above_zero(x.neg(), y.neg());
        lemma_exp(x.neg());
        lemma_exp(y.neg());
        lemma_exp_neg(z.neg());
        lemma_exp_neg(x.neg());
        lemma_exp_neg(y.neg());
        lemma_inverse_product(x.neg().exp(), y.neg().exp());
    }
}

/// Exact rescaling. The named physical operations still need their own
/// rounding and execution proof; no such operation is assumed exact here.
pub proof fn lemma_exp_sub(x: Cut, y: Cut)
    requires
        x.wf(),
        y.wf(),
    ensures
        x.sub(y).exp().product(y.exp()) == x.exp(),
{
    lemma_sub(x, y);
    lemma_exp_add(x.sub(y), y);
}

pub proof fn lemma_exp_order(x: Cut, y: Cut)
    requires
        x.wf(),
        y.wf(),
    ensures
        x.exp().le(y.exp()) == x.le(y),
{
    let d = x.sub(y);
    let one = Cut::point(1real);
    lemma_point(1real);
    lemma_exp(x);
    lemma_exp(y);
    lemma_sub(x, y);
    lemma_sub_order(x, y);
    lemma_exp(d);
    lemma_exp_sub(x, y);
    lemma_product_one(y.exp());
    lemma_product(one, y.exp());
    lemma_product_order(d.exp(), one, y.exp());
    if x.le(y) {
        let e = y.sub(x);
        lemma_sub(y, x);
        lemma_sub_order(y, x);
        lemma_exp(e);
        lemma_exp_sub(y, x);
        lemma_product_one(x.exp());
        lemma_product(one, x.exp());
        lemma_product_order(one, e.exp(), x.exp());
    } else {
        assert(d.exp().above(1real));
        assert(!d.exp().le(one));
    }
}

} // verus!
