//! Stability of a normalized pair in numerator units. The same residual
//! lemma handles perturbations at the graph boundary and the final RCP.
use super::distance::*;
use super::estimate::*;
use verimath_check::model_proofs::analysis::weighted_residual::*;
pub use verimath_model::analysis::exponential::weighted::{Samples, Totals};
use vstd::prelude::*;

verus! {

pub open spec fn normalized(p: Totals) -> Cut {
    p.numerator.div(p.mass)
}

pub open spec fn close(x: Totals, y: Totals, e: real) -> bool {
    near(x.mass, y.mass, e) && near(x.numerator, y.numerator, e)
}

pub proof fn quotient(p: Totals)
    requires
        p.mass.wf(),
        p.mass.above(0real),
        p.numerator.wf(),
    ensures
        normalized(p).wf(),
        normalized(p).mul(p.mass) == p.numerator,
        p.numerator.mul(pt(1real).div(p.mass)) == normalized(p),
{
    let n = p.numerator;
    let d = p.mass;
    lemma_point(0real);
    lemma_point(1real);
    assert(!pt(0real).above(0real));
    lemma_div(n, d);
    lemma_div(pt(1real), d);
    let inv = pt(1real).div(d);
    lemma_mul(n, inv);
    lemma_mul_one(n);
    lemma_mul_assoc(n, inv, d);
    lemma_mul_order(n.mul(inv), normalized(p), d);
    lemma_mul_order(normalized(p), n.mul(inv), d);
    lemma_order(n.mul(inv), normalized(p));
}

pub proof fn ratio_limit(p: Totals, mag: real, floor: real, limit: real)
    requires
        bounded(p.numerator, mag),
        p.mass.wf(),
        pt(floor).le(p.mass),
        floor > 0real,
        limit >= 0real,
        mag <= limit * floor,
    ensures
        bounded(normalized(p), limit),
        p.mass.above(0real),
{
    positive(p.mass, floor);
    quotient(p);
    let y = normalized(p);
    product_abs(y, p.mass);
    lemma_abs(y);
    lemma_point(mag);
    lemma_point(limit);
    lemma_point(floor);
    lemma_mul_order(pt(floor), p.mass, pt(limit));
    lemma_mul(pt(limit), pt(floor));
    lemma_mul(pt(limit), p.mass);
    lemma_mul_points(limit, floor);
    lemma_point_order(mag, limit * floor);
    lemma_mul_order(y.abs(), pt(limit), p.mass);
}

pub ghost struct Budget {
    pub error: real,
    pub ceiling: real,
    pub floor: real,
    pub residual: real,
    pub tolerance: real,
}

impl Budget {
    pub open spec fn fits(self) -> bool {
        &&& self.error >= 0real && self.tolerance >= 0real && self.floor > 0real
        &&& self.error + self.error * self.ceiling + self.residual <= self.tolerance * self.floor
    }
}

pub proof fn perturb(p: Totals, x: Totals, q: Cut, b: Budget)
    requires
        b.fits(),
        close(x, p, b.error),
        bounded(normalized(p), b.ceiling),
        p.mass.above(0real),
        pt(b.floor).le(x.mass),
        q.wf(),
        near(q.mul(x.mass), x.numerator, b.residual),
    ensures
        near(q, normalized(p), b.tolerance),
{
    let y = normalized(p);
    let d = x.mass;
    let n = x.numerator;
    let e = b.error;
    quotient(p);
    positive(d, b.floor);
    scale_error(d, p.mass, e, y, b.ceiling);
    endpoints(y.mul(d), p.numerator, e * b.ceiling);
    chain(n, p.numerator, y.mul(d), e, e * b.ceiling);
    let a = n.sub(y.mul(d)).abs();
    let h = q.mul(d).sub(n).abs();
    lemma_sub(n, y.mul(d));
    lemma_sub(q.mul(d), n);
    lemma_abs(n.sub(y.mul(d)));
    lemma_abs(q.mul(d).sub(n));
    let a0 = e + e * b.ceiling;
    lemma_point(a0);
    lemma_point(b.residual);
    lemma_add_order(a, pt(a0), h);
    lemma_add(pt(a0), h);
    lemma_add_order(h, pt(b.residual), pt(a0));
    lemma_add_points(b.residual, a0);
    let t = pt(b.tolerance);
    lemma_point(b.tolerance);
    lemma_point(b.floor);
    lemma_mul_order(pt(b.floor), d, t);
    lemma_mul(t, d);
    lemma_mul(t, pt(b.floor));
    lemma_mul_points(b.tolerance, b.floor);
    lemma_point_order(b.residual + a0, b.tolerance * b.floor);
    lemma_ratio_bound(y, n, d, q, t);
}

} // verus!
