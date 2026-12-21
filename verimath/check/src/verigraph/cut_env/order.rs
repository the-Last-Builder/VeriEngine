//! Ordered-field steps shared by the nonlinear perturbation bounds.
use crate::model_proofs::analysis::addition::*;
use crate::model_proofs::analysis::cut as cuts;
use crate::model_proofs::analysis::limits;
use crate::model_proofs::analysis::quotient::*;
use crate::model_proofs::analysis::ring::*;
use verimath_model::analysis::*;
use vstd::prelude::*;

verus! {

pub(super) proof fn mul_le(a: Cut, b: Cut, c: Cut, d: Cut)
    requires
        a.wf(),
        b.wf(),
        c.wf(),
        d.wf(),
        a.le(b),
        c.le(d),
        b.nonnegative(),
        c.nonnegative(),
    ensures
        a.mul(c).le(b.mul(d)),
{
    lemma_mul_order(a, b, c);
    lemma_mul_order(c, d, b);
    lemma_mul(b, c);
    lemma_mul(b, d);
}

pub(super) proof fn add_le(a: Cut, b: Cut, c: Cut, d: Cut)
    requires
        a.wf(),
        b.wf(),
        c.wf(),
        d.wf(),
        a.le(b),
        c.le(d),
    ensures
        a.add(c).le(b.add(d)),
{
    lemma_add_order(a, b, c);
    lemma_add_order(c, d, b);
    lemma_add(b, c);
    lemma_add(b, d);
}

pub(super) proof fn difference(a: Cut, b: Cut)
    requires
        a.wf(),
        b.wf(),
    ensures
        a.sub(b).wf(),
        b.sub(a).wf(),
        a.sub(b).neg() == b.sub(a),
        a.sub(b).abs() == b.sub(a).abs(),
        a.sub(b).abs().wf(),
        a.sub(b).abs().nonnegative(),
        a.sub(b).nonnegative() == b.le(a),
        b.le(a) ==> a.sub(b).abs() == a.sub(b),
{
    lemma_sub(a, b);
    lemma_sub(b, a);
    lemma_sub_order(a, b);
    lemma_neg(b);
    lemma_neg(a);
    lemma_neg_add(a, b.neg());
    lemma_add(a.neg(), b);
    lemma_abs(a.sub(b));
}

pub(super) proof fn mul_diff(a: Cut, b: Cut, c: Cut)
    requires
        a.wf(),
        b.wf(),
        c.wf(),
    ensures
        a.sub(b).mul(c) == a.mul(c).sub(b.mul(c)),
        c.mul(a.sub(b)) == c.mul(a).sub(c.mul(b)),
{
    lemma_sub(a, b);
    lemma_neg(b);
    lemma_mul(c, a.sub(b));
    lemma_distributive(c, a, b.neg());
    lemma_mul_neg(c, b);
    lemma_mul(c, a);
    lemma_mul(c, b);
}

pub(super) proof fn mul_sum(a: Cut, b: Cut, c: Cut)
    requires
        a.wf(),
        b.wf(),
        c.wf(),
    ensures
        a.add(b).mul(c) == a.mul(c).add(b.mul(c)),
        c.mul(a.add(b)) == c.mul(a).add(c.mul(b)),
{
    lemma_add(a, b);
    lemma_mul(c, a.add(b));
    lemma_distributive(c, a, b);
    lemma_mul(c, a);
    lemma_mul(c, b);
}

pub(super) proof fn twice(x: Cut)
    requires
        x.wf(),
    ensures
        x.mul(Cut::point(2real)) == x.add(x),
        Cut::point(2real).mul(x) == x.add(x),
        x.add(x).wf(),
{
    cuts::lemma_point(1real);
    cuts::lemma_point(2real);
    lemma_mul_one(x);
    lemma_add_points(1real, 1real);
    lemma_distributive(x, Cut::point(1real), Cut::point(1real));
    lemma_mul(x, Cut::point(2real));
    lemma_add(x, x);
}

pub(super) proof fn positive(x: Cut)
    requires
        x.wf(),
        x.above(0real),
    ensures
        x.nonnegative(),
        x != Cut::point(0real),
{
    limits::lemma_endpoints(x, 0real);
}

pub(super) proof fn bound_product(a: Cut, b: Cut, m: real, n: real)
    requires
        a.wf(),
        b.wf(),
        a.nonnegative(),
        b.nonnegative(),
        a.le(Cut::point(m)),
        b.le(Cut::point(n)),
    ensures
        a.mul(b).le(Cut::point(m * n)),
{
    cuts::lemma_point(m);
    cuts::lemma_point(n);
    mul_le(a, Cut::point(m), b, Cut::point(n));
    lemma_mul_points(m, n);
}

pub(super) proof fn divide_bound(x: Cut, y: Cut, m: real, e: real)
    requires
        x.wf(),
        y.wf(),
        y.nonnegative(),
        x.nonnegative(),
        y.mul(x).le(Cut::point(e)),
        0real < m,
        Cut::point(m).le(y),
    ensures
        x.le(Cut::point(e / m)),
{
    let p = Cut::point(m);
    cuts::lemma_point(m);
    cuts::lemma_point(e / m);
    lemma_mul_order(p, y, x);
    lemma_mul(p, x);
    lemma_mul_points(e / m, m);
    assert(e / m * m == e) by (nonlinear_arith)
        requires
            m > 0real,
    ;
    lemma_mul_order(x, Cut::point(e / m), p);
}

pub(super) proof fn differences(x: Cut, y: Cut, z: Cut)
    requires
        x.wf(),
        y.wf(),
        z.wf(),
    ensures
        x.sub(y).add(y.sub(z)) == x.sub(z),
{
    lemma_sub(x, y);
    lemma_neg(z);
    lemma_add_assoc(x.sub(y), y, z.neg());
}

pub(super) proof fn shift(x: Cut, y: Cut, z: Cut)
    requires
        x.wf(),
        y.wf(),
        z.wf(),
    ensures
        x.add(z).sub(y.add(z)) == x.sub(y),
        z.add(x).sub(z.add(y)) == x.sub(y),
{
    lemma_add(x, z);
    lemma_add(y, z);
    lemma_sub(x, y);
    lemma_sub(x.add(z), y.add(z));
    lemma_add_assoc(x.sub(y), y, z);
    lemma_add_order(x.sub(y), x.add(z).sub(y.add(z)), y.add(z));
    lemma_add_order(x.add(z).sub(y.add(z)), x.sub(y), y.add(z));
    cuts::lemma_order(x.sub(y), x.add(z).sub(y.add(z)));
}

pub(super) proof fn common_minus(z: Cut, x: Cut, y: Cut)
    requires
        z.wf(),
        x.wf(),
        y.wf(),
    ensures
        z.sub(x).sub(z.sub(y)) == y.sub(x),
        z.sub(x).le(z.sub(y)) == y.le(x),
{
    lemma_neg(x);
    lemma_neg(y);
    shift(x.neg(), y.neg(), z);
    lemma_add(x.neg(), y);
    lemma_sub(z, x);
    lemma_sub(z, y);
    shift(y.neg(), x.neg(), z);
    lemma_add(y.neg(), x);
    lemma_sub_order(z.sub(y), z.sub(x));
    lemma_sub_order(x, y);
}

} // verus!
