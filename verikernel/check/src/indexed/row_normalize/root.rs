//! Reciprocal square roots are completed reals, including when no exact
//! native point exists. Bounds on the positive root can be compared by
//! squaring a rational endpoint.
use super::*;
use verimath_check::model_proofs::analysis::{
    addition::*, cut::*, limits::*, positive::*, quotient::*, ring::*, root::*,
};

verus! {

pub open spec fn inverse(x: real) -> Cut {
    verikernel_model::hardware::rsqrt::ideal(Cut::point(x))
}

pub proof fn identity(x: real)
    requires
        x > 0real,
    ensures
        ({
            let a = Cut::point(x);
            let y = inverse(x);
            &&& a.wf() && a.above(0real) && a.sqrt().wf()
            &&& y.wf() && y.above(0real) && y.nonnegative()
            &&& Cut::point(1real).div(a.sqrt()) == y
            &&& a.mul(y).mul(y) == Cut::point(1real)
            &&& a.mul(y.mul(y)) == Cut::point(1real)
        }),
{
    hide(Cut::wf);
    hide(Cut::le);
    hide(Cut::reciprocal);
    let a = Cut::point(x);
    let u = a.sqrt();
    let y = inverse(x);
    lemma_point(x);
    lemma_point_order(0real, x);
    lemma_sqrt(a);
    assert(u.above(0real));
    lemma_reciprocal(u);
    lemma_endpoints(y, 0real);
    lemma_mul(u, y);
    assert(u.mul(y) == Cut::point(1real));
    lemma_mul(u, u);
    lemma_mul_one(y);
    reveal(Cut::div);
    lemma_mul_assoc(u, u, y);
    lemma_mul_one(u);
    assert(a.mul(y) == u);
    lemma_mul_assoc(a, y, y);
}

proof fn order(x: Cut, y: Cut)
    requires
        x.wf(),
        y.wf(),
        x.above(0real),
        y.above(0real),
        x.nonnegative(),
        y.nonnegative(),
    ensures
        x.le(y) == x.mul(x).le(y.mul(y)),
{
    hide(Cut::wf);
    lemma_mul_order(x, y, x);
    lemma_mul_order(x, y, y);
    lemma_mul_order(y, x, y);
    lemma_mul(x, y);
    lemma_order(x, y);
    lemma_mul(x, x);
    lemma_mul(y, y);
    lemma_order(x.mul(x), x.mul(y));
    if !x.le(y) {
        assert(y.mul(y).le(x.mul(y)));
        if x.mul(x).le(y.mul(y)) {
            assert(x.mul(x).le(x.mul(y)));
        }
    }
}

pub proof fn compare(x: real, q: real)
    requires
        x > 0real,
        q > 0real,
    ensures
        Cut::point(q).le(inverse(x)) == (x * (q * q) <= 1real),
        inverse(x).le(Cut::point(q)) == (1real <= x * (q * q)),
{
    hide(Cut::wf);
    hide(Cut::le);
    hide(inverse);
    identity(x);
    let a = Cut::point(x);
    let y = inverse(x);
    let b = Cut::point(q);
    lemma_point(q);
    lemma_point_order(0real, q);
    lemma_point_order(0real, x);
    order(b, y);
    order(y, b);
    lemma_mul(b, b);
    lemma_mul(y, y);
    lemma_mul_order(b.mul(b), y.mul(y), a);
    lemma_mul_order(y.mul(y), b.mul(b), a);
    lemma_mul(y.mul(y), a);
    lemma_mul(b.mul(b), a);
    lemma_mul_points(q, q);
    lemma_mul_points(x, q * q);
    lemma_point_order(x * (q * q), 1real);
    lemma_point_order(1real, x * (q * q));
}

pub proof fn exact_step(x: real)
    requires
        x > 0real,
    ensures
        ({
            let a = Cut::point(x);
            let y = inverse(x);
            let minus = y.mul(Cut::point(-(1real / 2real)));
            let d = minus.mul(a.mul(y)).add(Cut::point((1real / 2real)));
            &&& d == Cut::point(0real)
            &&& y.mul(d).add(y) == y
        }),
{
    hide(Cut::le);
    hide(Cut::wf);
    hide(inverse);
    identity(x);
    let a = Cut::point(x);
    let y = inverse(x);
    let h = Cut::point(-(1real / 2real));
    lemma_point(-(1real / 2real));
    lemma_mul(a, y);
    lemma_mul(y, h);
    lemma_mul(y, a.mul(y));
    lemma_mul_assoc(h, y, a.mul(y));
    lemma_mul_one(h);
    lemma_add_points(-(1real / 2real), (1real / 2real));
    lemma_mul_zero(y);
    lemma_point(0real);
    lemma_add(Cut::point(0real), y);
    lemma_add_zero(y);
}

} // verus!
