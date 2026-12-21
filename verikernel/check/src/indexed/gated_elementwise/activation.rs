//! The nonpositive exponential avoids overflow. For x >= 0, use
//! 1 - exp(-x)/(1 + exp(-x)). For x < 0, scale both numerator
//! and denominator by exp(x). Both identities hold on completed reals.
use super::*;
use verimath_check::model_proofs::analysis::{
    addition::*, cut::*, exponential::*, limits::*, positive::*, quotient::*, ring::*,
};

verus! {

pub open spec fn mass(e: Cut) -> Cut {
    e.add(Cut::point(1real))
}

pub open spec fn inverse(e: Cut) -> Cut {
    Cut::point(1real).div(mass(e))
}

pub open spec fn ratio(e: Cut) -> Cut {
    e.mul(inverse(e))
}

pub open spec fn silu(x: real) -> Cut {
    Cut::point(x).div(mass(Cut::point(-x).exp()))
}

pub proof fn denominator(e: Cut)
    requires
        e.wf(),
        e.nonnegative(),
    ensures
        mass(e).wf(),
        mass(e).above(0real),
        mass(e).nonnegative(),
        mass(e) != Cut::point(0real),
        inverse(e).wf(),
        inverse(e) == mass(e).reciprocal(),
        ratio(e).wf(),
        ratio(e) == e.div(mass(e)),
        ratio(e).mul(mass(e)) == e,
        ratio(e).add(inverse(e)) == Cut::point(1real),
{
    hide(Cut::wf);
    hide(Cut::le);
    let one = Cut::point(1real);
    let m = mass(e);
    lemma_point(0real);
    lemma_point(1real);
    lemma_add(e, one);
    lemma_add_order(Cut::point(0real), e, one);
    lemma_add_zero(one);
    lemma_add(Cut::point(0real), one);
    lemma_endpoints(m, 0real);
    assert(one.le(m));
    lemma_point_order(1real, 0real);
    lemma_point_order(0real, 1real);
    interval::trans(Cut::point(0real), one, m);
    assert(m.above(0real));
    assert(m != Cut::point(0real));
    lemma_div(one, m);
    lemma_div(e, m);
    lemma_reciprocal(m);
    lemma_mul_one(m.reciprocal());
    lemma_mul(one, m.reciprocal());
    reveal(Cut::div);
    assert(inverse(e) == m.reciprocal());
    let r = inverse(e);
    lemma_mul(r, m);
    lemma_mul(r, e);
    lemma_distributive(r, e, one);
}

proof fn positive(x: real)
    requires
        x >= 0real,
    ensures
        ({
            let q = ratio(Cut::point(-x).exp());
            Cut::point(-x).mul(q).add(Cut::point(x)) == silu(x)
        }),
{
    hide(Cut::wf);
    let a = Cut::point(x);
    let one = Cut::point(1real);
    let e = Cut::point(-x).exp();
    let q = ratio(e);
    lemma_point(x);
    lemma_point(-x);
    lemma_point(1real);
    lemma_exp(Cut::point(-x));
    denominator(e);
    let r = inverse(e);
    lemma_neg(q);
    lemma_add(q, r);
    lemma_add(q.neg(), q);
    lemma_point(0real);
    lemma_add(Cut::point(0real), r);
    lemma_add_assoc(q.neg(), q, r);
    lemma_add_zero(r);
    assert(q.neg().add(one) == r);
    lemma_mul_one(a);
    lemma_mul_neg(a, q);
    lemma_distributive(a, q.neg(), one);
    lemma_neg(a);
    lemma_abs_point(x);
    lemma_point_order(0real, x);
    lemma_neg_order(a, -x);
    lemma_add_points(-x, x);
    lemma_add_assoc(Cut::point(-x), a, a.neg());
    lemma_add_zero(a.neg());
    lemma_add(Cut::point(0real), a.neg());
    lemma_add_zero(Cut::point(-x));
    assert(Cut::point(-x) == a.neg());
    reveal(Cut::div);
}

proof fn negative(x: real)
    requires
        x < 0real,
    ensures
        Cut::point(x).mul(ratio(Cut::point(x).exp())).add(Cut::point(0real)) == silu(x),
{
    hide(Cut::wf);
    let a = Cut::point(x);
    let one = Cut::point(1real);
    let e = a.exp();
    let z = Cut::point(-x).exp();
    lemma_point(x);
    lemma_point(-x);
    lemma_point(1real);
    lemma_point_order(0real, x);
    lemma_abs_point(x);
    assert(a.neg() == Cut::point(-x));
    lemma_exp(a);
    lemma_exp(Cut::point(-x));
    lemma_exp_neg(a);
    lemma_mul(e, z);
    assert(e.mul(z) == one);
    denominator(e);
    denominator(z);
    lemma_mul_one(e);
    lemma_distributive(e, z, one);
    lemma_add(one, e);
    lemma_mul(mass(z), e);
    assert(mass(z).mul(e) == mass(e));
    lemma_div_cancel(one, mass(z), e);
    assert(inverse(z) == ratio(e));
    lemma_mul(a, ratio(e));
    lemma_add_zero(a.mul(ratio(e)));
    reveal(Cut::div);
}

pub proof fn identity(x: real)
    ensures
        silu(x).wf(),
        Cut::point(-abs(x)).mul(ratio(Cut::point(-abs(x)).exp())).add(Cut::point(max(x, 0real)))
            == silu(x),
{
    lemma_point(x);
    lemma_point(-x);
    lemma_exp(Cut::point(-x));
    denominator(Cut::point(-x).exp());
    lemma_div(Cut::point(x), mass(Cut::point(-x).exp()));
    if x >= 0real {
        positive(x);
    } else {
        negative(x);
    }
}

} // verus!
