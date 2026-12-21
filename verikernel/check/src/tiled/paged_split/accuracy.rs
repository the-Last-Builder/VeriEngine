//! Connect real error bounds to the exact absolute policy carried by the
//! operator frame, in both directions at a materialized cut.
use super::distance::*;
use super::domain::*;
use super::estimate::*;
use super::number::*;
use verimath_check::model_proofs::opspec::{agreement, value::*};
use verimath_model::opspec::expr::weighted::*;
use verimath_model::opspec::value::quantity::Quantity;
use verimath_model::rounding::codes;
use verimath_model::CoreDy;
use vstd::prelude::*;

verus! {

pub proof fn precision()
    ensures
        two(-12) == 1real / 4096real,
        two(-6) == 1real / 64real,
        two(-5) == 1real / 32real,
        two(2) == 4real,
        two(-4) == 1real / 16real,
{
    reveal(vstd::arithmetic::power::pow);
    assert(two(-12) == 1real / 4096real && two(-6) == 1real / 64real && two(-5) == 1real / 32real
        && two(2) == 4real && two(-4) == 1real / 16real) by (compute);
}

pub proof fn policy_bound(v: Value, x: Cut, e: i64, w: int)
    requires
        denotes(v, x),
    ensures
        value_within(&policy(e), val(w), v) == near(pt(val(w)), x, two(e as int)),
        reference_value_defined(Storage::F32, v),
        quantity::agrees(v, Some(x)),
{
    let a = CoreDy { m: 1, e };
    let z = CoreDy { m: 0, e: 0 };
    lemma_dy_scale(a);
    lemma_dy_scale(z);
    assert(real_dy(a) == 1real * two(e as int));
    assert(real_dy(z) == 0real * two(0));
    lemma_point(val(w));
    lemma_point(two(e as int));
    lemma_abs(x);
    lemma_mul_zero(x.abs());
    lemma_add_zero(pt(two(e as int)));
    match v {
        Value::Real(n) => {
            agreement::lemma_policy(&policy(e), n, val(w));
        },
        _ => {},
    }
    let q = Quantity::read(v)->Some_0;
    assert(value_within(&policy(e), val(w), v) == q.within(&policy(e), val(w)));
}

pub proof fn storable(v: Value, x: Cut)
    requires
        denotes(v, x),
        bounded(x, 2048real),
    ensures
        reference_finite_storable(Storage::F32, v),
{
    reveal(vstd::arithmetic::power::pow);
    let limit = two(128) - two(103);
    assert(two(128) - two(103) > 2048real) by (compute);
    enclosure(x, 2048real);
    assert(pt(-2048real).above(-limit));
    assert(!pt(2048real).above(2048real));
    assert(!x.above(2048real));
    assert(x.below(limit) && x.above(-limit));
    assert(codes::castable(Storage::F32, x));
    if let Value::Real(n) = v {
        lemma_abs_point(n.x);
        lemma_point_order(abs(n.x), 2048real);
    }
}

} // verus!
