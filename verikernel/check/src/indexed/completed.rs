//! Compare products of exact completed quantities to a BF16 observation.
//! If the reference has a native representation, the two tolerance
//! calculations must agree.
use super::interval::*;
use super::*;
use quantity::Quantity;
use verimath_check::model_proofs::analysis::{
    addition::*, cut::*, limits::*, positive::*, quotient::*, ring::*, root::*,
};
use verimath_check::model_proofs::opspec::quantity::*;
use verimath_model::rounding::interval::completed::codes;

verus! {

pub open spec fn scaled(q: Quantity, n: Number) -> Quantity {
    Quantity { x: q.x.mul(Cut::point(n.x)), mag: q.mag.mul(Cut::point(n.mag)) }
}

pub proof fn times(q: Quantity, n: Number)
    requires
        n.valid,
        q.x.wf(),
        q.mag.wf(),
    ensures
        value_mul(q.value(), Value::Real(n)) == scaled(q, n).value(),
        value_mul(Value::Real(n), q.value()) == scaled(q, n).value(),
{
    lemma_value(q);
    let x = Cut::point(n.x);
    let m = Cut::point(n.mag);
    if let Value::Real(v) = q.value() {
        assert(q.x == Cut::point(v.x) && q.mag == Cut::point(v.mag));
        lemma_mul_points(v.x, n.x);
        lemma_mul_points(v.mag, n.mag);
        lemma_points(v.x * n.x, v.mag * n.mag);
        assert(v.x * n.x == n.x * v.x && v.mag * n.mag == n.mag * v.mag) by (nonlinear_arith);
    } else {
        assert(Quantity::read(Value::Real(n)) == Some(Quantity { x, mag: m }));
        lemma_point(n.x);
        lemma_point(n.mag);
        lemma_mul(q.x, x);
        lemma_mul(q.mag, m);
    }
}

pub proof fn cast(x: Cut, a: real, b: real)
    requires
        between(x, a, b),
        -2048real <= a,
        b <= 2048real,
    ensures
        codes::castable(Storage::Bf16, x),
{
    reveal(vstd::arithmetic::power::pow);
    let m = two(128) - two(119);
    assert(two(128) - two(119) > 2048real) by (compute);
    lemma_point(a);
    assert(Cut::point(a).above(-m));
    assert(x.above(-m));
    lemma_endpoints(x, b);
    assert(!x.above(b));
    assert(x.below(m));
}

proof fn native(q: Quantity, n: Number, y: real, abs_tol: CoreDy, rel_tol: CoreDy)
    requires
        q.valid(),
        q.value() == Value::Real(n),
        q.within(&(TolerancePolicy::Bounded { abs_tol, rel_tol, scale: ToleranceScale::Exact }), y),
        codes::castable(Storage::Bf16, q.x),
    ensures
        Storage::Bf16.castable(n.x),
        value_within(
            &(TolerancePolicy::Bounded { abs_tol, rel_tol, scale: ToleranceScale::Exact }),
            y,
            q.value(),
        ),
{
    hide(Cut::wf);
    hide(Cut::le);
    lemma_value(q);
    assert(q.x == Cut::point(n.x) && n.valid);
    lemma_point(n.x);
    let a = real_dy(abs_tol);
    let r = real_dy(rel_tol);
    lemma_abs_point(n.x);
    lemma_mul_points(r, abs(n.x));
    lemma_add_points(a, r * abs(n.x));
    lemma_point(-n.x);
    lemma_point_order(n.x, n.x);
    neg(Cut::point(n.x), n.x, n.x);
    lemma_order(Cut::point(n.x).neg(), Cut::point(-n.x));
    lemma_add_points(y, -n.x);
    lemma_abs_point(y - n.x);
    lemma_point_order(abs(y - n.x), a + r * abs(n.x));
}

/// Increasing either term of the error budget preserves a bound even
/// when the exact value cannot be represented by a native real point.
proof fn monotone(x: Cut, a: real, r: real, b: real, s: real)
    requires
        x.wf(),
        a <= b,
        r <= s,
    ensures
        Cut::point(a).add(Cut::point(r).mul(x.abs())).le(
            Cut::point(b).add(Cut::point(s).mul(x.abs())),
        ),
{
    hide(Cut::wf);
    hide(Cut::le);
    lemma_abs(x);
    lemma_point(a);
    lemma_point(b);
    lemma_point(r);
    lemma_point(s);
    lemma_point_order(a, b);
    lemma_point_order(r, s);
    lemma_mul_order(Cut::point(r), Cut::point(s), x.abs());
    lemma_mul(Cut::point(r), x.abs());
    lemma_mul(Cut::point(s), x.abs());
    let t = Cut::point(r).mul(x.abs());
    let u = Cut::point(s).mul(x.abs());
    lemma_add_order(Cut::point(a), Cut::point(b), t);
    lemma_add_order(t, u, Cut::point(b));
    lemma_add(t, Cut::point(b));
    lemma_add(u, Cut::point(b));
    trans(Cut::point(a).add(t), Cut::point(b).add(t), Cut::point(b).add(u));
}

pub proof fn apply(q: Quantity, y: real, a: CoreDy, r: CoreDy, p: TolerancePolicy)
    requires
        q.valid(),
        q.within(
            &(TolerancePolicy::Bounded { abs_tol: a, rel_tol: r, scale: ToleranceScale::Exact }),
            y,
        ),
        codes::castable(Storage::Bf16, q.x),
        budget::sufficient(p, a, r),
    ensures
        p is Bounded,
        value_within(&p, y, q.value()),
        reference_finite_storable(Storage::Bf16, q.value()),
{
    hide(Cut::wf);
    hide(Cut::le);
    if let TolerancePolicy::Bounded { abs_tol, rel_tol, .. } = p {
        let x = q.x;
        let err = Cut::point(y).sub(x).abs();
        let proved = Cut::point(real_dy(a)).add(Cut::point(real_dy(r)).mul(x.abs()));
        let allowed = Cut::point(real_dy(abs_tol)).add(Cut::point(real_dy(rel_tol)).mul(x.abs()));
        monotone(x, real_dy(a), real_dy(r), real_dy(abs_tol), real_dy(rel_tol));
        trans(err, proved, allowed);
        lemma_value(q);
        if let Value::Real(n) = q.value() {
            native(q, n, y, abs_tol, rel_tol);
        }
    }
}

} // verus!
