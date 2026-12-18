//! A fallback ideal range needing no approximation certificate. Avoid computing
//! an enormous denominator for large negative F32 inputs: the whole tail fits
//! between zero and the first normal. Tighter certified brackets can bypass it.
use super::*;
use verimath_model::analysis::{addition, exponential, multiplication};

verus! {

spec fn power(x: real) -> Cut {
    Cut::point(x).mul(Cut::point(2real).log()).exp()
}

proof fn double(e: int)
    ensures
        power(e as real).wf(),
        power(e as real).nonnegative(),
        power((e + 1) as real) == power(e as real).product(Cut::point(2real)),
        two(e + 1) == two(e) * 2real,
        two(e) > 0real,
        Cut::point(two(e)).product(Cut::point(2real)) == Cut::point(two(e + 1)),
{
    let x = Cut::point(e as real);
    let t = Cut::point(2real);
    let l = t.log();
    analysis::lemma_point(2real);
    analysis::lemma_point(e as real);
    analysis::lemma_point(1real);
    logarithm::lemma_exp_log(t);
    ring::lemma_mul(x, l);
    addition::lemma_add_points(e as real, 1real);
    analysis::lemma_point(e as real + 1real);
    ring::lemma_mul(x.add(Cut::point(1real)), l);
    ring::lemma_distributive(l, x, Cut::point(1real));
    ring::lemma_mul_one(l);
    exponential::lemma_exp(x.mul(l));
    exponential::lemma_exp_add(x.mul(l), l);
    lemma_two_shift(e, 1);
    reveal(vstd::arithmetic::power::pow);
    assert(vstd::arithmetic::power2::pow2(1) == 2) by (compute);
    let k = vstd::arithmetic::power2::pow2(1) as real;
    let v = two(e);
    assert(k * v == v * 2real) by (nonlinear_arith)
        requires
            k == 2real,
    ;
    multiplication::lemma_product_points(two(e), 2real);
}

// Induct in both directions. For negative exponents cancel a positive
// factor, rather than assuming a native representation of a logarithm.
proof fn integer_power(e: int)
    ensures
        power(e as real) == Cut::point(two(e)),
    decreases
            if e < 0 {
                -e
            } else {
                e
            },
{
    if e == 0 {
        analysis::lemma_point(2real);
        logarithm::lemma_exp_log(Cut::point(2real));
        ring::lemma_mul_zero(Cut::point(2real).log());
        exponential::lemma_exp_zero();
        reveal(vstd::arithmetic::power::pow);
        assert(two(0) == 1real) by (compute);
    } else if e > 0 {
        integer_power(e - 1);
        double(e - 1);
    } else {
        integer_power(e + 1);
        double(e);
        analysis::lemma_point(two(e));
        analysis::lemma_point(2real);
        limits::lemma_point_order(0real, two(e));
        multiplication::lemma_product_cancel(
            power(e as real),
            Cut::point(two(e)),
            Cut::point(2real),
        );
    }
}

proof fn increasing(a: real, b: real)
    requires
        a <= b,
    ensures
        power(a).le(power(b)),
{
    let l = Cut::point(2real).log();
    analysis::lemma_point(2real);
    logarithm::lemma_exp_log(Cut::point(2real));
    exponential::lemma_exp_zero();
    analysis::lemma_point(0real);
    exponential::lemma_exp_order(Cut::point(0real), l);
    limits::lemma_point_order(1real, 2real);
    analysis::lemma_point(a);
    analysis::lemma_point(b);
    limits::lemma_point_order(a, b);
    ring::lemma_mul_order(Cut::point(a), Cut::point(b), l);
    ring::lemma_mul(Cut::point(a), l);
    ring::lemma_mul(Cut::point(b), l);
    exponential::lemma_exp_order(Cut::point(a).mul(l), Cut::point(b).mul(l));
}

pub(super) proof fn lemma_floor(x: SpecRat)
    requires
        rat_wf(x),
    ensures
        ({
            let e = x.num / (x.den as int);
            &&& (e as real) <= rat_real(x) < (e + 1) as real
            &&& (x.num % (x.den as int) == 0 ==> rat_real(x) == e as real)
        }),
{
    let n = x.num;
    let d = x.den as int;
    let e = n / d;
    let r = n % d;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(n, d);
    vstd::arithmetic::div_mod::lemma_mod_bound(n, d);
    assert((e as real) <= (n as real / d as real) < (e + 1) as real && (r == 0 ==> n as real
        / d as real == e as real)) by (nonlinear_arith)
        requires
            d > 0,
            n == d * e + r,
            0 <= r < d,
    ;
}

pub(super) proof fn integral(x: SpecRat)
    requires
        rat_wf(x),
        x.num % (x.den as int) == 0,
    ensures
        ({
            let z = dy_int_to_rat(1, x.num / (x.den as int));
            &&& rat_wf(z)
            &&& ex2::ideal(x) == Cut::point(rat_real(z))
        }),
{
    let e = x.num / (x.den as int);
    lemma_floor(x);
    integer_power(e);
    lemma_dy_int_to_rat_def(1, e);
    let z = dy_int_to_rat(1, e);
    if e >= 0 {
        assert(z.num as real / z.den as real == z.num as real) by (nonlinear_arith)
            requires
                z.den == 1,
        ;
    } else {
        let d = vstd::arithmetic::power2::pow2((-e) as nat);
        assert(z.num as real / z.den as real == 1real / d as real) by (nonlinear_arith)
            requires
                z.num == 1,
                z.den == d,
                d > 0,
        ;
    }
    assert(rat_real(z) == two(e));
}

/// For x < 128 all nonzero endpoints have exponents in [-126,128].
pub open spec fn ideal_bin(x: SpecRat) -> CoreValueRange {
    let e = x.num / (x.den as int);
    if e < -126 {
        CoreValueRange { lo: CoreDy { m: 0, e: 0 }, hi: CoreDy { m: 1, e: (-126) as i64 } }
    } else {
        let hi = if x.num % (x.den as int) == 0 {
            e
        } else {
            e + 1
        };
        CoreValueRange { lo: CoreDy { m: 1, e: e as i64 }, hi: CoreDy { m: 1, e: hi as i64 } }
    }
}

pub proof fn lemma_ideal_bin(x: SpecRat)
    requires
        rat_wf(x),
        x.num / (x.den as int) < 128,
    ensures
        RationalRange::dyadic(ideal_bin(x)).covers(ex2::ideal(x)),
{
    let e = x.num / (x.den as int);
    let b = ideal_bin(x);
    lemma_dy_to_rat_def(b.lo);
    lemma_dy_to_rat_def(b.hi);
    lemma_dy_scale(b.lo);
    lemma_dy_scale(b.hi);
    assert(real_dy(b.hi) == two(b.hi.e as int)) by {
        let m = b.hi.m as real;
        let v = two(b.hi.e as int);
        assert(m * v == v) by (nonlinear_arith)
            requires
                m == 1real,
        ;
    }
    ex2::lemma_ideal(x);
    lemma_floor(x);
    if e < -126 {
        let m = b.lo.m as real;
        let v = two(b.lo.e as int);
        assert(m * v == 0real) by (nonlinear_arith)
            requires
                m == 0real,
        ;
        assert(real_dy(b.lo) == 0real && real_dy(b.hi) == two(-126));
        integer_power(-126);
        increasing(rat_real(x), -126real);
    } else {
        let hi = if x.num % (x.den as int) == 0 {
            e
        } else {
            e + 1
        };
        let m = b.lo.m as real;
        let v = two(b.lo.e as int);
        assert(m * v == v) by (nonlinear_arith)
            requires
                m == 1real,
        ;
        assert(real_dy(b.lo) == two(e) && real_dy(b.hi) == two(hi));
        integer_power(e);
        integer_power(hi);
        increasing(e as real, rat_real(x));
        increasing(rat_real(x), hi as real);
    }
}

} // verus!
