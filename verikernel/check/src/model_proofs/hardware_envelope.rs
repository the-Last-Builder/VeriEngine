//! Verified proof lemmas for `hardware_envelope` declarative specifications.
pub use super::hardware_envelope_norm::{normalization, normalization_power};
pub use super::hardware_envelope_shift::{drift, shift, weight_precision};

pub mod envelope {
    use verikernel_model::hardware::scalar::envelope::*;
    use verikernel_model::hardware::scalar::*;
    use verikernel_model::hardware::*;
    use verikernel_model::launch::TargetArch;
    use verimath_check::model_proofs::number::*;
    use verimath_check::model_proofs::opspec::value::*;
    use verimath_check::model_proofs::rounding::*;
    use verimath_model::analysis;
    use verimath_model::analysis::limits;
    use verimath_model::analysis::logarithm;
    use verimath_model::analysis::ring;
    use verimath_model::analysis::Cut;
    use verimath_model::number::*;
    use verimath_model::opspec::value;
    use verimath_model::opspec::value::*;
    use verimath_model::opspec::Storage;
    use verimath_model::rounding::interval::completed;
    use verimath_model::rounding::*;
    use vstd::arithmetic::power2::*;
    use vstd::prelude::*;

    verus! {

pub(crate) proof fn profile(arch: TargetArch)
    ensures
        ({
            let p = spec_hw_profile(arch);
            &&& 0real <= real_dy(p.ex2_approx_rel) <= 1real
            &&& 0real <= real_dy(p.rcp_approx_rel) <= 1real
        }),
{
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    reveal(vstd::arithmetic::power::pow);
    assert({
        let p = spec_hw_profile(TargetArch::Sm90);
        let q = spec_hw_profile(TargetArch::Sm120);
        &&& 0real <= real_dy(p.ex2_approx_rel) <= 1real
        &&& 0real <= real_dy(p.rcp_approx_rel) <= 1real
        &&& 0real <= real_dy(q.ex2_approx_rel) <= 1real
        &&& 0real <= real_dy(q.rcp_approx_rel) <= 1real
    }) by (compute);
    match arch {
        TargetArch::Sm90 | TargetArch::Sm90a => {},
        TargetArch::Sm120 | TargetArch::Sm120a => {},
    }
}

pub(crate) proof fn scale(lo: real, z: Cut, hi: real, k: real)
    requires
        z.wf(),
        Cut::point(lo).le(z),
        z.le(Cut::point(hi)),
        k >= 0real,
    ensures
        Cut::point(lo * k).le(z.mul(Cut::point(k))),
        z.mul(Cut::point(k)).le(Cut::point(hi * k)),
{
    verimath_check::model_proofs::analysis::lemma_point(lo);
    verimath_check::model_proofs::analysis::lemma_point(hi);
    verimath_check::model_proofs::analysis::lemma_point(k);
    verimath_check::model_proofs::analysis::limits::lemma_point_order(0real, k);
    verimath_check::model_proofs::analysis::ring::lemma_mul_order(Cut::point(lo), z, Cut::point(k));
    verimath_check::model_proofs::analysis::ring::lemma_mul_order(z, Cut::point(hi), Cut::point(k));
    verimath_check::model_proofs::analysis::ring::lemma_mul_points(lo, k);
    verimath_check::model_proofs::analysis::ring::lemma_mul_points(hi, k);
}

pub(crate) proof fn output(b: RationalRange, z: Cut, rel: CoreDy, add: CoreDy, word: int)
    requires
        ftz_outputs().contains(word),
        z.wf(),
        b.covers(z),
        0real <= real_dy(rel) <= 1real,
        ({
            let y = binary_value(Storage::F32, word);
            &&& rat_le(rat_zero(), y)
            &&& z.mul(Cut::point(1real - real_dy(rel))).le(Cut::point(rat_real(y) + real_dy(add)))
            &&& Cut::point(rat_real(y) - real_dy(add)).le(z.mul(Cut::point(1real + real_dy(rel))))
        }),
    ensures
        b.widen(rel, add).contains(word),
{
    vstd::set_lib::lemma_int_range(0x00800000, 0x7f800000);
    lemma_layout(word);
    lemma_binary_value(Storage::F32, word);
    let y = binary_value(Storage::F32, word);
    let v = rat_real(y);
    let lo = rat_real(b.lo);
    let hi = rat_real(b.hi);
    let r = real_dy(rel);
    let a = real_dy(add);
    scale(lo, z, hi, 1real - r);
    scale(lo, z, hi, 1real + r);
    assert(Cut::point(lo * (1real - r)).le(Cut::point(v + a)));
    assert(Cut::point(v - a).le(Cut::point(hi * (1real + r))));
    verimath_check::model_proofs::analysis::limits::lemma_point_order(lo * (1real - r), v + a);
    verimath_check::model_proofs::analysis::limits::lemma_point_order(v - a, hi * (1real + r));
    lemma_dy_to_rat_def(rel);
    lemma_dy_to_rat_def(add);
    assert(rat_real(rat_one()) == 1real && rat_real(rat_zero()) == 0real) by (compute);
    let m = rat_sub(rat_one(), dy_to_rat(rel));
    let p = rat_add(rat_one(), dy_to_rat(rel));
    lemma_rat_sub(rat_one(), dy_to_rat(rel));
    lemma_rat_add(rat_one(), dy_to_rat(rel));
    lemma_rat_mul(b.lo, m);
    lemma_rat_mul(b.hi, p);
    lemma_rat_sub(rat_mul(b.lo, m), dy_to_rat(add));
    lemma_rat_add(rat_mul(b.hi, p), dy_to_rat(add));
    let out = b.widen(rel, add);
    lemma_rat_compare(rat_zero(), y);
    lemma_rat_compare(rat_sub(rat_mul(b.lo, m), dy_to_rat(add)), y);
    lemma_rat_compare(out.lo, y);
    lemma_rat_compare(y, out.hi);
    assert(rat_le(out.lo, y));
    assert(rat_le(y, out.hi));
}

/// Given an independently certified ideal range, transport both endpoints
/// through the target error allowance. Integral and nonintegral exponents
/// refer to the same completed exponential of the flushed input.
pub proof fn lemma_ex2(arch: TargetArch, a: int, word: int, b: RationalRange)
    requires
        ex2_approx_ftz_f32(arch, a).allows(word),
        b.covers(ex2::ideal(flushed(a))),
    ensures
        ex2_bounds(arch, a, b).contains(word),
        flushed(a).num == 0 ==> word == 0x3f800000,
{
    let t = Storage::F32;
    let x = flushed(a);
    let p = spec_hw_profile(arch);
    let y = binary_value(t, word);
    let e = x.num / (x.den as int);
    broadcast use crate::model_proofs::hardware::scalar::lemma_from_codes;

    lemma_binary_value(t, a);
    crate::model_proofs::hardware_ex2::ex2::lemma_ideal(x);
    if x.num % (x.den as int) == 0 {
        crate::model_proofs::hardware_envelope::bin::integral(x);
        crate::model_proofs::hardware_ex2::ex2::lemma_enclosure_point(p, x, dy_int_to_rat(1, e), y);
    }
    assert(ex2::enclosure(p, x, ex2::ideal(x), y));
    profile(arch);
    output(b, ex2::ideal(x), p.ex2_approx_rel, p.ex2_approx_abs, word);
    if x.num == 0 {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(0, x.den as int, 0, 0);
        assert(word == 0x3f800000);
        reveal(vstd::arithmetic::power::pow);
        assert(Storage::F32.decode(0x3f800000) == 1real && rat_real(rat_one()) == 1real)
            by (compute);
        lemma_binary_value(t, word);
        lemma_rat_compare(rat_one(), y);
        lemma_rat_compare(y, rat_one());
    }
}

/// No bracket premise: derive a finite dyadic bin from the actual operand.
pub proof fn lemma_ex2_bin(arch: TargetArch, a: int, word: int)
    requires
        ex2_approx_ftz_f32(arch, a).allows(word),
    ensures
        ex2_bounds(arch, a, RationalRange::dyadic(bin::ideal_bin(flushed(a)))).contains(word),
        flushed(a).num == 0 ==> word == 0x3f800000,
{
    lemma_binary_value(Storage::F32, a);
    crate::model_proofs::hardware_envelope::bin::lemma_ideal_bin(flushed(a));
    lemma_ex2(arch, a, word, RationalRange::dyadic(bin::ideal_bin(flushed(a))));
}

pub(crate) proof fn reciprocal(d: SpecRat)
    requires
        rat_wf(d),
        rat_real(d) > 0real,
    ensures
        rat_wf(rat_div(rat_one(), d)),
        rat_real(rat_div(rat_one(), d)) == 1real / rat_real(d),
{
    reveal(rat_div);
    lemma_rat_abs(d);
    assert(d.num > 0);
    assert(d.den as real / d.num as real == 1real / (d.num as real / d.den as real))
        by (nonlinear_arith)
        requires
            d.num > 0,
            d.den > 0,
    ;
}

pub(crate) proof fn denominator(arch: TargetArch, a: int, word: int)
    requires
        rcp_approx_ftz_f32(arch, a).allows(word),
    ensures
        Storage::F32.finite(a),
        0real < Storage::F32.decode(a),
        rat_wf(binary_value(Storage::F32, a)),
        rat_real(binary_value(Storage::F32, a)) == Storage::F32.decode(a),
{
    broadcast use crate::model_proofs::hardware::scalar::lemma_from_codes;

    lemma_binary_value(Storage::F32, a);
    lemma_rat_compare(rat_zero(), binary_value(Storage::F32, a));
    assert(rat_real(rat_zero()) == 0real) by (compute);
}

// Shared by reciprocal and the integral ex2 branch. No sign or scale
// restriction is needed to split the rational absolute error at a point.
pub proof fn lemma_budget_point(z: SpecRat, y: SpecRat, rel: CoreDy, add: CoreDy)
    requires
        rat_wf(z),
        rat_wf(y),
    ensures
        Cut::point(rat_real(z)).wf(),
        rat_le(rat_abs(rat_sub(y, z)), rat_add(rat_mul(dy_to_rat(rel), z), dy_to_rat(add))) == ({
            let v = Cut::point(rat_real(z));
            &&& v.mul(Cut::point(1real - real_dy(rel))).le(Cut::point(rat_real(y) + real_dy(add)))
            &&& Cut::point(rat_real(y) - real_dy(add)).le(v.mul(Cut::point(1real + real_dy(rel))))
        }),
{
    let r = dy_to_rat(rel);
    let s = dy_to_rat(add);
    lemma_dy_to_rat_def(rel);
    lemma_dy_to_rat_def(add);
    lemma_rat_sub(y, z);
    lemma_rat_abs(rat_sub(y, z));
    lemma_rat_mul(r, z);
    lemma_rat_add(rat_mul(r, z), s);
    lemma_rat_compare(rat_abs(rat_sub(y, z)), rat_add(rat_mul(r, z), s));
    let v = rat_real(z);
    let c = rat_real(r);
    let w = rat_real(y);
    let h = rat_real(s);
    verimath_check::model_proofs::analysis::lemma_point(v);
    verimath_check::model_proofs::analysis::ring::lemma_mul_points(v, 1real - c);
    verimath_check::model_proofs::analysis::ring::lemma_mul_points(v, 1real + c);
    verimath_check::model_proofs::analysis::limits::lemma_point_order(v * (1real - c), w + h);
    verimath_check::model_proofs::analysis::limits::lemma_point_order(w - h, v * (1real + c));
    assert(v * (1real - c) == v - c * v && v * (1real + c) == v + c * v) by (nonlinear_arith);
}

} // verus!
}

pub mod bin {
    use verikernel_model::hardware::scalar::envelope::bin::*;
    use verikernel_model::hardware::scalar::envelope::*;
    use verikernel_model::hardware::scalar::*;
    use verikernel_model::hardware::*;
    use verikernel_model::launch::TargetArch;
    use verimath_check::model_proofs::number::*;
    use verimath_check::model_proofs::opspec::value::*;
    use verimath_check::model_proofs::rounding::*;
    use verimath_model::analysis;
    use verimath_model::analysis::addition;
    use verimath_model::analysis::exponential;
    use verimath_model::analysis::limits;
    use verimath_model::analysis::logarithm;
    use verimath_model::analysis::ring;
    use verimath_model::analysis::Cut;
    use verimath_model::number::*;
    use verimath_model::opspec::value;
    use verimath_model::opspec::value::*;
    use verimath_model::opspec::Storage;
    use verimath_model::rounding::interval::completed;
    use verimath_model::rounding::*;
    use vstd::arithmetic::power2::*;
    use vstd::prelude::*;

    verus! {

pub open spec fn power(x: real) -> Cut {
    Cut::point(x).mul(Cut::point(2real).log()).exp()
}

pub(crate) proof fn double(e: int)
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
    verimath_check::model_proofs::analysis::lemma_point(2real);
    verimath_check::model_proofs::analysis::lemma_point(e as real);
    verimath_check::model_proofs::analysis::lemma_point(1real);
    verimath_check::model_proofs::analysis::logarithm::lemma_exp_log(t);
    verimath_check::model_proofs::analysis::ring::lemma_mul(x, l);
    verimath_check::model_proofs::analysis::addition::lemma_add_points(e as real, 1real);
    verimath_check::model_proofs::analysis::lemma_point(e as real + 1real);
    verimath_check::model_proofs::analysis::ring::lemma_mul(x.add(Cut::point(1real)), l);
    verimath_check::model_proofs::analysis::ring::lemma_distributive(l, x, Cut::point(1real));
    verimath_check::model_proofs::analysis::ring::lemma_mul_one(l);
    verimath_check::model_proofs::analysis::exponential::lemma_exp(x.mul(l));
    verimath_check::model_proofs::analysis::exponential::lemma_exp_add(x.mul(l), l);
    lemma_two_shift(e, 1);
    reveal(vstd::arithmetic::power::pow);
    assert(vstd::arithmetic::power2::pow2(1) == 2) by (compute);
    let k = vstd::arithmetic::power2::pow2(1) as real;
    let v = two(e);
    assert(k * v == v * 2real) by (nonlinear_arith)
        requires
            k == 2real,
    ;
    verimath_check::model_proofs::analysis::multiplication::lemma_product_points(two(e), 2real);
}

// Induct in both directions. For negative exponents cancel a positive
// factor, rather than assuming a native representation of a logarithm.
pub(crate) proof fn integer_power(e: int)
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
        verimath_check::model_proofs::analysis::lemma_point(2real);
        verimath_check::model_proofs::analysis::logarithm::lemma_exp_log(Cut::point(2real));
        verimath_check::model_proofs::analysis::ring::lemma_mul_zero(Cut::point(2real).log());
        verimath_check::model_proofs::analysis::exponential::lemma_exp_zero();
        reveal(vstd::arithmetic::power::pow);
        assert(two(0) == 1real) by (compute);
    } else if e > 0 {
        integer_power(e - 1);
        double(e - 1);
    } else {
        integer_power(e + 1);
        double(e);
        verimath_check::model_proofs::analysis::lemma_point(two(e));
        verimath_check::model_proofs::analysis::lemma_point(2real);
        verimath_check::model_proofs::analysis::limits::lemma_point_order(0real, two(e));
        verimath_check::model_proofs::analysis::multiplication::lemma_product_cancel(
            power(e as real),
            Cut::point(two(e)),
            Cut::point(2real),
        );
    }
}

pub(crate) proof fn increasing(a: real, b: real)
    requires
        a <= b,
    ensures
        power(a).le(power(b)),
{
    let l = Cut::point(2real).log();
    verimath_check::model_proofs::analysis::lemma_point(2real);
    verimath_check::model_proofs::analysis::logarithm::lemma_exp_log(Cut::point(2real));
    verimath_check::model_proofs::analysis::exponential::lemma_exp_zero();
    verimath_check::model_proofs::analysis::lemma_point(0real);
    verimath_check::model_proofs::analysis::exponential::lemma_exp_order(Cut::point(0real), l);
    verimath_check::model_proofs::analysis::limits::lemma_point_order(1real, 2real);
    verimath_check::model_proofs::analysis::lemma_point(a);
    verimath_check::model_proofs::analysis::lemma_point(b);
    verimath_check::model_proofs::analysis::limits::lemma_point_order(a, b);
    verimath_check::model_proofs::analysis::ring::lemma_mul_order(Cut::point(a), Cut::point(b), l);
    verimath_check::model_proofs::analysis::ring::lemma_mul(Cut::point(a), l);
    verimath_check::model_proofs::analysis::ring::lemma_mul(Cut::point(b), l);
    verimath_check::model_proofs::analysis::exponential::lemma_exp_order(
        Cut::point(a).mul(l),
        Cut::point(b).mul(l),
    );
}

pub proof fn lemma_floor(x: SpecRat)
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

pub proof fn integral(x: SpecRat)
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
    crate::model_proofs::hardware_ex2::ex2::lemma_ideal(x);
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
}
