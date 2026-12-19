//! Charge SFU error to the issued weight, including when FTZ returns zero.
use super::*;
use verimath_model::analysis::{addition, exponential, logarithm};

verus! {

proof fn coefficients(arch: TargetArch)
    ensures
        ({
            let p = spec_hw_profile(arch);
            &&& 0real <= real_dy(p.ex2_approx_rel) <= 1real / 2048real
            &&& real_dy(p.ex2_approx_abs) <= 1real / 16777216real
        }),
{
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    reveal(vstd::arithmetic::power::pow);
    assert({
        let p = spec_hw_profile(TargetArch::Sm90);
        let q = spec_hw_profile(TargetArch::Sm120);
        &&& 0real <= real_dy(p.ex2_approx_rel) <= 1real / 2048real
        &&& real_dy(p.ex2_approx_abs) <= 1real / 16777216real
        &&& 0real <= real_dy(q.ex2_approx_rel) <= 1real / 2048real
        &&& real_dy(q.ex2_approx_abs) <= 1real / 16777216real
    }) by (compute);
    match arch {
        TargetArch::Sm90 | TargetArch::Sm90a => {},
        TargetArch::Sm120 | TargetArch::Sm120a => {},
    }
}

proof fn unit_interval(x: SpecRat)
    requires
        rat_wf(x),
        x.num <= 0,
    ensures
        ex2::ideal(x).wf(),
        ex2::ideal(x).above(0real),
        ex2::ideal(x).le(Cut::point(1real)),
{
    ex2::lemma_ideal(x);
    lemma_rat_abs(x);
    let l = Cut::point(2real).log();
    let t = Cut::point(rat_real(x));
    let zero = Cut::point(0real);
    analysis::lemma_point(2real);
    analysis::lemma_point(0real);
    analysis::lemma_point(rat_real(x));
    logarithm::lemma_exp_log(Cut::point(2real));
    exponential::lemma_exp_zero();
    exponential::lemma_exp_order(zero, l);
    limits::lemma_point_order(1real, 2real);
    limits::lemma_point_order(rat_real(x), 0real);
    ring::lemma_mul_order(t, zero, l);
    ring::lemma_mul_zero(l);
    ring::lemma_mul(t, l);
    exponential::lemma_exp_order(t.mul(l), zero);
}

// Compare the two proposed endpoints after scaling by the positive factors
// from the enclosure. No reciprocal of the output or of the ideal is needed.
proof fn endpoints(y: real, r: real, a: real)
    requires
        y >= 0real,
        0real <= r <= 1real / 2048real,
        a <= 1real / 16777216real,
    ensures
        ({
            let d = y / 1024real + 1real / 8388608real;
            &&& y + a <= (y + d) * (1real - r)
            &&& (y - d) * (1real + r) <= y - a
        }),
{
    assert(0real <= y * r <= y / 2048real) by (nonlinear_arith)
        requires
            y >= 0real,
            0real <= r <= 1real / 2048real,
    ;
    let d = y / 1024real + 1real / 8388608real;
    assert((y + d) * (1real - r) == y + d - y * r - d * r) by (nonlinear_arith);
    assert((y - d) * (1real + r) == y - d + y * r - d * r) by (nonlinear_arith);
    assert(0real <= d * r <= d / 2048real) by (nonlinear_arith)
        requires
            d >= 0real,
            0real <= r <= 1real / 2048real,
    ;
}

proof fn charge(z: Cut, y: real, r: real, a: real)
    requires
        z.wf(),
        z.le(Cut::point(1real)),
        y >= 0real,
        0real <= r <= 1real / 2048real,
        a <= 1real / 16777216real,
        z.mul(Cut::point(1real - r)).le(Cut::point(y + a)),
        Cut::point(y - a).le(z.mul(Cut::point(1real + r))),
    ensures
        y <= 129real / 128real,
        z.sub(Cut::point(y)).abs().le(Cut::point(y / 1024real + 1real / 8388608real)),
{
    let d = y / 1024real + 1real / 8388608real;
    let lo = y - d;
    let hi = y + d;
    let m = 1real - r;
    let p = 1real + r;
    endpoints(y, r, a);
    analysis::lemma_point(m);
    analysis::lemma_point(p);
    analysis::lemma_point(1real);
    limits::lemma_point_order(0real, m);
    limits::lemma_point_order(0real, p);
    ring::lemma_mul_order(z, Cut::point(1real), Cut::point(p));
    ring::lemma_mul_points(1real, p);
    assert(Cut::point(y - a).le(Cut::point(p)));
    limits::lemma_point_order(y - a, p);
    analysis::lemma_point(lo);
    analysis::lemma_point(hi);
    limits::lemma_point_order(lo * p, y - a);
    limits::lemma_point_order(y + a, hi * m);
    ring::lemma_mul_points(lo, p);
    ring::lemma_mul_points(hi, m);
    ring::lemma_mul_order(Cut::point(lo), z, Cut::point(p));
    ring::lemma_mul_order(z, Cut::point(hi), Cut::point(m));
    assert(Cut::point(lo).le(z));
    assert(z.le(Cut::point(hi)));
    let e = z.sub(Cut::point(y));
    analysis::lemma_point(y);
    analysis::lemma_point(d);
    analysis::lemma_point(-d);
    addition::lemma_sub(z, Cut::point(y));
    addition::lemma_add_points(-d, y);
    addition::lemma_add_points(d, y);
    addition::lemma_add_order(Cut::point(-d), e, Cut::point(y));
    addition::lemma_add_order(e, Cut::point(d), Cut::point(y));
    addition::lemma_neg(e);
    addition::lemma_neg_order(e, d);
    limits::lemma_endpoints(e, -d);
    limits::lemma_endpoints(e.neg(), d);
}

/// For any allowed result of a nonpositive flushed argument. The additive
/// term covers the underflow tail independently of the size of the word.
pub proof fn lemma_precision(arch: TargetArch, a: int, w: int)
    requires
        flushed(a).num <= 0,
        ex2_approx_ftz_f32(arch, a).allows(w),
    ensures
        Storage::F32.finite(a),
        Storage::F32.finite(w),
        flushed(a).num == 0 ==> w == 0x3f800000,
        ({
            let z = ex2::ideal(flushed(a));
            let y = Storage::F32.decode(w);
            &&& z.wf()
            &&& z.above(0real)
            &&& z.nonnegative()
            &&& z.le(Cut::point(1real))
            &&& 0real <= y <= 129real / 128real
            &&& z.sub(Cut::point(y)).abs().le(Cut::point(y / 1024real + 1real / 8388608real))
        }),
{
    let t = Storage::F32;
    let x = flushed(a);
    let p = spec_hw_profile(arch);
    let y = binary_value(t, w);
    broadcast use ScalarResult::lemma_from_codes;

    lemma_ex2_bin(arch, a, w);
    lemma_binary_value(t, a);
    lemma_binary_value(t, w);
    unit_interval(x);
    if x.num % (x.den as int) == 0 {
        bin::integral(x);
        ex2::lemma_enclosure_point(p, x, dy_int_to_rat(1, x.num / (x.den as int)), y);
    }
    assert(ex2::enclosure(p, x, ex2::ideal(x), y));
    lemma_rat_compare(rat_zero(), y);
    assert(rat_real(rat_zero()) == 0real) by (compute);
    coefficients(arch);
    charge(ex2::ideal(x), t.decode(w), real_dy(p.ex2_approx_rel), real_dy(p.ex2_approx_abs));
}

} // verus!
