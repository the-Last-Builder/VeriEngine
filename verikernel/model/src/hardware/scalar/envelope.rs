//! Closed rational output ranges for every permitted SFU word. These bounds
//! are necessary, not a replacement for membership or a proof of existence.
//! In particular an interval crossing the subnormal gap may include values
//! that cannot be returned. Do not round either endpoint to a normal word.
use super::*;
use verimath_model::analysis::{self, limits, ring};

pub mod bin;
mod controls;
pub mod normalization;
pub mod shift;
pub mod weight;

verus! {

pub ghost struct RationalRange {
    pub lo: SpecRat,
    pub hi: SpecRat,
}

impl RationalRange {
    pub open spec fn dyadic(b: CoreValueRange) -> Self {
        Self { lo: dy_to_rat(b.lo), hi: dy_to_rat(b.hi) }
    }

    pub open spec fn covers(self, z: Cut) -> bool {
        &&& rat_wf(self.lo) && rat_wf(self.hi)
        &&& Cut::point(rat_real(self.lo)).le(z)
        &&& z.le(Cut::point(rat_real(self.hi)))
    }

    /// Rational arithmetic only. Both relative factors are nonnegative
    /// for the selected profiles. The lower endpoint is clamped at +0.
    pub open spec fn widen(self, rel: CoreDy, add: CoreDy) -> Self {
        let r = dy_to_rat(rel);
        let a = dy_to_rat(add);
        Self {
            lo: rat_max(rat_zero(), rat_sub(rat_mul(self.lo, rat_sub(rat_one(), r)), a)),
            hi: rat_add(rat_mul(self.hi, rat_add(rat_one(), r)), a),
        }
    }

    pub open spec fn contains(self, word: int) -> bool {
        let y = binary_value(Storage::F32, word);
        &&& Storage::F32.finite(word)
        &&& word == 0 || 0x00800000 <= word < 0x7f800000
        &&& rat_wf(y) && rat_wf(self.lo) && rat_wf(self.hi)
        &&& rat_le(self.lo, y) && rat_le(y, self.hi)
        &&& rat_real(self.lo) <= Storage::F32.decode(word) <= rat_real(self.hi)
    }

    pub open spec fn inverse(self) -> Self {
        Self { lo: rat_div(rat_one(), self.hi), hi: rat_div(rat_one(), self.lo) }
    }
}

proof fn profile(arch: TargetArch)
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

proof fn scale(lo: real, z: Cut, hi: real, k: real)
    requires
        z.wf(),
        Cut::point(lo).le(z),
        z.le(Cut::point(hi)),
        k >= 0real,
    ensures
        Cut::point(lo * k).le(z.mul(Cut::point(k))),
        z.mul(Cut::point(k)).le(Cut::point(hi * k)),
{
    analysis::lemma_point(lo);
    analysis::lemma_point(hi);
    analysis::lemma_point(k);
    limits::lemma_point_order(0real, k);
    ring::lemma_mul_order(Cut::point(lo), z, Cut::point(k));
    ring::lemma_mul_order(z, Cut::point(hi), Cut::point(k));
    ring::lemma_mul_points(lo, k);
    ring::lemma_mul_points(hi, k);
}

proof fn output(b: RationalRange, z: Cut, rel: CoreDy, add: CoreDy, word: int)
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
    limits::lemma_point_order(lo * (1real - r), v + a);
    limits::lemma_point_order(v - a, hi * (1real + r));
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

pub open spec fn flushed(a: int) -> SpecRat {
    if a % Storage::F32.sign_bit() < 0x00800000 {
        rat_zero()
    } else {
        binary_value(Storage::F32, a)
    }
}

pub open spec fn ex2_bounds(arch: TargetArch, a: int, b: RationalRange) -> RationalRange {
    let p = spec_hw_profile(arch);
    if flushed(a).num == 0 {
        RationalRange { lo: rat_one(), hi: rat_one() }
    } else {
        b.widen(p.ex2_approx_rel, p.ex2_approx_abs)
    }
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
    broadcast use ScalarResult::lemma_from_codes;

    lemma_binary_value(t, a);
    ex2::lemma_ideal(x);
    if x.num % (x.den as int) == 0 {
        bin::integral(x);
        ex2::lemma_enclosure_point(p, x, dy_int_to_rat(1, e), y);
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
    bin::lemma_ideal_bin(flushed(a));
    lemma_ex2(arch, a, word, RationalRange::dyadic(bin::ideal_bin(flushed(a))));
}

proof fn reciprocal(d: SpecRat)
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

proof fn denominator(arch: TargetArch, a: int, word: int)
    requires
        rcp_approx_ftz_f32(arch, a).allows(word),
    ensures
        Storage::F32.finite(a),
        0real < Storage::F32.decode(a),
        rat_wf(binary_value(Storage::F32, a)),
        rat_real(binary_value(Storage::F32, a)) == Storage::F32.decode(a),
{
    broadcast use ScalarResult::lemma_from_codes;

    lemma_binary_value(Storage::F32, a);
    lemma_rat_compare(rat_zero(), binary_value(Storage::F32, a));
    assert(rat_real(rat_zero()) == 0real) by (compute);
}

/// Use the actual positive denominator, not an unrounded source expression.
pub proof fn lemma_rcp(arch: TargetArch, a: int, word: int, b: RationalRange)
    requires
        rcp_approx_ftz_f32(arch, a).allows(word),
        b.covers(Cut::point(1real / Storage::F32.decode(a))),
    ensures
        Storage::F32.finite(a),
        Storage::F32.decode(a) > 0real,
        b.widen(
            spec_hw_profile(arch).rcp_approx_rel,
            spec_hw_profile(arch).rcp_approx_abs,
        ).contains(word),
{
    let t = Storage::F32;
    let d = binary_value(t, a);
    let y = binary_value(t, word);
    let p = spec_hw_profile(arch);
    let z = rat_div(rat_one(), d);
    broadcast use ScalarResult::lemma_from_codes;

    denominator(arch, a, word);
    reciprocal(d);
    lemma_budget_point(z, y, p.rcp_approx_rel, p.rcp_approx_abs);
    profile(arch);
    output(b, Cut::point(rat_real(z)), p.rcp_approx_rel, p.rcp_approx_abs, word);
}

// Shared by reciprocal and the integral ex2 branch. No sign or scale
// restriction is needed to split the rational absolute error at a point.
pub(super) proof fn lemma_budget_point(z: SpecRat, y: SpecRat, rel: CoreDy, add: CoreDy)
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
    analysis::lemma_point(v);
    ring::lemma_mul_points(v, 1real - c);
    ring::lemma_mul_points(v, 1real + c);
    limits::lemma_point_order(v * (1real - c), w + h);
    limits::lemma_point_order(w - h, v * (1real + c));
    assert(v * (1real - c) == v - c * v && v * (1real + c) == v + c * v) by (nonlinear_arith);
}

/// Reversing endpoints is sound only on a strictly positive input interval.
/// A singleton at binary_value(F32,a) gives exact rational ideal endpoints.
pub proof fn lemma_rcp_range(arch: TargetArch, a: int, word: int, input: RationalRange)
    requires
        rcp_approx_ftz_f32(arch, a).allows(word),
        rat_wf(input.lo),
        rat_wf(input.hi),
        0real < rat_real(input.lo) <= Storage::F32.decode(a) <= rat_real(input.hi),
    ensures
        ({
            let p = spec_hw_profile(arch);
            input.inverse().widen(p.rcp_approx_rel, p.rcp_approx_abs).contains(word)
        }),
{
    let l = rat_real(input.lo);
    let h = rat_real(input.hi);
    let x = Storage::F32.decode(a);
    reciprocal(input.lo);
    reciprocal(input.hi);
    assert(1real / h <= 1real / x <= 1real / l) by (nonlinear_arith)
        requires
            0real < l <= x <= h,
    ;
    limits::lemma_point_order(1real / h, 1real / x);
    limits::lemma_point_order(1real / x, 1real / l);
    lemma_rcp(arch, a, word, input.inverse());
}

/// No input interval premise: use the singleton at the decoded denominator.
pub proof fn lemma_rcp_exact(arch: TargetArch, a: int, word: int)
    requires
        rcp_approx_ftz_f32(arch, a).allows(word),
    ensures
        ({
            let p = spec_hw_profile(arch);
            let d = binary_value(Storage::F32, a);
            let b = RationalRange { lo: d, hi: d };
            &&& 0real < Storage::F32.decode(a)
            &&& b.inverse().widen(p.rcp_approx_rel, p.rcp_approx_abs).contains(word)
        }),
{
    denominator(arch, a, word);
    let d = binary_value(Storage::F32, a);
    lemma_rcp_range(arch, a, word, RationalRange { lo: d, hi: d });
}

} // verus!
