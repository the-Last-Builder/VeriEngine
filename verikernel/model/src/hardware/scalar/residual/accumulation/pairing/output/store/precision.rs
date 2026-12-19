//! Discharge the pre-choice normalization and store obligations in numerator units.
use super::*;

pub mod row;

verus! {

spec fn coefficients(h: HwNumericProfile) -> bool {
    &&& 0real <= real_dy(h.rcp_approx_rel) <= 1real / 65536real
    &&& 0real <= real_dy(h.rcp_approx_abs) <= 1real / 33554432real
    &&& 0real <= real_dy(h.f32_mul_rel) <= 1real / 65536real
    &&& 0real <= real_dy(h.f32_subnormal_abs) <= 1real / 65536real
    &&& 0real <= real_dy(h.bf16_cast_rel) <= 1real / 256real
    &&& 0real <= real_dy(h.bf16_cast_abs) <= 1real / 65536real
}

proof fn lemma_coefficients(arch: TargetArch)
    ensures
        coefficients(spec_hw_profile(arch)),
{
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    reveal(vstd::arithmetic::power::pow);
    assert(coefficients(spec_hw_profile(TargetArch::Sm90)) && coefficients(
        spec_hw_profile(TargetArch::Sm120),
    )) by (compute);
    match arch {
        TargetArch::Sm90 | TargetArch::Sm90a => {},
        TargetArch::Sm120 | TargetArch::Sm120a => {},
    }
}

proof fn lemma_normal(word: int)
    requires
        Storage::F32.finite(word),
        Storage::F32.decode(word) >= 63real / 64real,
    ensures
        0x00800000 <= word <= 0x7f7fffff,
{
    lemma_layout(word);
    lemma_significand(word);
    if word < 0x00800000 {
        reveal(vstd::arithmetic::power::pow);
        assert(Storage::F32.finite(0x00800000) && abs(Storage::F32.decode(0x00800000)) < 63real
            / 64real) by (compute);
        lemma_f32_magnitude_order(word, 0x00800000);
    }
}

/// Neither the reciprocal nor the multiply or conversion choices are needed.
pub proof fn lemma_range(arch: TargetArch, p: Pair, tail: Tail)
    requires
        Storage::F32.finite(p.mass),
        Storage::F32.finite(p.numerator),
        63real / 64real <= Storage::F32.decode(p.mass) <= 512real,
        abs(Storage::F32.decode(p.numerator)) <= Storage::F32.decode(p.mass) + 1real / 32real,
    ensures
        norm::in_range(arch, p),
        tail.in_range(arch, p),
        0real <= normalization::radius(arch, p.numerator, p.mass) <= Storage::F32.decode(p.mass)
            / 2048real,
        0real <= narrowing::reserve(arch, p) <= 1real / 200real,
{
    lemma_normal(p.mass);
    lemma_coefficients(arch);
    let h = spec_hw_profile(arch);
    let d = Storage::F32.decode(p.mass);
    let x = abs(Storage::F32.decode(p.numerator));
    let c = normalization::reciprocal_charge(arch, p.numerator, p.mass);
    let rel = real_dy(h.rcp_approx_rel);
    let floor = real_dy(h.rcp_approx_abs);
    assert(0real <= c <= d / 8192real) by (nonlinear_arith)
        requires
            63real / 64real <= d <= 512real,
            0real <= x <= d + 1real / 32real,
            0real <= rel <= 1real / 65536real,
            0real <= floor <= 1real / 33554432real,
            c == x * (rel + d * floor),
    ;
    let r = normalization::radius(arch, p.numerator, p.mass);
    let mul = real_dy(h.f32_mul_rel);
    let tiny = real_dy(h.f32_subnormal_abs);
    assert(0real <= r <= d / 2048real) by (nonlinear_arith)
        requires
            d >= 63real / 64real,
            0real <= x <= d + 1real / 32real,
            0real <= c <= d / 8192real,
            0real <= mul <= 1real / 65536real,
            0real <= tiny <= 1real / 65536real,
            r == c + mul * (x + c) + d * tiny,
    ;
    reveal(vstd::arithmetic::power::pow);
    assert(two(128) - two(103) > 2real && two(128) - two(119) > 2real) by (compute);
    let limit = two(128) - two(103);
    assert(x + c < d * limit) by (nonlinear_arith)
        requires
            d >= 63real / 64real,
            x <= d + 1real / 32real,
            c <= d / 8192real,
            limit > 2real,
    ;
    let m = narrowing::magnitude(arch, p);
    assert(0real <= m <= 9real / 8real) by (nonlinear_arith)
        requires
            d >= 63real / 64real,
            0real <= x <= d + 1real / 32real,
            0real <= r <= d / 2048real,
            m == (x + r) / d,
    ;
    let cast = real_dy(h.bf16_cast_rel);
    let add = real_dy(h.bf16_cast_abs);
    assert(0real <= cast * m + add <= 1real / 200real) by (nonlinear_arith)
        requires
            0real <= m <= 9real / 8real,
            0real <= cast <= 1real / 256real,
            0real <= add <= 1real / 65536real,
    ;
}

/// Keep the tolerance as a cut: only the lower bound on what remains after
/// a possible BF16 conversion is a point.
pub proof fn lemma_budget(arch: TargetArch, steps: Seq<Step>, y: Cut, tail: Tail, tolerance: Cut)
    requires
        tolerance.wf(),
        Cut::point(49real / 1000real).le(tolerance),
        ({
            let n = steps.len() as int;
            let p = at(steps, n);
            let d = Storage::F32.decode(p.mass);
            &&& Storage::F32.finite(p.mass) && Storage::F32.finite(p.numerator)
            &&& 63real / 64real <= d <= 512real
            &&& abs(Storage::F32.decode(p.numerator)) <= d + 1real / 32real
            &&& signed(steps, n, y).wf()
            &&& signed(steps, n, y).abs().le(Cut::point(d / 25real))
        }),
    ensures
        ({
            let p = at(steps, steps.len() as int);
            let inherited = tail.inherited(arch, p, tolerance);
            &&& tail.in_range(arch, p)
            &&& inherited.wf()
            &&& budget(arch, steps, y, inherited)
        }),
{
    hide(signed);
    hide(normalization::radius);
    hide(narrowing::reserve);
    hide(norm::in_range);
    let n = steps.len() as int;
    let p = at(steps, n);
    let d = Storage::F32.decode(p.mass);
    let s = signed(steps, n, y);
    let r = normalization::radius(arch, p.numerator, p.mass);
    let inherited = tail.inherited(arch, p, tolerance);
    let left = 44real / 1000real;
    lemma_range(arch, p, tail);
    lemma_point(left);
    if tail.tmp_h is Some {
        let b = narrowing::reserve(arch, p);
        lemma_point(b);
        lemma_sub(tolerance, Cut::point(b));
        lemma_add_points(left, b);
        lemma_point_order(left + b, 49real / 1000real);
        lemma_add_order(Cut::point(left), inherited, Cut::point(b));
    } else {
        lemma_point_order(left, 49real / 1000real);
    }
    assert(Cut::point(left).le(inherited));
    lemma_point(d);
    lemma_point_order(0real, d);
    lemma_mul_order(Cut::point(left), inherited, Cut::point(d));
    lemma_mul_points(left, d);
    lemma_abs(s);
    lemma_point(d / 25real);
    lemma_point(r);
    lemma_add_order(s.abs(), Cut::point(d / 25real), Cut::point(r));
    lemma_add_points(d / 25real, r);
    assert(d / 25real + r <= left * d) by (nonlinear_arith)
        requires
            d > 0real,
            r <= d / 2048real,
            left == 44real / 1000real,
    ;
    lemma_point_order(d / 25real + r, left * d);
}

} // verus!
