//! Reserve a conversion allowance *before* resolving either scalar choice.
//! The normalization enclosure bounds every possible source of the cast.
use super::*;

verus! {

pub open spec fn magnitude(arch: TargetArch, p: Pair) -> real {
    let t = Storage::F32;
    (abs(t.decode(p.numerator)) + normalization::radius(arch, p.numerator, p.mass)) / t.decode(
        p.mass,
    )
}

pub open spec fn reserve(arch: TargetArch, p: Pair) -> real {
    let h = spec_hw_profile(arch);
    real_dy(h.bf16_cast_rel) * magnitude(arch, p) + real_dy(h.bf16_cast_abs)
}

pub proof fn lemma_source(arch: TargetArch, p: Pair, r: int, q: int)
    requires
        rcp_approx_ftz_f32(arch, p.mass).allows(r),
        mul_rn_f32(arch, p.numerator, r).allows(q),
        magnitude(arch, p) < two(128) - two(119),
    ensures
        packed::castable(q),
        abs(Storage::F32.decode(q)) <= magnitude(arch, p),
{
    hide(rcp_approx_ftz_f32);
    hide(mul_rn_f32);
    hide(normalization::radius);
    normalization::lemma_radius(arch, p.numerator, p.mass, r, q);
    let t = Storage::F32;
    let d = t.decode(p.mass);
    let n = t.decode(p.numerator);
    let x = t.decode(q);
    let c = normalization::radius(arch, p.numerator, p.mass);
    assert(abs(x) <= (abs(n) + c) / d) by (nonlinear_arith)
        requires
            d > 0real,
            -c <= x * d - n <= c,
            -abs(n) <= n <= abs(n),
            abs(x) == x || abs(x) == -x,
    ;
}

proof fn lemma_cast_error(arch: TargetArch, p: Pair, q: int, b: int)
    requires
        packed::rounded(arch, q, b),
        abs(Storage::F32.decode(q)) <= magnitude(arch, p),
    ensures
        abs(Storage::Bf16.decode(b) - Storage::F32.decode(q)) <= reserve(arch, p),
{
    hide(magnitude);
    let h = spec_hw_profile(arch);
    lemma_binary_value(Storage::F32, q);
    lemma_binary_value(Storage::Bf16, b);
    error(
        binary_value(Storage::Bf16, b),
        binary_value(Storage::F32, q),
        h.bf16_cast_rel,
        h.bf16_cast_abs,
    );
    let rel = real_dy(h.bf16_cast_rel);
    match arch {
        TargetArch::Sm90 | TargetArch::Sm90a => {},
        TargetArch::Sm120 | TargetArch::Sm120a => {},
    }
    assert(rel >= 0real) by {
        reveal(dy_to_rat);
        reveal(dy_int_to_rat);
        reveal(vstd::arithmetic::power::pow);
        assert(real_dy(spec_hw_profile(TargetArch::Sm90).bf16_cast_rel) >= 0real && real_dy(
            spec_hw_profile(TargetArch::Sm120).bf16_cast_rel,
        ) >= 0real) by (compute);
    }
    let x = abs(Storage::F32.decode(q));
    let m = magnitude(arch, p);
    assert(rel * x <= rel * m) by (nonlinear_arith)
        requires
            rel >= 0real,
            x <= m,
    ;
}

/// The reference need not be representable as a point cut.
pub proof fn lemma_total(arch: TargetArch, p: Pair, q: int, b: int, y: Cut, tolerance: Cut)
    requires
        packed::rounded(arch, q, b),
        abs(Storage::F32.decode(q)) <= magnitude(arch, p),
        y.wf(),
        tolerance.wf(),
        Cut::point(Storage::F32.decode(q)).sub(y).abs().le(
            tolerance.sub(Cut::point(reserve(arch, p))),
        ),
    ensures
        Cut::point(Storage::Bf16.decode(b)).sub(y).abs().le(tolerance),
{
    hide(packed::rounded);
    hide(reserve);
    hide(magnitude);
    lemma_cast_error(arch, p, q, b);
    let x = Storage::F32.decode(q);
    let z = Storage::Bf16.decode(b);
    let c = reserve(arch, p);
    let a = Cut::point(x);
    let delta = Cut::point(z - x);
    let bound = Cut::point(c);
    lemma_point(x);
    lemma_point(z - x);
    lemma_point(c);
    lemma_sub(a, y);
    lemma_sub(tolerance, bound);
    let inherited = tolerance.sub(bound);
    charge(a.sub(y), inherited, delta);
    lemma_abs_point(z - x);
    lemma_point_order(abs(z - x), c);
    lemma_point(abs(z - x));
    lemma_add_order(delta.abs(), bound, inherited);
    lemma_add(inherited, delta.abs());
    lemma_add(inherited, bound);
    lemma_add(a.sub(y), delta);
    lemma_neg(y);
    lemma_add_assoc(delta, a, y.neg());
    lemma_add_points(z - x, x);
}

} // verus!
