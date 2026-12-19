//! The mask, fractional argument and flushed subnormal share a single maximum.
use super::*;

verus! {

spec fn sample(arch: TargetArch, scale: int) -> Shift {
    Shift {
        arch,
        scores: seq![0xbf000000int, 0int, 0xbf000000int, 0x80000001int],
        active: seq![true, true, false, true],
        sentinel: 0xbf000000,
        scale,
    }
}

proof fn words()
    ensures
        ({
            let t = Storage::F32;
            &&& t.finite(0xbf000000) && t.decode(0xbf000000) == -1real / 2real
            &&& t.finite(0) && t.decode(0) == 0real
            &&& t.finite(0x80000001) && -1real / 2real < t.decode(0x80000001) < 0real
            &&& t.finite(log2_e_word()) && t.decode(log2_e_word()) == coefficient()
            &&& t.finite(0x3f800000) && t.decode(0x3f800000) == 1real
            &&& t.castable(32real) && t.castable(64real) && t.castable(64real * coefficient())
        }),
{
    reveal(vstd::arithmetic::power::pow);
    assert({
        let t = Storage::F32;
        &&& t.finite(0xbf000000) && t.decode(0xbf000000) == -1real / 2real
        &&& t.finite(0) && t.decode(0) == 0real
        &&& t.finite(0x80000001) && -1real / 2real < t.decode(0x80000001) < 0real
        &&& t.finite(log2_e_word()) && t.decode(log2_e_word()) == coefficient()
        &&& t.finite(0x3f800000) && t.decode(0x3f800000) == 1real
        &&& t.castable(32real) && t.castable(64real) && t.castable(64real * coefficient())
    }) by (compute);
}

proof fn cases(arch: TargetArch) {
    hide(max_f32);
    hide(sub_rn_f32);
    hide(mul_rn_f32);
    hide(ex2_approx_ftz_f32);
    words();
    let x = sample(arch, log2_e_word());
    let t = Storage::F32;
    assert(x.active[1]);
    assert(x.ready(32real));
    x.lemma_maximum();
    assert(t.decode(x.maximum()) == 0real);
    lemma_drift(x, 0);
    physical(x, 0);
    assert(-1real < rat_real(flushed(x.argument(0))) < -1real / 2real);
    lemma_drift(x, 2);
    x.lemma_shift(32real);
    assert(x.shifted(2));
    assert(x.source(2) == x.maximum() && flushed(x.argument(2)) == rat_zero());
    lemma_drift(x, 3);
    assert(x.shifted(3));
    let b = 0x80000001int;
    let d = rounding::binary::lemma_sub_singleton(arch, b, x.maximum());
    singleton(sub_rn_f32(arch, b, x.maximum()), d);
    assert(d == x.delta(3));
    assert(abs(t.decode(d) - t.decode(b)) <= abs(t.decode(b) - t.decode(b)));
    let p = t.decode(d) * t.decode(x.scale);
    product_range(32real, t.decode(d), t.decode(x.scale));
    let a = rounding::binary::lemma_mul_singleton(arch, d, x.scale);
    singleton(mul_rn_f32(arch, d, x.scale), a);
    assert(a == x.argument(3));
    assert(abs(t.decode(a) - p) <= abs(t.decode(b) - p));
    assert(p == t.decode(b) * (12102203real / 8388608real));
    assert(2real * t.decode(b) < t.decode(a) < 0real);
    lemma_layout(a);
    lemma_zero(true);
    lemma_significand(a);
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.finite(0x80000002) && Storage::F32.decode(0x80000002) == 2real
        * Storage::F32.decode(0x80000001)) by (compute);
    if a > 0x80000002 {
        lemma_f32_magnitude_order(0x80000002, a);
    }
    assert(a == b && flushed(a) == rat_zero());
}

proof fn unit_scale_is_not_conversion(arch: TargetArch) {
    hide(max_f32);
    hide(sub_rn_f32);
    hide(mul_rn_f32);
    hide(ex2_approx_ftz_f32);
    words();
    let x = sample(arch, 0x3f800000);
    assert(x.active[1]);
    assert(x.ready(32real));
    scale_cell();
    assert(x.scale != completed::nearest(Cut::point(2real).log().reciprocal()));
    let t = Storage::F32;
    let b = 0xbf000000int;
    x.lemma_maximum();
    assert(t.decode(x.maximum()) == 0real);
    let d = rounding::binary::lemma_sub_singleton(arch, b, x.maximum());
    singleton(sub_rn_f32(arch, b, x.maximum()), d);
    assert(d == x.delta(0));
    assert(abs(t.decode(d) - t.decode(b)) <= abs(t.decode(b) - t.decode(b)));
    product_range(32real, t.decode(d), t.decode(x.scale));
    let a = rounding::binary::lemma_mul_singleton(arch, d, x.scale);
    singleton(mul_rn_f32(arch, d, x.scale), a);
    assert(a == x.argument(0));
    let exact = t.decode(d) * t.decode(x.scale);
    assert(abs(t.decode(a) - exact) <= abs(t.decode(b) - exact));
    assert(t.decode(a) == t.decode(b));
    flush_error(a);
    let r = -rat_real(flushed(a));
    assert(0real < r < 51real / 100real);
    let l = Cut::point(2real).log();
    let m = Cut::point(r);
    log_bounds();
    analysis::lemma_point(r);
    analysis::lemma_point(hi());
    limits::lemma_point_order(0real, r);
    ring::lemma_mul_order(l, Cut::point(hi()), m);
    ring::lemma_mul_points(hi(), r);
    ring::lemma_mul(m, l);
    assert(m.mul(l).le(Cut::point(hi() * r)));
    assert((16777216real / 24204405real) * r < 1real / 2real - allowance());
    analysis::lemma_point(hi() * r);
    assert(!m.mul(l).above(1real / 2real - allowance()));
    addition::lemma_neg_order(m.mul(l), t.decode(b) + allowance());
    addition::lemma_add_points(r, 0real);
    ring::lemma_mul_neg(m, l);
    assert(!Cut::point(rat_real(flushed(x.argument(0)))).mul(l).below(
        t.decode(x.source(0)) - t.decode(x.maximum()) + allowance(),
    ));
}

} // verus!
