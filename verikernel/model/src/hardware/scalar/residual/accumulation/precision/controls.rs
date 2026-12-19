//! Exercise the physical filters, including two nonzero rounding errors
//! and a cast whose error alone exceeds the uncast step allowance.
use super::super::super::controls as residual_controls;
use super::*;

verus! {

// Start with a masked -0. The last update rounds both midpoints back
// to their respective prior words, with opposite signed errors.
proof fn midpoints(arch: TargetArch) {
    hide(fma_rn_f32);
    hide(add_rn_f32);
    hide(cvt_rn_bf16_f32);
    let t = Storage::F32;
    let one = 0x3f800000int;
    let neg = 0xbf800000int;
    let tiny = 0x33800000int;
    let zero = Pair { numerator: 0, mass: 0 };
    let pair = Pair { numerator: neg, mass: one };
    let mask = Step { weight: 0x80000000, value: neg, half: None, wide: 0x80000000, out: zero };
    let full = Step { weight: one, value: neg, half: None, wide: one, out: pair };
    let tie = Step { weight: tiny, value: neg, half: None, wide: tiny, out: pair };
    reveal(vstd::arithmetic::power::pow);
    reveal(rat_mul);
    reveal(rat_add);
    reveal(rat_sub);
    reveal(rat_lt);
    reveal(rat_le);
    assert({
        let t = Storage::F32;
        let z = binary_value(t, 0);
        let a = rat_add(z, binary_value(t, 0x80000000));
        let b = rat_add(z, binary_value(t, 0x3f800000));
        let c = rat_add(binary_value(t, 0x3f800000), binary_value(t, 0x33800000));
        let f = rounding::fma_exact(0x80000000, 0xbf800000, 0);
        let g = rounding::fma_exact(0x3f800000, 0xbf800000, 0);
        let h = rounding::fma_exact(0x33800000, 0xbf800000, 0xbf800000);
        &&& t.sign_bit() == 0x80000000 && t.finite(0) && t.finite(0x80000000)
        &&& t.finite(0x3f800000) && t.finite(0xbf800000) && t.finite(0x33800000)
        &&& t.decode(0x80000000) == 0real && t.decode(0x3f800000) == 1real
        &&& t.decode(0xbf800000) == -1real && t.decode(0x33800000) == 1real / 16777216real
        &&& t.castable(rat_real(a)) && t.castable(rat_real(b)) && t.castable(rat_real(c))
        &&& t.castable(rat_real(f)) && t.castable(rat_real(g)) && t.castable(rat_real(h))
        &&& rn_cell(t, 0, a, false) && rn_cell(t, 0, f, false)
        &&& rn_cell(t, 0x3f800000, b, false) && rn_cell(t, 0xbf800000, g, false)
        &&& rn_cell(t, 0x3f800000, c, false) && rn_cell(t, 0xbf800000, h, true)
    }) by (compute);
    residual_controls::pair(arch, 0, 0, 0x80000000, neg, 0x80000000, 0, 0);
    residual_controls::pair(arch, 0, 0, one, neg, one, neg, one);
    residual_controls::pair(arch, neg, one, tiny, neg, tiny, neg, one);
    let steps = seq![mask, full, tie];
    assert(admissible(arch, steps) && bounded(steps)) by {
        assert forall|i: int| 0 <= i < steps.len() implies #[trigger] steps[i].allowed(
            arch,
            at(steps, i),
        ) && steps[i].half is None && t.decode(steps[i].weight) <= 129real / 128real && abs(
            t.decode(steps[i].value),
        ) <= 1real by {
            if i == 0 {
                assert(steps[i] == mask);
            } else if i == 1 {
                assert(steps[i] == full);
            } else {
                assert(steps[i] == tie);
            }
        }
    }
    lemma_prefix_bound(arch, steps, 0);
    lemma_prefix_bound(arch, steps, 1);
    assert(!has_positive(steps, 1));
    assert(exact_mass(steps, 1) == 0real && t.decode(at(steps, 1).numerator) == 0real);
    lemma_prefix_bound(arch, steps, 3);
    assert(t.decode(steps[1].weight) == 1real);
    assert(has_one(steps, 3));
    assert(t.decode(at(steps, 3).mass) >= 63real / 64real);
    lemma_point(1real);
    lemma_abs_point(1real);
    lemma_step_bound(arch, steps, 2, Cut::point(1real));
    assert(t.decode(tie.out.mass) - (t.decode(pair.mass) + t.decode(tiny)) == -1real
        / 16777216real);
    assert(t.decode(tie.out.numerator) - (t.decode(tiny) * t.decode(neg) + t.decode(pair.numerator))
        == 1real / 16777216real);
}

proof fn cast_midpoint() {
    hide(fma_rn_f32);
    hide(add_rn_f32);
    hide(cvt_rn_bf16_f32);
    let arch = TargetArch::Sm90a;
    let w = 0x3f808000int;
    let one = 0x3f800000int;
    let s = Step {
        weight: w,
        value: one,
        half: Some(0x3f80),
        wide: one,
        out: Pair { numerator: one, mass: w },
    };
    let steps = seq![s];
    signed_zero_and_conversion();
    reveal(vstd::arithmetic::power::pow);
    reveal(dy_int_to_rat);
    reveal(dy_to_rat);
    reveal(rat_mul);
    reveal(rat_add);
    reveal(rat_sub);
    reveal(rat_lt);
    reveal(rat_le);
    reveal(rat_abs);
    assert({
        let t = Storage::F32;
        let a = rat_add(binary_value(t, 0), binary_value(t, 0x3f808000));
        let f = rounding::fma_exact(0x3f800000, 0x3f800000, 0);
        &&& t.sign_bit() == 0x80000000 && t.finite(0) && t.finite(0x3f808000)
        &&& t.finite(0x3f800000) && Storage::Bf16.finite(0x3f80)
        &&& spec_hw_f32_finite(spec_hw_profile(TargetArch::Sm90a), binary_value(t, 0x3f800000))
        &&& t.castable(rat_real(a)) && t.castable(rat_real(f))
        &&& rn_cell(t, 0x3f808000, a, false) && rn_cell(t, 0x3f800000, f, false)
        &&& t.decode(0) == 0real && t.decode(0x3f808000) == 257real / 256real
        &&& t.decode(0x3f800000) == 1real
    }) by (compute);
    residual_controls::pair(arch, 0, 0, w, one, one, one, w);
    assert(s.allowed(arch, at(steps, 0)));
    assert(admissible(arch, steps));
    assert(steps[0].half is Some);
    assert(!bounded(steps));
    lemma_mul_points(0real, 0real);
    lemma_add_points(0real, 0real);
    lemma_add_points(-1real / 256real, 0real);
    lemma_abs_point(-1real / 256real);
    lemma_point_order(1real / 256real, 1real / 16384real);
    assert(!s.error(at(steps, 0), Cut::point(0real)).abs().le(Cut::point(1real / 16384real)));
}

} // verus!
