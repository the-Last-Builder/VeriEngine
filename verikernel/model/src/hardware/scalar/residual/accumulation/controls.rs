//! The first cast loses 2^-8. The second value restores it in the numerator
//! while a half-ULP addition leaves the mass unchanged. Both errors matter.
use super::*;

verus! {

spec fn first() -> Step {
    Step {
        weight: 0x3f808000,
        value: 0x3f800000,
        half: Some(0x3f80),
        wide: 0x3f800000,
        out: Pair { numerator: 0x3f800000, mass: 0x3f808000 },
    }
}

spec fn second() -> Step {
    Step {
        weight: 0x33800000,
        value: 0x47800000,
        half: Some(0x3380),
        wide: 0x33800000,
        out: Pair { numerator: 0x3f808000, mass: 0x3f808000 },
    }
}

proof fn witnesses()
    ensures
        first().allowed(TargetArch::Sm90a, Pair { numerator: 0, mass: 0 }),
        second().allowed(TargetArch::Sm90a, first().out),
        ({
            let t = Storage::F32;
            &&& t.decode(first().weight) == 257real / 256real
            &&& t.decode(first().wide) == 1real
            &&& t.decode(second().weight) == 1real / 16777216real
            &&& t.decode(second().value) == 65536real
        }),
{
    signed_zero_and_conversion();
    reveal(vstd::arithmetic::power::pow);
    reveal(dy_int_to_rat);
    reveal(dy_to_rat);
    reveal(rat_mul);
    reveal(rat_add);
    reveal(rat_sub);
    reveal(rat_abs);
    reveal(rat_le);
    reveal(rat_lt);
    assert({
        let t = Storage::F32;
        let b = Storage::Bf16;
        let h = spec_hw_profile(TargetArch::Sm90a);
        let w = binary_value(t, 0x3f808000);
        let one = binary_value(t, 0x3f800000);
        let tiny = binary_value(t, 0x33800000);
        let d1 = rat_add(binary_value(t, 0), w);
        let p1 = rounding::fma_exact(0x3f800000, 0x3f800000, 0);
        let d2 = rat_add(w, tiny);
        let p2 = rounding::fma_exact(0x33800000, 0x47800000, 0x3f800000);
        &&& t.sign_bit() == 0x80000000 && t.finite(0) && t.finite(0x3f808000)
        &&& t.finite(0x3f800000) && t.finite(0x33800000) && t.finite(0x47800000)
        &&& t.decode(0x3f808000) == 257real / 256real && t.decode(0x3f800000) == 1real
        &&& t.decode(0x33800000) == 1real / 16777216real && t.decode(0x47800000) == 65536real
        &&& b.finite(0x3f80) && b.finite(0x3380)
        &&& spec_hw_f32_finite(h, one) && spec_hw_f32_finite(h, tiny)
        &&& b.castable(rat_real(tiny)) && rn_cell(b, 0x3380, tiny, false)
        &&& spec_hw_bf16_cast_axiom(h, tiny, binary_value(b, 0x3380))
        &&& t.castable(rat_real(d1)) && t.castable(rat_real(p1))
        &&& t.castable(rat_real(d2)) && t.castable(rat_real(p2))
        &&& rn_cell(t, 0x3f808000, d1, false) && rn_cell(t, 0x3f800000, p1, false)
        &&& rn_cell(t, 0x3f808000, d2, false) && rn_cell(t, 0x3f808000, p2, false)
        &&& spec_hw_f32_round_axiom(w, d1, h.f32_add_rel, h.f32_subnormal_abs)
        &&& spec_hw_f32_round_axiom(one, p1, h.f32_fma_rel, h.f32_subnormal_abs)
        &&& spec_hw_f32_round_axiom(w, d2, h.f32_add_rel, h.f32_subnormal_abs)
        &&& spec_hw_f32_round_axiom(w, p2, h.f32_fma_rel, h.f32_subnormal_abs)
    }) by (compute);
    vstd::set_lib::lemma_int_range(0, 65536);
    vstd::set_lib::lemma_int_range(0, 0x100000000);
    broadcast use ScalarResult::lemma_from_codes;

}

// With a -0 weight both updates from +0 yield +0. The scaled test passes
// even for q = 0 and y = 1 at zero tolerance, but normalization is invalid.
proof fn zero_mass() {
    let arch = TargetArch::Sm90a;
    let row = Step {
        weight: 0x80000000,
        value: 0x3f800000,
        half: Some(0x8000),
        wide: 0x80000000,
        out: Pair { numerator: 0, mass: 0 },
    };
    signed_zero_and_conversion();
    reveal(vstd::arithmetic::power::pow);
    reveal(dy_int_to_rat);
    reveal(dy_to_rat);
    reveal(rat_mul);
    reveal(rat_add);
    reveal(rat_sub);
    reveal(rat_abs);
    reveal(rat_le);
    reveal(rat_lt);
    assert({
        let t = Storage::F32;
        let h = spec_hw_profile(TargetArch::Sm90a);
        let z = binary_value(t, 0);
        let neg = binary_value(t, 0x80000000);
        let add = rat_add(z, neg);
        let fma = rounding::fma_exact(0x80000000, 0x3f800000, 0);
        &&& t.sign_bit() == 0x80000000 && t.finite(0) && t.finite(0x80000000)
        &&& t.finite(0x3f800000) && Storage::Bf16.finite(0x8000)
        &&& t.decode(0) == 0real && t.decode(0x80000000) == 0real
        &&& spec_hw_f32_finite(h, neg)
        &&& t.castable(rat_real(add)) && t.castable(rat_real(fma))
        &&& rn_cell(t, 0, add, false) && rn_cell(t, 0, fma, false)
        &&& spec_hw_f32_round_axiom(z, add, h.f32_add_rel, h.f32_subnormal_abs)
        &&& spec_hw_f32_round_axiom(z, fma, h.f32_fma_rel, h.f32_subnormal_abs)
    }) by (compute);
    vstd::set_lib::lemma_int_range(0, 0x100000000);
    broadcast use ScalarResult::lemma_from_codes;

    let steps = seq![row];
    let y = Cut::point(1real);
    let zero = Cut::point(0real);
    assert(row.allowed(arch, at(steps, 0)));
    assert(admissible(arch, steps));
    lemma_point(1real);
    lemma_prefix(arch, steps, 1, y);
    assert(!has_positive(steps, 1));
    assert(Storage::F32.decode(at(steps, 1).mass) == 0real);
    lemma_mul_points(1real, 0real);
    lemma_add_points(0real, 0real);
    lemma_abs_point(0real);
    lemma_mul_points(0real, 0real);
    assert(within_budget(steps, 1, y, 0, zero));
    lemma_add_points(1real, 0real);
    lemma_add_points(0real, -1real);
    lemma_abs_point(-1real);
    lemma_point_order(1real, 0real);
    assert(!zero.sub(y).abs().le(zero));
}

proof fn empty() {
    let steps = Seq::<Step>::empty();
    lemma_point(1real);
    lemma_prefix(TargetArch::Sm90a, steps, 0, Cut::point(1real));
    assert(!has_positive(steps, 0));
    assert(Storage::F32.decode(at(steps, 0).mass) == 0real);
    assert(signed(steps, 0, Cut::point(1real)) == Cut::point(0real));
}

proof fn cancellation() {
    let arch = TargetArch::Sm90a;
    let steps = seq![first(), second()];
    let y = Cut::point(1real);
    let zero = Cut::point(0real);
    let t = Storage::F32;
    witnesses();
    assert(admissible(arch, steps)) by {
        assert forall|i: int| 0 <= i < steps.len() implies #[trigger] steps[i].allowed(
            arch,
            at(steps, i),
        ) by {
            if i == 0 {
                assert(steps[i] == first());
            } else {
                assert(steps[i] == second());
            }
        }
    }
    assert(t.decode(steps[0].weight) > t.decode(steps[0].wide));
    assert(t.decode(steps[1].out.mass) - (t.decode(steps[0].out.mass) + t.decode(steps[1].weight))
        == -1real / 16777216real);
    assert(has_positive(steps, 2));
    lemma_point(1real);
    lemma_point(0real);
    lemma_prefix(arch, steps, 1, y);
    lemma_prefix(arch, steps, 2, y);
    let d = 257real / 256real;
    lemma_mul_points(1real, d);
    lemma_add_points(d, 0real);
    lemma_add_points(1real, -d);
    lemma_add_points(d, -d);
    assert(signed(steps, 1, y) == Cut::point(-1real / 256real));
    assert(signed(steps, 2, y) == zero);
    lemma_abs_point(0real);
    lemma_add_points(0real, 0real);
    lemma_mul_points(0real, d);
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.finite(0x3f800000)) by (compute);
    lemma_bound(arch, steps, 2, y, 0x3f800000, zero);
}

} // verus!
