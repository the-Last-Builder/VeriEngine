//! Concrete witnesses are not a restriction to nearest reciprocals.
use super::*;

verus! {

// For ±5 and the upper neighbor of 1/3 the multiply itself rounds.
// The scaled final error is strictly larger than the actual reciprocal loss.
spec fn example(n: int, q: int) -> bool {
    let t = Storage::F32;
    let h = TargetArch::Sm120;
    let d = 0x40400000int;
    let r = 0x3eaaaaabint;
    let x = t.decode(n);
    let y = t.decode(q);
    &&& t.finite(n) && abs(x) == 5real && t.decode(d) == 3real
    &&& abs(x) + reciprocal_charge(h, n, d) < t.decode(d) * (two(128) - two(103))
    &&& radius(h, n, d) < 2real / 1000000real
    &&& rn_cell(t, q, rat_mul(binary_value(t, n), binary_value(t, r)), x < 0real)
    &&& 0real < abs(x * t.decode(r) * 3real - x) < abs(y * 3real - x)
}

proof fn signed_thirds(n: int, q: int)
    requires
        (n == 0x40a00000 && q == 0x3fd55556) || (n == 0xc0a00000 && q == 0xbfd55556),
    ensures
        ({
            let h = TargetArch::Sm120;
            let t = Storage::F32;
            let x = t.decode(n);
            &&& rcp_approx_ftz_f32(h, 0x40400000).allows(0x3eaaaaaa)
            &&& rcp_approx_ftz_f32(h, 0x40400000).allows(0x3eaaaaab)
            &&& mul_rn_f32(h, n, 0x3eaaaaab).allows(q)
            &&& 0real < abs(x * t.decode(0x3eaaaaab) * 3real - x) < abs(t.decode(q) * 3real - x)
            &&& forall|s: int, w: int|
                rcp_approx_ftz_f32(h, 0x40400000).allows(s) && #[trigger] mul_rn_f32(
                    h,
                    n,
                    s,
                ).allows(w) ==> abs(t.decode(w) * 3real - x) < 2real / 1000000real
        }),
{
    sfu_enclosures();
    reveal(vstd::arithmetic::power::pow);
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    reveal(rat_mul);
    reveal(rat_sub);
    reveal(rat_abs);
    reveal(rat_le);
    reveal(rat_lt);
    assert(example(0x40a00000, 0x3fd55556) && example(0xc0a00000, 0xbfd55556)) by (compute);
    let h = TargetArch::Sm120;
    let t = Storage::F32;
    let r = 0x3eaaaaabint;
    let d = 0x40400000int;
    lemma_nonempty(h, n, d);
    let w = choose|w: int| mul_rn_f32(h, n, r).allows(w);
    lemma_layout(n);
    lemma_significand(n);
    lemma_layout(r);
    lemma_binary_value(t, n);
    lemma_binary_value(t, r);
    lemma_rat_mul(binary_value(t, n), binary_value(t, r));
    lemma_rn_cell_unique(
        w,
        q,
        rat_mul(binary_value(t, n), binary_value(t, r)),
        t.decode(n) < 0real,
    );
    assert forall|s: int, w: int|
        rcp_approx_ftz_f32(h, d).allows(s) && #[trigger] mul_rn_f32(h, n, s).allows(w) implies abs(
        t.decode(w) * 3real - t.decode(n),
    ) < 2real / 1000000real by {
        lemma_radius(h, n, d, s, w);
    }
}

// Removing the reciprocal absolute term (including its cross term) would
// miss the allowed zero result for 1 / max_finite.
proof fn flushed_output()
    ensures
        ({
            let h = TargetArch::Sm120;
            let p = spec_hw_profile(h);
            let d = 0x7f7fffffint;
            let m = Storage::F32.decode(d);
            let rel = real_dy(p.rcp_approx_rel);
            let without_ftz = rel + real_dy(p.f32_mul_rel) * (1real + rel) + m * real_dy(
                p.f32_subnormal_abs,
            );
            &&& rcp_approx_ftz_f32(h, d).allows(0)
            &&& !rcp_approx_ftz_f32(h, d).allows(0x00200000)
            &&& mul_rn_f32(h, 0x3f800000, 0).allows(0)
            &&& without_ftz < 1real <= radius(h, 0x3f800000, d)
        }),
{
    sfu_enclosures();
    reveal(vstd::arithmetic::power::pow);
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    assert({
        let t = Storage::F32;
        let p = spec_hw_profile(TargetArch::Sm120);
        let rel = real_dy(p.rcp_approx_rel);
        &&& t.finite(0x3f800000) && t.decode(0x3f800000) == 1real
        &&& t.castable(0real) && t.sign_bit() == 0x80000000
        &&& rel + real_dy(p.f32_mul_rel) * (1real + rel) + t.decode(0x7f7fffff) * real_dy(
            p.f32_subnormal_abs,
        ) < 1real
    }) by (compute);
    lemma_zero(false);
    rounding::binary::lemma_mul_singleton(TargetArch::Sm120, 0x3f800000, 0);
    lemma_radius(TargetArch::Sm120, 0x3f800000, 0x7f7fffff, 0, 0);
}

// Positive mass alone is insufficient. Even a normal mass and a legal
// reciprocal need not leave a castable product.
proof fn domain_loss()
    ensures
        Storage::F32.decode(1) > 0real,
        rcp_approx_ftz_f32(TargetArch::Sm120, 1) is Exceptional,
        rcp_approx_ftz_f32(TargetArch::Sm120, 0x3f000000).allows(0x40000000),
        mul_rn_f32(TargetArch::Sm120, 0x7f7fffff, 0x40000000) is Exceptional,
{
    sfu_enclosures();
    reveal(vstd::arithmetic::power::pow);
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    reveal(rat_div);
    reveal(rat_mul);
    reveal(rat_add);
    reveal(rat_sub);
    reveal(rat_abs);
    reveal(rat_lt);
    reveal(rat_le);
    assert({
        let t = Storage::F32;
        let p = spec_hw_profile(TargetArch::Sm120);
        &&& t.finite(1) && t.sign_bit() == 0x80000000
        &&& t.finite(0x3f000000) && t.finite(0x40000000) && t.finite(0x7f7fffff)
        &&& spec_hw_rcp_ftz_axiom(p, binary_value(t, 0x3f000000), binary_value(t, 0x40000000))
        &&& !t.castable(rat_real(rat_mul(binary_value(t, 0x7f7fffff), binary_value(t, 0x40000000))))
    }) by (compute);
    lemma_zero(false);
    lemma_f32_magnitude_order(0, 1);
    lemma_significand(1);
    vstd::set_lib::lemma_int_range(0x00800000, 0x7f800000);
    broadcast use ScalarResult::lemma_from_codes;

}

} // verus!
