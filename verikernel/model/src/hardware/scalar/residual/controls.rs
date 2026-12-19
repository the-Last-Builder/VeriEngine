//! Concrete accepted words for both profiles, including both halves of a
//! packed conversion. The denominator always uses the pre-conversion word.
use super::*;

verus! {

// Lift concrete cell checks through the actual target filters. Exclude
// alternative result words as well as proving that the pair is inhabited.
pub(super) proof fn pair(
    arch: TargetArch,
    p: int,
    d: int,
    w: int,
    v: int,
    wide: int,
    np: int,
    nd: int,
)
    requires
        ({
            let t = Storage::F32;
            let s = t.sign_bit();
            let add = rat_add(binary_value(t, d), binary_value(t, w));
            let fma = rounding::fma_exact(wide, v, p);
            &&& t.finite(p) && t.finite(d) && t.finite(w) && t.finite(v) && t.finite(wide)
            &&& t.castable(rat_real(add)) && t.castable(rat_real(fma))
            &&& rn_cell(t, nd, add, d >= s && w >= s)
            &&& rn_cell(t, np, fma, ((wide >= s) != (v >= s)) && p >= s)
        }),
    ensures
        add_rn_f32(arch, d, w).allows(nd),
        fma_rn_f32(arch, wide, v, p).allows(np),
        forall|other: int| #[trigger] add_rn_f32(arch, d, w).allows(other) ==> other == nd,
        forall|other: int| #[trigger] fma_rn_f32(arch, wide, v, p).allows(other) ==> other == np,
{
    let t = Storage::F32;
    let s = t.sign_bit();
    lemma_binary_value(t, d);
    lemma_binary_value(t, w);
    lemma_rat_add(binary_value(t, d), binary_value(t, w));
    rounding::lemma_fma_exact(wide, v, p);
    let a = rounding::binary::lemma_add_singleton(arch, d, w);
    let b = rounding::lemma_fma_singleton(arch, wide, v, p);
    lemma_rn_cell_unique(a, nd, rat_add(binary_value(t, d), binary_value(t, w)), d >= s && w >= s);
    lemma_rn_cell_unique(
        b,
        np,
        rounding::fma_exact(wide, v, p),
        ((wide >= s) != (v >= s)) && p >= s,
    );
}

// High half: w = 257/256 becomes 1. With v = y = 2 and both accumulators
// initially zero the entire residual is cast error, not a change in mass.
proof fn midpoint()
    ensures
        ({
            let arch = TargetArch::Sm90a;
            let t = Storage::F32;
            let w = 0x3f808000int;
            let two = 0x40000000int;
            &&& cvt_rn_bf16x2_f32(arch, w, 0x80000000).allows(w)
            &&& cvt_f32_bf16(arch, w / 65536).allows(0x3f800000)
            &&& fma_rn_f32(arch, 0x3f800000, two, 0).allows(two)
            &&& add_rn_f32(arch, 0, w).allows(w)
            &&& !add_rn_f32(arch, 0, w).allows(0x3f800000)
            &&& decoded(t.decode(two), t.decode(w)).residual(Cut::point(2real)) == Cut::point(
                -1real / 128real,
            )
        }),
{
    let arch = TargetArch::Sm90a;
    let w = 0x3f808000int;
    let two = 0x40000000int;
    signed_zero_and_conversion();
    lemma_unpack(arch, w, 0x80000000, w);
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
        let add = rat_add(binary_value(t, 0), binary_value(t, 0x3f808000));
        let fma = rounding::fma_exact(0x3f800000, 0x40000000, 0);
        &&& t.sign_bit() == 0x80000000 && t.finite(0) && t.finite(0x3f808000)
        &&& t.finite(0x40000000) && t.finite(0x3f800000) && Storage::Bf16.finite(0x3f80)
        &&& spec_hw_f32_finite(spec_hw_profile(TargetArch::Sm90a), binary_value(t, 0x3f800000))
        &&& t.castable(rat_real(add)) && t.castable(rat_real(fma))
        &&& rn_cell(t, 0x3f808000, add, false) && rn_cell(t, 0x40000000, fma, false)
        &&& t.decode(0) == 0real && t.decode(0x3f808000) == 257real / 256real
        &&& t.decode(0x40000000) == 2real && t.decode(0x3f800000) == 1real
    }) by (compute);
    pair(arch, 0, 0, w, two, 0x3f800000, two, w);
    lemma_point(2real);
    lemma_step(arch, Cut::point(2real), 0, 0, w, two, Some(0x3f80), 0x3f800000, two, w);
    lemma_mul_points(2real, 257real / 256real);
    lemma_add_points(257real / 128real, 0real);
    lemma_add_points(2real, -257real / 128real);
}

// Normalize the pair above against an independently specified candidate
// q. Its nonzero q*d-p consumes the remainder of the tolerance.
proof fn normalize_midpoint()
    ensures
        Cut::point(Storage::F32.decode(0x3fff0000)).sub(Cut::point(2real)).abs().le(
            Cut::point(1real / 128real),
        ),
{
    midpoint();
    let d = 257real / 256real;
    let q = 255real / 128real;
    let tol = 1real / 128real;
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.decode(0x3fff0000) == 255real / 128real && Storage::F32.decode(0x3f808000)
        == 257real / 256real && Storage::F32.decode(0x40000000) == 2real) by (compute);
    lemma_point(2real);
    lemma_point(tol);
    lemma_abs_point(-tol);
    lemma_add_points(tol, abs(q * d - 2real));
    lemma_mul_points(tol, d);
    lemma_point_order(tol + abs(q * d - 2real), tol * d);
    lemma_decoded_bound(Cut::point(2real), 2real, d, q, Cut::point(tol));
}

// Low half: the exact conversion and both arithmetic operations retain -0.
proof fn negative_zero()
    ensures
        ({
            let arch = TargetArch::Sm90a;
            let z = 0x80000000int;
            &&& cvt_rn_bf16_f32(arch, z).allows(0x8000)
            &&& cvt_f32_bf16(arch, 0x8000).allows(z) && !cvt_f32_bf16(arch, 0x8000).allows(0)
            &&& add_rn_f32(arch, z, z).allows(z) && !add_rn_f32(arch, z, z).allows(0)
            &&& fma_rn_f32(arch, z, 0x40000000, z).allows(z)
            &&& !fma_rn_f32(arch, z, 0x40000000, z).allows(0)
            &&& Storage::F32.decode(z) == Storage::Bf16.decode(0x8000) == 0real
        }),
{
    let arch = TargetArch::Sm90a;
    let z = 0x80000000int;
    signed_zero_and_conversion();
    lemma_unpack(arch, 0x3f808000, z, 0x3f808000);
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
        let add = rat_add(binary_value(t, 0x80000000), binary_value(t, 0x80000000));
        let fma = rounding::fma_exact(0x80000000, 0x40000000, 0x80000000);
        &&& t.sign_bit() == 0x80000000 && t.finite(0x80000000) && t.finite(0x40000000)
        &&& Storage::Bf16.finite(0x8000) && t.decode(0x80000000) == 0real
        &&& spec_hw_f32_finite(spec_hw_profile(TargetArch::Sm90a), binary_value(t, 0x80000000))
        &&& t.castable(rat_real(add)) && t.castable(rat_real(fma))
        &&& rn_cell(t, 0x80000000, add, true) && rn_cell(t, 0x80000000, fma, true)
    }) by (compute);
    pair(arch, z, z, z, 0x40000000, z, z, z);
    lemma_point(2real);
    lemma_step(arch, Cut::point(2real), z, z, z, 0x40000000, Some(0x8000), z, z, z);
}

proof fn invalid()
    ensures
        !cvt_rn_bf16_f32(TargetArch::Sm90a, 0x7f7fffff).allows(0x7f7f),
        !cvt_rn_bf16_f32(TargetArch::Sm90a, 0x7f800000).allows(0x7f80),
        !cvt_f32_bf16(TargetArch::Sm120a, 0x7f80).allows(0x7f800000),
{
    signed_zero_and_conversion();
    reveal(vstd::arithmetic::power::pow);
    assert(!Storage::Bf16.finite(0x7f80)) by (compute);
}

// Exact BF16 weight 2^-24. Both F32 operations round 1 + 2^-24
// back to 1. Their two real errors are nonzero but cancel at y=1.
proof fn f32_tie()
    ensures
        ({
            let arch = TargetArch::Sm120a;
            let t = Storage::F32;
            let one = 0x3f800000int;
            let w = 0x33800000int;
            &&& cvt_rn_bf16_f32(arch, w).allows(0x3380)
            &&& cvt_f32_bf16(arch, 0x3380).allows(w)
            &&& add_rn_f32(arch, one, w).allows(one) && !add_rn_f32(arch, one, w).allows(one + 1)
            &&& fma_rn_f32(arch, w, one, one).allows(one)
            &&& !fma_rn_f32(arch, w, one, one).allows(one + 1)
            &&& t.decode(one) - (t.decode(one) + t.decode(w)) == -two(-24) < 0real
            &&& t.decode(one) - (t.decode(w) * t.decode(one) + t.decode(one)) == -two(-24)
            &&& decoded(1real, 1real).residual(Cut::point(1real)) == Cut::point(0real)
        }),
{
    let arch = TargetArch::Sm120a;
    let one = 0x3f800000int;
    let w = 0x33800000int;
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
        let h = spec_hw_profile(TargetArch::Sm120a);
        let x = binary_value(t, 0x33800000);
        let add = rat_add(binary_value(t, 0x3f800000), x);
        let fma = rounding::fma_exact(0x33800000, 0x3f800000, 0x3f800000);
        &&& t.sign_bit() == 0x80000000 && t.finite(0x33800000) && t.finite(0x3f800000)
        &&& t.decode(0x3f800000) == 1real && t.decode(0x33800000) == two(-24) > 0real
        &&& b.castable(rat_real(x)) && rn_cell(b, 0x3380, x, false)
        &&& spec_hw_bf16_cast_axiom(h, x, binary_value(b, 0x3380)) && spec_hw_f32_finite(h, x)
        &&& t.castable(rat_real(add)) && t.castable(rat_real(fma))
        &&& rn_cell(t, 0x3f800000, add, false) && rn_cell(t, 0x3f800000, fma, false)
    }) by (compute);
    vstd::set_lib::lemma_int_range(0, 65536);
    broadcast use ScalarResult::lemma_from_codes;

    pair(arch, one, one, w, one, w, one, one);
    lemma_point(1real);
    lemma_step(arch, Cut::point(1real), one, one, w, one, Some(0x3380), w, one, one);
    lemma_mul_points(1real, 1real);
    lemma_add_points(1real, -1real);
}

// The smallest positive F32 disappears in BF16 but survives in mass.
// A purely relative cast bound would exclude this accepted result.
proof fn subnormal()
    ensures
        ({
            let arch = TargetArch::Sm120a;
            let t = Storage::F32;
            let h = spec_hw_profile(arch);
            let loss = t.decode(1) - t.decode(0);
            &&& cvt_rn_bf16_f32(arch, 1).allows(0)
            &&& cvt_f32_bf16(arch, 0).allows(0)
            &&& add_rn_f32(arch, 0, 1).allows(1) && !add_rn_f32(arch, 0, 1).allows(0)
            &&& fma_rn_f32(arch, 0, 0x3f800000, 0).allows(0)
            &&& real_dy(h.bf16_cast_rel) * t.decode(1) < loss <= real_dy(h.bf16_cast_abs)
        }),
{
    let arch = TargetArch::Sm120a;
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
        let h = spec_hw_profile(TargetArch::Sm120a);
        let x = binary_value(t, 1);
        let add = rat_add(binary_value(t, 0), x);
        let fma = rounding::fma_exact(0, 0x3f800000, 0);
        &&& t.sign_bit() == 0x80000000 && t.finite(0) && t.finite(1) && t.finite(0x3f800000)
        &&& t.decode(0) == 0real && t.decode(1) > 0real
        &&& b.castable(rat_real(x)) && rn_cell(b, 0, x, false)
        &&& spec_hw_bf16_cast_axiom(h, x, binary_value(b, 0))
        &&& spec_hw_f32_finite(h, binary_value(t, 0))
        &&& t.castable(rat_real(add)) && t.castable(rat_real(fma))
        &&& rn_cell(t, 1, add, false) && rn_cell(t, 0, fma, false)
        &&& real_dy(h.bf16_cast_rel) * t.decode(1) < t.decode(1) <= real_dy(h.bf16_cast_abs)
    }) by (compute);
    vstd::set_lib::lemma_int_range(0, 65536);
    broadcast use ScalarResult::lemma_from_codes;

    pair(arch, 0, 0, 1, 0x3f800000, 0, 0, 1);
    lemma_point(1real);
    lemma_step(arch, Cut::point(1real), 0, 0, 1, 0x3f800000, Some(0), 0, 0, 1);
}

} // verus!
