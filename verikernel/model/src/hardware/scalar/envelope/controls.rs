//! Existence and all-output checks are separate. In particular a singleton
//! chosen at the nearest F32 to 1/3 loses another permitted result.
use super::*;

verus! {

spec fn half_range(a: int) -> RationalRange {
    let b = RationalRange {
        lo: SpecRat { num: 14142135, den: 10000000 },
        hi: SpecRat { num: 14142136, den: 10000000 },
    };
    if a == 0x3f000000 {
        b
    } else {
        b.inverse()
    }
}

proof fn halves(a: int, word: int)
    requires
        a == 0x3f000000 || a == 0xbf000000,
    ensures
        ex2_approx_ftz_f32(TargetArch::Sm120, 0x3f000000).allows(0x3fb504f3),
        ex2_approx_ftz_f32(TargetArch::Sm120, 0xbf000000).allows(0x3f3504f3),
        ex2_approx_ftz_f32(TargetArch::Sm120, a).allows(word) ==> (if a == 0x3f000000 {
            1414213real / 1000000real <= Storage::F32.decode(word) <= 1414215real / 1000000real
        } else {
            707106real / 1000000real <= Storage::F32.decode(word) <= 707108real / 1000000real
        }),
{
    ex2::lemma_halves();
    let x = flushed(0x3f000000);
    let n = flushed(0xbf000000);
    reveal(vstd::arithmetic::power::pow);
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    reveal(rat_le);
    reveal(rat_div);
    reveal(rat_mul);
    reveal(rat_add);
    reveal(rat_sub);
    assert({
        let x = flushed(0x3f000000);
        let n = flushed(0xbf000000);
        let b = half_range(0x3f000000);
        let c = half_range(0xbf000000);
        let y = ex2_bounds(TargetArch::Sm120, 0x3f000000, b);
        let w = ex2_bounds(TargetArch::Sm120, 0xbf000000, c);
        &&& rat_wf(x) && rat_wf(n) && rat_real(x) == 1real / 2real && rat_real(n) == -1real / 2real
        &&& rat_wf(b.lo) && rat_wf(b.hi) && rat_wf(c.lo) && rat_wf(c.hi)
        &&& rat_real(b.lo) == 14142135real / 10000000real && rat_real(b.hi) == 14142136real
            / 10000000real
        &&& rat_real(c.lo) == 10000000real / 14142136real && rat_real(c.hi) == 10000000real
            / 14142135real
        &&& 1414213real / 1000000real <= rat_real(y.lo) && rat_real(y.hi) <= 1414215real
            / 1000000real
        &&& 707106real / 1000000real <= rat_real(w.lo) && rat_real(w.hi) <= 707108real / 1000000real
    }) by (compute);
    ex2::halves_bracket(x, n);
    ex2::lemma_ideal(flushed(a));
    let z = ex2::ideal(flushed(a));
    limits::lemma_endpoints(z, rat_real(half_range(a).lo));
    limits::lemma_endpoints(z, rat_real(half_range(a).hi));
    if ex2_approx_ftz_f32(TargetArch::Sm120, a).allows(word) {
        lemma_ex2(TargetArch::Sm120, a, word, half_range(a));
    }
}

proof fn third(word: int)
    ensures
        rcp_approx_ftz_f32(TargetArch::Sm120, 0x40400000).allows(0x3eaaaaaa),
        rcp_approx_ftz_f32(TargetArch::Sm120, 0x40400000).allows(0x3eaaaaab),
        !rcp_approx_ftz_f32(TargetArch::Sm120, 0x40400000).allows(0x3eaaaaad),
        Storage::F32.decode(0x3eaaaaaa) < 1real / 3real < Storage::F32.decode(0x3eaaaaab),
        rcp_approx_ftz_f32(TargetArch::Sm120, 0x40400000).allows(word) ==> 333333real / 1000000real
            <= Storage::F32.decode(word) <= 333334real / 1000000real,
{
    sfu_enclosures();
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.decode(0x40400000) == 3real && Storage::F32.decode(0x3eaaaaaa) < 1real
        / 3real < Storage::F32.decode(0x3eaaaaab)) by (compute);
    let three = rat_from_int(3);
    let b = RationalRange { lo: three, hi: three };
    if rcp_approx_ftz_f32(TargetArch::Sm120, 0x40400000).allows(word) {
        assert(rat_real(rat_from_int(3)) == 3real) by (compute);
        lemma_rcp_range(TargetArch::Sm120, 0x40400000, word, b);
        reveal(dy_to_rat);
        reveal(dy_int_to_rat);
        reveal(rat_le);
        reveal(rat_div);
        reveal(rat_mul);
        reveal(rat_add);
        reveal(rat_sub);
        assert({
            let p = spec_hw_profile(TargetArch::Sm120);
            let b = RationalRange { lo: rat_from_int(3), hi: rat_from_int(3) };
            let out = b.inverse().widen(p.rcp_approx_rel, p.rcp_approx_abs);
            &&& 333333real / 1000000real <= rat_real(out.lo)
            &&& rat_real(out.hi) <= 333334real / 1000000real
        }) by (compute);
    }
}

// 2^-127 is exactly representable but subnormal. Zero and the least normal
// are both legal. Dropping the absolute allowance would exclude both.
proof fn underflow(word: int)
    ensures
        ex2_approx_ftz_f32(TargetArch::Sm120, 0xc2fe0000).allows(0),
        ex2_approx_ftz_f32(TargetArch::Sm120, 0xc2fe0000).allows(0x00800000),
        !ex2_approx_ftz_f32(TargetArch::Sm120, 0xc2fe0000).allows(0x00400000),
        ex2_approx_ftz_f32(TargetArch::Sm120, 0xc2fe0000).allows(word) ==> 0real
            <= Storage::F32.decode(word) <= 3real * two(-126),
        rcp_approx_ftz_f32(TargetArch::Sm120, 0x7f7fffff).allows(0),
        !rcp_approx_ftz_f32(TargetArch::Sm120, 0x7f7fffff).allows(0x00200000),
        rcp_approx_ftz_f32(TargetArch::Sm120, 0x7f7fffff).allows(word) ==> 0real
            <= Storage::F32.decode(word) <= 2real * two(-126),
        ex2_approx_ftz_f32(TargetArch::Sm120, 0x80000001).allows(word) ==> word == 0x3f800000,
{
    sfu_enclosures();
    reveal(vstd::arithmetic::power::pow);
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    reveal(rat_le);
    reveal(rat_abs);
    reveal(rat_mul);
    reveal(rat_add);
    reveal(rat_sub);
    assert({
        let t = Storage::F32;
        let x = flushed(0xc2fe0000);
        let p = spec_hw_profile(TargetArch::Sm120);
        let z = dy_int_to_rat(1, -127);
        let b = ex2_bounds(TargetArch::Sm120, 0xc2fe0000, RationalRange::dyadic(bin::ideal_bin(x)));
        &&& t.finite(0xc2fe0000) && t.sign_bit() == 0x80000000
        &&& x.num / (x.den as int) == -127 && x.num % (x.den as int) == 0
        &&& spec_hw_ex2_ftz_axiom(p, x, z, binary_value(t, 0))
        &&& spec_hw_ex2_ftz_axiom(p, x, z, binary_value(t, 0x00800000))
        &&& rat_real(b.lo) == 0real && rat_real(b.hi) <= 3real * two(-126)
    }) by (compute);
    vstd::set_lib::lemma_int_range(0x00800000, 0x7f800000);
    broadcast use ScalarResult::lemma_from_codes;

    if ex2_approx_ftz_f32(TargetArch::Sm120, 0xc2fe0000).allows(word) {
        lemma_ex2_bin(TargetArch::Sm120, 0xc2fe0000, word);
    }
    if rcp_approx_ftz_f32(TargetArch::Sm120, 0x7f7fffff).allows(word) {
        lemma_rcp_exact(TargetArch::Sm120, 0x7f7fffff, word);
        reveal(rat_div);
        assert({
            let p = spec_hw_profile(TargetArch::Sm120);
            let d = binary_value(Storage::F32, 0x7f7fffff);
            let b = RationalRange { lo: d, hi: d };
            let out = b.inverse().widen(p.rcp_approx_rel, p.rcp_approx_abs);
            &&& rat_real(out.lo) == 0real
            &&& rat_real(out.hi) <= 2real * two(-126)
        }) by (compute);
    }
    if ex2_approx_ftz_f32(TargetArch::Sm120, 0x80000001).allows(word) {
        lemma_ex2_bin(TargetArch::Sm120, 0x80000001, word);
    }
}

} // verus!
