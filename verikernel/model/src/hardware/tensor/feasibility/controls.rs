//! Concrete nonempty input guards and edge cases, independent of witness selection.
use super::*;

verus! {

// Only the first product can be nonzero. B is all +1; use negative zero for padding A.
spec fn sample(first: u16, c: u32) -> Bf16Dot {
    Bf16Dot {
        a: Seq::new(
            16,
            |i: int|
                if i == 0 {
                    first
                } else {
                    0x8000u16
                },
        ),
        b: Seq::new(16, |_: int| 0x3f80u16),
        c,
    }
}

spec fn alignment(dot: Bf16Dot, arch: TargetArch) -> real {
    rat_real(
        spec_bf16_subnormal_anchor_bound(
            spec_hw_profile(arch),
            bf16_range(dot.a, 16)->Some_0,
            bf16_range(dot.b, 16)->Some_0,
        ),
    )
}

// Cancel -1 with +1 from C. The allowed nonzero word is 2^-20: using
// the magnitude of the exact result instead would lose this allowance.
proof fn cancellation()
    ensures
        ({
            let dot = sample(0xbf80, 0x3f800000);
            &&& dot.has_headroom(TargetArch::Sm90)
            &&& dot.decoded(16).x == 0real && dot.decoded(16).mag == 2real
            &&& dot.permits(TargetArch::Sm90, 0)
            &&& dot.permits(TargetArch::Sm90, 0x35800000)
        }),
{
    reveal(vstd::arithmetic::power::pow);
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    reveal(rat_le);
    reveal(rat_lt);
    reveal(rat_add);
    reveal(rat_sub);
    reveal(rat_abs);
    reveal(rat_mul);
    assert({
        let dot = sample(0xbf80, 0x3f800000);
        &&& dot.has_headroom(TargetArch::Sm90)
        &&& dot.permits(TargetArch::Sm90, 0)
        &&& dot.permits(TargetArch::Sm90, 0x35800000)
    }) by (compute_only);
    assert({
        let r = sample(0xbf80, 0x3f800000).decoded(16);
        r.x == 0real && r.mag == 2real
    }) by (compute);
}

proof fn signed_zero()
    ensures
        ({
            let dot = sample(0, 0x80000000);
            &&& alignment(dot, TargetArch::Sm90a) == 0real
            &&& dot.permits(TargetArch::Sm90a, 0)
            &&& dot.permits(TargetArch::Sm90a, 0x80000000)
        }),
{
    let dot = sample(0, 0x80000000);
    lemma_signed_zero(dot, TargetArch::Sm90a);
    reveal(vstd::arithmetic::power::pow);
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    reveal(rat_le);
    reveal(rat_lt);
    reveal(rat_add);
    reveal(rat_sub);
    reveal(rat_abs);
    reveal(rat_mul);
    assert(alignment(sample(0, 0x80000000), TargetArch::Sm90a) == 0real) by (compute);
    assert(sample(0, 0x80000000).permits(TargetArch::Sm90a, 0)) by (compute_only);
}

// -2^-133 is representable in both formats. Unlike the zero vector, this
// subnormal vector needs the nonzero nominal alignment term.
proof fn negative_subnormal()
    ensures
        ({
            let dot = sample(0x8001, 0);
            &&& dot.decoded(16).x == -two(-133)
            &&& alignment(dot, TargetArch::Sm120) > two(-149)
            &&& dot.has_headroom(TargetArch::Sm120)
            &&& dot.permits(TargetArch::Sm120, 0x80010000)
        }),
{
    reveal(vstd::arithmetic::power::pow);
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    reveal(rat_le);
    reveal(rat_lt);
    reveal(rat_add);
    reveal(rat_sub);
    reveal(rat_abs);
    reveal(rat_mul);
    assert(rat_real(sample(0x8001, 0).sums(16).0) == -two(-133)) by (compute);
    assert(alignment(sample(0x8001, 0), TargetArch::Sm120) > two(-149)) by (compute);
    assert(sample(0x8001, 0).has_headroom(TargetArch::Sm120)) by (compute_only);
    let dot = sample(0x8001, 0);
    let d = lemma_dot_exists(dot, TargetArch::Sm120);
    lemma_dot_error(dot, TargetArch::Sm120, d);
    assert(sample(0x8001, 0).permits(TargetArch::Sm120, 0x80010000)) by (compute_only);
}

// All sixteen products are -1. The negative accumulator is -1024.
spec fn full_dot() -> Bf16Dot {
    Bf16Dot {
        a: Seq::new(16, |_: int| 0xbf80u16),
        b: Seq::new(16, |_: int| 0x3f80u16),
        c: 0xc4800000,
    }
}

proof fn large_accumulator()
    ensures
        full_dot().decoded(16).x == -1040real,
        full_dot().decoded(16).mag == 1040real,
        exists|d: u32| full_dot().permits(TargetArch::Sm120a, d),
{
    reveal(vstd::arithmetic::power::pow);
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    reveal(rat_le);
    reveal(rat_lt);
    reveal(rat_add);
    reveal(rat_abs);
    reveal(rat_mul);
    assert(full_dot().has_headroom(TargetArch::Sm120a)) by (compute_only);
    let d = lemma_dot_exists(full_dot(), TargetArch::Sm120a);
    lemma_dot_error(full_dot(), TargetArch::Sm120a, d);
    assert(rat_real(full_dot().sums(16).0) == -1040real && rat_real(full_dot().sums(16).1)
        == 1040real) by (compute);
}

// No output word works, regardless of the products or their cancellation.
proof fn maximal_c(dot: Bf16Dot, arch: TargetArch, d: u32)
    requires
        dot.c == 0x7f7fffff || dot.c == 0xff7fffff,
    ensures
        !dot.has_headroom(arch),
        !dot.permits(arch, d),
{
    if dot.has_headroom(arch) {
        let word = lemma_dot_exists(dot, arch);
        lemma_dot_error(dot, arch, word);
        profile_bounds(arch);
        reveal(vstd::arithmetic::power::pow);
        assert(Storage::F32.decode(0x7f7fffff) == two(128) - two(104) && Storage::F32.decode(
            0xff7fffff,
        ) == -(two(128) - two(104))) by (compute);
    }
}

} // verus!
