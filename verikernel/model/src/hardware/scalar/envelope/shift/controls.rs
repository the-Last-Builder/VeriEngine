//! Concrete scores use the target log2(e) word and a -16 sentinel.
use super::*;

verus! {

spec fn row(arch: TargetArch, scores: Seq<int>, active: Seq<bool>) -> Shift {
    Shift {
        arch,
        scores,
        active,
        sentinel: 0xc1800000,
        scale: spec_hw_profile(arch).log2_e_f32_bits as int,
    }
}

proof fn operands(arch: TargetArch)
    ensures
        ({
            let t = Storage::F32;
            let scale = spec_hw_profile(arch).log2_e_f32_bits as int;
            &&& t.finite(0xc1800000) && t.decode(0xc1800000) == -16real
            &&& t.finite(0x7f7fffff) && t.decode(0x7f7fffff) > 16real
            &&& t.finite(scale) && t.decode(scale) == 12102203real / 8388608real
            &&& t.castable(32real) && t.castable(64real * t.decode(scale))
            &&& t.finite(0) && t.decode(0) == 0real
            &&& t.finite(0x80000000) && t.decode(0x80000000) == 0real
        }),
{
    match arch {
        TargetArch::Sm90 | TargetArch::Sm90a => {},
        TargetArch::Sm120 | TargetArch::Sm120a => {},
    }
    reveal(vstd::arithmetic::power::pow);
    assert({
        let t = Storage::F32;
        &&& t.finite(0xc1800000) && t.decode(0xc1800000) == -16real
        &&& t.finite(0x7f7fffff) && t.decode(0x7f7fffff) > 16real
        &&& t.finite(0x3fb8aa3b) && t.decode(0x3fb8aa3b) == 12102203real / 8388608real
        &&& t.castable(32real) && t.castable(64real * t.decode(0x3fb8aa3b))
    }) by (compute);
    lemma_zero(false);
    lemma_zero(true);
    lemma_layout(0);
}

// A masked finite score exceeds even the supplied upper bound. The initial
// max ties the only active word, but the witness must point to key 1.
proof fn masked_tie(arch: TargetArch) {
    hide(max_f32);
    hide(ex2_approx_ftz_f32);
    operands(arch);
    let s = row(arch, seq![0x7f7fffffint, 0xc1800000int], seq![false, true]);
    assert(s.active[1]);
    assert(s.ready(32real));
    let k = s.lemma_shift(32real);
    s.lemma_prefix(2);
    assert(k == 1 && s.maximum() == 0xc1800000);
    assert(s.shifted(0));
    assert(s.source(0) != s.scores[0]);
    assert(s.argument(0) == 0 && s.argument(1) == 0);
    assert(ex2_approx_ftz_f32(arch, s.argument(1)).allows(0x3f800000));
}

// +0 wins max.f32. Subtracting it from -0 yields -0; RN multiplication
// by log2(e) retains that sign. Both Ex2 results are exactly +1.
proof fn signed_tie(arch: TargetArch) {
    hide(max_f32);
    hide(ex2_approx_ftz_f32);
    operands(arch);
    let s = row(arch, seq![0x80000000int, 0int, 0x7f7fffffint], seq![true, true, false]);
    assert(s.active[0]);
    assert(s.ready(32real));
    s.lemma_shift(32real);
    s.lemma_prefix(1);
    s.lemma_prefix(2);
    s.lemma_prefix(3);
    rounding::lemma_max_singleton(arch, 0x80000000, 0);
    assert(s.prefix(1) == 0x80000000);
    assert(s.prefix(2) == 0);
    assert(s.present(2, s.prefix(2)) == 0 && s.present(2, s.prefix(2)) != s.sentinel);
    assert(s.maximum() == 0);
    assert(s.shifted(0) && s.shifted(1) && s.shifted(2));
    lemma_layout(0);
    assert(s.argument(0) == 0x80000000 && s.argument(1) == 0);
    assert(s.source(2) == 0 && s.argument(2) == 0);
    assert forall|i: int| 0 <= i < 2 implies ex2_approx_ftz_f32(
        arch,
        #[trigger] s.argument(i),
    ).allows(0x3f800000) by {
        assert(s.shifted(i));
    }
}

proof fn inactive_only(arch: TargetArch) {
    hide(max_f32);
    operands(arch);
    let s = row(arch, seq![0x7f7fffffint], seq![false]);
    s.lemma_prefix(1);
    assert(s.maximum() == s.sentinel);
    assert(!s.ready(32real));
    assert(!(exists|i: int|
        0 <= i < s.scores.len() && #[trigger] s.active[i] && flushed(s.argument(i)).num == 0));
}

// Raising the sentinel to zero leaves a perfectly defined max and both RN
// operations, but the sole active argument is now a negative normal.
proof fn excessive_sentinel(arch: TargetArch) {
    hide(max_f32);
    hide(sub_rn_f32);
    hide(mul_rn_f32);
    operands(arch);
    let s = Shift { sentinel: 0, ..row(arch, seq![0xc1800000int], seq![true]) };
    s.lemma_prefix(1);
    assert(s.maximum() == 0);
    assert(!s.ready(32real));
    let t = Storage::F32;
    let d = rounding::binary::lemma_sub_singleton(arch, s.source(0), s.maximum());
    singleton(sub_rn_f32(arch, s.source(0), s.maximum()), d);
    assert(abs(t.decode(d) - (-16real)) <= abs(t.decode(0xc1800000) - (-16real)));
    assert(t.decode(s.delta(0)) == -16real);
    let product = t.decode(d) * t.decode(s.scale);
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.finite(0xc1b8aa3b) && Storage::F32.decode(0xc1b8aa3b) == -16real * (
    12102203real / 8388608real)) by (compute);
    let a = rounding::binary::lemma_mul_singleton(arch, d, s.scale);
    singleton(mul_rn_f32(arch, d, s.scale), a);
    assert(abs(t.decode(a) - product) <= abs(t.decode(0xc1b8aa3b) - product));
    assert(t.decode(a) == product);
    lemma_layout(a);
    lemma_significand(a);
    if a < 0xc1b8aa3b {
        lemma_f32_magnitude_order(a, 0xc1b8aa3b);
    } else if a > 0xc1b8aa3b {
        lemma_f32_magnitude_order(0xc1b8aa3b, a);
    }
    assert(s.argument(0) == 0xc1b8aa3b);
    lemma_binary_value(t, a);
    lemma_rat_abs(binary_value(t, a));
    assert(flushed(s.argument(0)).num < 0);
}

} // verus!
