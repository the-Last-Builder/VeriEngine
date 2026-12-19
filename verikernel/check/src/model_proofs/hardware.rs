//! Verified proof lemmas for `hardware` declarative specifications.
pub mod core {
    use verikernel_model::hardware::*;
    use verikernel_model::launch::TargetArch;
    use verimath_model::analysis::logarithm;
    use verimath_model::analysis::Cut;
    use verimath_model::number::*;
    use verimath_model::opspec::value;
    use verimath_model::opspec::Storage;
    use verimath_model::rounding::interval::completed;
    use vstd::prelude::*;

    verus! {

pub proof fn lemma_profile_log2_e(arch: TargetArch)
    ensures
        profile_log2_e(spec_hw_profile(arch)),
{
    verimath_check::model_proofs::analysis::logarithm::lemma_inverse_log_dyadics();
    verimath_check::model_proofs::rounding::completed::lemma_inverse_log_nearest();
    match arch {
        TargetArch::Sm90 | TargetArch::Sm90a => {},
        TargetArch::Sm120 | TargetArch::Sm120a => {},
    }
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    reveal(vstd::arithmetic::power::pow);
    assert(vstd::arithmetic::power2::pow2(95) == 39614081257132168796771975168) by (compute);
    assert(Storage::F32.decode(0x3fb8aa3b) == 12102203real / 8388608real) by (compute);
}

} // verus!
}

pub mod scalar {
    use verikernel_model::hardware::scalar::*;
    use verikernel_model::hardware::*;
    use verikernel_model::launch::TargetArch;
    use verimath_check::model_proofs::rounding::*;
    use verimath_model::analysis::logarithm;
    use verimath_model::analysis::Cut;
    use verimath_model::number::*;
    use verimath_model::opspec::value;
    use verimath_model::opspec::value::*;
    use verimath_model::opspec::Storage;
    use verimath_model::rounding::interval::completed;
    use verimath_model::rounding::*;
    use vstd::arithmetic::power2::*;
    use vstd::prelude::*;

    verus! {

// When enabled by `broadcast use`, the trigger rewrites a membership
// question back to the filter, including when that filter accepts nothing.
pub broadcast proof fn lemma_from_codes(codes: Set<int>, y: int)
    ensures
        #[trigger] ScalarResult::from_codes(codes).allows(y) == codes.contains(y),
{
}

/// Appending the fraction bits leaves both the exponent and the fractional
/// value unchanged, including when the exponent field is zero.
pub proof fn lemma_widen_value(half: int) -> (wide: int)
    requires
        Storage::Bf16.finite(half),
    ensures
        wide == half * 65536,
        Storage::F32.finite(wide),
        (wide >= Storage::F32.sign_bit()) == (half >= Storage::Bf16.sign_bit()),
        Storage::F32.decode(wide) == Storage::Bf16.decode(half),
{
    let wide = half * 65536;
    reveal(vstd::arithmetic::power::pow);
    assert({
        let b = Storage::Bf16;
        &&& b.sign_bit() == 32768 && pow2(b.bits()) == 65536
        &&& pow2(b.fraction_bits()) == 128 && pow2(Storage::F32.fraction_bits()) == 8388608
    }) by (compute);
    lemma_layout(wide);
    let m = half % 32768;
    assert(wide % 0x80000000 == m * 65536);
    assert((m * 65536) / 8388608 == m / 128);
    assert((m * 65536) % 8388608 == (m % 128) * 65536);
    assert(((m % 128) * 65536) as real / 8388608real == (m % 128) as real / 128real);
    let b = Storage::Bf16;
    let t = Storage::F32;
    let u = pow2(b.fraction_bits()) as int;
    let k = pow2(t.fraction_bits()) as int;
    let n = wide % t.sign_bit();
    assert((wide >= t.sign_bit()) == (half >= b.sign_bit()));
    assert(t.sign_bit() / (2 * k) == b.sign_bit() / (2 * u) == 128);
    assert(n / k == m / u);
    assert((n % k) as real / k as real == (m % u) as real / u as real);
    wide
}

/// Every target admits exactly this word, including the sign of zero.
pub proof fn lemma_widen(arch: TargetArch, half: int) -> (wide: int)
    requires
        Storage::Bf16.finite(half),
    ensures
        cvt_f32_bf16(arch, half).allows(wide),
        forall|other: int| #[trigger] cvt_f32_bf16(arch, half).allows(other) ==> other == wide,
        wide == half * 65536,
        Storage::F32.finite(wide),
        (wide >= Storage::F32.sign_bit()) == (half >= Storage::Bf16.sign_bit()),
        Storage::F32.decode(wide) == Storage::Bf16.decode(half),
{
    let wide = lemma_widen_value(half);
    // max(x, x) certifies membership of x itself in the target's finite range.
    crate::model_proofs::hardware_rounding::rounding::lemma_max_singleton(arch, wide, wide);
    wide
}

// This direction unpacks the filter for a given allowed y. It does not prove
// that such a y exists. `rounding::lemma_fma_singleton` supplies that step
// and uniqueness under the finite-input and castable-sum hypotheses.
pub proof fn lemma_fma_target_bound(arch: TargetArch, a: int, b: int, c: int, y: int)
    requires
        fma_rn_f32(arch, a, b, c).allows(y),
    ensures
        spec_hw_profile(arch).target_arch == arch,
        Storage::F32.finite(y),
        spec_hw_f32_round_axiom(
            binary_value(Storage::F32, y),
            rat_add(
                rat_mul(binary_value(Storage::F32, a), binary_value(Storage::F32, b)),
                binary_value(Storage::F32, c),
            ),
            spec_hw_profile(arch).f32_fma_rel,
            spec_hw_profile(arch).f32_subnormal_abs,
        ),
{
    match arch {
        TargetArch::Sm90 | TargetArch::Sm90a => {},
        TargetArch::Sm120 | TargetArch::Sm120a => {},
    }
}

} // verus!
}
