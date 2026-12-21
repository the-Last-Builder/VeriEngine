//! Finite F32 words and nearest-rounding bounds from a trial word or a magnitude.
use crate::model_proofs::hardware_rounding::rounding::*;
use crate::model_proofs::hardware_tensor::tensor::*;
use verikernel_model::hardware::scalar::rounding::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::hardware::tensor::*;
use verikernel_model::launch::TargetArch;
use verimath_check::model_proofs::opspec::value::*;
use verimath_check::model_proofs::rounding::*;
use verimath_check::numerics::exact;
use verimath_model::number::CoreDy;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use verimath_model::rounding::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

/// Decode the numerical value only. Keep `bits` separately for bitwise reasoning:
/// both signs of zero have the same dyadic value.
pub fn decode_f32(bits: u32) -> (res: Option<CoreDy>)
    ensures
        res is Some <==> Storage::F32.finite(bits as int),
        res is Some ==> res->Some_0 == mma_dy(Storage::F32, bits as int),
        res is Some ==> real_dy(res->Some_0) == Storage::F32.decode(bits as int),
{
    proof {
        reveal(vstd::arithmetic::power::pow);
        assert(Storage::F32.sign_bit() == 0x80000000 && pow2(32) == 0x100000000 && pow2(23)
            == 0x00800000) by (compute_only);
    }
    let mag = bits % 0x80000000;
    let exp = mag / 0x00800000;
    if exp == 255 {
        return None;
    }
    let fraction = mag % 0x00800000;
    let m = if exp == 0 {
        fraction
    } else {
        fraction + 0x00800000
    } as i128;
    let e = if exp == 0 {
        1
    } else {
        exp as i64
    } - 127 - 23;
    proof {
        lemma_mma_decode(Storage::F32, bits as int);
    }
    Some(
        CoreDy {
            m: if bits >= 0x80000000 {
                -m
            } else {
                m
            },
            e,
        },
    )
}

/// The gap from the largest finite magnitude to the overflow midpoint is 2^103.
pub fn admissible_radius(r: CoreDy) -> (ok: bool)
    ensures
        ok <==> 0real <= real_dy(r) < two(103),
{
    let limit = CoreDy { m: 1, e: 103 };
    proof {
        lemma_dy_scale(limit);
        lemma_dy_scale(r);
        lemma_two_shift(r.e as int, 0);
        assert(r.m >= 0 <==> real_dy(r) >= 0real) by (nonlinear_arith)
            requires
                real_dy(r) == r.m as real * two(r.e as int),
                two(r.e as int) > 0real,
        ;
    }
    r.m >= 0 && exact::cmp(r, limit) < 0
}

/// A finite trial close to the exact fused value establishes both progress and
/// a bound on every rounded outcome, even when the product and addend cancel.
pub proof fn lemma_fma_trial_radius(
    arch: TargetArch,
    a: int,
    b: int,
    c: int,
    trial: int,
    r: real,
) -> (word: int)
    requires
        Storage::F32.finite(a),
        Storage::F32.finite(b),
        Storage::F32.finite(c),
        Storage::F32.finite(trial),
        0real <= r < two(103),
        ({
            let t = Storage::F32;
            abs(t.decode(a) * t.decode(b) + t.decode(c) - t.decode(trial)) <= r
        }),
    ensures
        fma_rn_f32(arch, a, b, c).allows(word),
        ({
            let t = Storage::F32;
            let fused = t.decode(a) * t.decode(b) + t.decode(c);
            &&& t.castable(fused)
            &&& forall|y: int| #[trigger]
                fma_rn_f32(arch, a, b, c).allows(y) ==> t.finite(y) && abs(t.decode(y) - fused) <= r
        }),
{
    let t = Storage::F32;
    let fused = t.decode(a) * t.decode(b) + t.decode(c);
    lemma_f32_range(trial);
    reveal(vstd::arithmetic::power::pow);
    assert(two(104) == 2real * two(103)) by (compute);
    assert(abs(fused) <= abs(t.decode(trial)) + r);
    let word = lemma_fma_singleton(arch, a, b, c);
    lemma_fma_nearest(arch, a, b, c, word, trial);
    word
}

/// Certificate consumed by `lemma_fma_radius`. A nonzero bound must cover both
/// cases of `lemma_cell_error`: relative error and the fixed subnormal step.
pub closed spec fn valid_fma_radius(bound: real, r: real) -> bool {
    &&& 0real <= r < two(103)
    &&& bound <= 16777216real * r
    &&& bound == 0real || two(-149) <= r
}

/// Given an upper bound on the magnitude of the exact fused result, return
/// max(bound * 2^-24, 2^-149), except that exact zero needs no rounding budget.
pub fn fma_radius(bound: CoreDy) -> (out: Option<CoreDy>)
    ensures
        out is Some <==> 0real <= real_dy(bound) < two(127),
        out is Some ==> 0real <= real_dy(out->Some_0) < two(103),
        out is Some ==> valid_fma_radius(real_dy(bound), real_dy(out->Some_0)),
{
    proof {
        lemma_dy_scale(bound);
        lemma_scale(bound.e as int);
        assert((bound.m < 0 <==> real_dy(bound) < 0real) && (bound.m == 0 <==> real_dy(bound)
            == 0real)) by (nonlinear_arith)
            requires
                real_dy(bound) == bound.m as real * two(bound.e as int),
                two(bound.e as int) > 0real,
        ;
        reveal(vstd::arithmetic::power::pow);
        assert(0real < two(103) && two(127) == 16777216real * two(103)) by (compute);
    }
    if bound.m < 0 {
        return None;
    }
    if bound.m == 0 {
        return Some(bound);
    }
    let step = CoreDy { m: 1, e: -149 };
    proof {
        lemma_dy_scale(step);
        assert(real_dy(step) == two(-149)) by (nonlinear_arith)
            requires
                real_dy(step) == step.m as real * two(step.e as int),
                step.m == 1,
                step.e == -149,
        ;
        reveal(vstd::arithmetic::power::pow);
        assert(0real < two(-149) < two(103) && two(-125) == 16777216real * two(-149)) by (compute);
    }
    // Even the largest positive i128 significand has fewer than 2^127
    // units. Avoid subtracting 24 from an exponent near i64::MIN.
    if bound.e < -252 {
        proof {
            let n = (-125 - bound.e) as nat;
            lemma_two_shift(bound.e as int, n);
            lemma_pow2_strictly_increases(127, n);
            reveal(vstd::arithmetic::power::pow);
            assert(pow2(127) == i128::MAX as int + 1) by (compute);
            let m = bound.m as real;
            assert(real_dy(bound) <= two(-125)) by (nonlinear_arith)
                requires
                    m <= pow2(n) as real,
                    two(bound.e as int) > 0real,
                    real_dy(bound) == m * two(bound.e as int),
                    two(-125) == pow2(n) as real * two(bound.e as int),
            ;
        }
        return Some(step);
    }
    let relative = CoreDy { m: bound.m, e: bound.e - 24 };
    proof {
        lemma_dy_scale(relative);
        lemma_two_shift(relative.e as int, 24);
        lemma2_to64();
        assert(real_dy(bound) == 16777216real * real_dy(relative)) by (nonlinear_arith)
            requires
                real_dy(bound) == bound.m as real * two(bound.e as int),
                real_dy(relative) == bound.m as real * two(relative.e as int),
                two(bound.e as int) == 16777216real * two(relative.e as int),
        ;
    }
    if exact::cmp(relative, step) <= 0 {
        Some(step)
    } else if admissible_radius(relative) {
        Some(relative)
    } else {
        None
    }
}

/// The bound is on the fused real, not on either operand or on a separately
/// rounded product. The certificate also rules out overflow on this domain.
pub proof fn lemma_fma_radius(
    arch: TargetArch,
    a: int,
    b: int,
    c: int,
    bound: real,
    r: real,
) -> (word: int)
    requires
        Storage::F32.finite(a),
        Storage::F32.finite(b),
        Storage::F32.finite(c),
        valid_fma_radius(bound, r),
        ({
            let t = Storage::F32;
            abs(t.decode(a) * t.decode(b) + t.decode(c)) <= bound
        }),
    ensures
        fma_rn_f32(arch, a, b, c).allows(word),
        ({
            let t = Storage::F32;
            let fused = t.decode(a) * t.decode(b) + t.decode(c);
            &&& t.castable(fused)
            &&& forall|y: int| #[trigger]
                fma_rn_f32(arch, a, b, c).allows(y) ==> t.finite(y) && abs(t.decode(y) - fused) <= r
        }),
{
    let t = Storage::F32;
    if bound == 0real {
        reveal(vstd::arithmetic::power::pow);
        assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real) by (compute);
        return lemma_fma_trial_radius(arch, a, b, c, 0, r);
    }
    reveal(vstd::arithmetic::power::pow);
    assert(16777216real * two(103) < two(128) - two(103)) by (compute);
    let word = lemma_fma_singleton(arch, a, b, c);
    lemma_fma_exact(a, b, c);
    let neg_zero = ((a >= t.sign_bit()) != (b >= t.sign_bit())) && c >= t.sign_bit();
    lemma_cell_error(word, fma_exact(a, b, c), neg_zero);
    word
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_finite_boundaries_and_powers() {
        for (bits, m, e) in [
            (0, 0, 0),
            (1, 1, -149),
            (0x007fffff, 8_388_607, -149),
            (0x00800000, 1, -126),
            (0x3f000000, 1, -1),
            (0x3f800000, 1, 0),
            (0x40400000, 3, 0),
            (0x7f000000, 1, 127),
            (0x7f7fffff, 16_777_215, 104),
        ] {
            for (word, signed) in [(bits, m), (bits | 0x80000000, -m)] {
                let decoded = decode_f32(word).unwrap();
                assert_eq!(
                    exact::cmp(decoded, CoreDy { m: signed, e }),
                    0,
                    "{word:08x}"
                );
            }
        }
    }

    #[test]
    fn reject_infinities_and_nans() {
        for bits in [0x7f800000, 0x7f800001, 0x7fc00000, 0x7fffffff] {
            assert_eq!(decode_f32(bits), None);
            assert_eq!(decode_f32(bits | 0x80000000), None);
        }
    }

    #[test]
    fn fused_magnitude_covers_zero_subnormals_and_relative_error() {
        for (m, e, expected_m, expected_e) in [
            (0, i64::MAX, 0, 0),
            (1, i64::MIN, 1, -149),
            (i128::MAX, -253, 1, -149),
            (1, -150, 1, -149),
            (1, -149, 1, -149),
            (1, -126, 1, -149),
            (1, -125, 1, -149),
            (3, -126, 3, -150),
            (1, 0, 1, -24),
            (17, 0, 17, -24),
            (32, 0, 1, -19),
            (1, 100, 1, 76),
            (i128::MAX, 0, i128::MAX, -24),
        ] {
            let radius = fma_radius(CoreDy { m, e }).unwrap();
            assert_eq!(
                exact::cmp(
                    radius,
                    CoreDy {
                        m: expected_m,
                        e: expected_e
                    }
                ),
                0,
                "{m} * 2^{e}"
            );
        }
    }

    #[test]
    fn fused_magnitude_rejects_negative_bounds_and_excessive_radius() {
        for (m, e) in [(-1, i64::MIN), (1, 127), (1, i64::MAX)] {
            assert_eq!(fma_radius(CoreDy { m, e }), None);
        }
    }

    #[test]
    fn radius_includes_zero_excludes_overflow_gap() {
        assert!(!admissible_radius(CoreDy { m: -1, e: -149 }));
        assert!(admissible_radius(CoreDy { m: 0, e: 104 }));
        assert!(admissible_radius(CoreDy { m: 1, e: -149 }));
        assert!(admissible_radius(CoreDy {
            m: (1 << 103) - 1,
            e: 0
        }));
        assert!(!admissible_radius(CoreDy { m: 1, e: 103 }));
        assert!(!admissible_radius(CoreDy { m: 2, e: 102 }));
        assert!(!admissible_radius(CoreDy {
            m: (1 << 103) + 1,
            e: 0
        }));
    }
}
