//! Finite F32 words and a nearest-rounding bound from any finite trial word.
use verikernel_model::hardware::scalar::rounding::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::hardware::tensor::*;
use verikernel_model::launch::TargetArch;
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
