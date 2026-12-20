//! F32 to BF16 conversion preserves the source ideal, not its rounded realization.
use super::*;
use crate::model_proofs::hardware_tensor::tensor::*;
use crate::profile::hw_profile;
use verikernel_model::hardware::scalar::packed as hw;
use verikernel_model::hardware::tensor::*;
use verikernel_model::hardware::*;
use verimath_model::analysis::Cut;
use vstd::arithmetic::power2::*;

verus! {

pub open spec fn bf16_models(v: Float, at: spec_fn(Cell) -> real, bits: u16, ideal: Cut) -> bool {
    stored(v, at, Storage::Bf16, bits as int, Some(ideal))
}

pub open spec fn cast_correct(arch: TargetArch, v: Float, r: Float) -> bool {
    &&& r.ideal == v.ideal
    &&& forall|at: spec_fn(Cell) -> real, a: int, ideal: Cut| #[trigger]
        models(v, at, a, Some(ideal)) ==> {
            let result = cvt_rn_bf16_f32(arch, a);
            &&& hw::castable(a)
            &&& exists|b: int| result.allows(b)
            &&& forall|b: int| #[trigger]
                result.allows(b) ==> 0 <= b < 65536 && bf16_models(r, at, b as u16, ideal)
        }
}

proof fn lemma_radius(arch: TargetArch, a: int, b: int, bound: real)
    requires
        hw::rounded(arch, a, b),
        abs(Storage::F32.decode(a)) <= bound,
    ensures
        ({
            let p = spec_hw_profile(arch);
            abs(Storage::Bf16.decode(b) - Storage::F32.decode(a)) <= real_dy(p.bf16_cast_rel)
                * bound + real_dy(p.bf16_cast_abs)
        }),
{
    let p = spec_hw_profile(arch);
    let x = binary_value(Storage::F32, a);
    let y = binary_value(Storage::Bf16, b);
    let rel = dy_to_rat(p.bf16_cast_rel);
    let sub = dy_to_rat(p.bf16_cast_abs);
    lemma_binary_value(Storage::F32, a);
    lemma_binary_value(Storage::Bf16, b);
    lemma_dy_to_rat_wf(p.bf16_cast_rel);
    lemma_dy_to_rat_wf(p.bf16_cast_abs);
    lemma_rat_sub(y, x);
    lemma_rat_abs(rat_sub(y, x));
    lemma_rat_abs(x);
    lemma_rat_mul(rel, rat_abs(x));
    lemma_rat_add(rat_mul(rel, rat_abs(x)), sub);
    lemma_rat_compare(rat_abs(rat_sub(y, x)), rat_add(rat_mul(rel, rat_abs(x)), sub));
    let d = p.bf16_cast_rel;
    match arch {
        TargetArch::Sm90 | TargetArch::Sm90a => {},
        TargetArch::Sm120 | TargetArch::Sm120a => {},
    }
    lemma_dy_scale(d);
    lemma_scale(d.e as int);
    assert(rat_real(rel) * abs(rat_real(x)) <= rat_real(rel) * bound) by (nonlinear_arith)
        requires
            d.m as real >= 0real,
            two(d.e as int) > 0real,
            rat_real(rel) == d.m as real * two(d.e as int),
            abs(rat_real(x)) <= bound,
    ;
}

// A capped dyadic proposes an eight-bit significand. The exact comparison
// below, not the direction of rounding, decides whether to use its bits.
fn exact_encoding(d: CoreDy) -> (out: Option<u16>)
    ensures
        out is Some ==> Storage::Bf16.finite(out->Some_0 as int) && Storage::Bf16.decode(
            out->Some_0 as int,
        ) == real_dy(d),
{
    let v = dy_cap_up(d, 8)?;
    proof {
        reveal(vstd::arithmetic::power::pow);
        assert(pow2(8) == 256) by (compute_only);
    }
    let mut m = if v.m < 0 {
        -v.m
    } else {
        v.m
    };
    let mut e = if m == 0 {
        -133i64
    } else {
        v.e
    };
    // Subnormals use the same unit as the smallest normal binade.
    while m < 128 && e > -133
        invariant
            0 <= m <= 255,
        decreases e as int + 133,
    {
        m *= 2;
        e -= 1;
    }
    if !(-133..=120).contains(&e) {
        return None;
    }
    let candidate = CoreDy {
        m: if v.m < 0 {
            -m
        } else {
            m
        },
        e,
    };
    if exact::cmp(d, candidate) != 0 {
        return None;
    }
    let mag = (e + 133) as u16 * 128 + m as u16;
    let bits = if v.m < 0 {
        32768 + mag
    } else {
        mag
    };
    proof {
        let t = Storage::Bf16;
        reveal(vstd::arithmetic::power::pow);
        assert(Storage::Bf16.sign_bit() == 32768 && pow2(7) == 128 && pow2(16) == 65536)
            by (compute_only);
        assert(bits % 32768 == mag);
        if m < 128 {
            assert(e == -133 && mag / 128 == 0);
        } else {
            assert(mag / 128 == e + 134 && mag % 128 == m - 128);
        }
        assert(t.finite(bits as int));
        assert(mma_dy(t, bits as int) == candidate);
        lemma_mma_decode(t, bits as int);
    }
    Some(bits)
}

/// The excluded midpoint to infinity is (512 - 1) * 2^119.
pub fn cast(arch: TargetArch, v: Float) -> (out: Option<Float>)
    ensures
        out is Some ==> cast_correct(arch, v, out->Some_0),
{
    let limit = CoreDy { m: 511, e: 119 };
    if v.bound.m < 0 || v.error.m < 0 || exact::cmp(v.bound, limit) >= 0 {
        return None;
    }
    let witness = if v.ideal.variable.is_none() && v.error.m == 0 {
        exact_encoding(v.ideal.bias)
    } else {
        None
    };
    let r = if witness.is_some() {
        v
    } else {
        let p = hw_profile(arch);
        let radius = add_up(mul_up(p.bf16_cast_rel, v.bound)?, p.bf16_cast_abs)?;
        let bound = add_up(v.bound, radius)?;
        let error = add_up(v.error, radius)?;
        Float { ideal: v.ideal, bound, error }
    };
    proof {
        assert(real_dy(limit) == two(128) - two(119)) by {
            lemma_dy_scale(limit);
            reveal(vstd::arithmetic::power::pow);
            assert(511real * two(119) == two(128) - two(119)) by (compute);
        }
        assert forall|at: spec_fn(Cell) -> real, a: int, ideal: Cut| #[trigger]
            models(v, at, a, Some(ideal)) implies {
            let result = cvt_rn_bf16_f32(arch, a);
            &&& hw::castable(a)
            &&& exists|b: int| result.allows(b)
            &&& forall|b: int| #[trigger]
                result.allows(b) ==> 0 <= b < 65536 && bf16_models(r, at, b as u16, ideal)
        } by {
            let result = cvt_rn_bf16_f32(arch, a);
            let pair = crate::model_proofs::hardware_packed::lemma_packed_exists(arch, a, a);
            assert(result.allows(pair % 65536));
            lemma_binary_value(Storage::F32, a);
            vstd::set_lib::lemma_int_range(0, 65536);
            assert forall|b: int| #[trigger] result.allows(b) implies 0 <= b < 65536 && bf16_models(
                r,
                at,
                b as u16,
                ideal,
            ) by {
                assert(hw::rounded(arch, a, b));
                if let Some(code) = witness {
                    super::lemma_zero(v.error);
                    assert(Storage::F32.decode(a) == real_dy(v.ideal.bias));
                    crate::model_proofs::hardware_packed::lemma_exact(arch, a, b, code as int);
                } else {
                    lemma_radius(arch, a, b, real_dy(v.bound));
                }
            }
        }
    }
    Some(r)
}

/// Ideal-independent BF16 narrowing certificate parameterized only by physical bound and error.
pub fn cast_bounds(arch: TargetArch, bound: CoreDy, error: CoreDy) -> (out: Option<
    (CoreDy, CoreDy),
>)
    ensures
        out is Some ==> forall|ideal: Affine| #[trigger]
            cast_correct(
                arch,
                Float { ideal, bound, error },
                Float { ideal, bound: out->Some_0.0, error: out->Some_0.1 },
            ),
{
    let limit = CoreDy { m: 511, e: 119 };
    if bound.m < 0 || error.m < 0 || exact::cmp(bound, limit) >= 0 {
        return None;
    }
    let p = hw_profile(arch);
    let radius = add_up(mul_up(p.bf16_cast_rel, bound)?, p.bf16_cast_abs)?;
    let out_bound = add_up(bound, radius)?;
    let out_error = add_up(error, radius)?;
    proof {
        assert(real_dy(limit) == two(128) - two(119)) by {
            lemma_dy_scale(limit);
            reveal(vstd::arithmetic::power::pow);
            assert(511real * two(119) == two(128) - two(119)) by (compute);
        }
        assert forall|ideal: Affine| #[trigger]
            cast_correct(
                arch,
                Float { ideal, bound, error },
                Float { ideal, bound: out_bound, error: out_error },
            ) by {
            let v = Float { ideal, bound, error };
            let r = Float { ideal, bound: out_bound, error: out_error };
            assert forall|at: spec_fn(Cell) -> real, a: int, exact_cut: Cut| #[trigger]
                models(v, at, a, Some(exact_cut)) implies {
                let result = cvt_rn_bf16_f32(arch, a);
                &&& hw::castable(a)
                &&& exists|b: int| result.allows(b)
                &&& forall|b: int| #[trigger]
                    result.allows(b) ==> 0 <= b < 65536 && bf16_models(r, at, b as u16, exact_cut)
            } by {
                let result = cvt_rn_bf16_f32(arch, a);
                let pair = crate::model_proofs::hardware_packed::lemma_packed_exists(arch, a, a);
                assert(result.allows(pair % 65536));
                lemma_binary_value(Storage::F32, a);
                vstd::set_lib::lemma_int_range(0, 65536);
                assert forall|b: int| #[trigger] result.allows(b) implies 0 <= b < 65536
                    && bf16_models(r, at, b as u16, exact_cut) by {
                    assert(hw::rounded(arch, a, b));
                    lemma_radius(arch, a, b, real_dy(v.bound));
                }
            }
        }
    }
    Some((out_bound, out_error))
}

/// The PTX first source supplies the high half. Both ideals use the same input cells.
pub proof fn lemma_packed(
    arch: TargetArch,
    hi: Float,
    lo: Float,
    high: Float,
    low: Float,
    at: spec_fn(Cell) -> real,
    a: int,
    b: int,
    x: Cut,
    y: Cut,
) -> (witness: int)
    requires
        cast_correct(arch, hi, high),
        cast_correct(arch, lo, low),
        models(hi, at, a, Some(x)),
        models(lo, at, b, Some(y)),
    ensures
        cvt_rn_bf16x2_f32(arch, a, b).allows(witness),
        forall|word: int| #[trigger]
            cvt_rn_bf16x2_f32(arch, a, b).allows(word) ==> {
                &&& 0 <= word < 0x100000000
                &&& bf16_models(high, at, (word / 65536) as u16, x)
                &&& bf16_models(low, at, (word % 65536) as u16, y)
            },
{
    assert forall|word: int| #[trigger] cvt_rn_bf16x2_f32(arch, a, b).allows(word) implies {
        &&& 0 <= word < 0x100000000
        &&& bf16_models(high, at, (word / 65536) as u16, x)
        &&& bf16_models(low, at, (word % 65536) as u16, y)
    } by {
        crate::model_proofs::hardware_packed::lemma_packed_halves(arch, a, b, word);
        assert(cvt_rn_bf16_f32(arch, a).allows(word / 65536));
        assert(cvt_rn_bf16_f32(arch, b).allows(word % 65536));
    }
    crate::model_proofs::hardware_packed::lemma_packed_exists(arch, a, b)
}

// The observed BF16 word need not equal its ideal. Using only the new
// rounding error here would lose the inherited deviation of the F32 source.
proof fn inherited_error_control() {
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    reveal(vstd::arithmetic::power::pow);
    verimath_check::model_proofs::analysis::limits::lemma_point_order(-two(-133), 0real);
    assert({
        &&& -two(-133) < 0real && 2real * two(-134) == two(-133)
        &&& real_dy(CoreDy { m: -1i128, e: -133i64 }) == -two(-133)
        &&& real_dy(CoreDy { m: 1, e: -133i64 }) == two(-133)
        &&& real_dy(CoreDy { m: 1, e: -134i64 }) == two(-134)
        &&& Storage::F32.finite(0x80008000) && Storage::F32.decode(0x80008000) == -two(-134)
        &&& Storage::Bf16.finite(0x8000) && Storage::Bf16.decode(0x8000) == 0real
        &&& Storage::Bf16.decode(0x8001) == -two(-133)
    }) by (compute);
    assert({
        let at = |_: Cell| 0real;
        let one = CoreDy { m: 1, e: 0 };
        let tiny = CoreDy { m: 1, e: -134i64 };
        let ideal = Affine {
            variable: None,
            run: affine::Run { last: 0, stride: 1, pair: None },
            scale: one,
            bias: CoreDy { m: -1i128, e: -133i64 },
        };
        let v = Float { ideal, bound: tiny, error: tiny };
        let r = Float { ideal, bound: tiny, error: CoreDy { m: 1, e: -133i64 } };
        let x = Cut::point(-two(-133));
        &&& models(v, at, 0x80008000, Some(x))
        &&& !bf16_models(v, at, 0x8000, x)
        &&& bf16_models(r, at, 0x8000, x)
        &&& !bf16_models(r, at, 0x8000, Cut::point(0real))
        &&& !bf16_models(r, at, 0x8001, x)
    });
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    const TARGETS: [TargetArch; 4] = [
        TargetArch::Sm90,
        TargetArch::Sm90a,
        TargetArch::Sm120,
        TargetArch::Sm120a,
    ];

    #[test]
    fn bounded_inputs_and_strided_sums_keep_the_source_error() {
        let range = Some(CoreValueRange {
            lo: CoreDy { m: -1, e: 0 },
            hi: CoreDy { m: 1, e: 0 },
        });
        let x = |index| input(Cell { buffer: 2, index }, range);
        let sum = fma(x(1), immediate(0x3f800000).unwrap(), x(4)).unwrap();
        let noisy = Float {
            error: CoreDy { m: 1, e: -4 },
            ..x(1)
        };
        for arch in TARGETS {
            let r = cast(arch, noisy).unwrap();
            assert!(affine::equivalent(r.ideal, x(1).ideal));
            assert!(exact::cmp(r.error, CoreDy { m: 17, e: -8 }) > 0);
            assert!(exact::cmp(r.error, CoreDy { m: 18, e: -8 }) < 0);
            assert!(exact::cmp(r.bound, CoreDy { m: 257, e: -8 }) > 0);
            let packed = cast(arch, sum).unwrap();
            assert!(affine::equivalent(packed.ideal, sum.ideal));
            assert_eq!((packed.ideal.run.stride, packed.ideal.run.last), (3, 1));
            assert!(exact::cmp(packed.error, CoreDy { m: 1, e: -7 }) > 0);
        }
    }

    #[test]
    fn exact_binary_values_do_not_pay_a_conversion_radius() {
        for arch in TARGETS {
            for sign in [0, 0x80000000] {
                // Both zeros, least/largest BF16 subnormals, the normal
                // boundary, nontrivial mantissas and the last finite value.
                for high in [0, 1, 0x7f, 0x80, 0x3f80, 0x402b, 0x7f7f] {
                    let v = immediate(sign | (high << 16)).unwrap();
                    let r = cast(arch, v).unwrap();
                    assert_eq!(r.error.m, 0);
                    assert_eq!(exact::cmp(r.bound, v.bound), 0);
                    assert!(affine::equivalent(r.ideal, v.ideal));
                }
                for bits in [1, 0x8000, 0x3f80_0001, 0x3f80_8000] {
                    let v = immediate(sign | bits).unwrap();
                    let r = cast(arch, v).unwrap();
                    assert!(affine::equivalent(r.ideal, v.ideal));
                    assert!(exact::cmp(r.error, CoreDy { m: 1, e: -134 }) >= 0);
                    if bits < 0x10000 {
                        assert!(exact::cmp(r.error, CoreDy { m: 1, e: -133 }) < 0);
                    }
                }
            }
            let noisy = Float {
                error: CoreDy { m: 1, e: -9 },
                ..immediate(0x3f80_0000).unwrap()
            };
            let r = cast(arch, noisy).unwrap();
            assert!(exact::cmp(r.error, noisy.error) > 0);
        }
    }

    #[test]
    fn overflow_midpoint_is_excluded_in_both_directions() {
        let unknown = input(
            Cell {
                buffer: 0,
                index: 0,
            },
            None,
        );
        for arch in TARGETS {
            assert!(cast(arch, unknown).is_none());
            for sign in [0, 0x80000000] {
                let below = cast(arch, immediate(sign | 0x7f7f7fff).unwrap()).unwrap();
                assert!(exact::cmp(below.bound, CoreDy { m: 255, e: 120 }) >= 0);
                assert!(cast(arch, immediate(sign | 0x7f7f8000).unwrap()).is_none());
                assert!(cast(arch, immediate(sign | 0x7f7fffff).unwrap()).is_none());
            }
        }
    }
}
