//! F32 to BF16 conversion preserves the source ideal, not its rounded realization.
use super::*;
use crate::profile::hw_profile;
use verikernel_model::hardware::scalar::packed as hw;
use verikernel_model::hardware::*;

verus! {

pub open spec fn bf16_models(v: Float, at: spec_fn(Cell) -> real, bits: u16, ideal: real) -> bool {
    let y = Storage::Bf16.decode(bits as int);
    &&& Storage::Bf16.finite(bits as int)
    &&& ideal == affine::eval(v.ideal, at)
    &&& abs(y) <= real_dy(v.bound)
    &&& real_dy(v.error) >= 0real
    &&& abs(y - ideal) <= real_dy(v.error)
}

pub open spec fn cast_correct(arch: TargetArch, v: Float, r: Float) -> bool {
    &&& r.ideal == v.ideal
    &&& forall|at: spec_fn(Cell) -> real, a: int, ideal: real| #[trigger]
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

/// The excluded midpoint to infinity is (512 - 1) * 2^119.
pub fn cast(arch: TargetArch, v: Float) -> (out: Option<Float>)
    ensures
        out is Some ==> cast_correct(arch, v, out->Some_0),
{
    let limit = CoreDy { m: 511, e: 119 };
    if v.bound.m < 0 || v.error.m < 0 || exact::cmp(v.bound, limit) >= 0 {
        return None;
    }
    let p = hw_profile(arch);
    let radius = add_up(mul_up(p.bf16_cast_rel, v.bound)?, p.bf16_cast_abs)?;
    let bound = add_up(v.bound, radius)?;
    let error = add_up(v.error, radius)?;
    let r = Float { ideal: v.ideal, bound, error };
    proof {
        assert(real_dy(limit) == two(128) - two(119)) by {
            lemma_dy_scale(limit);
            reveal(vstd::arithmetic::power::pow);
            assert(511real * two(119) == two(128) - two(119)) by (compute);
        }
        assert forall|at: spec_fn(Cell) -> real, a: int, ideal: real| #[trigger]
            models(v, at, a, Some(ideal)) implies {
            let result = cvt_rn_bf16_f32(arch, a);
            &&& hw::castable(a)
            &&& exists|b: int| result.allows(b)
            &&& forall|b: int| #[trigger]
                result.allows(b) ==> 0 <= b < 65536 && bf16_models(r, at, b as u16, ideal)
        } by {
            let result = cvt_rn_bf16_f32(arch, a);
            let pair = hw::lemma_packed_exists(arch, a, a);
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
                lemma_radius(arch, a, b, real_dy(v.bound));
            }
        }
    }
    Some(r)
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
    x: real,
    y: real,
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
        hw::lemma_packed_halves(arch, a, b, word);
        assert(cvt_rn_bf16_f32(arch, a).allows(word / 65536));
        assert(cvt_rn_bf16_f32(arch, b).allows(word % 65536));
    }
    hw::lemma_packed_exists(arch, a, b)
}

// The observed BF16 word need not equal its ideal. Using only the new
// rounding error here would lose the inherited deviation of the F32 source.
proof fn inherited_error_control() {
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    reveal(vstd::arithmetic::power::pow);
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
        let x = -two(-133);
        &&& models(v, at, 0x80008000, Some(x))
        &&& !bf16_models(v, at, 0x8000, x)
        &&& bf16_models(r, at, 0x8000, x)
        &&& !bf16_models(r, at, 0x8000, 0real)
        &&& !bf16_models(r, at, 0x8001, x)
    }) by (compute);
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
    fn small_signed_inputs_pay_the_absolute_allowance() {
        for arch in TARGETS {
            for bits in [0, 0x80000000, 1, 0x80000001] {
                let v = immediate(bits).unwrap();
                let r = cast(arch, v).unwrap();
                assert!(affine::equivalent(r.ideal, v.ideal));
                assert!(exact::cmp(r.error, CoreDy { m: 1, e: -134 }) >= 0);
                assert!(exact::cmp(r.error, CoreDy { m: 1, e: -133 }) < 0);
            }
            let negative = immediate(0xbf800000).unwrap();
            let r = cast(arch, negative).unwrap();
            assert!(affine::equivalent(r.ideal, negative.ideal));
            assert!(exact::cmp(r.error, CoreDy { m: 1, e: -8 }) > 0);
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
