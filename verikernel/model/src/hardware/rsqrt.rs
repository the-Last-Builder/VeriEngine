//! `rsqrt.approx.ftz.f32` on finite operands. The exact reciprocal square root
//! of a positive F32 is generally irrational, so the comparison goes through the
//! completed reals like the ex2 enclosure, not through a rational denominator.
use super::scalar::*;
use super::*;
use verimath_model::opspec::value::*;
use verimath_model::rounding::*;

verus! {

/// Exact `1 / sqrt(x)` of a positive operand. A nonpositive cut has no value here.
pub open spec fn ideal(x: Cut) -> Cut {
    x.sqrt().reciprocal()
}

/// Split `|y - z| <= rel * z + abs` into two closed inequalities on the
/// completed reals. The output must also be a nonnegative rational word.
pub open spec fn enclosure(p: HwNumericProfile, z: Cut, y: SpecRat) -> bool {
    let r = real_dy(p.rsqrt_approx_rel);
    let a = real_dy(p.rsqrt_approx_abs);
    &&& z.wf()
    &&& rat_wf(y)
    &&& rat_le(rat_zero(), y)
    &&& z.mul(Cut::point(1real - r)).le(Cut::point(rat_real(y) + a))
    &&& Cut::point(rat_real(y) - a).le(z.mul(Cut::point(1real + r)))
}

/// Either signed zero or a flushed subnormal yields a signed infinity and a
/// negative normal yields NaN: both are definite nonfinite results. Test
/// magnitude before sign, as for the reciprocal. Every allowed word is +0 or
/// a positive normal inside the target's enclosure of the exact root.
pub open spec fn rsqrt_approx_ftz_f32(arch: TargetArch, a: int) -> ScalarResult {
    let t = Storage::F32;
    if !t.finite(a) {
        ScalarResult::Unsupported
    } else if a % t.sign_bit() < 0x00800000 || a >= t.sign_bit() {
        ScalarResult::Exceptional
    } else {
        let z = ideal(Cut::point(rat_real(binary_value(t, a))));
        ScalarResult::from_codes(
            ftz_outputs().filter(|y: int| enclosure(spec_hw_profile(arch), z, binary_value(t, y))),
        )
    }
}

} // verus!
