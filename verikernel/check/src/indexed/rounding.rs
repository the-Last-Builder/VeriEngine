//! Finite round-to-nearest instructions. Use the actual rounding cell for
//! single precision and the target's conversion bound for BF16. The small
//! additive allowance also covers subnormal outputs.
use super::*;
use crate::model_proofs::hardware_rounding::{binary::*, rounding::*};
use verikernel_model::hardware::scalar::rounding::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::hardware::*;
use verimath_check::model_proofs::rounding::*;
use verimath_model::number::*;
use verimath_model::rounding::*;

verus! {

pub open spec fn value(w: int) -> real {
    Storage::F32.decode(w)
}

/// 2^-80 dominates both the F32 and BF16 absolute error terms.
pub open spec fn tiny() -> real {
    1real / 1208925819614629174706176real
}

pub open spec fn rounded(w: int, x: real) -> bool {
    &&& Storage::F32.finite(w)
    &&& abs(value(w) - x) <= abs(x) / 16777216real + tiny()
}

proof fn cell(w: int, x: SpecRat, nz: bool)
    requires
        Storage::F32.finite(w),
        rat_wf(x),
        Storage::F32.castable(rat_real(x)),
        rn_cell(Storage::F32, w, x, nz),
    ensures
        rounded(w, rat_real(x)),
        rat_real(x) <= 0real ==> value(w) <= 0real,
{
    domain::zero(Storage::F32);
    lemma_rn_cell_nearest(w, 0, x, nz);
    lemma_cell_error(w, x, nz);
    reveal(vstd::arithmetic::power::pow);
    assert(0real < two(-149) < tiny()) by (compute);
}

pub proof fn normal(w: int)
    requires
        Storage::F32.finite(w),
        value(w) >= 1real / 131072real,
    ensures
        0x00800000 <= w < 0x7f800000,
        ftz_outputs().contains(w),
        w % Storage::F32.sign_bit() >= 0x00800000,
        w < Storage::F32.sign_bit(),
{
    lemma_layout(w);
    lemma_significand(w);
    lemma_layout(0x00800000);
    if w < 0x00800000 {
        lemma_f32_magnitude_order(w, 0x00800000);
        reveal(vstd::arithmetic::power::pow);
        assert(0real < value(0x00800000) < 1real / 131072real) by (compute);
    }
    vstd::set_lib::lemma_int_range(0x00800000, 0x7f800000);
}

pub proof fn add(arch: TargetArch, x: int, y: int) -> (w: int)
    requires
        Storage::F32.finite(x),
        Storage::F32.finite(y),
        Storage::F32.castable(value(x) + value(y)),
    ensures
        add_rn_f32(arch, x, y).allows(w),
        forall|u: int| #[trigger] add_rn_f32(arch, x, y).allows(u) ==> u == w,
        rounded(w, value(x) + value(y)),
{
    let w = lemma_add_singleton(arch, x, y);
    let d = Storage::F32;
    let z = rat_add(binary_value(d, x), binary_value(d, y));
    cell(w, z, x >= d.sign_bit() && y >= d.sign_bit());
    w
}

pub proof fn product(arch: TargetArch, x: int, y: int) -> (w: int)
    requires
        Storage::F32.finite(x),
        Storage::F32.finite(y),
        Storage::F32.castable(value(x) * value(y)),
    ensures
        mul_rn_f32(arch, x, y).allows(w),
        forall|u: int| #[trigger] mul_rn_f32(arch, x, y).allows(u) ==> u == w,
        rounded(w, value(x) * value(y)),
        value(x) * value(y) <= 0real ==> value(w) <= 0real,
{
    let w = lemma_mul_singleton(arch, x, y);
    let d = Storage::F32;
    let z = rat_mul(binary_value(d, x), binary_value(d, y));
    cell(w, z, (x >= d.sign_bit()) != (y >= d.sign_bit()));
    w
}

pub proof fn fma(arch: TargetArch, x: int, y: int, z: int) -> (w: int)
    requires
        Storage::F32.finite(x),
        Storage::F32.finite(y),
        Storage::F32.finite(z),
        Storage::F32.castable(value(x) * value(y) + value(z)),
    ensures
        fma_rn_f32(arch, x, y, z).allows(w),
        forall|u: int| #[trigger] fma_rn_f32(arch, x, y, z).allows(u) ==> u == w,
        rounded(w, value(x) * value(y) + value(z)),
        value(x) * value(y) + value(z) <= 0real ==> value(w) <= 0real,
{
    let w = lemma_fma_singleton(arch, x, y, z);
    let sign = Storage::F32.sign_bit();
    lemma_fma_exact(x, y, z);
    cell(w, fma_exact(x, y, z), ((x >= sign) != (y >= sign)) && z >= sign);
    w
}

pub proof fn bf16(arch: TargetArch, x: int, w: int)
    requires
        packed::rounded(arch, x, w),
    ensures
        Storage::Bf16.finite(w),
        abs(Storage::Bf16.decode(w) - value(x)) <= abs(value(x)) / 256real + tiny(),
{
    let profile = spec_hw_profile(arch);
    let rel = dy_to_rat(profile.bf16_cast_rel);
    let sub = dy_to_rat(profile.bf16_cast_abs);
    let a = binary_value(Storage::F32, x);
    let b = binary_value(Storage::Bf16, w);
    match arch {
        TargetArch::Sm90 | TargetArch::Sm90a => {},
        TargetArch::Sm120 | TargetArch::Sm120a => {},
    }
    assert(rat_wf(rel) && rat_wf(sub) && rat_real(rel) == 1real / 256real && rat_real(sub) == two(
        -134,
    ) && two(-134) < tiny()) by {
        reveal(dy_to_rat);
        reveal(dy_int_to_rat);
        reveal(vstd::arithmetic::power::pow);
        assert(vstd::arithmetic::power2::pow2(8) == 256 && vstd::arithmetic::power2::pow2(134) > 0
            && two(-134) < tiny()) by (compute);
    }
    lemma_binary_value(Storage::F32, x);
    lemma_binary_value(Storage::Bf16, w);
    lemma_rat_sub(b, a);
    lemma_rat_abs(rat_sub(b, a));
    lemma_rat_abs(a);
    lemma_rat_mul(rel, rat_abs(a));
    lemma_rat_add(rat_mul(rel, rat_abs(a)), sub);
    let err = rat_abs(rat_sub(b, a));
    let bound = rat_add(rat_mul(rel, rat_abs(a)), sub);
    lemma_rat_compare(err, bound);
    assert(rat_real(err) <= rat_real(bound));
    assert(rat_real(err) == abs(Storage::Bf16.decode(w) - value(x)));
    assert(rat_real(bound) == rat_real(rel) * abs(value(x)) + rat_real(sub));
    assert(rat_real(rel) * abs(value(x)) == abs(value(x)) / 256real) by (nonlinear_arith)
        requires
            rat_real(rel) == 1real / 256real,
    ;
}

} // verus!
