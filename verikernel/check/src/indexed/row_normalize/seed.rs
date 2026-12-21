//! Translate the target's relative and absolute error envelope into a
//! bound on the squared residual of the approximation.
use super::root::*;
use super::witness::*;
use super::*;
use verikernel_model::hardware::rsqrt::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::hardware::*;
use verimath_check::model_proofs::analysis::limits::*;
use verimath_check::model_proofs::rounding::*;
use verimath_model::number::*;
use verimath_model::rounding::*;

verus! {

pub open spec fn seed(x: real, y: real) -> bool {
    &&& safe(x)
    &&& 1real / 8real <= y <= 513real
    &&& abs(x * (y * y) - 1real) <= 1real / 1048576real
}

proof fn residual(x: real, y: real, a: real)
    requires
        safe(x),
        1real / 8real <= y <= 513real,
        0real <= a <= tiny(),
        1real <= x * (((y + a) / (1real - 1real / 4194304real)) * ((y + a) / (1real - 1real
            / 4194304real))),
        x * (((y - a) / (1real + 1real / 4194304real)) * ((y - a) / (1real + 1real / 4194304real)))
            <= 1real,
    ensures
        seed(x, y),
{
    let k = 1real - 1real / 4194304real;
    let m = 1real + 1real / 4194304real;
    assert(k * k <= x * (y + a) * (y + a)) by (nonlinear_arith)
        requires
            1real <= x * (((y + a) / k) * ((y + a) / k)),
            k == 1real - 1real / 4194304real,
    ;
    assert(x * (y - a) * (y - a) <= m * m) by (nonlinear_arith)
        requires
            x * (((y - a) / m) * ((y - a) / m)) <= 1real,
            m == 1real + 1real / 4194304real,
    ;
    assert(1real - 1real / 1048576real <= x * (y * y) <= 1real + 1real / 1048576real)
        by (nonlinear_arith)
        requires
            0real <= x <= 6real,
            0real <= y <= 513real,
            0real <= a <= 1real / 1208925819614629174706176real,
            k == 1real - 1real / 4194304real,
            m == 1real + 1real / 4194304real,
            k * k <= x * (y + a) * (y + a),
            x * (y - a) * (y - a) <= m * m,
    ;
}

proof fn enclose(arch: TargetArch, x: real, w: int)
    requires
        safe(x),
        Storage::F32.finite(w),
        enclosure(spec_hw_profile(arch), inverse(x), binary_value(Storage::F32, w)),
    ensures
        seed(x, value(w)),
{
    hide(inverse);
    hide(Storage::decode);
    profile(arch);
    identity(x);
    let y = value(w);
    let z = inverse(x);
    let a = real_dy(spec_hw_profile(arch).rsqrt_approx_abs);
    let r = 1real / 4194304real;
    lemma_binary_value(Storage::F32, w);
    scale(z, 1real - r, y + a);
    scale(z, 1real + r, y - a);
    let hi = (y + a) / (1real - r);
    let lo = (y - a) / (1real + r);
    assert(z.le(Cut::point(hi)) && Cut::point(lo).le(z));
    compare(x, 1real / 4real);
    compare(x, 512real);
    assert(Cut::point(1real / 4real).le(Cut::point(hi)));
    assert(Cut::point(lo).le(Cut::point(512real)));
    lemma_point_order(1real / 4real, hi);
    lemma_point_order(lo, 512real);
    assert(1real / 8real <= y <= 513real && lo > 0real) by (nonlinear_arith)
        requires
            1real / 4real <= hi,
            lo <= 512real,
            0real <= a <= 1real / 1208925819614629174706176real,
            hi == (y + a) / (1real - r),
            lo == (y - a) / (1real + r),
            r == 1real / 4194304real,
    ;
    compare(x, hi);
    compare(x, lo);
    residual(x, y, a);
}

pub proof fn available(arch: TargetArch, x: int)
    requires
        Storage::F32.finite(x),
        safe(value(x)),
    ensures
        exists|w: int| rsqrt_approx_ftz_f32(arch, x).allows(w),
{
    broadcast use crate::model_proofs::hardware::scalar::lemma_from_codes;

    normal(x);
    lemma_binary_value(Storage::F32, x);
    let w = witness(arch, value(x));
    assert(rsqrt_approx_ftz_f32(arch, x).allows(w));
}

pub proof fn resolved(arch: TargetArch, x: int, w: int)
    requires
        Storage::F32.finite(x),
        safe(value(x)),
        rsqrt_approx_ftz_f32(arch, x).allows(w),
    ensures
        Storage::F32.finite(w),
        seed(value(x), value(w)),
{
    broadcast use crate::model_proofs::hardware::scalar::lemma_from_codes;

    normal(x);
    lemma_binary_value(Storage::F32, x);
    assert(ftz_outputs().contains(w));
    vstd::set_lib::lemma_int_range(0x00800000, 0x7f800000);
    lemma_layout(w);
    enclose(arch, value(x), w);
}

/// A normal input can produce a legal seed that misses the tighter
/// F32 residual bound. This witness works for every supported profile.
pub proof fn unrefined(arch: TargetArch)
    ensures
        rsqrt_approx_ftz_f32(arch, 0x3f800000).allows(0x3f800002),
        !super::newton::refined(value(0x3f800000), value(0x3f800002)),
{
    broadcast use crate::model_proofs::hardware::scalar::lemma_from_codes;

    let x = 0x3f800000int;
    let w = 0x3f800002int;
    let e = 1real / 4194304real;
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.finite(0x3f800000) && value(0x3f800000) == 1real) by (compute);
    assert(Storage::F32.finite(0x3f800002) && value(0x3f800002) == 1real + 1real / 4194304real)
        by (compute);
    profile(arch);
    normal(x);
    normal(w);
    lemma_binary_value(Storage::F32, x);
    lemma_binary_value(Storage::F32, w);
    lemma_rat_compare(rat_zero(), binary_value(Storage::F32, w));
    identity(1real);
    let a = real_dy(spec_hw_profile(arch).rsqrt_approx_abs);
    let lo = (1real + e - a) / (1real + e);
    let hi = (1real + e + a) / (1real - e);
    assert(0real < lo <= 1real <= hi);
    compare(1real, lo);
    compare(1real, hi);
    assert(lo * lo <= 1real <= hi * hi) by (nonlinear_arith)
        requires
            0real < lo <= 1real <= hi,
    ;
    scale(inverse(1real), 1real - e, 1real + e + a);
    scale(inverse(1real), 1real + e, 1real + e - a);
    assert(enclosure(spec_hw_profile(arch), inverse(1real), binary_value(Storage::F32, w)));
    assert((1real + e) * (1real + e) - 1real > 1real / 3145728real);
}

} // verus!
