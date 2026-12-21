//! Account for the rounded denominator, the approximate reciprocal and
//! the rounded product. Work in numerator units until the final division.
use super::super::rounding::*;
use super::*;
use crate::model_proofs::hardware_envelope::normalization;
use verikernel_model::hardware::scalar::envelope::normalization::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::hardware::*;
use verimath_model::number::*;

verus! {

pub open spec fn operands(w: int, d: int) -> bool {
    &&& Storage::F32.finite(w)
    &&& 0real <= value(w) <= 129real / 128real
    &&& rounded(d, value(w) + 1real)
}

pub open spec fn product(w: int, d: int, r: int) -> bool {
    let y = value(w);
    let p = y * value(r);
    &&& Storage::F32.finite(r)
    &&& Storage::F32.castable(p)
    &&& -1real <= p <= 1real
    &&& abs(p * value(d) - y) <= 1real / 524288real
}

pub open spec fn accurate(y: real, q: real) -> bool {
    &&& 0real <= y <= 129real / 128real
    &&& -1real / 100real <= q <= 3real / 5real
    &&& abs(q * (1real + y) - y) <= 1real / 65536real
}

pub proof fn exists(arch: TargetArch, w: int, d: int)
    requires
        operands(w, d),
    ensures
        exists|r: int| rcp_approx_ftz_f32(arch, d).allows(r),
{
    normal(d);
    normalization::reciprocal_witness(arch, d);
}

proof fn profile(arch: TargetArch)
    ensures
        ({
            let p = spec_hw_profile(arch);
            &&& 0real <= real_dy(p.rcp_approx_rel) <= 1real / 2097152real
            &&& 0real <= real_dy(p.rcp_approx_abs) <= 1real / 16777216real
        }),
{
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    reveal(vstd::arithmetic::power::pow);
    assert({
        let p = spec_hw_profile(TargetArch::Sm90a);
        &&& 0real <= real_dy(p.rcp_approx_rel) <= 1real / 2097152real
        &&& 0real <= real_dy(p.rcp_approx_abs) <= 1real / 16777216real
    }) by (compute);
    match arch {
        TargetArch::Sm90 | TargetArch::Sm90a => {},
        TargetArch::Sm120 | TargetArch::Sm120a => {},
    }
}

pub proof fn bound(arch: TargetArch, w: int, d: int, r: int)
    requires
        operands(w, d),
        rcp_approx_ftz_f32(arch, d).allows(r),
    ensures
        product(w, d, r),
{
    hide(Storage::decode);
    normalization::product(arch, w, d, r);
    profile(arch);
    let p = spec_hw_profile(arch);
    let y = value(w);
    let z = value(d);
    let t = y * value(r);
    let a = real_dy(p.rcp_approx_rel);
    let b = real_dy(p.rcp_approx_abs);
    assert(0real <= y * (a + z * b) <= 1real / 524288real) by (nonlinear_arith)
        requires
            0real <= y <= 129real / 128real,
            0real <= z <= 3real,
            0real <= a <= 1real / 2097152real,
            0real <= b <= 1real / 16777216real,
    ;
    assert(reciprocal_charge(arch, w, d) == y * (a + z * b));
    assert(abs(t * z - y) <= 1real / 524288real);
    assert(-1real <= t <= 1real) by (nonlinear_arith)
        requires
            0real <= y <= 129real / 128real,
            z >= y + 99real / 100real,
            -1real / 524288real <= t * z - y <= 1real / 524288real,
    ;
    budget::small(t);
}

pub proof fn result(w: int, d: int, r: int, u: int)
    requires
        operands(w, d),
        product(w, d, r),
        rounded(u, value(w) * value(r)),
    ensures
        accurate(value(w), value(u)),
{
    hide(value);
    let y = value(w);
    let z = value(d);
    let p = y * value(r);
    let q = value(u);
    assert(-1real / 65536real <= q * (1real + y) - y <= 1real / 65536real) by (nonlinear_arith)
        requires
            0real <= y <= 129real / 128real,
            -1real <= p <= 1real,
            -1real / 524288real <= p * z - y <= 1real / 524288real,
            -1real / 1048576real <= z - (y + 1real) <= 1real / 1048576real,
            -1real / 1048576real <= q - p <= 1real / 1048576real,
    ;
    assert(-1real / 100real <= q <= 3real / 5real) by (nonlinear_arith)
        requires
            0real <= y <= 129real / 128real,
            -1real / 65536real <= q * (1real + y) - y <= 1real / 65536real,
    ;
}

} // verus!
