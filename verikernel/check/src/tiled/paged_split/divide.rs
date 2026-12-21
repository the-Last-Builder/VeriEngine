//! Normalize bounded weighted sums by RCP with FTZ and one rounded multiply.
//! The denominator is normal even for the least allowed input mass.
use super::distance::*;
use super::estimate::*;
use super::number::*;
use super::ratio::*;
use crate::model_proofs::hardware_envelope::normalization::*;
use verikernel_model::hardware::scalar::envelope::normalization::*;
use verikernel_model::hardware::*;
use verimath_check::model_proofs::opspec::value::*;
use verimath_check::model_proofs::rounding::*;
use verimath_model::number::*;
use vstd::prelude::*;

verus! {

proof fn normal(w: int)
    requires
        Storage::F32.finite(w),
        val(w) >= 1real / 2real,
    ensures
        0x00800000 <= w <= 0x7f7fffff,
{
    lemma_layout(w);
    lemma_significand(w);
    if w < 0x00800000 {
        reveal(vstd::arithmetic::power::pow);
        assert(Storage::F32.finite(0x00800000) && 0real < Storage::F32.decode(0x00800000) < 1real
            / 2real) by (compute);
        lemma_f32_magnitude_order(w, 0x00800000);
    }
}

proof fn precision(arch: TargetArch)
    ensures
        ({
            let h = spec_hw_profile(arch);
            &&& 0real <= real_dy(h.rcp_approx_rel) <= 1real / 4194304real
            &&& 0real <= real_dy(h.rcp_approx_abs) <= 1real / 1000000000000real
            &&& real_dy(h.f32_mul_rel) == 1real / 16777216real
            &&& 0real <= real_dy(h.f32_subnormal_abs) <= 1real / 1000000000000real
        }),
{
    match arch {
        TargetArch::Sm90 | TargetArch::Sm90a => {},
        TargetArch::Sm120 | TargetArch::Sm120a => {},
    }
    let h = spec_hw_profile(arch);
    lemma_dy_scale(h.rcp_approx_rel);
    lemma_dy_scale(h.rcp_approx_abs);
    lemma_dy_scale(h.f32_mul_rel);
    lemma_dy_scale(h.f32_subnormal_abs);
    reveal(vstd::arithmetic::power::pow);
    assert(h.rcp_approx_rel.m == 59421128969248821924656578573 && h.rcp_approx_rel.e == -118);
    assert(h.rcp_approx_abs.m == 39614088340682737526270590989 && h.rcp_approx_abs.e == -221);
    assert(real_dy(h.rcp_approx_rel) == 59421128969248821924656578573real * two(-118));
    assert(real_dy(h.rcp_approx_abs) == 39614088340682737526270590989real * two(-221));
    assert(h.f32_mul_rel.m == 1 && h.f32_mul_rel.e == -24);
    assert(h.f32_subnormal_abs.m == 1 && h.f32_subnormal_abs.e == -149);
    assert(real_dy(h.f32_mul_rel) == 1real * two(-24));
    assert(real_dy(h.f32_subnormal_abs) == 1real * two(-149));
    assert(0real < 59421128969248821924656578573real * two(-118) <= 1real / 4194304real && 0real
        < 39614088340682737526270590989real * two(-221) <= 1real / 1000000000000real && 0real < two(
        -118,
    ) && 0real < two(-221) && two(-24) == 1real / 16777216real && 0real < two(-149) <= 1real
        / 1000000000000real) by (compute);
}

pub proof fn reciprocal(arch: TargetArch, n: int, d: int)
    requires
        Storage::F32.finite(n),
        Storage::F32.finite(d),
        abs(val(n)) <= 4609real,
        128real <= val(d) <= 4609real,
    ensures
        exists|r: int| #[trigger] rcp_approx_ftz_f32(arch, d).allows(r),
        forall|r: int| #[trigger]
            rcp_approx_ftz_f32(arch, d).allows(r) ==> exists|q: int| #[trigger]
                mul_rn_f32(arch, n, r).allows(q),
        radius(arch, n, d) <= 1real / 256real,
{
    normal(d);
    precision(arch);
    let h = spec_hw_profile(arch);
    let u = real_dy(h.rcp_approx_rel);
    let v = real_dy(h.rcp_approx_abs);
    let z = abs(val(n));
    let t = val(d);
    let c = reciprocal_charge(arch, n, d);
    let m = real_dy(h.f32_mul_rel);
    let a = real_dy(h.f32_subnormal_abs);
    reveal(vstd::arithmetic::power::pow);
    assert(two(128) - two(103) > 100real) by (compute);
    assert(0real <= c <= 1real / 512real) by (nonlinear_arith)
        requires
            c == z * (u + t * v),
            0real <= z <= 4609real,
            128real <= t <= 4609real,
            0real <= u <= 1real / 4194304real,
            0real <= v <= 1real / 1000000000000real,
    ;
    assert(c + m * (z + c) + t * a <= 1real / 256real) by (nonlinear_arith)
        requires
            0real <= c <= 1real / 512real,
            0real <= z <= 4609real,
            128real <= t <= 4609real,
            m == 1real / 16777216real,
            0real <= a <= 1real / 1000000000000real,
    ;
    assert(z + c < t * (two(128) - two(103))) by (nonlinear_arith)
        requires
            z <= 4609real,
            c <= 1real / 512real,
            t >= 128real,
            two(128) - two(103) > 100real,
    ;
    let r = lemma_nonempty(arch, n, d);
}

pub open spec fn applicable(n: Float, d: Float, p: Totals) -> bool {
    &&& n.tracks(3real / 10real) && d.tracks(3real / 10real)
    &&& p.numerator == n.ideal && p.mass == d.ideal
    &&& bounded(n.ideal, 4608real) && bounded(d.ideal, 4608real)
    &&& pt(240real).le(d.ideal)
    &&& bounded(normalized(p), 21real)
}

pub proof fn inputs(n: Float, d: Float, p: Totals)
    requires
        applicable(n, d, p),
    ensures
        abs(val(n.bits)) <= 4609real,
        239real <= val(d.bits) <= 4609real,
        pt(239real).le(pt(val(d.bits))),
        d.ideal.above(0real),
{
    enclosure(n.ideal, 4608real);
    enclosure(d.ideal, 4608real);
    interval(n.ideal, val(n.bits), 3real / 10real);
    interval(d.ideal, val(d.bits), 3real / 10real);
    lemma_point_order(val(n.bits) - 3real / 10real, 4608real);
    lemma_point_order(-4608real, val(n.bits) + 3real / 10real);
    lemma_point_order(val(d.bits) - 3real / 10real, 4608real);
    lemma_point_order(240real, val(d.bits) + 3real / 10real);
    lemma_point_order(239real, val(d.bits));
    positive(d.ideal, 240real);
}

pub proof fn result(arch: TargetArch, n: Float, d: Float, p: Totals, r: int, q: int)
    requires
        applicable(n, d, p),
        rcp_approx_ftz_f32(arch, d.bits).allows(r),
        mul_rn_f32(arch, n.bits, r).allows(q),
    ensures
        fp(q, normalized(p)).tracks(1real / 32real),
{
    inputs(n, d, p);
    reciprocal(arch, n.bits, d.bits);
    lemma_radius(arch, n.bits, d.bits, r, q);
    let z = val(q);
    let a = val(n.bits);
    let b = val(d.bits);
    let x = Totals { mass: pt(b), numerator: pt(a) };
    let budget = Budget {
        error: 3real / 10real,
        ceiling: 21real,
        floor: 239real,
        residual: 1real / 256real,
        tolerance: 1real / 32real,
    };
    native(z * b, a, budget.residual);
    lemma_point(z);
    lemma_mul_points(z, b);
    perturb(p, x, pt(z), budget);
}

} // verus!
