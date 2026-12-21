//! Headroom and feasibility of each Stage-2 BF16 dot product.
use super::error_p_hw::*;
use crate::model_proofs::hardware_tensor::feasibility as hw_feas;
use crate::model_proofs::hardware_tensor::tensor as hw_ten;
use verikernel_model::hardware::tensor::*;
use verikernel_model::hardware::*;
use verikernel_model::launch::*;
use verikernel_model::satisfaction::general::*;
use verimath_check::model_proofs::analysis::*;
use verimath_check::model_proofs::number::*;
use verimath_check::model_proofs::opspec::value::*;
use verimath_check::model_proofs::rounding::*;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use verimath_model::rounding::*;
use vstd::prelude::*;

verus! {

/// Prefix `Bf16Dot` feasibility helper: bounded Stage-2 inputs satisfy `has_headroom` and permit a word.
pub proof fn lemma_s2_dot_feasible(arch: TargetArch, dot: Bf16Dot) -> (w: u32)
    requires
        dot.a.len() == 16 && dot.b.len() == 16,
        Storage::F32.finite(dot.c as int) && abs(Storage::F32.decode(dot.c as int)) <= 20000real,
        forall|j: int|
            #![trigger dot.a[j]]
            #![trigger dot.b[j]]
            0 <= j < 16 ==> {
                let av = Storage::Bf16.decode(dot.a[j] as int);
                let bv = Storage::Bf16.decode(dot.b[j] as int);
                &&& Storage::Bf16.finite(dot.a[j] as int) && 0real <= av <= 129real / 128real
                &&& Storage::Bf16.finite(dot.b[j] as int) && abs(bv) <= 1real
            },
    ensures
        dot.has_headroom(arch),
        dot.permits(arch, w),
        Storage::F32.finite(w as int),
{
    lemma_tc_hw_bounds(arch);
    lemma_s2_dot_prefix_mag(dot, 16);
    hw_feas::lemma_dot_prefix(dot, 16);
    let p = spec_hw_profile(arch);
    let ra = bf16_range(dot.a, 16)->Some_0;
    let rb = bf16_range(dot.b, 16)->Some_0;
    let anchor = spec_bf16_subnormal_anchor_bound(p, ra, rb);
    lemma_s2_anchor_bound(arch, ra, rb);
    let s1 = dot.sums(16).1;
    let rad = dot.radius(arch);
    lemma_dy_to_rat_def(p.mma_bf16_step_rel);
    lemma_dy_to_rat_def(p.mma_bf16_step_abs);
    lemma_dy_to_rat_def(p.f32_max_finite);
    lemma_rat_mul(dy_to_rat(p.mma_bf16_step_rel), s1);
    lemma_rat_add(dy_to_rat(p.mma_bf16_step_abs), anchor);
    lemma_rat_add(
        rat_mul(dy_to_rat(p.mma_bf16_step_rel), s1),
        rat_add(dy_to_rat(p.mma_bf16_step_abs), anchor),
    );
    lemma_rat_add(s1, rad);
    lemma_rat_abs(rat_add(s1, rad));
    lemma_rat_compare(rat_abs(rat_add(s1, rad)), dy_to_rat(p.f32_max_finite));
    assert(rat_real(s1) <= 20020real && 0real <= rat_real(s1)) by (nonlinear_arith)
        requires
            0real <= rat_real(s1) && rat_real(s1) <= abs(Storage::F32.decode(dot.c as int)) + 16real
                * (129real / 128real),
            abs(Storage::F32.decode(dot.c as int)) <= 20000real,
    ;
    assert(0real <= rat_real(rad) <= 1real) by (nonlinear_arith)
        requires
            0real <= rat_real(s1) <= 20020real,
            0real <= real_dy(p.mma_bf16_step_rel) <= 11real / 16777216real,
            0real <= real_dy(p.mma_bf16_step_abs) <= two(-146),
            0real <= rat_real(anchor) <= 2real / 16777216real + 2real / 1000000000000000real,
            two(-146) == 8real * two(-149) && 0real < two(-149) < 1real / 1000000000000000real,
            rat_real(rad) == real_dy(p.mma_bf16_step_rel) * rat_real(s1) + (real_dy(
                p.mma_bf16_step_abs,
            ) + rat_real(anchor)),
    ;
    assert(dot.has_headroom(arch));
    hw_feas::lemma_dot_exists(dot, arch)
}

proof fn lemma_s2_dot_prefix_mag(dot: Bf16Dot, n: nat)
    requires
        n <= 16 && dot.a.len() == 16 && dot.b.len() == 16 && Storage::F32.finite(dot.c as int),
        forall|j: int|
            #![trigger dot.a[j]]
            #![trigger dot.b[j]]
            0 <= j < n as int ==> {
                let av = Storage::Bf16.decode(dot.a[j] as int);
                let bv = Storage::Bf16.decode(dot.b[j] as int);
                Storage::Bf16.finite(dot.a[j] as int) && 0real <= av <= 129real / 128real
                    && Storage::Bf16.finite(dot.b[j] as int) && abs(bv) <= 1real
            },
    ensures
        dot.decoded(n).valid,
        ({
            let products = sum(
                n,
                |k: int|
                    exact(Storage::Bf16.decode(dot.a[k] as int)).times(
                        exact(Storage::Bf16.decode(dot.b[k] as int)),
                    ),
            );
            0real <= products.mag <= (n as real) * (129real / 128real)
        }),
        0real <= dot.decoded(n).mag <= abs(Storage::F32.decode(dot.c as int)) + (n as real) * (
        129real / 128real),
        n > 0 ==> bf16_range(dot.a, n) is Some && bf16_range(dot.b, n) is Some && abs(
            real_dy(bf16_range(dot.a, n)->Some_0.lo),
        ) <= 2real && abs(real_dy(bf16_range(dot.a, n)->Some_0.hi)) <= 2real && abs(
            real_dy(bf16_range(dot.b, n)->Some_0.lo),
        ) <= 1real && abs(real_dy(bf16_range(dot.b, n)->Some_0.hi)) <= 1real,
    decreases n,
{
    if n > 0 {
        let nm1 = (n - 1) as nat;
        lemma_s2_dot_prefix_mag(dot, nm1);
        let j = nm1 as int;
        let av = Storage::Bf16.decode(dot.a[j] as int);
        let bv = Storage::Bf16.decode(dot.b[j] as int);
        hw_ten::lemma_mma_decode(Storage::Bf16, dot.a[j] as int);
        hw_ten::lemma_mma_decode(Storage::Bf16, dot.b[j] as int);
        assert(0real <= abs(av) * abs(bv) <= 129real / 128real) by (nonlinear_arith)
            requires
                0real <= av <= 129real / 128real,
                -1real <= bv <= 1real,
        ;
    }
}

proof fn lemma_s2_anchor_bound(arch: TargetArch, ra: CoreValueRange, rb: CoreValueRange)
    requires
        abs(real_dy(ra.lo)) <= 2real && abs(real_dy(ra.hi)) <= 2real,
        abs(real_dy(rb.lo)) <= 1real && abs(real_dy(rb.hi)) <= 1real,
    ensures
        rat_wf(spec_bf16_subnormal_anchor_bound(spec_hw_profile(arch), ra, rb)),
        0real <= rat_real(spec_bf16_subnormal_anchor_bound(spec_hw_profile(arch), ra, rb)) <= 2real
            / 16777216real + 2real / 1000000000000000real,
{
    lemma_tc_hw_bounds(arch);
    let p = spec_hw_profile(arch);
    let anchor = spec_bf16_subnormal_anchor_bound(p, ra, rb);
    let ma = spec_range_abs_max(ra);
    let mb = spec_range_abs_max(rb);
    lemma_dy_to_rat_def(ra.lo);
    lemma_dy_to_rat_def(ra.hi);
    lemma_dy_to_rat_def(rb.lo);
    lemma_dy_to_rat_def(rb.hi);
    lemma_rat_abs(dy_to_rat(ra.lo));
    lemma_rat_abs(dy_to_rat(ra.hi));
    lemma_rat_abs(dy_to_rat(rb.lo));
    lemma_rat_abs(dy_to_rat(rb.hi));
    lemma_rat_compare(rat_abs(dy_to_rat(ra.lo)), rat_abs(dy_to_rat(ra.hi)));
    lemma_rat_compare(rat_abs(dy_to_rat(rb.lo)), rat_abs(dy_to_rat(rb.hi)));
    if rat_lt(rat_zero(), ma) && rat_lt(rat_zero(), mb) && (spec_range_may_subnormal(p, ra)
        || spec_range_may_subnormal(p, rb)) {
        let norm = dy_int_to_rat(1, p.bf16_subnormal_exp as int);
        let ulp = dy_int_to_rat(1, -24);
        lemma_dy_int_to_rat_def(1, p.bf16_subnormal_exp as int);
        lemma_dy_int_to_rat_def(1, -24);
        let high = rat_max(rat_max(ma, mb), norm);
        lemma_rat_compare(ma, mb);
        lemma_rat_compare(rat_max(ma, mb), norm);
        let rel = dy_to_rat(p.mma_bf16_step_rel);
        lemma_dy_to_rat_def(p.mma_bf16_step_rel);
        lemma_rat_mul(norm, high);
        lemma_rat_mul(rel, rat_mul(norm, high));
        lemma_rat_mul(ma, mb);
        lemma_rat_mul(ulp, rat_mul(ma, mb));
        lemma_rat_compare(rat_mul(rel, rat_mul(norm, high)), rat_mul(ulp, rat_mul(ma, mb)));
        assert(0real <= rat_real(anchor) <= 2real / 16777216real + 2real / 1000000000000000real)
            by (nonlinear_arith)
            requires
                0real <= rat_real(ma) <= 2real && 0real <= rat_real(mb) <= 1real && 0real
                    <= rat_real(high) <= 2real,
                rat_real(norm) == two(-126) && rat_real(ulp) == two(-24) && two(-24) == 1real
                    / 16777216real,
                0real < two(-126) < 1real / 1000000000000000real,
                0real <= rat_real(rel) <= 11real / 16777216real,
                rat_real(anchor) == rat_real(rel) * (rat_real(norm) * rat_real(high)) || rat_real(
                    anchor,
                ) == rat_real(ulp) * (rat_real(ma) * rat_real(mb)),
        ;
    } else {
        assert(anchor == rat_zero());
        assert(rat_real(anchor) == 0real) by (nonlinear_arith)
            requires
                anchor == rat_zero(),
        ;
    }
}

} // verus!
