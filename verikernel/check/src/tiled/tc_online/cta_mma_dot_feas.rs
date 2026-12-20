//! Isolated `Bf16Dot` headroom / `resolve_bf16_dot` feasibility and `sum_cuts`
//! extensionality lemmas for Blackwell Stage-1 and Stage-2 `MmaSync` steps.
use super::error_p_hw::*;
use crate::model_proofs::hardware_tensor::feasibility::*;
use crate::model_proofs::hardware_tensor::tensor::*;
use verikernel_model::hardware::tensor::*;
use verikernel_model::hardware::*;
use verikernel_model::launch::*;
use verikernel_model::satisfaction::general::*;
use verimath_check::model_proofs::number::*;
use verimath_check::model_proofs::rounding::*;
use verimath_model::analysis::*;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use verimath_model::rounding::*;
use verimath_model::*;
use vstd::prelude::*;

verus! {

/// Extensionality for `quantity::sum_cuts`.
pub proof fn lemma_mma_sum_cuts_ext(n: nat, f: spec_fn(int) -> Cut, g: spec_fn(int) -> Cut)
    requires
        forall|k: int| 0 <= k < n as int ==> #[trigger] f(k) == g(k),
    ensures
        quantity::sum_cuts(n, f) == quantity::sum_cuts(n, g),
    decreases n,
{
    if n > 0 {
        lemma_mma_sum_cuts_ext((n - 1) as nat, f, g);
    }
}

/// Inductive prefix range and magnitude-sum bound for a 16-element `Bf16Dot`.
proof fn lemma_dot_prefix_bound(dot: Bf16Dot, n: nat)
    requires
        n <= 16,
        dot.a.len() == 16 && dot.b.len() == 16,
        Storage::F32.finite(dot.c as int),
        forall|k: int|
            #![trigger dot.a[k]]
            #![trigger dot.b[k]]
            0 <= k < n as int ==> {
                &&& Storage::Bf16.finite(dot.a[k] as int) && abs(
                    Storage::Bf16.decode(dot.a[k] as int),
                ) <= 2real
                &&& Storage::Bf16.finite(dot.b[k] as int) && abs(
                    Storage::Bf16.decode(dot.b[k] as int),
                ) <= 1real
            },
    ensures
        rat_wf(dot.sums(n).1),
        0real <= rat_real(dot.sums(n).1) <= abs(Storage::F32.decode(dot.c as int)) + 2real * (
        n as real),
        n > 0 ==> bf16_range(dot.a, n) is Some && bf16_range(dot.b, n) is Some && abs(
            real_dy(bf16_range(dot.a, n)->Some_0.lo),
        ) <= 2real && abs(real_dy(bf16_range(dot.a, n)->Some_0.hi)) <= 2real && abs(
            real_dy(bf16_range(dot.b, n)->Some_0.lo),
        ) <= 1real && abs(real_dy(bf16_range(dot.b, n)->Some_0.hi)) <= 1real,
    decreases n,
{
    if n == 0 {
        let c = mma_dy(Storage::F32, dot.c as int);
        lemma_mma_decode(Storage::F32, dot.c as int);
        lemma_dy_to_rat_def(c);
        lemma_rat_abs(dy_to_rat(c));
    } else {
        let nm1 = (n - 1) as nat;
        assert forall|k: int|
            #![trigger dot.a[k]]
            #![trigger dot.b[k]]
            0 <= k < nm1 as int implies {
            &&& Storage::Bf16.finite(dot.a[k] as int) && abs(Storage::Bf16.decode(dot.a[k] as int))
                <= 2real
            &&& Storage::Bf16.finite(dot.b[k] as int) && abs(Storage::Bf16.decode(dot.b[k] as int))
                <= 1real
        } by {
            assert(0 <= k < n as int);
        }
        lemma_dot_prefix_bound(dot, nm1);
        let j = nm1 as int;
        let da = mma_dy(Storage::Bf16, dot.a[j] as int);
        let db = mma_dy(Storage::Bf16, dot.b[j] as int);
        lemma_mma_decode(Storage::Bf16, dot.a[j] as int);
        lemma_mma_decode(Storage::Bf16, dot.b[j] as int);
        lemma_dy_to_rat_def(da);
        lemma_dy_to_rat_def(db);
        lemma_rat_mul(dy_to_rat(da), dy_to_rat(db));
        let prod = rat_mul(dy_to_rat(da), dy_to_rat(db));
        lemma_rat_abs(prod);
        lemma_rat_add(dot.sums(nm1).1, rat_abs(prod));
        assert(abs(real_dy(da) * real_dy(db)) <= 2real) by (nonlinear_arith)
            requires
                abs(real_dy(da)) <= 2real,
                abs(real_dy(db)) <= 1real,
        ;
    }
}

/// Universal `Bf16Dot` headroom and `resolve_bf16_dot` feasibility for both Stage 1 and Stage 2.
pub proof fn lemma_bf16_dot_feasible(dot: Bf16Dot, arch: TargetArch, choice: u32) -> (out_w: u32)
    requires
        dot.a.len() == 16 && dot.b.len() == 16,
        Storage::F32.finite(dot.c as int),
        abs(Storage::F32.decode(dot.c as int)) <= 30000real,
        forall|k: int|
            #![trigger dot.a[k]]
            #![trigger dot.b[k]]
            0 <= k < 16 ==> {
                &&& Storage::Bf16.finite(dot.a[k] as int) && abs(
                    Storage::Bf16.decode(dot.a[k] as int),
                ) <= 2real
                &&& Storage::Bf16.finite(dot.b[k] as int) && abs(
                    Storage::Bf16.decode(dot.b[k] as int),
                ) <= 1real
            },
    ensures
        dot.has_headroom(arch),
        resolve_bf16_dot(dot, arch, choice) == Some(out_w),
        dot.permits(arch, out_w),
{
    lemma_tc_hw_bounds(arch);
    lemma_dot_prefix_bound(dot, 16);
    let p = spec_hw_profile(arch);
    let m = dot.sums(16).1;
    let ra = bf16_range(dot.a, 16)->Some_0;
    let rb = bf16_range(dot.b, 16)->Some_0;
    let anchor = spec_bf16_subnormal_anchor_bound(p, ra, rb);
    assert(rat_wf(anchor) && 0real <= rat_real(anchor) <= 1real) by {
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
            lemma_dy_to_rat_def(p.mma_bf16_step_rel);
            let high = rat_max(rat_max(ma, mb), norm);
            lemma_rat_compare(ma, mb);
            lemma_rat_compare(rat_max(ma, mb), norm);
            lemma_rat_mul(norm, high);
            lemma_rat_mul(dy_to_rat(p.mma_bf16_step_rel), rat_mul(norm, high));
            lemma_rat_mul(ma, mb);
            lemma_rat_mul(ulp, rat_mul(ma, mb));
            let nom = rat_mul(dy_to_rat(p.mma_bf16_step_rel), rat_mul(norm, high));
            let prd = rat_mul(ulp, rat_mul(ma, mb));
            lemma_rat_compare(nom, prd);
            assert(0real <= rat_real(nom) <= 1real && 0real <= rat_real(prd) <= 1real)
                by (nonlinear_arith)
                requires
                    0real <= rat_real(ma) <= 2real && 0real <= rat_real(mb) <= 1real,
                    0real < rat_real(norm) < 1real && 0real <= rat_real(high) <= 2real,
                    0real < rat_real(ulp) < 1real / 1000real,
                    0real <= real_dy(p.mma_bf16_step_rel) <= 11real / 16777216real,
                    rat_real(nom) == real_dy(p.mma_bf16_step_rel) * (rat_real(norm) * rat_real(
                        high,
                    )),
                    rat_real(prd) == rat_real(ulp) * (rat_real(ma) * rat_real(mb)),
            ;
        } else {
            assert(rat_real(rat_zero()) == 0real) by (compute);
        }
    }
    let rel = dy_to_rat(p.mma_bf16_step_rel);
    let abs_r = dy_to_rat(p.mma_bf16_step_abs);
    lemma_dy_to_rat_def(p.mma_bf16_step_rel);
    lemma_dy_to_rat_def(p.mma_bf16_step_abs);
    lemma_dy_to_rat_def(p.f32_max_finite);
    lemma_rat_mul(rel, m);
    lemma_rat_add(abs_r, anchor);
    lemma_rat_add(rat_mul(rel, m), rat_add(abs_r, anchor));
    let r = dot.radius(arch);
    lemma_rat_add(m, r);
    lemma_rat_abs(rat_add(m, r));
    lemma_rat_compare(rat_abs(rat_add(m, r)), dy_to_rat(p.f32_max_finite));
    assert(0real <= rat_real(m) + rat_real(r) <= 30035real) by (nonlinear_arith)
        requires
            0real <= rat_real(m) <= 30032real,
            0real <= real_dy(p.mma_bf16_step_rel) <= 11real / 16777216real,
            0real <= real_dy(p.mma_bf16_step_abs) <= 1real / 16777216real,
            0real <= rat_real(anchor) <= 1real,
            rat_real(r) == real_dy(p.mma_bf16_step_rel) * rat_real(m) + real_dy(p.mma_bf16_step_abs)
                + rat_real(anchor),
    ;
    assert(rat_real(rat_abs(rat_add(m, r))) < real_dy(p.f32_max_finite));
    assert(dot.has_headroom(arch));
    let w0 = lemma_dot_exists(dot, arch);
    assert(dot.permits(arch, w0));
    resolve_bf16_dot(dot, arch, choice)->Some_0
}

} // verus!
