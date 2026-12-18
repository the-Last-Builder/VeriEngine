//! Which result words does the model permit for a given target and operands?
//! Start at `spec_hw_profile`, then read `hopper_sm90` or `blackwell_sm120` for the
//! assumed capabilities and error budgets. The predicates below compare exact numbers;
//! they do not by themselves impose an encoding, select a word or run an instruction.
//!
//! Follow `scalar::fma_rn_f32` from input bits to a set of codes, then `scalar::rounding`
//! for the proof that its guards leave exactly one result. For a warp dot, start at
//! `tensor::Bf16Dot::permits` instead: the enclosure need not pick a unique F32.
//! A Verus `spec fn` defines a mathematical object or condition. In particular,
//! an `axiom` predicate below is a test, not a fact granted about any result.
//! A `proof fn` establishes its `ensures` from its `requires` within that model.
//! Neither establishes that a device implements the model.
//! Executable profile construction and its verified refinement live in `verikernel-certified`.
#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]
#![cfg_attr(
    not(verus_only),
    allow(unused_variables, unused_imports, unused_mut, dead_code)
)]

pub mod blackwell_sm120;
pub mod hopper_sm90;
pub mod scalar;
pub mod tensor;

use verikernel_spec_model::analysis::{logarithm, Cut};
use verikernel_spec_model::number::*;
use verikernel_spec_model::opspec::{value, Storage};
use verikernel_spec_model::rounding::interval::completed;
use verikernel_spec_model::{CoreValueRange, TargetArch};
use vstd::prelude::*;

verus! {

/// Architecture-level instruction and resource capability ceilings. Shared memory is
/// in bytes per CTA (thread block); register budgets count 32-bit words. For example,
/// `kernel_program_valid` charges two words per virtual pointer. Meeting a ceiling
/// does not predict physical allocation or occupancy.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct HwArchCaps {
    pub supports_wgmma: bool,
    pub supports_setmaxnreg: bool,
    pub max_smem_bytes: u32,
    pub max_regs_per_thread: u32,
    pub max_regs_per_cta: u32,
    pub max_threads_per_cta: u32,
}

/// Numerical assumptions for one target. Each `CoreDy` denotes exactly m times 2^e.
/// Relative coefficients are dimensionless; absolute terms have the units of the
/// result. These are local instruction budgets, not an operator's output tolerance.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct HwNumericProfile {
    pub target_arch: TargetArch,
    pub caps: HwArchCaps,
    // One 16-product update, not a per-product charge. bf16_subnormal_exp
    // sets the normal threshold, not the exponent of the smallest subnormal.
    pub mma_bf16_step_rel: CoreDy,
    pub mma_bf16_step_abs: CoreDy,
    pub bf16_subnormal_exp: i64,
    // The three single-rounding bounds share one additive subnormal allowance.
    // Subtraction uses addition's bound after a sign flip.
    pub f32_add_rel: CoreDy,
    pub f32_mul_rel: CoreDy,
    pub f32_fma_rel: CoreDy,
    pub f32_subnormal_abs: CoreDy,
    pub ex2_approx_rel: CoreDy,
    pub ex2_approx_abs: CoreDy,
    pub rcp_approx_rel: CoreDy,
    pub rcp_approx_abs: CoreDy,
    pub bf16_cast_rel: CoreDy,
    pub bf16_cast_abs: CoreDy,
    pub f32_max_finite: CoreDy,
    // Distinguish the rounded F32 operand from the two bounds on log2(e) itself.
    pub log2_e_f32_bits: u32,
    pub log2_e_lo: CoreDy,
    pub log2_e_hi: CoreDy,
}

/// The target, not an arbitrary profile record, selects the assumptions. Family
/// constructors copy their argument into the tag; this match is what pairs each
/// tag with the right table. Checking a supplied tag alone would not fix the bounds.
pub open spec fn spec_hw_profile(arch: TargetArch) -> HwNumericProfile {
    match arch {
        TargetArch::Sm90 | TargetArch::Sm90a => hopper_sm90::spec_hopper_profile(arch),
        TargetArch::Sm120 | TargetArch::Sm120a => blackwell_sm120::spec_blackwell_profile(arch),
    }
}

/// The dyadics enclose the exact value. The rounded F32 operand is
/// strictly below that enclosure, not a substitute for either endpoint.
pub open spec fn profile_log2_e(p: HwNumericProfile) -> bool {
    let x = Cut::point(2real).log().reciprocal();
    &&& x.wf()
    &&& x.above(value::real_dy(p.log2_e_lo))
    &&& x.below(value::real_dy(p.log2_e_hi))
    &&& completed::nearest_defined(x)
    &&& completed::castable(x)
    &&& completed::nearest(x) == p.log2_e_f32_bits as int
    &&& Storage::F32.decode(p.log2_e_f32_bits as int) < value::real_dy(p.log2_e_lo)
}

pub proof fn lemma_profile_log2_e(arch: TargetArch)
    ensures
        profile_log2_e(spec_hw_profile(arch)),
{
    logarithm::lemma_inverse_log_dyadics();
    completed::lemma_inverse_log_nearest();
    match arch {
        TargetArch::Sm90 | TargetArch::Sm90a => {},
        TargetArch::Sm120 | TargetArch::Sm120a => {},
    }
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    reveal(vstd::arithmetic::power::pow);
    assert(vstd::arithmetic::power2::pow2(95) == 39614081257132168796771975168) by (compute);
    assert(Storage::F32.decode(0x3fb8aa3b) == 12102203real / 8388608real) by (compute);
}

/// Magnitude check on a rational, not a test for exact representability. For
/// example, 1 + 2^-24 is in range but lies between adjacent F32 words.
pub open spec fn spec_hw_f32_finite(p: HwNumericProfile, x: SpecRat) -> bool {
    rat_wf(x) && rat_le(rat_abs(x), dy_to_rat(p.f32_max_finite))
}

/// Given well-formed inputs, does this result meet `|hw - exact| <= rel * |exact| + abs`?
/// Even a zero error cannot distinguish +0 from -0.
/// `verikernel_spec_model::rounding::rn_cell` separately constrains the
/// rounding direction, ties and sign.
pub open spec fn spec_hw_f32_round_axiom(
    hw: SpecRat,
    exact: SpecRat,
    rel: CoreDy,
    abs: CoreDy,
) -> bool {
    rat_wf(hw) && rat_le(
        rat_abs(rat_sub(hw, exact)),
        rat_add(rat_mul(dy_to_rat(rel), rat_abs(exact)), dy_to_rat(abs)),
    )
}

/// Largest possible magnitude in a closed signed interval, not its width.
pub open spec fn spec_range_abs_max(r: CoreValueRange) -> SpecRat {
    rat_max(rat_abs(dy_to_rat(r.lo)), rat_abs(dy_to_rat(r.hi)))
}

// Does the interval intersect (-min_norm, min_norm)? Endpoints exactly at
// either threshold are normal. A range spanning -1 and +1 passes even if the
// actual vector contains only those two values: this is not a subnormal scan.
pub open spec fn spec_range_may_subnormal(p: HwNumericProfile, r: CoreValueRange) -> bool {
    let min_norm = dy_int_to_rat(1, p.bf16_subnormal_exp as int);
    rat_lt(dy_to_rat(r.lo), min_norm) && rat_lt(
        dy_int_to_rat(-1, p.bf16_subnormal_exp as int),
        dy_to_rat(r.hi),
    )
}

// Extra absolute allowance for BF16 product alignment (Lesson 25). A zero
// vector makes every product zero; two ranges clear of the small interval also
// incur no extra charge. Otherwise keep the larger of two product scales:
// one anchored at the nominal normal threshold even for tiny inputs, the
// other at 2^-24 times the largest product the two ranges could admit.
pub open spec fn spec_bf16_subnormal_anchor_bound(
    p: HwNumericProfile,
    a: CoreValueRange,
    b: CoreValueRange,
) -> SpecRat {
    let ma = spec_range_abs_max(a);
    let mb = spec_range_abs_max(b);
    if !rat_lt(rat_zero(), ma) || !rat_lt(rat_zero(), mb) || (!spec_range_may_subnormal(p, a)
        && !spec_range_may_subnormal(p, b)) {
        rat_zero()
    } else {
        let min_norm = dy_int_to_rat(1, p.bf16_subnormal_exp as int);
        let nominal_anchor = rat_mul(
            dy_to_rat(p.mma_bf16_step_rel),
            rat_mul(min_norm, rat_max(rat_max(ma, mb), min_norm)),
        );
        let prod_anchor = rat_mul(dy_int_to_rat(1, -24), rat_mul(ma, mb));
        rat_max(nominal_anchor, prod_anchor)
    }
}

/// BF16 MMA / WGMMA 16-element dot-accumulate error predicate. The caller must
/// connect both ranges and both sums to the same operands. `Bf16Dot::permits`
/// does this for warp MMA and checks overflow separately. The relative term
/// scales with the sum of magnitudes, not the magnitude after cancellation.
pub open spec fn spec_hw_bf16_mma_step_axiom(
    p: HwNumericProfile,
    a_range: CoreValueRange,
    b_range: CoreValueRange,
    hw: SpecRat,
    exact_sum: SpecRat,
    mag_sum: SpecRat,
) -> bool {
    let abs_eff = rat_add(
        dy_to_rat(p.mma_bf16_step_abs),
        spec_bf16_subnormal_anchor_bound(p, a_range, b_range),
    );
    rat_wf(hw) && rat_le(
        rat_abs(rat_sub(hw, exact_sum)),
        rat_add(rat_mul(dy_to_rat(p.mma_bf16_step_rel), mag_sum), abs_eff),
    )
}

/// `ex2.approx.ftz.f32` enclosure. The caller supplies the ideal power; this
/// predicate does not derive it from x. For all nonnegative x there is also a
/// floor of 1 - rel - abs. Exact +1 at flushed zero is imposed in `scalar`.
pub open spec fn spec_hw_ex2_ftz_axiom(
    p: HwNumericProfile,
    x_hw: SpecRat,
    ideal_exp2_x: SpecRat,
    y_hw: SpecRat,
) -> bool {
    &&& rat_wf(y_hw)
    &&& rat_le(rat_zero(), y_hw)
    &&& (rat_le(rat_zero(), x_hw) ==> rat_le(
        rat_sub(rat_one(), rat_add(dy_to_rat(p.ex2_approx_rel), dy_to_rat(p.ex2_approx_abs))),
        y_hw,
    ))
    &&& rat_le(
        rat_abs(rat_sub(y_hw, ideal_exp2_x)),
        rat_add(rat_mul(dy_to_rat(p.ex2_approx_rel), ideal_exp2_x), dy_to_rat(p.ex2_approx_abs)),
    )
}

/// `rcp.approx.ftz.f32` compares against the exact reciprocal of the actual
/// positive denominator, not an ideal value from before denominator rounding.
/// Nonnegativity here permits zero; `scalar::ftz_outputs` restricts the bits.
pub open spec fn spec_hw_rcp_ftz_axiom(
    p: HwNumericProfile,
    denom_hw: SpecRat,
    y_hw: SpecRat,
) -> bool {
    let exact_inv = rat_div(rat_one(), denom_hw);
    rat_lt(rat_zero(), denom_hw) && rat_wf(y_hw) && rat_le(rat_zero(), y_hw) && rat_le(
        rat_abs(rat_sub(y_hw, exact_inv)),
        rat_add(rat_mul(dy_to_rat(p.rcp_approx_rel), exact_inv), dy_to_rat(p.rcp_approx_abs)),
    )
}

/// Per-component bound for `cvt.rn.bf16x2.f32` / `cvt.rn.bf16.f32`. Reusing
/// the inequality does not mean reusing F32 precision or comparing packed words.
pub open spec fn spec_hw_bf16_cast_axiom(
    p: HwNumericProfile,
    x_hw: SpecRat,
    y_hw: SpecRat,
) -> bool {
    spec_hw_f32_round_axiom(y_hw, x_hw, p.bf16_cast_rel, p.bf16_cast_abs)
}

} // verus!
