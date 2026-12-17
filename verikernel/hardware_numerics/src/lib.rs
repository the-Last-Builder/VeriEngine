//! Minimal human-audited hardware numerical & architectural capability axioms, separated strictly
//! by GPU architecture family (`hopper_sm90.rs`, `blackwell_sm120.rs`) so contributors can add
//! new silicon-calibrated hardware profiles in one self-contained file.
#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]
#![cfg_attr(
    not(verus_only),
    allow(unused_variables, unused_imports, unused_mut, dead_code)
)]

pub mod blackwell_sm120;
pub mod hopper_sm90;

#[cfg(verus_only)]
use verikernel_spec_model::{
    dy_int_to_rat, dy_to_rat, rat_abs, rat_add, rat_div, rat_le, rat_lt, rat_max, rat_mul, rat_one,
    rat_sub, rat_wf, rat_zero, SpecRat,
};
use verikernel_spec_model::{CoreDy, CoreValueRange, TargetArch};
use vstd::prelude::*;

verus! {

/// Architecture-level instruction and resource capability ceiling.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct HwArchCaps {
    pub supports_wgmma: bool,
    pub supports_setmaxnreg: bool,
    pub max_smem_bytes: u32,
    pub max_regs_per_thread: u32,
    pub max_regs_per_cta: u32,
    pub max_threads_per_cta: u32,
}

/// Complete silicon-calibrated hardware rounding and capability profile for one `TargetArch`.
///
/// Sealed inside `verikernel-hardware-numerics`: callers cannot supply arbitrary zero-error axioms
/// to `verikernel-certified`.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct HwNumericProfile {
    pub target_arch: TargetArch,
    pub caps: HwArchCaps,
    pub mma_bf16_step_rel: CoreDy,
    pub mma_bf16_step_abs: CoreDy,
    pub bf16_subnormal_exp: i64,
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
    pub log2_e_f32_bits: u32,
    pub log2_e_lo: CoreDy,
    pub log2_e_hi: CoreDy,
}

/// Sealed architecture-to-profile dispatcher (specification).
pub open spec fn spec_hw_profile(arch: TargetArch) -> HwNumericProfile {
    match arch {
        TargetArch::Sm90 | TargetArch::Sm90a => hopper_sm90::spec_hopper_profile(arch),
        TargetArch::Sm120 | TargetArch::Sm120a => blackwell_sm120::spec_blackwell_profile(arch),
    }
}

/// Sealed architecture-to-profile dispatcher (executable).
pub fn hw_profile(arch: TargetArch) -> (res: HwNumericProfile)
    ensures
        res == spec_hw_profile(arch),
{
    match arch {
        TargetArch::Sm90 | TargetArch::Sm90a => hopper_sm90::hopper_profile(arch),
        TargetArch::Sm120 | TargetArch::Sm120a => blackwell_sm120::blackwell_profile(arch),
    }
}

// ============================================================================
// Hardware Floating-Point, Tensor Core & SFU Axioms (Human-Audited Truth)
// ============================================================================
/// Finite-value range predicate under `p.f32_max_finite`.
pub open spec fn spec_hw_f32_finite(p: HwNumericProfile, x: SpecRat) -> bool {
    rat_wf(x) && rat_le(rat_abs(x), dy_to_rat(p.f32_max_finite))
}

/// Scalar IEEE-754 F32 operation rounding axiom: `|hw - exact| <= rel * |exact| + abs`.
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

/// Range-dependent BF16 subnormal alignment-anchor extra error (Lesson 25).
/// Zero when either operand range is identically zero or both are strictly normal (`>= 2^-126`).
pub open spec fn spec_range_abs_max(r: CoreValueRange) -> SpecRat {
    rat_max(rat_abs(dy_to_rat(r.lo)), rat_abs(dy_to_rat(r.hi)))
}

pub open spec fn spec_range_may_subnormal(p: HwNumericProfile, r: CoreValueRange) -> bool {
    let min_norm = dy_int_to_rat(1, p.bf16_subnormal_exp as int);
    rat_lt(dy_to_rat(r.lo), min_norm) && rat_lt(
        dy_int_to_rat(-1, p.bf16_subnormal_exp as int),
        dy_to_rat(r.hi),
    )
}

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

/// Hardware BF16 MMA / WGMMA 16-element dot-accumulate step rounding axiom.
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

/// Hardware `ex2.approx.ftz.f32` axiom (nonnegativity, exact-zero lower bound, and error enclosure).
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

/// Hardware `rcp.approx.ftz.f32` axiom for strictly positive denominator `denom_hw > 0`.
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

/// Hardware `cvt.rn.bf16x2.f32` / `cvt.rn.bf16.f32` rounding axiom.
pub open spec fn spec_hw_bf16_cast_axiom(
    p: HwNumericProfile,
    x_hw: SpecRat,
    y_hw: SpecRat,
) -> bool {
    spec_hw_f32_round_axiom(y_hw, x_hw, p.bf16_cast_rel, p.bf16_cast_abs)
}

} // verus!
