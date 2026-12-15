//! Sound relational tracking for IEEE-754 magic-integer exponent range reduction (`2^n * ex2(r)`).
//!
//! Tracks exact correlation between:
//! 1. An IEEE-754 `f32` magic-packed integer `f_magic = M + k` in `[M + 1, M + 254]` (`M = 1.5 * 2^23`),
//!    where every representable `f32` is an exact integer with bit pattern `0x4B400000 | k`;
//! 2. Its exact extracted exponent `n = k - 127 = f_magic - (M + 127)` and exact power-of-two
//!    scale `2^n = bits_to_f32(f32_to_bits(f_magic) << 23)`;
//! 3. Its range-reduced fractional exponent `r = fma(x, c_lo, fma(x, c_hi, -n))` (or single-FMA
//!    `fma(x, c_hi, -n)`), cancelling `-n` against `+n` when multiplying `ex2(r) * 2^n` (directly
//!    or fused in `fma(ex2(r), 2^n, c)`).

use super::domain::{
    BlockState, FloatInterval, dy_ex2_down, dy_ex2_up, range_abs_max, range_abs_min,
};
use super::error::{ErrorEnvelope, dy_abs_diff_up, err_ex2_unrounded, err_mul_unrounded};
use super::transfer::{FloatOpEnv, TransferCtx};
use crate::hw_numerics::{Dy, FloatFormat, FloatRoundMode, MAX_MANTISSA_BITS, SfuOp, sfu_envelope};
use crate::ptx::ast::{Operand, PtxInst};
use std::collections::BTreeMap;

/// Exact IEEE-754 `f32` magic integer base `M = 1.5 * 2^23 = 12_582_912.0` (`0x4B400000`).
const MAGIC_BASE_I64: i64 = 12_582_912;
/// Exact `f32` bias-shifted magic constant `M + 127 = 12_583_039.0` (`0x4B40007F`).
const MAGIC_BIAS_I64: i64 = 12_583_039;
const MAGIC_BIAS_POS_BITS: u32 = 0x4B40_007F;
const MAGIC_BIAS_NEG_BITS: u32 = 0xCB40_007F;

/// Proven affine pre-saturation source `f_scaled = rn(x * scale + bias)` entering `cvt.sat.f32.f32`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct AffineSrc {
    pub(super) x_reg: String,
    pub(super) scale: Dy,
    pub(super) bias: Dy,
    pub(super) round_err: Dy,
    pub(super) pre_lo: Dy,
    pub(super) pre_hi: Dy,
}

/// Flow-sensitive relational provenance tag for magic-integer range-reduced `exp2`/`exp`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum ExpRangeTag {
    /// Exact raw IEEE-754 `f32` bit pattern copied into a register via `mov.f32` / `mov.b32`.
    ConstF32(u32),
    /// Strictly finite affine transform `|val_hw - (x_hw * scale + bias)| <= round_err`.
    AffineOf {
        x_reg: String,
        scale: Dy,
        bias: Dy,
        round_err: Dy,
    },
    /// Output of `cvt.sat.f32.f32`, unconditionally finite in `[0.0, 1.0]`.
    Sat01Of { src: Option<AffineSrc> },
    /// Exact IEEE-754 magic-packed integer `f_magic = M + k` with `k in [n_lo + 127, n_hi + 127]`,
    /// guaranteed subset of `[M + 1, M + 254]` so `(bits << 23)` equals `2^n` bit-for-bit.
    MagicExpInt {
        magic_id: u32,
        n_lo: i32,
        n_hi: i32,
        rmode: FloatRoundMode,
        scale: Dy,
        base_n: Dy,
        exact_endpoints: bool,
        sat_src: Option<AffineSrc>,
    },
    /// Exact integer exponent `n` (`!negated`) or `-n` (`negated`) extracted from `magic_id`.
    ExactExpInt {
        magic_id: u32,
        negated: bool,
        n_lo: i32,
        n_hi: i32,
        rmode: FloatRoundMode,
        scale: Dy,
        base_n: Dy,
        exact_endpoints: bool,
        sat_src: Option<AffineSrc>,
    },
    /// Exact normal IEEE-754 power-of-two `2^n` constructed via `shl.b32 f_magic, 23`.
    Exp2Scale { magic_id: u32, n_lo: i32, n_hi: i32 },
    /// Range-reduced fractional exponent `r = fma(x, c_lo, fma(x, c_hi, -n))` (or single-FMA).
    ReducedExpArg {
        magic_id: u32,
        x_reg: String,
        c_hi: Dy,
        c_lo: Dy,
        has_lo: bool,
        r_hw_lo: Dy,
        r_hw_hi: Dy,
        /// Lower bound on `r_hw` whenever `n > n_lo` (Regions B & C), proving non-subnormal `ex2`.
        r_non_min_lo: Option<Dy>,
        fma_round_err: Dy,
        n_lo: i32,
        n_hi: i32,
    },
    /// SFU output `ex2.approx[.ftz].f32(r)` paired with `magic_id`.
    Ex2Reduced {
        magic_id: u32,
        x_reg: String,
        c_hi: Dy,
        c_lo: Dy,
        r_hw_lo: Dy,
        r_hw_hi: Dy,
        r_non_min_lo: Option<Dy>,
        fma_round_err: Dy,
        n_lo: i32,
        n_hi: i32,
        ex2_ftz: bool,
    },
}

impl ExpRangeTag {
    pub(super) fn references_reg(&self, reg: &str) -> bool {
        match self {
            Self::AffineOf { x_reg, .. }
            | Self::ReducedExpArg { x_reg, .. }
            | Self::Ex2Reduced { x_reg, .. } => x_reg == reg,
            Self::Sat01Of { src } => src.as_ref().is_some_and(|s| s.x_reg == reg),
            Self::MagicExpInt { sat_src, .. } | Self::ExactExpInt { sat_src, .. } => {
                sat_src.as_ref().is_some_and(|s| s.x_reg == reg)
            }
            Self::ConstF32(_) | Self::Exp2Scale { .. } => false,
        }
    }

    pub(super) fn magic_id(&self) -> Option<u32> {
        match self {
            Self::MagicExpInt { magic_id, .. }
            | Self::ExactExpInt { magic_id, .. }
            | Self::Exp2Scale { magic_id, .. }
            | Self::ReducedExpArg { magic_id, .. }
            | Self::Ex2Reduced { magic_id, .. } => Some(*magic_id),
            Self::ConstF32(_) | Self::AffineOf { .. } | Self::Sat01Of { .. } => None,
        }
    }
}

/// Invalidates all `exp_tags` referencing `written_reg`, plus any stale tags sharing a newly
/// re-issued `magic_id` (preventing cross-execution aliasing when an instruction executes again).
pub(super) fn invalidate_stale_exp_tags(
    exp_tags: &mut BTreeMap<String, ExpRangeTag>,
    written_reg: &str,
    new_magic_id: Option<u32>,
) {
    exp_tags.remove(written_reg);
    exp_tags.retain(|_, tag| {
        if tag.references_reg(written_reg) {
            return false;
        }
        if let Some(mid) = new_magic_id
            && tag.magic_id() == Some(mid)
        {
            return false;
        }
        true
    });
}

/// Drops all relational `exp_tags` except exact `ConstF32` constants at loop widening points.
pub(super) fn keep_const_exp_tags_only(
    a: &BTreeMap<String, ExpRangeTag>,
    b: &BTreeMap<String, ExpRangeTag>,
) -> BTreeMap<String, ExpRangeTag> {
    let mut out = BTreeMap::new();
    for (k, ta) in a {
        if matches!(ta, ExpRangeTag::ConstF32(_)) && b.get(k) == Some(ta) {
            out.insert(k.clone(), ta.clone());
        }
    }
    out
}

pub(super) fn resolve_exact_f32_bits(op: &Operand, st: &BlockState) -> Option<u32> {
    match op {
        Operand::ImmF32Bits(bits) => {
            let v = f32::from_bits(*bits);
            v.is_finite().then_some(*bits)
        }
        Operand::Reg(r) => match st.exp_tags.get(r) {
            Some(ExpRangeTag::ConstF32(bits)) => {
                let v = f32::from_bits(*bits);
                v.is_finite().then_some(*bits)
            }
            _ => None,
        },
        _ => None,
    }
}

fn dy_from_finite_f32_bits(bits: u32) -> Option<Dy> {
    Dy::from_f32_bits(bits)
}

fn dy_interval_mul_bounds(a_lo: Dy, a_hi: Dy, b_lo: Dy, b_hi: Dy) -> (Dy, Dy) {
    let p1_lo = a_lo.mul_down(b_lo);
    let p2_lo = a_lo.mul_down(b_hi);
    let p3_lo = a_hi.mul_down(b_lo);
    let p4_lo = a_hi.mul_down(b_hi);
    let lo = p1_lo
        .min(p2_lo)
        .min(p3_lo)
        .min(p4_lo)
        .cap_down(MAX_MANTISSA_BITS);

    let p1_hi = a_lo.mul_up(b_lo);
    let p2_hi = a_lo.mul_up(b_hi);
    let p3_hi = a_hi.mul_up(b_lo);
    let p4_hi = a_hi.mul_up(b_hi);
    let hi = p1_hi
        .max(p2_hi)
        .max(p3_hi)
        .max(p4_hi)
        .cap_up(MAX_MANTISSA_BITS);
    (lo, hi)
}

fn finite_interval_no_err(lo: Dy, hi: Dy) -> FloatInterval {
    let mut est = FloatInterval::finite_interval(lo, hi);
    est.err = None;
    est
}

/// Tags `cvt.sat.f32.f32` outputs with `Sat01Of`.
pub(super) fn tag_cvt_sat01(src: &Operand, st: &BlockState) -> ExpRangeTag {
    let affine_src = if let Operand::Reg(sr) = src
        && let Some(ExpRangeTag::AffineOf {
            x_reg,
            scale,
            bias,
            round_err,
        }) = st.exp_tags.get(sr)
        && let Some(pre) = st
            .regs
            .get(sr)
            .and_then(|rv| rv.as_float_interval(FloatFormat::F32))
        && pre.is_strictly_finite()
        && let Some((pre_lo, pre_hi)) = pre.finite_range
    {
        Some(AffineSrc {
            x_reg: x_reg.clone(),
            scale: *scale,
            bias: *bias,
            round_err: *round_err,
            pre_lo,
            pre_hi,
        })
    } else {
        None
    };
    ExpRangeTag::Sat01Of { src: affine_src }
}

/// Handles exact integer exponent extraction from `f_magic` via `add.f32` / `sub.f32`.
pub(super) fn try_transfer_magic_add_sub(
    is_sub: bool,
    a: &Operand,
    b: &Operand,
    st: &BlockState,
    env: FloatOpEnv,
    new_exp_tag: &mut Option<ExpRangeTag>,
) -> Option<FloatInterval> {
    if env.fmt != FloatFormat::F32 || env.ftz {
        return None;
    }
    let check_magic = |op: &Operand| -> Option<&ExpRangeTag> {
        let Operand::Reg(r) = op else {
            return None;
        };
        let tag = st.exp_tags.get(r)?;
        matches!(tag, ExpRangeTag::MagicExpInt { .. }).then_some(tag)
    };
    let (magic_tag, negated) = if !is_sub {
        if let Some(t) = check_magic(a)
            && resolve_exact_f32_bits(b, st) == Some(MAGIC_BIAS_NEG_BITS)
        {
            (t, false)
        } else if let Some(t) = check_magic(b)
            && resolve_exact_f32_bits(a, st) == Some(MAGIC_BIAS_NEG_BITS)
        {
            (t, false)
        } else {
            return None;
        }
    } else if let Some(t) = check_magic(a)
        && resolve_exact_f32_bits(b, st) == Some(MAGIC_BIAS_POS_BITS)
    {
        (t, false)
    } else if let Some(t) = check_magic(b)
        && resolve_exact_f32_bits(a, st) == Some(MAGIC_BIAS_POS_BITS)
    {
        (t, true)
    } else {
        return None;
    };

    let ExpRangeTag::MagicExpInt {
        magic_id,
        n_lo,
        n_hi,
        rmode,
        scale,
        base_n,
        exact_endpoints,
        sat_src,
    } = magic_tag
    else {
        return None;
    };
    *new_exp_tag = Some(ExpRangeTag::ExactExpInt {
        magic_id: *magic_id,
        negated,
        n_lo: *n_lo,
        n_hi: *n_hi,
        rmode: *rmode,
        scale: *scale,
        base_n: *base_n,
        exact_endpoints: *exact_endpoints,
        sat_src: sat_src.clone(),
    });
    let (lo, hi) = if negated {
        (
            Dy::from_int(-i64::from(*n_hi)),
            Dy::from_int(-i64::from(*n_lo)),
        )
    } else {
        (
            Dy::from_int(i64::from(*n_lo)),
            Dy::from_int(i64::from(*n_hi)),
        )
    };
    Some(finite_interval_no_err(lo, hi))
}

/// Propagates `ExactExpInt` across `neg.f32`.
pub(super) fn try_transfer_magic_neg(
    src: &Operand,
    st: &BlockState,
    fmt: FloatFormat,
    ftz: bool,
    new_exp_tag: &mut Option<ExpRangeTag>,
) -> Option<FloatInterval> {
    if fmt != FloatFormat::F32 || ftz {
        return None;
    }
    let Operand::Reg(sr) = src else {
        return None;
    };
    let Some(ExpRangeTag::ExactExpInt {
        magic_id,
        negated,
        n_lo,
        n_hi,
        rmode,
        scale,
        base_n,
        exact_endpoints,
        sat_src,
    }) = st.exp_tags.get(sr)
    else {
        return None;
    };
    let next_neg = !*negated;
    *new_exp_tag = Some(ExpRangeTag::ExactExpInt {
        magic_id: *magic_id,
        negated: next_neg,
        n_lo: *n_lo,
        n_hi: *n_hi,
        rmode: *rmode,
        scale: *scale,
        base_n: *base_n,
        exact_endpoints: *exact_endpoints,
        sat_src: sat_src.clone(),
    });
    let (lo, hi) = if next_neg {
        (
            Dy::from_int(-i64::from(*n_hi)),
            Dy::from_int(-i64::from(*n_lo)),
        )
    } else {
        (
            Dy::from_int(i64::from(*n_lo)),
            Dy::from_int(i64::from(*n_hi)),
        )
    };
    Some(finite_interval_no_err(lo, hi))
}

/// Handles `shl.{b32,u32} dst, f_magic, 23` producing exact IEEE-754 `2^n` (`Exp2Scale`).
pub(super) fn try_transfer_magic_shl23(
    inst: &PtxInst,
    a: &Operand,
    b: &Operand,
    st: &BlockState,
    new_exp_tag: &mut Option<ExpRangeTag>,
) -> Option<FloatInterval> {
    if !(inst.has_modifier("b32") || inst.has_modifier("u32")) || !matches!(b, Operand::ImmInt(23))
    {
        return None;
    }
    let Operand::Reg(ra) = a else {
        return None;
    };
    let Some(ExpRangeTag::MagicExpInt {
        magic_id,
        n_lo,
        n_hi,
        ..
    }) = st.exp_tags.get(ra)
    else {
        return None;
    };
    *new_exp_tag = Some(ExpRangeTag::Exp2Scale {
        magic_id: *magic_id,
        n_lo: *n_lo,
        n_hi: *n_hi,
    });
    Some(finite_interval_no_err(
        Dy::pow2(i64::from(*n_lo)),
        Dy::pow2(i64::from(*n_hi)),
    ))
}

/// Computes the outward-sound interval `[r1_lo, r1_hi]` of `x_hw * c_hi - n` and the lower bound
/// `r1_non_min_lo` restricted to `n > n_lo` (Regions B and C) for `cvt.sat`-clamped `f_magic`.
#[allow(clippy::too_many_arguments)]
fn compute_reduced_step1_bounds(
    x_reg: &str,
    x_lo: Dy,
    x_hi: Dy,
    c_hi: Dy,
    n_lo: i32,
    n_hi: i32,
    rmode: FloatRoundMode,
    scale: Dy,
    base_n: Dy,
    exact_endpoints: bool,
    sat_src: Option<&AffineSrc>,
) -> (Dy, Dy, Option<Dy>) {
    let (xc_lo, xc_hi) = dy_interval_mul_bounds(x_lo, x_hi, c_hi, c_hi);
    let n_lo_dy = Dy::from_int(i64::from(n_lo));
    let n_hi_dy = Dy::from_int(i64::from(n_hi));
    let naive_lo = xc_lo.sub_down(n_hi_dy).cap_down(MAX_MANTISSA_BITS);
    let naive_hi = xc_hi.sub_up(n_lo_dy).cap_up(MAX_MANTISSA_BITS);

    let Some(src) = sat_src else {
        return (naive_lo, naive_hi, None);
    };
    if src.x_reg != x_reg || scale <= Dy::ZERO {
        return (naive_lo, naive_hi, None);
    }

    // Rounding residual `tau = (u * S + base_n) - n` for `f_magic` in `[M + 1, M + 254]` (ULP = 1).
    let (tau_lo, tau_hi) = match rmode {
        FloatRoundMode::Rm | FloatRoundMode::Rz => (Dy::ZERO, Dy::ONE),
        FloatRoundMode::Rp => (Dy::ONE.neg(), Dy::ZERO),
        FloatRoundMode::Rn => (Dy::pow2(-1).neg(), Dy::pow2(-1)),
    };

    let s_cdiv_lo = scale.mul_down(src.scale);
    let s_cdiv_hi = scale.mul_up(src.scale);
    let ds_lo = c_hi.sub_down(s_cdiv_hi).cap_down(MAX_MANTISSA_BITS);
    let ds_hi = c_hi.sub_up(s_cdiv_lo).cap_up(MAX_MANTISSA_BITS);
    let (xds_lo, xds_hi) = dy_interval_mul_bounds(x_lo, x_hi, ds_lo, ds_hi);

    let s_bias_lo = scale.mul_down(src.bias);
    let s_bias_hi = scale.mul_up(src.bias);
    let bias_diff_lo = s_bias_hi.add_up(base_n).neg().cap_down(MAX_MANTISSA_BITS);
    let bias_diff_hi = s_bias_lo.add_down(base_n).neg().cap_up(MAX_MANTISSA_BITS);
    let s_eps = scale.mul_up(src.round_err).cap_up(MAX_MANTISSA_BITS);

    let mut total_lo: Option<Dy> = None;
    let mut total_hi: Option<Dy> = None;
    let mut non_min_lo: Option<Dy> = None;
    let mut join_region = |rlo: Dy, rhi: Dy, is_non_min: bool| {
        let lo = rlo.max(naive_lo);
        let hi = rhi.min(naive_hi);
        if lo <= hi {
            total_lo = Some(total_lo.map_or(lo, |p| p.min(lo)));
            total_hi = Some(total_hi.map_or(hi, |p| p.max(hi)));
            if is_non_min {
                non_min_lo = Some(non_min_lo.map_or(lo, |p| p.min(lo)));
            }
        }
    };

    // Region B: `0 <= f_scaled <= 1`, so `u = f_scaled`.
    if src.pre_hi >= Dy::ZERO && src.pre_lo <= Dy::ONE {
        let b_lo = xds_lo
            .add_down(bias_diff_lo)
            .sub_down(s_eps)
            .add_down(tau_lo)
            .cap_down(MAX_MANTISSA_BITS);
        let b_hi = xds_hi
            .add_up(bias_diff_hi)
            .add_up(s_eps)
            .add_up(tau_hi)
            .cap_up(MAX_MANTISSA_BITS);
        join_region(b_lo, b_hi, true);
    }

    // Region A: `f_scaled <= 0`, so `u = 0` and `n == n_lo` when endpoints are exact integers.
    if src.pre_lo < Dy::ZERO {
        if exact_endpoints {
            let a_lo = xc_lo.sub_down(n_lo_dy).cap_down(MAX_MANTISSA_BITS);
            let a_hi = s_bias_lo
                .neg()
                .sub_up(n_lo_dy)
                .add_up(s_eps)
                .add_up(xds_hi)
                .cap_up(MAX_MANTISSA_BITS);
            join_region(a_lo, a_hi, false);
        } else {
            return (naive_lo, naive_hi, None);
        }
    }

    // Region C: `f_scaled >= 1`, so `u = 1` and `n == n_hi` when endpoints are exact integers.
    if src.pre_hi > Dy::ONE {
        if exact_endpoints {
            let one_minus_bias_lo = Dy::ONE.sub_down(src.bias);
            let c_lo = scale
                .mul_down(one_minus_bias_lo)
                .sub_down(n_hi_dy)
                .sub_down(s_eps)
                .add_down(xds_lo)
                .cap_down(MAX_MANTISSA_BITS);
            let c_hi = xc_hi.sub_up(n_hi_dy).cap_up(MAX_MANTISSA_BITS);
            join_region(c_lo, c_hi, true);
        } else {
            return (naive_lo, naive_hi, None);
        }
    }

    match (total_lo, total_hi) {
        (Some(lo), Some(hi)) => (lo, hi, non_min_lo),
        _ => (naive_lo, naive_hi, None),
    }
}

/// Handles FMA instructions participating in magic-integer exponent packing or range reduction:
/// 1. `fma.{rm,rn,rp,rz}.f32` packing `Sat01Of * scale + base` into `[M + 1, M + 254]`;
/// 2. `fma.rn.f32 f_r1, x, c_hi, -n` (first range-reduction step);
/// 3. `fma.rn.f32 f_r, x, c_lo, f_r1` (second hi/lo compensated range-reduction step);
/// 4. `fma.rn.f32 f_scaled, x, c_div, c_bias` (tags pre-saturation affine transform, returning
///    `None` so normal `transfer_fma` computes the interval while `new_exp_tag` is populated).
#[allow(clippy::too_many_arguments)]
pub(super) fn try_transfer_magic_fma(
    inst: &PtxInst,
    a: &Operand,
    b: &Operand,
    c: &Operand,
    st: &BlockState,
    env: FloatOpEnv,
    new_exp_tag: &mut Option<ExpRangeTag>,
) -> Option<FloatInterval> {
    if env.fmt != FloatFormat::F32 || env.ftz || inst.has_modifier("sat") {
        return None;
    }

    // Case 1: Magic-integer packing `fma(sat01, c_scale, c_base)` into `[M + 1, M + 254]`.
    if let Some(c_base_bits) = resolve_exact_f32_bits(c, st)
        && let Some(c_base_dy) = dy_from_finite_f32_bits(c_base_bits)
    {
        let sat_and_scale = match (a, b) {
            (Operand::Reg(ra), other)
                if matches!(st.exp_tags.get(ra), Some(ExpRangeTag::Sat01Of { .. })) =>
            {
                resolve_exact_f32_bits(other, st).map(|sb| (ra, sb))
            }
            (other, Operand::Reg(rb))
                if matches!(st.exp_tags.get(rb), Some(ExpRangeTag::Sat01Of { .. })) =>
            {
                resolve_exact_f32_bits(other, st).map(|sb| (rb, sb))
            }
            _ => None,
        };
        if let Some((sat_reg, c_scale_bits)) = sat_and_scale
            && let Some(c_scale_dy) = dy_from_finite_f32_bits(c_scale_bits)
            && let Some(ExpRangeTag::Sat01Of { src: sat_src }) = st.exp_tags.get(sat_reg)
        {
            let e0 = f64::from(f32::from_bits(c_base_bits));
            let e1 = e0 + f64::from(f32::from_bits(c_scale_bits));
            let lo_f = e0.min(e1).floor();
            let hi_f = e0.max(e1).ceil();
            if lo_f >= (MAGIC_BASE_I64 + 1) as f64 && hi_f <= (MAGIC_BASE_I64 + 254) as f64 {
                let lo_i = lo_f as i64;
                let hi_i = hi_f as i64;
                let k_lo = (lo_i - MAGIC_BASE_I64) as i32;
                let k_hi = (hi_i - MAGIC_BASE_I64) as i32;
                let exact_endpoints = e0.fract() == 0.0 && e1.fract() == 0.0 && e1 >= e0;
                let base_n = c_base_dy
                    .sub_down(Dy::from_int(MAGIC_BIAS_I64))
                    .cap_down(MAX_MANTISSA_BITS);
                *new_exp_tag = Some(ExpRangeTag::MagicExpInt {
                    magic_id: inst.site_id,
                    n_lo: k_lo - 127,
                    n_hi: k_hi - 127,
                    rmode: env.rmode,
                    scale: c_scale_dy,
                    base_n,
                    exact_endpoints,
                    sat_src: sat_src.clone(),
                });
                return Some(finite_interval_no_err(
                    Dy::from_int(lo_i),
                    Dy::from_int(hi_i),
                ));
            }
        }
    }

    // Case 2: First range-reduction step `fma(x, c_hi, -n)`.
    if let Operand::Reg(rc) = c
        && let Some(ExpRangeTag::ExactExpInt {
            magic_id,
            negated: true,
            n_lo,
            n_hi,
            rmode,
            scale,
            base_n,
            exact_endpoints,
            sat_src,
        }) = st.exp_tags.get(rc)
    {
        let x_and_chi = match (a, b) {
            (Operand::Reg(rx), other) => resolve_exact_f32_bits(other, st).map(|cb| (rx, cb)),
            (other, Operand::Reg(rx)) => resolve_exact_f32_bits(other, st).map(|cb| (rx, cb)),
            _ => None,
        };
        if let Some((x_reg, c_hi_bits)) = x_and_chi
            && let Some(c_hi) = dy_from_finite_f32_bits(c_hi_bits)
            && let Some(bx) = st
                .regs
                .get(x_reg)
                .and_then(|rv| rv.as_float_interval(FloatFormat::F32))
            && bx.is_strictly_finite()
            && let Some((x_lo, x_hi)) = bx.finite_range
        {
            let (r1_real_lo, r1_real_hi, r1_non_min_real_lo) = compute_reduced_step1_bounds(
                x_reg,
                x_lo,
                x_hi,
                c_hi,
                *n_lo,
                *n_hi,
                *rmode,
                *scale,
                *base_n,
                *exact_endpoints,
                sat_src.as_ref(),
            );
            let (u_fma, eta_fma) = env.fmt.round_error(env.rmode, false);
            let r1_abs = range_abs_max(r1_real_lo, r1_real_hi);
            let delta_1 = u_fma
                .mul_up(r1_abs)
                .add_up(eta_fma)
                .cap_up(MAX_MANTISSA_BITS);
            let r1_hw_lo = r1_real_lo.sub_down(delta_1).cap_down(MAX_MANTISSA_BITS);
            let r1_hw_hi = r1_real_hi.add_up(delta_1).cap_up(MAX_MANTISSA_BITS);
            let max_f = FloatFormat::F32.max_finite();
            if r1_hw_lo >= max_f.neg() && r1_hw_hi <= max_f {
                let r_non_min_lo =
                    r1_non_min_real_lo.map(|v| v.sub_down(delta_1).cap_down(MAX_MANTISSA_BITS));
                *new_exp_tag = Some(ExpRangeTag::ReducedExpArg {
                    magic_id: *magic_id,
                    x_reg: x_reg.clone(),
                    c_hi,
                    c_lo: Dy::ZERO,
                    has_lo: false,
                    r_hw_lo: r1_hw_lo,
                    r_hw_hi: r1_hw_hi,
                    r_non_min_lo,
                    fma_round_err: delta_1,
                    n_lo: *n_lo,
                    n_hi: *n_hi,
                });
                return Some(finite_interval_no_err(r1_hw_lo, r1_hw_hi));
            }
        }
    }

    // Case 3: Second hi/lo compensated range-reduction step `fma(x, c_lo, f_r1)`.
    if let Operand::Reg(rc) = c
        && let Some(ExpRangeTag::ReducedExpArg {
            magic_id,
            x_reg,
            c_hi,
            has_lo: false,
            r_hw_lo: r1_hw_lo,
            r_hw_hi: r1_hw_hi,
            r_non_min_lo: r1_non_min_lo,
            fma_round_err: delta_1,
            n_lo,
            n_hi,
            ..
        }) = st.exp_tags.get(rc)
    {
        let c_lo_bits = match (a, b) {
            (Operand::Reg(rx), other) if rx == x_reg => resolve_exact_f32_bits(other, st),
            (other, Operand::Reg(rx)) if rx == x_reg => resolve_exact_f32_bits(other, st),
            _ => None,
        };
        if let Some(c_lo_bits) = c_lo_bits
            && let Some(c_lo) = dy_from_finite_f32_bits(c_lo_bits)
            && let Some(bx) = st
                .regs
                .get(x_reg)
                .and_then(|rv| rv.as_float_interval(FloatFormat::F32))
            && bx.is_strictly_finite()
            && let Some((x_lo, x_hi)) = bx.finite_range
        {
            let (xclo_lo, xclo_hi) = dy_interval_mul_bounds(x_lo, x_hi, c_lo, c_lo);
            let r2_real_lo = r1_hw_lo.add_down(xclo_lo).cap_down(MAX_MANTISSA_BITS);
            let r2_real_hi = r1_hw_hi.add_up(xclo_hi).cap_up(MAX_MANTISSA_BITS);
            let (u_fma, eta_fma) = env.fmt.round_error(env.rmode, false);
            let r2_abs = range_abs_max(r2_real_lo, r2_real_hi);
            let delta_2 = u_fma
                .mul_up(r2_abs)
                .add_up(eta_fma)
                .cap_up(MAX_MANTISSA_BITS);
            let r_hw_lo = r2_real_lo.sub_down(delta_2).cap_down(MAX_MANTISSA_BITS);
            let r_hw_hi = r2_real_hi.add_up(delta_2).cap_up(MAX_MANTISSA_BITS);
            let max_f = FloatFormat::F32.max_finite();
            if r_hw_lo >= max_f.neg() && r_hw_hi <= max_f {
                let r_non_min_lo = r1_non_min_lo.map(|v| {
                    v.add_down(xclo_lo)
                        .sub_down(delta_2)
                        .cap_down(MAX_MANTISSA_BITS)
                });
                let fma_round_err = delta_1.add_up(delta_2).cap_up(MAX_MANTISSA_BITS);
                *new_exp_tag = Some(ExpRangeTag::ReducedExpArg {
                    magic_id: *magic_id,
                    x_reg: x_reg.clone(),
                    c_hi: *c_hi,
                    c_lo,
                    has_lo: true,
                    r_hw_lo,
                    r_hw_hi,
                    r_non_min_lo,
                    fma_round_err,
                    n_lo: *n_lo,
                    n_hi: *n_hi,
                });
                return Some(finite_interval_no_err(r_hw_lo, r_hw_hi));
            }
        }
    }

    // Case 4: Pre-saturation affine transform `fma(x, c_div, c_bias)` — tag only; let normal
    // `transfer_fma` compute the `FloatInterval`.
    if let Some(c_bias_bits) = resolve_exact_f32_bits(c, st)
        && let Some(c_bias_dy) = dy_from_finite_f32_bits(c_bias_bits)
    {
        let x_and_scale = match (a, b) {
            (Operand::Reg(rx), other) => resolve_exact_f32_bits(other, st).map(|sb| (rx, sb)),
            (other, Operand::Reg(rx)) => resolve_exact_f32_bits(other, st).map(|sb| (rx, sb)),
            _ => None,
        };
        if let Some((x_reg, c_scale_bits)) = x_and_scale
            && let Some(c_scale_dy) = dy_from_finite_f32_bits(c_scale_bits)
            && let Some(bx) = st
                .regs
                .get(x_reg)
                .and_then(|rv| rv.as_float_interval(FloatFormat::F32))
            && bx.is_strictly_finite()
            && let Some((x_lo, x_hi)) = bx.finite_range
        {
            let (p_lo, p_hi) = dy_interval_mul_bounds(x_lo, x_hi, c_scale_dy, c_scale_dy);
            let s_lo = p_lo.add_down(c_bias_dy);
            let s_hi = p_hi.add_up(c_bias_dy);
            let (u_fma, eta_fma) = env.fmt.round_error(env.rmode, false);
            let round_err = u_fma
                .mul_up(range_abs_max(s_lo, s_hi))
                .add_up(eta_fma)
                .cap_up(MAX_MANTISSA_BITS);
            *new_exp_tag = Some(ExpRangeTag::AffineOf {
                x_reg: x_reg.clone(),
                scale: c_scale_dy,
                bias: c_bias_dy,
                round_err,
            });
        }
    }

    None
}

/// Tags `ex2.approx[.ftz].f32` when its operand carries `ReducedExpArg`.
pub(super) fn tag_ex2_reduced(
    src: &Operand,
    st: &BlockState,
    fmt: FloatFormat,
    ftz: bool,
    new_exp_tag: &mut Option<ExpRangeTag>,
) {
    if fmt != FloatFormat::F32 {
        return;
    }
    let Operand::Reg(sr) = src else {
        return;
    };
    let Some(ExpRangeTag::ReducedExpArg {
        magic_id,
        x_reg,
        c_hi,
        c_lo,
        r_hw_lo,
        r_hw_hi,
        r_non_min_lo,
        fma_round_err,
        n_lo,
        n_hi,
        ..
    }) = st.exp_tags.get(sr)
    else {
        return;
    };
    let min_norm = FloatFormat::F32.min_pos_normal();
    let input_ftz_err = if ftz && *r_hw_lo < min_norm && *r_hw_hi > min_norm.neg() {
        min_norm
    } else {
        Dy::ZERO
    };
    *new_exp_tag = Some(ExpRangeTag::Ex2Reduced {
        magic_id: *magic_id,
        x_reg: x_reg.clone(),
        c_hi: *c_hi,
        c_lo: *c_lo,
        r_hw_lo: *r_hw_lo,
        r_hw_hi: *r_hw_hi,
        r_non_min_lo: *r_non_min_lo,
        fma_round_err: fma_round_err
            .add_up(input_ftz_err)
            .cap_up(MAX_MANTISSA_BITS),
        n_lo: *n_lo,
        n_hi: *n_hi,
        ex2_ftz: ftz,
    });
}

fn const_sum_envelope(c_sum_lo: Dy, c_sum_hi: Dy, ideal_lo: Dy, ideal_hi: Dy) -> ErrorEnvelope {
    let (ilo, ihi) = if ideal_lo <= ideal_hi {
        (ideal_lo, ideal_hi)
    } else {
        (ideal_hi, ideal_lo)
    };
    let lo = ilo.cap_down(MAX_MANTISSA_BITS);
    let hi = ihi.cap_up(MAX_MANTISSA_BITS);
    let e = dy_abs_diff_up(c_sum_lo, hi)
        .max(dy_abs_diff_up(c_sum_hi, lo))
        .cap_up(MAX_MANTISSA_BITS);
    let min_abs = range_abs_min(lo, hi);
    let max_abs = range_abs_max(lo, hi);
    let (rel, abs) = if min_abs > Dy::ZERO {
        match e.div_up(min_abs) {
            Some(r) => (r, Dy::ZERO),
            None => (Dy::ZERO, e),
        }
    } else {
        (Dy::ZERO, e)
    };
    ErrorEnvelope {
        ideal_lo: lo,
        ideal_hi: hi,
        mag_lo: min_abs,
        mag_hi: max_abs,
        exact_rel: rel,
        exact_abs: abs,
        mag_rel: rel,
        mag_abs: abs,
        max_abs_err: e,
    }
    .tighten()
}

/// Evaluates the exact unrounded real product `ex2_hw(r) * 2^n` when `(a, b)` carry matching
/// `Ex2Reduced` and `Exp2Scale` tags with identical `magic_id`.
///
/// Cancels `-n` against `+n` identically in both interval and `ErrorEnvelope` space, returning
/// the unrounded `FloatInterval` ready for `mul.f32` rounding or `fma.rn.f32` addition + rounding.
pub(super) fn try_eval_range_reduced_exp2_product(
    a: &Operand,
    b: &Operand,
    st: &BlockState,
    ctx: &TransferCtx<'_>,
) -> Option<FloatInterval> {
    let (Operand::Reg(ra), Operand::Reg(rb)) = (a, b) else {
        return None;
    };
    let (
        magic_id,
        x_reg,
        c_hi,
        c_lo,
        r_hw_lo,
        r_hw_hi,
        r_non_min_lo,
        fma_round_err,
        n_lo,
        n_hi,
        ex2_ftz,
    ) = match (st.exp_tags.get(ra), st.exp_tags.get(rb)) {
        (
            Some(ExpRangeTag::Ex2Reduced {
                magic_id: id1,
                x_reg,
                c_hi,
                c_lo,
                r_hw_lo,
                r_hw_hi,
                r_non_min_lo,
                fma_round_err,
                n_lo,
                n_hi,
                ex2_ftz,
            }),
            Some(ExpRangeTag::Exp2Scale { magic_id: id2, .. }),
        )
        | (
            Some(ExpRangeTag::Exp2Scale { magic_id: id2, .. }),
            Some(ExpRangeTag::Ex2Reduced {
                magic_id: id1,
                x_reg,
                c_hi,
                c_lo,
                r_hw_lo,
                r_hw_hi,
                r_non_min_lo,
                fma_round_err,
                n_lo,
                n_hi,
                ex2_ftz,
            }),
        ) if id1 == id2 => (
            *id1,
            x_reg,
            *c_hi,
            *c_lo,
            *r_hw_lo,
            *r_hw_hi,
            *r_non_min_lo,
            *fma_round_err,
            *n_lo,
            *n_hi,
            *ex2_ftz,
        ),
        _ => return None,
    };
    let _ = magic_id;

    let bx = st
        .regs
        .get(x_reg)
        .and_then(|rv| rv.as_float_interval(FloatFormat::F32))?;
    if !bx.is_strictly_finite() {
        return None;
    }
    let (x_lo, x_hi) = bx.finite_range?;

    // Exact outward-rounded dyadic sum `c_sum = c_hi + c_lo` and its SpecBasis ideal target.
    let c_sum_lo = c_hi.add_down(c_lo).cap_down(MAX_MANTISSA_BITS);
    let c_sum_hi = c_hi.add_up(c_lo).cap_up(MAX_MANTISSA_BITS);
    let c_sum_f32_bits = ((c_hi.to_f64_down() + c_lo.to_f64_down()) as f32).to_bits();
    let (ci_lo, ci_hi) = ctx
        .spec_basis
        .as_ref()
        .and_then(|basis| basis.snapped_f32_enclosure(c_sum_f32_bits))
        .unwrap_or((c_sum_lo, c_sum_hi));

    // Exact exponent range `z_hw = r_hw + n = x_hw * (c_hi + c_lo) + delta_fma`.
    let (xc_lo, xc_hi) = dy_interval_mul_bounds(x_lo, x_hi, c_sum_lo, c_sum_hi);
    let z_hw_lo = xc_lo.sub_down(fma_round_err).cap_down(MAX_MANTISSA_BITS);
    let z_hw_hi = xc_hi.add_up(fma_round_err).cap_up(MAX_MANTISSA_BITS);

    // SFU accuracy envelope for `2^n * ex2_hw(r_hw)` relative to `2^(r_hw + n)`:
    // Whenever `r_hw >= -125`, `2^r_hw >= 2^-125` and its 2-ULP neighborhood stays strictly
    // above `min_pos_normal_f32 = 2^-126` (never subnormal / never FTZ-flushed), so the SFU
    // error is purely relative (`alpha_ex2 = 0`).
    let sfu = sfu_envelope(SfuOp::Ex2F32, r_hw_lo, r_hw_hi, ex2_ftz);
    let normal_exp_floor = Dy::from_int(-125);
    let alpha_scaled = if r_hw_lo >= normal_exp_floor {
        Dy::ZERO
    } else if r_non_min_lo.is_some_and(|lo| lo >= normal_exp_floor) {
        Dy::pow2(i64::from(n_lo))
            .mul_up(sfu.abs_err)
            .cap_up(MAX_MANTISSA_BITS)
    } else {
        Dy::pow2(i64::from(n_hi))
            .mul_up(sfu.abs_err)
            .cap_up(MAX_MANTISSA_BITS)
    };

    let ov_exp = Dy::from_int(128);
    let max_f = FloatFormat::F32.max_finite();
    let y_lo_raw = dy_ex2_down(z_hw_lo);
    let mut overflowed_pos = r_hw_hi >= ov_exp || z_hw_hi >= ov_exp;
    let y_hi_raw = if overflowed_pos {
        max_f
    } else if let Some(yh) = dy_ex2_up(z_hw_hi) {
        if yh > max_f {
            overflowed_pos = true;
            max_f
        } else {
            yh
        }
    } else {
        overflowed_pos = true;
        max_f
    };

    // Outward SFU range padding (non-negative clamp since `2^n * ex2 >= 0`).
    let lo_slack = y_lo_raw.mul_up(sfu.rel_err).add_up(alpha_scaled);
    let hi_slack = y_hi_raw.mul_up(sfu.rel_err).add_up(alpha_scaled);
    let y_lo = y_lo_raw
        .sub_down(lo_slack)
        .max(Dy::ZERO)
        .cap_down(MAX_MANTISSA_BITS);
    let y_hi = y_hi_raw.add_up(hi_slack).cap_up(MAX_MANTISSA_BITS);

    let mut out = FloatInterval {
        finite_range: Some((y_lo, y_hi)),
        intrinsic_pos_inf: false,
        intrinsic_neg_inf: false,
        overflow_pos_inf: overflowed_pos,
        overflow_neg_inf: false,
        intrinsic_nan: false,
        overflow_nan: false,
        unbounded_params: bx.unbounded_params.clone(),
        is_neg_sentinel: false,
        ex2_pos_inf_min_ideal_exp: None,
        err: None,
    };

    if let Some(ex) = bx.err {
        let c_env = const_sum_envelope(c_sum_lo, c_sum_hi, ci_lo, ci_hi);
        let z_err = err_mul_unrounded(ex, c_env, false).add_abs_perturbation(fma_round_err);
        let unrounded_err = if overflowed_pos {
            let z_min = Dy::from_int(127).sub_down(z_err.max_abs_err);
            if z_min > Dy::ZERO {
                dy_ex2_up(z_err.max_abs_err).map(|v| {
                    let mu = v.sub_up(Dy::ONE);
                    let ideal_lo = dy_ex2_down(z_err.ideal_lo);
                    let ideal_hi = max_f;
                    out.ex2_pos_inf_min_ideal_exp = Some(z_min);
                    ErrorEnvelope {
                        ideal_lo,
                        ideal_hi,
                        mag_lo: ideal_lo,
                        mag_hi: ideal_hi,
                        exact_rel: mu,
                        exact_abs: Dy::ZERO,
                        mag_rel: mu,
                        mag_abs: Dy::ZERO,
                        max_abs_err: mu.mul_up(ideal_hi),
                    }
                    .tighten()
                })
            } else {
                None
            }
        } else {
            err_ex2_unrounded(z_err, z_hw_hi, false)
        };
        out.err = unrounded_err.map(|e| e.compose_local_error(sfu.rel_err, alpha_scaled));
    }

    out.enforce_invariants();
    Some(out)
}
