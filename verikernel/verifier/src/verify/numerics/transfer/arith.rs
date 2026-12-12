//! Floating-point arithmetic, transcendental/SFU, conversion, bitwise float idiom,
//! and online-softmax algebraic transfer functions.

use super::int_range::{eval_int_operand, int_width_bounds};
use super::{
    FloatOpEnv, TransferCtx, eval_float_operand, eval_operand_reg_val, inst_round_mode,
    min_nonzero_for, min_pos_normal_for, wrap_float_reg,
};
use crate::hw_numerics::{Dy, FloatFormat, FloatRoundMode, MAX_MANTISSA_BITS, SfuOp, sfu_envelope};
use crate::ptx::ast::{Operand, PtxInst};
use crate::spec::SpecDType;
use crate::verify::numerics::domain::{
    BlockState, FloatInterval, RegVal, SoftmaxTag, dy_ex2_down, dy_ex2_up, dy_lg2_down, dy_lg2_up,
    dy_tanh_down, dy_tanh_up, join_finite_ranges, range_abs_max, range_abs_min,
    score_leaves_and_masks, widen_sentinel_neg, widen_sentinel_pos,
};
use std::collections::BTreeSet;

fn reg_float_est<'a>(st: &'a BlockState, reg: &str, fmt: FloatFormat) -> Option<&'a FloatInterval> {
    match (fmt, st.regs.get(reg)?) {
        (
            FloatFormat::F32,
            RegVal::Scalar {
                fmt: FloatFormat::F32,
                est,
            },
        ) => Some(est),
        (
            FloatFormat::F64,
            RegVal::Scalar {
                fmt: FloatFormat::F64,
                est,
            },
        ) => Some(est),
        (
            FloatFormat::F16,
            RegVal::Packed {
                dtype: SpecDType::F16,
                est,
            },
        ) => Some(est),
        (
            FloatFormat::Bf16,
            RegVal::Packed {
                dtype: SpecDType::Bf16,
                est,
            },
        ) => Some(est),
        _ => None,
    }
}

pub(super) fn transfer_cvt(inst: &PtxInst, st: &BlockState, ctx: &TransferCtx<'_>) -> RegVal {
    let dtypes: Vec<&str> = inst
        .modifiers
        .iter()
        .map(String::as_str)
        .filter(|m| {
            matches!(
                *m,
                "f16"
                    | "f16x2"
                    | "bf16"
                    | "bf16x2"
                    | "f32"
                    | "f64"
                    | "u8"
                    | "u16"
                    | "u32"
                    | "u64"
                    | "s8"
                    | "s16"
                    | "s32"
                    | "s64"
                    | "e4m3"
                    | "e4m3x2"
                    | "e2m1"
                    | "e2m1x2"
                    | "ue4m3"
                    | "ue8m0"
                    | "ue8m0x2"
            )
        })
        .collect();
    let (Some(&dst_ty), Some(&src_ty), Some(src)) =
        (dtypes.first(), dtypes.get(1), inst.operands.get(1))
    else {
        return RegVal::Unknown;
    };
    let satfinite = inst.has_modifier("satfinite");
    let sat = inst.has_modifier("sat");
    let ftz = inst.has_modifier("ftz");
    let rmode = inst_round_mode(inst);

    // 3-operand packed narrowing conversions (`cvt.rn.{bf16x2,f16x2,e2m1x2,e4m3x2,ue8m0x2}.f32 d, hi, lo`).
    if matches!(dst_ty, "bf16x2" | "f16x2" | "e2m1x2" | "e4m3x2" | "ue8m0x2")
        && let Some(src2) = inst.operands.get(2)
    {
        if src_ty != "f32" {
            return RegVal::Unknown;
        }
        let ba = eval_float_operand(src, FloatFormat::F32, st);
        let bb = eval_float_operand(src2, FloatFormat::F32, st);
        let (dst_fmt, dst_spec_dt) = match dst_ty {
            "bf16x2" => (FloatFormat::Bf16, SpecDType::Bf16),
            "f16x2" => (FloatFormat::F16, SpecDType::F16),
            "e2m1x2" => (FloatFormat::E2m1, SpecDType::E2m1x2),
            "e4m3x2" => (FloatFormat::E4m3, SpecDType::E4m3),
            "ue8m0x2" => (FloatFormat::Ue8m0, SpecDType::Ue8m0),
            _ => return RegVal::Unknown,
        };
        let ra = ba.round_to_format(dst_fmt, rmode, ftz, satfinite);
        let rb = bb.round_to_format(dst_fmt, rmode, ftz, satfinite);
        let joined = FloatInterval::join(&ra, &rb);
        return RegVal::Packed {
            dtype: dst_spec_dt,
            est: joined,
        };
    }

    // Integer-to-float conversion (`cvt.rn.{f32,f64,f16,bf16}.{s8,u8,s16,u16,s32,u32,s64,u64}`).
    if let Some(width_range) = int_width_bounds(src_ty) {
        let Some(dst_fmt) = ptx_ty_to_float_format(dst_ty) else {
            return RegVal::Unknown;
        };
        // Widen to the full source bit-width on any wraparound (never clamp).
        let ir = match eval_int_operand(src, st, ctx) {
            Some(r) if r.lo >= width_range.lo && r.hi <= width_range.hi => r,
            _ => width_range,
        };
        let lo_dy = Dy::normalize(ir.lo, 0).cap_down(MAX_MANTISSA_BITS);
        let hi_dy = Dy::normalize(ir.hi, 0).cap_up(MAX_MANTISSA_BITS);
        let mut est = FloatInterval::finite_interval(lo_dy, hi_dy);
        if sat {
            est = apply_cvt_sat(est);
        }
        let res = est.round_to_format(dst_fmt, rmode, ftz, satfinite);
        return wrap_cvt_dst(dst_ty, dst_fmt, res);
    }

    // Float-to-float or quantized-to-float conversion: require an exact source `RegVal` match.
    let src_est = match (src_ty, eval_operand_reg_val(src, st)) {
        (
            "f32",
            RegVal::Scalar {
                fmt: FloatFormat::F32,
                est,
            },
        ) => est,
        (
            "f64",
            RegVal::Scalar {
                fmt: FloatFormat::F64,
                est,
            },
        ) => est,
        (
            "bf16" | "bf16x2",
            RegVal::Packed {
                dtype: SpecDType::Bf16,
                est,
            },
        ) => est,
        (
            "f16" | "f16x2",
            RegVal::Packed {
                dtype: SpecDType::F16,
                est,
            },
        ) => est,
        (
            "e4m3" | "e4m3x2",
            RegVal::Packed {
                dtype: SpecDType::E4m3,
                est,
            },
        ) => est,
        (
            "e2m1" | "e2m1x2",
            RegVal::Packed {
                dtype: SpecDType::E2m1x2,
                est,
            },
        ) => est,
        (
            "ue4m3",
            RegVal::Packed {
                dtype: SpecDType::Ue4m3,
                est,
            },
        ) => est,
        (
            "ue8m0" | "ue8m0x2",
            RegVal::Packed {
                dtype: SpecDType::Ue8m0,
                est,
            },
        ) => est,
        _ => return RegVal::Unknown,
    };

    let rounds_to_int = inst
        .modifiers
        .iter()
        .any(|m| matches!(m.as_str(), "rni" | "rmi" | "rpi" | "rzi"));

    // `cvt.sat.f32.f32` (without integer rounding): clamps to `[0.0, 1.0]` with `NaN -> 0.0`.
    if sat && !rounds_to_int && dst_ty == "f32" && src_ty == "f32" {
        return RegVal::Scalar {
            fmt: FloatFormat::F32,
            est: apply_cvt_sat(src_est),
        };
    }

    let Some(dst_fmt) = ptx_ty_to_float_format(dst_ty) else {
        return RegVal::Unknown;
    };
    // Every finite `ue8m0` power of two (`2^-127..=2^127`) is represented exactly in `bf16`.
    let exact_ue8m0_to_bf16 =
        matches!(src_ty, "ue8m0" | "ue8m0x2") && matches!(dst_ty, "bf16" | "bf16x2");
    let widens = exact_ue8m0_to_bf16
        || (dst_ty == "f64" && matches!(src_ty, "f16" | "bf16" | "f32" | "f64"))
        || (dst_ty == "f32" && matches!(src_ty, "f16" | "bf16" | "f32"));
    let res = if widens && !sat && !ftz && !rounds_to_int {
        src_est
    } else {
        let mut v = if rounds_to_int {
            widen_float_round_to_int(src_est)
        } else {
            src_est
        };
        if sat {
            v = apply_cvt_sat(v);
        }
        v.round_to_format(dst_fmt, rmode, ftz, satfinite)
    };
    wrap_cvt_dst(dst_ty, dst_fmt, res)
}

/// Outwardly widens a floating-point interval across integer rounding (`rni`/`rmi`/`rpi`/`rzi`)
/// while preserving the sign boundary at `0.0`.
fn widen_float_round_to_int(mut b: FloatInterval) -> FloatInterval {
    if let Some((lo, hi)) = b.finite_range {
        let lo_out = if lo >= Dy::ZERO {
            lo.sub_down(Dy::ONE).max(Dy::ZERO)
        } else {
            lo.sub_down(Dy::ONE)
        };
        let hi_out = if hi <= Dy::ZERO {
            hi.add_up(Dy::ONE).min(Dy::ZERO)
        } else {
            hi.add_up(Dy::ONE)
        };
        b.finite_range = Some((lo_out, hi_out));
    }
    b
}

fn wrap_cvt_dst(dst_ty: &str, dst_fmt: FloatFormat, est: FloatInterval) -> RegVal {
    if let Some(dst_spec_dt) = ptx_narrow_packed_dtype(dst_ty) {
        RegVal::Packed {
            dtype: dst_spec_dt,
            est,
        }
    } else {
        wrap_float_reg(dst_fmt, est)
    }
}

fn apply_cvt_sat(b: FloatInterval) -> FloatInterval {
    // PTX `cvt.sat`: maps `NaN -> 0.0`, `x < 0 -> 0.0`, `x > 1 -> 1.0`.
    let mut lo = Dy::ZERO;
    let mut hi = Dy::ONE;
    if b.not_nan() {
        let raw_lo = if b.may_neg_inf() {
            Dy::ZERO
        } else {
            b.finite_range
                .map_or(Dy::ONE, |(l, _)| l.clamp(Dy::ZERO, Dy::ONE))
        };
        let raw_hi = if b.may_pos_inf() {
            Dy::ONE
        } else {
            b.finite_range
                .map_or(Dy::ZERO, |(_, h)| h.clamp(Dy::ZERO, Dy::ONE))
        };
        lo = raw_lo;
        hi = raw_hi.max(raw_lo);
    }
    FloatInterval::finite_interval(lo, hi)
}

fn ptx_ty_to_float_format(ty: &str) -> Option<FloatFormat> {
    match ty {
        "f64" => Some(FloatFormat::F64),
        "f32" => Some(FloatFormat::F32),
        "bf16" | "bf16x2" => Some(FloatFormat::Bf16),
        "f16" | "f16x2" => Some(FloatFormat::F16),
        "e4m3" | "e4m3x2" => Some(FloatFormat::E4m3),
        "e2m1" | "e2m1x2" => Some(FloatFormat::E2m1),
        "ue4m3" => Some(FloatFormat::Ue4m3),
        "ue8m0" | "ue8m0x2" => Some(FloatFormat::Ue8m0),
        _ => None,
    }
}

fn ptx_narrow_packed_dtype(ty: &str) -> Option<SpecDType> {
    match ty {
        "bf16" | "bf16x2" => Some(SpecDType::Bf16),
        "f16" | "f16x2" => Some(SpecDType::F16),
        "e4m3" | "e4m3x2" => Some(SpecDType::E4m3),
        "e2m1" | "e2m1x2" => Some(SpecDType::E2m1x2),
        "ue4m3" => Some(SpecDType::Ue4m3),
        "ue8m0" | "ue8m0x2" => Some(SpecDType::Ue8m0),
        _ => None,
    }
}

fn abs_interval(b: FloatInterval) -> FloatInterval {
    let finite_range = b
        .finite_range
        .map(|(lo, hi)| (range_abs_min(lo, hi), range_abs_max(lo, hi)));
    let mut out = FloatInterval {
        finite_range,
        intrinsic_pos_inf: b.intrinsic_pos_inf || b.intrinsic_neg_inf,
        intrinsic_neg_inf: false,
        overflow_pos_inf: b.overflow_pos_inf || b.overflow_neg_inf,
        overflow_neg_inf: false,
        intrinsic_nan: b.intrinsic_nan,
        overflow_nan: b.overflow_nan,
        unbounded_params: b.unbounded_params,
        is_neg_sentinel: false,
    };
    out.enforce_invariants();
    out
}

fn neg_interval(b: FloatInterval) -> FloatInterval {
    let finite_range = b.finite_range.map(|(lo, hi)| (hi.neg(), lo.neg()));
    let mut out = FloatInterval {
        finite_range,
        intrinsic_pos_inf: b.intrinsic_neg_inf,
        intrinsic_neg_inf: b.intrinsic_pos_inf,
        overflow_pos_inf: b.overflow_neg_inf,
        overflow_neg_inf: b.overflow_pos_inf,
        intrinsic_nan: b.intrinsic_nan,
        overflow_nan: b.overflow_nan,
        unbounded_params: b.unbounded_params,
        is_neg_sentinel: false,
    };
    out.enforce_invariants();
    out
}

pub(super) fn transfer_copysign(
    inst: &PtxInst,
    st: &BlockState,
    fmt: FloatFormat,
) -> FloatInterval {
    let (Some(a), Some(b)) = (inst.operands.get(1), inst.operands.get(2)) else {
        return FloatInterval::unknown();
    };
    let ba = eval_float_operand(a, fmt, st);
    let bb = eval_float_operand(b, fmt, st);
    let sign_pos = ba.pos_lb(min_pos_normal_for(inst)).is_some();
    let sign_neg =
        ba.not_nan() && !ba.may_pos_inf() && ba.finite_range.is_none_or(|(_, hi)| hi < Dy::ZERO);
    let b_int_inf = bb.intrinsic_pos_inf || bb.intrinsic_neg_inf;
    let b_ov_inf = bb.overflow_pos_inf || bb.overflow_neg_inf;
    let (finite_range, intrinsic_pos_inf, intrinsic_neg_inf, overflow_pos_inf, overflow_neg_inf) =
        if sign_pos {
            let r = bb
                .finite_range
                .map(|(lo, hi)| (range_abs_min(lo, hi), range_abs_max(lo, hi)));
            (r, b_int_inf, false, b_ov_inf, false)
        } else if sign_neg {
            let r = bb
                .finite_range
                .map(|(lo, hi)| (range_abs_max(lo, hi).neg(), range_abs_min(lo, hi).neg()));
            (r, false, b_int_inf, false, b_ov_inf)
        } else {
            let r = bb.finite_range.map(|(lo, hi)| {
                let m = range_abs_max(lo, hi);
                (m.neg(), m)
            });
            (r, b_int_inf, b_int_inf, b_ov_inf, b_ov_inf)
        };
    let mut out = FloatInterval {
        finite_range,
        intrinsic_pos_inf,
        intrinsic_neg_inf,
        overflow_pos_inf,
        overflow_neg_inf,
        intrinsic_nan: bb.intrinsic_nan,
        overflow_nan: bb.overflow_nan,
        unbounded_params: bb.unbounded_params,
        is_neg_sentinel: false,
    };
    out.enforce_invariants();
    out
}

pub(super) fn transfer_abs(inst: &PtxInst, st: &BlockState, fmt: FloatFormat) -> FloatInterval {
    let Some(src) = inst.operands.get(1) else {
        return FloatInterval::unknown();
    };
    abs_interval(eval_float_operand(src, fmt, st))
}

pub(super) fn transfer_neg(inst: &PtxInst, st: &BlockState, fmt: FloatFormat) -> FloatInterval {
    let Some(src) = inst.operands.get(1) else {
        return FloatInterval::unknown();
    };
    neg_interval(eval_float_operand(src, fmt, st))
}

pub(super) fn transfer_minmax(
    inst: &PtxInst,
    st: &BlockState,
    fmt: FloatFormat,
    is_max: bool,
) -> FloatInterval {
    let (Some(a), Some(b)) = (inst.operands.get(1), inst.operands.get(2)) else {
        return FloatInterval::unknown();
    };
    let ba = eval_float_operand(a, fmt, st);
    let bb = eval_float_operand(b, fmt, st);
    let nan_prop = inst.has_modifier("NaN");
    eval_minmax_est(&ba, &bb, is_max, nan_prop)
}

pub(in super::super) fn eval_minmax_est(
    ba: &FloatInterval,
    bb: &FloatInterval,
    is_max: bool,
    nan_prop: bool,
) -> FloatInterval {
    let unbounded_params: BTreeSet<String> = ba
        .unbounded_params
        .union(&bb.unbounded_params)
        .cloned()
        .collect();
    let (intrinsic_nan, overflow_nan) = if nan_prop {
        (
            ba.intrinsic_nan || bb.intrinsic_nan,
            ba.overflow_nan || bb.overflow_nan,
        )
    } else if ba.may_be_nan() && bb.may_be_nan() {
        (
            ba.intrinsic_nan || bb.intrinsic_nan,
            !(ba.intrinsic_nan || bb.intrinsic_nan),
        )
    } else {
        // IEEE-754 `maxNum`/`minNum` without `.NaN`: returns the non-NaN operand if the other is NaN.
        (false, false)
    };

    let pair_range = match (ba.finite_range, bb.finite_range) {
        (Some((alo, ahi)), Some((blo, bhi))) => {
            if is_max {
                let lo = match (ba.may_neg_inf(), bb.may_neg_inf()) {
                    (true, true) => alo.min(blo),
                    (true, false) => blo,
                    (false, true) => alo,
                    (false, false) => alo.max(blo),
                };
                let hi = ahi.max(bhi);
                Some((lo, hi))
            } else {
                let lo = alo.min(blo);
                let hi = match (ba.may_pos_inf(), bb.may_pos_inf()) {
                    (true, true) => ahi.max(bhi),
                    (true, false) => bhi,
                    (false, true) => ahi,
                    (false, false) => ahi.min(bhi),
                };
                Some((lo, hi))
            }
        }
        (Some(ra), None) => {
            if is_max {
                if bb.may_neg_inf() { Some(ra) } else { None }
            } else if bb.may_pos_inf() {
                Some(ra)
            } else {
                None
            }
        }
        (None, Some(rb)) => {
            if is_max {
                if ba.may_neg_inf() { Some(rb) } else { None }
            } else if ba.may_pos_inf() {
                Some(rb)
            } else {
                None
            }
        }
        (None, None) => None,
    };

    let (mut intrinsic_pos_inf, mut overflow_pos_inf, mut intrinsic_neg_inf, mut overflow_neg_inf) =
        if is_max {
            let ipi = ba.intrinsic_pos_inf || bb.intrinsic_pos_inf;
            let opi = ba.overflow_pos_inf || bb.overflow_pos_inf;
            let ini = ba.intrinsic_neg_inf && bb.intrinsic_neg_inf;
            let oni = (ba.may_neg_inf() && bb.may_neg_inf()) && !ini;
            (ipi, opi, ini, oni)
        } else {
            let ipi = ba.intrinsic_pos_inf && bb.intrinsic_pos_inf;
            let opi = (ba.may_pos_inf() && bb.may_pos_inf()) && !ipi;
            let ini = ba.intrinsic_neg_inf || bb.intrinsic_neg_inf;
            let oni = ba.overflow_neg_inf || bb.overflow_neg_inf;
            (ipi, opi, ini, oni)
        };
    let mut finite_range = pair_range;

    // When `!nan_prop` and one operand may be NaN while the other is non-NaN, `maxNum(a, NaN) == a`,
    // so union the non-NaN operand's full range into the output, preserving intrinsic vs overflow tier.
    if !nan_prop && bb.may_be_nan() && !ba.may_be_nan() {
        finite_range = join_finite_ranges(finite_range, ba.finite_range);
        if bb.intrinsic_nan {
            intrinsic_pos_inf |= ba.intrinsic_pos_inf;
            intrinsic_neg_inf |= ba.intrinsic_neg_inf;
            overflow_pos_inf |= ba.overflow_pos_inf;
            overflow_neg_inf |= ba.overflow_neg_inf;
        } else {
            overflow_pos_inf |= ba.may_pos_inf();
            overflow_neg_inf |= ba.may_neg_inf();
        }
    }
    if !nan_prop && ba.may_be_nan() && !bb.may_be_nan() {
        finite_range = join_finite_ranges(finite_range, bb.finite_range);
        if ba.intrinsic_nan {
            intrinsic_pos_inf |= bb.intrinsic_pos_inf;
            intrinsic_neg_inf |= bb.intrinsic_neg_inf;
            overflow_pos_inf |= bb.overflow_pos_inf;
            overflow_neg_inf |= bb.overflow_neg_inf;
        } else {
            overflow_pos_inf |= bb.may_pos_inf();
            overflow_neg_inf |= bb.may_neg_inf();
        }
    }

    let not_nan = !intrinsic_nan && !overflow_nan;
    let mut out = FloatInterval {
        finite_range,
        intrinsic_pos_inf,
        intrinsic_neg_inf,
        overflow_pos_inf,
        overflow_neg_inf,
        intrinsic_nan,
        overflow_nan,
        unbounded_params,
        is_neg_sentinel: is_max && not_nan && (ba.is_neg_sentinel || bb.is_neg_sentinel),
    };
    out.enforce_invariants();
    out
}

pub(super) fn transfer_max(
    inst: &PtxInst,
    st: &BlockState,
    fmt: FloatFormat,
    new_tag: &mut Option<SoftmaxTag>,
) -> FloatInterval {
    let (Some(a), Some(b)) = (inst.operands.get(1), inst.operands.get(2)) else {
        return FloatInterval::unknown();
    };
    let ba = eval_float_operand(a, fmt, st);
    let bb = eval_float_operand(b, fmt, st);
    let nan_prop = inst.has_modifier("NaN");
    let tag_allowed =
        !ba.intrinsic_nan && !bb.intrinsic_nan && (!nan_prop || (ba.not_nan() && bb.not_nan()));
    if tag_allowed && let (Operand::Reg(ra), Operand::Reg(rb)) = (a, b) {
        let score_lo_of = |est: &FloatInterval| -> Option<Dy> {
            if est.may_neg_inf() || est.may_be_nan() {
                None
            } else {
                est.finite_range.map(|(lo, _)| lo)
            }
        };
        if let Some(SoftmaxTag::ShflBfly { src_reg, xor_mask }) = st.tags.get(rb)
            && src_reg == ra
        {
            let (leaf_scores, mut shfl_masks) = score_leaves_and_masks(ra, &st.tags);
            shfl_masks.insert(*xor_mask);
            *new_tag = Some(SoftmaxTag::TileMax {
                leaf_scores,
                shfl_masks,
            });
        } else if let Some(SoftmaxTag::ShflBfly { src_reg, xor_mask }) = st.tags.get(ra)
            && src_reg == rb
        {
            let (leaf_scores, mut shfl_masks) = score_leaves_and_masks(rb, &st.tags);
            shfl_masks.insert(*xor_mask);
            *new_tag = Some(SoftmaxTag::TileMax {
                leaf_scores,
                shfl_masks,
            });
        } else if ba.is_neg_sentinel && !bb.is_neg_sentinel {
            let (req_scores, req_masks) = score_leaves_and_masks(rb, &st.tags);
            *new_tag = Some(SoftmaxTag::MaxOf {
                m_old: Some(ra.clone()),
                live_scores: req_scores.clone(),
                required_scores: req_scores,
                required_shfl_masks: req_masks,
                score_lo: score_lo_of(&bb),
            });
        } else if bb.is_neg_sentinel && !ba.is_neg_sentinel {
            let (req_scores, req_masks) = score_leaves_and_masks(ra, &st.tags);
            *new_tag = Some(SoftmaxTag::MaxOf {
                m_old: Some(rb.clone()),
                live_scores: req_scores.clone(),
                required_scores: req_scores,
                required_shfl_masks: req_masks,
                score_lo: score_lo_of(&ba),
            });
        } else if !ba.is_neg_sentinel && !bb.is_neg_sentinel {
            let (mut leaf_scores, mut shfl_masks) = score_leaves_and_masks(ra, &st.tags);
            let (lb_scores, lb_masks) = score_leaves_and_masks(rb, &st.tags);
            leaf_scores.extend(lb_scores);
            shfl_masks.extend(lb_masks);
            *new_tag = Some(SoftmaxTag::TileMax {
                leaf_scores,
                shfl_masks,
            });
        } else {
            let (req_scores, req_masks) = score_leaves_and_masks(rb, &st.tags);
            *new_tag = Some(SoftmaxTag::MaxOf {
                m_old: Some(ra.clone()),
                live_scores: req_scores.clone(),
                required_scores: req_scores,
                required_shfl_masks: req_masks,
                score_lo: score_lo_of(&bb),
            });
        }
    }
    eval_minmax_est(&ba, &bb, true, nan_prop)
}

pub(super) fn transfer_sub(
    inst: &PtxInst,
    st: &BlockState,
    env: FloatOpEnv,
    new_tag: &mut Option<SoftmaxTag>,
) -> FloatInterval {
    let (Some(a), Some(b)) = (inst.operands.get(1), inst.operands.get(2)) else {
        return FloatInterval::unknown();
    };
    let mut is_nonpos_diff = false;
    if let (Operand::Reg(ra), Operand::Reg(rb)) = (a, b) {
        match st.tags.get(rb) {
            Some(SoftmaxTag::MaxOf {
                m_old, live_scores, ..
            }) => {
                if m_old.as_deref() == Some(ra.as_str()) {
                    *new_tag = Some(SoftmaxTag::AlphaDiff { m_new: rb.clone() });
                    is_nonpos_diff = true;
                } else if live_scores.contains(ra) {
                    *new_tag = Some(SoftmaxTag::ProbDiff {
                        m_new: rb.clone(),
                        score: ra.clone(),
                    });
                    is_nonpos_diff = true;
                }
            }
            Some(SoftmaxTag::TileMax { leaf_scores, .. }) if leaf_scores.contains(ra) => {
                *new_tag = Some(SoftmaxTag::ProbDiff {
                    m_new: rb.clone(),
                    score: ra.clone(),
                });
                is_nonpos_diff = true;
            }
            _ => {}
        }
    }
    if a == b {
        let ba = eval_float_operand(a, env.fmt, st);
        if ba.is_strictly_finite() {
            return FloatInterval::finite_interval(Dy::ZERO, Dy::ZERO);
        }
    }
    let ba = eval_float_operand(a, env.fmt, st);
    let bb = eval_float_operand(b, env.fmt, st);
    let mut res = eval_add_est(&ba, &neg_interval(bb), env.fmt, env.rmode, env.ftz);
    if is_nonpos_diff && res.not_nan() {
        // `m_old <= m_new` and `score <= m_new` by definition of `m_new = max(m_old, score)`.
        res.intrinsic_pos_inf = false;
        res.overflow_pos_inf = false;
        if let Some((lo, hi)) = res.finite_range {
            res.finite_range = Some((lo.min(Dy::ZERO), hi.min(Dy::ZERO)));
        }
    }
    res
}

pub(super) fn eval_real_add_unrounded(a: &FloatInterval, b: &FloatInterval) -> FloatInterval {
    let unbounded_params: BTreeSet<String> = a
        .unbounded_params
        .union(&b.unbounded_params)
        .cloned()
        .collect();
    let mut out = FloatInterval {
        finite_range: None,
        intrinsic_pos_inf: false,
        intrinsic_neg_inf: false,
        overflow_pos_inf: false,
        overflow_neg_inf: false,
        intrinsic_nan: a.intrinsic_nan || b.intrinsic_nan,
        overflow_nan: a.overflow_nan || b.overflow_nan,
        unbounded_params,
        is_neg_sentinel: false,
    };

    if (a.intrinsic_pos_inf && b.intrinsic_neg_inf) || (a.intrinsic_neg_inf && b.intrinsic_pos_inf)
    {
        out.intrinsic_nan = true;
    } else if (a.may_pos_inf() && b.may_neg_inf()) || (a.may_neg_inf() && b.may_pos_inf()) {
        out.mark_overflow_nan();
    }

    if (a.intrinsic_pos_inf && (b.finite_range.is_some() || b.may_pos_inf()))
        || (b.intrinsic_pos_inf && (a.finite_range.is_some() || a.may_pos_inf()))
    {
        out.intrinsic_pos_inf = true;
    } else if (a.overflow_pos_inf && (b.finite_range.is_some() || b.may_pos_inf()))
        || (b.overflow_pos_inf && (a.finite_range.is_some() || a.may_pos_inf()))
    {
        out.mark_overflow_pos_inf();
    }

    if (a.intrinsic_neg_inf && (b.finite_range.is_some() || b.may_neg_inf()))
        || (b.intrinsic_neg_inf && (a.finite_range.is_some() || a.may_neg_inf()))
    {
        out.intrinsic_neg_inf = true;
    } else if (a.overflow_neg_inf && (b.finite_range.is_some() || b.may_neg_inf()))
        || (b.overflow_neg_inf && (a.finite_range.is_some() || a.may_neg_inf()))
    {
        out.mark_overflow_neg_inf();
    }

    if let (Some((alo, ahi)), Some((blo, bhi))) = (a.finite_range, b.finite_range) {
        out.finite_range = Some((alo.add_down(blo), ahi.add_up(bhi)));
    }
    out.enforce_invariants();
    out
}

fn eval_add_est(
    a: &FloatInterval,
    b: &FloatInterval,
    fmt: FloatFormat,
    rmode: FloatRoundMode,
    ftz: bool,
) -> FloatInterval {
    eval_real_add_unrounded(a, b).round_to_format(fmt, rmode, ftz, false)
}

pub(super) fn transfer_add(
    inst: &PtxInst,
    st: &BlockState,
    env: FloatOpEnv,
    ctx: &TransferCtx<'_>,
    new_tag: &mut Option<SoftmaxTag>,
) -> FloatInterval {
    let (Some(a), Some(b)) = (inst.operands.get(1), inst.operands.get(2)) else {
        return FloatInterval::unknown();
    };
    let ba = eval_float_operand(a, env.fmt, st);
    let bb = eval_float_operand(b, env.fmt, st);

    if let Some(sb) = try_online_softmax_denom_add(a, b, &ba, &bb, st, ctx, env) {
        return sb;
    }

    if let (Operand::Reg(ra), Operand::Reg(rb)) = (a, b) {
        if let (
            Some(SoftmaxTag::Prob {
                m_new,
                covered_scores,
                covered_shfl_masks,
            }),
            Some(SoftmaxTag::ShflBfly { src_reg, xor_mask }),
        ) = (st.tags.get(ra), st.tags.get(rb))
            && src_reg == ra
        {
            let mut masks = covered_shfl_masks.clone();
            masks.insert(*xor_mask);
            *new_tag = Some(SoftmaxTag::Prob {
                m_new: m_new.clone(),
                covered_scores: covered_scores.clone(),
                covered_shfl_masks: masks,
            });
        } else if let (
            Some(SoftmaxTag::ShflBfly { src_reg, xor_mask }),
            Some(SoftmaxTag::Prob {
                m_new,
                covered_scores,
                covered_shfl_masks,
            }),
        ) = (st.tags.get(ra), st.tags.get(rb))
            && src_reg == rb
        {
            let mut masks = covered_shfl_masks.clone();
            masks.insert(*xor_mask);
            *new_tag = Some(SoftmaxTag::Prob {
                m_new: m_new.clone(),
                covered_scores: covered_scores.clone(),
                covered_shfl_masks: masks,
            });
        } else if let (
            Some(SoftmaxTag::Prob {
                m_new: ma,
                covered_scores: sa,
                covered_shfl_masks: msk_a,
            }),
            Some(SoftmaxTag::Prob {
                m_new: mb,
                covered_scores: sb,
                covered_shfl_masks: msk_b,
            }),
        ) = (st.tags.get(ra), st.tags.get(rb))
            && ma == mb
        {
            let mut scores = sa.clone();
            scores.extend(sb.iter().cloned());
            let masks: BTreeSet<u32> = msk_a.intersection(msk_b).copied().collect();
            *new_tag = Some(SoftmaxTag::Prob {
                m_new: ma.clone(),
                covered_scores: scores,
                covered_shfl_masks: masks,
            });
        }
    }

    let mut res = eval_add_est(&ba, &bb, env.fmt, env.rmode, env.ftz);
    // Single-pass row softmax: once `Prob` covers every leaf and butterfly mask of a finite
    // `TileMax`, at least one element attains the maximum (`ex2(0) == 1.0`), so `sum >= 1.0`.
    if let Some(SoftmaxTag::Prob {
        m_new,
        covered_scores,
        covered_shfl_masks,
    }) = new_tag.as_ref()
        && let Some(SoftmaxTag::TileMax {
            leaf_scores,
            shfl_masks,
        }) = st.tags.get(m_new)
        && covered_scores == leaf_scores
        && shfl_masks.is_subset(covered_shfl_masks)
        && reg_float_est(st, m_new, env.fmt).is_some_and(FloatInterval::is_strictly_finite)
        && !res.intrinsic_nan
    {
        let hi = res.finite_range.map_or(Dy::ONE, |(_, h)| h.max(Dy::ONE));
        res.finite_range = Some((Dy::ONE, hi));
        res.intrinsic_neg_inf = false;
        res.overflow_neg_inf = false;
    }
    res
}

pub(in super::super) fn eval_real_mul_unrounded(
    a_op: &Operand,
    b_op: &Operand,
    a: &FloatInterval,
    b: &FloatInterval,
) -> FloatInterval {
    if a_op == b_op {
        let intrinsic_pos_inf = a.intrinsic_pos_inf || a.intrinsic_neg_inf;
        let overflow_pos_inf = !intrinsic_pos_inf && (a.overflow_pos_inf || a.overflow_neg_inf);
        let mut out = FloatInterval {
            finite_range: a.finite_range.map(|(lo, hi)| {
                let mn = range_abs_min(lo, hi);
                let mx = range_abs_max(lo, hi);
                (mn.mul_down(mn), mx.mul_up(mx))
            }),
            intrinsic_pos_inf,
            intrinsic_neg_inf: false,
            overflow_pos_inf,
            overflow_neg_inf: false,
            intrinsic_nan: a.intrinsic_nan,
            overflow_nan: a.overflow_nan,
            unbounded_params: a.unbounded_params.clone(),
            is_neg_sentinel: false,
        };
        out.enforce_invariants();
        return out;
    }

    let unbounded_params: BTreeSet<String> = a
        .unbounded_params
        .union(&b.unbounded_params)
        .cloned()
        .collect();
    let mut out = FloatInterval {
        finite_range: None,
        intrinsic_pos_inf: false,
        intrinsic_neg_inf: false,
        overflow_pos_inf: false,
        overflow_neg_inf: false,
        intrinsic_nan: a.intrinsic_nan || b.intrinsic_nan,
        overflow_nan: a.overflow_nan || b.overflow_nan,
        unbounded_params,
        is_neg_sentinel: false,
    };

    if (a.may_intrinsic_inf() && b.may_be_zero()) || (b.may_intrinsic_inf() && a.may_be_zero()) {
        out.intrinsic_nan = true;
    } else if ((a.may_pos_inf() || a.may_neg_inf()) && b.may_be_zero())
        || ((b.may_pos_inf() || b.may_neg_inf()) && a.may_be_zero())
    {
        out.mark_overflow_nan();
    }

    let a_has_pos = a.may_pos_inf() || a.finite_range.is_some_and(|(_, hi)| hi > Dy::ZERO);
    let a_has_neg = a.may_neg_inf() || a.finite_range.is_some_and(|(lo, _)| lo < Dy::ZERO);
    let b_has_pos = b.may_pos_inf() || b.finite_range.is_some_and(|(_, hi)| hi > Dy::ZERO);
    let b_has_neg = b.may_neg_inf() || b.finite_range.is_some_and(|(lo, _)| lo < Dy::ZERO);

    if (a.intrinsic_pos_inf && b_has_pos)
        || (a.intrinsic_neg_inf && b_has_neg)
        || (b.intrinsic_pos_inf && a_has_pos)
        || (b.intrinsic_neg_inf && a_has_neg)
    {
        out.intrinsic_pos_inf = true;
    } else if (a.overflow_pos_inf && b_has_pos)
        || (a.overflow_neg_inf && b_has_neg)
        || (b.overflow_pos_inf && a_has_pos)
        || (b.overflow_neg_inf && a_has_neg)
    {
        out.mark_overflow_pos_inf();
    }

    if (a.intrinsic_pos_inf && b_has_neg)
        || (a.intrinsic_neg_inf && b_has_pos)
        || (b.intrinsic_pos_inf && a_has_neg)
        || (b.intrinsic_neg_inf && a_has_pos)
    {
        out.intrinsic_neg_inf = true;
    } else if (a.overflow_pos_inf && b_has_neg)
        || (a.overflow_neg_inf && b_has_pos)
        || (b.overflow_pos_inf && a_has_neg)
        || (b.overflow_neg_inf && a_has_pos)
    {
        out.mark_overflow_neg_inf();
    }

    if let (Some((alo, ahi)), Some((blo, bhi))) = (a.finite_range, b.finite_range) {
        let p_lo = [
            alo.mul_down(blo),
            alo.mul_down(bhi),
            ahi.mul_down(blo),
            ahi.mul_down(bhi),
        ]
        .into_iter()
        .min()
        .unwrap_or(Dy::ZERO);
        let p_hi = [
            alo.mul_up(blo),
            alo.mul_up(bhi),
            ahi.mul_up(blo),
            ahi.mul_up(bhi),
        ]
        .into_iter()
        .max()
        .unwrap_or(Dy::ZERO);
        out.finite_range = Some((p_lo, p_hi));
    }
    out.enforce_invariants();
    out
}

fn eval_mul_est(
    a_op: &Operand,
    b_op: &Operand,
    a: &FloatInterval,
    b: &FloatInterval,
    fmt: FloatFormat,
    rmode: FloatRoundMode,
    ftz: bool,
) -> FloatInterval {
    eval_real_mul_unrounded(a_op, b_op, a, b).round_to_format(fmt, rmode, ftz, false)
}

pub(super) fn transfer_mul(
    inst: &PtxInst,
    st: &BlockState,
    env: FloatOpEnv,
    min_norm: Dy,
    ctx: &TransferCtx<'_>,
    new_tag: &mut Option<SoftmaxTag>,
) -> FloatInterval {
    let (Some(a), Some(b)) = (inst.operands.get(1), inst.operands.get(2)) else {
        return FloatInterval::unknown();
    };
    let ba = eval_float_operand(a, env.fmt, st);
    let bb = eval_float_operand(b, env.fmt, st);

    // Propagate SoftmaxDiff tag across positive finite `* log2(e)` scaling.
    if let (Operand::Reg(ra), other) | (other, Operand::Reg(ra)) = (a, b) {
        let ob = eval_float_operand(other, env.fmt, st);
        if ob.pos_lb(min_norm).is_some()
            && ob.is_strictly_finite()
            && let Some(tag @ (SoftmaxTag::AlphaDiff { .. } | SoftmaxTag::ProbDiff { .. })) =
                st.tags.get(ra)
        {
            *new_tag = Some(tag.clone());
        }
    }

    // Detect `l_old * alpha` step of online softmax.
    if let (Operand::Reg(ra), Operand::Reg(rb)) = (a, b) {
        let check_scaled = |l_reg: &str, alpha_reg: &str| {
            if let Some(SoftmaxTag::Alpha { m_new }) = st.tags.get(alpha_reg) {
                let lb = eval_float_operand(&Operand::Reg(l_reg.to_string()), env.fmt, st);
                let valid = online_softmax_l_init_valid(&lb, m_new, env.fmt, st, st, ctx);
                return Some(SoftmaxTag::ScaledDenom {
                    m_new: m_new.clone(),
                    l_was_valid: valid,
                });
            }
            None
        };
        *new_tag = new_tag
            .clone()
            .or_else(|| check_scaled(ra, rb))
            .or_else(|| check_scaled(rb, ra));
    }

    eval_mul_est(a, b, &ba, &bb, env.fmt, env.rmode, env.ftz)
}

pub(super) fn transfer_fma(
    inst: &PtxInst,
    st: &BlockState,
    env: FloatOpEnv,
    ctx: &TransferCtx<'_>,
) -> FloatInterval {
    let (Some(a), Some(b), Some(c)) = (
        inst.operands.get(1),
        inst.operands.get(2),
        inst.operands.get(3),
    ) else {
        return FloatInterval::unknown();
    };
    let ba = eval_float_operand(a, env.fmt, st);
    let bb = eval_float_operand(b, env.fmt, st);
    let bc = eval_float_operand(c, env.fmt, st);

    if let Some(sb) = try_online_softmax_denom_fma(a, b, c, &ba, &bb, &bc, st, ctx, env) {
        return sb;
    }

    // Exact real product interval + C interval, then single-rounding into `fmt` (FMA has no
    // intermediate rounding between `a * b` and `+ c`).
    let prod = eval_real_mul_unrounded(a, b, &ba, &bb);
    eval_add_est(&prod, &bc, env.fmt, env.rmode, env.ftz)
}

pub(super) fn transfer_div(inst: &PtxInst, st: &BlockState, env: FloatOpEnv) -> FloatInterval {
    let (Some(a), Some(b)) = (inst.operands.get(1), inst.operands.get(2)) else {
        return FloatInterval::unknown();
    };
    let ba = eval_float_operand(a, env.fmt, st);
    let bb = eval_float_operand(b, env.fmt, st);
    let approx = inst.has_modifier("approx");
    let min_nz = min_nonzero_for(inst);

    let unbounded_params: BTreeSet<String> = ba
        .unbounded_params
        .union(&bb.unbounded_params)
        .cloned()
        .collect();
    let mut out = FloatInterval {
        finite_range: None,
        intrinsic_pos_inf: false,
        intrinsic_neg_inf: false,
        overflow_pos_inf: false,
        overflow_neg_inf: false,
        intrinsic_nan: ba.intrinsic_nan || bb.intrinsic_nan,
        overflow_nan: ba.overflow_nan || bb.overflow_nan,
        unbounded_params,
        is_neg_sentinel: false,
    };

    // PTX ISA §9.7.3: `div.approx.f32` returns NaN if `|b| > 2^126` (even for finite `b`).
    if approx && env.fmt == FloatFormat::F32 {
        let thresh = Dy::pow2(126);
        if bb.may_intrinsic_inf()
            || bb
                .finite_range
                .is_some_and(|(lo, hi)| range_abs_min(lo, hi) > thresh)
            || (bb.unbounded_params.is_empty()
                && bb
                    .finite_range
                    .is_some_and(|(lo, hi)| range_abs_max(lo, hi) > thresh))
        {
            out.intrinsic_nan = true;
        } else if bb.may_pos_inf()
            || bb.may_neg_inf()
            || bb
                .finite_range
                .is_some_and(|(lo, hi)| range_abs_max(lo, hi) > thresh)
        {
            out.mark_overflow_nan();
        }
    }

    let eff_denom_may_zero = bb.may_be_zero()
        || (env.ftz
            && bb
                .finite_range
                .is_some_and(|(lo, hi)| range_abs_min(lo, hi) < min_nz));
    if eff_denom_may_zero {
        out.intrinsic_nan = true;
        out.intrinsic_pos_inf = true;
        out.intrinsic_neg_inf = true;
        out.finite_range = Some((widen_sentinel_neg(), widen_sentinel_pos()));
        out.enforce_invariants();
        return out;
    }

    if ba.may_intrinsic_inf() && bb.may_intrinsic_inf() {
        out.intrinsic_nan = true;
    } else if (ba.may_pos_inf() || ba.may_neg_inf()) && (bb.may_pos_inf() || bb.may_neg_inf()) {
        out.mark_overflow_nan();
    }

    // Strict positive denominator `[d_lo, d_hi_or_inf]`: dividing finite `x` by `+Inf` yields `0.0`.
    if let Some(d_lo) = bb.pos_lb(min_nz) {
        if let Some((alo, ahi)) = ba.finite_range {
            let mut q_lo = alo.div_down(d_lo).unwrap_or(widen_sentinel_neg());
            let mut q_hi = ahi.div_up(d_lo).unwrap_or(widen_sentinel_pos());
            if let Some((_, d_hi)) = bb.finite_range {
                if let Some(v) = alo.div_down(d_hi) {
                    q_lo = q_lo.min(v);
                }
                if let Some(v) = ahi.div_up(d_hi) {
                    q_hi = q_hi.max(v);
                }
            }
            if bb.may_pos_inf() {
                q_lo = q_lo.min(Dy::ZERO);
                q_hi = q_hi.max(Dy::ZERO);
            }
            out.finite_range = Some((q_lo, q_hi));
        }
        if bb.finite_range.is_some() {
            if ba.intrinsic_pos_inf {
                out.intrinsic_pos_inf = true;
            } else if ba.overflow_pos_inf {
                out.mark_overflow_pos_inf();
            }
            if ba.intrinsic_neg_inf {
                out.intrinsic_neg_inf = true;
            } else if ba.overflow_neg_inf {
                out.mark_overflow_neg_inf();
            }
        }
    } else if bb.not_nan()
        && !bb.may_pos_inf()
        && bb.finite_range.is_some_and(|(_, hi)| hi <= min_nz.neg())
    {
        // Strict negative denominator `[-Inf or d_lo, d_hi]` with `d_hi <= -min_nz`.
        if let (Some((alo, ahi)), Some((d_lo, d_hi))) = (ba.finite_range, bb.finite_range) {
            let mut q_lo = ahi.div_down(d_hi).unwrap_or(widen_sentinel_neg());
            let mut q_hi = alo.div_up(d_hi).unwrap_or(widen_sentinel_pos());
            if let Some(v) = ahi.div_down(d_lo) {
                q_lo = q_lo.min(v);
            }
            if let Some(v) = alo.div_up(d_lo) {
                q_hi = q_hi.max(v);
            }
            if bb.may_neg_inf() {
                q_lo = q_lo.min(Dy::ZERO);
                q_hi = q_hi.max(Dy::ZERO);
            }
            out.finite_range = Some((q_lo, q_hi));
        }
        if bb.finite_range.is_some() {
            if ba.intrinsic_pos_inf {
                out.intrinsic_neg_inf = true;
            } else if ba.overflow_pos_inf {
                out.mark_overflow_neg_inf();
            }
            if ba.intrinsic_neg_inf {
                out.intrinsic_pos_inf = true;
            } else if ba.overflow_neg_inf {
                out.mark_overflow_pos_inf();
            }
        }
    } else {
        out.intrinsic_nan = true;
        out.intrinsic_pos_inf = true;
        out.intrinsic_neg_inf = true;
        out.finite_range = Some((widen_sentinel_neg(), widen_sentinel_pos()));
        out.enforce_invariants();
        return out;
    }

    if approx || inst.has_modifier("full") {
        let (xlo, xhi) = bb.finite_range.unwrap_or((min_nz, env.fmt.max_finite()));
        let sfu = sfu_envelope(
            if approx {
                SfuOp::DivApproxF32
            } else {
                SfuOp::DivFullF32
            },
            xlo,
            xhi,
            env.ftz,
        );
        out = pad_sfu_envelope(out, sfu.rel_err, sfu.abs_err, false);
    }
    out.round_to_format(env.fmt, env.rmode, env.ftz, false)
}

pub(super) fn transfer_rcp(inst: &PtxInst, st: &BlockState, env: FloatOpEnv) -> FloatInterval {
    let Some(src) = inst.operands.get(1) else {
        return FloatInterval::unknown();
    };
    let b = eval_float_operand(src, env.fmt, st);
    let min_nz = min_nonzero_for(inst);
    let approx = inst.has_modifier("approx");

    if let Some(d_lo) = b.pos_lb(min_nz) {
        let r_hi = Dy::ONE.div_up(d_lo).unwrap_or(widen_sentinel_pos());
        let r_lo = if b.may_pos_inf() {
            Dy::ZERO
        } else if let Some((_, d_hi)) = b.finite_range {
            Dy::ONE.div_down(d_hi).unwrap_or(Dy::ZERO)
        } else {
            Dy::ZERO
        };
        let mut out = FloatInterval {
            finite_range: Some((r_lo, r_hi)),
            intrinsic_pos_inf: false,
            intrinsic_neg_inf: false,
            overflow_pos_inf: false,
            overflow_neg_inf: false,
            intrinsic_nan: b.intrinsic_nan,
            overflow_nan: b.overflow_nan,
            unbounded_params: b.unbounded_params,
            is_neg_sentinel: false,
        };
        if approx {
            let d_hi = b.finite_range.map_or(env.fmt.max_finite(), |(_, h)| h);
            let sfu = sfu_envelope(SfuOp::RcpF32, d_lo, d_hi, env.ftz);
            out = pad_sfu_envelope(out, sfu.rel_err, sfu.abs_err, true);
        }
        return out.round_to_format(env.fmt, env.rmode, env.ftz, false);
    }

    if b.not_nan()
        && !b.may_pos_inf()
        && let Some((d_lo, d_hi)) = b.finite_range
        && d_hi <= min_nz.neg()
    {
        let r_lo = Dy::ONE.div_down(d_hi).unwrap_or(widen_sentinel_neg());
        let r_hi = if b.may_neg_inf() {
            Dy::ZERO
        } else {
            Dy::ONE.div_up(d_lo).unwrap_or(Dy::ZERO)
        };
        let mut out = FloatInterval {
            finite_range: Some((r_lo, r_hi)),
            intrinsic_pos_inf: false,
            intrinsic_neg_inf: false,
            overflow_pos_inf: false,
            overflow_neg_inf: false,
            intrinsic_nan: false,
            overflow_nan: false,
            unbounded_params: b.unbounded_params,
            is_neg_sentinel: false,
        };
        if approx {
            let sfu = sfu_envelope(SfuOp::RcpF32, d_lo, d_hi, env.ftz);
            out = pad_sfu_envelope(out, sfu.rel_err, sfu.abs_err, false);
        }
        return out.round_to_format(env.fmt, env.rmode, env.ftz, false);
    }

    FloatInterval::unknown()
}

pub(super) fn transfer_sqrt(inst: &PtxInst, st: &BlockState, env: FloatOpEnv) -> FloatInterval {
    let Some(src) = inst.operands.get(1) else {
        return FloatInterval::unknown();
    };
    let b = eval_float_operand(src, env.fmt, st);
    if !b.non_neg() {
        return FloatInterval::unknown();
    }
    let finite_range = b.finite_range.and_then(|(lo, hi)| {
        let slo = lo.max(Dy::ZERO).sqrt_down()?;
        let shi = hi.max(Dy::ZERO).sqrt_up()?;
        Some((slo, shi))
    });
    let mut out = FloatInterval {
        finite_range,
        intrinsic_pos_inf: b.intrinsic_pos_inf,
        intrinsic_neg_inf: false,
        overflow_pos_inf: b.overflow_pos_inf,
        overflow_neg_inf: false,
        intrinsic_nan: b.intrinsic_nan,
        overflow_nan: b.overflow_nan,
        unbounded_params: b.unbounded_params,
        is_neg_sentinel: false,
    };
    if inst.has_modifier("approx") {
        let (xlo, xhi) = b.finite_range.unwrap_or((Dy::ZERO, env.fmt.max_finite()));
        let sfu = sfu_envelope(SfuOp::SqrtF32, xlo, xhi, env.ftz);
        out = pad_sfu_envelope(out, sfu.rel_err, sfu.abs_err, true);
    }
    out.round_to_format(env.fmt, env.rmode, env.ftz, false)
}

pub(super) fn transfer_rsqrt(
    inst: &PtxInst,
    st: &BlockState,
    fmt: FloatFormat,
    ftz: bool,
) -> FloatInterval {
    let Some(src) = inst.operands.get(1) else {
        return FloatInterval::unknown();
    };
    let b = eval_float_operand(src, fmt, st);
    let min_norm = min_pos_normal_for(inst);
    let Some(lo) = b.pos_lb(min_norm) else {
        return FloatInterval::unknown();
    };
    let r_hi = lo
        .sqrt_down()
        .and_then(|s| Dy::ONE.div_up(s))
        .unwrap_or(widen_sentinel_pos());
    let r_lo = if b.may_pos_inf() {
        Dy::ZERO
    } else if let Some((_, hi)) = b.finite_range {
        hi.sqrt_up()
            .and_then(|s| Dy::ONE.div_down(s))
            .unwrap_or(Dy::ZERO)
    } else {
        Dy::ZERO
    };
    let mut out = FloatInterval {
        finite_range: Some((r_lo, r_hi)),
        intrinsic_pos_inf: false,
        intrinsic_neg_inf: false,
        overflow_pos_inf: false,
        overflow_neg_inf: false,
        intrinsic_nan: b.intrinsic_nan,
        overflow_nan: b.overflow_nan,
        unbounded_params: b.unbounded_params,
        is_neg_sentinel: false,
    };
    let xhi = b.finite_range.map_or(fmt.max_finite(), |(_, h)| h);
    let sfu = sfu_envelope(SfuOp::RsqrtF32, lo, xhi, ftz);
    out = pad_sfu_envelope(out, sfu.rel_err, sfu.abs_err, true);
    out.round_to_format(fmt, FloatRoundMode::Rn, ftz, false)
}

pub(super) fn transfer_ex2(
    inst: &PtxInst,
    st: &BlockState,
    fmt: FloatFormat,
    ftz: bool,
    new_tag: &mut Option<SoftmaxTag>,
) -> FloatInterval {
    let Some(src) = inst.operands.get(1) else {
        return FloatInterval::unknown();
    };
    let b = eval_float_operand(src, fmt, st);
    if let Operand::Reg(sr) = src {
        match st.tags.get(sr) {
            Some(SoftmaxTag::AlphaDiff { m_new }) => {
                *new_tag = Some(SoftmaxTag::Alpha {
                    m_new: m_new.clone(),
                });
            }
            Some(SoftmaxTag::ProbDiff { m_new, score }) => {
                let mut covered_scores = BTreeSet::new();
                covered_scores.insert(score.clone());
                *new_tag = Some(SoftmaxTag::Prob {
                    m_new: m_new.clone(),
                    covered_scores,
                    covered_shfl_masks: BTreeSet::new(),
                });
            }
            _ => {}
        }
    }

    let b_may_neg_inf = b.may_neg_inf();
    let mut out = FloatInterval {
        finite_range: None,
        intrinsic_pos_inf: b.intrinsic_pos_inf,
        intrinsic_neg_inf: false,
        overflow_pos_inf: b.overflow_pos_inf,
        overflow_neg_inf: false,
        intrinsic_nan: b.intrinsic_nan,
        overflow_nan: b.overflow_nan,
        unbounded_params: b.unbounded_params,
        is_neg_sentinel: false,
    };
    let ov_exp = match fmt {
        FloatFormat::F16 => Dy::from_int(16),
        _ => Dy::from_int(128),
    };
    if b_may_neg_inf {
        out.finite_range = Some((Dy::ZERO, Dy::ZERO));
    }
    if let Some((lo, hi)) = b.finite_range {
        let y_lo = dy_ex2_down(lo);
        if hi >= ov_exp {
            out.mark_overflow_pos_inf();
            out.finite_range = join_finite_ranges(out.finite_range, Some((y_lo, fmt.max_finite())));
        } else if let Some(y_hi) = dy_ex2_up(hi) {
            out.finite_range = join_finite_ranges(out.finite_range, Some((y_lo, y_hi)));
        } else {
            out.mark_overflow_pos_inf();
            out.finite_range = join_finite_ranges(out.finite_range, Some((y_lo, fmt.max_finite())));
        }
    }
    if new_tag.is_some() && !out.intrinsic_nan {
        // `ex2(m_old - m_new)` and `ex2(score - m_new)` have non-positive input => output in `[0, 1]`.
        out.intrinsic_pos_inf = false;
        out.overflow_pos_inf = false;
        if let Some((lo, hi)) = out.finite_range {
            out.finite_range = Some((lo.clamp(Dy::ZERO, Dy::ONE), hi.clamp(Dy::ZERO, Dy::ONE)));
        } else {
            out.finite_range = Some((Dy::ZERO, Dy::ONE));
        }
    }
    let sfu_op = match fmt {
        FloatFormat::F16 => SfuOp::Ex2F16,
        FloatFormat::Bf16 => SfuOp::Ex2Bf16,
        _ => SfuOp::Ex2F32,
    };
    if new_tag.is_none() {
        let (xlo, xhi) = b
            .finite_range
            .unwrap_or((fmt.max_finite().neg(), fmt.max_finite()));
        let sfu = sfu_envelope(sfu_op, xlo, xhi, ftz);
        out = pad_sfu_envelope(out, sfu.rel_err, sfu.abs_err, true);
    }
    out.clamp_to_format_overflow(fmt, FloatRoundMode::Rn, false)
}

pub(super) fn transfer_lg2(
    inst: &PtxInst,
    st: &BlockState,
    fmt: FloatFormat,
    ftz: bool,
) -> FloatInterval {
    let Some(src) = inst.operands.get(1) else {
        return FloatInterval::unknown();
    };
    let b = eval_float_operand(src, fmt, st);
    let min_norm = min_pos_normal_for(inst);
    let min_allowed = if ftz { min_norm } else { Dy::pow2(-149) };
    let Some(lo) = b.pos_lb(min_allowed) else {
        return FloatInterval::unknown();
    };
    let l_lo = dy_lg2_down(lo).unwrap_or(widen_sentinel_neg());
    let l_hi = b
        .finite_range
        .and_then(|(_, hi)| dy_lg2_up(hi))
        .unwrap_or(widen_sentinel_pos());
    let mut out = FloatInterval {
        finite_range: Some((l_lo, l_hi)),
        intrinsic_pos_inf: b.intrinsic_pos_inf,
        intrinsic_neg_inf: false,
        overflow_pos_inf: b.overflow_pos_inf,
        overflow_neg_inf: false,
        intrinsic_nan: b.intrinsic_nan,
        overflow_nan: b.overflow_nan,
        unbounded_params: b.unbounded_params,
        is_neg_sentinel: false,
    };
    let (xlo, xhi) = b
        .finite_range
        .unwrap_or((lo, FloatFormat::F32.max_finite()));
    let sfu = sfu_envelope(SfuOp::Lg2F32, xlo, xhi, ftz);
    out = pad_sfu_envelope(out, sfu.rel_err, sfu.abs_err, false);
    out.round_to_format(FloatFormat::F32, FloatRoundMode::Rn, ftz, false)
}

pub(super) fn transfer_tanh(
    inst: &PtxInst,
    st: &BlockState,
    fmt: FloatFormat,
    ftz: bool,
) -> FloatInterval {
    let Some(src) = inst.operands.get(1) else {
        return FloatInterval::unknown();
    };
    let b = eval_float_operand(src, fmt, st);
    // `tanh` maps `(-Inf, +Inf)` monotonically onto `[-1, 1]`; only `NaN` yields `NaN`.
    let mut lo = Dy::ONE;
    let mut hi = Dy::ONE.neg();
    if b.may_neg_inf() {
        lo = lo.min(Dy::ONE.neg());
        hi = hi.max(Dy::ONE.neg());
    }
    if b.may_pos_inf() {
        lo = lo.min(Dy::ONE);
        hi = hi.max(Dy::ONE);
    }
    if let Some((xlo, xhi)) = b.finite_range {
        lo = lo.min(dy_tanh_down(xlo));
        hi = hi.max(dy_tanh_up(xhi));
    }
    if lo > hi {
        lo = Dy::ONE.neg();
        hi = Dy::ONE;
    }
    let sfu_op = match fmt {
        FloatFormat::F16 => SfuOp::TanhF16,
        FloatFormat::Bf16 => SfuOp::TanhBf16,
        _ => SfuOp::TanhF32,
    };
    let (xlo, xhi) = b
        .finite_range
        .unwrap_or((fmt.max_finite().neg(), fmt.max_finite()));
    let sfu = sfu_envelope(sfu_op, xlo, xhi, ftz);
    let pad_lo = lo
        .sub_down(sfu.abs_err)
        .sub_down(lo.abs().mul_up(sfu.rel_err))
        .max(Dy::ONE.neg());
    let pad_hi = hi
        .add_up(sfu.abs_err)
        .add_up(hi.abs().mul_up(sfu.rel_err))
        .min(Dy::ONE);
    let mut out = FloatInterval {
        finite_range: Some((pad_lo, pad_hi)),
        intrinsic_pos_inf: false,
        intrinsic_neg_inf: false,
        overflow_pos_inf: false,
        overflow_neg_inf: false,
        intrinsic_nan: b.intrinsic_nan,
        overflow_nan: b.overflow_nan,
        unbounded_params: b.unbounded_params,
        is_neg_sentinel: false,
    };
    out.enforce_invariants();
    out
}

pub(super) fn transfer_trig(inst: &PtxInst, st: &BlockState, fmt: FloatFormat) -> FloatInterval {
    let Some(src) = inst.operands.get(1) else {
        return FloatInterval::unknown();
    };
    let b = eval_float_operand(src, fmt, st);
    let b_may_intrinsic_inf = b.may_intrinsic_inf();
    let b_may_any_inf = b.may_pos_inf() || b.may_neg_inf();
    let mut out = FloatInterval {
        finite_range: Some((Dy::ONE.neg(), Dy::ONE)),
        intrinsic_pos_inf: false,
        intrinsic_neg_inf: false,
        overflow_pos_inf: false,
        overflow_neg_inf: false,
        intrinsic_nan: b.intrinsic_nan,
        overflow_nan: b.overflow_nan,
        unbounded_params: b.unbounded_params,
        is_neg_sentinel: false,
    };
    if b_may_intrinsic_inf {
        out.intrinsic_nan = true;
    } else if b_may_any_inf {
        out.mark_overflow_nan();
    }
    out.enforce_invariants();
    out
}

pub(super) fn transfer_bitwise_float_idiom(inst: &PtxInst, st: &BlockState) -> RegVal {
    let (Some(a), Some(b)) = (inst.operands.get(1), inst.operands.get(2)) else {
        return RegVal::Unknown;
    };
    match inst.opcode.as_str() {
        "shl" => {
            if matches!(b, Operand::ImmInt(16))
                && let RegVal::Packed {
                    dtype: SpecDType::Bf16,
                    est,
                } = eval_operand_reg_val(a, st)
            {
                return RegVal::Scalar {
                    fmt: FloatFormat::F32,
                    est,
                };
            }
            RegVal::Unknown
        }
        "shr" => {
            if matches!(b, Operand::ImmInt(16))
                && let RegVal::Packed {
                    dtype: dt @ (SpecDType::Bf16 | SpecDType::F16),
                    est,
                } = eval_operand_reg_val(a, st)
            {
                return RegVal::Packed { dtype: dt, est };
            }
            RegVal::Unknown
        }
        op @ ("xor" | "and" | "or") => {
            let (src_op, mask) = match (a, b) {
                (other, Operand::ImmInt(m)) | (Operand::ImmInt(m), other) => (other, *m as u64),
                _ => return RegVal::Unknown,
            };
            let mask32 = mask & 0xffff_ffff;
            match (op, mask32, eval_operand_reg_val(src_op, st)) {
                (
                    "xor",
                    0x8000_0000,
                    RegVal::Scalar {
                        fmt: FloatFormat::F32,
                        est,
                    },
                ) => RegVal::Scalar {
                    fmt: FloatFormat::F32,
                    est: neg_interval(est),
                },
                (
                    "and",
                    0x7fff_ffff,
                    RegVal::Scalar {
                        fmt: FloatFormat::F32,
                        est,
                    },
                ) => RegVal::Scalar {
                    fmt: FloatFormat::F32,
                    est: abs_interval(est),
                },
                (
                    "or",
                    0x8000_0000,
                    RegVal::Scalar {
                        fmt: FloatFormat::F32,
                        est,
                    },
                ) => RegVal::Scalar {
                    fmt: FloatFormat::F32,
                    est: neg_interval(abs_interval(est)),
                },
                (
                    "and",
                    0xffff_0000,
                    RegVal::Packed {
                        dtype: SpecDType::Bf16,
                        est,
                    },
                ) => RegVal::Scalar {
                    fmt: FloatFormat::F32,
                    est,
                },
                _ => RegVal::Unknown,
            }
        }
        _ => RegVal::Unknown,
    }
}

fn pad_sfu_envelope(
    mut est: FloatInterval,
    rel_err: Dy,
    abs_err: Dy,
    non_neg_clamp: bool,
) -> FloatInterval {
    if let Some((lo, hi)) = est.finite_range {
        let lo_slack = lo.abs().mul_up(rel_err).add_up(abs_err);
        let hi_slack = hi.abs().mul_up(rel_err).add_up(abs_err);
        let mut new_lo = lo.sub_down(lo_slack).cap_down(MAX_MANTISSA_BITS);
        if non_neg_clamp && lo >= Dy::ZERO {
            new_lo = new_lo.max(Dy::ZERO);
        }
        let new_hi = hi.add_up(hi_slack).cap_up(MAX_MANTISSA_BITS);
        est.finite_range = Some((new_lo, new_hi));
    }
    est
}

pub(in super::super) fn prob_covers_max_of(
    m_new: &str,
    covered_scores: &BTreeSet<String>,
    covered_shfl_masks: &BTreeSet<u32>,
    st: &BlockState,
) -> bool {
    let Some(SoftmaxTag::MaxOf {
        required_scores,
        required_shfl_masks,
        ..
    }) = st.tags.get(m_new)
    else {
        return false;
    };
    covered_scores == required_scores && required_shfl_masks.is_subset(covered_shfl_masks)
}

/// Validates whether `l_old` and `m_new` satisfy the online-softmax denominator base invariant.
/// Under explicit `ValueRange` bounds, finite sentinels `m_0` (read from `m_old_st`) must satisfy
/// `m_0.hi <= score_lo` so at least one `score - m_new == 0` term guarantees `l_new >= 1.0`.
pub(in super::super) fn online_softmax_l_init_valid(
    lb: &FloatInterval,
    m_new: &str,
    fmt: FloatFormat,
    st: &BlockState,
    m_old_st: &BlockState,
    ctx: &TransferCtx<'_>,
) -> bool {
    if lb.pos_lb(Dy::ONE).is_some() {
        return true;
    }
    if !lb.non_neg() {
        return false;
    }
    let Some(mb) = reg_float_est(st, m_new, fmt) else {
        return false;
    };
    if !ctx.spec.has_explicit_numerics_bounds() {
        return mb.is_neg_sentinel;
    }
    let Some(SoftmaxTag::MaxOf {
        m_old, score_lo, ..
    }) = st.tags.get(m_new)
    else {
        return false;
    };
    let Some(m_old_reg) = m_old else {
        return mb.is_neg_sentinel;
    };
    let Some(m_old_est) = reg_float_est(m_old_st, m_old_reg, fmt) else {
        return false;
    };
    if m_old_est.is_pure_neg_inf() {
        return true;
    }
    if let (Some((_, m0_hi)), Some(s_lo)) = (m_old_est.finite_range, *score_lo) {
        return !m_old_est.may_pos_inf() && !m_old_est.may_be_nan() && m0_hi <= s_lo;
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn try_online_softmax_denom_fma(
    a: &Operand,
    b: &Operand,
    c: &Operand,
    ba: &FloatInterval,
    bb: &FloatInterval,
    bc: &FloatInterval,
    st: &BlockState,
    ctx: &TransferCtx<'_>,
    env: FloatOpEnv,
) -> Option<FloatInterval> {
    let Operand::Reg(rc) = c else {
        return None;
    };
    let SoftmaxTag::Prob {
        m_new: m_p,
        covered_scores,
        covered_shfl_masks,
    } = st.tags.get(rc)?
    else {
        return None;
    };
    if !prob_covers_max_of(m_p, covered_scores, covered_shfl_masks, st) {
        return None;
    }
    let (Operand::Reg(ra), Operand::Reg(rb)) = (a, b) else {
        return None;
    };
    let check_pair =
        |l_reg: &str, l_est: &FloatInterval, alpha_reg: &str, alpha_est: &FloatInterval| {
            if let Some(SoftmaxTag::Alpha { m_new: m_a }) = st.tags.get(alpha_reg)
                && m_a == m_p
                && online_softmax_l_init_valid(l_est, m_a, env.fmt, st, st, ctx)
            {
                let prod = eval_real_mul_unrounded(
                    &Operand::Reg(l_reg.to_string()),
                    &Operand::Reg(alpha_reg.to_string()),
                    l_est,
                    alpha_est,
                );
                let mut sum = eval_add_est(&prod, bc, env.fmt, env.rmode, env.ftz);
                if !sum.intrinsic_nan {
                    // `l_new = l_old * alpha + p >= 1.0` whenever `m_new` is attained by a covered score.
                    let hi = sum.finite_range.map_or(Dy::ONE, |(_, h)| h.max(Dy::ONE));
                    sum.finite_range = Some((Dy::ONE, hi));
                    sum.intrinsic_neg_inf = false;
                    sum.overflow_neg_inf = false;
                    if !ctx.spec.has_explicit_numerics_bounds() {
                        sum.overflow_nan = false;
                    }
                }
                return Some(sum);
            }
            None
        };
    check_pair(ra, ba, rb, bb).or_else(|| check_pair(rb, bb, ra, ba))
}

fn try_online_softmax_denom_add(
    a: &Operand,
    b: &Operand,
    ba: &FloatInterval,
    bb: &FloatInterval,
    st: &BlockState,
    ctx: &TransferCtx<'_>,
    env: FloatOpEnv,
) -> Option<FloatInterval> {
    let (Operand::Reg(ra), Operand::Reg(rb)) = (a, b) else {
        return None;
    };
    let check_pair = |scaled_reg: &str, p_reg: &str| {
        if let (
            Some(SoftmaxTag::ScaledDenom {
                m_new: m_a,
                l_was_valid: true,
            }),
            Some(SoftmaxTag::Prob {
                m_new: m_p,
                covered_scores,
                covered_shfl_masks,
            }),
        ) = (st.tags.get(scaled_reg), st.tags.get(p_reg))
            && m_a == m_p
            && prob_covers_max_of(m_p, covered_scores, covered_shfl_masks, st)
        {
            let mut sum = eval_add_est(ba, bb, env.fmt, env.rmode, env.ftz);
            if !sum.intrinsic_nan {
                let hi = sum.finite_range.map_or(Dy::ONE, |(_, h)| h.max(Dy::ONE));
                sum.finite_range = Some((Dy::ONE, hi));
                sum.intrinsic_neg_inf = false;
                sum.overflow_neg_inf = false;
                if !ctx.spec.has_explicit_numerics_bounds() {
                    sum.overflow_nan = false;
                }
            }
            return Some(sum);
        }
        None
    };
    check_pair(ra, rb).or_else(|| check_pair(rb, ra))
}
