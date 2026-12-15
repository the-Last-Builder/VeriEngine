//! Floating-point arithmetic, transcendental/SFU, conversion, bitwise float idiom,
//! and online-softmax algebraic transfer functions.

use super::int_range::{eval_int_operand, int_width_bounds};
use super::{
    FloatOpEnv, TransferCtx, eval_float_operand, eval_operand_reg_val, min_nonzero_for,
    min_pos_normal_for, wrap_float_reg,
};
use crate::hw_numerics::{
    Dy, FloatFormat, FloatRoundMode, MAX_MANTISSA_BITS, SfuOp, dy_log2_e_bounds, sfu_envelope,
};
use crate::ptx::ast::{Operand, PtxInst};
use crate::spec::SpecDType;
use crate::verify::functional::basis::SpecBasis;
use crate::verify::numerics::domain::{
    BlockState, FloatInterval, RegVal, RsqrtSqBound, SqLowerBound, dy_ex2_down, dy_ex2_up,
    dy_lg2_down, dy_lg2_up, dy_tanh_down, dy_tanh_up, join_finite_ranges, range_abs_max,
    range_abs_min, widen_sentinel_neg, widen_sentinel_pos,
};
use crate::verify::numerics::error::{
    ErrorEnvelope, dy_abs_diff_up, err_abs, err_add_unrounded, err_div_unrounded,
    err_ex2_unrounded, err_lg2_unrounded, err_minmax, err_mul_unrounded, err_neg,
    err_rcp_unrounded, err_rsqrt_unrounded, err_sqrt_unrounded, err_tanh_unrounded,
    err_trig_unrounded,
};
use crate::verify::numerics::exp_range::{
    ExpRangeTag, tag_cvt_sat01, tag_ex2_reduced, try_eval_range_reduced_exp2_product,
    try_transfer_magic_add_sub, try_transfer_magic_fma, try_transfer_magic_neg,
    try_transfer_magic_shl23,
};
use crate::verify::numerics::softmax::{
    SoftmaxDenomUpdate, SoftmaxTag, apply_coupled_softmax_quotient, merge_log2e_scale_rel,
    online_softmax_l_init_valid, score_leaves_and_masks, try_online_softmax_denom_update,
};
use std::collections::{BTreeMap, BTreeSet};

fn is_finite_or_exact_neg_inf(x: &FloatInterval) -> bool {
    x.not_nan() && !x.may_pos_inf() && !x.overflow_neg_inf && x.finite_range.is_some()
}

fn reg_float_est(st: &BlockState, reg: &str, fmt: FloatFormat) -> Option<FloatInterval> {
    st.regs.get(reg).and_then(|rv| rv.as_float_interval(fmt))
}

pub(super) fn transfer_cvt(
    inst: &PtxInst,
    st: &BlockState,
    ctx: &TransferCtx<'_>,
    new_tag: &mut Option<SoftmaxTag>,
    new_exp_tag: &mut Option<ExpRangeTag>,
) -> RegVal {
    let basis = ctx.spec_basis.as_ref();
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
                    | "e5m2"
                    | "e5m2x2"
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
    let rmode = inst.parse_float_round_mode();

    // 3-operand packed narrowing conversions (`cvt.rn.{bf16x2,f16x2,e2m1x2,e4m3x2,e5m2x2,ue8m0x2}.f32 d, hi, lo`).
    if matches!(
        dst_ty,
        "bf16x2" | "f16x2" | "e2m1x2" | "e4m3x2" | "e5m2x2" | "ue8m0x2"
    ) && let Some(src2) = inst.operands.get(2)
    {
        if src_ty != "f32" {
            return RegVal::Unknown;
        }
        let ba = eval_float_operand(src, FloatFormat::F32, st, basis)
            .apply_input_ftz(FloatFormat::F32, ftz);
        let bb = eval_float_operand(src2, FloatFormat::F32, st, basis)
            .apply_input_ftz(FloatFormat::F32, ftz);
        let (dst_fmt, dst_spec_dt) = match dst_ty {
            "bf16x2" => (FloatFormat::Bf16, SpecDType::Bf16),
            "f16x2" => (FloatFormat::F16, SpecDType::F16),
            "e2m1x2" => (FloatFormat::E2m1, SpecDType::E2m1x2),
            "e4m3x2" => (FloatFormat::E4m3, SpecDType::E4m3),
            "e5m2x2" => (FloatFormat::E5m2, SpecDType::E5m2),
            "ue8m0x2" => (FloatFormat::Ue8m0, SpecDType::Ue8m0),
            _ => return RegVal::Unknown,
        };
        if matches!(dst_fmt, FloatFormat::Bf16 | FloatFormat::F16)
            && let (Operand::Reg(ra), Operand::Reg(rb)) = (src, src2)
            && let (
                Some(SoftmaxTag::Prob { m_new: ma, .. }),
                Some(SoftmaxTag::Prob { m_new: mb, .. }),
            ) = (st.tags.get(ra), st.tags.get(rb))
            && ma == mb
        {
            let (u_cast, eta_cast) = dst_fmt.round_error(rmode, ftz);
            *new_tag = Some(SoftmaxTag::PackedProb {
                m_new: ma.clone(),
                u_cast,
                eta_cast,
            });
        }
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
        let max_exact_int = 1u128 << dst_fmt.spec().sig_bits;
        let exact_int_fit = ir.lo.unsigned_abs().max(ir.hi.unsigned_abs()) <= max_exact_int
            && !sat
            && !ftz
            && !satfinite;
        let res = if exact_int_fit {
            est.clamp_to_format_overflow(dst_fmt, rmode, false)
        } else {
            est.round_to_format(dst_fmt, rmode, ftz, satfinite)
        };
        return wrap_cvt_dst(dst_ty, dst_fmt, res);
    }

    // Float-to-float or quantized-to-float conversion: require an exact source `RegVal` match.
    let src_est = match (src_ty, eval_operand_reg_val(src, st, basis)) {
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
            "e5m2" | "e5m2x2",
            RegVal::Packed {
                dtype: SpecDType::E5m2,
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

    let src_est = if ftz && src_ty == "f32" {
        src_est.apply_input_ftz(FloatFormat::F32, true)
    } else {
        src_est
    };

    let rounds_to_int = inst
        .modifiers
        .iter()
        .any(|m| matches!(m.as_str(), "rni" | "rmi" | "rpi" | "rzi"));

    // `cvt.sat.f32.f32` (without integer rounding): clamps to `[0.0, 1.0]` with `NaN -> 0.0`.
    if sat && !rounds_to_int && dst_ty == "f32" && src_ty == "f32" {
        *new_exp_tag = Some(tag_cvt_sat01(src, st));
        return RegVal::Scalar {
            fmt: FloatFormat::F32,
            est: apply_cvt_sat(src_est),
        };
    }

    let Some(dst_fmt) = ptx_ty_to_float_format(dst_ty) else {
        return RegVal::Unknown;
    };
    // Exact subset-to-superset float widening preserves every representable value bit-for-bit.
    let exact_ue8m0_to_bf16 =
        matches!(src_ty, "ue8m0" | "ue8m0x2") && matches!(dst_ty, "bf16" | "bf16x2");
    let exact_quant_to_f16 = matches!(
        src_ty,
        "e4m3" | "e4m3x2" | "e5m2" | "e5m2x2" | "ue4m3" | "e2m1" | "e2m1x2"
    ) && matches!(dst_ty, "f16" | "f16x2" | "f32" | "f64");
    let widens = exact_ue8m0_to_bf16
        || exact_quant_to_f16
        || (dst_ty == "f64" && matches!(src_ty, "f16" | "bf16" | "f32" | "f64" | "ue8m0"))
        || (dst_ty == "f32" && matches!(src_ty, "f16" | "bf16" | "f32" | "ue8m0"));
    let res = if widens && !sat && !ftz && !rounds_to_int {
        src_est
    } else {
        let mut v = if rounds_to_int {
            widen_float_round_to_int(src_est, rmode)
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
/// while preserving the sign boundary at `0.0` and accounting for the rounding discrepancy.
fn widen_float_round_to_int(mut b: FloatInterval, rmode: FloatRoundMode) -> FloatInterval {
    let delta = if rmode == FloatRoundMode::Rn {
        Dy::pow2(-1)
    } else {
        Dy::ONE
    };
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
    b.err = b.err.map(|e| {
        let ilo = if e.ideal_lo >= Dy::ZERO {
            e.ideal_lo.sub_down(delta).max(Dy::ZERO)
        } else {
            e.ideal_lo.sub_down(delta)
        };
        let ihi = if e.ideal_hi <= Dy::ZERO {
            e.ideal_hi.add_up(delta).min(Dy::ZERO)
        } else {
            e.ideal_hi.add_up(delta)
        };
        ErrorEnvelope {
            ideal_lo: ilo,
            ideal_hi: ihi,
            ..e
        }
        .add_abs_perturbation(delta)
    });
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
    let mut out = FloatInterval::finite_interval(lo, hi);
    out.err = if b.is_strictly_finite() {
        b.err.map(|e| {
            let excess = Dy::ZERO
                .max(e.ideal_lo.neg())
                .max(e.ideal_hi.sub_up(Dy::ONE));
            ErrorEnvelope {
                ideal_lo: e.ideal_lo.clamp(Dy::ZERO, Dy::ONE),
                ideal_hi: e.ideal_hi.clamp(Dy::ZERO, Dy::ONE),
                ..e
            }
            .add_abs_perturbation(excess)
        })
    } else {
        None
    };
    out
}

fn ptx_ty_to_float_format(ty: &str) -> Option<FloatFormat> {
    match ty {
        "f64" => Some(FloatFormat::F64),
        "f32" => Some(FloatFormat::F32),
        "bf16" | "bf16x2" => Some(FloatFormat::Bf16),
        "f16" | "f16x2" => Some(FloatFormat::F16),
        "e4m3" | "e4m3x2" => Some(FloatFormat::E4m3),
        "e5m2" | "e5m2x2" => Some(FloatFormat::E5m2),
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
        "e5m2" | "e5m2x2" => Some(SpecDType::E5m2),
        "e2m1" | "e2m1x2" => Some(SpecDType::E2m1x2),
        "ue4m3" => Some(SpecDType::Ue4m3),
        "ue8m0" | "ue8m0x2" => Some(SpecDType::Ue8m0),
        _ => None,
    }
}

fn abs_interval(b: FloatInterval) -> FloatInterval {
    let b_finite = b.is_strictly_finite();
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
        ex2_pos_inf_min_ideal_exp: None,
        err: if b_finite { b.err.map(err_abs) } else { None },
    };
    out.enforce_invariants();
    out
}

fn neg_interval(b: FloatInterval) -> FloatInterval {
    let b_finite = b.is_strictly_finite();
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
        ex2_pos_inf_min_ideal_exp: None,
        err: if b_finite { b.err.map(err_neg) } else { None },
    };
    out.enforce_invariants();
    out
}

pub(super) fn transfer_copysign(
    inst: &PtxInst,
    st: &BlockState,
    fmt: FloatFormat,
    basis: Option<&SpecBasis>,
) -> FloatInterval {
    let (Some(a), Some(b)) = (inst.operands.get(1), inst.operands.get(2)) else {
        return FloatInterval::unknown();
    };
    let ba = eval_float_operand(a, fmt, st, basis);
    let bb = eval_float_operand(b, fmt, st, basis);
    let sign_pos = ba.pos_lb(min_pos_normal_for(inst)).is_some();
    let sign_neg =
        ba.not_nan() && !ba.may_pos_inf() && ba.finite_range.is_none_or(|(_, hi)| hi < Dy::ZERO);
    let ideal_pos = ba.err.is_some_and(|e| e.ideal_lo > Dy::ZERO);
    let ideal_neg = ba.err.is_some_and(|e| e.ideal_hi < Dy::ZERO);
    let b_int_inf = bb.intrinsic_pos_inf || bb.intrinsic_neg_inf;
    let b_ov_inf = bb.overflow_pos_inf || bb.overflow_neg_inf;
    let (
        finite_range,
        intrinsic_pos_inf,
        intrinsic_neg_inf,
        overflow_pos_inf,
        overflow_neg_inf,
        err,
    ) = if sign_pos {
        let r = bb
            .finite_range
            .map(|(lo, hi)| (range_abs_min(lo, hi), range_abs_max(lo, hi)));
        let e = if ideal_pos && bb.is_strictly_finite() {
            bb.err.map(err_abs)
        } else {
            None
        };
        (r, b_int_inf, false, b_ov_inf, false, e)
    } else if sign_neg {
        let r = bb
            .finite_range
            .map(|(lo, hi)| (range_abs_max(lo, hi).neg(), range_abs_min(lo, hi).neg()));
        let e = if ideal_neg && bb.is_strictly_finite() {
            bb.err.map(|be| err_neg(err_abs(be)))
        } else {
            None
        };
        (r, false, b_int_inf, false, b_ov_inf, e)
    } else {
        let r = bb.finite_range.map(|(lo, hi)| {
            let m = range_abs_max(lo, hi);
            (m.neg(), m)
        });
        (r, b_int_inf, b_int_inf, b_ov_inf, b_ov_inf, None)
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
        ex2_pos_inf_min_ideal_exp: None,
        err,
    };
    out.enforce_invariants();
    out
}

pub(super) fn transfer_abs(
    inst: &PtxInst,
    st: &BlockState,
    fmt: FloatFormat,
    ftz: bool,
    basis: Option<&SpecBasis>,
) -> FloatInterval {
    let Some(src) = inst.operands.get(1) else {
        return FloatInterval::unknown();
    };
    abs_interval(eval_float_operand(src, fmt, st, basis).apply_input_ftz(fmt, ftz))
}

pub(super) fn transfer_neg(
    inst: &PtxInst,
    st: &BlockState,
    fmt: FloatFormat,
    ftz: bool,
    basis: Option<&SpecBasis>,
    new_exp_tag: &mut Option<ExpRangeTag>,
) -> FloatInterval {
    let Some(src) = inst.operands.get(1) else {
        return FloatInterval::unknown();
    };
    if let Some(exact_neg) = try_transfer_magic_neg(src, st, fmt, ftz, new_exp_tag) {
        return exact_neg;
    }
    neg_interval(eval_float_operand(src, fmt, st, basis).apply_input_ftz(fmt, ftz))
}

pub(super) fn transfer_minmax(
    inst: &PtxInst,
    st: &BlockState,
    fmt: FloatFormat,
    is_max: bool,
    basis: Option<&SpecBasis>,
) -> FloatInterval {
    let (Some(a), Some(b)) = (inst.operands.get(1), inst.operands.get(2)) else {
        return FloatInterval::unknown();
    };
    let ba = eval_float_operand(a, fmt, st, basis);
    let bb = eval_float_operand(b, fmt, st, basis);
    let nan_prop = inst.has_modifier("NaN");
    let ftz = inst.has_modifier("ftz");
    eval_minmax_est(&ba, &bb, is_max, nan_prop, fmt, ftz)
}

pub(in super::super) fn eval_minmax_est(
    ba: &FloatInterval,
    bb: &FloatInterval,
    is_max: bool,
    nan_prop: bool,
    fmt: FloatFormat,
    ftz: bool,
) -> FloatInterval {
    let ba = ba.clone().apply_input_ftz(fmt, ftz);
    let bb = bb.clone().apply_input_ftz(fmt, ftz);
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
    let err = if is_max {
        if ba.is_exact_neg_inf() && is_finite_or_exact_neg_inf(&bb) {
            bb.err
        } else if bb.is_exact_neg_inf() && is_finite_or_exact_neg_inf(&ba) {
            ba.err
        } else if is_finite_or_exact_neg_inf(&ba) && is_finite_or_exact_neg_inf(&bb) {
            ba.err.zip(bb.err).map(|(ea, eb)| {
                let mut e = err_minmax(ea, eb, true);
                if ba.may_neg_inf() {
                    e = ErrorEnvelope::join(e, eb);
                }
                if bb.may_neg_inf() {
                    e = ErrorEnvelope::join(e, ea);
                }
                e
            })
        } else {
            None
        }
    } else if ba.is_strictly_finite() && bb.is_strictly_finite() {
        ba.err.zip(bb.err).map(|(ea, eb)| err_minmax(ea, eb, false))
    } else {
        None
    };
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
        ex2_pos_inf_min_ideal_exp: None,
        err,
    };
    out.enforce_invariants();
    out
}

pub(super) fn transfer_max(
    inst: &PtxInst,
    st: &BlockState,
    fmt: FloatFormat,
    basis: Option<&SpecBasis>,
    new_tag: &mut Option<SoftmaxTag>,
) -> FloatInterval {
    let (Some(a), Some(b)) = (inst.operands.get(1), inst.operands.get(2)) else {
        return FloatInterval::unknown();
    };
    let ba = eval_float_operand(a, fmt, st, basis);
    let bb = eval_float_operand(b, fmt, st, basis);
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
        let score_err_of = |est: &FloatInterval| -> Option<Dy> { est.err.map(|e| e.max_abs_err) };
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
                score_max_err: score_err_of(&bb),
            });
        } else if bb.is_neg_sentinel && !ba.is_neg_sentinel {
            let (req_scores, req_masks) = score_leaves_and_masks(ra, &st.tags);
            *new_tag = Some(SoftmaxTag::MaxOf {
                m_old: Some(rb.clone()),
                live_scores: req_scores.clone(),
                required_scores: req_scores,
                required_shfl_masks: req_masks,
                score_lo: score_lo_of(&ba),
                score_max_err: score_err_of(&ba),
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
                score_max_err: score_err_of(&bb),
            });
        }
    }
    eval_minmax_est(&ba, &bb, true, nan_prop, fmt, inst.has_modifier("ftz"))
}

pub(super) fn transfer_sub(
    inst: &PtxInst,
    st: &BlockState,
    env: FloatOpEnv,
    basis: Option<&SpecBasis>,
    new_tag: &mut Option<SoftmaxTag>,
    new_exp_tag: &mut Option<ExpRangeTag>,
) -> FloatInterval {
    let (Some(a), Some(b)) = (inst.operands.get(1), inst.operands.get(2)) else {
        return FloatInterval::unknown();
    };
    if let Some(exact_n) = try_transfer_magic_add_sub(true, a, b, st, env, new_exp_tag) {
        return exact_n;
    }
    let ba = eval_float_operand(a, env.fmt, st, basis);
    let bb = eval_float_operand(b, env.fmt, st, basis);
    let mut is_nonpos_diff = false;
    if let (Operand::Reg(ra), Operand::Reg(rb)) = (a, b) {
        match st.tags.get(rb) {
            Some(SoftmaxTag::MaxOf {
                m_old,
                live_scores,
                score_max_err,
                ..
            }) => {
                if m_old.as_deref() == Some(ra.as_str()) {
                    *new_tag = Some(SoftmaxTag::AlphaDiff {
                        m_new: rb.clone(),
                        log2e_scale_rel: None,
                    });
                    is_nonpos_diff = true;
                } else if live_scores.contains(ra) {
                    *new_tag = Some(SoftmaxTag::ProbDiff {
                        m_new: rb.clone(),
                        score: ra.clone(),
                        log2e_scale_rel: None,
                        score_max_err: ba.err.map(|e| e.max_abs_err).or(*score_max_err),
                    });
                    is_nonpos_diff = true;
                }
            }
            Some(SoftmaxTag::TileMax { leaf_scores, .. }) if leaf_scores.contains(ra) => {
                *new_tag = Some(SoftmaxTag::ProbDiff {
                    m_new: rb.clone(),
                    score: ra.clone(),
                    log2e_scale_rel: None,
                    score_max_err: ba.err.map(|e| e.max_abs_err),
                });
                is_nonpos_diff = true;
            }
            _ => {}
        }
    }
    if a == b && ba.is_strictly_finite() {
        return FloatInterval::finite_interval(Dy::ZERO, Dy::ZERO);
    }
    let mut res = eval_add_est(&ba, &neg_interval(bb), env.fmt, env.rmode, env.ftz);
    if is_nonpos_diff && res.not_nan() {
        // `m_old <= m_new` and `score <= m_new` by definition of `m_new = max(m_old, score)`.
        res.intrinsic_pos_inf = false;
        res.overflow_pos_inf = false;
        if let Some((lo, hi)) = res.finite_range {
            res.finite_range = Some((lo.min(Dy::ZERO), hi.min(Dy::ZERO)));
        }
        if let Some(mut e) = res.err {
            e.ideal_lo = e.ideal_lo.min(Dy::ZERO);
            e.ideal_hi = e.ideal_hi.min(Dy::ZERO);
            res.err = Some(e.tighten());
        }
    }
    res
}

pub(in super::super) fn eval_real_add_unrounded(
    a: &FloatInterval,
    b: &FloatInterval,
) -> FloatInterval {
    let unbounded_params: BTreeSet<String> = a
        .unbounded_params
        .union(&b.unbounded_params)
        .cloned()
        .collect();
    let a_non_neg_ideal = a.non_neg() && a.err.is_some_and(|e| e.ideal_lo >= Dy::ZERO);
    let b_non_neg_ideal = b.non_neg() && b.err.is_some_and(|e| e.ideal_lo >= Dy::ZERO);
    let ex2_pos_inf_min_ideal_exp = match (a.ex2_pos_inf_min_ideal_exp, b.ex2_pos_inf_min_ideal_exp)
    {
        (Some(za), Some(zb)) if a_non_neg_ideal && b_non_neg_ideal => Some(za.min(zb)),
        (Some(za), None) if a_non_neg_ideal && b.is_strictly_finite() && b_non_neg_ideal => {
            Some(za)
        }
        (None, Some(zb)) if b_non_neg_ideal && a.is_strictly_finite() && a_non_neg_ideal => {
            Some(zb)
        }
        _ => None,
    };
    let err = if (is_finite_or_exact_neg_inf(a) && b.is_strictly_finite())
        || (a.is_strictly_finite() && is_finite_or_exact_neg_inf(b))
        || ex2_pos_inf_min_ideal_exp.is_some()
    {
        a.err.zip(b.err).map(|(ea, eb)| err_add_unrounded(ea, eb))
    } else {
        None
    };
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
        ex2_pos_inf_min_ideal_exp,
        err,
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

pub(in super::super) fn eval_add_est(
    a: &FloatInterval,
    b: &FloatInterval,
    fmt: FloatFormat,
    rmode: FloatRoundMode,
    ftz: bool,
) -> FloatInterval {
    let a = a.clone().apply_input_ftz(fmt, ftz);
    let b = b.clone().apply_input_ftz(fmt, ftz);
    eval_real_add_unrounded(&a, &b).round_to_format(fmt, rmode, ftz, false)
}

pub(super) fn transfer_add(
    inst: &PtxInst,
    st: &BlockState,
    env: FloatOpEnv,
    ctx: &TransferCtx<'_>,
    new_tag: &mut Option<SoftmaxTag>,
    new_sq_lbs: &mut Option<BTreeMap<String, SqLowerBound>>,
    new_exp_tag: &mut Option<ExpRangeTag>,
) -> FloatInterval {
    let (Some(a), Some(b)) = (inst.operands.get(1), inst.operands.get(2)) else {
        return FloatInterval::unknown();
    };
    if let Some(exact_n) = try_transfer_magic_add_sub(false, a, b, st, env, new_exp_tag) {
        return exact_n;
    }
    let basis = ctx.spec_basis.as_ref();
    let ba = eval_float_operand(a, env.fmt, st, basis);
    let bb = eval_float_operand(b, env.fmt, st, basis);

    if let Some(sb) = try_online_softmax_denom_update(
        SoftmaxDenomUpdate::Add {
            a,
            b,
            ba: &ba,
            bb: &bb,
        },
        st,
        ctx,
        env,
    ) {
        return sb;
    }

    // Propagate square-dominance lower bounds across non-negative additions:
    // `fl(s + y) + (sub_hw + eta) >= (1 - u) * c_hw * x^2`.
    if ba.non_neg() && bb.non_neg() && !env.ftz {
        let (u, eta) = env.fmt.round_error(env.rmode, false);
        let keep_factor = Dy::ONE.sub_down(u);
        let mut merged: BTreeMap<String, SqLowerBound> = BTreeMap::new();
        for (op, other_est) in [(a, &bb), (b, &ba)] {
            if let Operand::Reg(r) = op
                && let Some(lbs) = st.sq_sum_lbs.get(r)
            {
                let other_ideal_non_neg = other_est.err.is_some_and(|e| e.ideal_lo >= Dy::ZERO);
                for (x, &lb) in lbs {
                    let c_hw = lb.c_hw.mul_down(keep_factor).cap_down(MAX_MANTISSA_BITS);
                    if c_hw > Dy::ZERO {
                        let next_lb = SqLowerBound {
                            c_hw,
                            sub_hw: lb.sub_hw.add_up(eta).cap_up(MAX_MANTISSA_BITS),
                            c_ideal: if other_ideal_non_neg {
                                lb.c_ideal
                            } else {
                                None
                            },
                        };
                        merged
                            .entry(x.clone())
                            .and_modify(|prev| *prev = SqLowerBound::tighten_max(*prev, next_lb))
                            .or_insert(next_lb);
                    }
                }
            }
        }
        if !merged.is_empty() {
            *new_sq_lbs = Some(merged);
        }
    }

    if let (Operand::Reg(ra), Operand::Reg(rb)) = (a, b) {
        if let (
            Some(SoftmaxTag::Prob {
                m_new,
                covered_scores,
                covered_shfl_masks,
                ex2_fmt,
                ex2_ftz,
                log2e_scale_rel,
                num_terms,
                red_depth,
                score_max_err,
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
                ex2_fmt: *ex2_fmt,
                ex2_ftz: *ex2_ftz,
                log2e_scale_rel: *log2e_scale_rel,
                num_terms: num_terms.saturating_mul(2),
                red_depth: red_depth.saturating_add(1),
                score_max_err: *score_max_err,
            });
        } else if let (
            Some(SoftmaxTag::ShflBfly { src_reg, xor_mask }),
            Some(SoftmaxTag::Prob {
                m_new,
                covered_scores,
                covered_shfl_masks,
                ex2_fmt,
                ex2_ftz,
                log2e_scale_rel,
                num_terms,
                red_depth,
                score_max_err,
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
                ex2_fmt: *ex2_fmt,
                ex2_ftz: *ex2_ftz,
                log2e_scale_rel: *log2e_scale_rel,
                num_terms: num_terms.saturating_mul(2),
                red_depth: red_depth.saturating_add(1),
                score_max_err: *score_max_err,
            });
        } else if let (
            Some(SoftmaxTag::Prob {
                m_new: ma,
                covered_scores: sa,
                covered_shfl_masks: msk_a,
                ex2_fmt: fa,
                ex2_ftz: ftza,
                log2e_scale_rel: la,
                num_terms: na,
                red_depth: da,
                score_max_err: ea,
            }),
            Some(SoftmaxTag::Prob {
                m_new: mb,
                covered_scores: sb,
                covered_shfl_masks: msk_b,
                ex2_fmt: fb,
                ex2_ftz: ftzb,
                log2e_scale_rel: lb,
                num_terms: nb,
                red_depth: db,
                score_max_err: eb,
            }),
        ) = (st.tags.get(ra), st.tags.get(rb))
            && ma == mb
            && fa == fb
        {
            let mut scores = sa.clone();
            scores.extend(sb.iter().cloned());
            let masks: BTreeSet<u32> = msk_a.intersection(msk_b).copied().collect();
            let (log2e_scale_rel, score_max_err) = match merge_log2e_scale_rel(*la, *lb) {
                Some(merged) => (merged, ea.zip(*eb).map(|(x, y)| x.max(y))),
                None => (None, None),
            };
            *new_tag = Some(SoftmaxTag::Prob {
                m_new: ma.clone(),
                covered_scores: scores,
                covered_shfl_masks: masks,
                ex2_fmt: *fa,
                ex2_ftz: *ftza || *ftzb,
                log2e_scale_rel,
                num_terms: na.saturating_add(*nb),
                red_depth: (*da).max(*db).saturating_add(1),
                score_max_err,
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
        ..
    }) = new_tag.as_ref()
        && let Some(SoftmaxTag::TileMax {
            leaf_scores,
            shfl_masks,
        }) = st.tags.get(m_new)
        && covered_scores == leaf_scores
        && shfl_masks.is_subset(covered_shfl_masks)
        && reg_float_est(st, m_new, env.fmt).is_some_and(|m| m.is_strictly_finite())
        && !res.intrinsic_nan
    {
        let hi = res.finite_range.map_or(Dy::ONE, |(_, h)| h.max(Dy::ONE));
        res.finite_range = Some((Dy::ONE, hi));
        res.intrinsic_neg_inf = false;
        res.overflow_neg_inf = false;
        if let Some(mut e) = res.err {
            e.ideal_lo = e.ideal_lo.max(Dy::ONE);
            e.ideal_hi = e.ideal_hi.max(e.ideal_lo);
            res.err = Some(e.tighten());
        }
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
            ex2_pos_inf_min_ideal_exp: None,
            err: if a.is_strictly_finite() {
                a.err.map(|ea| err_mul_unrounded(ea, ea, true))
            } else {
                None
            },
        };
        out.enforce_invariants();
        return out;
    }

    let unbounded_params: BTreeSet<String> = a
        .unbounded_params
        .union(&b.unbounded_params)
        .cloned()
        .collect();
    let finite_or_pos_scaled_neg_inf = (a.is_strictly_finite() && b.is_strictly_finite())
        || (is_finite_or_exact_neg_inf(a)
            && b.is_strictly_finite()
            && b.finite_range.is_some_and(|(lo, _)| lo > Dy::ZERO))
        || (is_finite_or_exact_neg_inf(b)
            && a.is_strictly_finite()
            && a.finite_range.is_some_and(|(lo, _)| lo > Dy::ZERO));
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
        ex2_pos_inf_min_ideal_exp: None,
        err: if finite_or_pos_scaled_neg_inf {
            a.err
                .zip(b.err)
                .map(|(ea, eb)| err_mul_unrounded(ea, eb, false))
        } else {
            None
        },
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
    let a = a.clone().apply_input_ftz(fmt, ftz);
    let b = b.clone().apply_input_ftz(fmt, ftz);
    eval_real_mul_unrounded(a_op, b_op, &a, &b).round_to_format(fmt, rmode, ftz, false)
}

pub(super) fn transfer_mul(
    inst: &PtxInst,
    st: &BlockState,
    env: FloatOpEnv,
    min_norm: Dy,
    ctx: &TransferCtx<'_>,
    new_tag: &mut Option<SoftmaxTag>,
    new_sq_lbs: &mut Option<BTreeMap<String, SqLowerBound>>,
) -> FloatInterval {
    let (Some(a), Some(b)) = (inst.operands.get(1), inst.operands.get(2)) else {
        return FloatInterval::unknown();
    };
    if env.fmt == FloatFormat::F32
        && let Some(prod) = try_eval_range_reduced_exp2_product(a, b, st, ctx)
    {
        return prod.round_to_format(env.fmt, env.rmode, env.ftz, false);
    }
    let basis = ctx.spec_basis.as_ref();
    let ba = eval_float_operand(a, env.fmt, st, basis);
    let bb = eval_float_operand(b, env.fmt, st, basis);

    // Propagate SoftmaxDiff tag across verified `* c_log2e` scaling (enclosing `log2(e)`).
    let (log2e_lo, log2e_hi) = dy_log2_e_bounds();
    for (diff_op, scale_op) in [(a, b), (b, a)] {
        if let Operand::Reg(ra) = diff_op
            && let Some(tag) = st.tags.get(ra)
        {
            let ob =
                eval_float_operand(scale_op, env.fmt, st, basis).apply_input_ftz(env.fmt, env.ftz);
            if ob.pos_lb(min_norm).is_some()
                && ob.is_strictly_finite()
                && let Some(obe) = ob.err
                && obe.ideal_lo <= log2e_hi
                && obe.ideal_hi >= log2e_lo
            {
                let ideal_span = dy_abs_diff_up(obe.ideal_lo, log2e_hi)
                    .max(dy_abs_diff_up(obe.ideal_hi, log2e_lo));
                let scale_rel = obe
                    .exact_rel
                    .mul_up(log2e_hi)
                    .add_up(obe.exact_abs)
                    .add_up(Dy::ONE.add_up(obe.exact_rel).mul_up(ideal_span))
                    .div_up(log2e_lo)
                    .map(|r| r.cap_up(MAX_MANTISSA_BITS));
                if let Some(s_rel) = scale_rel {
                    match tag {
                        SoftmaxTag::AlphaDiff {
                            m_new,
                            log2e_scale_rel: None,
                        } => {
                            *new_tag = Some(SoftmaxTag::AlphaDiff {
                                m_new: m_new.clone(),
                                log2e_scale_rel: Some(s_rel),
                            });
                            break;
                        }
                        SoftmaxTag::ProbDiff {
                            m_new,
                            score,
                            log2e_scale_rel: None,
                            score_max_err,
                        } => {
                            *new_tag = Some(SoftmaxTag::ProbDiff {
                                m_new: m_new.clone(),
                                score: score.clone(),
                                log2e_scale_rel: Some(s_rel),
                                score_max_err: *score_max_err,
                            });
                            break;
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    // Detect `l_old * alpha` step of online softmax.
    if let (Operand::Reg(ra), Operand::Reg(rb)) = (a, b) {
        let check_scaled = |l_reg: &str, alpha_reg: &str| {
            if let Some(SoftmaxTag::Alpha { m_new, .. }) = st.tags.get(alpha_reg) {
                let lb = eval_float_operand(&Operand::Reg(l_reg.to_string()), env.fmt, st, basis);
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

    // Track square-dominance lower bounds (`h * h` seeds `(1 - u, eta, 1)`; positive scaling
    // propagates `(c_hw * k_lo * (1 - u), sub_hw * k_hi + eta, c_ideal * k_ideal_lo)`).
    let (u_mul, eta_mul) = env.fmt.round_error(env.rmode, env.ftz);
    if !env.ftz {
        if a == b
            && let Operand::Reg(x) = a
            && ba.is_strictly_finite()
        {
            let mut m = BTreeMap::new();
            m.insert(
                x.clone(),
                SqLowerBound {
                    c_hw: Dy::ONE.sub_down(u_mul),
                    sub_hw: eta_mul,
                    c_ideal: ba.err.is_some().then_some(Dy::ONE),
                },
            );
            *new_sq_lbs = Some(m);
        } else {
            let mut scaled_map: BTreeMap<String, SqLowerBound> = BTreeMap::new();
            let keep = Dy::ONE.sub_down(u_mul);
            for (reg_op, factor_est) in [(a, &bb), (b, &ba)] {
                if let Operand::Reg(r) = reg_op
                    && let Some(lbs) = st.sq_sum_lbs.get(r)
                    && let Some(k_lo) = factor_est.pos_lb(min_norm)
                    && factor_est.is_strictly_finite()
                    && let Some((_, k_hi)) = factor_est.finite_range
                {
                    let eff_k = k_lo.mul_down(keep);
                    let k_ideal_lo = factor_est
                        .err
                        .and_then(|e| (e.ideal_lo > Dy::ZERO).then_some(e.ideal_lo));
                    for (x, &lb) in lbs {
                        let nc_hw = lb.c_hw.mul_down(eff_k).cap_down(MAX_MANTISSA_BITS);
                        if nc_hw > Dy::ZERO {
                            let next_lb = SqLowerBound {
                                c_hw: nc_hw,
                                sub_hw: lb
                                    .sub_hw
                                    .mul_up(k_hi)
                                    .add_up(eta_mul)
                                    .cap_up(MAX_MANTISSA_BITS),
                                c_ideal: lb
                                    .c_ideal
                                    .zip(k_ideal_lo)
                                    .map(|(ci, ki)| ci.mul_down(ki).cap_down(MAX_MANTISSA_BITS))
                                    .filter(|ci| *ci > Dy::ZERO),
                            };
                            scaled_map
                                .entry(x.clone())
                                .and_modify(|prev| {
                                    *prev = SqLowerBound::tighten_max(*prev, next_lb)
                                })
                                .or_insert(next_lb);
                        }
                    }
                }
            }
            if !scaled_map.is_empty() {
                *new_sq_lbs = Some(scaled_map);
            }
        }
    }

    let mut out = eval_mul_est(a, b, &ba, &bb, env.fmt, env.rmode, env.ftz);

    // Apply proven square-dominance product clamp (`|x * rsqrt(u)| <= hw_bound`, ideal <= ideal_bound).
    if let (Operand::Reg(ra), Operand::Reg(rb)) = (a, b) {
        let clamp_info = st
            .rsqrt_sq_lbs
            .get(rb)
            .and_then(|m| m.get(ra).copied().map(|b| (b, &ba)))
            .or_else(|| {
                st.rsqrt_sq_lbs
                    .get(ra)
                    .and_then(|m| m.get(rb).copied().map(|b| (b, &bb)))
            });
        if let Some((bound, x_est)) = clamp_info
            && out.is_strictly_finite()
            && let Some((x_lo, x_hi)) = x_est.finite_range
        {
            let x_hw_max = range_abs_max(x_lo, x_hi);
            let hw_bound = bound
                .hw_slope
                .add_up(x_hw_max.mul_up(bound.sfu_abs))
                .mul_up(Dy::ONE.add_up(u_mul))
                .add_up(eta_mul)
                .cap_up(MAX_MANTISSA_BITS);
            if let Some((lo, hi)) = out.finite_range {
                let new_lo = lo.max(hw_bound.neg());
                let new_hi = hi.min(hw_bound);
                if new_lo <= new_hi {
                    out.finite_range = Some((new_lo, new_hi));
                }
            }
            if let (Some(mut e), Some(ib)) = (out.err, bound.ideal_bound) {
                let new_ilo = e.ideal_lo.max(ib.neg());
                let new_ihi = e.ideal_hi.min(ib);
                if new_ilo <= new_ihi {
                    e.ideal_lo = new_ilo;
                    e.ideal_hi = new_ihi;
                    out.err = Some(e.tighten());
                }
            }
        }
    }

    // Apply coupled online-softmax quotient bound on `O * inv_l` (`rcp(l)` / `1.0 / l`).
    if let (Operand::Reg(ra), Operand::Reg(rb)) = (a, b) {
        let matched = match (st.tags.get(ra), st.tags.get(rb)) {
            (
                Some(SoftmaxTag::CoupledAccum {
                    group_id: go,
                    summary,
                }),
                Some(SoftmaxTag::CoupledInvDenom {
                    group_id: gl,
                    inv_rel,
                    inv_abs,
                }),
            ) if go == gl => Some((*summary, *inv_rel, *inv_abs, &ba)),
            (
                Some(SoftmaxTag::CoupledInvDenom {
                    group_id: gl,
                    inv_rel,
                    inv_abs,
                }),
                Some(SoftmaxTag::CoupledAccum {
                    group_id: go,
                    summary,
                }),
            ) if go == gl => Some((*summary, *inv_rel, *inv_abs, &bb)),
            _ => None,
        };
        if let Some((summary, inv_rel, inv_abs, o_est)) = matched
            && o_est.is_strictly_finite()
            && let Some((o_lo, o_hi)) = o_est.finite_range
        {
            let o_max_hw = range_abs_max(o_lo, o_hi);
            let div_rel = u_mul
                .add_up(inv_rel)
                .add_up(u_mul.mul_up(inv_rel))
                .cap_up(MAX_MANTISSA_BITS);
            let eff_inv_abs = if env.ftz {
                inv_abs.max(env.fmt.min_pos_normal())
            } else {
                inv_abs
            };
            let div_abs = Dy::ONE
                .add_up(u_mul)
                .mul_up(eff_inv_abs.mul_up(o_max_hw))
                .add_up(eta_mul)
                .cap_up(MAX_MANTISSA_BITS);
            apply_coupled_softmax_quotient(&mut out, &summary, div_rel, div_abs);
        }
    }

    out
}

pub(super) fn transfer_fma(
    inst: &PtxInst,
    st: &BlockState,
    env: FloatOpEnv,
    min_norm: Dy,
    ctx: &TransferCtx<'_>,
    new_sq_lbs: &mut Option<BTreeMap<String, SqLowerBound>>,
    new_exp_tag: &mut Option<ExpRangeTag>,
) -> FloatInterval {
    let (Some(a), Some(b), Some(c)) = (
        inst.operands.get(1),
        inst.operands.get(2),
        inst.operands.get(3),
    ) else {
        return FloatInterval::unknown();
    };
    if let Some(magic_est) = try_transfer_magic_fma(inst, a, b, c, st, env, new_exp_tag) {
        return magic_est;
    }
    let basis = ctx.spec_basis.as_ref();
    let bc = eval_float_operand(c, env.fmt, st, basis).apply_input_ftz(env.fmt, env.ftz);
    if env.fmt == FloatFormat::F32
        && let Some(prod) = try_eval_range_reduced_exp2_product(a, b, st, ctx)
    {
        return eval_real_add_unrounded(&prod, &bc)
            .round_to_format(env.fmt, env.rmode, env.ftz, false);
    }
    let ba = eval_float_operand(a, env.fmt, st, basis).apply_input_ftz(env.fmt, env.ftz);
    let bb = eval_float_operand(b, env.fmt, st, basis).apply_input_ftz(env.fmt, env.ftz);

    if let Some(sb) = try_online_softmax_denom_update(
        SoftmaxDenomUpdate::Fma {
            a,
            b,
            c,
            ba: &ba,
            bb: &bb,
            bc: &bc,
        },
        st,
        ctx,
        env,
    ) {
        return sb;
    }

    // Exact real product interval + C interval, then single-rounding into `fmt` (FMA has no
    // intermediate rounding between `a * b` and `+ c`).
    let prod = eval_real_mul_unrounded(a, b, &ba, &bb);

    // Propagate square-dominance lower bounds across non-negative FMA forms:
    // 1) `fma(x, x, c)` with `c >= 0` seeds `x^2`;
    // 2) `fma(a, b, s)` with `a * b >= 0` preserves `s`'s square lower bounds;
    // 3) `fma(s, k, eps)` / `fma(k, s, eps)` with `k_lo > 0`, `eps >= 0` scales `s`'s bounds.
    if !env.ftz && bc.non_neg() {
        let (u_fma, eta_fma) = env.fmt.round_error(env.rmode, false);
        let keep = Dy::ONE.sub_down(u_fma);
        let c_ideal_non_neg = bc.err.is_some_and(|e| e.ideal_lo >= Dy::ZERO);
        let mut merged: BTreeMap<String, SqLowerBound> = BTreeMap::new();
        let mut record = |x: &str, lb: SqLowerBound| {
            if lb.c_hw > Dy::ZERO {
                merged
                    .entry(x.to_string())
                    .and_modify(|prev| *prev = SqLowerBound::tighten_max(*prev, lb))
                    .or_insert(lb);
            }
        };

        if a == b
            && let Operand::Reg(x) = a
            && ba.is_strictly_finite()
        {
            record(
                x,
                SqLowerBound {
                    c_hw: keep,
                    sub_hw: eta_fma,
                    c_ideal: (ba.err.is_some() && c_ideal_non_neg).then_some(Dy::ONE),
                },
            );
        }

        if prod.non_neg()
            && let Operand::Reg(rc) = c
            && let Some(lbs) = st.sq_sum_lbs.get(rc)
        {
            let prod_ideal_non_neg = prod.err.is_some_and(|e| e.ideal_lo >= Dy::ZERO);
            for (x, &lb) in lbs {
                record(
                    x,
                    SqLowerBound {
                        c_hw: lb.c_hw.mul_down(keep).cap_down(MAX_MANTISSA_BITS),
                        sub_hw: lb.sub_hw.add_up(eta_fma).cap_up(MAX_MANTISSA_BITS),
                        c_ideal: if prod_ideal_non_neg { lb.c_ideal } else { None },
                    },
                );
            }
        }

        for (reg_op, factor_est) in [(a, &bb), (b, &ba)] {
            if let Operand::Reg(r) = reg_op
                && let Some(lbs) = st.sq_sum_lbs.get(r)
                && let Some(k_lo) = factor_est.pos_lb(min_norm)
                && factor_est.is_strictly_finite()
                && let Some((_, k_hi)) = factor_est.finite_range
            {
                let eff_k = k_lo.mul_down(keep);
                let k_ideal_lo = if c_ideal_non_neg {
                    factor_est
                        .err
                        .and_then(|e| (e.ideal_lo > Dy::ZERO).then_some(e.ideal_lo))
                } else {
                    None
                };
                for (x, &lb) in lbs {
                    let nc_hw = lb.c_hw.mul_down(eff_k).cap_down(MAX_MANTISSA_BITS);
                    let nsub_hw = lb
                        .sub_hw
                        .mul_up(k_hi)
                        .add_up(eta_fma)
                        .cap_up(MAX_MANTISSA_BITS);
                    let nc_ideal = lb
                        .c_ideal
                        .zip(k_ideal_lo)
                        .map(|(ci, ki)| ci.mul_down(ki).cap_down(MAX_MANTISSA_BITS))
                        .filter(|ci| *ci > Dy::ZERO);
                    record(
                        x,
                        SqLowerBound {
                            c_hw: nc_hw,
                            sub_hw: nsub_hw,
                            c_ideal: nc_ideal,
                        },
                    );
                }
            }
        }

        if !merged.is_empty() {
            *new_sq_lbs = Some(merged);
        }
    }

    eval_real_add_unrounded(&prod, &bc).round_to_format(env.fmt, env.rmode, env.ftz, false)
}

pub(super) fn transfer_div(
    inst: &PtxInst,
    st: &BlockState,
    env: FloatOpEnv,
    basis: Option<&SpecBasis>,
    new_tag: &mut Option<SoftmaxTag>,
) -> FloatInterval {
    let (Some(a), Some(b)) = (inst.operands.get(1), inst.operands.get(2)) else {
        return FloatInterval::unknown();
    };
    let ba = eval_float_operand(a, env.fmt, st, basis).apply_input_ftz(env.fmt, env.ftz);
    let bb = eval_float_operand(b, env.fmt, st, basis).apply_input_ftz(env.fmt, env.ftz);
    let approx = inst.has_modifier("approx");
    let full = inst.has_modifier("full");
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
        ex2_pos_inf_min_ideal_exp: None,
        err: None,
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

    // Unrounded division error envelope (including `+Inf` branch when `bb.ex2_pos_inf_min_ideal_exp`).
    let can_bound_err = ba.is_strictly_finite()
        && (bb.is_strictly_finite()
            || (!approx
                && bb.ex2_pos_inf_min_ideal_exp.is_some()
                && bb.not_nan()
                && !bb.may_neg_inf()));
    if can_bound_err
        && let (Some((blo, bhi)), Some(ea), Some(eb)) = (bb.finite_range, ba.err, bb.err)
        && let Some(mut div_err) = err_div_unrounded(ea, eb, blo, bhi)
    {
        if let Some(z_min) = bb.ex2_pos_inf_min_ideal_exp {
            if z_min > Dy::ZERO
                && let Some(inv_b) = dy_ex2_up(z_min.neg())
            {
                let a_imax = range_abs_max(ea.ideal_lo, ea.ideal_hi);
                let inf_branch_slack = a_imax.mul_up(inv_b);
                div_err = ErrorEnvelope::join(div_err, ErrorEnvelope::exact(Dy::ZERO, Dy::ZERO))
                    .add_abs_perturbation(inf_branch_slack);
                out.err = Some(div_err);
            }
        } else {
            out.err = Some(div_err);
        }
    }

    let (div_local_rel, div_local_abs, mut final_out) = if approx || full {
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
        out.err = out
            .err
            .map(|e| e.compose_local_error(sfu.rel_err, sfu.abs_err));
        (
            sfu.rel_err,
            sfu.abs_err,
            out.clamp_to_format_overflow(env.fmt, FloatRoundMode::Rn, false),
        )
    } else {
        let (u, eta) = env.fmt.round_error(env.rmode, env.ftz);
        (
            u,
            eta,
            out.round_to_format(env.fmt, env.rmode, env.ftz, false),
        )
    };

    // Tag `1.0 / l` as `CoupledInvDenom` when dividing exact `1.0` by a coupled softmax denominator.
    if let Operand::Reg(rb) = b
        && let Some(SoftmaxTag::CoupledDenom { group_id }) = st.tags.get(rb)
        && ba.is_strictly_finite()
        && ba.finite_range == Some((Dy::ONE, Dy::ONE))
        && ba.err.is_some_and(|e| e.max_abs_err.is_zero())
    {
        *new_tag = Some(SoftmaxTag::CoupledInvDenom {
            group_id: *group_id,
            inv_rel: div_local_rel,
            inv_abs: div_local_abs,
        });
    }

    // Apply coupled online-softmax quotient bound on `div(O, l)`.
    if let (Operand::Reg(ra), Operand::Reg(rb)) = (a, b)
        && let (
            Some(SoftmaxTag::CoupledAccum {
                group_id: go,
                summary,
            }),
            Some(SoftmaxTag::CoupledDenom { group_id: gl }),
        ) = (st.tags.get(ra), st.tags.get(rb))
        && go == gl
    {
        apply_coupled_softmax_quotient(&mut final_out, summary, div_local_rel, div_local_abs);
    }

    final_out
}

pub(super) fn transfer_rcp(
    inst: &PtxInst,
    st: &BlockState,
    env: FloatOpEnv,
    basis: Option<&SpecBasis>,
    new_tag: &mut Option<SoftmaxTag>,
) -> FloatInterval {
    let Some(src) = inst.operands.get(1) else {
        return FloatInterval::unknown();
    };
    let b = eval_float_operand(src, env.fmt, st, basis).apply_input_ftz(env.fmt, env.ftz);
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
        let err = if (b.is_strictly_finite()
            || (b.ex2_pos_inf_min_ideal_exp.is_some() && b.not_nan() && !b.may_neg_inf()))
            && let (Some((blo, bhi)), Some(eb)) = (b.finite_range, b.err)
            && let Some(re) = err_rcp_unrounded(eb, blo, bhi)
        {
            if let Some(z_min) = b.ex2_pos_inf_min_ideal_exp {
                if z_min > Dy::ZERO
                    && let Some(inv_b) = dy_ex2_up(z_min.neg())
                {
                    Some(
                        ErrorEnvelope::join(re, ErrorEnvelope::exact(Dy::ZERO, Dy::ZERO))
                            .add_abs_perturbation(inv_b),
                    )
                } else {
                    None
                }
            } else {
                Some(re)
            }
        } else {
            None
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
            ex2_pos_inf_min_ideal_exp: None,
            err,
        };
        let (inv_rel, inv_abs, final_out) = if approx {
            let d_hi = b.finite_range.map_or(env.fmt.max_finite(), |(_, h)| h);
            let sfu = sfu_envelope(SfuOp::RcpF32, d_lo, d_hi, env.ftz);
            out = pad_sfu_envelope(out, sfu.rel_err, sfu.abs_err, true);
            out.err = out
                .err
                .map(|e| e.compose_local_error(sfu.rel_err, sfu.abs_err));
            (
                sfu.rel_err,
                sfu.abs_err,
                out.clamp_to_format_overflow(env.fmt, FloatRoundMode::Rn, false),
            )
        } else {
            let (u, eta) = env.fmt.round_error(env.rmode, env.ftz);
            (
                u,
                eta,
                out.round_to_format(env.fmt, env.rmode, env.ftz, false),
            )
        };
        if let Operand::Reg(sr) = src
            && let Some(SoftmaxTag::CoupledDenom { group_id }) = st.tags.get(sr)
        {
            *new_tag = Some(SoftmaxTag::CoupledInvDenom {
                group_id: *group_id,
                inv_rel,
                inv_abs,
            });
        }
        return final_out;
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
        let err = if b.is_strictly_finite() {
            b.err.and_then(|eb| err_rcp_unrounded(eb, d_lo, d_hi))
        } else {
            None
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
            ex2_pos_inf_min_ideal_exp: None,
            err,
        };
        if approx {
            let sfu = sfu_envelope(SfuOp::RcpF32, d_lo, d_hi, env.ftz);
            out = pad_sfu_envelope(out, sfu.rel_err, sfu.abs_err, false);
            out.err = out
                .err
                .map(|e| e.compose_local_error(sfu.rel_err, sfu.abs_err));
            return out.clamp_to_format_overflow(env.fmt, FloatRoundMode::Rn, false);
        }
        return out.round_to_format(env.fmt, env.rmode, env.ftz, false);
    }

    FloatInterval::unknown()
}

pub(super) fn transfer_sqrt(
    inst: &PtxInst,
    st: &BlockState,
    env: FloatOpEnv,
    basis: Option<&SpecBasis>,
) -> FloatInterval {
    let Some(src) = inst.operands.get(1) else {
        return FloatInterval::unknown();
    };
    let b = eval_float_operand(src, env.fmt, st, basis).apply_input_ftz(env.fmt, env.ftz);
    if !b.non_neg() {
        return FloatInterval::unknown();
    }
    let finite_range = b.finite_range.and_then(|(lo, hi)| {
        let slo = lo.max(Dy::ZERO).sqrt_down()?;
        let shi = hi.max(Dy::ZERO).sqrt_up()?;
        Some((slo, shi))
    });
    let err = if b.is_strictly_finite()
        && let (Some((blo, _)), Some(eb)) = (b.finite_range, b.err)
    {
        err_sqrt_unrounded(eb, blo.max(Dy::ZERO))
    } else {
        None
    };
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
        ex2_pos_inf_min_ideal_exp: None,
        err,
    };
    if inst.has_modifier("approx") {
        let (xlo, xhi) = b.finite_range.unwrap_or((Dy::ZERO, env.fmt.max_finite()));
        let sfu = sfu_envelope(SfuOp::SqrtF32, xlo, xhi, env.ftz);
        out = pad_sfu_envelope(out, sfu.rel_err, sfu.abs_err, true);
        out.err = out
            .err
            .map(|e| e.compose_local_error(sfu.rel_err, sfu.abs_err));
        return out.clamp_to_format_overflow(env.fmt, FloatRoundMode::Rn, false);
    }
    out.round_to_format(env.fmt, env.rmode, env.ftz, false)
}

pub(super) fn transfer_rsqrt(
    inst: &PtxInst,
    st: &BlockState,
    fmt: FloatFormat,
    ftz: bool,
    basis: Option<&SpecBasis>,
    new_rsqrt_lbs: &mut Option<BTreeMap<String, RsqrtSqBound>>,
) -> FloatInterval {
    let Some(src) = inst.operands.get(1) else {
        return FloatInterval::unknown();
    };
    let b = eval_float_operand(src, fmt, st, basis).apply_input_ftz(fmt, ftz);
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
    let b_finite = b.is_strictly_finite();
    let err = if b_finite {
        b.err.and_then(|eb| err_rsqrt_unrounded(eb, lo))
    } else {
        None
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
        ex2_pos_inf_min_ideal_exp: None,
        err,
    };
    let xhi = b.finite_range.map_or(fmt.max_finite(), |(_, h)| h);
    let sfu = sfu_envelope(SfuOp::RsqrtF32, lo, xhi, ftz);
    out = pad_sfu_envelope(out, sfu.rel_err, sfu.abs_err, true);
    out.err = out
        .err
        .map(|e| e.compose_local_error(sfu.rel_err, sfu.abs_err));

    // Propagate square-dominance lower bounds `u_hw + sub_hw >= c_hw * x_hw^2` into
    // `|x_hw * rsqrt_hw(u_hw)| <= hw_slope + |x_hw|_max * sfu_abs` and ideal `<= 1 / sqrt(c_ideal)`.
    if let Operand::Reg(sr) = src
        && let Some(lbs) = st.sq_sum_lbs.get(sr)
        && b_finite
    {
        let sfu_scale = Dy::ONE.add_up(sfu.rel_err);
        let b_ideal_pos = b.err.is_some_and(|eb| eb.ideal_lo > Dy::ZERO);
        let mut derived = BTreeMap::new();
        for (x, &lb) in lbs {
            let ratio_sqrt = lb
                .sub_hw
                .div_up(lo)
                .and_then(|s| Dy::ONE.add_up(s).div_up(lb.c_hw))
                .and_then(Dy::sqrt_up);
            if let Some(sqrt_ratio) = ratio_sqrt {
                let hw_slope = sfu_scale.mul_up(sqrt_ratio).cap_up(MAX_MANTISSA_BITS);
                let ideal_bound = if b_ideal_pos {
                    lb.c_ideal
                        .and_then(|ci| ci.sqrt_down().and_then(|sc| Dy::ONE.div_up(sc)))
                        .map(|v| v.cap_up(MAX_MANTISSA_BITS))
                } else {
                    None
                };
                derived.insert(
                    x.clone(),
                    RsqrtSqBound {
                        hw_slope,
                        sfu_abs: sfu.abs_err,
                        ideal_bound,
                    },
                );
            }
        }
        if !derived.is_empty() {
            *new_rsqrt_lbs = Some(derived);
        }
    }

    out.clamp_to_format_overflow(fmt, FloatRoundMode::Rn, false)
}

pub(super) fn transfer_ex2(
    inst: &PtxInst,
    st: &BlockState,
    fmt: FloatFormat,
    ftz: bool,
    basis: Option<&SpecBasis>,
    new_tag: &mut Option<SoftmaxTag>,
    new_exp_tag: &mut Option<ExpRangeTag>,
) -> FloatInterval {
    let Some(src) = inst.operands.get(1) else {
        return FloatInterval::unknown();
    };
    tag_ex2_reduced(src, st, fmt, ftz, new_exp_tag);
    let b = eval_float_operand(src, fmt, st, basis).apply_input_ftz(fmt, ftz);
    if let Operand::Reg(sr) = src {
        match st.tags.get(sr) {
            Some(SoftmaxTag::AlphaDiff {
                m_new,
                log2e_scale_rel,
            }) => {
                *new_tag = Some(SoftmaxTag::Alpha {
                    m_new: m_new.clone(),
                    ex2_fmt: fmt,
                    ex2_ftz: ftz,
                    log2e_scale_rel: *log2e_scale_rel,
                });
            }
            Some(SoftmaxTag::ProbDiff {
                m_new,
                score,
                log2e_scale_rel,
                score_max_err,
            }) => {
                let mut covered_scores = BTreeSet::new();
                covered_scores.insert(score.clone());
                *new_tag = Some(SoftmaxTag::Prob {
                    m_new: m_new.clone(),
                    covered_scores,
                    covered_shfl_masks: BTreeSet::new(),
                    ex2_fmt: fmt,
                    ex2_ftz: ftz,
                    log2e_scale_rel: *log2e_scale_rel,
                    num_terms: 1,
                    red_depth: 0,
                    score_max_err: *score_max_err,
                });
            }
            _ => {}
        }
    }

    let b_may_neg_inf = b.may_neg_inf();
    let b_exact_neg_inf_only = b.intrinsic_neg_inf && !b.overflow_neg_inf;
    let mut out = FloatInterval {
        finite_range: None,
        intrinsic_pos_inf: b.intrinsic_pos_inf,
        intrinsic_neg_inf: false,
        overflow_pos_inf: b.overflow_pos_inf,
        overflow_neg_inf: false,
        intrinsic_nan: b.intrinsic_nan,
        overflow_nan: b.overflow_nan,
        unbounded_params: b.unbounded_params.clone(),
        is_neg_sentinel: false,
        ex2_pos_inf_min_ideal_exp: None,
        err: None,
    };
    let ov_exp = match fmt {
        FloatFormat::F16 => Dy::from_int(16),
        _ => Dy::from_int(128),
    };
    if b_may_neg_inf {
        out.finite_range = Some((Dy::ZERO, Dy::ZERO));
    }
    let mut overflowed_pos = false;
    if let Some((lo, hi)) = b.finite_range {
        let y_lo = dy_ex2_down(lo);
        if hi >= ov_exp {
            overflowed_pos = true;
            out.mark_overflow_pos_inf();
            out.finite_range = join_finite_ranges(out.finite_range, Some((y_lo, fmt.max_finite())));
        } else if let Some(y_hi) = dy_ex2_up(hi) {
            out.finite_range = join_finite_ranges(out.finite_range, Some((y_lo, y_hi)));
        } else {
            overflowed_pos = true;
            out.mark_overflow_pos_inf();
            out.finite_range = join_finite_ranges(out.finite_range, Some((y_lo, fmt.max_finite())));
        }
    }
    let clamp_unit = new_tag.is_some() && !out.intrinsic_nan;
    if clamp_unit {
        // `ex2(m_old - m_new)` and `ex2(score - m_new)` have non-positive input => output in `[0, 1]`.
        out.intrinsic_pos_inf = false;
        out.overflow_pos_inf = false;
        overflowed_pos = false;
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
    let (xlo, xhi) = b
        .finite_range
        .unwrap_or((fmt.max_finite().neg(), fmt.max_finite()));
    let sfu = sfu_envelope(sfu_op, xlo, xhi, ftz);

    // Compute unrounded `ex2` error envelope and compose SFU accuracy envelope.
    if b.is_exact_neg_inf() {
        out.err = Some(ErrorEnvelope::exact(Dy::ZERO, Dy::ZERO));
    } else if is_finite_or_exact_neg_inf(&b)
        && let Some(be) = b.err
    {
        let mut unrounded_err = if overflowed_pos && fmt == FloatFormat::F32 {
            // Finite branch (`z < 128`) relative bound `mu = 2^(E_a) - 1`; `+Inf` branch tracked
            // by `ex2_pos_inf_min_ideal_exp = Some(127 - E_a)` whenever `z_min > 0`.
            let z_min = Dy::from_int(127).sub_down(be.max_abs_err);
            if z_min > Dy::ZERO {
                dy_ex2_up(be.max_abs_err).map(|v| {
                    let mu = v.sub_up(Dy::ONE);
                    let y_lo = dy_ex2_down(be.ideal_lo);
                    let y_hi = fmt.max_finite();
                    out.ex2_pos_inf_min_ideal_exp = Some(z_min);
                    ErrorEnvelope {
                        ideal_lo: y_lo,
                        ideal_hi: y_hi,
                        mag_lo: y_lo,
                        mag_hi: y_hi,
                        exact_rel: mu,
                        exact_abs: Dy::ZERO,
                        mag_rel: mu,
                        mag_abs: Dy::ZERO,
                        max_abs_err: mu.mul_up(y_hi),
                    }
                    .tighten()
                })
            } else {
                None
            }
        } else {
            err_ex2_unrounded(be, xhi, clamp_unit)
        };
        if b_may_neg_inf && b_exact_neg_inf_only {
            unrounded_err = unrounded_err
                .map(|e| ErrorEnvelope::join(e, ErrorEnvelope::exact(Dy::ZERO, Dy::ZERO)));
        }
        out.err = unrounded_err.map(|e| e.compose_local_error(sfu.rel_err, sfu.abs_err));
    }

    out = pad_sfu_envelope(out, sfu.rel_err, sfu.abs_err, true);
    if clamp_unit && let Some((lo, hi)) = out.finite_range {
        out.finite_range = Some((lo.clamp(Dy::ZERO, Dy::ONE), hi.clamp(Dy::ZERO, Dy::ONE)));
    }
    out.clamp_to_format_overflow(fmt, FloatRoundMode::Rn, false)
}

pub(super) fn transfer_lg2(
    inst: &PtxInst,
    st: &BlockState,
    fmt: FloatFormat,
    ftz: bool,
    basis: Option<&SpecBasis>,
) -> FloatInterval {
    let Some(src) = inst.operands.get(1) else {
        return FloatInterval::unknown();
    };
    let b = eval_float_operand(src, fmt, st, basis).apply_input_ftz(fmt, ftz);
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
    let err = if b.is_strictly_finite() {
        b.err.and_then(|eb| err_lg2_unrounded(eb, lo))
    } else {
        None
    };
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
        ex2_pos_inf_min_ideal_exp: None,
        err,
    };
    let (xlo, xhi) = b
        .finite_range
        .unwrap_or((lo, FloatFormat::F32.max_finite()));
    let sfu = sfu_envelope(SfuOp::Lg2F32, xlo, xhi, ftz);
    out = pad_sfu_envelope(out, sfu.rel_err, sfu.abs_err, false);
    out.err = out
        .err
        .map(|e| e.compose_local_error(sfu.rel_err, sfu.abs_err));
    out.clamp_to_format_overflow(FloatFormat::F32, FloatRoundMode::Rn, false)
}

pub(super) fn transfer_tanh(
    inst: &PtxInst,
    st: &BlockState,
    fmt: FloatFormat,
    ftz: bool,
    basis: Option<&SpecBasis>,
) -> FloatInterval {
    let Some(src) = inst.operands.get(1) else {
        return FloatInterval::unknown();
    };
    let b = eval_float_operand(src, fmt, st, basis).apply_input_ftz(fmt, ftz);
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
    let err = if b.is_strictly_finite() {
        b.err
            .map(|eb| err_tanh_unrounded(eb).compose_local_error(sfu.rel_err, sfu.abs_err))
    } else {
        None
    };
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
        ex2_pos_inf_min_ideal_exp: None,
        err,
    };
    out.enforce_invariants();
    out
}

pub(super) fn transfer_trig(
    inst: &PtxInst,
    st: &BlockState,
    fmt: FloatFormat,
    basis: Option<&SpecBasis>,
) -> FloatInterval {
    let Some(src) = inst.operands.get(1) else {
        return FloatInterval::unknown();
    };
    let ftz = inst.has_modifier("ftz");
    let b = eval_float_operand(src, fmt, st, basis).apply_input_ftz(fmt, ftz);
    let b_may_intrinsic_inf = b.may_intrinsic_inf();
    let b_may_any_inf = b.may_pos_inf() || b.may_neg_inf();
    let is_sin = inst.opcode == "sin";
    let err = if b.is_strictly_finite()
        && let (Some((xlo, xhi)), Some(eb)) = (b.finite_range, b.err)
    {
        let sfu_op = if is_sin { SfuOp::SinF32 } else { SfuOp::CosF32 };
        let sfu = sfu_envelope(sfu_op, xlo, xhi, ftz);
        Some(err_trig_unrounded(eb, is_sin).compose_local_error(sfu.rel_err, sfu.abs_err))
    } else {
        None
    };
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
        ex2_pos_inf_min_ideal_exp: None,
        err,
    };
    if b_may_intrinsic_inf {
        out.intrinsic_nan = true;
        out.err = None;
    } else if b_may_any_inf {
        out.mark_overflow_nan();
        out.err = None;
    }
    out.enforce_invariants();
    out
}

pub(super) fn transfer_bitwise_float_idiom(
    inst: &PtxInst,
    st: &BlockState,
    basis: Option<&SpecBasis>,
    new_exp_tag: &mut Option<ExpRangeTag>,
) -> RegVal {
    let (Some(a), Some(b)) = (inst.operands.get(1), inst.operands.get(2)) else {
        return RegVal::Unknown;
    };
    match inst.opcode.as_str() {
        "shl" => {
            if let Some(scale_est) = try_transfer_magic_shl23(inst, a, b, st, new_exp_tag) {
                return RegVal::Scalar {
                    fmt: FloatFormat::F32,
                    est: scale_est,
                };
            }
            if matches!(b, Operand::ImmInt(16))
                && let RegVal::Packed {
                    dtype: SpecDType::Bf16,
                    est,
                } = eval_operand_reg_val(a, st, basis)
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
                } = eval_operand_reg_val(a, st, basis)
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
            match (op, mask32, eval_operand_reg_val(src_op, st, basis)) {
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
