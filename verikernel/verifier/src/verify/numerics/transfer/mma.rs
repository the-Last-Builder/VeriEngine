//! Tensor Core `mma.sync` transfer functions and unrounded K-term dot-product evaluation.

use super::arith::{eval_real_add_unrounded, eval_real_mul_unrounded};
use super::{eval_float_operand, eval_operand_reg_val, wrap_float_reg};
use crate::hw_numerics::{Dy, FloatFormat, FloatRoundMode, MAX_MANTISSA_BITS, mma_step_error};
use crate::ptx::ast::{Operand, PtxInst};
use crate::spec::SpecDType;
use crate::verify::numerics::domain::{
    BlockState, FloatInterval, IntRange, RegVal, invalidate_stale_softmax_tags, range_abs_max,
};
use verikernel_core::ir::MmaKind;

/// Classifies canonical `sm_120`/`sm_120a` `mma.sync` instructions into `(kind, out_is_f16)`.
pub(in super::super) fn detect_mma_kind(inst: &PtxInst) -> Option<(MmaKind, bool)> {
    if inst.has_modifier("m16n8k64") && inst.has_modifier("kind::mxf4nvf4") {
        return Some((MmaKind::M16N8K64NvFp4, false));
    }
    if inst.has_modifier("m16n8k32") && inst.has_modifier("kind::mxf8f6f4") {
        return Some((MmaKind::M16N8K32MxFp8, false));
    }
    if inst.has_modifier("m16n8k16") {
        let dtypes: Vec<&str> = inst
            .modifiers
            .iter()
            .map(String::as_str)
            .filter(|m| matches!(*m, "f32" | "f16" | "bf16"))
            .collect();
        let out_is_f16 = dtypes.first().copied() == Some("f16");
        if dtypes.get(1).copied() == Some("bf16") {
            return Some((MmaKind::M16N8K16Bf16, out_is_f16));
        }
        if dtypes.get(1).copied() == Some("f16") {
            return Some((MmaKind::M16N8K16F16, out_is_f16));
        }
    }
    None
}

/// Evaluates the exact unrounded K-term dot-product interval `sum_{k=0..K-1} a_k * b_k (* sfa * sfb)`
/// for `inst`, requiring exact packed `RegVal::Packed` dtype matches on `A`, `B`, `sfa`, and `sfb`.
pub(in super::super) fn eval_mma_dot_unrounded(
    inst: &PtxInst,
    kind: MmaKind,
    st: &BlockState,
) -> Option<FloatInterval> {
    let (exp_a, exp_b, exp_scale, k_len) = match kind {
        MmaKind::M16N8K16Bf16 => (SpecDType::Bf16, SpecDType::Bf16, None, 16i64),
        MmaKind::M16N8K16F16 => (SpecDType::F16, SpecDType::F16, None, 16i64),
        MmaKind::M16N8K32MxFp8 => (
            SpecDType::E4m3,
            SpecDType::E4m3,
            Some(SpecDType::Ue8m0),
            32i64,
        ),
        MmaKind::M16N8K64NvFp4 => (
            SpecDType::E2m1x2,
            SpecDType::E2m1x2,
            Some(SpecDType::Ue4m3),
            64i64,
        ),
    };

    let a_est = extract_mma_packed_tuple(inst.operands.get(1), exp_a, st)?;
    let b_est = extract_mma_packed_tuple(inst.operands.get(2), exp_b, st)?;
    let mut prod = eval_real_mul_unrounded(&Operand::Discard, &Operand::ImmInt(0), &a_est, &b_est);

    if let Some(sdt) = exp_scale {
        let sa = extract_mma_packed_operand(inst.operands.get(4), sdt, st)?;
        let sb = extract_mma_packed_operand(inst.operands.get(6), sdt, st)?;
        let s_prod = eval_real_mul_unrounded(&Operand::Discard, &Operand::ImmInt(0), &sa, &sb);
        prod = eval_real_mul_unrounded(&Operand::Discard, &Operand::ImmInt(0), &prod, &s_prod);
    }

    let k_est = FloatInterval::finite_interval(Dy::from_int(k_len), Dy::from_int(k_len));
    Some(eval_real_mul_unrounded(
        &Operand::Discard,
        &Operand::ImmInt(0),
        &prod,
        &k_est,
    ))
}

pub(super) fn transfer_mma(inst: &PtxInst, st: &mut BlockState) {
    let Some(Operand::Tuple(d_ops)) = inst.operands.first() else {
        return;
    };
    let d_regs: Vec<&str> = d_ops
        .iter()
        .filter_map(|o| match o {
            Operand::Reg(r) if r != "_" => Some(r.as_str()),
            _ => None,
        })
        .collect();
    if d_regs.is_empty() {
        return;
    }

    let Some((kind, out_is_f16)) = detect_mma_kind(inst) else {
        for &r in &d_regs {
            invalidate_stale_softmax_tags(&mut st.tags, r);
            st.regs.insert(r.to_string(), RegVal::Unknown);
            st.tags.remove(r);
            st.int_ranges.remove(r);
        }
        return;
    };

    let dot_opt = eval_mma_dot_unrounded(inst, kind, st);
    let c_ests: Vec<FloatInterval> = match inst.operands.get(3) {
        Some(Operand::Tuple(c_ops)) => c_ops
            .iter()
            .map(|c_op| {
                if out_is_f16 {
                    eval_f16_mma_accum_operand(c_op, st)
                } else {
                    eval_float_operand(c_op, FloatFormat::F32, st)
                }
            })
            .collect(),
        _ => Vec::new(),
    };

    let out_fmt = if out_is_f16 {
        FloatFormat::F16
    } else {
        FloatFormat::F32
    };
    let (step_rel, step_abs) = mma_step_error(kind, out_is_f16);

    let mut new_vals = Vec::with_capacity(d_regs.len());
    for idx in 0..d_regs.len() {
        let reg_val = if let Some(dot) = &dot_opt {
            let c_est = c_ests
                .get(idx)
                .cloned()
                .unwrap_or_else(FloatInterval::unknown);
            let mut sum = eval_real_add_unrounded(dot, &c_est);
            // Add hardware BFMA truncation & rounding slack (`mma_step_error`).
            if let Some((lo, hi)) = sum.finite_range {
                let mag = range_abs_max(lo, hi);
                let slack = mag.mul_up(step_rel).add_up(step_abs);
                sum.finite_range = Some((
                    lo.sub_down(slack).cap_down(MAX_MANTISSA_BITS),
                    hi.add_up(slack).cap_up(MAX_MANTISSA_BITS),
                ));
            }
            // Exponent > emax overflows to +/-Inf on both `HMMA.F32` (RZ) and `HMMA.F16` (RNE).
            let out = sum.clamp_to_format_overflow(out_fmt, FloatRoundMode::Rn, false);
            wrap_float_reg(out_fmt, out)
        } else {
            RegVal::Unknown
        };
        new_vals.push(reg_val);
    }

    for (&r, val) in d_regs.iter().zip(new_vals) {
        invalidate_stale_softmax_tags(&mut st.tags, r);
        if inst.guard.is_some() {
            let prev = st.regs.get(r).cloned().unwrap_or(RegVal::Unknown);
            st.regs.insert(r.to_string(), RegVal::join(&prev, &val));
        } else {
            st.regs.insert(r.to_string(), val);
        }
        st.tags.remove(r);
        st.int_ranges.remove(r);
    }
}

fn eval_f16_mma_accum_operand(c_op: &Operand, st: &BlockState) -> FloatInterval {
    match eval_operand_reg_val(c_op, st) {
        RegVal::Packed {
            dtype: SpecDType::F16,
            est,
        } => est,
        _ => match c_op {
            Operand::Reg(r) if st.int_ranges.get(r) == Some(&IntRange { lo: 0, hi: 0 }) => {
                FloatInterval::finite_interval(Dy::ZERO, Dy::ZERO)
            }
            Operand::ImmInt(0) => FloatInterval::finite_interval(Dy::ZERO, Dy::ZERO),
            _ => FloatInterval::unknown(),
        },
    }
}

fn extract_mma_packed_tuple(
    op: Option<&Operand>,
    expected: SpecDType,
    st: &BlockState,
) -> Option<FloatInterval> {
    let Operand::Tuple(items) = op? else {
        return None;
    };
    let mut acc: Option<FloatInterval> = None;
    for item in items {
        let est = extract_mma_packed_operand(Some(item), expected, st)?;
        acc = Some(match acc {
            None => est,
            Some(prev) => FloatInterval::join(&prev, &est),
        });
    }
    acc
}

fn extract_mma_packed_operand(
    op: Option<&Operand>,
    expected: SpecDType,
    st: &BlockState,
) -> Option<FloatInterval> {
    match eval_operand_reg_val(op?, st) {
        RegVal::Packed { dtype, est } if dtype == expected => Some(est),
        _ => None,
    }
}
