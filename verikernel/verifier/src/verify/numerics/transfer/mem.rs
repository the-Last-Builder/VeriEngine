//! Memory load/store, constant-table, parameter, and shared-memory transfer functions.

use super::{
    TransferCtx, eval_float_operand, eval_operand_reg_val, inst_float_format, is_float_inst,
    ptx_float_mod_matches_dtype, wrap_float_reg,
};
use crate::hw_numerics::{Dy, FloatFormat, FloatRoundMode, bf16_to_f32, f16_to_f32};
use crate::ptx::ast::{Operand, PtxDataDecl, PtxInst, ptx_load_store_bytes};
use crate::ptx::sym::expr_as_const;
use crate::spec::{OpSpec, ParamSpec, SpecDType, ValueRange};
use crate::verify::functional::basis::SpecBasis;
use crate::verify::numerics::domain::{
    BlockState, FloatInterval, RegVal, SmemSpan, SmemSummary, is_wide_unbounded_dtype,
};
use std::collections::BTreeMap;
use verikernel_core::ir::LinearExpr;

pub(super) fn build_const_table_summaries(
    decls: &[PtxDataDecl],
    basis: Option<&SpecBasis>,
) -> BTreeMap<String, RegVal> {
    let mut out = BTreeMap::new();
    for d in decls {
        let Some(bytes) = &d.init_bytes else {
            continue;
        };
        let summary = match d.elem_type.as_str() {
            "f32" => {
                let mut acc: Option<FloatInterval> = None;
                for &chunk in bytes.as_chunks::<4>().0 {
                    let bits = u32::from_le_bytes(chunk);
                    let v = FloatInterval::from_f32_bits_with_basis(bits, basis);
                    acc = Some(match acc {
                        Some(prev) => FloatInterval::join(&prev, &v),
                        None => v,
                    });
                }
                acc.map(|est| RegVal::Scalar {
                    fmt: FloatFormat::F32,
                    est,
                })
            }
            "f64" => {
                let mut acc: Option<FloatInterval> = None;
                for &chunk in bytes.as_chunks::<8>().0 {
                    let bits = u64::from_le_bytes(chunk);
                    let v = FloatInterval::from_f64_bits(bits);
                    acc = Some(match acc {
                        Some(prev) => FloatInterval::join(&prev, &v),
                        None => v,
                    });
                }
                acc.map(|est| RegVal::Scalar {
                    fmt: FloatFormat::F64,
                    est,
                })
            }
            "bf16" => {
                let mut acc: Option<FloatInterval> = None;
                for &chunk in bytes.as_chunks::<2>().0 {
                    let bits = u16::from_le_bytes(chunk);
                    let v = FloatInterval::from_f32_bits(bf16_to_f32(bits).to_bits());
                    acc = Some(match acc {
                        Some(prev) => FloatInterval::join(&prev, &v),
                        None => v,
                    });
                }
                acc.map(|est| RegVal::Packed {
                    dtype: SpecDType::Bf16,
                    est,
                })
            }
            "f16" => {
                let mut acc: Option<FloatInterval> = None;
                for &chunk in bytes.as_chunks::<2>().0 {
                    let bits = u16::from_le_bytes(chunk);
                    let v = FloatInterval::from_f32_bits(f16_to_f32(bits).to_bits());
                    acc = Some(match acc {
                        Some(prev) => FloatInterval::join(&prev, &v),
                        None => v,
                    });
                }
                acc.map(|est| RegVal::Packed {
                    dtype: SpecDType::F16,
                    est,
                })
            }
            _ => None,
        };
        if let Some(rv) = summary {
            out.insert(d.name.clone(), rv);
        }
    }
    out
}

pub(in super::super) fn smem_span_from_offset(
    offset: &LinearExpr,
    width_bytes: u32,
    vars: &crate::ptx::VarTable,
) -> SmemSpan {
    if width_bytes == 0 {
        return SmemSpan::whole();
    }
    if let Some(off) = expr_as_const(offset)
        && off >= 0
    {
        return SmemSpan::bytes(off, i64::from(width_bytes));
    }
    if let Some((lo, hi)) = vars.expr_bounds(offset)
        && lo >= 0
        && hi >= lo
    {
        return SmemSpan {
            range: Some((lo, hi.saturating_add(i64::from(width_bytes)))),
        };
    }
    SmemSpan::whole()
}

/// Computes the outward-sound input [`FloatInterval`] for a floating/quantized `OpSpec` parameter.
pub(in super::super) fn spec_float_param_est(
    name: &str,
    dtype: SpecDType,
    value_range: Option<ValueRange>,
    positive: bool,
    require_finite: bool,
) -> FloatInterval {
    if let Some(vr) = value_range
        && let (Some(lo), Some(hi)) = (Dy::from_f64_exact(vr.min), Dy::from_f64_exact(vr.max))
    {
        return FloatInterval::finite_interval(lo, hi);
    }
    if !require_finite {
        return FloatInterval::unknown();
    }
    let Some(fmt) = FloatFormat::from_spec_dtype(dtype) else {
        return FloatInterval::unknown();
    };
    let max_f = fmt.max_finite();
    let mut min_f = if fmt == FloatFormat::Ue8m0 {
        Dy::pow2(-127)
    } else if fmt.spec().unsigned {
        Dy::ZERO
    } else {
        max_f.neg()
    };
    if positive {
        min_f = min_f.max(fmt.min_pos_normal());
    }
    let mut est = FloatInterval::finite_interval(min_f, max_f);
    if is_wide_unbounded_dtype(dtype) {
        est.unbounded_params.insert(name.to_string());
    }
    est
}

pub(super) fn spec_buffer_info(
    spec: &OpSpec,
    buf_name: &str,
) -> Option<(SpecDType, Option<ValueRange>)> {
    spec.params.iter().find_map(|p| match p {
        ParamSpec::Buffer {
            name,
            dtype,
            value_range,
            ..
        } if name == buf_name => Some((*dtype, *value_range)),
        _ => None,
    })
}

pub(super) fn record_shared_store(
    inst: &PtxInst,
    region_id: u32,
    byte_offset: &LinearExpr,
    width_bytes: u32,
    st: &mut BlockState,
    ctx: &TransferCtx<'_>,
) {
    let basis = ctx.spec_basis.as_ref();
    let span = smem_span_from_offset(byte_offset, width_bytes, &ctx.lowered.var_table);
    let Some(val_op) = inst.operands.get(1) else {
        st.smem
            .record_write(region_id, span, None, FloatInterval::unknown(), true);
        return;
    };
    let ops: Vec<&Operand> = match val_op {
        Operand::Tuple(items) => items.iter().collect(),
        other => vec![other],
    };
    if ops.is_empty() {
        st.smem
            .record_write(region_id, span, None, FloatInterval::unknown(), true);
        return;
    }

    let clear_err = st.inexact_control
        || inst
            .guard
            .as_ref()
            .is_some_and(|g| st.inexact_preds.contains(&g.pred_reg));

    if is_float_inst(inst) {
        let dtype_fmt = if inst.has_modifier("f32") {
            Some((SpecDType::F32, FloatFormat::F32))
        } else if inst.has_modifier("bf16") || inst.has_modifier("bf16x2") {
            Some((SpecDType::Bf16, FloatFormat::Bf16))
        } else if inst.has_modifier("f16") || inst.has_modifier("f16x2") {
            Some((SpecDType::F16, FloatFormat::F16))
        } else {
            None
        };
        let Some((dt, fmt)) = dtype_fmt else {
            st.smem
                .record_write(region_id, span, None, FloatInterval::unknown(), true);
            return;
        };
        let mut joined: Option<FloatInterval> = None;
        for op in ops {
            let est = eval_float_operand(op, fmt, st, basis);
            joined = Some(match joined {
                Some(prev) => FloatInterval::join(&prev, &est),
                None => est,
            });
        }
        let mut val = joined.unwrap_or_else(FloatInterval::unknown);
        if clear_err {
            val.err = None;
            val.ex2_pos_inf_min_ideal_exp = None;
        }
        st.smem.record_write(region_id, span, Some(dt), val, false);
        return;
    }

    // Raw bit store (`st.shared.b16`, `st.shared.u32`, `st.shared.v4.u32`).
    let mut dtype_acc: Option<SpecDType> = None;
    let mut val_acc: Option<FloatInterval> = None;
    let f32_vec_bytes = 4u32.saturating_mul(ops.len() as u32);
    for op in &ops {
        let (dt, est) = match eval_operand_reg_val(op, st, basis) {
            RegVal::Packed { dtype, est }
                if width_bytes > 0
                    && dtype.elem_bytes() > 0
                    && width_bytes.is_multiple_of(dtype.elem_bytes()) =>
            {
                (dtype, est)
            }
            RegVal::Scalar {
                fmt: FloatFormat::F32,
                est,
            } if width_bytes == f32_vec_bytes => (SpecDType::F32, est),
            _ => {
                st.smem
                    .record_write(region_id, span, None, FloatInterval::unknown(), true);
                return;
            }
        };
        if let Some(prev_dt) = dtype_acc
            && prev_dt != dt
        {
            st.smem
                .record_write(region_id, span, None, FloatInterval::unknown(), true);
            return;
        }
        dtype_acc = Some(dt);
        val_acc = Some(match val_acc {
            Some(prev) => FloatInterval::join(&prev, &est),
            None => est,
        });
    }
    if let (Some(dt), Some(mut val)) = (dtype_acc, val_acc) {
        if clear_err {
            val.err = None;
            val.ex2_pos_inf_min_ideal_exp = None;
        }
        st.smem.record_write(region_id, span, Some(dt), val, false);
    } else {
        st.smem
            .record_write(region_id, span, None, FloatInterval::unknown(), true);
    }
}

pub(super) fn transfer_ld_global(inst: &PtxInst, dst_count: u32, ctx: &TransferCtx<'_>) -> RegVal {
    let Some(site) = ctx.lowered.sites.global_sites.get(&inst.site_id) else {
        return RegVal::Unknown;
    };
    let Some((dt, vr)) = spec_buffer_info(ctx.spec, &site.buf_name) else {
        return RegVal::Unknown;
    };
    if !dt.is_float_or_quant() {
        return RegVal::Unknown;
    }
    let Some(load_bytes) = ptx_load_store_bytes(inst) else {
        return RegVal::Unknown;
    };
    let elem_b = dt.elem_bytes();
    if elem_b == 0 || load_bytes == 0 || load_bytes % elem_b != 0 {
        return RegVal::Unknown;
    }
    let est = super::buffer_est(
        ctx.inputs,
        &site.buf_name,
        dt,
        vr,
        ctx.spec.numerics.require_finite,
    );
    classify_typed_or_raw_load(inst, dst_count, dt, load_bytes, est)
}

pub(super) fn transfer_multimem_ld_reduce(
    inst: &PtxInst,
    dst_count: u32,
    ctx: &TransferCtx<'_>,
) -> RegVal {
    let Some(site) = ctx.lowered.sites.global_sites.get(&inst.site_id) else {
        return RegVal::Unknown;
    };
    let Some((dt, vr)) = spec_buffer_info(ctx.spec, &site.buf_name) else {
        return RegVal::Unknown;
    };
    if !dt.is_float_or_quant() {
        return RegVal::Unknown;
    }
    let Some(load_bytes) = ptx_load_store_bytes(inst) else {
        return RegVal::Unknown;
    };
    let elem_b = dt.elem_bytes();
    if elem_b == 0 || load_bytes == 0 || !load_bytes.is_multiple_of(elem_b) {
        return RegVal::Unknown;
    }
    let Some(ws_e) = ctx.lowered.launch_contract.world_size.as_ref() else {
        return RegVal::Unknown;
    };
    let Some(ws_max) = ctx
        .lowered
        .var_table
        .expr_max_val(ws_e)
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&w| (2..=64).contains(&w))
    else {
        return RegVal::Unknown;
    };
    let elem_est = super::buffer_est(
        ctx.inputs,
        &site.buf_name,
        dt,
        vr,
        ctx.spec.numerics.require_finite,
    );
    let out_fmt = inst_float_format(inst);
    let acc_fmt = if inst.modifiers.iter().any(|m| m == "acc::f32") || out_fmt == FloatFormat::F32 {
        FloatFormat::F32
    } else {
        out_fmt
    };
    let mut acc = elem_est.clone();
    for _ in 1..ws_max {
        acc = super::arith::eval_add_est(&acc, &elem_est, acc_fmt, FloatRoundMode::Rn, false);
    }
    let final_est = if out_fmt != acc_fmt {
        acc.round_to_format(out_fmt, FloatRoundMode::Rn, false, false)
    } else {
        acc
    };
    if inst.has_modifier("bf16x2") && dt == SpecDType::Bf16 {
        return RegVal::Packed {
            dtype: SpecDType::Bf16,
            est: final_est,
        };
    }
    if inst.has_modifier("f16x2") && dt == SpecDType::F16 {
        return RegVal::Packed {
            dtype: SpecDType::F16,
            est: final_est,
        };
    }
    classify_typed_or_raw_load(inst, dst_count, dt, load_bytes, final_est)
}

pub(super) fn transfer_ld_shared(
    inst: &PtxInst,
    dst_count: u32,
    ctx: &TransferCtx<'_>,
    smem: &SmemSummary,
) -> RegVal {
    let Some(site) = ctx.lowered.sites.shared_sites.get(&inst.site_id) else {
        return RegVal::Unknown;
    };
    let span = smem_span_from_offset(&site.byte_offset, site.width_bytes, &ctx.lowered.var_table);
    let Some((dt, val)) = smem.read_verified(site.region_id, span, ctx.verified_smem_regions)
    else {
        return RegVal::Unknown;
    };
    let Some(load_bytes) = ptx_load_store_bytes(inst) else {
        return RegVal::Unknown;
    };
    let elem_b = dt.elem_bytes();
    if elem_b == 0 || load_bytes == 0 || load_bytes % elem_b != 0 {
        return RegVal::Unknown;
    }
    classify_typed_or_raw_load(inst, dst_count, dt, load_bytes, val)
}

fn classify_typed_or_raw_load(
    inst: &PtxInst,
    dst_count: u32,
    dt: SpecDType,
    load_bytes: u32,
    est: FloatInterval,
) -> RegVal {
    let elem_b = dt.elem_bytes();
    let count = dst_count.max(1);
    if is_float_inst(inst) {
        let expected_scalar = elem_b.saturating_mul(count);
        let expected_packed2 = expected_scalar.saturating_mul(2);
        let packed2_mod = inst.has_modifier("bf16x2") || inst.has_modifier("f16x2");
        if ptx_float_mod_matches_dtype(inst, dt)
            && (load_bytes == expected_scalar || (packed2_mod && load_bytes == expected_packed2))
        {
            wrap_float_reg(inst_float_format(inst), est)
        } else {
            RegVal::Unknown
        }
    } else if dt == SpecDType::F32 && load_bytes == 4u32.saturating_mul(count) {
        RegVal::Scalar {
            fmt: FloatFormat::F32,
            est,
        }
    } else if elem_b > 0 && load_bytes > 0 && load_bytes.is_multiple_of(elem_b) {
        RegVal::Packed { dtype: dt, est }
    } else {
        RegVal::Unknown
    }
}

pub(super) fn transfer_ldmatrix(
    inst: &PtxInst,
    ctx: &TransferCtx<'_>,
    smem: &SmemSummary,
) -> RegVal {
    let Some(site) = ctx.lowered.sites.shared_sites.get(&inst.site_id) else {
        return RegVal::Unknown;
    };
    let span = smem_span_from_offset(&site.byte_offset, site.width_bytes, &ctx.lowered.var_table);
    let Some((dt, val)) = smem.read_verified(site.region_id, span, ctx.verified_smem_regions)
    else {
        return RegVal::Unknown;
    };
    if !dt.is_float_or_quant() {
        return RegVal::Unknown;
    }
    RegVal::Packed {
        dtype: dt,
        est: val,
    }
}

pub(super) fn transfer_ld_param(inst: &PtxInst, ctx: &TransferCtx<'_>) -> RegVal {
    let param_name = match inst.operands.get(1) {
        Some(Operand::Mem { base, offset: 0 }) => base.as_str(),
        Some(Operand::Ident(base)) => base.as_str(),
        _ => return RegVal::Unknown,
    };
    let spec_name = ctx
        .lowered
        .sites
        .param_to_spec
        .get(param_name)
        .map(String::as_str)
        .unwrap_or(param_name);
    if spec_name == "zero" {
        return if is_float_inst(inst) {
            wrap_float_reg(
                inst_float_format(inst),
                FloatInterval::finite_interval(Dy::ZERO, Dy::ZERO),
            )
        } else {
            RegVal::Unknown
        };
    }
    let Some(ParamSpec::Scalar {
        name,
        dtype,
        positive,
        value_range,
        ..
    }) = ctx.spec.params.iter().find(|p| p.name() == spec_name)
    else {
        return RegVal::Unknown;
    };
    if !dtype.is_float_or_quant() {
        return RegVal::Unknown;
    }
    let est = spec_float_param_est(
        name,
        *dtype,
        *value_range,
        *positive,
        ctx.spec.numerics.require_finite,
    );
    if is_float_inst(inst) {
        if ptx_float_mod_matches_dtype(inst, *dtype) {
            wrap_float_reg(inst_float_format(inst), est)
        } else {
            RegVal::Unknown
        }
    } else if let Some(load_bytes) = ptx_load_store_bytes(inst) {
        if *dtype == SpecDType::F32 && load_bytes == 4 {
            RegVal::Scalar {
                fmt: FloatFormat::F32,
                est,
            }
        } else if dtype.elem_bytes() > 0 && load_bytes > 0 && load_bytes % dtype.elem_bytes() == 0 {
            RegVal::Packed { dtype: *dtype, est }
        } else {
            RegVal::Unknown
        }
    } else {
        RegVal::Unknown
    }
}

pub(super) fn transfer_ld_const(inst: &PtxInst, dst_count: u32, ctx: &TransferCtx<'_>) -> RegVal {
    let table_name = ctx
        .lowered
        .sites
        .global_sites
        .get(&inst.site_id)
        .map(|s| s.buf_name.as_str())
        .or_else(|| match inst.operands.get(1) {
            Some(Operand::Mem { base, .. }) => Some(base.as_str()),
            _ => None,
        });
    let Some(name) = table_name else {
        return RegVal::Unknown;
    };
    let Some(entry) = ctx.const_tables.get(name) else {
        return RegVal::Unknown;
    };
    let Some(load_bytes) = ptx_load_store_bytes(inst) else {
        return RegVal::Unknown;
    };
    let count = dst_count.max(1);
    match entry {
        RegVal::Scalar { fmt, est } => {
            let elem_b = if *fmt == FloatFormat::F64 { 8u32 } else { 4u32 };
            if load_bytes != elem_b.saturating_mul(count) {
                return RegVal::Unknown;
            }
            if is_float_inst(inst) && inst_float_format(inst) != *fmt {
                return RegVal::Unknown;
            }
            RegVal::Scalar {
                fmt: *fmt,
                est: est.clone(),
            }
        }
        RegVal::Packed { dtype, est } => {
            let elem_b = dtype.elem_bytes();
            if elem_b == 0 || load_bytes == 0 || load_bytes % elem_b != 0 {
                return RegVal::Unknown;
            }
            classify_typed_or_raw_load(inst, dst_count, *dtype, load_bytes, est.clone())
        }
        RegVal::Unknown => RegVal::Unknown,
    }
}

/// Extracts the sound stored element interval for a `st.global` instruction targeting `dst_dtype`.
pub(in super::super) fn extract_global_store_value(
    inst: &PtxInst,
    dst_dtype: SpecDType,
    st: &BlockState,
    basis: Option<&SpecBasis>,
) -> FloatInterval {
    let Some(val_op) = inst.operands.get(1) else {
        return FloatInterval::unknown();
    };
    let ops: Vec<&Operand> = match val_op {
        Operand::Tuple(items) => items.iter().collect(),
        other => vec![other],
    };
    if ops.is_empty() {
        return FloatInterval::unknown();
    }
    let Some(dst_fmt) = FloatFormat::from_spec_dtype(dst_dtype) else {
        return FloatInterval::unknown();
    };

    let mut joined: Option<FloatInterval> = None;
    if is_float_inst(inst) {
        if !ptx_float_mod_matches_dtype(inst, dst_dtype) {
            return FloatInterval::unknown();
        }
        for op in &ops {
            let elem = eval_float_operand(op, dst_fmt, st, basis);
            joined = Some(match joined {
                Some(prev) => FloatInterval::join(&prev, &elem),
                None => elem,
            });
        }
        return joined.unwrap_or_else(FloatInterval::unknown);
    }

    let Some(store_bytes) = ptx_load_store_bytes(inst) else {
        return FloatInterval::unknown();
    };
    let elem_b = dst_dtype.elem_bytes();
    if elem_b == 0 || store_bytes == 0 || store_bytes % elem_b != 0 {
        return FloatInterval::unknown();
    }
    let f32_vec_bytes = 4u32.saturating_mul(ops.len() as u32);
    for op in &ops {
        let elem = match eval_operand_reg_val(op, st, basis) {
            RegVal::Packed { dtype, est } if dtype == dst_dtype => est,
            RegVal::Scalar {
                fmt: FloatFormat::F32,
                est,
            } if dst_dtype == SpecDType::F32 && store_bytes == f32_vec_bytes => est,
            _ => FloatInterval::unknown(),
        };
        joined = Some(match joined {
            Some(prev) => FloatInterval::join(&prev, &elem),
            None => elem,
        });
    }
    joined.unwrap_or_else(FloatInterval::unknown)
}
