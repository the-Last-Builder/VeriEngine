//! SMT-LIB2 `QF_LIA` / `QF_NIA` assertion emitters for certified `verikernel-core`
//! `ArithObligation`s (bounds, disjointness, swizzle alignment, overflow, and loop termination).

use super::shared_init::emit_shared_read_initialized_qflia;
use super::{
    ClonedVarSets, ObligationContext, emit_physical_smem_byte_expr, fmt_cmp_op, fmt_int,
    fmt_linear_cmp, fmt_linear_cmp_by_set, fmt_linear_expr, fmt_linear_expr_by_set,
    xor_swizzle_bits,
};
use crate::ptx::VarTable;
use crate::ptx::sym::{expr_scale, expr_sub};
use crate::spec::BufferElemInvariant;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use verikernel_core::ir::{
    ArithObligation, AtomicScope, CmpOp, LinearCmp, LinearExpr, LoopBound, LoopKind, MmaKind,
    SwizzleKind,
};

#[allow(clippy::too_many_arguments)]
fn can_elide_bijective_same_swizzle(
    byte_offset: &LinearExpr,
    swizzle: SwizzleKind,
    swizzle_row: &Option<LinearExpr>,
    width_bytes: u32,
    other_byte_offset: &LinearExpr,
    other_swizzle: SwizzleKind,
    other_swizzle_row: &Option<LinearExpr>,
    other_width_bytes: u32,
    vars: &VarTable,
) -> bool {
    if swizzle != other_swizzle {
        return false;
    }
    let Some(bits) = xor_swizzle_bits(swizzle) else {
        return false;
    };
    let (Some(r1), Some(r2)) = (swizzle_row.as_ref(), other_swizzle_row.as_ref()) else {
        return false;
    };
    if width_bytes == 0
        || other_width_bytes == 0
        || width_bytes > 16
        || other_width_bytes > 16
        || !width_bytes.is_power_of_two()
        || !other_width_bytes.is_power_of_two()
    {
        return false;
    }
    if !vars.expr_is_provably_nonneg(byte_offset)
        || !vars.expr_is_provably_nonneg(other_byte_offset)
        || !vars.expr_is_multiple_of(byte_offset, i64::from(width_bytes))
        || !vars.expr_is_multiple_of(other_byte_offset, i64::from(other_width_bytes))
    {
        return false;
    }
    let period = 16i64 << bits;
    let w1 = i64::from(width_bytes);
    let w2 = i64::from(other_width_bytes);
    for k in [1i64, 2, 4, 8] {
        let pitch = period * k;
        let rem1 = expr_sub(byte_offset, &expr_scale(r1, pitch));
        let rem2 = expr_sub(other_byte_offset, &expr_scale(r2, pitch));
        if let (Some((lo1, hi1)), Some((lo2, hi2))) =
            (vars.expr_bounds(&rem1), vars.expr_bounds(&rem2))
            && lo1 >= 0
            && hi1 + w1 <= pitch
            && lo2 >= 0
            && hi2 + w2 <= pitch
        {
            return true;
        }
    }
    false
}

fn checked_dim_upper(dim: &LinearExpr, vars: &VarTable) -> Option<i64> {
    if dim.terms.is_empty() {
        return (dim.constant > 0).then_some(dim.constant);
    }
    if dim.terms.len() == 1 && dim.terms[0].coeff > 0 {
        let max_c = vars.get(dim.terms[0].var_id)?.max_val?;
        let prod = dim.terms[0].coeff.checked_mul(max_c)?;
        return dim.constant.checked_add(prod).filter(|&u| u > 0);
    }
    None
}

fn fmt_or(clauses: &[String]) -> String {
    match clauses.len() {
        0 => "false".to_string(),
        1 => clauses[0].clone(),
        _ => format!("(or {})", clauses.join(" ")),
    }
}

/// Builds the N-D Horner linear element offset `(...((c_{r-1}*d_{r-2} + c_{r-2})...)*d_0 + c_0)`
/// using sound `QF_LIA` upper bounds when available and returning `used_nia = true` only when an
/// unbounded symbolic product requires `QF_NIA`.
fn build_horner_u32_offset_smt(
    coords: &[LinearExpr],
    dims: &[LinearExpr],
    vars: &VarTable,
) -> (String, bool) {
    let rank = dims.len();
    let mut acc_smt = fmt_linear_expr(&coords[rank - 1], "");
    let mut acc_const = coords[rank - 1]
        .terms
        .is_empty()
        .then_some(coords[rank - 1].constant);
    let mut used_nia = false;
    for a in (0..rank - 1).rev() {
        let dim_a = &dims[a];
        let mul_term = if dim_a.terms.is_empty() {
            acc_const = acc_const.and_then(|v| v.checked_mul(dim_a.constant));
            format!("(* {} {acc_smt})", fmt_int(dim_a.constant))
        } else if let Some(av) = acc_const {
            acc_const = None;
            format!("(* {} {})", fmt_int(av), fmt_linear_expr(dim_a, ""))
        } else if let Some(upper) = checked_dim_upper(dim_a, vars) {
            acc_const = None;
            format!("(* {} {acc_smt})", fmt_int(upper))
        } else {
            acc_const = None;
            used_nia = true;
            format!("(* {acc_smt} {})", fmt_linear_expr(dim_a, ""))
        };
        let c_a = &coords[a];
        acc_const = match (acc_const, c_a.terms.is_empty()) {
            (Some(p), true) => p.checked_add(c_a.constant),
            _ => None,
        };
        acc_smt = format!("(+ {mul_term} {})", fmt_linear_expr(c_a, ""));
    }
    (acc_smt, used_nia)
}

pub(super) fn needs_qf_nia(ob: &ArithObligation, vars: &VarTable) -> bool {
    if let ArithObligation::U32OffsetNoOverflow { coords, dims, .. } = ob
        && !dims.is_empty()
        && coords.len() == dims.len()
    {
        return build_horner_u32_offset_smt(coords, dims, vars).1;
    }
    false
}

pub(super) fn emit_obligation_assertions(
    out: &mut String,
    ob: &ArithObligation,
    ctx: &ObligationContext<'_>,
    clones: &ClonedVarSets,
) {
    match ob {
        ArithObligation::GlobalInBounds {
            dims,
            coords,
            box_dims,
            elem_strides,
            guards,
            ..
        } => {
            for g in guards {
                let _ = writeln!(out, "(assert {})", fmt_linear_cmp(g, ""));
            }
            let rank = dims.len();
            if rank == 0
                || coords.len() != rank
                || box_dims.len() != rank
                || elem_strides.len() != rank
            {
                out.push_str("(assert true)\n");
                return;
            }
            let mut oob_disj = Vec::with_capacity(rank * 2);
            for a in 0..rank {
                let bd = box_dims[a];
                let es = elem_strides[a];
                if bd == 0 || es == 0 {
                    out.push_str("(assert true)\n");
                    return;
                }
                let cnt = u64::from(bd).div_ceil(u64::from(es));
                let max_off = (cnt - 1).saturating_mul(u64::from(es));
                let c_a = fmt_linear_expr(&coords[a], "");
                let dim_a = fmt_linear_expr(&dims[a], "");
                oob_disj.push(format!("(< {c_a} 0)"));
                if max_off == 0 {
                    oob_disj.push(format!("(>= {c_a} {dim_a})"));
                } else {
                    oob_disj.push(format!("(>= (+ {c_a} {max_off}) {dim_a})"));
                }
            }
            let _ = writeln!(out, "(assert {})", fmt_or(&oob_disj));
        }
        ArithObligation::U32OffsetNoOverflow {
            coords,
            dims,
            width_elems,
            elem_bytes,
            guards,
            ..
        } => {
            for g in guards {
                let _ = writeln!(out, "(assert {})", fmt_linear_cmp(g, ""));
            }
            if dims.is_empty() || coords.len() != dims.len() || *elem_bytes == 0 {
                out.push_str("(assert true)\n");
                return;
            }
            let elem_b = i64::from(*elem_bytes);
            let w = i64::from(*width_elems);
            let (off_smt, _) = build_horner_u32_offset_smt(coords, dims, ctx.var_table);
            let mut bad = Vec::with_capacity(dims.len() + 2);
            for c in coords {
                bad.push(format!("(< {} 0)", fmt_linear_expr(c, "")));
            }
            if dims.len() > 1 {
                bad.push(format!("(< {off_smt} 0)"));
            }
            // Exact byte range check: start byte >= 0 and end byte <= 2^32 (4_294_967_296).
            bad.push(format!("(> (* (+ {off_smt} {w}) {elem_b}) 4294967296)"));
            let _ = writeln!(out, "(assert {})", fmt_or(&bad));
        }
        ArithObligation::NullSlotExcluded {
            slot_expr, guards, ..
        } => {
            for g in guards {
                let _ = writeln!(out, "(assert {})", fmt_linear_cmp(g, ""));
            }
            let s = fmt_linear_expr(slot_expr, "");
            let _ = writeln!(out, "(assert (= {s} 0))");
        }
        ArithObligation::SharedInBounds {
            region_id,
            byte_offset,
            width_bytes,
            smem_limit,
            guards,
            ..
        } => {
            for g in guards {
                let _ = writeln!(out, "(assert {})", fmt_linear_cmp(g, ""));
            }
            // Fail closed: 0-byte dynamic shared memory means 0 bytes allowed; unknown region fails.
            let Some(&reg_lim) = ctx.region_limits.get(region_id) else {
                out.push_str("(assert true)\n");
                return;
            };
            let limit = reg_lim.min(*smem_limit);
            let off = fmt_linear_expr(byte_offset, "");
            let w = i64::from(*width_bytes);
            let _ = writeln!(
                out,
                "(assert (or (< {off} 0) (> (+ {off} {w}) {})))",
                fmt_int(i64::from(limit))
            );
        }
        ArithObligation::SharedAccessDisjoint {
            byte_offset,
            width_bytes,
            swizzle,
            swizzle_row,
            guards,
            other_byte_offset,
            other_width_bytes,
            other_swizzle,
            other_swizzle_row,
            other_guards,
            is_cluster,
            require_distinct_threads,
            atomic_same_addr_ok,
            ..
        } => {
            // Same-CTA reuses preamble `_t2` (`Thread` closure); cross-CTA cluster writes reuse
            // preamble `_c2` (`Cta | Thread` closure), both with hoisted array-read axioms.
            let (sfx, cloned): (&str, &BTreeSet<u32>) = if *is_cluster {
                let Some(c2) = clones.c2.as_ref() else {
                    out.push_str("(assert true)\n");
                    return;
                };
                ("_c2", c2)
            } else {
                ("_t2", &clones.t2)
            };

            for g in guards {
                let _ = writeln!(out, "(assert {})", fmt_linear_cmp(g, ""));
            }
            for g in other_guards {
                let _ = writeln!(out, "(assert {})", fmt_linear_cmp_by_set(g, sfx, cloned));
            }
            if *require_distinct_threads {
                let extra_rank = if *is_cluster {
                    ctx.var_table.id_of("cluster_ctarank")
                } else {
                    None
                };
                emit_distinct_threads_assertion(out, ctx.var_table, sfx, extra_rank);
            }
            let (o1, o2) = if can_elide_bijective_same_swizzle(
                byte_offset,
                *swizzle,
                swizzle_row,
                *width_bytes,
                other_byte_offset,
                *other_swizzle,
                other_swizzle_row,
                *other_width_bytes,
                ctx.var_table,
            ) {
                (
                    fmt_linear_expr(byte_offset, ""),
                    fmt_linear_expr_by_set(other_byte_offset, sfx, cloned),
                )
            } else {
                (
                    emit_physical_smem_byte_expr(
                        out,
                        "sw1",
                        byte_offset,
                        *swizzle,
                        swizzle_row,
                        ctx.var_table,
                        "",
                        None,
                    ),
                    emit_physical_smem_byte_expr(
                        out,
                        "sw2",
                        other_byte_offset,
                        *other_swizzle,
                        other_swizzle_row,
                        ctx.var_table,
                        sfx,
                        Some(cloned),
                    ),
                )
            };
            let w1 = i64::from(*width_bytes);
            let w2 = i64::from(*other_width_bytes);
            if *atomic_same_addr_ok && *width_bytes == *other_width_bytes {
                let _ = writeln!(
                    out,
                    "(assert (and (< {o1} (+ {o2} {w2})) (< {o2} (+ {o1} {w1})) (not (= {o1} {o2}))))"
                );
            } else {
                let _ = writeln!(
                    out,
                    "(assert (and (< {o1} (+ {o2} {w2})) (< {o2} (+ {o1} {w1}))))"
                );
            }
        }
        ArithObligation::SharedReadInitialized { .. } => {
            emit_shared_read_initialized_qflia(out, ob, ctx.var_table);
        }
        ArithObligation::GlobalAccessDisjoint { .. } => {
            let Some(g2) = clones.g2.as_ref() else {
                out.push_str("(assert true)\n");
                return;
            };
            emit_global_access_disjoint(out, ob, ctx.var_table, g2);
        }
        ArithObligation::ClusterRankInBounds {
            dest_rank,
            cluster_ctas,
            guards,
            ..
        } => {
            for g in guards {
                let _ = writeln!(out, "(assert {})", fmt_linear_cmp(g, ""));
            }
            let r_smt = fmt_linear_expr(dest_rank, "");
            let ctas = i64::from((*cluster_ctas).max(1));
            let _ = writeln!(out, "(assert (or (< {r_smt} 0) (>= {r_smt} {ctas})))");
        }
        ArithObligation::Int32NoOverflow {
            expr,
            signed,
            guards,
            ..
        } => {
            for g in guards {
                let _ = writeln!(out, "(assert {})", fmt_linear_cmp(g, ""));
            }
            let e_smt = fmt_linear_expr(expr, "");
            if *signed {
                let _ = writeln!(
                    out,
                    "(assert (or (< {e_smt} (- 2147483648)) (> {e_smt} 2147483647)))"
                );
            } else {
                let _ = writeln!(out, "(assert (or (< {e_smt} 0) (> {e_smt} 4294967295)))");
            }
        }
        ArithObligation::TmaAligned {
            expr,
            align_bytes,
            guards,
            ..
        } => {
            for g in guards {
                let _ = writeln!(out, "(assert {})", fmt_linear_cmp(g, ""));
            }
            if *align_bytes == 0 {
                out.push_str("(assert true)\n");
                return;
            }
            let e = fmt_linear_expr(expr, "");
            if *align_bytes == 1 {
                let _ = writeln!(out, "(assert (< {e} 0))");
                return;
            }
            let a = i64::from(*align_bytes);
            let _ = writeln!(out, "(declare-const tma_align_q Int)");
            let _ = writeln!(out, "(declare-const tma_align_r Int)");
            let _ = writeln!(out, "(assert (>= tma_align_r 0))");
            let _ = writeln!(out, "(assert (< tma_align_r {a}))");
            let _ = writeln!(out, "(assert (= {e} (+ (* {a} tma_align_q) tma_align_r)))");
            let _ = writeln!(out, "(assert (or (< {e} 0) (not (= tma_align_r 0))))");
        }
        ArithObligation::LoopTerminates {
            loop_kind,
            bound,
            guards,
            ..
        } => {
            emit_loop_terminates_assertions(out, *loop_kind, bound, guards);
        }
        ArithObligation::ElectOneUnique { guard, guards, .. } => {
            for g in guards {
                let _ = writeln!(out, "(assert {})", fmt_linear_cmp(g, ""));
                let _ = writeln!(out, "(assert {})", fmt_linear_cmp(g, "_t2"));
            }
            let _ = writeln!(out, "(assert {})", fmt_linear_cmp(guard, ""));
            let _ = writeln!(out, "(assert {})", fmt_linear_cmp(guard, "_t2"));
            emit_distinct_threads_assertion(out, ctx.var_table, "_t2", None);
        }
        ArithObligation::MmaScaleMapping {
            kind,
            sfa_row_expr,
            sfb_col_expr,
            guards,
            ..
        } => {
            if !matches!(kind, MmaKind::M16N8K32MxFp8 | MmaKind::M16N8K64NvFp4) {
                out.push_str("(assert false)\n");
                return;
            }
            for g in guards {
                let _ = writeln!(out, "(assert {})", fmt_linear_cmp(g, ""));
                let _ = writeln!(out, "(assert {})", fmt_linear_cmp(g, "_t2"));
            }
            let Some(lg) = ctx.var_table.id_of("lane_group") else {
                out.push_str("(assert true)\n");
                return;
            };
            let Some(lb0) = ctx.var_table.id_of("lane_bit0") else {
                out.push_str("(assert true)\n");
                return;
            };
            let Some(lane_id) = ctx.var_table.id_of("laneid") else {
                out.push_str("(assert true)\n");
                return;
            };
            if let Some(wid) = ctx.var_table.id_of("warpid") {
                let _ = writeln!(out, "(assert (= v_{wid} v_{wid}_t2))");
            }
            let _ = writeln!(out, "(assert (not (= v_{lane_id} v_{lane_id}_t2)))");

            let sfa1 = fmt_linear_expr(sfa_row_expr, "");
            let sfa2 = fmt_linear_expr(sfa_row_expr, "_t2");
            let exp_sfa1 = format!("(+ v_{lg} (* 8 v_{lb0}))");
            let exp_sfa2 = format!("(+ v_{lg}_t2 (* 8 v_{lb0}_t2))");

            let sfb1 = fmt_linear_expr(sfb_col_expr, "");
            let sfb2 = fmt_linear_expr(sfb_col_expr, "_t2");
            let exp_sfb1 = format!("v_{lg}");
            let exp_sfb2 = format!("v_{lg}_t2");

            let _ = writeln!(
                out,
                "(assert (or (not (= (- {sfa1} {exp_sfa1}) (- {sfa2} {exp_sfa2}))) (not (= (- {sfb1} {exp_sfb1}) (- {sfb2} {exp_sfb2})))))"
            );
        }
    }
}

fn emit_distinct_threads_assertion(
    out: &mut String,
    vars: &VarTable,
    suffix: &str,
    extra_distinct_var: Option<u32>,
) {
    let mut clauses = Vec::new();
    for name in ["tid.x", "tid.y", "tid.z"] {
        if let Some(id) = vars.id_of(name) {
            clauses.push(format!("(not (= v_{id} v_{id}{suffix}))"));
        }
    }
    if let Some(rank_id) = extra_distinct_var {
        clauses.push(format!("(not (= v_{rank_id} v_{rank_id}{suffix}))"));
    }
    if clauses.is_empty() {
        out.push_str("(assert true)\n");
    } else {
        let _ = writeln!(out, "(assert (or {}))", clauses.join(" "));
    }
}

/// Emits pure-`QF_LIA` 2-instance read congruence and `BufferElemInvariant` injectivity axioms for
/// scalar values loaded from immutable global buffers (`VarInfo.array_read`).
///
/// Caller MUST pass a `VarTable::clone_closure` set so any `array_read` whose indices mention a
/// cloned variable is itself in `cloned` (preventing false `v_id == v_id` vacuity).
pub(super) fn emit_array_read_axioms(
    out: &mut String,
    vars: &VarTable,
    suffix: &str,
    cloned: &BTreeSet<u32>,
) {
    let mut by_buf: BTreeMap<u32, Vec<(String, Vec<String>)>> = BTreeMap::new();
    for v in vars.all() {
        let Some(orig) = &v.array_read else {
            continue;
        };
        if orig.coords.is_empty() {
            continue;
        }
        let v1 = format!("v_{}", v.id);
        let cs1: Vec<String> = orig.coords.iter().map(|c| fmt_linear_expr(c, "")).collect();
        let entry = by_buf.entry(orig.src_buf_id).or_default();
        entry.push((v1, cs1));

        if cloned.contains(&v.id) {
            let v2 = format!("v_{}{suffix}", v.id);
            let cs2: Vec<String> = orig
                .coords
                .iter()
                .map(|c| fmt_linear_expr_by_set(c, suffix, cloned))
                .collect();
            entry.push((v2, cs2));
        }
    }

    for (buf_id, reads) in by_buf {
        let inv = vars.buf_elem_invariant(buf_id);
        for i in 0..reads.len() {
            for j in (i + 1)..reads.len() {
                let (vi, csi) = &reads[i];
                let (vj, csj) = &reads[j];
                if csi.len() != csj.len() || csi.is_empty() {
                    continue;
                }
                let eqs: Vec<String> = csi
                    .iter()
                    .zip(csj.iter())
                    .map(|(a, b)| format!("(= {a} {b})"))
                    .collect();
                let neqs: Vec<String> = csi
                    .iter()
                    .zip(csj.iter())
                    .map(|(a, b)| format!("(not (= {a} {b}))"))
                    .collect();
                let same_idx = if eqs.len() == 1 {
                    eqs[0].clone()
                } else {
                    format!("(and {})", eqs.join(" "))
                };
                let diff_idx = if neqs.len() == 1 {
                    neqs[0].clone()
                } else {
                    format!("(or {})", neqs.join(" "))
                };
                let _ = writeln!(out, "(assert (=> {same_idx} (= {vi} {vj})))");
                match inv {
                    Some(BufferElemInvariant::Unique) => {
                        let _ = writeln!(out, "(assert (=> {diff_idx} (not (= {vi} {vj}))))");
                    }
                    Some(BufferElemInvariant::UniqueExcept { value }) => {
                        let val_lit = fmt_int(value);
                        let _ = writeln!(
                            out,
                            "(assert (=> (and {diff_idx} (not (= {vi} {val_lit})) (not (= {vj} {val_lit}))) (not (= {vi} {vj}))))"
                        );
                    }
                    None => {}
                }
            }
        }
    }
}

fn emit_global_access_disjoint(
    out: &mut String,
    ob: &ArithObligation,
    vars: &VarTable,
    cloned_g2: &BTreeSet<u32>,
) {
    let ArithObligation::GlobalAccessDisjoint {
        dims,
        coords,
        box_dims,
        elem_strides,
        guards,
        other_coords,
        other_box_dims,
        other_elem_strides,
        other_guards,
        require_distinct_threads,
        require_distinct_ctas,
        broadcast_rank_axis,
        other_broadcast_rank_axis,
        atomic_same_addr_scope,
        ..
    } = ob
    else {
        return;
    };

    let rank = dims.len();
    if rank == 0
        || coords.len() != rank
        || box_dims.len() != rank
        || elem_strides.len() != rank
        || other_coords.len() != rank
        || other_box_dims.len() != rank
        || other_elem_strides.len() != rank
    {
        out.push_str("(assert true)\n");
        return;
    }

    for g in guards {
        let _ = writeln!(out, "(assert {})", fmt_linear_cmp(g, ""));
    }
    for g in other_guards {
        let _ = writeln!(
            out,
            "(assert {})",
            fmt_linear_cmp_by_set(g, "_g2", cloned_g2)
        );
    }
    if *require_distinct_threads {
        let mut clauses = Vec::new();
        for name in ["tid.x", "tid.y", "tid.z", "ctaid.x", "ctaid.y", "ctaid.z"] {
            if let Some(id) = vars.id_of(name)
                && cloned_g2.contains(&id)
            {
                clauses.push(format!("(not (= v_{id} v_{id}_g2))"));
            }
        }
        if let Some(id) = vars.rank_var_id()
            && cloned_g2.contains(&id)
        {
            clauses.push(format!("(not (= v_{id} v_{id}_g2))"));
        }
        if clauses.is_empty() {
            out.push_str("(assert true)\n");
        } else {
            let _ = writeln!(out, "(assert {})", fmt_or(&clauses));
        }
    }
    if *require_distinct_ctas {
        let mut cta_clauses = Vec::new();
        for name in ["ctaid.x", "ctaid.y", "ctaid.z"] {
            if let Some(id) = vars.id_of(name)
                && cloned_g2.contains(&id)
            {
                cta_clauses.push(format!("(not (= v_{id} v_{id}_g2))"));
            }
        }
        if !cta_clauses.is_empty() {
            let _ = writeln!(out, "(assert {})", fmt_or(&cta_clauses));
        }
    }

    let mut diff_coord_clauses = Vec::with_capacity(rank);
    for d in 0..rank {
        let b1 = box_dims[d];
        let es1 = elem_strides[d];
        let b2 = other_box_dims[d];
        let es2 = other_elem_strides[d];
        if b1 == 0 || es1 == 0 || b2 == 0 || es2 == 0 {
            out.push_str("(assert true)\n");
            return;
        }
        let dim_s = fmt_linear_expr(&dims[d], "");
        // Outermost rank axis in `verikernel-core` innermost-first order is `d == rank - 1`.
        let is_bc1 = *broadcast_rank_axis && d + 1 == rank;
        let is_bc2 = *other_broadcast_rank_axis && d + 1 == rank;
        if is_bc1 || is_bc2 {
            let p = format!("gbox_p_{d}");
            let _ = writeln!(out, "(declare-const {p} Int)");
            let _ = writeln!(out, "(assert (>= {p} 0))");
            let _ = writeln!(out, "(assert (< {p} {dim_s}))");
            if !is_bc1 {
                let c1 = fmt_linear_expr(&coords[d], "");
                let _ = writeln!(out, "(assert (>= {p} {c1}))");
                let _ = writeln!(out, "(assert (< {p} (+ {c1} {})))", i64::from(b1));
            }
            if !is_bc2 {
                let c2 = fmt_linear_expr_by_set(&other_coords[d], "_g2", cloned_g2);
                let _ = writeln!(out, "(assert (>= {p} {c2}))");
                let _ = writeln!(out, "(assert (< {p} (+ {c2} {})))", i64::from(b2));
            }
            continue;
        }
        let c1 = fmt_linear_expr(&coords[d], "");
        let c2 = fmt_linear_expr_by_set(&other_coords[d], "_g2", cloned_g2);
        diff_coord_clauses.push(format!("(not (= {c1} {c2}))"));
        if b1 == 1 && es1 == 1 && b2 == 1 && es2 == 1 {
            let _ = writeln!(out, "(assert (>= {c1} 0))");
            let _ = writeln!(out, "(assert (< {c1} {dim_s}))");
            let _ = writeln!(out, "(assert (= {c1} {c2}))");
            continue;
        }
        let p = format!("gbox_p_{d}");
        let _ = writeln!(out, "(declare-const {p} Int)");
        let _ = writeln!(out, "(assert (>= {p} 0))");
        let _ = writeln!(out, "(assert (< {p} {dim_s}))");
        if es1 == 1 {
            let _ = writeln!(out, "(assert (>= {p} {c1}))");
            let _ = writeln!(out, "(assert (< {p} (+ {c1} {})))", i64::from(b1));
        } else {
            let n1 = u64::from(b1).div_ceil(u64::from(es1));
            let _ = writeln!(out, "(declare-const gbox_k1_{d} Int)");
            let _ = writeln!(out, "(assert (>= gbox_k1_{d} 0))");
            let _ = writeln!(out, "(assert (< gbox_k1_{d} {n1}))");
            let _ = writeln!(
                out,
                "(assert (= {p} (+ {c1} (* {} gbox_k1_{d}))))",
                i64::from(es1)
            );
        }
        if es2 == 1 {
            let _ = writeln!(out, "(assert (>= {p} {c2}))");
            let _ = writeln!(out, "(assert (< {p} (+ {c2} {})))", i64::from(b2));
        } else {
            let n2 = u64::from(b2).div_ceil(u64::from(es2));
            let _ = writeln!(out, "(declare-const gbox_k2_{d} Int)");
            let _ = writeln!(out, "(assert (>= gbox_k2_{d} 0))");
            let _ = writeln!(out, "(assert (< gbox_k2_{d} {n2}))");
            let _ = writeln!(
                out,
                "(assert (= {p} (+ {c2} (* {} gbox_k2_{d}))))",
                i64::from(es2)
            );
        }
    }

    let same_shape = box_dims == other_box_dims
        && elem_strides == other_elem_strides
        && broadcast_rank_axis == other_broadcast_rank_axis;
    let rank_diff_clause = vars
        .rank_var_id()
        .filter(|id| cloned_g2.contains(id))
        .map(|id| format!("(not (= v_{id} v_{id}_g2))"));
    match (same_shape, atomic_same_addr_scope) {
        (true, Some(AtomicScope::Sys)) => {
            if diff_coord_clauses.is_empty() {
                out.push_str("(assert false)\n");
            } else {
                let _ = writeln!(out, "(assert {})", fmt_or(&diff_coord_clauses));
            }
        }
        (true, Some(AtomicScope::Gpu)) => {
            let mut scope_viol = diff_coord_clauses;
            if let Some(rd) = rank_diff_clause {
                scope_viol.push(rd);
            }
            if scope_viol.is_empty() {
                out.push_str("(assert false)\n");
            } else {
                let _ = writeln!(out, "(assert {})", fmt_or(&scope_viol));
            }
        }
        (true, Some(AtomicScope::Cta)) => {
            let mut scope_viol = diff_coord_clauses;
            if let Some(rd) = rank_diff_clause {
                scope_viol.push(rd);
            }
            for name in ["ctaid.x", "ctaid.y", "ctaid.z"] {
                if let Some(id) = vars.id_of(name)
                    && cloned_g2.contains(&id)
                {
                    scope_viol.push(format!("(not (= v_{id} v_{id}_g2))"));
                }
            }
            let _ = writeln!(out, "(assert {})", fmt_or(&scope_viol));
        }
        (true, Some(AtomicScope::Cluster)) => {
            let mut scope_viol = diff_coord_clauses;
            if let Some(rd) = rank_diff_clause {
                scope_viol.push(rd);
            }
            if let Some(cid_x) = vars.id_of("cluster_id.x")
                && cloned_g2.contains(&cid_x)
            {
                scope_viol.push(format!("(not (= v_{cid_x} v_{cid_x}_g2))"));
            } else if let Some(cx) = vars.id_of("ctaid.x")
                && cloned_g2.contains(&cx)
            {
                scope_viol.push(format!("(not (= v_{cx} v_{cx}_g2))"));
            }
            for name in ["ctaid.y", "ctaid.z"] {
                if let Some(id) = vars.id_of(name)
                    && cloned_g2.contains(&id)
                {
                    scope_viol.push(format!("(not (= v_{id} v_{id}_g2))"));
                }
            }
            let _ = writeln!(out, "(assert {})", fmt_or(&scope_viol));
        }
        _ => {}
    }
}

fn emit_loop_terminates_assertions(
    out: &mut String,
    loop_kind: LoopKind,
    bound: &LoopBound,
    guards: &[LinearCmp],
) {
    if bound.iv_coeff <= 0
        || bound.step == 0
        || bound.min_repr > bound.max_repr
        || matches!(bound.op, CmpOp::Eq)
    {
        out.push_str("(assert true)\n");
        return;
    }

    for g in guards {
        let _ = writeln!(out, "(assert {})", fmt_linear_cmp(g, ""));
    }

    let init_e = fmt_linear_expr(&bound.init, "");
    let bound_e = fmt_linear_expr(&bound.bound, "");
    let min_r = fmt_int(bound.min_repr);
    let max_r = fmt_int(bound.max_repr);
    let step_s = fmt_int(bound.step);
    let coeff = bound.iv_coeff;
    let upward = matches!(bound.op, CmpOp::Lt | CmpOp::Le)
        || (matches!(bound.op, CmpOp::Ne) && bound.step > 0);
    let is_ne = matches!(bound.op, CmpOp::Ne);
    let is_do_while = matches!(loop_kind, LoopKind::DoWhile);

    let scale = |expr: &str| -> String {
        if coeff == 1 {
            expr.to_string()
        } else {
            format!("(* {} {expr})", fmt_int(coeff))
        }
    };
    let rank = |expr: &str| -> String {
        let sc = scale(expr);
        if upward {
            format!("(- {bound_e} {sc})")
        } else {
            format!("(- {sc} {bound_e})")
        }
    };

    let _ = writeln!(out, "(declare-const trip_loop Int)");
    let _ = writeln!(out, "(declare-const iv_loop Int)");
    let _ = writeln!(out, "(declare-const iv_next_loop Int)");
    let _ = writeln!(out, "(assert (>= trip_loop 0))");
    let _ = writeln!(
        out,
        "(assert (= iv_loop (+ {init_e} (* {step_s} trip_loop))))"
    );
    let _ = writeln!(out, "(assert (= iv_next_loop (+ iv_loop {step_s})))");
    if is_do_while {
        let _ = writeln!(out, "(declare-const iv_next2_loop Int)");
        let _ = writeln!(out, "(assert (= iv_next2_loop (+ iv_next_loop {step_s})))");
    }

    let mut base_viol = vec![
        format!("(< {init_e} {min_r})"),
        format!("(> {init_e} {max_r})"),
    ];
    if coeff > 1 {
        let sc_init = scale(&init_e);
        base_viol.push(format!("(< {sc_init} {min_r})"));
        base_viol.push(format!("(> {sc_init} {max_r})"));
    }
    if is_do_while {
        let init_next = format!("(+ {init_e} {step_s})");
        base_viol.push(format!("(< {init_next} {min_r})"));
        base_viol.push(format!("(> {init_next} {max_r})"));
        if coeff > 1 {
            let sc_init_next = scale(&init_next);
            base_viol.push(format!("(< {sc_init_next} {min_r})"));
            base_viol.push(format!("(> {sc_init_next} {max_r})"));
        }
        if let Some(bg) = &bound.body_guard {
            let bg_rhs = fmt_linear_expr(&bg.rhs, "");
            let bg_init = fmt_cmp_op(bg.op, &scale(&init_e), &bg_rhs);
            base_viol.push(format!("(not {bg_init})"));
        }
    }
    if is_ne {
        base_viol.push(format!("(< {} 0)", rank(&init_e)));
    }

    let cond_curr = fmt_cmp_op(bound.op, &scale("iv_loop"), &bound_e);
    let rank_curr = rank("iv_loop");
    let rank_next = rank("iv_next_loop");

    let mut step_reach = vec![
        format!("(>= iv_loop {min_r})"),
        format!("(<= iv_loop {max_r})"),
        cond_curr,
    ];
    if is_ne {
        step_reach.push(format!("(>= {rank_curr} 0)"));
    }

    let mut step_viol = vec![
        format!("(>= {rank_next} {rank_curr})"),
        format!("(< {rank_curr} 0)"),
        format!("(< iv_next_loop {min_r})"),
        format!("(> iv_next_loop {max_r})"),
    ];
    if coeff > 1 {
        let sc_next = scale("iv_next_loop");
        step_viol.push(format!("(< {sc_next} {min_r})"));
        step_viol.push(format!("(> {sc_next} {max_r})"));
    }
    if is_do_while {
        step_viol.push(format!("(< iv_next2_loop {min_r})"));
        step_viol.push(format!("(> iv_next2_loop {max_r})"));
        if coeff > 1 {
            let sc_next2 = scale("iv_next2_loop");
            step_viol.push(format!("(< {sc_next2} {min_r})"));
            step_viol.push(format!("(> {sc_next2} {max_r})"));
        }
    }
    if is_ne {
        step_viol.push(format!("(< {rank_next} 0)"));
    }

    let _ = writeln!(
        out,
        "(assert (or (or {}) (and (and {}) (or {}))))",
        base_viol.join(" "),
        step_reach.join(" "),
        step_viol.join(" ")
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ptx::VarUniformity;
    use crate::smt::{SmtResult, SolverMode, discharge_obligations};
    use verikernel_core::ir::{LinearExpr, VarScope};

    #[test]
    fn global_access_disjoint_fails_closed_on_zero_box_dim_or_stride() {
        let mut vt = VarTable::new();
        let tid = vt.intern(
            "tid.x",
            VarUniformity::Thread,
            Some(0),
            Some(31),
            None,
            true,
        );
        let ctx = ObligationContext {
            var_table: &vt,
            region_limits: &BTreeMap::new(),
            mode: SolverMode::Z3,
            timeout_ms: 2000,
        };
        let zero_box_ob = ArithObligation::GlobalAccessDisjoint {
            site_id: 1,
            other_site_id: 1,
            buf_id: 0,
            is_waw: true,
            dims: vec![LinearExpr::constant(64)],
            coords: vec![LinearExpr::single_var(tid, VarScope::ThreadLocal)],
            box_dims: vec![0],
            elem_strides: vec![1],
            guards: Vec::new(),
            other_coords: vec![LinearExpr::single_var(tid, VarScope::ThreadLocal)],
            other_box_dims: vec![1],
            other_elem_strides: vec![1],
            other_guards: Vec::new(),
            require_distinct_threads: true,
            require_distinct_ctas: false,
            broadcast_rank_axis: false,
            other_broadcast_rank_axis: false,
            atomic_same_addr_scope: None,
        };
        let results = discharge_obligations(&[zero_box_ob], &ctx);
        assert!(
            matches!(results.as_slice(), [SmtResult::Refuted { .. }]),
            "GlobalAccessDisjoint with zero box_dim must fail closed (Refuted), got {results:?}"
        );
    }
}
