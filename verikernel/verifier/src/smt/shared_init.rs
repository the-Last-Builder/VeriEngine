//! Shared-memory must-initialization discharge (`SharedReadInitialized`): fast pure-`QF_LIA`
//! constructive 1D/same-thread witnesses with exact quantified Presburger `LIA` fallback.

use super::{
    ObligationContext, SmtResult, build_xor_swizzle_decomp, collect_cloned_var_axioms,
    emit_physical_smem_byte_expr, extract_mixed_radix_bits, fmt_cmp_op, fmt_int, fmt_linear_cmp,
    fmt_linear_cmp_by_set, fmt_linear_expr_by_set, join_sum, push_scaled_var,
    run_non_incremental_lia_query, xor_swizzle_bits,
};
use crate::ptx::sym::{expr_as_const, expr_sub, filter_finite_domain_values, flip_cmp_op};
use crate::ptx::{VarTable, VarUniformity};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use verikernel_core::ir::{ArithObligation, LinearExpr, SharedWriteSpec, SwizzleKind};

fn expr_uses_non_coord_at_or_above(
    e: &LinearExpr,
    vars: &VarTable,
    min_uniformity: VarUniformity,
) -> bool {
    e.terms.iter().any(|t| {
        vars.get(t.var_id)
            .is_some_and(|v| v.uniformity >= min_uniformity && !v.is_coord())
    })
}

fn writer_uses_non_coord_cloned(
    w: &SharedWriteSpec,
    vars: &VarTable,
    is_remote_cluster: bool,
) -> bool {
    let min_u = if is_remote_cluster {
        VarUniformity::Cta
    } else {
        VarUniformity::Thread
    };
    expr_uses_non_coord_at_or_above(&w.byte_offset, vars, min_u)
        || w.swizzle_row
            .as_ref()
            .is_some_and(|r| expr_uses_non_coord_at_or_above(r, vars, min_u))
        || w.dest_rank
            .as_ref()
            .is_some_and(|r| expr_uses_non_coord_at_or_above(r, vars, min_u))
        || w.guards.iter().any(|g| {
            expr_uses_non_coord_at_or_above(&g.lhs, vars, min_u)
                || expr_uses_non_coord_at_or_above(&g.rhs, vars, min_u)
        })
}

pub(super) fn all_writers_local_cta(writers: &[SharedWriteSpec]) -> bool {
    writers.iter().all(|w| {
        (!w.is_cluster || w.dest_rank.is_none())
            && !(xor_swizzle_bits(w.swizzle).is_some() && w.swizzle_row.is_none())
    })
}

/// Fast pure-`QF_LIA` same-thread sound witness check for `SharedReadInitialized` (critical for
/// XOR-swizzled `cp.async` + `ldmatrix` tiles where quantified bit-blasting times out).
/// Non-`Proved` results with non-empty writers are promoted to exact Presburger `LIA`.
pub(super) fn emit_shared_read_initialized_qflia(
    out: &mut String,
    ob: &ArithObligation,
    vars: &VarTable,
) {
    let ArithObligation::SharedReadInitialized {
        byte_offset,
        width_bytes,
        swizzle,
        swizzle_row,
        addr_lanes,
        guards,
        writers,
        ..
    } = ob
    else {
        return;
    };

    for g in guards {
        let _ = writeln!(out, "(assert {})", fmt_linear_cmp(g, ""));
    }
    if let Some(lanes) = *addr_lanes
        && lanes < 32
        && let Some(lid) = vars.id_of("laneid")
    {
        let _ = writeln!(out, "(assert (< v_{lid} {lanes}))");
    }
    if *width_bytes == 0 {
        out.push_str("(assert false)\n");
        return;
    }
    if xor_swizzle_bits(*swizzle).is_some() && swizzle_row.is_none() {
        out.push_str("(assert true)\n");
        return;
    }

    let r_phys = emit_physical_smem_byte_expr(
        out,
        "rd",
        byte_offset,
        *swizzle,
        swizzle_row,
        vars,
        "",
        None,
    );
    let _ = writeln!(out, "(declare-const read_byte Int)");
    let _ = writeln!(out, "(assert (>= read_byte {r_phys}))");
    let _ = writeln!(
        out,
        "(assert (< read_byte (+ {r_phys} {})))",
        i64::from(*width_bytes)
    );

    if writers.is_empty() {
        return;
    }

    let mut covered_clauses = Vec::new();
    let mut declared_rb_bits: BTreeSet<u32> = BTreeSet::new();
    let mut declared_rb_q_bits: BTreeSet<(u32, i64)> = BTreeSet::new();
    for (wi, w) in writers.iter().enumerate() {
        if w.width_bytes == 0
            || (w.is_cluster && w.dest_rank.is_some())
            || (xor_swizzle_bits(w.swizzle).is_some() && w.swizzle_row.is_none())
        {
            continue;
        }
        covered_clauses.push(format_same_thread_writer_cover(
            out,
            &format!("ws_{wi}"),
            w,
            vars,
        ));
        if w.swizzle == SwizzleKind::Linear
            && w.swizzle_row.is_none()
            && !writer_uses_non_coord_cloned(w, vars, false)
            && let Some(c) = try_format_constructive_1d_writer_cover_at(
                out,
                &format!("wc_{wi}"),
                w,
                vars,
                "read_byte",
                None,
            )
        {
            covered_clauses.push(c);
        } else if let Some(bits) = xor_swizzle_bits(w.swizzle)
            && w.width_bytes <= 16
            && let Some(sw_row) = &w.swizzle_row
            && !writer_uses_non_coord_cloned(w, vars, false)
        {
            let period: i64 = 16i64 << bits;
            let row_mod: i64 = 1i64 << bits;
            if declared_rb_bits.insert(bits) {
                let _ = writeln!(out, "(declare-const rb{bits}_q Int)");
                let _ = writeln!(out, "(declare-const rb{bits}_rem Int)");
                let _ = writeln!(
                    out,
                    "(assert (and (>= rb{bits}_rem 0) (< rb{bits}_rem 16)))"
                );
                let mut parts = vec![format!("(* {period} rb{bits}_q)")];
                for b in 0..bits {
                    let byte_w = 16i64 << b;
                    let _ = writeln!(out, "(declare-const rb{bits}_p{b} Int)");
                    let _ = writeln!(out, "(assert (or (= rb{bits}_p{b} 0) (= rb{bits}_p{b} 1)))");
                    parts.push(format!("(* {byte_w} rb{bits}_p{b})"));
                }
                parts.push(format!("rb{bits}_rem"));
                let _ = writeln!(out, "(assert (= read_byte (+ {})))", parts.join(" "));
            }
            // Fast O(1) single-witness unswizzle when `q(byte_offset) - sw_row == const (mod row_mod)`:
            // `rb_q` uniquely determines the row residue `k`, avoiding an `O(row_mod)` clause blowup.
            let q_delta_mod = extract_mixed_radix_bits(&w.byte_offset, 16, bits, true, vars)
                .and_then(|(q_expr, _, _)| {
                    let diff = expr_sub(&q_expr, sw_row);
                    if let Some(c) = expr_as_const(&diff) {
                        Some(c.rem_euclid(row_mod))
                    } else if vars.expr_is_multiple_of(&diff, row_mod) {
                        Some(0)
                    } else {
                        None
                    }
                });
            if let Some(delta_mod) = q_delta_mod {
                let qtag = format!("rb{bits}_d{delta_mod}");
                if declared_rb_q_bits.insert((bits, delta_mod)) {
                    let _ = writeln!(out, "(declare-const {qtag}_qq Int)");
                    let mut q_parts = vec![format!("(* {row_mod} {qtag}_qq)")];
                    for b in 0..bits {
                        let bit_w = 1i64 << b;
                        let _ = writeln!(out, "(declare-const {qtag}_k{b} Int)");
                        let _ = writeln!(out, "(assert (or (= {qtag}_k{b} 0) (= {qtag}_k{b} 1)))");
                        if bit_w == 1 {
                            q_parts.push(format!("{qtag}_k{b}"));
                        } else {
                            q_parts.push(format!("(* {bit_w} {qtag}_k{b})"));
                        }
                    }
                    let lhs = if delta_mod == 0 {
                        format!("rb{bits}_q")
                    } else {
                        format!("(- rb{bits}_q {delta_mod})")
                    };
                    let _ = writeln!(out, "(assert (= {lhs} (+ {})))", q_parts.join(" "));
                }
                let mut atom_parts = vec![format!("(* {period} rb{bits}_q)")];
                let mut k_parts = Vec::with_capacity(bits as usize);
                for b in 0..bits {
                    let byte_w = 16i64 << b;
                    let bit_w = 1i64 << b;
                    atom_parts.push(format!(
                        "(* {byte_w} (ite (= rb{bits}_p{b} {qtag}_k{b}) 0 1))"
                    ));
                    if bit_w == 1 {
                        k_parts.push(format!("{qtag}_k{b}"));
                    } else {
                        k_parts.push(format!("(* {bit_w} {qtag}_k{b})"));
                    }
                }
                let atom_start = format!("(+ {})", atom_parts.join(" "));
                let unswz_rb = format!("(+ {atom_start} rb{bits}_rem)");
                let k_smt = join_sum(k_parts);
                if let Some(c) = try_format_constructive_1d_writer_cover_at(
                    out,
                    &format!("wc_{wi}"),
                    w,
                    vars,
                    &unswz_rb,
                    Some((sw_row, row_mod, &k_smt, &atom_start)),
                ) {
                    covered_clauses.push(c);
                }
            } else {
                let (k_lo, k_hi) = match vars.expr_bounds(sw_row) {
                    Some((lo, hi)) if lo >= 0 && hi < row_mod => (lo, hi),
                    _ => (0, row_mod - 1),
                };
                for k in k_lo..=k_hi {
                    let mut atom_parts = vec![format!("(* {period} rb{bits}_q)")];
                    for b in 0..bits {
                        let byte_w = 16i64 << b;
                        if (k >> b) & 1 != 0 {
                            atom_parts.push(format!("(* {byte_w} (- 1 rb{bits}_p{b}))"));
                        } else {
                            atom_parts.push(format!("(* {byte_w} rb{bits}_p{b})"));
                        }
                    }
                    let atom_start = format!("(+ {})", atom_parts.join(" "));
                    let unswz_rb = format!("(+ {atom_start} rb{bits}_rem)");
                    let k_str = fmt_int(k);
                    if let Some(c) = try_format_constructive_1d_writer_cover_at(
                        out,
                        &format!("wc_{wi}_k{k}"),
                        w,
                        vars,
                        &unswz_rb,
                        Some((sw_row, row_mod, &k_str, &atom_start)),
                    ) {
                        covered_clauses.push(c);
                    }
                }
            }
        }
    }

    if covered_clauses.is_empty() {
        out.push_str("(assert true)\n");
    } else if covered_clauses.len() == 1 {
        let _ = writeln!(out, "(assert (not {}))", covered_clauses[0]);
    } else {
        let _ = writeln!(out, "(assert (not (or {})))", covered_clauses.join(" "));
    }
}

/// Formats the same-thread physical byte coverage conjunction for a local shared writer `w`.
fn format_same_thread_writer_cover(
    out: &mut String,
    tag: &str,
    w: &verikernel_core::ir::SharedWriteSpec,
    vars: &VarTable,
) -> String {
    let w_phys = emit_physical_smem_byte_expr(
        out,
        tag,
        &w.byte_offset,
        w.swizzle,
        &w.swizzle_row,
        vars,
        "",
        None,
    );
    let mut conj: Vec<String> = w.guards.iter().map(|g| fmt_linear_cmp(g, "")).collect();
    conj.push(format!("(>= read_byte {w_phys})"));
    conj.push(format!(
        "(< read_byte (+ {w_phys} {}))",
        i64::from(w.width_bytes)
    ));
    format!("(and {})", conj.join(" "))
}

/// Sound pure-`QF_LIA` constructive mixed-radix witness for a 1D-CTA cooperative linear or
/// intra-16B-atom XOR-swizzled writer.
///
/// Emits only conservative definitional extensions (total Euclidean division over Z) into `out`
/// and places all domain, `tid.x <= tx_max`, writer-guard, swizzle-residue, and byte-interval
/// checks inside the returned coverage conjunction. If the witness fails to cover any valid read
/// byte, Stage-1 `QF_LIA` returns `sat` and promotes cleanly to exact `LIA`.
fn try_format_constructive_1d_writer_cover_at(
    out: &mut String,
    tag: &str,
    w: &SharedWriteSpec,
    vars: &VarTable,
    target_byte_smt: &str,
    swizzle_atom_check: Option<(&LinearExpr, i64, &str, &str)>,
) -> Option<String> {
    let tid_x = vars.id_of("tid.x")?;
    let tid_y = vars.id_of("tid.y")?;
    let tid_z = vars.id_of("tid.z")?;
    let warpid = vars.id_of("warpid")?;
    let warpgroup_id = vars.id_of("warpgroup_id");
    let wg_warp = vars.id_of("wg_warp");
    let laneid = vars.id_of("laneid")?;
    let lg = vars.id_of("lane_group")?;
    let lb4 = vars.id_of("lane_bit4")?;
    let lb3 = vars.id_of("lane_bit3")?;
    let lb2 = vars.id_of("lane_bit2")?;
    let lb1 = vars.id_of("lane_bit1")?;
    let lb0 = vars.id_of("lane_bit0")?;

    if vars.get(tid_y)?.max_val != Some(0)
        || vars.get(tid_z)?.max_val != Some(0)
        || vars.get(tid_x)?.min_val != Some(0)
    {
        return None;
    }
    let tx_max = vars.get(tid_x)?.max_val?;

    let extra_cmp_has_thread = vars.extra_cmps().iter().any(|c| {
        c.lhs.terms.iter().chain(c.rhs.terms.iter()).any(|t| {
            vars.get(t.var_id)
                .is_some_and(|v| v.uniformity >= VarUniformity::Thread)
        })
    });
    if extra_cmp_has_thread {
        return None;
    }

    let mut allowed: BTreeSet<u32> = [tid_x, warpid, laneid, lg, lb4, lb3, lb2, lb1, lb0]
        .into_iter()
        .collect();
    if let (Some(wg_id), Some(wg_w)) = (warpgroup_id, wg_warp) {
        allowed.insert(wg_id);
        allowed.insert(wg_w);
    }

    let mut used_thread_vars: BTreeSet<u32> = BTreeSet::new();
    let check_expr = |e: &LinearExpr, used: &mut BTreeSet<u32>| -> Option<()> {
        for t in &e.terms {
            let info = vars.get(t.var_id)?;
            if info.uniformity >= VarUniformity::Thread {
                if !allowed.contains(&t.var_id)
                    || info.multiple_of.unwrap_or(1) > 1
                    || info.ite_def.is_some()
                {
                    return None;
                }
                used.insert(t.var_id);
            }
        }
        Some(())
    };
    check_expr(&w.byte_offset, &mut used_thread_vars)?;
    if let Some((sw_row, _, _, _)) = swizzle_atom_check {
        check_expr(sw_row, &mut used_thread_vars)?;
    }
    for g in &w.guards {
        check_expr(&g.lhs, &mut used_thread_vars)?;
        check_expr(&g.rhs, &mut used_thread_vars)?;
    }

    #[derive(Clone, Copy)]
    enum BasisKind {
        TidOnly,
        WarpLane,
        WarpGroupLo,
        WarpBits,
        WgWarpLane(u32, u32),
        WgWarpGroupLo(u32, u32),
        WgWarpBits(u32, u32),
    }

    let uses_wg = [warpgroup_id, wg_warp]
        .into_iter()
        .flatten()
        .any(|id| used_thread_vars.contains(&id));
    let basis_kind = if uses_wg {
        let (wg_id, wg_w) = (warpgroup_id?, wg_warp?);
        if [lb4, lb3, lb2]
            .iter()
            .any(|id| used_thread_vars.contains(id))
        {
            BasisKind::WgWarpBits(wg_id, wg_w)
        } else if [lg, lb1, lb0]
            .iter()
            .any(|id| used_thread_vars.contains(id))
        {
            BasisKind::WgWarpGroupLo(wg_id, wg_w)
        } else {
            BasisKind::WgWarpLane(wg_id, wg_w)
        }
    } else if [lb4, lb3, lb2]
        .iter()
        .any(|id| used_thread_vars.contains(id))
    {
        BasisKind::WarpBits
    } else if [lg, lb1, lb0]
        .iter()
        .any(|id| used_thread_vars.contains(id))
    {
        BasisKind::WarpGroupLo
    } else if [warpid, laneid]
        .iter()
        .any(|id| used_thread_vars.contains(id))
    {
        BasisKind::WarpLane
    } else {
        BasisKind::TidOnly
    };

    let basis: Vec<u32> = match basis_kind {
        BasisKind::TidOnly => vec![tid_x],
        BasisKind::WarpLane => vec![warpid, laneid],
        BasisKind::WarpGroupLo => vec![warpid, lg, lb1, lb0],
        BasisKind::WarpBits => vec![warpid, lb4, lb3, lb2, lb1, lb0],
        BasisKind::WgWarpLane(wg_id, wg_w) => vec![wg_id, wg_w, laneid],
        BasisKind::WgWarpGroupLo(wg_id, wg_w) => vec![wg_id, wg_w, lg, lb1, lb0],
        BasisKind::WgWarpBits(wg_id, wg_w) => vec![wg_id, wg_w, lb4, lb3, lb2, lb1, lb0],
    };

    type ExpandedBasis = (i64, BTreeMap<u32, i64>, BTreeMap<u32, i64>);
    let expand_to_basis = |e: &LinearExpr| -> Option<ExpandedBasis> {
        let mut uniform_coeffs: BTreeMap<u32, i64> = BTreeMap::new();
        let mut basis_coeffs: BTreeMap<u32, i64> = BTreeMap::new();
        let mut add_basis = |vid: u32, delta: i64| -> Option<()> {
            let cur = basis_coeffs.entry(vid).or_insert(0);
            *cur = cur.checked_add(delta)?;
            Some(())
        };
        for t in &e.terms {
            let info = vars.get(t.var_id)?;
            if info.uniformity < VarUniformity::Thread {
                let cur = uniform_coeffs.entry(t.var_id).or_insert(0);
                *cur = cur.checked_add(t.coeff)?;
                continue;
            }
            match basis_kind {
                BasisKind::TidOnly => {
                    if t.var_id == tid_x {
                        add_basis(tid_x, t.coeff)?;
                    } else {
                        return None;
                    }
                }
                BasisKind::WarpLane => {
                    if t.var_id == tid_x {
                        add_basis(warpid, t.coeff.checked_mul(32)?)?;
                        add_basis(laneid, t.coeff)?;
                    } else if t.var_id == warpid || t.var_id == laneid {
                        add_basis(t.var_id, t.coeff)?;
                    } else {
                        return None;
                    }
                }
                BasisKind::WarpGroupLo => {
                    if t.var_id == tid_x {
                        add_basis(warpid, t.coeff.checked_mul(32)?)?;
                        add_basis(lg, t.coeff.checked_mul(4)?)?;
                        add_basis(lb1, t.coeff.checked_mul(2)?)?;
                        add_basis(lb0, t.coeff)?;
                    } else if t.var_id == laneid {
                        add_basis(lg, t.coeff.checked_mul(4)?)?;
                        add_basis(lb1, t.coeff.checked_mul(2)?)?;
                        add_basis(lb0, t.coeff)?;
                    } else if matches!(t.var_id, id if id == warpid || id == lg || id == lb1 || id == lb0)
                    {
                        add_basis(t.var_id, t.coeff)?;
                    } else {
                        return None;
                    }
                }
                BasisKind::WarpBits => {
                    if t.var_id == tid_x {
                        add_basis(warpid, t.coeff.checked_mul(32)?)?;
                        add_basis(lb4, t.coeff.checked_mul(16)?)?;
                        add_basis(lb3, t.coeff.checked_mul(8)?)?;
                        add_basis(lb2, t.coeff.checked_mul(4)?)?;
                        add_basis(lb1, t.coeff.checked_mul(2)?)?;
                        add_basis(lb0, t.coeff)?;
                    } else if t.var_id == laneid {
                        add_basis(lb4, t.coeff.checked_mul(16)?)?;
                        add_basis(lb3, t.coeff.checked_mul(8)?)?;
                        add_basis(lb2, t.coeff.checked_mul(4)?)?;
                        add_basis(lb1, t.coeff.checked_mul(2)?)?;
                        add_basis(lb0, t.coeff)?;
                    } else if t.var_id == lg {
                        add_basis(lb4, t.coeff.checked_mul(4)?)?;
                        add_basis(lb3, t.coeff.checked_mul(2)?)?;
                        add_basis(lb2, t.coeff)?;
                    } else if matches!(t.var_id, id if id == warpid || id == lb4 || id == lb3 || id == lb2 || id == lb1 || id == lb0)
                    {
                        add_basis(t.var_id, t.coeff)?;
                    } else {
                        return None;
                    }
                }
                BasisKind::WgWarpLane(wg_id, wg_w) => {
                    if t.var_id == tid_x {
                        add_basis(wg_id, t.coeff.checked_mul(128)?)?;
                        add_basis(wg_w, t.coeff.checked_mul(32)?)?;
                        add_basis(laneid, t.coeff)?;
                    } else if t.var_id == warpid {
                        add_basis(wg_id, t.coeff.checked_mul(4)?)?;
                        add_basis(wg_w, t.coeff)?;
                    } else if t.var_id == wg_id || t.var_id == wg_w || t.var_id == laneid {
                        add_basis(t.var_id, t.coeff)?;
                    } else {
                        return None;
                    }
                }
                BasisKind::WgWarpGroupLo(wg_id, wg_w) => {
                    if t.var_id == tid_x {
                        add_basis(wg_id, t.coeff.checked_mul(128)?)?;
                        add_basis(wg_w, t.coeff.checked_mul(32)?)?;
                        add_basis(lg, t.coeff.checked_mul(4)?)?;
                        add_basis(lb1, t.coeff.checked_mul(2)?)?;
                        add_basis(lb0, t.coeff)?;
                    } else if t.var_id == warpid {
                        add_basis(wg_id, t.coeff.checked_mul(4)?)?;
                        add_basis(wg_w, t.coeff)?;
                    } else if t.var_id == laneid {
                        add_basis(lg, t.coeff.checked_mul(4)?)?;
                        add_basis(lb1, t.coeff.checked_mul(2)?)?;
                        add_basis(lb0, t.coeff)?;
                    } else if matches!(t.var_id, id if id == wg_id || id == wg_w || id == lg || id == lb1 || id == lb0)
                    {
                        add_basis(t.var_id, t.coeff)?;
                    } else {
                        return None;
                    }
                }
                BasisKind::WgWarpBits(wg_id, wg_w) => {
                    if t.var_id == tid_x {
                        add_basis(wg_id, t.coeff.checked_mul(128)?)?;
                        add_basis(wg_w, t.coeff.checked_mul(32)?)?;
                        add_basis(lb4, t.coeff.checked_mul(16)?)?;
                        add_basis(lb3, t.coeff.checked_mul(8)?)?;
                        add_basis(lb2, t.coeff.checked_mul(4)?)?;
                        add_basis(lb1, t.coeff.checked_mul(2)?)?;
                        add_basis(lb0, t.coeff)?;
                    } else if t.var_id == warpid {
                        add_basis(wg_id, t.coeff.checked_mul(4)?)?;
                        add_basis(wg_w, t.coeff)?;
                    } else if t.var_id == laneid {
                        add_basis(lb4, t.coeff.checked_mul(16)?)?;
                        add_basis(lb3, t.coeff.checked_mul(8)?)?;
                        add_basis(lb2, t.coeff.checked_mul(4)?)?;
                        add_basis(lb1, t.coeff.checked_mul(2)?)?;
                        add_basis(lb0, t.coeff)?;
                    } else if t.var_id == lg {
                        add_basis(lb4, t.coeff.checked_mul(4)?)?;
                        add_basis(lb3, t.coeff.checked_mul(2)?)?;
                        add_basis(lb2, t.coeff)?;
                    } else if matches!(t.var_id, id if id == wg_id || id == wg_w || id == lb4 || id == lb3 || id == lb2 || id == lb1 || id == lb0)
                    {
                        add_basis(t.var_id, t.coeff)?;
                    } else {
                        return None;
                    }
                }
            }
        }
        uniform_coeffs.retain(|_, c| *c != 0);
        basis_coeffs.retain(|_, c| *c != 0);
        Some((e.constant, uniform_coeffs, basis_coeffs))
    };

    let (off_const, off_uniform, off_basis) = expand_to_basis(&w.byte_offset)?;
    let mut active_thread_terms: Vec<(i64, u32)> = Vec::new();
    for (&vid, &coeff) in &off_basis {
        if coeff <= 0 {
            return None;
        }
        active_thread_terms.push((coeff, vid));
    }
    if active_thread_terms.is_empty() {
        return None;
    }
    active_thread_terms.sort_by_key(|a| std::cmp::Reverse(a.0));
    if !active_thread_terms
        .windows(2)
        .all(|pair| pair[0].0 > pair[1].0)
    {
        return None;
    }

    // Validate all basis upper bounds exist before mutating `out`.
    let mut basis_max: Vec<(u32, i64)> = Vec::with_capacity(basis.len());
    for &vid in &basis {
        let info = vars.get(vid)?;
        if info.min_val != Some(0) {
            return None;
        }
        basis_max.push((vid, info.max_val?));
    }

    // Pre-expand all writer guards (and optional swizzle row) so a failure never leaves orphan
    // declarations in `out`.
    let mut expanded_guards = Vec::with_capacity(w.guards.len());
    for g in &w.guards {
        let lhs = expand_to_basis(&g.lhs)?;
        let rhs = expand_to_basis(&g.rhs)?;
        expanded_guards.push((g.op, lhs, rhs));
    }
    let expanded_sw_row = match swizzle_atom_check {
        Some((sw_row, row_mod, k_res, atom_start)) => {
            Some((expand_to_basis(sw_row)?, row_mod, k_res, atom_start))
        }
        None => None,
    };

    let fmt_expanded =
        |c: i64, u_terms: &BTreeMap<u32, i64>, b_terms: &BTreeMap<u32, i64>| -> String {
            let mut parts = Vec::with_capacity(u_terms.len() + b_terms.len() + 1);
            if c != 0 {
                parts.push(fmt_int(c));
            }
            for (&vid, &coeff) in u_terms {
                push_scaled_var(&mut parts, coeff, format!("v_{vid}"));
            }
            for (&vid, &coeff) in b_terms {
                push_scaled_var(&mut parts, coeff, format!("{tag}_v_{vid}"));
            }
            join_sum(parts)
        };

    let empty_basis: BTreeMap<u32, i64> = BTreeMap::new();
    let u_smt = fmt_expanded(off_const, &off_uniform, &empty_basis);
    let _ = writeln!(out, "(declare-const {tag}_rem0 Int)");
    let _ = writeln!(out, "(assert (= {tag}_rem0 (- {target_byte_smt} {u_smt})))");

    let mut active_set: BTreeSet<u32> = BTreeSet::new();
    for (idx, &(stride, vid)) in active_thread_terms.iter().enumerate() {
        active_set.insert(vid);
        let next = idx + 1;
        // Pure Euclidean division axiom over Z (`rem_idx = stride * q + rem_next, 0 <= rem_next < stride`):
        // conservative definitional extension with zero `(div)`/`(mod)` operators; domain bounds on
        // `{tag}_v_{vid}` stay strictly inside `conj` below.
        let _ = writeln!(out, "(declare-const {tag}_v_{vid} Int)");
        let _ = writeln!(out, "(declare-const {tag}_rem{next} Int)");
        let _ = writeln!(
            out,
            "(assert (= {tag}_rem{idx} (+ (* {} {tag}_v_{vid}) {tag}_rem{next})))",
            fmt_int(stride)
        );
        let _ = writeln!(out, "(assert (>= {tag}_rem{next} 0))");
        let _ = writeln!(out, "(assert (< {tag}_rem{next} {}))", fmt_int(stride));
    }
    for &vid in &basis {
        if !active_set.contains(&vid) {
            // Honor equality guards pinning an inactive basis coordinate (e.g., `warpgroup_id == 1`
            // on a consumer warpgroup whose tile address depends only on `wg_warp` and `laneid`).
            let pinned_val = expanded_guards
                .iter()
                .find_map(|(op, (lc, lu, lb), (rc, ru, rb))| {
                    if !matches!(op, verikernel_core::ir::CmpOp::Eq) {
                        return None;
                    }
                    if lb.len() == 1
                        && lb.get(&vid) == Some(&1)
                        && rb.is_empty()
                        && *lc == 0
                        && lu.is_empty()
                    {
                        Some(fmt_expanded(*rc, ru, &empty_basis))
                    } else if rb.len() == 1
                        && rb.get(&vid) == Some(&1)
                        && lb.is_empty()
                        && *rc == 0
                        && ru.is_empty()
                    {
                        Some(fmt_expanded(*lc, lu, &empty_basis))
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    // Finite-domain witness selection for excluded inactive basis coords
                    // (e.g. `warpgroup_id != 0 && warpgroup_id != 1` on `warpgroup_id in [0, 2]` -> `2`).
                    let (lo, hi) = vars.var_bounds(vid)?;
                    let constraints: Vec<(verikernel_core::ir::CmpOp, i64)> = expanded_guards
                        .iter()
                        .filter_map(|(op, (lc, lu, lb), (rc, ru, rb))| {
                            if lb.len() == 1
                                && lb.get(&vid) == Some(&1)
                                && rb.is_empty()
                                && *lc == 0
                                && lu.is_empty()
                                && ru.is_empty()
                            {
                                Some((*op, *rc))
                            } else if rb.len() == 1
                                && rb.get(&vid) == Some(&1)
                                && lb.is_empty()
                                && *rc == 0
                                && ru.is_empty()
                                && lu.is_empty()
                            {
                                Some((flip_cmp_op(*op), *lc))
                            } else {
                                None
                            }
                        })
                        .collect();
                    filter_finite_domain_values(lo, hi, 16, &constraints)?
                        .into_iter()
                        .next()
                        .map(fmt_int)
                });
            let val_smt = pinned_val.unwrap_or_else(|| "0".to_string());
            let _ = writeln!(out, "(declare-const {tag}_v_{vid} Int)");
            let _ = writeln!(out, "(assert (= {tag}_v_{vid} {val_smt}))");
        }
    }

    let tid_expr = match basis_kind {
        BasisKind::TidOnly => format!("{tag}_v_{tid_x}"),
        BasisKind::WarpLane => format!("(+ (* 32 {tag}_v_{warpid}) {tag}_v_{laneid})"),
        BasisKind::WarpGroupLo => format!(
            "(+ (* 32 {tag}_v_{warpid}) (* 4 {tag}_v_{lg}) (* 2 {tag}_v_{lb1}) {tag}_v_{lb0})"
        ),
        BasisKind::WarpBits => format!(
            "(+ (* 32 {tag}_v_{warpid}) (* 16 {tag}_v_{lb4}) (* 8 {tag}_v_{lb3}) (* 4 {tag}_v_{lb2}) (* 2 {tag}_v_{lb1}) {tag}_v_{lb0})"
        ),
        BasisKind::WgWarpLane(wg_id, wg_w) => {
            format!("(+ (* 128 {tag}_v_{wg_id}) (* 32 {tag}_v_{wg_w}) {tag}_v_{laneid})")
        }
        BasisKind::WgWarpGroupLo(wg_id, wg_w) => format!(
            "(+ (* 128 {tag}_v_{wg_id}) (* 32 {tag}_v_{wg_w}) (* 4 {tag}_v_{lg}) (* 2 {tag}_v_{lb1}) {tag}_v_{lb0})"
        ),
        BasisKind::WgWarpBits(wg_id, wg_w) => format!(
            "(+ (* 128 {tag}_v_{wg_id}) (* 32 {tag}_v_{wg_w}) (* 16 {tag}_v_{lb4}) (* 8 {tag}_v_{lb3}) (* 4 {tag}_v_{lb2}) (* 2 {tag}_v_{lb1}) {tag}_v_{lb0})"
        ),
    };
    let _ = writeln!(out, "(declare-const {tag}_tid_x Int)");
    let _ = writeln!(out, "(assert (= {tag}_tid_x {tid_expr}))");

    let mut conj = Vec::new();
    for (vid, mx) in basis_max {
        conj.push(format!("(>= {tag}_v_{vid} 0)"));
        conj.push(format!("(<= {tag}_v_{vid} {})", fmt_int(mx)));
    }
    conj.push(format!("(>= {tag}_tid_x 0)"));
    conj.push(format!("(<= {tag}_tid_x {})", fmt_int(tx_max)));
    for (op, (lc, lu, lb), (rc, ru, rb)) in expanded_guards {
        let ls = fmt_expanded(lc, &lu, &lb);
        let rs = fmt_expanded(rc, &ru, &rb);
        conj.push(fmt_cmp_op(op, &ls, &rs));
    }
    let w_off = fmt_expanded(off_const, &off_uniform, &off_basis);
    if let Some(((sc, su, sb), row_mod, k_res, atom_start)) = expanded_sw_row {
        let sw_row_smt = fmt_expanded(sc, &su, &sb);
        let _ = writeln!(out, "(declare-const {tag}_sw_qr Int)");
        let _ = writeln!(out, "(declare-const {tag}_sw_rem Int)");
        let _ = writeln!(
            out,
            "(assert (= {sw_row_smt} (+ (* {row_mod} {tag}_sw_qr) {tag}_sw_rem)))"
        );
        let _ = writeln!(out, "(assert (>= {tag}_sw_rem 0))");
        let _ = writeln!(out, "(assert (< {tag}_sw_rem {row_mod}))");
        conj.push(format!("(= {tag}_sw_rem {k_res})"));
        conj.push(format!("(>= {w_off} {atom_start})"));
        conj.push(format!(
            "(<= (+ {w_off} {}) (+ {atom_start} 16))",
            i64::from(w.width_bytes)
        ));
    }
    conj.push(format!("(>= {target_byte_smt} {w_off})"));
    conj.push(format!(
        "(< {target_byte_smt} (+ {w_off} {}))",
        i64::from(w.width_bytes)
    ));
    Some(format!("(and {})", conj.join(" ")))
}

/// Builds the minimal sound quantified variable set for a `SharedReadInitialized` writer `w`.
///
/// Prunes unreferenced bijective bit-decomposition children (`lane_bit4..2` -> `lane_group`,
/// `lane_group/lane_bit1..0` -> `laneid`, `warpid/laneid` -> 1D `tid.x`) so Presburger `LIA`
/// quantifier elimination does not pay an exponential search blowup on unused bit variables.
fn writer_quantified_var_set(
    w: &verikernel_core::ir::SharedWriteSpec,
    vars: &VarTable,
    min_u: VarUniformity,
    is_remote_cluster: bool,
) -> BTreeSet<u32> {
    let mut direct: BTreeSet<u32> = BTreeSet::new();
    let mut collect_expr = |e: &LinearExpr| {
        for t in &e.terms {
            if vars.get(t.var_id).is_some_and(|i| i.uniformity >= min_u) {
                direct.insert(t.var_id);
            }
        }
    };
    collect_expr(&w.byte_offset);
    if let Some(sr) = &w.swizzle_row {
        collect_expr(sr);
    }
    for g in &w.guards {
        collect_expr(&g.lhs);
        collect_expr(&g.rhs);
    }
    if is_remote_cluster && let Some(dr) = &w.dest_rank {
        collect_expr(dr);
    }

    let tid_x = vars.id_of("tid.x");
    let tid_y = vars.id_of("tid.y");
    let tid_z = vars.id_of("tid.z");
    let warpid = vars.id_of("warpid");
    let laneid = vars.id_of("laneid");
    let lane_group = vars.id_of("lane_group");
    let lb0 = vars.id_of("lane_bit0");
    let lb1 = vars.id_of("lane_bit1");
    let lb2 = vars.id_of("lane_bit2");
    let lb3 = vars.id_of("lane_bit3");
    let lb4 = vars.id_of("lane_bit4");

    let bijective_parents: BTreeSet<u32> =
        [tid_x, laneid, lane_group].into_iter().flatten().collect();

    // Close `direct` over `ite_def`, non-bijective-parent `linear_def`, and any `extra_equalities`
    // / `extra_cmps` mentioning a variable in `set` (excluding the 2D/3D flat_tid equality which
    // is handled explicitly below).
    let mut set = direct;
    let mut work: Vec<u32> = set.iter().copied().collect();
    let has_2d_3d_flat_eq = vars.equalities().iter().any(|(l, r)| {
        let mentions_yz = [tid_y, tid_z]
            .into_iter()
            .flatten()
            .any(|id| l.terms.iter().chain(r.terms.iter()).any(|t| t.var_id == id));
        let mentions_wl = [warpid, laneid]
            .into_iter()
            .flatten()
            .any(|id| l.terms.iter().chain(r.terms.iter()).any(|t| t.var_id == id));
        mentions_yz && mentions_wl
    });

    while let Some(vid) = work.pop() {
        let Some(info) = vars.get(vid) else {
            continue;
        };
        if let Some(def) = &info.linear_def
            && !bijective_parents.contains(&vid)
        {
            for t in &def.terms {
                if vars.get(t.var_id).is_some_and(|i| i.uniformity >= min_u) && set.insert(t.var_id)
                {
                    work.push(t.var_id);
                }
            }
        }
        if let Some((cmp, then_e, else_e)) = &info.ite_def {
            for t in cmp
                .lhs
                .terms
                .iter()
                .chain(cmp.rhs.terms.iter())
                .chain(then_e.terms.iter())
                .chain(else_e.terms.iter())
            {
                if vars.get(t.var_id).is_some_and(|i| i.uniformity >= min_u) && set.insert(t.var_id)
                {
                    work.push(t.var_id);
                }
            }
        }
        for (l, r) in vars.equalities() {
            let is_flat_eq = has_2d_3d_flat_eq
                && [tid_y, tid_z]
                    .into_iter()
                    .flatten()
                    .any(|id| l.terms.iter().chain(r.terms.iter()).any(|t| t.var_id == id));
            if is_flat_eq {
                continue;
            }
            if l.terms
                .iter()
                .chain(r.terms.iter())
                .any(|t| t.var_id == vid)
            {
                for t in l.terms.iter().chain(r.terms.iter()) {
                    if vars.get(t.var_id).is_some_and(|i| i.uniformity >= min_u)
                        && set.insert(t.var_id)
                    {
                        work.push(t.var_id);
                    }
                }
            }
        }
        for c in vars.extra_cmps() {
            if c.lhs
                .terms
                .iter()
                .chain(c.rhs.terms.iter())
                .any(|t| t.var_id == vid)
            {
                for t in c.lhs.terms.iter().chain(c.rhs.terms.iter()) {
                    if vars.get(t.var_id).is_some_and(|i| i.uniformity >= min_u)
                        && set.insert(t.var_id)
                    {
                        work.push(t.var_id);
                    }
                }
            }
        }
    }

    // Expand minimally along the bijective thread coordinate hierarchy ONLY when required.
    let has_hi_bits = [lb2, lb3, lb4]
        .into_iter()
        .flatten()
        .any(|id| set.contains(&id));
    let has_lo_bits = has_hi_bits
        || [lane_group, lb0, lb1]
            .into_iter()
            .flatten()
            .any(|id| set.contains(&id));
    let has_wl = has_lo_bits
        || [warpid, laneid]
            .into_iter()
            .flatten()
            .any(|id| set.contains(&id));
    let has_tids = [tid_x, tid_y, tid_z]
        .into_iter()
        .flatten()
        .any(|id| set.contains(&id));

    let block_x_mult_32 = tid_x
        .and_then(|id| vars.get(id))
        .and_then(|i| i.max_val)
        .zip(warpid.and_then(|id| vars.get(id)).and_then(|i| i.max_val))
        .is_some_and(|(tx_max, w_max)| tx_max + 1 == 32 * (w_max + 1));

    if has_hi_bits {
        for id in [lane_group, lb2, lb3, lb4].into_iter().flatten() {
            set.insert(id);
        }
    }
    if has_lo_bits {
        for id in [laneid, lane_group, lb0, lb1].into_iter().flatten() {
            set.insert(id);
        }
    }
    if has_2d_3d_flat_eq && (has_tids || has_wl) {
        for id in [tid_x, tid_y, tid_z, warpid, laneid].into_iter().flatten() {
            set.insert(id);
        }
    } else if has_wl && (has_tids || !block_x_mult_32) {
        for id in [tid_x, warpid, laneid].into_iter().flatten() {
            set.insert(id);
        }
    }
    // Include CTA-level cluster coordinates when quantifying over remote cluster CTAs.
    if is_remote_cluster {
        for v in vars.all() {
            if v.uniformity == VarUniformity::Cta && v.is_coord() {
                set.insert(v.id);
            }
        }
    }
    set
}

/// Exact non-incremental quantified Presburger `LIA` discharge for `SharedReadInitialized`,
/// reusing a batch-verified `lia_preamble` across `Z3 ∧ CVC5`.
pub(super) fn discharge_shared_read_init_exact_lia(
    ob: &ArithObligation,
    lia_preamble: &str,
    ctx: &ObligationContext<'_>,
) -> SmtResult {
    let ArithObligation::SharedReadInitialized {
        byte_offset,
        width_bytes,
        swizzle,
        swizzle_row,
        addr_lanes,
        guards,
        writers,
        ..
    } = ob
    else {
        return SmtResult::Unknown {
            reason: "expected SharedReadInitialized".to_string(),
        };
    };

    let vars = ctx.var_table;
    let mut neg = String::new();

    for g in guards {
        let _ = writeln!(neg, "(assert {})", fmt_linear_cmp(g, ""));
    }
    if let Some(lanes) = *addr_lanes
        && lanes < 32
        && let Some(lid) = vars.id_of("laneid")
    {
        let _ = writeln!(neg, "(assert (< v_{lid} {lanes}))");
    }
    if *width_bytes == 0 {
        neg.push_str("(assert false)\n");
        return run_non_incremental_lia_query(lia_preamble, &neg, vars, ctx.mode, ctx.timeout_ms);
    }
    if xor_swizzle_bits(*swizzle).is_some() && swizzle_row.is_none() {
        neg.push_str("(assert true)\n");
        return run_non_incremental_lia_query(lia_preamble, &neg, vars, ctx.mode, ctx.timeout_ms);
    }

    let r_phys = emit_physical_smem_byte_expr(
        &mut neg,
        "rd",
        byte_offset,
        *swizzle,
        swizzle_row,
        vars,
        "",
        None,
    );
    let _ = writeln!(neg, "(declare-const read_byte Int)");
    let _ = writeln!(neg, "(assert (>= read_byte {r_phys}))");
    let _ = writeln!(
        neg,
        "(assert (< read_byte (+ {r_phys} {})))",
        i64::from(*width_bytes)
    );

    let rank_id = vars.id_of("cluster_ctarank");
    let mut declared_rb_bits: BTreeSet<u32> = BTreeSet::new();

    for (wi, w) in writers.iter().enumerate() {
        if w.width_bytes == 0 || (xor_swizzle_bits(w.swizzle).is_some() && w.swizzle_row.is_none())
        {
            continue;
        }
        let is_remote_cluster = w.is_cluster && w.dest_rank.is_some();
        if writer_uses_non_coord_cloned(w, vars, is_remote_cluster) {
            // Non-coord runtime values cannot be existentially chosen across threads/CTAs:
            // only same-thread coverage is sound (and only for local-CTA writes).
            if !is_remote_cluster {
                let clause =
                    format_same_thread_writer_cover(&mut neg, &format!("wl_{wi}"), w, vars);
                let _ = writeln!(neg, "(assert (not {clause}))");
            }
            continue;
        }
        if is_remote_cluster && rank_id.is_none() {
            continue;
        }

        let sfx = format!("_w{wi}");
        let min_u = if is_remote_cluster {
            VarUniformity::Cta
        } else {
            VarUniformity::Thread
        };
        let cloned_w = writer_quantified_var_set(w, vars, min_u, is_remote_cluster);

        let mut base_binders: Vec<String> = Vec::new();
        let mut base_conj: Vec<String> = Vec::new();
        collect_cloned_var_axioms(vars, &sfx, &cloned_w, &mut base_binders, &mut base_conj);
        for g in &w.guards {
            base_conj.push(fmt_linear_cmp_by_set(g, &sfx, &cloned_w));
        }
        if is_remote_cluster && let (Some(dr), Some(rid)) = (&w.dest_rank, rank_id) {
            base_conj.push(format!(
                "(= {} v_{rid})",
                fmt_linear_expr_by_set(dr, &sfx, &cloned_w)
            ));
        }

        let base_str = fmt_linear_expr_by_set(&w.byte_offset, &sfx, &cloned_w);
        let row_str = w
            .swizzle_row
            .as_ref()
            .map(|r| fmt_linear_expr_by_set(r, &sfx, &cloned_w));

        // Involutive ground-constant unswizzle for intra-16B-atom XOR-swizzled writers:
        // decomposes `read_byte` OUTSIDE the quantifier so each swizzle row residue `k` is a
        // pure linear `forall` with zero quantified swizzle bits and zero `ite`s.
        if let Some(bits) = xor_swizzle_bits(w.swizzle)
            && w.width_bytes <= 16
            && let (Some(sw_row), Some(r_str)) = (&w.swizzle_row, row_str.as_deref())
        {
            let period: i64 = 16i64 << bits;
            let row_mod: i64 = 1i64 << bits;
            if declared_rb_bits.insert(bits) {
                let _ = writeln!(neg, "(declare-const rb{bits}_q Int)");
                let _ = writeln!(neg, "(declare-const rb{bits}_rem Int)");
                let _ = writeln!(
                    neg,
                    "(assert (and (>= rb{bits}_rem 0) (< rb{bits}_rem 16)))"
                );
                let mut parts = vec![format!("(* {period} rb{bits}_q)")];
                for b in 0..bits {
                    let byte_w = 16i64 << b;
                    let _ = writeln!(neg, "(declare-const rb{bits}_p{b} Int)");
                    let _ = writeln!(neg, "(assert (or (= rb{bits}_p{b} 0) (= rb{bits}_p{b} 1)))");
                    parts.push(format!("(* {byte_w} rb{bits}_p{b})"));
                }
                parts.push(format!("rb{bits}_rem"));
                let _ = writeln!(neg, "(assert (= read_byte (+ {})))", parts.join(" "));
            }
            let (k_lo, k_hi, exact_row) = match vars.expr_bounds(sw_row) {
                Some((lo, hi)) if lo >= 0 && hi < row_mod => (lo, hi, true),
                _ => (0, row_mod - 1, false),
            };
            for k in k_lo..=k_hi {
                let mut atom_parts = vec![format!("(* {period} rb{bits}_q)")];
                for b in 0..bits {
                    let byte_w = 16i64 << b;
                    if (k >> b) & 1 != 0 {
                        atom_parts.push(format!("(* {byte_w} (- 1 rb{bits}_p{b}))"));
                    } else {
                        atom_parts.push(format!("(* {byte_w} rb{bits}_p{b})"));
                    }
                }
                let atom_start = format!("(+ {})", atom_parts.join(" "));
                let unswz_rb = format!("(+ {atom_start} rb{bits}_rem)");

                let mut binders = base_binders.clone();
                let mut conj = base_conj.clone();
                if exact_row {
                    conj.push(format!("(= {r_str} {k})"));
                } else {
                    let qr = format!("sw{wi}_qr{k}");
                    binders.push(format!("({qr} Int)"));
                    conj.push(format!("(= {r_str} (+ (* {row_mod} {qr}) {k}))"));
                }
                // Intra-16B-atom condition guarantees exact involutive XOR bijection on every byte.
                conj.push(format!("(>= {base_str} {atom_start})"));
                conj.push(format!(
                    "(<= (+ {base_str} {}) (+ {atom_start} 16))",
                    i64::from(w.width_bytes)
                ));
                conj.push(format!("(>= {unswz_rb} {base_str})"));
                conj.push(format!(
                    "(< {unswz_rb} (+ {base_str} {}))",
                    i64::from(w.width_bytes)
                ));

                if binders.is_empty() {
                    let _ = writeln!(neg, "(assert (not (and {})))", conj.join(" "));
                } else {
                    let _ = writeln!(
                        neg,
                        "(assert (forall ({}) (not (and {}))))",
                        binders.join(" "),
                        conj.join(" ")
                    );
                }
            }
            continue;
        }

        let mut binders = base_binders;
        let mut conj = base_conj;
        let w_phys_expr = if let Some(decomp) =
            build_xor_swizzle_decomp(&format!("sw{wi}"), &base_str, w.swizzle, row_str.as_deref())
        {
            binders.extend(decomp.binders);
            conj.extend(decomp.constraints);
            decomp.phys_expr
        } else {
            base_str
        };

        conj.push(format!("(>= read_byte {w_phys_expr})"));
        conj.push(format!(
            "(< read_byte (+ {w_phys_expr} {}))",
            i64::from(w.width_bytes)
        ));

        if binders.is_empty() {
            let _ = writeln!(neg, "(assert (not (and {})))", conj.join(" "));
        } else {
            let _ = writeln!(
                neg,
                "(assert (forall ({}) (not (and {}))))",
                binders.join(" "),
                conj.join(" ")
            );
        }
    }

    run_non_incremental_lia_query(lia_preamble, &neg, vars, ctx.mode, ctx.timeout_ms)
}
