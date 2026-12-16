//! Quantifier-free constructive affine inverse output coverage verification (`QF_LIA` in
//! `Z3 ∧ CVC5`) for 1D/2D/N-D dense global-store, multi-warp MMA tile-store, TMA-store
//! (ranks `1..=5`). Scatter uses a separate logical source-domain inverse in `scatter`.

use super::expr::{IdxAtom, IdxExpr, IdxGuard, RecordedStore};
use super::scatter::{integer_load_bounds, inverse, store_match, unchanged};
use super::smt_equiv::LiaEmitter;
use super::spec_lower::SpecLowerCtx;
use crate::ptx::VarTable;
use crate::ptx::VarUniformity;
use crate::ptx::lower::{GlobalSiteMeta, LoweredKernel, TmaSiteMeta};
use crate::ptx::sym::expr_as_const;
use crate::smt::{
    SmtResult, SolverMode, check_checked_smt2_with_witness, emit_launch_bounds_conj,
    emit_non_launch_preamble, fmt_int, fmt_linear_cmp, fmt_linear_expr,
};
use crate::spec::LaunchBinding;
use crate::verify::{Domain, FailureDiagnostic};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use verikernel_core::ir::{BufferContract, CmpOp, LinearCmp, LinearExpr};

/// Verifies full dense coverage of an `Out` buffer across its N-D `BufferContract` shape
/// using quantifier-free constructive inverse witnesses in `QF_LIA` (`Z3 ∧ CVC5`).
#[allow(clippy::too_many_arguments)]
pub(super) fn verify_dense_output_coverage_qf_lia(
    out_name: &str,
    bc: &BufferContract,
    nd_dims: Option<&[LinearExpr]>,
    store_sites: &[(u32, &GlobalSiteMeta)],
    paged_mma: bool,
    lowered: &LoweredKernel,
    launch: &LaunchBinding,
    mode: SolverMode,
    timeout_ms: u64,
    failures: &mut Vec<FailureDiagnostic>,
    inconclusives: &mut Vec<FailureDiagnostic>,
) {
    let vars = &lowered.var_table;
    let first_line = store_sites
        .first()
        .map(|&(site_id, _)| lowered.origins.source_line(site_id))
        .unwrap_or(1);

    let site_rank = store_sites
        .first()
        .map(|&(_, s)| s.coords.len())
        .unwrap_or(2);
    let dims: Vec<LinearExpr> = if let Some(nd) = nd_dims
        && nd.len() == site_rank
    {
        nd.iter().map(LinearExpr::duplicate).collect()
    } else if bc.dims.len() == site_rank {
        bc.dims.iter().rev().map(LinearExpr::duplicate).collect()
    } else if site_rank == 1 {
        vec![bc.dims[0].duplicate()]
    } else {
        let rows = if bc.dims.len() >= 2 {
            bc.dims[1].duplicate()
        } else {
            LinearExpr::constant(1)
        };
        vec![rows, bc.dims[0].duplicate()]
    };
    let rank = dims.len();
    let cov_names: Vec<String> = (0..rank).map(|d| format!("cov_{d}")).collect();

    let binding_stmts = if paged_mma {
        paged_mma_inverse(&cov_names, vars, launch)
    } else {
        build_constructive_inverse_nd(store_sites, &dims, &cov_names, vars, launch)
    };
    let Some(binding_stmts) = binding_stmts else {
        inconclusives.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "UninvertibleOutputCoverage".to_string(),
            line: first_line,
            message: format!(
                "could not construct QF_LIA inverse witness proving full dense coverage of `{out_name}`"
            ),
            witness: BTreeMap::new(),
        });
        return;
    };

    let mut site_disj = Vec::new();
    for &(_, s) in store_sites {
        let mut conj = Vec::new();
        for g in &s.guards {
            conj.push(fmt_linear_cmp(g, ""));
        }
        let s_coords: Vec<LinearExpr> = if s.coords.len() == rank {
            s.coords.iter().map(LinearExpr::duplicate).collect()
        } else if rank == 1 {
            vec![s.col.duplicate()]
        } else {
            vec![s.row.duplicate(), s.col.duplicate()]
        };
        let w_s = i64::from(s.width_elems.max(1));
        for d in 0..rank {
            if s.broadcast_rank_axis && d == 0 {
                continue;
            }
            let cs = fmt_linear_expr(&s_coords[d], "");
            let cv = &cov_names[d];
            if d + 1 == rank {
                conj.push(format!("(<= {cs} {cv})"));
                conj.push(format!("(< {cv} (+ {cs} {w_s}))"));
            } else {
                conj.push(format!("(= {cs} {cv})"));
            }
        }
        site_disj.push(format!("(and {})", conj.join(" ")));
    }
    let covered = if site_disj.len() == 1 {
        site_disj.remove(0)
    } else {
        format!("(or {})", site_disj.join(" "))
    };
    discharge_coverage_negation_qf_lia(
        out_name,
        false,
        first_line,
        &dims,
        &cov_names,
        &binding_stmts,
        &covered,
        vars,
        mode,
        timeout_ms,
        failures,
        inconclusives,
    );
}

#[allow(clippy::too_many_arguments)]
fn discharge_coverage_negation_qf_lia(
    out_name: &str,
    is_tma: bool,
    first_line: u32,
    dims: &[LinearExpr],
    cov_names: &[String],
    binding_stmts: &str,
    covered: &str,
    vars: &VarTable,
    mode: SolverMode,
    timeout_ms: u64,
    failures: &mut Vec<FailureDiagnostic>,
    inconclusives: &mut Vec<FailureDiagnostic>,
) {
    let mut fresh_preamble = emit_non_launch_preamble(vars);
    for cv in cov_names {
        let _ = writeln!(fresh_preamble, "(declare-const {cv} Int)");
    }
    let launch_bounds = emit_launch_bounds_conj(vars);
    let mut domain_conj = Vec::with_capacity(dims.len() * 2);
    for (cv, dim_e) in cov_names.iter().zip(dims) {
        let dim_smt = fmt_linear_expr(dim_e, "");
        domain_conj.push(format!("(<= 0 {cv})"));
        domain_conj.push(format!("(< {cv} {dim_smt})"));
    }

    let mut full_neg = String::new();
    let _ = writeln!(full_neg, "(assert (and {}))", domain_conj.join(" "));
    full_neg.push_str(binding_stmts);
    let _ = writeln!(full_neg, "(assert (not (and {launch_bounds} {covered})))");

    let label = if is_tma { "TMA output" } else { "output" };
    match check_checked_smt2_with_witness(&fresh_preamble, &full_neg, vars, mode, timeout_ms) {
        SmtResult::Proved => {}
        SmtResult::Refuted { solver, witness } => {
            failures.push(FailureDiagnostic {
                domain: Domain::Functional,
                code: "IncompleteOutputCoverage".to_string(),
                line: first_line,
                message: format!(
                    "dense {label} `{out_name}` is not fully covered across its declared domain (counterexample from {solver})"
                ),
                witness,
            });
        }
        SmtResult::Disagreement { z3, cvc5 } => {
            inconclusives.push(FailureDiagnostic {
                domain: Domain::Functional,
                code: "SolverDisagreement".to_string(),
                line: first_line,
                message: format!(
                    "{label} coverage check on `{out_name}` disagreed (z3={z3}, cvc5={cvc5})"
                ),
                witness: BTreeMap::new(),
            });
        }
        SmtResult::Unknown { reason } => {
            inconclusives.push(FailureDiagnostic {
                domain: Domain::Functional,
                code: "OutputCoverageInconclusive".to_string(),
                line: first_line,
                message: format!("{label} coverage check on `{out_name}` inconclusive: {reason}"),
                witness: BTreeMap::new(),
            });
        }
    }
}

/// Verifies full dense TMA-store output coverage for ranks `1..=5` in `QF_LIA` (`Z3 ∧ CVC5`).
#[allow(clippy::too_many_arguments)]
pub(super) fn verify_dense_tma_output_coverage_qf_lia(
    out_name: &str,
    bc: &BufferContract,
    nd_dims: Option<&[LinearExpr]>,
    store_sites: &[(u32, &TmaSiteMeta)],
    lowered: &LoweredKernel,
    launch: &LaunchBinding,
    mode: SolverMode,
    timeout_ms: u64,
    failures: &mut Vec<FailureDiagnostic>,
    inconclusives: &mut Vec<FailureDiagnostic>,
) {
    let vars = &lowered.var_table;
    let first_line = store_sites
        .first()
        .map(|&(site_id, _)| lowered.origins.source_line(site_id))
        .unwrap_or(1);

    let first_tma = store_sites.first().map(|&(_, s)| s);
    let is_linear = first_tma.is_some_and(|s| s.linear_row.is_some() && s.linear_col.is_some());
    let tma_rank = if is_linear {
        2usize
    } else {
        first_tma.map(|s| s.coords.len()).unwrap_or(2)
    };
    if tma_rank == 0 || tma_rank > 5 {
        inconclusives.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "UninvertibleOutputCoverage".to_string(),
            line: first_line,
            message: format!(
                "dense TMA output `{out_name}` uses unsupported rank-{tma_rank} tensor coordinates"
            ),
            witness: BTreeMap::new(),
        });
        return;
    }

    let dims: Vec<LinearExpr> = if let Some(nd) = nd_dims
        && nd.len() == tma_rank
    {
        nd.iter().map(LinearExpr::duplicate).collect()
    } else if bc.dims.len() == tma_rank {
        bc.dims.iter().rev().map(LinearExpr::duplicate).collect()
    } else if tma_rank == 2 && bc.dims.len() == 1 {
        vec![LinearExpr::constant(1), bc.dims[0].duplicate()]
    } else {
        inconclusives.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "UninvertibleOutputCoverage".to_string(),
            line: first_line,
            message: format!(
                "dense rank-{tma_rank} TMA output `{out_name}` missing resolved N-D buffer dims"
            ),
            witness: BTreeMap::new(),
        });
        return;
    };
    let cov_names: Vec<String> = (0..tma_rank).map(|d| format!("cov_{d}")).collect();

    let Some(binding_stmts) =
        build_tma_constructive_inverse_nd(store_sites, &cov_names, vars, launch)
    else {
        inconclusives.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "UninvertibleOutputCoverage".to_string(),
            line: first_line,
            message: format!(
                "could not construct QF_LIA inverse witness proving full dense TMA coverage of `{out_name}`"
            ),
            witness: BTreeMap::new(),
        });
        return;
    };

    let mut site_disj = Vec::new();
    for &(site_id, s) in store_sites {
        let mut conj = Vec::new();
        for g in &s.guards {
            conj.push(fmt_linear_cmp(g, ""));
        }
        if let (Some(lr), Some(lc)) = (&s.linear_row, &s.linear_col) {
            let r_s = fmt_linear_expr(lr, "");
            let c_s = fmt_linear_expr(lc, "");
            let w_s = i64::from(s.linear_width_elems.max(1));
            conj.push(format!("(= {r_s} {})", cov_names[0]));
            conj.push(format!("(<= {c_s} {})", cov_names[1]));
            conj.push(format!("(< {} (+ {c_s} {w_s}))", cov_names[1]));
        } else if s.coords.len() == tma_rank && s.box_dims.len() == tma_rank {
            // TMA `coords` / `box_dims` are innermost-first; `cov_names` are outermost-first.
            for (d, cv) in cov_names.iter().enumerate().take(tma_rank) {
                let tma_idx = tma_rank - 1 - d;
                let c_s = fmt_linear_expr(&s.coords[tma_idx], "");
                let b_s = i64::from(s.box_dims[tma_idx].max(1));
                conj.push(format!("(<= {c_s} {cv})"));
                conj.push(format!("(< {cv} (+ {c_s} {b_s}))"));
            }
        } else {
            inconclusives.push(FailureDiagnostic {
                domain: Domain::Functional,
                code: "UninvertibleOutputCoverage".to_string(),
                line: lowered.origins.source_line(site_id),
                message: format!(
                    "dense TMA output `{out_name}` rank mismatch on site coords ({} vs {tma_rank})",
                    s.coords.len()
                ),
                witness: BTreeMap::new(),
            });
            return;
        }
        site_disj.push(format!("(and {})", conj.join(" ")));
    }
    let covered = if site_disj.len() == 1 {
        site_disj.remove(0)
    } else {
        format!("(or {})", site_disj.join(" "))
    };
    discharge_coverage_negation_qf_lia(
        out_name,
        true,
        first_line,
        &dims,
        &cov_names,
        &binding_stmts,
        &covered,
        vars,
        mode,
        timeout_ms,
        failures,
        inconclusives,
    );
}

fn bind_const_eq_coord_guards(
    guards: &[LinearCmp],
    out: &mut String,
    bound_vars: &mut BTreeSet<u32>,
    vars: &VarTable,
) {
    // A bound physical warp already determines both parts of its ID.
    // Reasserting a guard as a second definition could suppress holes.
    for (v, val) in extract_const_coord_pins(guards, bound_vars, vars) {
        if vars
            .id_of("warpid")
            .is_some_and(|id| bound_vars.contains(&id))
            && [vars.id_of("warpgroup_id"), vars.id_of("wg_warp")].contains(&Some(v))
        {
            continue;
        }
        let _ = writeln!(out, "(assert (= v_{v} {}))", fmt_int(val));
        bound_vars.insert(v);
    }
}

fn emit_lane_and_unused_bindings(
    out: &mut String,
    bound_vars: &BTreeSet<u32>,
    vars: &VarTable,
    launch: &LaunchBinding,
) -> Option<()> {
    // A witness has to exist for *every* output coordinate, including
    // coordinates beyond the launch. Here we may choose unused coordinates
    // and decompose integers into digits. Hardware limits belong exclusively
    // to the conclusion of the coverage query.
    let bound = |id: u32| bound_vars.contains(&id);
    if bound_vars
        .iter()
        .any(|&id| !vars.get(id).is_some_and(|v| v.is_coord()))
    {
        return None;
    }
    let zero = |out: &mut String, v: u32| {
        let _ = writeln!(out, "(assert (= v_{v} 0))");
    };
    let digit = |out: &mut String, v: u32, radix: u32| {
        let _ = writeln!(out, "(assert (and (<= 0 v_{v}) (< v_{v} {radix})))");
    };
    for (axis, rev) in ["ctaid.x", "ctaid.y", "ctaid.z"]
        .into_iter()
        .zip(crate::ptx::sym::CTA_AXIS_REV_NAMES)
    {
        let id = vars.id_of(axis)?;
        let reversed = vars.id_of(rev).is_some_and(bound);
        if reversed && bound(id) {
            return None;
        }
        let direct = bound(id) || reversed;
        if axis == "ctaid.x" {
            let rank = vars.id_of("cluster_ctarank")?;
            if let Some(cluster) = vars.id_of("cluster_id.x") {
                if direct {
                    if bound(cluster) || bound(rank) {
                        return None;
                    }
                    digit(out, rank, launch.cluster_ctas);
                } else {
                    if !bound(cluster) {
                        zero(out, cluster);
                    }
                    if !bound(rank) {
                        zero(out, rank);
                    }
                }
                continue;
            } else if !bound(rank) {
                zero(out, rank);
            }
        }
        if !direct {
            zero(out, id);
        }
    }
    if let Some(rank) = vars.rank_var_id()
        && !bound(rank)
    {
        zero(out, rank);
    }
    for name in ["tid.y", "tid.z"] {
        let id = vars.id_of(name)?;
        if !bound(id) {
            zero(out, id);
        }
    }
    let tid = vars.id_of("tid.x")?;
    let warp = vars.id_of("warpid")?;
    let wg = vars.id_of("warpgroup_id")?;
    let within = vars.id_of("wg_warp")?;
    let lane = vars.id_of("laneid")?;
    let group = vars.id_of("lane_group")?;
    let high = [
        vars.id_of("lane_bit4")?,
        vars.id_of("lane_bit3")?,
        vars.id_of("lane_bit2")?,
    ];
    let low = [vars.id_of("lane_bit1")?, vars.id_of("lane_bit0")?];
    let high_bound = high.into_iter().any(bound);
    let bits_bound = high_bound || low.into_iter().any(bound);
    let lane_bound = bound(lane) || bound(group) || bits_bound;
    let warp_bound = bound(warp) || bound(wg) || bound(within);
    if bound(tid) && (warp_bound || lane_bound)
        || bound(warp) && (bound(wg) || bound(within))
        || bound(lane) && (bound(group) || bits_bound)
        || bound(group) && high_bound
    {
        return None;
    }
    // The hardware identities in VarTable determine all remaining digits
    // from the flat thread index, or vice versa. Keep the most significant
    // digit unrestricted, even in a partial warp or a single-warp block.
    let direct_tid = bound(tid) || !(warp_bound || lane_bound);
    if direct_tid && !bound(tid) {
        zero(out, tid);
    }
    if direct_tid || bound(warp) {
        digit(out, within, 4);
    } else {
        for id in [wg, within] {
            if !bound(id) {
                zero(out, id);
            }
        }
    }
    for id in high.into_iter().chain(low) {
        if !bound(id) {
            if direct_tid || bound(lane) || (bound(group) && high[1..].contains(&id)) {
                digit(out, id, 2);
            } else if !bound(group) || id != high[0] {
                zero(out, id);
            }
        }
    }
    Some(())
}

pub(super) fn extract_const_coord_pins(
    guards: &[LinearCmp],
    bound_vars: &BTreeSet<u32>,
    vars: &VarTable,
) -> BTreeMap<u32, i64> {
    let mut pins = BTreeMap::new();
    for g in guards {
        let diff = IdxExpr::from_linear(&g.lhs).sub(&IdxExpr::from_linear(&g.rhs));
        let Some((v, coeff, c0)) = diff.single_var_affine() else {
            continue;
        };
        if (coeff != 1 && coeff != -1) || bound_vars.contains(&v) || pins.contains_key(&v) {
            continue;
        }
        let Some(vi) = vars.get(v) else {
            continue;
        };
        if !vi.is_coord() {
            continue;
        }
        let val = if coeff == 1 { -c0 } else { c0 };
        match g.op {
            CmpOp::Eq => {
                pins.insert(v, val);
            }
            CmpOp::Ne => {
                if let (Some(mn), Some(mx)) = (vi.min_val, vi.max_val)
                    && mn < mx
                {
                    let witness = if val == mn { mn + 1 } else { mn };
                    pins.insert(v, witness);
                }
            }
            _ => {}
        }
    }
    pins
}

fn build_tma_constructive_inverse_nd(
    sites: &[(u32, &TmaSiteMeta)],
    cov_names: &[String],
    vars: &VarTable,
    launch: &LaunchBinding,
) -> Option<String> {
    if sites.is_empty() {
        return None;
    }
    let rank = cov_names.len();

    // Extract `(coord_expr, box_width)` per axis for every TMA store site.
    let mut site_axes: Vec<Vec<(IdxExpr, i64)>> = Vec::with_capacity(sites.len());
    for &(_, s) in sites {
        let axes: Vec<(IdxExpr, i64)> = if let (Some(lr), Some(lc)) = (&s.linear_row, &s.linear_col)
        {
            if rank != 2 {
                return None;
            }
            vec![
                (IdxExpr::from_linear(lr), 1i64),
                (
                    IdxExpr::from_linear(lc),
                    i64::from(s.linear_width_elems.max(1)),
                ),
            ]
        } else if s.coords.len() == rank && s.box_dims.len() == rank {
            (0..rank)
                .map(|d| {
                    let ti = rank - 1 - d;
                    (
                        IdxExpr::from_linear(&s.coords[ti]),
                        i64::from(s.box_dims[ti].max(1)),
                    )
                })
                .collect()
        } else {
            return None;
        };
        site_axes.push(axes);
    }

    // Check axis compatibility across all sites:
    // - either all sites have a constant coordinate `off_i >= 0`,
    // - or all sites share `(v, coeff)` with `0 <= off_i` and `off_i + box_w_i <= coeff`.
    #[derive(Clone, Copy)]
    enum AxisSpec {
        Const,
        Affine { var: u32, coeff: i64 },
    }
    let mut axis_specs: Vec<AxisSpec> = Vec::with_capacity(rank);
    let mut site_offsets: Vec<Vec<(i64, i64)>> = vec![Vec::with_capacity(rank); sites.len()];

    for d in 0..rank {
        let (ref ck0, box0) = site_axes[0][d];
        if let Some(c0) = ck0.as_const() {
            if c0 < 0 || (sites.len() == 1 && c0 != 0) {
                return None;
            }
            site_offsets[0].push((c0, box0));
            for (si, axes) in site_axes.iter().enumerate().skip(1) {
                let (ref cki, boxi) = axes[d];
                let ci = cki.as_const()?;
                if ci < 0 {
                    return None;
                }
                site_offsets[si].push((ci, boxi));
            }
            axis_specs.push(AxisSpec::Const);
        } else if let Some((v0, coeff0, off0)) = ck0.single_var_affine() {
            if coeff0 <= 0 || off0 < 0 || off0.saturating_add(box0) > coeff0 {
                return None;
            }
            if sites.len() == 1 && (off0 != 0 || coeff0 != box0) {
                return None;
            }
            site_offsets[0].push((off0, box0));
            for (si, axes) in site_axes.iter().enumerate().skip(1) {
                let (ref cki, boxi) = axes[d];
                let (vi, coeffi, offi) = cki.single_var_affine()?;
                if vi != v0 || coeffi != coeff0 || offi < 0 || offi.saturating_add(boxi) > coeff0 {
                    return None;
                }
                site_offsets[si].push((offi, boxi));
            }
            axis_specs.push(AxisSpec::Affine {
                var: v0,
                coeff: coeff0,
            });
        } else {
            return None;
        }
    }

    let mut out = String::new();
    let mut bound_vars: BTreeSet<u32> = BTreeSet::new();
    let mut axis_rem_syms: Vec<Option<String>> = Vec::with_capacity(rank);

    for (d, spec) in axis_specs.iter().enumerate() {
        let cv = &cov_names[d];
        match *spec {
            AxisSpec::Const => {
                axis_rem_syms.push(None);
            }
            AxisSpec::Affine { var, coeff } => {
                if bound_vars.contains(&var) {
                    return None;
                }
                if coeff == 1 {
                    let _ = writeln!(out, "(assert (= v_{var} {cv}))");
                    axis_rem_syms.push(None);
                } else {
                    let rem = format!("rem_tma_{d}");
                    let _ = writeln!(out, "(declare-const {rem} Int)");
                    let _ = writeln!(
                        out,
                        "(assert (and (<= 0 {rem}) (< {rem} {})))",
                        fmt_int(coeff)
                    );
                    let _ = writeln!(
                        out,
                        "(assert (= (+ (* {} v_{var}) {rem}) {cv}))",
                        fmt_int(coeff)
                    );
                    axis_rem_syms.push(Some(rem));
                }
                bound_vars.insert(var);
            }
        }
    }

    if sites.len() == 1 {
        bind_const_eq_coord_guards(&sites[0].1.guards, &mut out, &mut bound_vars, vars);
    } else {
        let site_pins: Vec<BTreeMap<u32, i64>> = sites
            .iter()
            .map(|&(_, s)| extract_const_coord_pins(&s.guards, &bound_vars, vars))
            .collect();
        let mut all_pin_vars: BTreeSet<u32> = BTreeSet::new();
        for pm in &site_pins {
            all_pin_vars.extend(pm.keys().copied());
        }
        // Build per-site remainder range predicate `in_site_i`.
        let site_preds: Vec<String> = (0..sites.len())
            .map(|si| {
                let mut conj = Vec::new();
                for (d, spec) in axis_specs.iter().enumerate() {
                    let (off, box_w) = site_offsets[si][d];
                    let end = off.saturating_add(box_w);
                    match (*spec, &axis_rem_syms[d]) {
                        (AxisSpec::Const, _) => {
                            let cv = &cov_names[d];
                            conj.push(format!("(<= {} {cv})", fmt_int(off)));
                            conj.push(format!("(< {cv} {})", fmt_int(end)));
                        }
                        (AxisSpec::Affine { coeff, .. }, Some(rem)) => {
                            if off > 0 || end < coeff {
                                conj.push(format!("(<= {} {rem})", fmt_int(off)));
                                conj.push(format!("(< {rem} {})", fmt_int(end)));
                            }
                        }
                        (AxisSpec::Affine { .. }, None) => {}
                    }
                }
                if conj.is_empty() {
                    "true".to_string()
                } else if conj.len() == 1 {
                    conj.remove(0)
                } else {
                    format!("(and {})", conj.join(" "))
                }
            })
            .collect();

        for v in all_pin_vars {
            let default_val = site_pins
                .iter()
                .find_map(|pm| pm.get(&v).copied())
                .unwrap_or(0);
            let all_same = site_pins
                .iter()
                .all(|pm| pm.get(&v).copied().unwrap_or(default_val) == default_val);
            if all_same {
                let _ = writeln!(out, "(assert (= v_{v} {}))", fmt_int(default_val));
            } else {
                let mut expr = fmt_int(default_val);
                for si in (0..sites.len()).rev() {
                    if let Some(&val) = site_pins[si].get(&v) {
                        expr = format!("(ite {} {} {expr})", site_preds[si], fmt_int(val));
                    }
                }
                let _ = writeln!(out, "(assert (= v_{v} {expr}))");
            }
            bound_vars.insert(v);
        }
    }

    emit_lane_and_unused_bindings(&mut out, &bound_vars, vars, launch)?;
    Some(out)
}

/// Invert a single coordinate expression `ck` (covering `[ck, ck + w)`) into `cv` using
/// mixed-radix `QF_LIA` equations over `Var`s.
#[allow(clippy::too_many_arguments)]
fn invert_single_axis_mixed_radix(
    d: usize,
    ck: &IdxExpr,
    w: i64,
    dim_e: &LinearExpr,
    cv: &str,
    out: &mut String,
    bound_vars: &mut BTreeSet<u32>,
    vars: &VarTable,
) -> Option<()> {
    if let Some(c) = ck.as_const() {
        if c == 0 && expr_as_const(dim_e) == Some(1) {
            return Some(());
        }
        if c == 0 && w >= 1 {
            // Constant 0 with width `w` covering `0..dim` (e.g. `dim <= w`).
            return Some(());
        }
        return None;
    }

    // Collect pure `(var_id, coeff)` terms sorted ascending by `coeff`.
    let mut terms: Vec<(u32, i64)> = Vec::with_capacity(ck.terms.len());
    for (atom, &coeff) in &ck.terms {
        let IdxAtom::Var(vid) = atom else {
            return None;
        };
        if coeff <= 0 {
            return None;
        }
        terms.push((*vid, coeff));
    }
    if terms.is_empty() || terms.iter().any(|(v, _)| bound_vars.contains(v)) {
        return None;
    }
    // A shifted or strided inverse is still defined at holes. The site
    // predicate below must refute the uncovered coordinates, including
    // negative indices and nonzero remainders.
    if let [(v, coeff)] = terms.as_slice() {
        let _ = writeln!(
            out,
            "(assert (= v_{v} (div (- {cv} {}) {})))",
            fmt_int(ck.constant),
            fmt_int(*coeff)
        );
        bound_vars.insert(*v);
        return Some(());
    }
    terms.sort_by_key(|&(_, c)| c);
    if ck.constant != 0 || terms[0].1 != w {
        return None;
    }
    for pair in terms.windows(2) {
        if pair[1].1 <= pair[0].1 || pair[1].1 % pair[0].1 != 0 {
            return None;
        }
    }

    let mut sum_parts: Vec<String> = Vec::with_capacity(terms.len() + 1);
    for (i, &(v, coeff)) in terms.iter().enumerate() {
        if coeff == 1 {
            sum_parts.push(format!("v_{v}"));
        } else {
            sum_parts.push(format!("(* {} v_{v})", fmt_int(coeff)));
        }
        if i + 1 < terms.len() {
            let span = terms[i + 1].1 / coeff;
            let _ = writeln!(
                out,
                "(assert (and (<= 0 v_{v}) (< v_{v} {})))",
                fmt_int(span)
            );
        }
        bound_vars.insert(v);
    }
    if w > 1 {
        let rem = format!("rem_ax_{d}");
        let _ = writeln!(out, "(declare-const {rem} Int)");
        let _ = writeln!(out, "(assert (and (<= 0 {rem}) (< {rem} {})))", fmt_int(w));
        sum_parts.push(rem);
    }
    let lhs_smt = if sum_parts.len() == 1 {
        sum_parts.remove(0)
    } else {
        format!("(+ {})", sum_parts.join(" "))
    };
    let _ = writeln!(out, "(assert (= {lhs_smt} {cv}))");
    let _ = vars;
    Some(())
}

/// Checks if two axes `(ck_hi, ck_lo)` are a paired `FloorDiv(v, m)` / `FloorMod(v, m)` decomposition
/// of one launch variable `v` (e.g. `ctaid.z / H` and `ctaid.z % H` in 3D/4D GQA).
fn try_invert_div_mod_pair(
    ck_hi: &IdxExpr,
    ck_lo: &IdxExpr,
    cv_hi: &str,
    cv_lo: &str,
    out: &mut String,
    bound_vars: &mut BTreeSet<u32>,
) -> bool {
    if ck_hi.constant != 0
        || ck_lo.constant != 0
        || ck_hi.terms.len() != 1
        || ck_lo.terms.len() != 1
    {
        return false;
    }
    let (Some((a_hi, &1)), Some((a_lo, &1))) =
        (ck_hi.terms.iter().next(), ck_lo.terms.iter().next())
    else {
        return false;
    };
    if let (IdxAtom::FloorDiv(e1, d1), IdxAtom::FloorMod(e2, d2)) = (a_hi, a_lo)
        && d1 == d2
        && *d1 > 0
        && e1 == e2
        && let Some((v, 1, 0)) = e1.single_var_affine()
        && !bound_vars.contains(&v)
    {
        let _ = writeln!(
            out,
            "(assert (= v_{v} (+ (* {} {cv_hi}) {cv_lo})))",
            fmt_int(*d1)
        );
        bound_vars.insert(v);
        return true;
    }
    false
}

/// Invert the eight active MMA rows and four 64-channel warp slices. For
/// LSE, choose warp zero and the first lane of each row. The ordinary
/// coverage query still checks launch bounds, guards and actual store sites.
fn paged_mma_inverse(cov: &[String], vars: &VarTable, launch: &LaunchBinding) -> Option<String> {
    let (token, head, d) = match cov {
        [token, head, _] => (token, head, "0"),
        [token, head, _, d] => (token, head, d.as_str()),
        _ => return None,
    };
    let mut out = String::new();
    let mut bound = BTreeSet::new();
    for (name, value) in [
        ("ctaid.x", format!("(div {head} 8)")),
        ("ctaid.y", token.clone()),
        ("warpid", format!("(div {d} 64)")),
        ("lane_group", format!("(mod {head} 8)")),
        ("lane_bit1", format!("(mod (div {d} 4) 2)")),
        ("lane_bit0", format!("(mod (div {d} 2) 2)")),
    ] {
        let id = vars.id_of(name)?;
        bound.insert(id);
        let _ = writeln!(out, "(assert (= v_{id} {value}))");
    }
    emit_lane_and_unused_bindings(&mut out, &bound, vars, launch)?;
    Some(out)
}

/// Algebraically constructs quantifier-free `QF_LIA` witness bindings from `cov_0..cov_{rank-1}`
/// to `(ctaid.*, tid.*, warpid, lane_group, lane_bit4..0, cluster_ctarank)`.
fn build_constructive_inverse_nd(
    sites: &[(u32, &GlobalSiteMeta)],
    dims: &[LinearExpr],
    cov_names: &[String],
    vars: &VarTable,
    launch: &LaunchBinding,
) -> Option<String> {
    let rank = dims.len();
    let mut out = String::new();
    let empty_names = BTreeMap::new();
    let empty_ranks = BTreeMap::new();

    // Case 1: Single store site (pointwise / reduce / 1D-2D-ND tiled / vector store / GQA div-mod).
    if sites.len() == 1 {
        let (_, s) = sites[0];
        let s_coords: Vec<LinearExpr> = if s.coords.len() == rank {
            s.coords.iter().map(LinearExpr::duplicate).collect()
        } else if rank == 1 {
            vec![s.col.duplicate()]
        } else {
            vec![s.row.duplicate(), s.col.duplicate()]
        };
        let exp_coords: Vec<IdxExpr> = s_coords
            .iter()
            .map(|c| IdxExpr::from_linear_expanded(c, vars, &empty_names, &empty_ranks))
            .collect();
        let raw_coords: Vec<IdxExpr> = s_coords.iter().map(IdxExpr::from_linear).collect();

        let mut bound_vars: BTreeSet<u32> = BTreeSet::new();
        let mut handled = vec![false; rank];
        if s.broadcast_rank_axis && rank >= 1 {
            handled[0] = true;
        }

        // First detect any `(FloorDiv(v, m), FloorMod(v, m))` pair across outer axes.
        for i in 0..rank {
            if handled[i] {
                continue;
            }
            for j in (i + 1)..rank {
                if handled[j] {
                    continue;
                }
                if try_invert_div_mod_pair(
                    &exp_coords[i],
                    &exp_coords[j],
                    &cov_names[i],
                    &cov_names[j],
                    &mut out,
                    &mut bound_vars,
                ) {
                    handled[i] = true;
                    handled[j] = true;
                    break;
                }
            }
        }

        for d in 0..rank {
            if handled[d] {
                continue;
            }
            let w = if d + 1 == rank {
                i64::from(s.width_elems.max(1))
            } else {
                1
            };
            invert_single_axis_mixed_radix(
                d,
                &raw_coords[d],
                w,
                &dims[d],
                &cov_names[d],
                &mut out,
                &mut bound_vars,
                vars,
            )?;
        }

        bind_const_eq_coord_guards(&s.guards, &mut out, &mut bound_vars, vars);
        emit_lane_and_unused_bindings(&mut out, &bound_vars, vars, launch)?;
        return Some(out);
    }

    // Case 2a: Multi-site MMA row-wise epilogue stores (`cta*Br + warp*wm + lane_group + {0, 8, ...}`
    // under `tid4 == 0`, e.g. FlashAttention `out_lse[seq_q]`).
    if let Some(res) = try_build_mma_row_multi_site_inverse(sites, dims, cov_names, vars, launch) {
        return Some(res);
    }

    // Case 2b: Constant-shifted contiguous multi-site stores sharing outer axes (e.g., RoPE
    // split-half stores `col = tid.x` + `col = tid.x + 32` or unrolled multi-chunk stores).
    if let Some(res) =
        try_build_contiguous_shifted_multi_site_inverse(sites, dims, cov_names, vars, launch)
    {
        return Some(res);
    }

    // Case 2c: Multi-site single-warp or multi-warp MMA `m16n8` tile stores (2D or N-D batched).
    if rank >= 2 {
        return build_mma_multi_site_inverse(sites, dims, cov_names, vars, launch);
    }

    None
}

fn try_build_mma_row_multi_site_inverse(
    sites: &[(u32, &GlobalSiteMeta)],
    dims: &[LinearExpr],
    cov_names: &[String],
    vars: &VarTable,
    launch: &LaunchBinding,
) -> Option<String> {
    let rank = dims.len();
    if sites.len() < 2 || rank == 0 {
        return None;
    }
    let cta_x = vars.id_of("ctaid.x")?;
    let cta_y = vars.id_of("ctaid.y")?;
    let lg = vars.id_of("lane_group")?;
    let lb4 = vars.id_of("lane_bit4")?;
    let lb3 = vars.id_of("lane_bit3")?;
    let lb2 = vars.id_of("lane_bit2")?;
    let lb1 = vars.id_of("lane_bit1")?;
    let lb0 = vars.id_of("lane_bit0")?;
    let wid = vars.id_of("warpid")?;
    let empty_names = BTreeMap::new();
    let empty_ranks = BTreeMap::new();

    if sites.iter().any(|(_, s)| s.width_elems.max(1) != 1) {
        return None;
    }

    let mut cta_r_var: Option<(u32, i64)> = None;
    let mut warp_r_step: Option<i64> = None;
    let mut saw_mma_row_lane = false;
    let mut const_offsets: Vec<i64> = Vec::with_capacity(sites.len());

    let first_outer: Vec<IdxExpr> = {
        let (_, s0) = sites[0];
        let c0: Vec<LinearExpr> = if s0.coords.len() == rank {
            s0.coords.iter().map(LinearExpr::duplicate).collect()
        } else if rank == 1 {
            vec![s0.col.duplicate()]
        } else {
            vec![s0.row.duplicate(), s0.col.duplicate()]
        };
        c0[..rank - 1].iter().map(IdxExpr::from_linear).collect()
    };

    for &(_, s) in sites {
        let s_coords: Vec<LinearExpr> = if s.coords.len() == rank {
            s.coords.iter().map(LinearExpr::duplicate).collect()
        } else if rank == 1 {
            vec![s.col.duplicate()]
        } else {
            vec![s.row.duplicate(), s.col.duplicate()]
        };
        for (d, fo) in first_outer.iter().enumerate() {
            if IdxExpr::from_linear(&s_coords[d]) != *fo {
                return None;
            }
        }
        let r_exp =
            IdxExpr::from_linear_expanded(&s_coords[rank - 1], vars, &empty_names, &empty_ranks);
        let r_norm = r_exp.normalize_atomic(vars);
        let mut site_has_lg = false;
        for (atom, &coeff) in &r_exp.terms {
            match atom {
                IdxAtom::Var(v) if (*v == cta_x || *v == cta_y) && coeff > 0 => {
                    cta_r_var = Some((*v, coeff));
                }
                IdxAtom::Var(v) if *v == wid && coeff >= 16 && coeff % 16 == 0 => {
                    warp_r_step = Some(coeff);
                }
                IdxAtom::Var(v) if *v == lg && coeff == 1 => {
                    site_has_lg = true;
                }
                _ => {}
            }
        }
        if r_norm.terms.get(&IdxAtom::Var(lb4)) == Some(&4)
            && r_norm.terms.get(&IdxAtom::Var(lb3)) == Some(&2)
            && r_norm.terms.get(&IdxAtom::Var(lb2)) == Some(&1)
        {
            site_has_lg = true;
        }
        if !site_has_lg {
            return None;
        }
        saw_mma_row_lane = true;
        const_offsets.push(r_exp.constant);
    }

    if !saw_mma_row_lane || (cta_r_var.is_none() && warp_r_step.is_none()) {
        return None;
    }
    const_offsets.sort_unstable();
    const_offsets.dedup();
    if const_offsets.len() < 2 || const_offsets[0] != 0 || const_offsets[1] != 8 {
        return None;
    }

    let mut out = String::new();
    let mut bound_vars: BTreeSet<u32> = BTreeSet::new();
    for (d, fo) in first_outer.iter().enumerate() {
        invert_single_axis_mixed_radix(
            d,
            fo,
            1,
            &dims[d],
            &cov_names[d],
            &mut out,
            &mut bound_vars,
            vars,
        )?;
    }

    // Pure Euclidean `q`/`r` witness bindings (zero SMT `(div)`/`(mod)` operators).
    let cov = &cov_names[rank - 1];
    let rem1 = if let Some((cv, br)) = cta_r_var {
        let _ = writeln!(out, "(declare-const mma_row_r1 Int)");
        let _ = writeln!(
            out,
            "(assert (= {cov} (+ (* {} v_{cv}) mma_row_r1)))",
            fmt_int(br)
        );
        let _ = writeln!(
            out,
            "(assert (and (>= mma_row_r1 0) (< mma_row_r1 {})))",
            fmt_int(br)
        );
        if !bound_vars.insert(cv) {
            return None;
        }
        "mma_row_r1".to_string()
    } else {
        cov.clone()
    };
    let in_warp = if let Some(wm) = warp_r_step {
        let _ = writeln!(out, "(declare-const mma_row_in_w Int)");
        let _ = writeln!(
            out,
            "(assert (= {rem1} (+ (* {} v_{wid}) mma_row_in_w)))",
            fmt_int(wm)
        );
        let _ = writeln!(
            out,
            "(assert (and (>= mma_row_in_w 0) (< mma_row_in_w {})))",
            fmt_int(wm)
        );
        if !bound_vars.insert(wid) {
            return None;
        }
        "mma_row_in_w".to_string()
    } else {
        rem1
    };
    let _ = writeln!(out, "(declare-const mma_row_q8 Int)");
    let _ = writeln!(out, "(assert (= {in_warp} (+ (* 8 mma_row_q8) v_{lg})))");
    let _ = writeln!(out, "(assert (and (>= v_{lg} 0) (< v_{lg} 8)))");
    let _ = writeln!(
        out,
        "(assert (= v_{lg} (+ (* 4 v_{lb4}) (* 2 v_{lb3}) v_{lb2})))"
    );
    let _ = writeln!(out, "(assert (and (>= v_{lb4} 0) (<= v_{lb4} 1)))");
    let _ = writeln!(out, "(assert (and (>= v_{lb3} 0) (<= v_{lb3} 1)))");
    let _ = writeln!(out, "(assert (and (>= v_{lb2} 0) (<= v_{lb2} 1)))");
    let _ = writeln!(out, "(assert (= v_{lb1} 0))");
    let _ = writeln!(out, "(assert (= v_{lb0} 0))");
    if !bound_vars.insert(lg) {
        return None;
    }
    if !bound_vars.insert(lb1) {
        return None;
    }
    if !bound_vars.insert(lb0) {
        return None;
    }
    emit_lane_and_unused_bindings(&mut out, &bound_vars, vars, launch)?;
    Some(out)
}

fn try_build_contiguous_shifted_multi_site_inverse(
    sites: &[(u32, &GlobalSiteMeta)],
    dims: &[LinearExpr],
    cov_names: &[String],
    vars: &VarTable,
    launch: &LaunchBinding,
) -> Option<String> {
    let rank = dims.len();
    if sites.len() < 2 || rank == 0 {
        return None;
    }
    let empty_names = BTreeMap::new();
    let empty_ranks = BTreeMap::new();
    let site_coords: Vec<Vec<LinearExpr>> = sites
        .iter()
        .map(|(_, s)| {
            if s.coords.len() == rank {
                s.coords.iter().map(LinearExpr::duplicate).collect()
            } else if rank == 1 {
                vec![s.col.duplicate()]
            } else {
                vec![s.row.duplicate(), s.col.duplicate()]
            }
        })
        .collect();
    let w = i64::from(sites[0].1.width_elems.max(1));
    if sites
        .iter()
        .any(|(_, s)| i64::from(s.width_elems.max(1)) != w)
    {
        return None;
    }
    let first_outer: Vec<IdxExpr> = site_coords[0][..rank - 1]
        .iter()
        .map(IdxExpr::from_linear)
        .collect();
    for sc in &site_coords[1..] {
        for d in 0..(rank - 1) {
            if IdxExpr::from_linear(&sc[d]) != first_outer[d] {
                return None;
            }
        }
    }
    let last_coords: Vec<IdxExpr> = site_coords
        .iter()
        .map(|sc| IdxExpr::from_linear(&sc[rank - 1]))
        .collect();
    let mut deltas: Vec<(i64, usize)> = Vec::with_capacity(sites.len());
    for (i, c) in last_coords.iter().enumerate() {
        let d = c.sub(&last_coords[0]).as_const()?;
        deltas.push((d, i));
    }
    deltas.sort_unstable();
    let min_d = deltas[0].0;
    let base_col = last_coords[deltas[0].1].clone();
    let mut norm_deltas: Vec<i64> = deltas.iter().map(|&(d, _)| d - min_d).collect();
    norm_deltas.dedup();
    if norm_deltas.len() < 2 {
        return None;
    }
    let tile_w = norm_deltas[1];
    if tile_w <= 0 {
        return None;
    }
    for (k, &d) in norm_deltas.iter().enumerate() {
        if d != (k as i64).saturating_mul(tile_w) {
            return None;
        }
    }

    let mut out = String::new();
    let mut bound_vars: BTreeSet<u32> = BTreeSet::new();
    let mut handled = vec![false; rank];
    if sites.iter().all(|(_, s)| s.broadcast_rank_axis) && rank >= 1 {
        handled[0] = true;
    }
    let exp_outer: Vec<IdxExpr> = site_coords[0][..rank - 1]
        .iter()
        .map(|c| IdxExpr::from_linear_expanded(c, vars, &empty_names, &empty_ranks))
        .collect();
    for i in 0..(rank - 1) {
        if handled[i] {
            continue;
        }
        for j in (i + 1)..(rank - 1) {
            if handled[j] {
                continue;
            }
            if try_invert_div_mod_pair(
                &exp_outer[i],
                &exp_outer[j],
                &cov_names[i],
                &cov_names[j],
                &mut out,
                &mut bound_vars,
            ) {
                handled[i] = true;
                handled[j] = true;
                break;
            }
        }
    }
    for d in 0..(rank - 1) {
        if handled[d] {
            continue;
        }
        invert_single_axis_mixed_radix(
            d,
            &first_outer[d],
            1,
            &dims[d],
            &cov_names[d],
            &mut out,
            &mut bound_vars,
            vars,
        )?;
    }
    invert_shifted_axis_mixed_radix(
        rank - 1,
        &base_col,
        w,
        tile_w,
        &cov_names[rank - 1],
        &mut out,
        &mut bound_vars,
    )?;
    emit_lane_and_unused_bindings(&mut out, &bound_vars, vars, launch)?;
    Some(out)
}

#[derive(Clone, Copy, Debug)]
enum MixedDigit {
    Var(u32),
    SiteShift,
}

/// Invert a multi-site constant-shifted coordinate axis `base_col + k * tile_w` covering
/// `[base_col + k * tile_w, base_col + k * tile_w + w)` using a unified mixed-radix Euclidean
/// decomposition. Inserting `SiteShift` at stride `tile_w` supports both top-level shifts (e.g.,
/// split-half stores) and interleaved block-strided unrolling (e.g., `ctaid * S_c + rank * S_r +
/// k * tile_w + tid * w`). Leaving the highest-stride digit unconstrained above ensures the
/// binding is a total Euclidean bijection for every `cv >= 0` (never vacuously `unsat`).
fn invert_shifted_axis_mixed_radix(
    d: usize,
    base_col: &IdxExpr,
    w: i64,
    tile_w: i64,
    cv: &str,
    out: &mut String,
    bound_vars: &mut BTreeSet<u32>,
) -> Option<()> {
    if base_col.constant != 0 || tile_w <= 0 || w <= 0 {
        return None;
    }
    let mut digits: Vec<(MixedDigit, i64)> = Vec::with_capacity(base_col.terms.len() + 1);
    for (atom, &coeff) in &base_col.terms {
        let IdxAtom::Var(vid) = atom else {
            return None;
        };
        if coeff <= 0 || coeff == tile_w || bound_vars.contains(vid) {
            return None;
        }
        digits.push((MixedDigit::Var(*vid), coeff));
    }
    digits.push((MixedDigit::SiteShift, tile_w));
    digits.sort_by_key(|&(_, coeff)| coeff);

    if digits[0].1 != w {
        return None;
    }
    for pair in digits.windows(2) {
        if pair[1].1 <= pair[0].1 || pair[1].1 % pair[0].1 != 0 {
            return None;
        }
    }

    let site_k = format!("cov_site_k_{d}");
    let _ = writeln!(out, "(declare-const {site_k} Int)");

    let mut sum_parts: Vec<String> = Vec::with_capacity(digits.len() + 1);
    for (i, &(digit, coeff)) in digits.iter().enumerate() {
        let sym = match digit {
            MixedDigit::Var(vid) => {
                bound_vars.insert(vid);
                format!("v_{vid}")
            }
            MixedDigit::SiteShift => site_k.clone(),
        };
        if coeff == 1 {
            sum_parts.push(sym.clone());
        } else {
            sum_parts.push(format!("(* {} {sym})", fmt_int(coeff)));
        }
        if i + 1 < digits.len() {
            let span = digits[i + 1].1 / coeff;
            let _ = writeln!(
                out,
                "(assert (and (<= 0 {sym}) (< {sym} {})))",
                fmt_int(span)
            );
        }
    }
    if w > 1 {
        let rem = format!("rem_ax_{d}");
        let _ = writeln!(out, "(declare-const {rem} Int)");
        let _ = writeln!(out, "(assert (and (<= 0 {rem}) (< {rem} {})))", fmt_int(w));
        sum_parts.push(rem);
    }
    let lhs_smt = if sum_parts.len() == 1 {
        sum_parts.remove(0)
    } else {
        format!("(+ {})", sum_parts.join(" "))
    };
    let _ = writeln!(out, "(assert (= {lhs_smt} {cv}))");
    Some(())
}

#[derive(Clone, Copy, Debug)]
enum WarpTileLayout {
    Single,
    Rows1D { wm: i64 },
    Cols1D { wn: i64 },
    Grid2D { wm: i64, wn: i64, w_cols: i64 },
}

fn build_mma_multi_site_inverse(
    sites: &[(u32, &GlobalSiteMeta)],
    dims: &[LinearExpr],
    cov_names: &[String],
    vars: &VarTable,
    launch: &LaunchBinding,
) -> Option<String> {
    let rank = dims.len();
    let cta_x = vars.id_of("ctaid.x")?;
    let cta_y = vars.id_of("ctaid.y")?;
    let lg = vars.id_of("lane_group")?;
    let lb1 = vars.id_of("lane_bit1")?;
    let lb0 = vars.id_of("lane_bit0")?;
    let wid = vars.id_of("warpid")?;
    let wg_warp = vars.id_of("wg_warp");

    let empty_names = BTreeMap::new();
    let empty_ranks = BTreeMap::new();

    let mut out = String::new();
    let mut bound_vars: BTreeSet<u32> = BTreeSet::new();

    // Invert any leading batch axes `0..rank-2` directly from site 0.
    let (_, s0) = sites[0];
    for d in 0..(rank - 2) {
        let c_expr = s0.coords.get(d)?;
        let ck = IdxExpr::from_linear(c_expr);
        invert_single_axis_mixed_radix(
            d,
            &ck,
            1,
            &dims[d],
            &cov_names[d],
            &mut out,
            &mut bound_vars,
            vars,
        )?;
    }

    // Extract `(row_idx, col_idx)` for each site using `from_linear_expanded` (preserving `warpid`
    // and `lane_group`/`lane_bit1`/`lane_bit0` via `FloorDiv`/`FloorMod` without erasing `warpid`).
    let mut cta_r_var: Option<(u32, i64)> = None;
    let mut cta_c_var: Option<(u32, i64)> = None;
    let mut warp_r_step: Option<i64> = None;
    let mut warp_c_step: Option<i64> = None;
    let mut warp_2d_cols: Option<i64> = None;
    let mut grouped_warps = false;
    let warp_axis = |inner: &IdxExpr| match inner.single_var_affine() {
        Some((v, 1, 0)) if v == wid || Some(v) == wg_warp => Some(v),
        _ => None,
    };
    let mut tile_warp_var = wid;
    let mut saw_mma_row_lane = false;
    let mut saw_mma_col_lane = false;

    for &(_, s) in sites {
        let (r_lin, c_lin) = if s.coords.len() == rank {
            (&s.coords[rank - 2], &s.coords[rank - 1])
        } else {
            (&s.row, &s.col)
        };
        let r_exp = IdxExpr::from_linear_expanded(r_lin, vars, &empty_names, &empty_ranks);
        let c_exp = IdxExpr::from_linear_expanded(c_lin, vars, &empty_names, &empty_ranks);
        let r_norm = r_exp.normalize_atomic(vars);
        let c_norm = c_exp.normalize_atomic(vars);

        // Inspect row terms for CTA axis (`ctaid.y` or `ctaid.x`), warp tiling, and `lane_group`.
        for (atom, &coeff) in &r_exp.terms {
            match atom {
                IdxAtom::Var(v) if (*v == cta_y || *v == cta_x) && coeff > 0 => {
                    cta_r_var = Some((*v, coeff));
                }
                IdxAtom::Var(v) if *v == wid && coeff > 0 => {
                    warp_r_step = Some(coeff);
                    tile_warp_var = wid;
                }
                IdxAtom::Var(v) if wg_warp == Some(*v) && coeff > 0 => {
                    warp_r_step = Some(coeff);
                    tile_warp_var = *v;
                }
                IdxAtom::FloorDiv(inner, div)
                    if *div > 0 && coeff > 0 && warp_axis(inner).is_some() =>
                {
                    warp_r_step = Some(coeff);
                    warp_2d_cols = Some(*div);
                    grouped_warps |= warp_axis(inner) == wg_warp;
                    tile_warp_var = wid;
                }
                IdxAtom::Var(v) if *v == lg && coeff == 1 => {
                    saw_mma_row_lane = true;
                }
                _ => {}
            }
        }
        // Also recognize `lane_group` when expanded into `4*lb4 + 2*lb3 + lb2` in `r_norm`.
        if let (Some(b4), Some(b3), Some(b2)) = (
            vars.id_of("lane_bit4"),
            vars.id_of("lane_bit3"),
            vars.id_of("lane_bit2"),
        ) && r_norm.terms.get(&IdxAtom::Var(b4)) == Some(&4)
            && r_norm.terms.get(&IdxAtom::Var(b3)) == Some(&2)
            && r_norm.terms.get(&IdxAtom::Var(b2)) == Some(&1)
        {
            saw_mma_row_lane = true;
        }

        // Inspect col terms for CTA axis (`ctaid.x` or `ctaid.y`), warp tiling, and `2*(2*lb1+lb0)`.
        for (atom, &coeff) in &c_exp.terms {
            match atom {
                IdxAtom::Var(v) if (*v == cta_x || *v == cta_y) && coeff > 0 => {
                    cta_c_var = Some((*v, coeff));
                }
                IdxAtom::Var(v) if *v == wid && coeff > 0 => {
                    warp_c_step = Some(coeff);
                    tile_warp_var = wid;
                }
                IdxAtom::Var(v) if wg_warp == Some(*v) && coeff > 0 => {
                    warp_c_step = Some(coeff);
                    tile_warp_var = *v;
                }
                IdxAtom::FloorMod(inner, div)
                    if *div > 0 && coeff > 0 && warp_axis(inner).is_some() =>
                {
                    warp_c_step = Some(coeff);
                    warp_2d_cols = Some(*div);
                    grouped_warps |= warp_axis(inner) == wg_warp;
                    tile_warp_var = wid;
                }
                _ => {}
            }
        }
        if c_norm.terms.get(&IdxAtom::Var(lb1)) == Some(&4)
            && c_norm.terms.get(&IdxAtom::Var(lb0)) == Some(&2)
        {
            saw_mma_col_lane = true;
        }
    }

    if !saw_mma_row_lane || !saw_mma_col_lane {
        return None;
    }

    let n_warps = launch.block_threads().div_ceil(32).max(1) as i64;
    let warp_layout = match (warp_r_step, warp_c_step, warp_2d_cols) {
        (Some(wm), Some(wn), Some(wc)) if wc > 0 && n_warps % wc == 0 => {
            WarpTileLayout::Grid2D { wm, wn, w_cols: wc }
        }
        (Some(wm), None, None) => WarpTileLayout::Rows1D { wm },
        (None, Some(wn), None) => WarpTileLayout::Cols1D { wn },
        (None, None, None) => WarpTileLayout::Single,
        _ => return None,
    };

    let r_cov = &cov_names[rank - 2];
    let c_cov = &cov_names[rank - 1];

    // CTA tile decomposition: `r_cov` -> `(cta_r, r_in_cta)` and `c_cov` -> `(cta_c, c_in_cta)`.
    let _ = writeln!(
        out,
        "(declare-const r_in_cta Int)\n(declare-const c_in_cta Int)"
    );
    if let Some((vr, bm)) = cta_r_var {
        let _ = writeln!(
            out,
            "(assert (and (<= 0 r_in_cta) (< r_in_cta {})))",
            fmt_int(bm)
        );
        let _ = writeln!(
            out,
            "(assert (= (+ (* {} v_{vr}) r_in_cta) {r_cov}))",
            fmt_int(bm)
        );
        if !bound_vars.insert(vr) {
            return None;
        }
    } else {
        let _ = writeln!(out, "(assert (= r_in_cta {r_cov}))");
    }

    if let Some((vc, bn)) = cta_c_var {
        let _ = writeln!(
            out,
            "(assert (and (<= 0 c_in_cta) (< c_in_cta {})))",
            fmt_int(bn)
        );
        let _ = writeln!(
            out,
            "(assert (= (+ (* {} v_{vc}) c_in_cta) {c_cov}))",
            fmt_int(bn)
        );
        if !bound_vars.insert(vc) {
            return None;
        }
    } else {
        let _ = writeln!(out, "(assert (= c_in_cta {c_cov}))");
    }

    // Warp tile decomposition: `(r_in_cta, c_in_cta)` -> `(warpid, r_in_warp, c_in_warp)`.
    let _ = writeln!(
        out,
        "(declare-const r_in_warp Int)\n(declare-const c_in_warp Int)"
    );
    match warp_layout {
        WarpTileLayout::Single => {
            let _ = writeln!(out, "(assert (= v_{tile_warp_var} 0))");
            let _ = writeln!(out, "(assert (= r_in_warp r_in_cta))");
            let _ = writeln!(out, "(assert (= c_in_warp c_in_cta))");
        }
        WarpTileLayout::Rows1D { wm } => {
            let _ = writeln!(
                out,
                "(assert (and (<= 0 r_in_warp) (< r_in_warp {})))",
                fmt_int(wm)
            );
            let _ = writeln!(
                out,
                "(assert (= (+ (* {} v_{tile_warp_var}) r_in_warp) r_in_cta))",
                fmt_int(wm)
            );
            let _ = writeln!(out, "(assert (= c_in_warp c_in_cta))");
        }
        WarpTileLayout::Cols1D { wn } => {
            let _ = writeln!(
                out,
                "(assert (and (<= 0 c_in_warp) (< c_in_warp {})))",
                fmt_int(wn)
            );
            let _ = writeln!(
                out,
                "(assert (= (+ (* {} v_{tile_warp_var}) c_in_warp) c_in_cta))",
                fmt_int(wn)
            );
            let _ = writeln!(out, "(assert (= r_in_warp r_in_cta))");
        }
        WarpTileLayout::Grid2D { wm, wn, w_cols } => {
            let _ = writeln!(
                out,
                "(declare-const wy_cov Int)\n(declare-const wx_cov Int)"
            );
            let _ = writeln!(
                out,
                "(assert (and (<= 0 wx_cov) (< wx_cov {})))",
                fmt_int(w_cols)
            );
            // A producer warpgroup may precede the groups writing the
            // output tile. Use the guard to choose the first writer. The
            // query still checks every guard and the actual coordinates.
            let first_warp = if grouped_warps {
                let group = vars.id_of("warpgroup_id")?;
                let pins = extract_const_coord_pins(&s0.guards, &bound_vars, vars);
                pins.get(&group).copied().unwrap_or(0).checked_mul(4)?
            } else {
                0
            };
            let _ = writeln!(
                out,
                "(assert (= v_{tile_warp_var} (+ {} (* {} wy_cov) wx_cov)))",
                fmt_int(first_warp),
                fmt_int(w_cols)
            );
            let _ = writeln!(
                out,
                "(assert (and (<= 0 r_in_warp) (< r_in_warp {})))",
                fmt_int(wm)
            );
            let _ = writeln!(
                out,
                "(assert (= (+ (* {} wy_cov) r_in_warp) r_in_cta))",
                fmt_int(wm)
            );
            let _ = writeln!(
                out,
                "(assert (and (<= 0 c_in_warp) (< c_in_warp {})))",
                fmt_int(wn)
            );
            let _ = writeln!(
                out,
                "(assert (= (+ (* {} wx_cov) c_in_warp) c_in_cta))",
                fmt_int(wn)
            );
        }
    }
    if !bound_vars.insert(tile_warp_var) {
        return None;
    }

    // MMA lane/register decomposition: `(r_in_warp, c_in_warp)` -> `(lane_group, lane_bit1, lane_bit0, c_pair)`.
    let _ = writeln!(
        out,
        "(declare-const r_oct Int)\n(declare-const c_oct Int)\n(declare-const c_pair Int)"
    );
    let _ = writeln!(out, "(assert (<= 0 r_oct))");
    let _ = writeln!(out, "(assert (<= 0 c_oct))");
    let _ = writeln!(out, "(assert (and (<= 0 c_pair) (<= c_pair 1)))");
    let _ = writeln!(out, "(assert (and (<= 0 v_{lg}) (<= v_{lg} 7)))");
    let _ = writeln!(out, "(assert (and (<= 0 v_{lb1}) (<= v_{lb1} 1)))");
    let _ = writeln!(out, "(assert (and (<= 0 v_{lb0}) (<= v_{lb0} 1)))");
    let _ = writeln!(out, "(assert (= (+ (* 8 r_oct) v_{lg}) r_in_warp))");
    let _ = writeln!(
        out,
        "(assert (= (+ (* 8 c_oct) (* 4 v_{lb1}) (* 2 v_{lb0}) c_pair) c_in_warp))"
    );
    if !bound_vars.insert(lg) {
        return None;
    }
    if !bound_vars.insert(lb1) {
        return None;
    }
    if !bound_vars.insert(lb0) {
        return None;
    }

    bind_const_eq_coord_guards(&s0.guards, &mut out, &mut bound_vars, vars);
    emit_lane_and_unused_bindings(&mut out, &bound_vars, vars, launch)?;
    Some(out)
}

/// Unlike dense tile inverses, a ranked store can be guarded by a data-dependent
/// sentinel and an output loop. Reuse the complete execution-path proof for
/// scatter writes with the physical output coordinate as the logical source.
/// The inverse is a total candidate: reachability, step congruence and address
/// equality all appear *inside* the disjunction, never as preconditions.
pub(super) fn ranked_coverage(
    out: &str,
    stores: &[RecordedStore],
    ctx: &mut SpecLowerCtx<'_>,
    lowered: &LoweredKernel,
    mode: SolverMode,
    timeout_ms: u64,
) -> Result<SmtResult, String> {
    let dims = ctx
        .inferred_shape(out)
        .ok_or("missing output shape")?
        .dims
        .iter()
        .map(|dim| ctx.lower_shape_dim_expr(dim))
        .collect::<Result<Vec<_>, _>>()?;
    let mut vars = lowered.var_table.clone();
    let target: Vec<_> = dims
        .iter()
        .map(|_| IdxExpr::var(vars.fresh("output_coord", VarUniformity::Grid, None, None, None)))
        .collect();
    let mut em = LiaEmitter::new(&vars);
    let mut bounds = Vec::new();
    for (cv, d) in target.iter().zip(dims) {
        bounds.push(IdxGuard::new(cv.clone(), CmpOp::Ge, IdxExpr::zero()));
        bounds.push(IdxGuard::new(cv.clone(), CmpOp::Lt, d));
    }
    let domain = em.fmt_guard_conj(&bounds)?;
    let mut covered = vec!["false".to_string()];
    if super::is_inout_buf(out, ctx.spec) {
        let value = ctx.lower_output(out, &target)?;
        covered.push(unchanged(&value, out, &target, &mut em)?);
    }
    for st in stores {
        if st.width_elems != 1 || st.dst_coords.len() != target.len() {
            return Err("unsupported ranked store width or rank".into());
        }
        let source: Vec<_> = st.dst_coords.iter().map(IdxExpr::from_linear).collect();
        let (bindings, bounds) = inverse(&source, &target, st, lowered)?;
        covered.push(store_match(
            st, &source, &target, &bounds, &bindings, &mut em,
        )?);
    }
    let preamble = em.build_preamble(&[], &integer_load_bounds(&em, ctx.spec));
    let missing = format!("(assert (and {domain} (not (or {}))))\n", covered.join(" "));
    Ok(check_checked_smt2_with_witness(
        &preamble, &missing, &vars, mode, timeout_ms,
    ))
}
