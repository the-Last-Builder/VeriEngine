//! Quantifier-free constructive affine inverse output coverage verification (`QF_LIA` in
//! `Z3 ∧ CVC5`) for dense global-store and TMA-store `Out` buffers.

use super::algebra::LinKey;
use crate::ptx::VarTable;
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
use verikernel_core::ir::BufferContract;

#[allow(clippy::too_many_arguments)]
pub(super) fn verify_dense_output_coverage_qf_lia(
    out_name: &str,
    bc: &BufferContract,
    store_sites: &[(u32, &GlobalSiteMeta)],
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
    let dim_rows_smt = fmt_linear_expr(&bc.dim_rows, "");
    let dim_cols_smt = fmt_linear_expr(&bc.dim_cols, "");

    // Build constructive witness bindings mapping arbitrary `(r_cov, c_cov)` to launch vars.
    let Some(binding_stmts) = build_constructive_inverse(store_sites, bc, vars, launch) else {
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

    // Witness MUST satisfy launch bounds AND at least one store site's guards + cover `(r_cov, c_cov)`.
    let mut site_disj = Vec::new();
    for &(_, s) in store_sites {
        let mut conj = Vec::new();
        for g in &s.guards {
            conj.push(fmt_linear_cmp(g, ""));
        }
        let r_s = fmt_linear_expr(&s.row, "");
        let c_s = fmt_linear_expr(&s.col, "");
        let w_s = i64::from(s.width_elems.max(1));
        conj.push(format!("(= {r_s} r_cov)"));
        conj.push(format!("(<= {c_s} c_cov)"));
        conj.push(format!("(< c_cov (+ {c_s} {w_s}))"));
        site_disj.push(format!("(and {})", conj.join(" ")));
    }
    let covered = if site_disj.len() == 1 {
        site_disj.remove(0)
    } else {
        format!("(or {})", site_disj.join(" "))
    };

    let mut fresh_preamble = emit_non_launch_preamble(vars);
    fresh_preamble.push_str("(declare-const r_cov Int)\n(declare-const c_cov Int)\n");
    let launch_bounds = emit_launch_bounds_conj(vars);
    let mut full_neg = String::new();
    let _ = writeln!(
        full_neg,
        "(assert (and (<= 0 r_cov) (< r_cov {dim_rows_smt}) (<= 0 c_cov) (< c_cov {dim_cols_smt})))"
    );
    full_neg.push_str(&binding_stmts);
    let _ = writeln!(full_neg, "(assert (not (and {launch_bounds} {covered})))");

    match check_checked_smt2_with_witness(&fresh_preamble, &full_neg, vars, mode, timeout_ms) {
        SmtResult::Proved => {}
        SmtResult::Refuted { solver, witness } => {
            failures.push(FailureDiagnostic {
                domain: Domain::Functional,
                code: "IncompleteOutputCoverage".to_string(),
                line: first_line,
                message: format!(
                    "dense output `{out_name}` is not fully covered across [0, dim_rows) x [0, dim_cols) (counterexample from {solver})"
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
                    "output coverage check on `{out_name}` disagreed (z3={z3}, cvc5={cvc5})"
                ),
                witness: BTreeMap::new(),
            });
        }
        SmtResult::Unknown { reason } => {
            inconclusives.push(FailureDiagnostic {
                domain: Domain::Functional,
                code: "OutputCoverageInconclusive".to_string(),
                line: first_line,
                message: format!("output coverage check on `{out_name}` inconclusive: {reason}"),
                witness: BTreeMap::new(),
            });
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn verify_dense_tma_output_coverage_qf_lia(
    out_name: &str,
    bc: &BufferContract,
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
    let dim_rows_smt = fmt_linear_expr(&bc.dim_rows, "");
    let dim_cols_smt = fmt_linear_expr(&bc.dim_cols, "");

    let Some(binding_stmts) = build_tma_constructive_inverse(store_sites, vars, launch) else {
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
            conj.push(format!("(= {r_s} r_cov)"));
            conj.push(format!("(<= {c_s} c_cov)"));
            conj.push(format!("(< c_cov (+ {c_s} {w_s}))"));
        } else if s.coords.len() == 1 && s.box_dims.len() == 1 {
            let c_s = fmt_linear_expr(&s.coords[0], "");
            let w_s = i64::from(s.box_dims[0].max(1));
            conj.push("(= 0 r_cov)".to_string());
            conj.push(format!("(<= {c_s} c_cov)"));
            conj.push(format!("(< c_cov (+ {c_s} {w_s}))"));
        } else if s.coords.len() == 2 && s.box_dims.len() == 2 {
            let r_s = fmt_linear_expr(&s.coords[1], "");
            let c_s = fmt_linear_expr(&s.coords[0], "");
            let h_s = i64::from(s.box_dims[1].max(1));
            let w_s = i64::from(s.box_dims[0].max(1));
            conj.push(format!("(<= {r_s} r_cov)"));
            conj.push(format!("(< r_cov (+ {r_s} {h_s}))"));
            conj.push(format!("(<= {c_s} c_cov)"));
            conj.push(format!("(< c_cov (+ {c_s} {w_s}))"));
        } else {
            inconclusives.push(FailureDiagnostic {
                domain: Domain::Functional,
                code: "UninvertibleOutputCoverage".to_string(),
                line: lowered.origins.source_line(site_id),
                message: format!(
                    "dense TMA output `{out_name}` uses unsupported rank-{} tensor coordinates for QF_LIA coverage",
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

    let mut fresh_preamble = emit_non_launch_preamble(vars);
    fresh_preamble.push_str("(declare-const r_cov Int)\n(declare-const c_cov Int)\n");
    let launch_bounds = emit_launch_bounds_conj(vars);
    let mut full_neg = String::new();
    let _ = writeln!(
        full_neg,
        "(assert (and (<= 0 r_cov) (< r_cov {dim_rows_smt}) (<= 0 c_cov) (< c_cov {dim_cols_smt})))"
    );
    full_neg.push_str(&binding_stmts);
    let _ = writeln!(full_neg, "(assert (not (and {launch_bounds} {covered})))");

    match check_checked_smt2_with_witness(&fresh_preamble, &full_neg, vars, mode, timeout_ms) {
        SmtResult::Proved => {}
        SmtResult::Refuted { solver, witness } => {
            failures.push(FailureDiagnostic {
                domain: Domain::Functional,
                code: "IncompleteOutputCoverage".to_string(),
                line: first_line,
                message: format!(
                    "dense TMA output `{out_name}` is not fully covered across [0, dim_rows) x [0, dim_cols) (counterexample from {solver})"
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
                    "TMA output coverage check on `{out_name}` disagreed (z3={z3}, cvc5={cvc5})"
                ),
                witness: BTreeMap::new(),
            });
        }
        SmtResult::Unknown { reason } => {
            inconclusives.push(FailureDiagnostic {
                domain: Domain::Functional,
                code: "OutputCoverageInconclusive".to_string(),
                line: first_line,
                message: format!(
                    "TMA output coverage check on `{out_name}` inconclusive: {reason}"
                ),
                witness: BTreeMap::new(),
            });
        }
    }
}

fn build_tma_constructive_inverse(
    sites: &[(u32, &TmaSiteMeta)],
    vars: &VarTable,
    launch: &LaunchBinding,
) -> Option<String> {
    if sites.len() != 1 {
        return None;
    }
    let (_, s) = sites[0];
    let mut out = String::new();
    let tid_x = vars.id_of("tid.x")?;
    let cta_x = vars.id_of("ctaid.x")?;
    let cta_y = vars.id_of("ctaid.y")?;
    let tid_y = vars.id_of("tid.y")?;
    let tid_z = vars.id_of("tid.z")?;
    let cta_z = vars.id_of("ctaid.z")?;
    let lg = vars.id_of("lane_group")?;
    let lb4 = vars.id_of("lane_bit4");
    let lb3 = vars.id_of("lane_bit3");
    let lb2 = vars.id_of("lane_bit2");
    let lb1 = vars.id_of("lane_bit1")?;
    let lb0 = vars.id_of("lane_bit0")?;
    let wid = vars.id_of("warpid")?;
    let cluster_rank = vars.id_of("cluster_ctarank")?;

    let (rk, h, ck, w) = if let (Some(lr), Some(lc)) = (&s.linear_row, &s.linear_col) {
        (
            LinKey::from_expr(lr),
            1i64,
            LinKey::from_expr(lc),
            i64::from(s.linear_width_elems.max(1)),
        )
    } else if s.coords.len() == 1 && s.box_dims.len() == 1 {
        (
            LinKey::const_val(0),
            1i64,
            LinKey::from_expr(&s.coords[0]),
            i64::from(s.box_dims[0].max(1)),
        )
    } else if s.coords.len() == 2 && s.box_dims.len() == 2 {
        (
            LinKey::from_expr(&s.coords[1]),
            i64::from(s.box_dims[1].max(1)),
            LinKey::from_expr(&s.coords[0]),
            i64::from(s.box_dims[0].max(1)),
        )
    } else {
        return None;
    };

    let mut bound_vars: BTreeSet<u32> = BTreeSet::new();
    if let Some(c) = rk.as_const() {
        if c != 0 {
            return None;
        }
    } else if let Some((v, coeff, c0)) = rk.single_var_affine()
        && coeff == h
        && c0 == 0
    {
        if h == 1 {
            let _ = writeln!(out, "(assert (= v_{v} r_cov))");
        } else {
            let _ = writeln!(out, "(declare-const rem_r_tma Int)");
            let _ = writeln!(
                out,
                "(assert (and (<= 0 rem_r_tma) (< rem_r_tma {})))",
                fmt_int(h)
            );
            let _ = writeln!(
                out,
                "(assert (= (+ (* {} v_{v}) rem_r_tma) r_cov))",
                fmt_int(h)
            );
        }
        bound_vars.insert(v);
    } else {
        return None;
    }

    if let Some(c) = ck.as_const() {
        if c != 0 {
            return None;
        }
    } else if let Some((v, coeff, c0)) = ck.single_var_affine()
        && coeff == w
        && c0 == 0
    {
        if w == 1 {
            let _ = writeln!(out, "(assert (= v_{v} c_cov))");
        } else {
            let _ = writeln!(out, "(declare-const rem_c_tma Int)");
            let _ = writeln!(
                out,
                "(assert (and (<= 0 rem_c_tma) (< rem_c_tma {})))",
                fmt_int(w)
            );
            let _ = writeln!(
                out,
                "(assert (= (+ (* {} v_{v}) rem_c_tma) c_cov))",
                fmt_int(w)
            );
        }
        bound_vars.insert(v);
    } else {
        return None;
    }

    for v in [cta_x, cta_y, cta_z, tid_x, tid_y, tid_z] {
        if !bound_vars.contains(&v) {
            let _ = writeln!(out, "(assert (= v_{v} 0))");
        }
    }
    if !bound_vars.contains(&cluster_rank) {
        if bound_vars.contains(&cta_x) && launch.cluster_ctas > 1 {
            let _ = writeln!(
                out,
                "(assert (and (<= 0 v_{cluster_rank}) (< v_{cluster_rank} {})))",
                launch.cluster_ctas
            );
        } else {
            let _ = writeln!(out, "(assert (= v_{cluster_rank} 0))");
        }
    }
    let _ = writeln!(out, "(assert (and (<= 0 v_{lg}) (<= v_{lg} 7)))");
    for b in [lb4, lb3, lb2].into_iter().flatten() {
        let _ = writeln!(out, "(assert (and (<= 0 v_{b}) (<= v_{b} 1)))");
    }
    let _ = writeln!(out, "(assert (and (<= 0 v_{lb1}) (<= v_{lb1} 1)))");
    let _ = writeln!(out, "(assert (and (<= 0 v_{lb0}) (<= v_{lb0} 1)))");
    let _ = writeln!(
        out,
        "(assert (and (<= 0 v_{wid}) (< v_{wid} {})))",
        launch.block_threads().div_ceil(32).max(1)
    );
    Some(out)
}

/// Algebraically constructs quantifier-free `QF_LIA` witness bindings from `(r_cov, c_cov)`
/// to `(ctaid.*, tid.*, lane_group, lane_bit1, lane_bit0, warpid)`.
fn build_constructive_inverse(
    sites: &[(u32, &GlobalSiteMeta)],
    bc: &BufferContract,
    vars: &VarTable,
    launch: &LaunchBinding,
) -> Option<String> {
    let mut out = String::new();
    let tid_x = vars.id_of("tid.x")?;
    let cta_x = vars.id_of("ctaid.x")?;
    let cta_y = vars.id_of("ctaid.y")?;
    let tid_y = vars.id_of("tid.y")?;
    let tid_z = vars.id_of("tid.z")?;
    let cta_z = vars.id_of("ctaid.z")?;
    let lg = vars.id_of("lane_group")?;
    let lb4 = vars.id_of("lane_bit4");
    let lb3 = vars.id_of("lane_bit3");
    let lb2 = vars.id_of("lane_bit2");
    let lb1 = vars.id_of("lane_bit1")?;
    let lb0 = vars.id_of("lane_bit0")?;
    let wid = vars.id_of("warpid")?;
    let cluster_rank = vars.id_of("cluster_ctarank")?;

    // Case 1: Single store site (pointwise / reduce / 1D-tiled / vector store / strided store).
    if sites.len() == 1 {
        let (_, s) = sites[0];
        let rk = LinKey::from_expr(&s.row);
        let ck = LinKey::from_expr(&s.col);
        let w = i64::from(s.width_elems.max(1));

        let mut bound_vars: BTreeSet<u32> = BTreeSet::new();

        // Invert row expression -> `r_cov`.
        if let Some(c) = rk.as_const() {
            if c != 0 {
                return None;
            }
        } else if let Some((v, coeff, c0)) = rk.single_var_affine()
            && coeff > 0
        {
            let _ = writeln!(
                out,
                "(assert (= (+ (* {} v_{v}) {}) r_cov))",
                fmt_int(coeff),
                fmt_int(c0)
            );
            bound_vars.insert(v);
        } else if rk.terms.len() == 2 {
            // `BM * v_hi + 1 * v_lo` (e.g. `ctaid.y * BM + tid.y`).
            let mut sorted = rk.terms.clone();
            sorted.sort_by_key(|&(_, c)| c);
            let (v_lo, c_lo) = sorted[0];
            let (v_hi, c_hi) = sorted[1];
            if c_lo == 1 && c_hi > 1 && rk.constant == 0 {
                let _ = writeln!(
                    out,
                    "(assert (= (+ (* {} v_{v_hi}) v_{v_lo}) r_cov))",
                    fmt_int(c_hi)
                );
                let _ = writeln!(
                    out,
                    "(assert (and (<= 0 v_{v_lo}) (< v_{v_lo} {})))",
                    fmt_int(c_hi)
                );
                bound_vars.insert(v_hi);
                bound_vars.insert(v_lo);
            } else {
                return None;
            }
        } else {
            return None;
        }

        // Invert col expression -> `c_cov` (with vector width `w`).
        if let Some(c) = ck.as_const() {
            if c == 0 && expr_as_const(&bc.dim_cols) == Some(1) {
                // Scalar-per-row output (`[rows, 1]`): bind witness `tid.x = 0`.
                if !bound_vars.contains(&tid_x) {
                    let _ = writeln!(out, "(assert (= v_{tid_x} 0))");
                    bound_vars.insert(tid_x);
                }
            } else if c != 0 {
                return None;
            }
        } else if let Some((v, coeff, c0)) = ck.single_var_affine()
            && coeff > 0
            && coeff == w
            && c0 == 0
        {
            if w == 1 {
                let _ = writeln!(out, "(assert (= v_{v} c_cov))");
            } else {
                let _ = writeln!(out, "(declare-const rem_c Int)");
                let _ = writeln!(out, "(assert (and (<= 0 rem_c) (< rem_c {})))", fmt_int(w));
                let _ = writeln!(out, "(assert (= (+ (* {} v_{v}) rem_c) c_cov))", fmt_int(w));
            }
            bound_vars.insert(v);
        } else if ck.terms.len() == 2 && ck.constant == 0 {
            let mut sorted = ck.terms.clone();
            sorted.sort_by_key(|&(_, c)| c);
            let (v_lo, c_lo) = sorted[0];
            let (v_hi, c_hi) = sorted[1];
            if c_lo == w && c_hi > w && c_hi % w == 0 {
                let _ = writeln!(out, "(declare-const rem_c Int)");
                let _ = writeln!(out, "(assert (and (<= 0 rem_c) (< rem_c {})))", fmt_int(w));
                let _ = writeln!(
                    out,
                    "(assert (= (+ (* {} v_{v_hi}) (* {} v_{v_lo}) rem_c) c_cov))",
                    fmt_int(c_hi),
                    fmt_int(w)
                );
                let inner_span = c_hi / w;
                let _ = writeln!(
                    out,
                    "(assert (and (<= 0 v_{v_lo}) (< v_{v_lo} {})))",
                    fmt_int(inner_span)
                );
                bound_vars.insert(v_hi);
                bound_vars.insert(v_lo);
            } else {
                return None;
            }
        } else {
            return None;
        }

        // Bind any unused CTA/thread/cluster axis to `0` so the witness is fully deterministic.
        // When `cta_x` is bound in a multi-CTA cluster, `ctaid.x == cluster_ctas * cluster_id.x + cluster_ctarank`
        // determines `(cluster_id.x, cluster_ctarank)` uniquely, so do not pin `cluster_ctarank = 0`.
        for v in [cta_x, cta_y, cta_z, tid_x, tid_y, tid_z] {
            if !bound_vars.contains(&v) {
                let _ = writeln!(out, "(assert (= v_{v} 0))");
            }
        }
        if !bound_vars.contains(&cluster_rank) {
            if bound_vars.contains(&cta_x) && launch.cluster_ctas > 1 {
                let _ = writeln!(
                    out,
                    "(assert (and (<= 0 v_{cluster_rank}) (< v_{cluster_rank} {})))",
                    launch.cluster_ctas
                );
            } else {
                let _ = writeln!(out, "(assert (= v_{cluster_rank} 0))");
            }
        }
        // Constrain lane bit-decomposition (`lane_group`, `lane_bit4..0`, `warpid`) cleanly.
        let _ = writeln!(out, "(assert (and (<= 0 v_{lg}) (<= v_{lg} 7)))");
        for b in [lb4, lb3, lb2].into_iter().flatten() {
            let _ = writeln!(out, "(assert (and (<= 0 v_{b}) (<= v_{b} 1)))");
        }
        let _ = writeln!(out, "(assert (and (<= 0 v_{lb1}) (<= v_{lb1} 1)))");
        let _ = writeln!(out, "(assert (and (<= 0 v_{lb0}) (<= v_{lb0} 1)))");
        let _ = writeln!(
            out,
            "(assert (and (<= 0 v_{wid}) (< v_{wid} {})))",
            launch.block_threads().div_ceil(32).max(1)
        );
        return Some(out);
    }

    // Case 2: Multi-site MMA `m16n8k16` 4-register tile stores (covering `16 x 8` per warp).
    if sites.len() == 4 {
        // Bind `lane_group = r_cov mod 8`, `(2*lane_bit1 + lane_bit0) = (c_cov / 2) mod 4`,
        // `cta_y = r_cov / 16` (if used), `cta_x = c_cov / 8` (if used), `warpid = 0`.
        let uses_cta_y = sites
            .iter()
            .any(|&(_, s)| s.row.terms.iter().any(|t| t.var_id == cta_y));
        let uses_cta_x = sites
            .iter()
            .any(|&(_, s)| s.col.terms.iter().any(|t| t.var_id == cta_x));
        let _ = writeln!(
            out,
            "(declare-const r_half Int)\n(declare-const c_pair Int)"
        );
        let _ = writeln!(out, "(assert (and (<= 0 r_half) (<= r_half 1)))");
        let _ = writeln!(out, "(assert (and (<= 0 c_pair) (<= c_pair 1)))");
        let _ = writeln!(out, "(assert (and (<= 0 v_{lg}) (<= v_{lg} 7)))");
        for b in [lb4, lb3, lb2].into_iter().flatten() {
            let _ = writeln!(out, "(assert (and (<= 0 v_{b}) (<= v_{b} 1)))");
        }
        let _ = writeln!(out, "(assert (and (<= 0 v_{lb1}) (<= v_{lb1} 1)))");
        let _ = writeln!(out, "(assert (and (<= 0 v_{lb0}) (<= v_{lb0} 1)))");
        let _ = writeln!(out, "(assert (= v_{wid} 0))");
        let _ = writeln!(out, "(assert (= v_{cta_z} 0))");
        let _ = writeln!(out, "(assert (= v_{tid_y} 0))");
        let _ = writeln!(out, "(assert (= v_{tid_z} 0))");
        if uses_cta_x && launch.cluster_ctas > 1 {
            let _ = writeln!(
                out,
                "(assert (and (<= 0 v_{cluster_rank}) (< v_{cluster_rank} {})))",
                launch.cluster_ctas
            );
        } else {
            let _ = writeln!(out, "(assert (= v_{cluster_rank} 0))");
        }
        if uses_cta_y {
            let _ = writeln!(
                out,
                "(assert (= (+ (* 16 v_{cta_y}) (* 8 r_half) v_{lg}) r_cov))"
            );
        } else {
            let _ = writeln!(out, "(assert (= v_{cta_y} 0))");
            let _ = writeln!(out, "(assert (= (+ (* 8 r_half) v_{lg}) r_cov))");
        }
        if uses_cta_x {
            let _ = writeln!(
                out,
                "(assert (= (+ (* 8 v_{cta_x}) (* 4 v_{lb1}) (* 2 v_{lb0}) c_pair) c_cov))"
            );
        } else {
            let _ = writeln!(out, "(assert (= v_{cta_x} 0))");
            let _ = writeln!(
                out,
                "(assert (= (+ (* 4 v_{lb1}) (* 2 v_{lb0}) c_pair) c_cov))"
            );
        }
        return Some(out);
    }

    None
}
