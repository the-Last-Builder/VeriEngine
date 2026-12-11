//! Zero-FFI dual-SMT (`Z3 ∧ CVC5`) subprocess discharge engine for `verikernel-core`
//! certified `ArithObligation`s (`QF_LIA` / `QF_NIA`), constructive inverse output coverage
//! (`QF_LIA`), and ground algebraic recurrences (`QF_UFNRA`).
//!
//! Hardened against solver/encoding failure modes:
//! - Mandatory preamble `(check-sat)` vacuity guard (`unsat` preamble never yields vacuous `Proved`).
//! - Strict `1 + N` status-line alignment with non-zero exit code and `(error ...)` / `timeout` rejection.
//! - Always runs BOTH Z3 and CVC5 in `Dual` mode and surfaces `sat` vs `unsat` splits explicitly as
//!   `SmtResult::Disagreement`.
//! - Per-query millisecond timeouts (`z3 -t:<ms>`, `cvc5 --tlimit-per=<ms>`) and pipe-deadlock-free
//!   concurrent `stdin` streaming.

use crate::ptx::VarTable;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::Write as _;
use std::process::{Command, Stdio};
use verikernel_core::ir::{ArithObligation, CmpOp, LinearCmp, LinearExpr, MmaKind, VarScope};

/// SMT solver backend selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolverMode {
    Z3,
    Cvc5,
    /// Requires BOTH Z3 and CVC5 to return `unsat` before reporting `Proved`.
    Dual,
}

/// Outcome of discharging a single SMT verification condition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SmtResult {
    /// Negated obligation is UNSAT (in `Dual` mode, proved by BOTH Z3 and CVC5).
    Proved,
    /// Negated obligation is SAT; carries concrete counterexample variable assignments.
    Refuted {
        solver: &'static str,
        witness: BTreeMap<String, i64>,
    },
    /// Z3 and CVC5 produced conflicting definitive verdicts (`sat` vs `unsat`).
    Disagreement { z3: String, cvc5: String },
    /// Solver returned `unknown`, timed out, rejected script, or preamble was unsatisfiable.
    Unknown { reason: String },
}

/// Context needed to emit exact `QF_LIA` / `QF_NIA` SMT-LIB2 scripts for `ArithObligation`s.
pub struct ObligationContext<'a> {
    pub var_table: &'a VarTable,
    pub buffer_elem_bytes: &'a BTreeMap<u32, u32>,
    pub region_limits: &'a BTreeMap<u32, u32>,
    pub mode: SolverMode,
    pub timeout_ms: u64,
}

/// Discharges a batch of certified `ArithObligation`s using incremental `(push 1)/(pop 1)`
/// sessions (one solver process per backend per logic partition), with a mandatory preamble
/// satisfiability check preceding every batch.
pub fn discharge_obligations(
    obligations: &[ArithObligation],
    ctx: &ObligationContext<'_>,
) -> Vec<SmtResult> {
    if obligations.is_empty() {
        return Vec::new();
    }

    let mut lia_indices = Vec::new();
    let mut nia_indices = Vec::new();
    for (idx, ob) in obligations.iter().enumerate() {
        if needs_qf_nia(ob, ctx.var_table) {
            nia_indices.push(idx);
        } else {
            lia_indices.push(idx);
        }
    }

    let mut results = vec![
        SmtResult::Unknown {
            reason: "uninitialized".to_string()
        };
        obligations.len()
    ];

    if !lia_indices.is_empty() {
        let lia_obs: Vec<&ArithObligation> = lia_indices.iter().map(|&i| &obligations[i]).collect();
        let lia_res = discharge_batch_incremental(&lia_obs, ctx, "QF_LIA");
        for (pos, r) in lia_indices.into_iter().zip(lia_res) {
            results[pos] = r;
        }
    }

    if !nia_indices.is_empty() {
        let nia_obs: Vec<&ArithObligation> = nia_indices.iter().map(|&i| &obligations[i]).collect();
        let nia_res = discharge_batch_incremental(&nia_obs, ctx, "QF_NIA");
        for (pos, r) in nia_indices.into_iter().zip(nia_res) {
            results[pos] = r;
        }
    }

    results
}

/// Runs a standalone quantifier-free SMT-LIB2 check (single `(check-sat)`) across ALL configured
/// solvers without short-circuiting, returning `Disagreement` if Z3 and CVC5 conflict.
pub fn check_raw_smt2(script_without_model: &str, mode: SolverMode, timeout_ms: u64) -> SmtResult {
    let solvers = active_solvers(mode);
    let mut outcomes: Vec<(&'static str, Result<String, String>)> =
        Vec::with_capacity(solvers.len());
    for &solver in solvers {
        let st = run_solver_statuses(solver, script_without_model, false, timeout_ms, 1)
            .map(|mut v| v.remove(0));
        outcomes.push((solver, st));
    }
    combine_single_outcomes(&outcomes, BTreeMap::new)
}

/// Runs a standalone SMT-LIB2 check that includes a preamble vacuity check (`(check-sat)` before
/// `(push 1)`) and fetches a counterexample witness on `sat`.
pub fn check_checked_smt2_with_witness(
    preamble: &str,
    negated_assertions: &str,
    vars: &VarTable,
    mode: SolverMode,
    timeout_ms: u64,
) -> SmtResult {
    let mut script = String::new();
    script.push_str(preamble);
    script.push_str("(check-sat)\n(push 1)\n");
    script.push_str(negated_assertions);
    script.push_str("(check-sat)\n(pop 1)\n");

    let solvers = active_solvers(mode);
    let mut per_solver: Vec<(&'static str, Result<Vec<String>, String>)> =
        Vec::with_capacity(solvers.len());
    for &solver in solvers {
        let res = run_solver_statuses(solver, &script, true, timeout_ms, 2);
        per_solver.push((solver, res));
    }

    // Check preamble vacuity (`lines[0] == "sat"`).
    for (solver, res) in &per_solver {
        match res {
            Ok(lines) => {
                if lines.first().map(String::as_str) != Some("sat") {
                    return SmtResult::Unknown {
                        reason: format!(
                            "{solver} preamble vacuity check returned {:?} (expected `sat`)",
                            lines.first()
                        ),
                    };
                }
            }
            Err(e) => {
                return SmtResult::Unknown { reason: e.clone() };
            }
        }
    }

    let query_outcomes: Vec<(&'static str, Result<String, String>)> = per_solver
        .iter()
        .map(|(s, r)| {
            let st = match r {
                Ok(lines) => Ok(lines[1].clone()),
                Err(e) => Err(e.clone()),
            };
            (*s, st)
        })
        .collect();

    combine_single_outcomes(&query_outcomes, || {
        let solver = query_outcomes
            .iter()
            .find_map(|(s, r)| (r.as_deref() == Ok("sat")).then_some(*s))
            .unwrap_or("z3");
        let mut model_script = String::new();
        model_script.push_str("(set-option :produce-models true)\n");
        model_script.push_str(preamble);
        model_script.push_str(negated_assertions);
        model_script.push_str("(check-sat)\n(get-model)\n");
        let Ok(stdout) = run_solver_raw(solver, &model_script, false, timeout_ms) else {
            return BTreeMap::new();
        };
        parse_smt_model(&stdout, vars)
    })
}

fn active_solvers(mode: SolverMode) -> &'static [&'static str] {
    match mode {
        SolverMode::Z3 => &["z3"],
        SolverMode::Cvc5 => &["cvc5"],
        SolverMode::Dual => &["z3", "cvc5"],
    }
}

fn combine_single_outcomes(
    outcomes: &[(&'static str, Result<String, String>)],
    fetch_witness: impl FnOnce() -> BTreeMap<String, i64>,
) -> SmtResult {
    let mut z3_st: Option<&str> = None;
    let mut cvc5_st: Option<&str> = None;
    let mut sat_solver: Option<&'static str> = None;
    let mut unsat_count = 0usize;
    let mut err_msg: Option<String> = None;

    for (solver, res) in outcomes {
        match res {
            Ok(s) => {
                if *solver == "z3" {
                    z3_st = Some(s.as_str());
                } else if *solver == "cvc5" {
                    cvc5_st = Some(s.as_str());
                }
                match s.as_str() {
                    "unsat" => unsat_count += 1,
                    "sat" => {
                        if sat_solver.is_none() {
                            sat_solver = Some(*solver);
                        }
                    }
                    other => {
                        if err_msg.is_none() {
                            err_msg = Some(format!("{solver} returned `{other}`"));
                        }
                    }
                }
            }
            Err(e) => {
                if err_msg.is_none() {
                    err_msg = Some(e.clone());
                }
            }
        }
    }

    if let (Some(z), Some(c)) = (z3_st, cvc5_st)
        && ((z == "sat" && c == "unsat") || (z == "unsat" && c == "sat"))
    {
        return SmtResult::Disagreement {
            z3: z.to_string(),
            cvc5: c.to_string(),
        };
    }

    if unsat_count == outcomes.len() {
        SmtResult::Proved
    } else if let Some(solver) = sat_solver
        && err_msg.is_none()
    {
        SmtResult::Refuted {
            solver,
            witness: fetch_witness(),
        }
    } else {
        SmtResult::Unknown {
            reason: err_msg.unwrap_or_else(|| "incomplete solver response".to_string()),
        }
    }
}

fn checked_cols_upper(dim_cols: &LinearExpr, vars: &VarTable) -> Option<i64> {
    if dim_cols.terms.is_empty() {
        return Some(dim_cols.constant);
    }
    if dim_cols.terms.len() == 1 && dim_cols.terms[0].coeff > 0 {
        let max_c = vars.get(dim_cols.terms[0].var_id)?.max_val?;
        let prod = dim_cols.terms[0].coeff.checked_mul(max_c)?;
        return dim_cols.constant.checked_add(prod);
    }
    None
}

fn needs_qf_nia(ob: &ArithObligation, vars: &VarTable) -> bool {
    if let ArithObligation::U32OffsetNoOverflow { row, dim_cols, .. } = ob {
        let row_const = row.terms.is_empty();
        let cols_const = dim_cols.terms.is_empty();
        if !row_const && !cols_const {
            return checked_cols_upper(dim_cols, vars).is_none();
        }
    }
    false
}

fn discharge_batch_incremental(
    obs: &[&ArithObligation],
    ctx: &ObligationContext<'_>,
    logic: &str,
) -> Vec<SmtResult> {
    let header = emit_var_preamble(ctx.var_table, logic, false);
    let mut batch_script = header;
    // Mandatory preamble vacuity check (`lines[0]` MUST be `sat`).
    batch_script.push_str("(check-sat)\n");
    for ob in obs {
        batch_script.push_str("(push 1)\n");
        emit_obligation_assertions(&mut batch_script, ob, ctx);
        batch_script.push_str("(check-sat)\n(pop 1)\n");
    }

    let expected_lines = 1 + obs.len();
    let solvers = active_solvers(ctx.mode);
    let mut per_solver: Vec<(&'static str, Result<Vec<String>, String>)> =
        Vec::with_capacity(solvers.len());
    for &solver in solvers {
        let res = run_solver_statuses(solver, &batch_script, true, ctx.timeout_ms, expected_lines);
        per_solver.push((solver, res));
    }

    // Fail closed across the entire batch if the preamble is unsatisfiable or unknown on any solver.
    for (solver, res) in &per_solver {
        if let Ok(lines) = res
            && lines.first().map(String::as_str) != Some("sat")
        {
            let reason = format!(
                "{solver} preamble vacuity check returned {:?} (unsatisfiable bounds/axioms cannot prove obligations)",
                lines.first()
            );
            return vec![SmtResult::Unknown { reason }; obs.len()];
        }
    }

    let mut out = Vec::with_capacity(obs.len());
    for (i, ob) in obs.iter().enumerate() {
        let query_outcomes: Vec<(&'static str, Result<String, String>)> = per_solver
            .iter()
            .map(|(s, r)| {
                let st = match r {
                    Ok(lines) => Ok(lines[i + 1].clone()),
                    Err(e) => Err(e.clone()),
                };
                (*s, st)
            })
            .collect();

        let res = combine_single_outcomes(&query_outcomes, || {
            let solver = query_outcomes
                .iter()
                .find_map(|(s, r)| (r.as_deref() == Ok("sat")).then_some(*s))
                .unwrap_or("z3");
            fetch_counterexample_model(solver, ob, ctx, logic)
        });
        out.push(res);
    }
    out
}

fn fetch_counterexample_model(
    solver: &'static str,
    ob: &ArithObligation,
    ctx: &ObligationContext<'_>,
    logic: &str,
) -> BTreeMap<String, i64> {
    let mut script = emit_var_preamble(ctx.var_table, logic, true);
    emit_obligation_assertions(&mut script, ob, ctx);
    script.push_str("(check-sat)\n(get-model)\n");

    let Ok(stdout) = run_solver_raw(solver, &script, false, ctx.timeout_ms) else {
        return BTreeMap::new();
    };
    parse_smt_model(&stdout, ctx.var_table)
}

/// Emits `(set-logic ...)`, variable declarations, domain bounds, divisibility, linear defs,
/// and extra equalities (such as 2D/3D `flat_tid == 32*warpid + laneid`).
pub fn emit_var_preamble(vars: &VarTable, logic: &str, produce_models: bool) -> String {
    let mut out = String::new();
    if produce_models {
        out.push_str("(set-option :produce-models true)\n");
    }
    let _ = writeln!(out, "(set-logic {logic})");

    for v in vars.all() {
        let _ = writeln!(out, "(declare-const v_{} Int)", v.id);
        if v.scope == VarScope::ThreadLocal {
            let _ = writeln!(out, "(declare-const v_{}_t2 Int)", v.id);
        }
    }

    for v in vars.all() {
        emit_var_axioms(&mut out, v.id, "", v);
        if v.scope == VarScope::ThreadLocal {
            emit_var_axioms(&mut out, v.id, "_t2", v);
        }
    }

    for (lhs, rhs) in vars.equalities() {
        let _ = writeln!(
            out,
            "(assert (= {} {}))",
            fmt_linear_expr(lhs, ""),
            fmt_linear_expr(rhs, "")
        );
        let has_tl = lhs.terms.iter().any(|t| t.scope == VarScope::ThreadLocal)
            || rhs.terms.iter().any(|t| t.scope == VarScope::ThreadLocal);
        if has_tl {
            let _ = writeln!(
                out,
                "(assert (= {} {}))",
                fmt_linear_expr(lhs, "_t2"),
                fmt_linear_expr(rhs, "_t2")
            );
        }
    }

    for cmp in vars.extra_cmps() {
        let _ = writeln!(out, "(assert {})", fmt_linear_cmp(cmp, ""));
        let has_tl = cmp
            .lhs
            .terms
            .iter()
            .any(|t| t.scope == VarScope::ThreadLocal)
            || cmp
                .rhs
                .terms
                .iter()
                .any(|t| t.scope == VarScope::ThreadLocal);
        if has_tl {
            let _ = writeln!(out, "(assert {})", fmt_linear_cmp(cmp, "_t2"));
        }
    }
    out
}

fn emit_var_axioms(out: &mut String, id: u32, suffix: &str, info: &crate::ptx::VarInfo) {
    let sym = format!("v_{id}{suffix}");
    if let Some(mn) = info.min_val {
        let _ = writeln!(out, "(assert (>= {sym} {}))", fmt_int(mn));
    }
    if let Some(mx) = info.max_val {
        let _ = writeln!(out, "(assert (<= {sym} {}))", fmt_int(mx));
    }
    if let Some(m) = info.multiple_of
        && m > 1
    {
        let q = format!("q_mult_{id}{suffix}");
        let _ = writeln!(out, "(declare-const {q} Int)");
        let _ = writeln!(out, "(assert (= {sym} (* {} {q})))", fmt_int(m));
    }
    if let Some(def) = &info.linear_def {
        let rhs = fmt_linear_expr(def, suffix);
        let _ = writeln!(out, "(assert (= {sym} {rhs}))");
    }
}

fn emit_obligation_assertions(out: &mut String, ob: &ArithObligation, ctx: &ObligationContext<'_>) {
    match ob {
        ArithObligation::GlobalInBounds2D {
            row,
            col,
            width_elems,
            dim_rows,
            dim_cols,
            guards,
            ..
        } => {
            for g in guards {
                let _ = writeln!(out, "(assert {})", fmt_linear_cmp(g, ""));
            }
            let r = fmt_linear_expr(row, "");
            let c = fmt_linear_expr(col, "");
            let dr = fmt_linear_expr(dim_rows, "");
            let dc = fmt_linear_expr(dim_cols, "");
            let w = i64::from(*width_elems);
            let _ = writeln!(
                out,
                "(assert (or (< {r} 0) (>= {r} {dr}) (< {c} 0) (> (+ {c} {w}) {dc})))"
            );
        }
        ArithObligation::U32OffsetNoOverflow {
            buf_id,
            row,
            col,
            width_elems,
            dim_cols,
            guards,
            ..
        } => {
            for g in guards {
                let _ = writeln!(out, "(assert {})", fmt_linear_cmp(g, ""));
            }
            let elem_b = i64::from(
                ctx.buffer_elem_bytes
                    .get(buf_id)
                    .copied()
                    .unwrap_or(1)
                    .max(1),
            );
            let r = fmt_linear_expr(row, "");
            let c = fmt_linear_expr(col, "");
            let w = i64::from(*width_elems);

            // Sound QF_LIA linear over-approximation ONLY when `r >= 0` (the `(< r 0)` disjunct
            // below refutes any negative `r` directly!). Exact `QF_NIA` fallback when unbounded.
            let row_term = if dim_cols.terms.is_empty() {
                format!("(* {} {r})", fmt_int(dim_cols.constant))
            } else if row.terms.is_empty() {
                format!(
                    "(* {} {})",
                    fmt_int(row.constant),
                    fmt_linear_expr(dim_cols, "")
                )
            } else if let Some(upper) = checked_cols_upper(dim_cols, ctx.var_table) {
                format!("(* {} {r})", fmt_int(upper))
            } else {
                format!("(* {r} {})", fmt_linear_expr(dim_cols, ""))
            };
            // Exact byte range check: start byte >= 0 and end byte <= 2^32 (4_294_967_296).
            let _ = writeln!(
                out,
                "(assert (or (< {r} 0) (< {c} 0) (< (+ {row_term} {c}) 0) (> (* (+ {row_term} {c} {w}) {elem_b}) 4294967296)))"
            );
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
        ArithObligation::SharedWriteDisjoint {
            byte_offset,
            width_bytes,
            guards,
            other_byte_offset,
            other_width_bytes,
            other_guards,
            is_cluster,
            require_distinct_threads,
            ..
        } => {
            // For cross-CTA cluster writes, clone `cluster_ctarank` locally inside this push scope
            // while preserving `cluster_ctarank` as `CtaUniform` everywhere else.
            let cluster_rank_id = if *is_cluster {
                ctx.var_table.id_of("cluster_ctarank")
            } else {
                None
            };
            if let Some(rank_id) = cluster_rank_id
                && let Some(info) = ctx.var_table.get(rank_id)
            {
                let _ = writeln!(out, "(declare-const v_{rank_id}_t2 Int)");
                if let Some(mn) = info.min_val {
                    let _ = writeln!(out, "(assert (>= v_{rank_id}_t2 {}))", fmt_int(mn));
                }
                if let Some(mx) = info.max_val {
                    let _ = writeln!(out, "(assert (<= v_{rank_id}_t2 {}))", fmt_int(mx));
                }
            }

            for g in guards {
                let _ = writeln!(out, "(assert {})", fmt_linear_cmp(g, ""));
            }
            for g in other_guards {
                let _ = writeln!(
                    out,
                    "(assert {})",
                    fmt_linear_cmp_with_extra(g, "_t2", cluster_rank_id)
                );
            }
            if *require_distinct_threads {
                emit_distinct_threads_assertion(out, ctx.var_table, cluster_rank_id);
            }
            let o1 = fmt_linear_expr(byte_offset, "");
            let o2 = fmt_linear_expr_with_extra(other_byte_offset, "_t2", cluster_rank_id);
            let w1 = i64::from(*width_bytes);
            let w2 = i64::from(*other_width_bytes);
            let _ = writeln!(
                out,
                "(assert (and (< {o1} (+ {o2} {w2})) (< {o2} (+ {o1} {w1}))))"
            );
        }
        ArithObligation::ElectOneUnique { guard, guards, .. } => {
            for g in guards {
                let _ = writeln!(out, "(assert {})", fmt_linear_cmp(g, ""));
                let _ = writeln!(out, "(assert {})", fmt_linear_cmp(g, "_t2"));
            }
            let _ = writeln!(out, "(assert {})", fmt_linear_cmp(guard, ""));
            let _ = writeln!(out, "(assert {})", fmt_linear_cmp(guard, "_t2"));
            emit_distinct_threads_assertion(out, ctx.var_table, None);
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
    extra_distinct_var: Option<u32>,
) {
    let mut clauses = Vec::new();
    for name in ["tid.x", "tid.y", "tid.z"] {
        if let Some(id) = vars.id_of(name) {
            clauses.push(format!("(not (= v_{id} v_{id}_t2))"));
        }
    }
    if let Some(rank_id) = extra_distinct_var {
        clauses.push(format!("(not (= v_{rank_id} v_{rank_id}_t2))"));
    }
    if clauses.is_empty() {
        out.push_str("(assert true)\n");
    } else {
        let _ = writeln!(out, "(assert (or {}))", clauses.join(" "));
    }
}

pub fn fmt_int(v: i64) -> String {
    if v < 0 {
        format!("(- {})", v.unsigned_abs())
    } else {
        v.to_string()
    }
}

pub fn fmt_linear_expr(e: &LinearExpr, thread_suffix: &str) -> String {
    fmt_linear_expr_with_extra(e, thread_suffix, None)
}

fn fmt_linear_expr_with_extra(
    e: &LinearExpr,
    thread_suffix: &str,
    extra_cloned_var: Option<u32>,
) -> String {
    if e.terms.is_empty() {
        return fmt_int(e.constant);
    }
    let mut parts = Vec::with_capacity(e.terms.len() + 1);
    if e.constant != 0 {
        parts.push(fmt_int(e.constant));
    }
    for t in &e.terms {
        let clone_var = t.scope == VarScope::ThreadLocal || extra_cloned_var == Some(t.var_id);
        let sfx = if clone_var { thread_suffix } else { "" };
        let v = format!("v_{}{sfx}", t.var_id);
        if t.coeff == 1 {
            parts.push(v);
        } else if t.coeff == -1 {
            parts.push(format!("(- {v})"));
        } else {
            parts.push(format!("(* {} {v})", fmt_int(t.coeff)));
        }
    }
    if parts.is_empty() {
        "0".to_string()
    } else if parts.len() == 1 {
        parts.remove(0)
    } else {
        format!("(+ {})", parts.join(" "))
    }
}

pub fn fmt_linear_cmp(c: &LinearCmp, thread_suffix: &str) -> String {
    fmt_linear_cmp_with_extra(c, thread_suffix, None)
}

fn fmt_linear_cmp_with_extra(
    c: &LinearCmp,
    thread_suffix: &str,
    extra_cloned_var: Option<u32>,
) -> String {
    let lhs = fmt_linear_expr_with_extra(&c.lhs, thread_suffix, extra_cloned_var);
    let rhs = fmt_linear_expr_with_extra(&c.rhs, thread_suffix, extra_cloned_var);
    match c.op {
        CmpOp::Eq => format!("(= {lhs} {rhs})"),
        CmpOp::Ne => format!("(not (= {lhs} {rhs}))"),
        CmpOp::Lt => format!("(< {lhs} {rhs})"),
        CmpOp::Le => format!("(<= {lhs} {rhs})"),
        CmpOp::Gt => format!("(> {lhs} {rhs})"),
        CmpOp::Ge => format!("(>= {lhs} {rhs})"),
    }
}

fn run_solver_raw(
    solver: &'static str,
    script: &str,
    incremental: bool,
    timeout_ms: u64,
) -> Result<String, String> {
    let mut cmd = Command::new(solver);
    let t_ms = timeout_ms.max(1);
    match solver {
        "z3" => {
            // `-t:<ms>` enforces per-query soft timeout cleanly across incremental batches.
            cmd.arg("-in").arg(format!("-t:{t_ms}"));
        }
        "cvc5" => {
            // `--tlimit-per=<ms>` enforces per-query timeout cleanly across incremental batches.
            cmd.arg("--lang")
                .arg("smt2")
                .arg(format!("--tlimit-per={t_ms}"));
            if incremental {
                cmd.arg("--incremental");
            }
        }
        other => return Err(format!("unknown solver `{other}`")),
    }
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to spawn `{solver}`: {e}"))?;
    let stdin = child.stdin.take();

    // Stream stdin on a scoped thread while draining stdout/stderr concurrently to avoid >64 KiB pipe deadlocks.
    let (write_res, output_res) = std::thread::scope(|s| {
        let writer = s.spawn(move || -> Result<(), String> {
            if let Some(mut pipe) = stdin {
                pipe.write_all(script.as_bytes())
                    .map_err(|e| format!("failed writing SMT-LIB2 to `{solver}`: {e}"))?;
            }
            Ok(())
        });
        let out = child
            .wait_with_output()
            .map_err(|e| format!("failed waiting on `{solver}`: {e}"));
        let wr = writer
            .join()
            .unwrap_or_else(|_| Err(format!("stdin writer thread panicked for `{solver}`")));
        (wr, out)
    });

    let output = output_res?;
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    if !output.status.success() {
        return Err(format!(
            "{solver} exited {}: stderr=`{}` stdout=`{}`",
            output.status,
            stderr.trim(),
            stdout.trim()
        ));
    }
    write_res?;
    Ok(stdout)
}

fn run_solver_statuses(
    solver: &'static str,
    script: &str,
    incremental: bool,
    timeout_ms: u64,
    expected_count: usize,
) -> Result<Vec<String>, String> {
    let stdout = run_solver_raw(solver, script, incremental, timeout_ms)?;
    let mut lines = Vec::new();
    for raw_line in stdout.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if matches!(trimmed, "sat" | "unsat" | "unknown") {
            lines.push(trimmed.to_string());
        } else {
            return Err(format!("{solver} emitted non-status output: `{trimmed}`"));
        }
    }
    if lines.len() != expected_count {
        return Err(format!(
            "{solver} returned {} status line(s), expected {expected_count}",
            lines.len()
        ));
    }
    Ok(lines)
}

#[derive(Debug)]
enum SExpr {
    Atom(String),
    List(Vec<SExpr>),
}

fn parse_sexprs(raw: &str) -> Vec<SExpr> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    for ch in raw.chars() {
        if ch == '(' || ch == ')' {
            if !cur.is_empty() {
                tokens.push(std::mem::take(&mut cur));
            }
            tokens.push(ch.to_string());
        } else if ch.is_ascii_whitespace() {
            if !cur.is_empty() {
                tokens.push(std::mem::take(&mut cur));
            }
        } else {
            cur.push(ch);
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }

    let mut pos = 0usize;
    let mut out = Vec::new();
    while pos < tokens.len() {
        if let Some(expr) = parse_sexpr_one(&tokens, &mut pos) {
            out.push(expr);
        } else {
            break;
        }
    }
    out
}

fn parse_sexpr_one(tokens: &[String], pos: &mut usize) -> Option<SExpr> {
    let tok = tokens.get(*pos)?;
    if tok == "(" {
        *pos += 1;
        let mut items = Vec::new();
        while let Some(next) = tokens.get(*pos) {
            if next == ")" {
                *pos += 1;
                return Some(SExpr::List(items));
            }
            if let Some(child) = parse_sexpr_one(tokens, pos) {
                items.push(child);
            } else {
                break;
            }
        }
        Some(SExpr::List(items))
    } else if tok == ")" {
        *pos += 1;
        None
    } else {
        *pos += 1;
        Some(SExpr::Atom(tok.clone()))
    }
}

fn eval_sexpr_i64(expr: &SExpr) -> Option<i64> {
    match expr {
        SExpr::Atom(s) => s.parse::<i128>().ok().and_then(|v| i64::try_from(v).ok()),
        SExpr::List(items) if items.len() == 2 => {
            if let (SExpr::Atom(op), SExpr::Atom(num)) = (&items[0], &items[1])
                && op == "-"
            {
                let v = num.parse::<i128>().ok()?;
                i64::try_from(-v).ok()
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Parses `(define-fun v_<id>[_t2] () Int <val>)` assignments from SMT-LIB2 `(get-model)` output
/// using an S-expression parser, verifying that `(check-sat)` returned `sat`.
fn parse_smt_model(raw: &str, vars: &VarTable) -> BTreeMap<String, i64> {
    let mut out = BTreeMap::new();
    let exprs = parse_sexprs(raw);
    if !matches!(exprs.first(), Some(SExpr::Atom(s)) if s == "sat") {
        return out;
    }
    let Some(SExpr::List(model_items)) = exprs.get(1) else {
        return out;
    };
    for item in model_items {
        let SExpr::List(def) = item else {
            continue;
        };
        if def.len() == 5
            && matches!(&def[0], SExpr::Atom(k) if k == "define-fun")
            && let SExpr::Atom(sym) = &def[1]
            && matches!(&def[3], SExpr::Atom(ty) if ty == "Int")
            && let Some(val) = eval_sexpr_i64(&def[4])
            && let Some(rest) = sym.strip_prefix("v_")
        {
            let (id_str, is_t2) = match rest.strip_suffix("_t2") {
                Some(prefix) => (prefix, true),
                None => (rest, false),
            };
            if let Ok(id) = id_str.parse::<u32>()
                && let Some(info) = vars.get(id)
            {
                let label = if is_t2 {
                    format!("{}#t2", info.name)
                } else {
                    info.name.clone()
                };
                out.insert(label, val);
            }
        }
    }
    out
}
