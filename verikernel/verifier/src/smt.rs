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

use crate::ptx::{VarTable, VarUniformity};
use crate::spec::BufferElemInvariant;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::io::Write as _;
use std::process::{Command, Stdio};
use verikernel_core::ir::{
    ArithObligation, CmpOp, LinearCmp, LinearExpr, LoopBound, MmaKind, SharedWriteSpec,
    SwizzleKind, VarScope,
};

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
    let mut exact_lia_indices = Vec::new();
    for (idx, ob) in obligations.iter().enumerate() {
        if let ArithObligation::SharedReadInitialized { writers, .. } = ob
            && !writers.is_empty()
            && !all_writers_local_cta(writers)
        {
            exact_lia_indices.push(idx);
        } else if needs_qf_nia(ob, ctx.var_table) {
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
            // Confirm any non-Proved Stage-1 SharedReadInitialized (with writers) using exact
            // quantified Presburger LIA to eliminate same-thread witness false positives cleanly.
            if matches!(obligations[pos], ArithObligation::SharedReadInitialized { ref writers, .. } if !writers.is_empty())
                && !matches!(r, SmtResult::Proved)
            {
                exact_lia_indices.push(pos);
            } else {
                results[pos] = r;
            }
        }
    }

    if !nia_indices.is_empty() {
        let nia_obs: Vec<&ArithObligation> = nia_indices.iter().map(|&i| &obligations[i]).collect();
        let nia_res = discharge_batch_incremental(&nia_obs, ctx, "QF_NIA");
        for (pos, r) in nia_indices.into_iter().zip(nia_res) {
            results[pos] = r;
        }
    }

    if !exact_lia_indices.is_empty() {
        let lia_preamble = emit_var_preamble(ctx.var_table, "LIA", false);
        if let Err(reason) = check_preamble_satisfiable(&lia_preamble, ctx.mode, ctx.timeout_ms) {
            for pos in exact_lia_indices {
                results[pos] = SmtResult::Unknown {
                    reason: reason.clone(),
                };
            }
        } else {
            for pos in exact_lia_indices {
                results[pos] =
                    discharge_shared_read_init_exact_lia(&obligations[pos], &lia_preamble, ctx);
            }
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
        let solver = first_sat_solver(&query_outcomes);
        fetch_standalone_model(solver, preamble, negated_assertions, vars, timeout_ms)
    })
}

fn first_sat_solver(outcomes: &[(&'static str, Result<String, String>)]) -> &'static str {
    outcomes
        .iter()
        .find_map(|(s, r)| (r.as_deref() == Ok("sat")).then_some(*s))
        .unwrap_or("z3")
}

fn fetch_standalone_model(
    solver: &'static str,
    preamble: &str,
    negated_assertions: &str,
    vars: &VarTable,
    timeout_ms: u64,
) -> BTreeMap<String, i64> {
    let mut model_script = String::new();
    model_script.push_str("(set-option :produce-models true)\n");
    model_script.push_str(preamble);
    model_script.push_str(negated_assertions);
    model_script.push_str("(check-sat)\n(get-model)\n");
    let Ok(stdout) = run_solver_raw(solver, &model_script, false, timeout_ms) else {
        return BTreeMap::new();
    };
    parse_smt_model(&stdout, vars)
}

fn check_preamble_satisfiable(
    preamble: &str,
    mode: SolverMode,
    timeout_ms: u64,
) -> Result<(), String> {
    let mut script = String::with_capacity(preamble.len() + 16);
    script.push_str(preamble);
    script.push_str("(check-sat)\n");
    for &solver in active_solvers(mode) {
        match run_solver_statuses(solver, &script, false, timeout_ms, 1) {
            Ok(lines) if lines.first().map(String::as_str) == Some("sat") => {}
            Ok(lines) => {
                return Err(format!(
                    "{solver} preamble vacuity check returned {:?} (expected `sat`)",
                    lines.first()
                ));
            }
            Err(e) => return Err(e),
        }
    }
    Ok(())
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

        // Skip model fetching on Stage-1 SharedReadInitialized with writers: non-Proved results
        // are immediately promoted to exact quantified LIA, which fetches the true witness.
        let skip_stage1_model = matches!(
            ob,
            ArithObligation::SharedReadInitialized { writers, .. } if !writers.is_empty()
        );
        let res = combine_single_outcomes(&query_outcomes, || {
            if skip_stage1_model {
                return BTreeMap::new();
            }
            let solver = first_sat_solver(&query_outcomes);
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

fn var_seed_at_or_above(
    vars: &VarTable,
    min_uniformity: VarUniformity,
    coords_only: bool,
) -> BTreeSet<u32> {
    vars.all()
        .iter()
        .filter(|v| v.uniformity >= min_uniformity && (!coords_only || v.is_coord))
        .map(|v| v.id)
        .collect()
}

/// Collects declarations (`(sym Int)` binders) and domain/equality/extra-cmp assertions for a
/// cloned variable subset `cloned` under `suffix`. Shared across top-level preambles (`_t2`),
/// cluster/grid disjointness push scopes (`_c2`/`_g2`), and quantified `LIA` writers (`_w{i}`).
fn collect_cloned_var_axioms(
    vars: &VarTable,
    suffix: &str,
    cloned: &BTreeSet<u32>,
    binders: &mut Vec<String>,
    constraints: &mut Vec<String>,
) {
    for &vid in cloned {
        let Some(info) = vars.get(vid) else {
            continue;
        };
        let sym = format!("v_{vid}{suffix}");
        binders.push(format!("({sym} Int)"));
        if let Some(mn) = info.min_val {
            constraints.push(format!("(>= {sym} {})", fmt_int(mn)));
        }
        if let Some(mx) = info.max_val {
            constraints.push(format!("(<= {sym} {})", fmt_int(mx)));
        }
        if let Some(m) = info.multiple_of
            && m > 1
        {
            let q = format!("q_mult_{vid}{suffix}");
            binders.push(format!("({q} Int)"));
            constraints.push(format!("(= {sym} (* {} {q}))", fmt_int(m)));
        }
        if let Some(def) = &info.linear_def {
            let rhs = fmt_linear_expr_by_set(def, suffix, cloned);
            constraints.push(format!("(= {sym} {rhs})"));
        }
    }
    for (lhs, rhs) in vars.equalities() {
        if expr_mentions_any(lhs, cloned) || expr_mentions_any(rhs, cloned) {
            constraints.push(format!(
                "(= {} {})",
                fmt_linear_expr_by_set(lhs, suffix, cloned),
                fmt_linear_expr_by_set(rhs, suffix, cloned)
            ));
        }
    }
    for cmp in vars.extra_cmps() {
        if cmp_mentions_any(cmp, cloned) {
            constraints.push(fmt_linear_cmp_by_set(cmp, suffix, cloned));
        }
    }
}

fn emit_cloned_decls_and_axioms(
    out: &mut String,
    vars: &VarTable,
    suffix: &str,
    cloned: &BTreeSet<u32>,
) {
    let mut binders = Vec::new();
    let mut constraints = Vec::new();
    collect_cloned_var_axioms(vars, suffix, cloned, &mut binders, &mut constraints);
    for b in &binders {
        if let Some(name) = b.strip_prefix('(').and_then(|s| s.strip_suffix(" Int)")) {
            let _ = writeln!(out, "(declare-const {name} Int)");
        }
    }
    for c in &constraints {
        let _ = writeln!(out, "(assert {c})");
    }
}

/// Emits `(set-logic ...)`, variable declarations, domain bounds, divisibility, linear defs,
/// and extra equalities (such as 2D/3D `flat_tid == 32*warpid + laneid`) for both base and `_t2`.
pub fn emit_var_preamble(vars: &VarTable, logic: &str, produce_models: bool) -> String {
    let mut out = String::new();
    if produce_models {
        out.push_str("(set-option :produce-models true)\n");
    }
    let _ = writeln!(out, "(set-logic {logic})");

    let all_ids: BTreeSet<u32> = vars.all().iter().map(|v| v.id).collect();
    emit_cloned_decls_and_axioms(&mut out, vars, "", &all_ids);

    let tl_set = vars.clone_closure(var_seed_at_or_above(vars, VarUniformity::Thread, false));
    if !tl_set.is_empty() {
        emit_cloned_decls_and_axioms(&mut out, vars, "_t2", &tl_set);
    }
    out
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
            ..
        } => {
            // Same-CTA uses preamble `_t2` (`Thread` closure); cross-CTA cluster writes use a
            // fresh `_c2` scope cloning `Cta | Thread` closure (including `ctaid.x`,
            // `cluster_ctarank`, and all CTA-uniform `array_read`/loop variables).
            let (sfx, cloned) = if *is_cluster {
                let c2 = ctx.var_table.clone_closure(var_seed_at_or_above(
                    ctx.var_table,
                    VarUniformity::Cta,
                    false,
                ));
                emit_cloned_decls_and_axioms(out, ctx.var_table, "_c2", &c2);
                ("_c2", c2)
            } else {
                let t2 = ctx.var_table.clone_closure(var_seed_at_or_above(
                    ctx.var_table,
                    VarUniformity::Thread,
                    false,
                ));
                ("_t2", t2)
            };
            emit_array_read_axioms(out, ctx.var_table, sfx, &cloned);

            for g in guards {
                let _ = writeln!(out, "(assert {})", fmt_linear_cmp(g, ""));
            }
            for g in other_guards {
                let _ = writeln!(out, "(assert {})", fmt_linear_cmp_by_set(g, sfx, &cloned));
            }
            if *require_distinct_threads {
                let extra_rank = if *is_cluster {
                    ctx.var_table.id_of("cluster_ctarank")
                } else {
                    None
                };
                emit_distinct_threads_assertion(out, ctx.var_table, sfx, extra_rank);
            }
            let o1 = emit_physical_smem_byte_expr(
                out,
                "sw1",
                byte_offset,
                *swizzle,
                swizzle_row,
                "",
                None,
            );
            let o2 = emit_physical_smem_byte_expr(
                out,
                "sw2",
                other_byte_offset,
                *other_swizzle,
                other_swizzle_row,
                sfx,
                Some(&cloned),
            );
            let w1 = i64::from(*width_bytes);
            let w2 = i64::from(*other_width_bytes);
            let _ = writeln!(
                out,
                "(assert (and (< {o1} (+ {o2} {w2})) (< {o2} (+ {o1} {w1}))))"
            );
        }
        ArithObligation::SharedReadInitialized { .. } => {
            emit_shared_read_initialized_qflia(out, ob, ctx.var_table);
        }
        ArithObligation::GlobalAccessDisjoint { .. } => {
            emit_global_access_disjoint(out, ob, ctx.var_table);
        }
        ArithObligation::LoopTerminates { bound, guards, .. } => {
            emit_loop_terminates_assertions(out, bound, guards);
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

pub fn fmt_int(v: i64) -> String {
    if v < 0 {
        format!("(- {})", v.unsigned_abs())
    } else {
        v.to_string()
    }
}

pub fn fmt_linear_expr(e: &LinearExpr, thread_suffix: &str) -> String {
    if e.terms.is_empty() {
        return fmt_int(e.constant);
    }
    let mut parts = Vec::with_capacity(e.terms.len() + 1);
    if e.constant != 0 {
        parts.push(fmt_int(e.constant));
    }
    for t in &e.terms {
        let sfx = if t.scope == VarScope::ThreadLocal {
            thread_suffix
        } else {
            ""
        };
        push_scaled_var(&mut parts, t.coeff, format!("v_{}{sfx}", t.var_id));
    }
    join_sum(parts)
}

fn fmt_linear_expr_by_set(e: &LinearExpr, suffix: &str, cloned: &BTreeSet<u32>) -> String {
    if e.terms.is_empty() {
        return fmt_int(e.constant);
    }
    let mut parts = Vec::with_capacity(e.terms.len() + 1);
    if e.constant != 0 {
        parts.push(fmt_int(e.constant));
    }
    for t in &e.terms {
        let sfx = if cloned.contains(&t.var_id) {
            suffix
        } else {
            ""
        };
        push_scaled_var(&mut parts, t.coeff, format!("v_{}{sfx}", t.var_id));
    }
    join_sum(parts)
}

fn fmt_linear_expr_opt(e: &LinearExpr, suffix: &str, cloned: Option<&BTreeSet<u32>>) -> String {
    match cloned {
        Some(set) => fmt_linear_expr_by_set(e, suffix, set),
        None => fmt_linear_expr(e, suffix),
    }
}

fn push_scaled_var(parts: &mut Vec<String>, coeff: i64, var_sym: String) {
    if coeff == 1 {
        parts.push(var_sym);
    } else if coeff == -1 {
        parts.push(format!("(- {var_sym})"));
    } else {
        parts.push(format!("(* {} {var_sym})", fmt_int(coeff)));
    }
}

fn join_sum(mut parts: Vec<String>) -> String {
    if parts.is_empty() {
        "0".to_string()
    } else if parts.len() == 1 {
        parts.remove(0)
    } else {
        format!("(+ {})", parts.join(" "))
    }
}

fn fmt_cmp_op(op: CmpOp, lhs: &str, rhs: &str) -> String {
    match op {
        CmpOp::Eq => format!("(= {lhs} {rhs})"),
        CmpOp::Ne => format!("(not (= {lhs} {rhs}))"),
        CmpOp::Lt => format!("(< {lhs} {rhs})"),
        CmpOp::Le => format!("(<= {lhs} {rhs})"),
        CmpOp::Gt => format!("(> {lhs} {rhs})"),
        CmpOp::Ge => format!("(>= {lhs} {rhs})"),
    }
}

pub fn fmt_linear_cmp(c: &LinearCmp, thread_suffix: &str) -> String {
    let lhs = fmt_linear_expr(&c.lhs, thread_suffix);
    let rhs = fmt_linear_expr(&c.rhs, thread_suffix);
    fmt_cmp_op(c.op, &lhs, &rhs)
}

fn fmt_linear_cmp_by_set(c: &LinearCmp, suffix: &str, cloned: &BTreeSet<u32>) -> String {
    let lhs = fmt_linear_expr_by_set(&c.lhs, suffix, cloned);
    let rhs = fmt_linear_expr_by_set(&c.rhs, suffix, cloned);
    fmt_cmp_op(c.op, &lhs, &rhs)
}

fn expr_mentions_any(e: &LinearExpr, set: &BTreeSet<u32>) -> bool {
    e.terms.iter().any(|t| set.contains(&t.var_id))
}

fn cmp_mentions_any(c: &LinearCmp, set: &BTreeSet<u32>) -> bool {
    expr_mentions_any(&c.lhs, set) || expr_mentions_any(&c.rhs, set)
}

fn xor_swizzle_bits(swizzle: SwizzleKind) -> Option<u32> {
    match swizzle {
        SwizzleKind::Linear | SwizzleKind::Pad16B => None,
        SwizzleKind::Xor32B => Some(1),
        SwizzleKind::Xor64B => Some(2),
        SwizzleKind::Xor128B => Some(3),
    }
}

struct XorSwizzleDecomp {
    binders: Vec<String>,
    constraints: Vec<String>,
    phys_expr: String,
}

/// Pure 1/2/3-bit Euclidean XOR decomposition for `base ^ ((row & mask) << 4)` with zero
/// `div`/`mod` operators, shared by top-level `QF_LIA` and quantified `LIA` writers.
fn build_xor_swizzle_decomp(
    tag: &str,
    base_str: &str,
    swizzle: SwizzleKind,
    row_str: Option<&str>,
) -> Option<XorSwizzleDecomp> {
    let bits = xor_swizzle_bits(swizzle)?;
    let period: i64 = 16i64 << bits;
    let row_mod: i64 = 1i64 << bits;

    let mut binders = vec![format!("({tag}_q Int)"), format!("({tag}_rem Int)")];
    let mut constraints = vec![format!("(>= {tag}_rem 0)"), format!("(< {tag}_rem 16)")];
    let mut base_parts = vec![format!("(* {period} {tag}_q)")];
    let mut phys_parts = vec![format!("(* {period} {tag}_q)")];
    let mut row_parts = Vec::new();
    if row_str.is_some() {
        binders.push(format!("({tag}_qr Int)"));
        row_parts.push(format!("(* {row_mod} {tag}_qr)"));
    }
    for b in 0..bits {
        let bit_w = 1i64 << b;
        let byte_w = 16i64 << b;
        binders.push(format!("({tag}_c{b} Int)"));
        binders.push(format!("({tag}_r{b} Int)"));
        constraints.push(format!("(or (= {tag}_c{b} 0) (= {tag}_c{b} 1))"));
        constraints.push(format!("(or (= {tag}_r{b} 0) (= {tag}_r{b} 1))"));
        base_parts.push(format!("(* {byte_w} {tag}_c{b})"));
        phys_parts.push(format!("(* {byte_w} (ite (= {tag}_c{b} {tag}_r{b}) 0 1))"));
        if row_str.is_some() {
            if bit_w == 1 {
                row_parts.push(format!("{tag}_r{b}"));
            } else {
                row_parts.push(format!("(* {bit_w} {tag}_r{b})"));
            }
        }
    }
    base_parts.push(format!("{tag}_rem"));
    phys_parts.push(format!("{tag}_rem"));
    constraints.push(format!("(= {base_str} (+ {}))", base_parts.join(" ")));
    if let Some(r_str) = row_str {
        constraints.push(format!("(= {r_str} (+ {}))", row_parts.join(" ")));
    }
    Some(XorSwizzleDecomp {
        binders,
        constraints,
        phys_expr: format!("(+ {})", phys_parts.join(" ")),
    })
}

/// Emits exact pure-`QF_LIA` physical shared-memory byte offset for `base ^ ((row & mask) << 4)`.
fn emit_physical_smem_byte_expr(
    out: &mut String,
    tag: &str,
    byte_offset: &LinearExpr,
    swizzle: SwizzleKind,
    swizzle_row: &Option<LinearExpr>,
    suffix: &str,
    cloned: Option<&BTreeSet<u32>>,
) -> String {
    let base_str = fmt_linear_expr_opt(byte_offset, suffix, cloned);
    let row_str = swizzle_row
        .as_ref()
        .map(|r| fmt_linear_expr_opt(r, suffix, cloned));
    let Some(decomp) = build_xor_swizzle_decomp(tag, &base_str, swizzle, row_str.as_deref()) else {
        return base_str;
    };
    for b in &decomp.binders {
        if let Some(name) = b.strip_prefix('(').and_then(|s| s.strip_suffix(" Int)")) {
            let _ = writeln!(out, "(declare-const {name} Int)");
        }
    }
    for c in &decomp.constraints {
        let _ = writeln!(out, "(assert {c})");
    }
    let _ = writeln!(out, "(declare-const {tag}_phys Int)");
    let _ = writeln!(out, "(assert (= {tag}_phys {}))", decomp.phys_expr);
    format!("{tag}_phys")
}

/// Emits pure-`QF_LIA` 2-instance read congruence and `BufferElemInvariant` injectivity axioms for
/// scalar values loaded from immutable global buffers (`VarInfo.array_read`).
///
/// Caller MUST pass a `VarTable::clone_closure` set so any `array_read` whose indices mention a
/// cloned variable is itself in `cloned` (preventing false `v_id == v_id` vacuity).
fn emit_array_read_axioms(out: &mut String, vars: &VarTable, suffix: &str, cloned: &BTreeSet<u32>) {
    let mut by_buf: BTreeMap<u32, Vec<(String, String, String)>> = BTreeMap::new();
    for v in vars.all() {
        let Some(orig) = &v.array_read else {
            continue;
        };
        let v1 = format!("v_{}", v.id);
        let r1 = fmt_linear_expr(&orig.row, "");
        let c1 = fmt_linear_expr(&orig.col, "");
        let entry = by_buf.entry(orig.src_buf_id).or_default();
        entry.push((v1, r1, c1));

        if cloned.contains(&v.id) {
            let v2 = format!("v_{}{suffix}", v.id);
            let r2 = fmt_linear_expr_by_set(&orig.row, suffix, cloned);
            let c2 = fmt_linear_expr_by_set(&orig.col, suffix, cloned);
            entry.push((v2, r2, c2));
        }
    }

    for (buf_id, reads) in by_buf {
        let inv = vars.buf_elem_invariant(buf_id);
        for i in 0..reads.len() {
            for j in (i + 1)..reads.len() {
                let (vi, ri, ci) = &reads[i];
                let (vj, rj, cj) = &reads[j];
                let _ = writeln!(
                    out,
                    "(assert (=> (and (= {ri} {rj}) (= {ci} {cj})) (= {vi} {vj})))"
                );
                match inv {
                    Some(BufferElemInvariant::Unique) => {
                        let _ = writeln!(
                            out,
                            "(assert (=> (or (not (= {ri} {rj})) (not (= {ci} {cj}))) (not (= {vi} {vj}))))"
                        );
                    }
                    Some(BufferElemInvariant::UniqueExcept { value }) => {
                        let val_lit = fmt_int(value);
                        let _ = writeln!(
                            out,
                            "(assert (=> (and (or (not (= {ri} {rj})) (not (= {ci} {cj}))) (not (= {vi} {val_lit})) (not (= {vj} {val_lit}))) (not (= {vi} {vj}))))"
                        );
                    }
                    None => {}
                }
            }
        }
    }
}

fn emit_global_access_disjoint(out: &mut String, ob: &ArithObligation, vars: &VarTable) {
    let ArithObligation::GlobalAccessDisjoint {
        row,
        col,
        width_elems,
        guards,
        other_row,
        other_col,
        other_width_elems,
        other_guards,
        require_distinct_threads,
        ..
    } = ob
    else {
        return;
    };

    let cloned_g2 = vars.clone_closure(var_seed_at_or_above(vars, VarUniformity::Cluster, false));
    emit_cloned_decls_and_axioms(out, vars, "_g2", &cloned_g2);
    emit_array_read_axioms(out, vars, "_g2", &cloned_g2);

    for g in guards {
        let _ = writeln!(out, "(assert {})", fmt_linear_cmp(g, ""));
    }
    for g in other_guards {
        let _ = writeln!(
            out,
            "(assert {})",
            fmt_linear_cmp_by_set(g, "_g2", &cloned_g2)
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
        if clauses.is_empty() {
            out.push_str("(assert true)\n");
        } else {
            let _ = writeln!(out, "(assert (or {}))", clauses.join(" "));
        }
    }

    let r1 = fmt_linear_expr(row, "");
    let c1 = fmt_linear_expr(col, "");
    let w1 = i64::from(*width_elems);
    let r2 = fmt_linear_expr_by_set(other_row, "_g2", &cloned_g2);
    let c2 = fmt_linear_expr_by_set(other_col, "_g2", &cloned_g2);
    let w2 = i64::from(*other_width_elems);
    let _ = writeln!(
        out,
        "(assert (and (= {r1} {r2}) (< {c1} (+ {c2} {w2})) (< {c2} (+ {c1} {w1}))))"
    );
}

fn emit_loop_terminates_assertions(out: &mut String, bound: &LoopBound, guards: &[LinearCmp]) {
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

    let mut base_viol = vec![
        format!("(< {init_e} {min_r})"),
        format!("(> {init_e} {max_r})"),
    ];
    if coeff > 1 {
        let sc_init = scale(&init_e);
        base_viol.push(format!("(< {sc_init} {min_r})"));
        base_viol.push(format!("(> {sc_init} {max_r})"));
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

fn expr_uses_non_coord_at_or_above(
    e: &LinearExpr,
    vars: &VarTable,
    min_uniformity: VarUniformity,
) -> bool {
    e.terms.iter().any(|t| {
        vars.get(t.var_id)
            .is_some_and(|v| v.uniformity >= min_uniformity && !v.is_coord)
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

fn all_writers_local_cta(writers: &[SharedWriteSpec]) -> bool {
    writers.iter().all(|w| {
        (!w.is_cluster || w.dest_rank.is_none())
            && !(xor_swizzle_bits(w.swizzle).is_some() && w.swizzle_row.is_none())
    })
}

/// Fast pure-`QF_LIA` same-thread sound witness check for `SharedReadInitialized` (critical for
/// XOR-swizzled `cp.async` + `ldmatrix` tiles where quantified bit-blasting times out).
/// Non-`Proved` results with non-empty writers are promoted to exact Presburger `LIA`.
fn emit_shared_read_initialized_qflia(out: &mut String, ob: &ArithObligation, vars: &VarTable) {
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

    let r_phys =
        emit_physical_smem_byte_expr(out, "rd", byte_offset, *swizzle, swizzle_row, "", None);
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
    for (wi, w) in writers.iter().enumerate() {
        if w.width_bytes == 0
            || (w.is_cluster && w.dest_rank.is_some())
            || (xor_swizzle_bits(w.swizzle).is_some() && w.swizzle_row.is_none())
        {
            continue;
        }
        let w_phys = emit_physical_smem_byte_expr(
            out,
            &format!("ws_{wi}"),
            &w.byte_offset,
            w.swizzle,
            &w.swizzle_row,
            "",
            None,
        );
        let mut conj: Vec<String> = w.guards.iter().map(|g| fmt_linear_cmp(g, "")).collect();
        conj.push(format!("(>= read_byte {w_phys})"));
        conj.push(format!(
            "(< read_byte (+ {w_phys} {}))",
            i64::from(w.width_bytes)
        ));
        covered_clauses.push(format!("(and {})", conj.join(" ")));
    }

    if covered_clauses.is_empty() {
        out.push_str("(assert true)\n");
    } else if covered_clauses.len() == 1 {
        let _ = writeln!(out, "(assert (not {}))", covered_clauses[0]);
    } else {
        let _ = writeln!(out, "(assert (not (or {})))", covered_clauses.join(" "));
    }
}

/// Exact non-incremental quantified Presburger `LIA` discharge for `SharedReadInitialized`,
/// reusing a batch-verified `lia_preamble` across `Z3 ∧ CVC5`.
fn discharge_shared_read_init_exact_lia(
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

    let r_phys =
        emit_physical_smem_byte_expr(&mut neg, "rd", byte_offset, *swizzle, swizzle_row, "", None);
    let _ = writeln!(neg, "(declare-const read_byte Int)");
    let _ = writeln!(neg, "(assert (>= read_byte {r_phys}))");
    let _ = writeln!(
        neg,
        "(assert (< read_byte (+ {r_phys} {})))",
        i64::from(*width_bytes)
    );

    let rank_id = vars.id_of("cluster_ctarank");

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
                let w_phys = emit_physical_smem_byte_expr(
                    &mut neg,
                    &format!("wl_{wi}"),
                    &w.byte_offset,
                    w.swizzle,
                    &w.swizzle_row,
                    "",
                    None,
                );
                let mut conj: Vec<String> =
                    w.guards.iter().map(|g| fmt_linear_cmp(g, "")).collect();
                conj.push(format!("(>= read_byte {w_phys})"));
                conj.push(format!(
                    "(< read_byte (+ {w_phys} {}))",
                    i64::from(w.width_bytes)
                ));
                let _ = writeln!(neg, "(assert (not (and {})))", conj.join(" "));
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
        let cloned_w = vars.clone_closure(var_seed_at_or_above(vars, min_u, true));

        let mut binders: Vec<String> = Vec::new();
        let mut conj: Vec<String> = Vec::new();
        collect_cloned_var_axioms(vars, &sfx, &cloned_w, &mut binders, &mut conj);

        let base_str = fmt_linear_expr_by_set(&w.byte_offset, &sfx, &cloned_w);
        let row_str = w
            .swizzle_row
            .as_ref()
            .map(|r| fmt_linear_expr_by_set(r, &sfx, &cloned_w));
        let w_phys_expr = if let Some(decomp) =
            build_xor_swizzle_decomp(&format!("sw{wi}"), &base_str, w.swizzle, row_str.as_deref())
        {
            binders.extend(decomp.binders);
            conj.extend(decomp.constraints);
            decomp.phys_expr
        } else {
            base_str
        };

        for g in &w.guards {
            conj.push(fmt_linear_cmp_by_set(g, &sfx, &cloned_w));
        }
        if is_remote_cluster && let (Some(dr), Some(rid)) = (&w.dest_rank, rank_id) {
            conj.push(format!(
                "(= {} v_{rid})",
                fmt_linear_expr_by_set(dr, &sfx, &cloned_w)
            ));
        }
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

/// Runs a non-incremental quantified `LIA` query against an already-vacuity-checked preamble
/// so Z3 engages its complete Presburger quantifier-elimination (`qe`) tactic.
fn run_non_incremental_lia_query(
    preamble: &str,
    negated_assertions: &str,
    vars: &VarTable,
    mode: SolverMode,
    timeout_ms: u64,
) -> SmtResult {
    let solvers = active_solvers(mode);
    let mut query_script = String::with_capacity(preamble.len() + negated_assertions.len() + 16);
    query_script.push_str(preamble);
    query_script.push_str(negated_assertions);
    query_script.push_str("(check-sat)\n");

    let mut query_outcomes: Vec<(&'static str, Result<String, String>)> =
        Vec::with_capacity(solvers.len());
    for &solver in solvers {
        let st = run_solver_statuses(solver, &query_script, false, timeout_ms, 1)
            .map(|mut v| v.remove(0));
        query_outcomes.push((solver, st));
    }

    combine_single_outcomes(&query_outcomes, || {
        let solver = first_sat_solver(&query_outcomes);
        fetch_standalone_model(solver, preamble, negated_assertions, vars, timeout_ms)
    })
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
        {
            if sym == "trip_loop" {
                out.insert("trip".to_string(), val);
            } else if sym == "read_byte" {
                out.insert("read_byte".to_string(), val);
            } else if let Some(rest) = sym.strip_prefix("v_") {
                let (id_str, tag) = if let Some(prefix) = rest.strip_suffix("_t2") {
                    (prefix, Some("#t2"))
                } else if let Some(prefix) = rest.strip_suffix("_c2") {
                    (prefix, Some("#c2"))
                } else if let Some(prefix) = rest.strip_suffix("_g2") {
                    (prefix, Some("#g2"))
                } else {
                    (rest, None)
                };
                if let Ok(id) = id_str.parse::<u32>()
                    && let Some(info) = vars.get(id)
                {
                    let label = match tag {
                        Some(sfx) => format!("{}{sfx}", info.name),
                        None => info.name.clone(),
                    };
                    out.insert(label, val);
                }
            }
        }
    }
    out
}
