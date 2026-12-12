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
    ArithObligation, AtomicScope, CmpOp, LinearCmp, LinearExpr, LoopBound, LoopKind, MmaKind,
    SharedWriteSpec, SwizzleKind, VarScope,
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
            // Skip a bijective parent's `linear_def` when its child variables of equal or finer
            // uniformity were intentionally pruned from `cloned` (leaving the parent's exact
            // `[min_val, max_val]` bounds intact instead of binding to the uncloned reader scope).
            let def_children_present = def.terms.iter().all(|t| {
                cloned.contains(&t.var_id)
                    || vars
                        .get(t.var_id)
                        .is_some_and(|ci| ci.uniformity < info.uniformity)
            });
            if def_children_present {
                let rhs = fmt_linear_expr_by_set(def, suffix, cloned);
                constraints.push(format!("(= {sym} {rhs})"));
            }
        }
        if let Some((cmp, then_e, else_e)) = &info.ite_def {
            let c_smt = fmt_linear_cmp_by_set(cmp, suffix, cloned);
            let t_smt = fmt_linear_expr_by_set(then_e, suffix, cloned);
            let e_smt = fmt_linear_expr_by_set(else_e, suffix, cloned);
            constraints.push(format!("(= {sym} (ite {c_smt} {t_smt} {e_smt}))"));
        }
    }
    for (lhs, rhs) in vars.equalities() {
        let mentions_cloned = expr_mentions_any(lhs, cloned) || expr_mentions_any(rhs, cloned);
        let all_finer_cloned = lhs.terms.iter().chain(rhs.terms.iter()).all(|t| {
            cloned.contains(&t.var_id)
                || vars
                    .get(t.var_id)
                    .is_some_and(|ci| ci.uniformity < VarUniformity::Thread)
        });
        if mentions_cloned && all_finer_cloned {
            constraints.push(format!(
                "(= {} {})",
                fmt_linear_expr_by_set(lhs, suffix, cloned),
                fmt_linear_expr_by_set(rhs, suffix, cloned)
            ));
        }
    }
    for cmp in vars.extra_cmps() {
        let all_finer_cloned = cmp.lhs.terms.iter().chain(cmp.rhs.terms.iter()).all(|t| {
            cloned.contains(&t.var_id)
                || vars
                    .get(t.var_id)
                    .is_some_and(|ci| ci.uniformity < VarUniformity::Thread)
        });
        if cmp_mentions_any(cmp, cloned) && all_finer_cloned {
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

fn cmp_mentions_coord(cmp: &LinearCmp, vars: &VarTable) -> bool {
    cmp.lhs
        .terms
        .iter()
        .chain(cmp.rhs.terms.iter())
        .any(|t| vars.get(t.var_id).is_some_and(|vi| vi.is_coord))
}

/// Emits a `QF_LIA` preamble where dimension/scalar variables keep their domain bounds, `ite_def`,
/// and non-coord `extra_cmps`, while coordinate (`is_coord`) witness variables are declared free
/// (retaining only `linear_def` relations) so constructive coverage checks verify launch bounds
/// inside `(assert (not (and launch_bounds covered)))`.
pub fn emit_non_launch_preamble(vars: &VarTable) -> String {
    let mut out = String::new();
    out.push_str("(set-logic QF_LIA)\n");
    for v in vars.all() {
        let _ = writeln!(out, "(declare-const v_{} Int)", v.id);
    }
    for v in vars.all() {
        if v.is_coord {
            if let Some(def) = &v.linear_def {
                let _ = writeln!(out, "(assert (= v_{} {}))", v.id, fmt_linear_expr(def, ""));
            }
            continue;
        }
        if let Some(mn) = v.min_val {
            let _ = writeln!(out, "(assert (>= v_{} {}))", v.id, fmt_int(mn));
        }
        if let Some(mx) = v.max_val {
            let _ = writeln!(out, "(assert (<= v_{} {}))", v.id, fmt_int(mx));
        }
        if let Some(m) = v.multiple_of
            && m > 1
        {
            let _ = writeln!(out, "(declare-const q_cov_{} Int)", v.id);
            let _ = writeln!(
                out,
                "(assert (= v_{} (* {} q_cov_{})))",
                v.id,
                fmt_int(m),
                v.id
            );
        }
        if let Some(def) = &v.linear_def {
            let _ = writeln!(out, "(assert (= v_{} {}))", v.id, fmt_linear_expr(def, ""));
        }
        if let Some((cond, t_expr, f_expr)) = &v.ite_def {
            let _ = writeln!(
                out,
                "(assert (= v_{} (ite {} {} {})))",
                v.id,
                fmt_linear_cmp(cond, ""),
                fmt_linear_expr(t_expr, ""),
                fmt_linear_expr(f_expr, "")
            );
        }
    }
    for (lhs, rhs) in vars.equalities() {
        let _ = writeln!(
            out,
            "(assert (= {} {}))",
            fmt_linear_expr(lhs, ""),
            fmt_linear_expr(rhs, "")
        );
    }
    for cmp in vars.extra_cmps() {
        if !cmp_mentions_coord(cmp, vars) {
            let _ = writeln!(out, "(assert {})", fmt_linear_cmp(cmp, ""));
        }
    }
    out
}

/// Emits the conjunction of launch-coordinate bounds (and coord-referencing `extra_cmps`) verified
/// by constructive `QF_LIA` coverage checks.
pub fn emit_launch_bounds_conj(vars: &VarTable) -> String {
    let mut parts = Vec::new();
    for v in vars.all() {
        if !v.is_coord {
            continue;
        }
        if let Some(mn) = v.min_val {
            parts.push(format!("(>= v_{} {})", v.id, fmt_int(mn)));
        }
        if let Some(mx) = v.max_val {
            parts.push(format!("(<= v_{} {})", v.id, fmt_int(mx)));
        }
    }
    for cmp in vars.extra_cmps() {
        if cmp_mentions_coord(cmp, vars) {
            parts.push(fmt_linear_cmp(cmp, ""));
        }
    }
    if parts.is_empty() {
        "true".to_string()
    } else {
        format!("(and {})", parts.join(" "))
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
            emit_global_access_disjoint(out, ob, ctx.var_table);
        }
        ArithObligation::GlobalBoxDisjoint { .. } => {
            emit_global_box_disjoint(out, ob, ctx.var_table);
        }
        ArithObligation::GlobalBoxInBounds {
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
            let _ = writeln!(out, "(assert (or {}))", oob_disj.join(" "));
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
        atomic_same_addr_scope,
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

    let same_width = *width_elems == *other_width_elems;
    match (same_width, atomic_same_addr_scope) {
        (true, Some(AtomicScope::Gpu | AtomicScope::Sys)) => {
            let _ = writeln!(
                out,
                "(assert (and (= {r1} {r2}) (< {c1} (+ {c2} {w2})) (< {c2} (+ {c1} {w1})) (not (= {c1} {c2}))))"
            );
        }
        (true, Some(AtomicScope::Cta)) => {
            let mut diff_cta = Vec::new();
            for name in ["ctaid.x", "ctaid.y", "ctaid.z"] {
                if let Some(id) = vars.id_of(name)
                    && cloned_g2.contains(&id)
                {
                    diff_cta.push(format!("(not (= v_{id} v_{id}_g2))"));
                }
            }
            if diff_cta.is_empty() {
                let _ = writeln!(
                    out,
                    "(assert (and (= {r1} {r2}) (< {c1} (+ {c2} {w2})) (< {c2} (+ {c1} {w1}))))"
                );
            } else {
                let _ = writeln!(
                    out,
                    "(assert (and (= {r1} {r2}) (< {c1} (+ {c2} {w2})) (< {c2} (+ {c1} {w1})) (or (not (= {c1} {c2})) {})))",
                    diff_cta.join(" ")
                );
            }
        }
        (true, Some(AtomicScope::Cluster)) => {
            let mut diff_cluster = Vec::new();
            if let Some(cid_x) = vars.id_of("cluster_id.x")
                && cloned_g2.contains(&cid_x)
            {
                diff_cluster.push(format!("(not (= v_{cid_x} v_{cid_x}_g2))"));
            } else if let Some(cx) = vars.id_of("ctaid.x")
                && cloned_g2.contains(&cx)
            {
                diff_cluster.push(format!("(not (= v_{cx} v_{cx}_g2))"));
            }
            for name in ["ctaid.y", "ctaid.z"] {
                if let Some(id) = vars.id_of(name)
                    && cloned_g2.contains(&id)
                {
                    diff_cluster.push(format!("(not (= v_{id} v_{id}_g2))"));
                }
            }
            if diff_cluster.is_empty() {
                let _ = writeln!(
                    out,
                    "(assert (and (= {r1} {r2}) (< {c1} (+ {c2} {w2})) (< {c2} (+ {c1} {w1}))))"
                );
            } else {
                let _ = writeln!(
                    out,
                    "(assert (and (= {r1} {r2}) (< {c1} (+ {c2} {w2})) (< {c2} (+ {c1} {w1})) (or (not (= {c1} {c2})) {})))",
                    diff_cluster.join(" ")
                );
            }
        }
        _ => {
            let _ = writeln!(
                out,
                "(assert (and (= {r1} {r2}) (< {c1} (+ {c2} {w2})) (< {c2} (+ {c1} {w1}))))"
            );
        }
    }
}

fn emit_global_box_disjoint(out: &mut String, ob: &ArithObligation, vars: &VarTable) {
    let ArithObligation::GlobalBoxDisjoint {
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

    let mut diff_coord_clauses = Vec::with_capacity(rank);
    for d in 0..rank {
        let b1 = box_dims[d];
        let es1 = elem_strides[d];
        let b2 = other_box_dims[d];
        let es2 = other_elem_strides[d];
        if b1 == 0 || es1 == 0 || b2 == 0 || es2 == 0 {
            out.push_str("(assert false)\n");
            return;
        }
        let dim_s = fmt_linear_expr(&dims[d], "");
        let c1 = fmt_linear_expr(&coords[d], "");
        let c2 = fmt_linear_expr_by_set(&other_coords[d], "_g2", &cloned_g2);
        diff_coord_clauses.push(format!("(not (= {c1} {c2}))"));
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

    let same_shape = box_dims == other_box_dims && elem_strides == other_elem_strides;
    match (same_shape, atomic_same_addr_scope) {
        (true, Some(AtomicScope::Gpu | AtomicScope::Sys)) => {
            let _ = writeln!(out, "(assert (or {}))", diff_coord_clauses.join(" "));
        }
        (true, Some(AtomicScope::Cta)) => {
            let mut scope_viol = diff_coord_clauses;
            for name in ["ctaid.x", "ctaid.y", "ctaid.z"] {
                if let Some(id) = vars.id_of(name)
                    && cloned_g2.contains(&id)
                {
                    scope_viol.push(format!("(not (= v_{id} v_{id}_g2))"));
                }
            }
            let _ = writeln!(out, "(assert (or {}))", scope_viol.join(" "));
        }
        (true, Some(AtomicScope::Cluster)) => {
            let mut scope_viol = diff_coord_clauses;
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
            let _ = writeln!(out, "(assert (or {}))", scope_viol.join(" "));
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
        covered_clauses.push(format_same_thread_writer_cover(out, &format!("ws_{wi}"), w));
        if w.swizzle == SwizzleKind::Linear
            && w.swizzle_row.is_none()
            && !writer_uses_non_coord_cloned(w, vars, false)
            && let Some(c) =
                try_format_constructive_1d_writer_cover(out, &format!("wc_{wi}"), w, vars)
        {
            covered_clauses.push(c);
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
) -> String {
    let w_phys = emit_physical_smem_byte_expr(
        out,
        tag,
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
    format!("(and {})", conj.join(" "))
}

/// Sound pure-`QF_LIA` constructive mixed-radix witness for a 1D-CTA cooperative linear writer.
///
/// Emits only conservative definitional extensions (`(div ...)` / `(mod ...)` by strictly positive
/// constant strides) into `out` and places all domain, `tid.x <= tx_max`, writer-guard, and
/// byte-interval checks inside the returned coverage conjunction. If the witness fails to cover
/// any valid read byte, Stage-1 `QF_LIA` returns `sat` and promotes cleanly to exact `LIA`.
fn try_format_constructive_1d_writer_cover(
    out: &mut String,
    tag: &str,
    w: &SharedWriteSpec,
    vars: &VarTable,
) -> Option<String> {
    let tid_x = vars.id_of("tid.x")?;
    let tid_y = vars.id_of("tid.y")?;
    let tid_z = vars.id_of("tid.z")?;
    let warpid = vars.id_of("warpid")?;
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

    let allowed: BTreeSet<u32> = [tid_x, warpid, laneid, lg, lb4, lb3, lb2, lb1, lb0]
        .into_iter()
        .collect();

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
    }

    let basis_kind = if [lb4, lb3, lb2]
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

    // Pre-expand all writer guards so a failure never leaves orphan declarations in `out`.
    let mut expanded_guards = Vec::with_capacity(w.guards.len());
    for g in &w.guards {
        let lhs = expand_to_basis(&g.lhs)?;
        let rhs = expand_to_basis(&g.rhs)?;
        expanded_guards.push((g.op, lhs, rhs));
    }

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
    let _ = writeln!(out, "(assert (= {tag}_rem0 (- read_byte {u_smt})))");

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
            let _ = writeln!(out, "(declare-const {tag}_v_{vid} Int)");
            let _ = writeln!(out, "(assert (= {tag}_v_{vid} 0))");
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
    conj.push(format!("(>= read_byte {w_off})"));
    conj.push(format!(
        "(< read_byte (+ {w_off} {}))",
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
            if v.uniformity == VarUniformity::Cta && v.is_coord {
                set.insert(v.id);
            }
        }
    }
    set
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
                let clause = format_same_thread_writer_cover(&mut neg, &format!("wl_{wi}"), w);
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
